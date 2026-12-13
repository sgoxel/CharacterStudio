"""Local, sequential Advisor roster queue. Owns the runner between stages."""
import hashlib
import json
import re
import secrets
import struct
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import characters
import runner
import stages
from comfyui import launch

ApiError = characters.ApiError
ACTIVE = {"running", "pausing", "paused", "stopping"}
PROMPT_MAX = 4000


def rigged_glb(directory, record):
    """Check the saved binary GLB, not just a successful ComfyUI ticket."""
    if not record or record.get("status") != "done":
        return False
    for rows in (record.get("outputs") or {}).values():
        for row in rows:
            rel = row.get("file", "")
            path = stages.inside(directory, rel)
            if not path or not rel.lower().endswith(".glb"):
                continue
            try:
                with path.open("rb") as handle:
                    magic, version, size, count, kind = struct.unpack("<4sIII4s", handle.read(20))
                    if (magic != b"glTF" or version != 2 or size != path.stat().st_size
                            or kind != b"JSON" or not 0 < count <= min(size - 20, 16 * 1024 * 1024)):
                        continue
                    doc = json.loads(handle.read(count))
                skins = doc.get("skins") or []
                if skins and any(
                    type(node.get("skin")) is int and 0 <= node["skin"] < len(skins)
                    and "mesh" in node and skins[node["skin"]].get("joints")
                    for node in doc.get("nodes", [])
                ):
                    return True
            except (OSError, ValueError, struct.error):
                continue
    return False


def latest_rig_record(directory, data):
    for number in (11, 10):
        record = characters.stage_record(data, number)
        if rigged_glb(directory, record):
            return record
    legacy = data.get("legacyRig")
    return legacy if rigged_glb(directory, legacy) else None


class AdvisorQueue:
    def __init__(self, root):
        self.root = Path(root)
        self.path = self.root / "settings" / "advisor_queue.json"
        self.lock = threading.RLock()
        self.worker = None
        self.owns_run = False
        self.plan = None
        try:
            self.plan = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as error:
            # Refuse to overwrite unreadable state and lose the saved roster position.
            self.load_error = f"Could not read the saved Advisor queue: {error}"
            return
        self.load_error = None
        if self.plan is not None and (not isinstance(self.plan, dict)
                or not isinstance(self.plan.get("entries"), list)
                or not isinstance(self.plan.get("latest"), dict)
                or self.plan.get("status") not in ACTIVE | {"stopped", "finished"}):
            self.load_error = "The saved Advisor queue has an invalid format."
            return
        if self.plan and self.plan["status"] in {"running", "pausing", "stopping"}:
            self.phase("stopped", "Studio restarted. Press Start to resume the saved queue.")
            self.save()

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(self.plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        characters.replace_with_retry(temp, self.path)

    def phase(self, status, message):
        self.plan.update(status=status, message=message, statusAt=runner.now_iso())

    def latest_result(self, key, plan):
        # Older saved queues have a version folder but no display metadata yet.
        saved = (plan.get("latestResults") or {}).get(key)
        if saved:
            return saved
        directory = characters.find(self.root, (plan.get("latest") or {}).get(key))
        data = characters.read_character(directory) if directory else None
        record = (latest_rig_record(directory, data) or {}) if data else {}
        if record.get("status") == "done":
            return {"status": "finished", "at": record.get("finished")}
        return None

    def roster_status(self, plan, entries):
        by_key = {r["key"]: r for r in entries}
        phase = plan.get("status")
        result = []
        for person in self.roster():
            key = person["key"]
            row = by_key.get(key) or {}
            state = row.get("status")
            stamp = row.get("statusAt")
            stage = row.get("stage")
            last = self.latest_result(key, plan)
            if state == "working":
                current = {"paused": "paused", "stopped": "stopped",
                           "stopping": "stopping"}.get(phase, "building")
                if current != "building":
                    stamp = plan.get("statusAt") or stamp
            elif state == "failed":
                current = "failed"
            elif state == "pending" and phase in ACTIVE:
                current, stage = "queued", None
            elif last:
                current, stamp, stage, last = last["status"], last.get("at"), None, None
            elif state == "done":  # backwards compatibility for an earlier completed plan
                current, stage = ("updated" if row.get("isUpdate") else "finished"), None
            else:
                current, stamp, stage = "not-started", None, None
            result.append({"key": key, "name": person["name"], "prompt": person["prompt"], "status": current,
                           "stage": stage, "at": stamp, "lastSuccess": last,
                           "error": row.get("error") if current == "failed" else None})
        return result

    def busy(self):
        return bool(self.plan and self.plan["status"] in ACTIVE)

    def owns_runner(self):
        return self.worker is not None or bool(
            self.plan and self.plan["status"] in {"running", "pausing", "stopping"}
        )

    def snapshot(self):
        with self.lock:
            if self.load_error:
                return {"status": "unavailable", "active": False, "message": self.load_error}
            plan = self.plan or {}
            rows = plan.get("entries", [])
            try:
                roster = self.roster_status(plan, rows)
                roster_error = None
            except ApiError as error:
                roster, roster_error = [], error.message
            current = next((r for r in rows if r["status"] == "working"), None)
            return {
                "status": plan.get("status", "idle"),
                "active": self.busy(),
                "ownsRunner": self.owns_runner(),
                "mode": plan.get("mode"),
                "canResume": plan.get("status") == "stopped" and any(
                    r["status"] in {"pending", "working"} for r in rows
                ),
                "message": plan.get("message", ""),
                "total": len(rows),
                "roster": roster,
                "rosterError": roster_error,
                "done": sum(r["status"] == "done" for r in rows),
                "skipped": sum(r["status"] == "skipped" for r in rows),
                "current": {k: current.get(k) for k in ("name", "stage")} if current else None,
                "failures": [{"name": r["name"], "stage": r.get("stage"), "error": r.get("error")}
                             for r in rows if r["status"] == "failed"],
            }

    def workflow(self, settings):
        _, master, files = stages.stage_files(settings, self.root)
        final_stage = max(files, default=0)
        if final_stage not in (10, 11) or sorted(files) != list(range(1, final_stage + 1)):
            raise ApiError(409, "The Advisor queue needs contiguous stages ending in the rig export.")
        first, _ = stages.load_stage(settings, self.root, 1)
        last, _ = stages.load_stage(settings, self.root, final_stage)
        ids = [n["id"] for n in stages.workflow_nodes(first)
               if re.fullmatch(r"INPUT\s*:\s*CHARACTER\s+PROMPT", n.get("title") or "", re.I)]
        if len(ids) != 1:
            raise ApiError(409, "Could not identify one Stage 1 Character Prompt input.")
        stages.check_editable(settings, self.root, 1, ids[0])
        if not any("rigged glb" in (n.get("title") or "").lower() for n in stages.workflow_nodes(last)):
            raise ApiError(409, f"Stage {final_stage} must export a rigged GLB.")
        fingerprint = hashlib.sha256()
        fingerprint.update(str(master).encode("utf-8"))
        for path in files.values():
            fingerprint.update(hashlib.sha256(path.read_bytes()).digest())
        return {"signature": fingerprint.hexdigest(), "promptNode": ids[0],
                "settings": [settings[k] for k in ("comfy_path", "comfy_url", "workflows_folder", "master_workflow")]}

    def roster(self):
        source = self.root / "settings" / "advisor_roster.json"
        try:
            rows = json.loads(source.read_text(encoding="utf-8"))
            if not isinstance(rows, list) or not rows:
                raise ValueError("the roster is empty")
            keys = set()
            for row in rows:
                key, name, prompt = (row[k] for k in ("key", "name", "prompt"))
                if not re.fullmatch("[a-z][a-z_]{0,50}", key) or key in keys:
                    raise ValueError(f"invalid or duplicate character key: {key}")
                if not name.strip() or not prompt.strip():
                    raise ValueError(f"missing name or prompt: {key}")
                keys.add(key)
            return rows
        except (OSError, TypeError, ValueError, KeyError, AttributeError) as error:
            raise ApiError(409, f"Could not load the Advisor roster: {error}") from None

    def update_prompt(self, body):
        # This updates only the source roster, never self.plan["entries"] or a character folder.
        key, value, original = body.get("key"), body.get("prompt"), body.get("original")
        if not isinstance(value, str) or not value.strip() or len(value) > PROMPT_MAX:
            raise ApiError(400, f"Enter a character prompt of 1 to {PROMPT_MAX} characters.")
        value = value.strip()
        rows = self.roster()
        row = next((r for r in rows if r["key"] == key), None)
        if row is None:
            raise ApiError(404, "This character was not found in the Advisor roster.")
        if row["prompt"] != original and row["prompt"] != value:
            raise ApiError(409, "This prompt changed in another window. Reload it before saving.")
        if row["prompt"] != value:
            path = self.root / "settings" / "advisor_roster.json"
            temp = path.with_suffix(".json.tmp")
            row["prompt"] = value
            temp.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            characters.replace_with_retry(temp, path)
        return self.snapshot()

    def completed(self, folder):
        directory = characters.find(self.root, folder)
        data = characters.read_character(directory) if directory else None
        return bool(data and latest_rig_record(directory, data))

    def adopt_current_workflow(self, workflow):
        """Keep the queue order and finished results; never mix stage handoffs across workflows."""
        if workflow == self.plan["workflow"]:
            return False
        queued_at = runner.now_iso()
        token = secrets.token_hex(4)
        date = datetime.now().strftime("%Y%m%d")
        for row in self.plan["entries"]:
            if row["status"] not in {"pending", "working"}:
                continue
            if (row["status"] == "working" or row.get("stage")
                    or characters.find(self.root, row.get("folder")) is not None):
                # Older output folders remain accessible in Studio. The unfinished
                # character restarts with clean inputs and the current prompt node.
                row["folder"] = f"{date}_Advisor_{row['key']}_{token}"
                row["status"] = "pending"
                row["statusAt"] = queued_at
                row.pop("stage", None)
                row.pop("error", None)
        self.plan["workflow"] = workflow
        return True

    def control(self, body, settings):
        with self.lock:
            if self.load_error:
                raise ApiError(409, self.load_error)
            action = body.get("action")
            if action == "prompt":
                return self.update_prompt(body)
            status = self.plan["status"] if self.plan else "idle"
            if action == "start":
                if self.worker is not None or status in {"running", "pausing", "stopping"}:
                    raise ApiError(409, "The Advisor queue is already active.")
                if runner.snapshot()["active"]:
                    raise ApiError(409, "Stop the current character run before starting the Advisor queue.")
                if launch.restarting() or not launch.is_online(settings["comfy_url"]):
                    raise ApiError(409, "Start ComfyUI before running the Advisor queue.")
                mode = body.get("mode")
                if mode not in ("missing", "update"):
                    raise ApiError(400, "Choose Create missing or Update all.")
                resume = not body.get("newBatch") and (
                    status == "paused" or (
                        status == "stopped" and mode == self.plan["mode"] and any(
                            r["status"] in {"pending", "working"} for r in self.plan["entries"]
                        )
                    )
                )
                if status == "paused" and not resume:
                    raise ApiError(409, "Stop the paused queue before starting a new batch.")
                workflow = self.workflow(settings)
                adopted_workflow = resume and self.adopt_current_workflow(workflow)
                if not resume:
                    previous = self.plan or {}
                    latest = previous.get("latest", {})
                    results = {}
                    queued_at = runner.now_iso()
                    token = secrets.token_hex(4)
                    date = datetime.now().strftime("%Y%m%d")
                    rows = []
                    for row in self.roster():
                        key = row["key"]
                        existing = self.completed(latest.get(key))
                        if existing:
                            results[key] = self.latest_result(key, previous)
                        skip = mode == "missing" and existing
                        rows.append({**row, "folder": latest[key] if skip else f"{date}_Advisor_{key}_{token}",
                                     "status": "skipped" if skip else "pending", "statusAt": queued_at,
                                     "isUpdate": existing})
                    self.plan = {"mode": mode, "workflow": workflow, "entries": rows,
                                 "latest": latest, "latestResults": results}
                self.phase("running", "Resuming with the current workflow." if adopted_workflow
                           else "Running the Advisor roster.")
                self.save()
                if self.worker is None:
                    self.worker = threading.Thread(target=self.work, args=(dict(settings),),
                                                   daemon=True, name="advisor-roster")
                    self.worker.start()
            elif action == "pause" and status == "running":
                self.phase("pausing", "Pausing after the current stage.")
                self.save()
            elif action == "stop" and status in {"running", "pausing", "paused"}:
                self.phase("stopping" if self.worker else "stopped", "Stopping the queue; completed stages are kept.")
                self.save()
                if self.owns_run:
                    runner.stop()
            else:
                raise ApiError(409, "That control is not available in the current queue state.")
            return self.snapshot()

    def prepare(self, row):
        directory = characters.output_dir(self.root) / row["folder"]
        with characters.LOCK:
            directory.mkdir(parents=True, exist_ok=True)
            data = characters.read_character(directory)
            if data is None:
                if (directory / characters.CHARACTER_FILE).exists():
                    raise RuntimeError("The saved character record cannot be read.")
                data = {"name": row["name"], "folder": row["folder"], "created": runner.now_iso(),
                        "advisorKey": row["key"], "inputs": {"1": {
                            str(self.plan["workflow"]["promptNode"]): row["prompt"]}}, "stages": {}}
                characters.write_character(directory, data)
            if data.get("advisorKey") != row["key"]:
                raise RuntimeError("The saved folder does not belong to this roster character.")
        return directory, data

    def dispatch(self, settings, directory, number):
        # Hold our lock only through submission to the existing runner, not through inference.
        current = runner.start(self.root, settings, "one", number, directory=directory)
        self.owns_run = True
        return current

    def work(self, settings):
        try:
            while True:
                with self.lock:
                    status = self.plan["status"]
                    if status in {"stopping", "pausing", "paused"}:
                        if status == "stopping":
                            self.phase("stopped", "Stopped. Press Start to resume.")
                        elif status == "pausing":
                            self.phase("paused", "Paused. You can run stages for another character, then press Resume to continue the batch.")
                        return
                    row = next((r for r in self.plan["entries"] if r["status"] in {"pending", "working"}), None)
                    if row is None:
                        failures = sum(r["status"] == "failed" for r in self.plan["entries"])
                        msg = f"Roster finished with {failures} failed character(s)." if failures else "Roster complete."
                        self.phase("finished", msg)
                        return
                    if self.workflow(settings) != self.plan["workflow"]:
                        raise RuntimeError("Workflow changed between stages. Press Resume to use the current workflow.")
                    if launch.restarting() or not launch.is_online(settings["comfy_url"]):
                        raise RuntimeError("ComfyUI is offline. Start it and press Resume.")
                    code, queue = runner._request(settings["comfy_url"], "GET", "/queue")
                    if code != 200 or not isinstance(queue, dict):
                        raise RuntimeError("ComfyUI queue status is unavailable.")
                    if queue.get("queue_running") or queue.get("queue_pending"):
                        self.plan["message"] = "Waiting for ComfyUI's existing jobs to finish."
                        idle_wait = True
                    else:
                        idle_wait = False
                        directory, data = self.prepare(row)
                        final_stage = max(stages.stage_files(settings, self.root)[2])
                        def stage_done(n):
                            record = characters.stage_record(data, n) or {}
                            if record.get("status") != "done":
                                return False
                            if final_stage == 11 and n == 10:
                                # Legacy Stage 10 was the rig, not the required rebaked mesh.
                                return any(Path(item.get("file", "")).name.startswith(
                                               ("Character_Mesh_50K_Rebaked_", "Character_Mesh_30K_Rebaked_"))
                                           and stages.inside(directory, item["file"]) is not None
                                           for rows in (record.get("outputs") or {}).values() for item in rows)
                            return True
                        number = next((n for n in range(1, final_stage + 1) if not stage_done(n)), None)
                        if number is None:
                            row["stage"] = final_stage
                            final = characters.stage_record(data, final_stage)
                            if rigged_glb(directory, final):
                                stamp = final.get("finished") or runner.now_iso()
                                outcome = "updated" if row.get("isUpdate") else "finished"
                                row.update(status="done", statusAt=stamp)
                                self.plan["latest"][row["key"]] = directory.name
                                self.plan.setdefault("latestResults", {})[row["key"]] = {"status": outcome, "at": stamp}
                            else:
                                row.update(status="failed", statusAt=runner.now_iso(),
                                           error=f"Stage {final_stage} did not save a valid rigged GLB.")
                            self.save()
                            continue
                        row.update(status="working", stage=number, statusAt=runner.now_iso())
                        self.plan["message"] = f"{row['name']}: Stage {number} of {final_stage}."
                        self.save()
                        self.dispatch(settings, directory, number)
                if idle_wait:
                    time.sleep(1)
                    continue
                while runner.snapshot()["active"]:
                    time.sleep(0.25)
                with self.lock:
                    self.owns_run = False
                    if self.plan["status"] == "stopping":
                        continue
                    data = characters.read_character(directory)
                    record = characters.stage_record(data or {}, number) or {}
                    if record.get("status") != "done":
                        error = record.get("error") or runner.snapshot()["message"] or "Stage did not finish."
                        if (not launch.is_online(settings["comfy_url"])
                                or "Hand review:" in error
                                or error.startswith(("ComfyUI stopped answering", "ComfyUI lost the stage ticket", "Internal error:"))):
                            raise RuntimeError(error)
                        row.update(status="failed", statusAt=record.get("finished") or runner.now_iso(), error=error)
                    self.save()
        except Exception as error:
            traceback.print_exc()
            with self.lock:
                if self.plan["status"] == "stopping":
                    self.phase("stopped", "Stopped. Press Start to resume.")
                else:
                    self.phase("paused", f"Paused: {error}")
        finally:
            with self.lock:
                self.owns_run = False
                self.worker = None
                if self.plan["status"] == "stopping":
                    self.phase("stopped", "Stopped. Press Start to resume.")
                self.save()

