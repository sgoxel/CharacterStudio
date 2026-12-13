"""Character Studio v2: local web server (standard library only).

Started by launcher\\Start-Studio.ps1, or by hand:
    python -B -X utf8 -s server/app.py [--port N]
Listens on 127.0.0.1 only. Routes: see docs/README.md.
"""
import sys

sys.dont_write_bytecode = True  # never write __pycache__ into the Studio folder

import argparse
import json
import math
import re
import tempfile
import shutil
import subprocess
import traceback
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE)]

import os  # noqa: E402
import time  # noqa: E402
from comfyui import launch  # noqa: E402
import characters  # noqa: E402
from advisor_queue import AdvisorQueue  # noqa: E402
import runner  # noqa: E402
import settings_store  # noqa: E402
import stages  # noqa: E402

STARTED = time.time()  # the launcher restarts an older server after an update (compares with file times)
from characters import ApiError as HttpError  # noqa: E402  (status + message, answered as JSON)

APP_NAME = "character-studio-v2"
VERSION = 1
MAX_BODY = 64 * 1024
STREAM_BUFFER = 1024 * 1024  # files are sent in 1 MB pieces (200 MB+ models are not read into memory)
WEB = ROOT / "web"
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".svg": "image/svg+xml",
    ".glb": "model/gltf-binary",
    ".wasm": "application/wasm",
    ".ico": "image/x-icon",
}


def log(message):
    try:
        print(f"{datetime.now().isoformat(timespec='seconds')} {message}", flush=True)
    except (OSError, ValueError):
        pass


def _whole_number(value, minimum=1):
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


DEPTH_CONTROL_FIELDS = (("strength", 0.0, 10.0), ("start_percent", 0.0, 1.0), ("end_percent", 0.0, 1.0))


def _depth_values(data):
    if not isinstance(data, dict):
        raise HttpError(400, "Provide Strength, Start and End.")
    values = {}
    for key, low, high in DEPTH_CONTROL_FIELDS:
        val = data.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not low <= val <= high or not math.isfinite(val):
            raise HttpError(400, f"{key.replace('_', ' ').capitalize()} must be between {low:g} and {high:g}.")
        values[key] = float(val)
    if values["start_percent"] > values["end_percent"]:
        raise HttpError(400, "Start must be less than or equal to End.")
    return values


def _stage1_depth_widget(graph):
    # Stable node in the canonical Character Creation workflow, not its Testing copy.
    nodes = [node for node in graph.get("nodes", []) if node.get("id") == 7134
             and node.get("type") == "ZImageFunControlnet"]
    if len(nodes) != 1:
        raise HttpError(409, "The Stage 1 Depth ControlNet node was not found in the active workflow.")
    node = nodes[0]
    named, ordered = node.get("widgets_values_named"), node.get("widgets_values")
    if not isinstance(named, dict) or not isinstance(ordered, list) or len(ordered) < 3:
        raise HttpError(409, "The Depth ControlNet widget format has changed.")
    return node


def _stage1_model_widget(graph):
    match = [node for node in graph.get("nodes", []) if node.get("id") == 2347
             and node.get("type") == "UNETLoader"]
    if len(match) != 1:
        raise HttpError(409, "The Stage 1 Z-Image loader was not found.")
    node = match[0]
    ordered, named = node.get("widgets_values"), node.get("widgets_values_named")
    if not isinstance(ordered, list) or not ordered or not isinstance(named, dict) or not isinstance(named.get("unet_name"), str):
        raise HttpError(409, "The Stage 1 Z-Image loader settings could not be read.")
    return node


def _stage1_model_name(graph):
    return _stage1_model_widget(graph)["widgets_values_named"]["unet_name"]


def _write_stage1_model(graph, model):
    node = _stage1_model_widget(graph)
    node["widgets_values_named"]["unet_name"] = model
    node["widgets_values"][0] = model


def _is_zimage_turbo(name):
    normalized = re.sub(r"[^a-z0-9]", "", name.casefold())
    return "zimage" in normalized and "turbo" in normalized


def _write_depth_values(graph, values):
    values = _depth_values(values)
    node = _stage1_depth_widget(graph)
    for index, (key, _low, _high) in enumerate(DEPTH_CONTROL_FIELDS):
        node["widgets_values_named"][key] = values[key]
        node["widgets_values"][index] = values[key]
    return values


class Handler(BaseHTTPRequestHandler):
    server_version = "CharacterStudioV2"
    sys_version = ""

    def log_message(self, format, *args):
        log(f"{self.address_string()} {format % args}")

    def log_request(self, code="-", size="-"):
        # Polls of the page (state, stages, run, images) answer 200 every few seconds; keep them out of the log.
        if self.command == "GET" and str(code) == "200":
            return
        super().log_request(code, size)

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")

    def _handle(self, method):
        self._started = False
        try:
            self._route(method, urlsplit(self.path).path)
        except HttpError as error:
            self._error(error.status, error.message)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # the viewer went away (Windows reports ConnectionAbortedError)
        except Exception as error:  # the server keeps running; the traceback goes to logs/server-error.log
            traceback.print_exc()
            if not self._started:
                self._error(500, f"Internal error: {error}")

    def _route(self, method, path):
        if path == "/":
            return self._get_only(method, lambda: self._file(WEB, "index.html"))
        if path.startswith("/web/"):
            return self._get_only(method, lambda: self._file(WEB, path[len("/web/"):]))
        if path.startswith("/files/output/"):
            return self._get_only(method, lambda: self._file(self._comfy_dir("output"), path[len("/files/output/"):]))
        if path.startswith("/files/input/"):
            return self._get_only(method, lambda: self._file(self._comfy_dir("input"), path[len("/files/input/"):]))
        if path.startswith("/files/preview/"):
            return self._get_only(method, lambda: self._preview_file(path[len("/files/preview/"):]))
        if path.startswith("/files/character/"):
            return self._get_only(method, lambda: self._file(characters.output_dir(ROOT),
                                                             path[len("/files/character/"):]))
        if path.startswith("/files/workflow/"):
            tab = path[len("/files/workflow/"):]
            opts = stages.tab_settings(self._settings(), tab)
            folder = (ROOT / opts["workflows_folder"]).resolve()
            return self._get_only(method, lambda: self._file(folder, opts["master_workflow"]))
        routes = {
            "/api/state": {"GET": self._state},
            "/api/settings": {"GET": self._get_settings, "POST": self._post_settings},
            "/api/settings/stage1-depth": {"GET": self._get_stage1_depth, "POST": self._post_stage1_depth},
            "/api/comfy/start": {"POST": self._comfy_start},
            "/api/comfy/restart": {"POST": self._comfy_restart},
            "/api/stages": {"GET": self._stages},
            "/api/characters": {"GET": self._list_characters, "POST": self._create_character},
            "/api/characters/open": {"POST": self._open_character},
            "/api/character/input": {"POST": self._save_input},
            "/api/character/prompt": {"POST": self._save_prompt},
            "/api/character/align": {"POST": self._save_align},
            "/api/character/mpfb": {"POST": self._mpfb_editor},
            "/api/advisor": {"POST": self._advisor_control},
            "/api/run": {"GET": self._get_run, "POST": self._start_run},
            "/api/run/stop": {"POST": self._stop_run},
            "/api/run/pause": {"POST": self._pause_run},
            "/api/run/stage-stop": {"POST": self._stop_stage},
        }
        methods = routes.get(path)
        if methods is None:
            raise HttpError(404, "Not found.")
        handler = methods.get(method)
        if handler is None:
            raise HttpError(405, "Method not allowed for this address.")
        # Serialize conflicting writes with roster ownership/dispatch, even between prompts.
        if method == "POST" and path not in {"/api/advisor", "/api/comfy/start"}:
            with self.server.advisor.lock:
                if self.server.advisor.owns_runner():
                    raise HttpError(409, "Pause or stop the Advisor batch first. When it releases the runner, you can run stages manually.")
                handler()
        else:
            handler()

    def _get_only(self, method, action):
        if method != "GET":
            raise HttpError(405, "Method not allowed for this address.")
        action()

    # ----- responses -----

    def _begin(self, status, content_type, length):
        self._started = True
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()

    def _json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._begin(status, "application/json; charset=utf-8", len(body))
        self.wfile.write(body)

    def _error(self, status, message):
        if not self._started:
            self._json(status, {"ok": False, "error": message})

    def _file(self, base, relative):
        if "\0" in relative:
            raise HttpError(404, "Not found.")
        target = stages.inside(base, unquote(relative))
        if target is None:
            raise HttpError(403, "Forbidden.")
        if not target.is_file():
            raise HttpError(404, "Not found.")
        content_type = CONTENT_TYPES.get(target.suffix.lower(), "application/octet-stream")
        with open(target, "rb") as handle:
            self._begin(200, content_type, os.fstat(handle.fileno()).st_size)
            shutil.copyfileobj(handle, self.wfile, STREAM_BUFFER)

    def _preview_file(self, name):
        if not stages.is_preview_file(name):
            raise HttpError(404, "3D preview not found.")
        self._file(self._comfy_dir("temp"), name)

    # ----- helpers -----

    def _settings(self):
        settings, _warning = settings_store.load(ROOT)
        return settings

    def _comfy_dir(self, folder):
        return Path(self._settings()["comfy_path"]) / folder

    def _read_body(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise HttpError(400, "Invalid Content-Length.") from None
        if length < 0:
            raise HttpError(400, "Invalid Content-Length.")
        if length > MAX_BODY:
            raise HttpError(413, "The request body is too large.")
        raw = self.rfile.read(length) if length else b""
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise HttpError(400, "The request body must be JSON.") from None
        if not isinstance(body, dict):
            raise HttpError(400, "The request body must be a JSON object.")
        return body

    def _current(self, settings):
        """(directory, data) of the current character, raising 409 when there is none."""
        directory, data = characters.current(ROOT, settings)
        if directory is None:
            raise HttpError(409, "Create or open a character first.")
        return directory, data

    def _no_run(self):
        if runner.snapshot()["active"]:
            raise HttpError(409, "A run is active. Stop it before changing the character.")

    # ----- API: state, settings, ComfyUI -----

    def _state(self):
        settings = self._settings()
        directory, data = characters.current(ROOT, settings)
        character = {"folder": directory.name, "name": data.get("name") or directory.name} if directory else None
        self._json(200, {"advisor": self.server.advisor.snapshot(), "app": APP_NAME, "version": VERSION, "pid": os.getpid(), "startedUnix": STARTED,
                         "comfy": launch.snapshot(settings["comfy_url"]),
                         "character": character, "run": runner.snapshot()})

    def _get_settings(self):
        self._json(200, self._settings())

    def _post_settings(self):
        update = self._read_body()
        try:
            clean = settings_store.validate(update)
        except settings_store.SettingsError as error:
            raise HttpError(400, str(error)) from None
        try:
            merged = settings_store.update(ROOT, clean)
        except OSError as error:
            raise HttpError(500, f"The settings could not be saved: {error}") from None
        note = None
        if merged["port"] != self.server.running_port:
            note = ("Saved. The new port is used the next time the Studio server starts "
                    "(CLICK_HERE_TO_START.bat).")
        self._json(200, {"ok": True, "settings": merged, "note": note})

    def _stage1_paths(self):
        settings = stages.tab_settings(self._settings(), "creation")
        folder = (ROOT / settings["workflows_folder"]).resolve()
        master = folder / settings["master_workflow"]
        return master, master.with_name(f"{master.stem}_Stage001.json")

    @staticmethod
    def _read_stage1_depth(path):
        try:
            data = path.read_bytes()
            graph = json.loads(data)
        except (OSError, ValueError):
            raise HttpError(409, "The active Character Creation workflow could not be read.") from None
        node = _stage1_depth_widget(graph)
        try:
            values = _depth_values(node["widgets_values_named"])
        except HttpError:
            raise HttpError(409, "The active Depth ControlNet widget has invalid values.") from None
        return data, graph, values

    def _stage1_model_catalog(self):
        try:
            status, spec = runner._request(self._settings()["comfy_url"], "GET", "/object_info/UNETLoader", timeout=4)
            if status != 200:
                return []
            installed = spec["UNETLoader"]["input"]["required"]["unet_name"][0]
        except (runner.ComfyError, TypeError, KeyError, IndexError):
            return []
        return sorted({n for n in installed if isinstance(n, str) and _is_zimage_turbo(n)}, key=str.casefold)

    def _get_stage1_depth(self):
        master, _generated = self._stage1_paths()
        _, graph, values = self._read_stage1_depth(master)
        self._json(200, {"ok": True, "values": values, "model": _stage1_model_name(graph),
                         "models": self._stage1_model_catalog()})

    def _post_stage1_depth(self):
        body = self._read_body()
        values = _depth_values(body)
        run = runner.snapshot()
        if run.get("active") and 1 in run.get("stages", []):
            raise HttpError(409, "Wait for the current Stage 1 run to finish before saving.")
        master, generated = self._stage1_paths()
        original, graph, current = self._read_stage1_depth(master)
        node = _stage1_depth_widget(graph)
        ordered = [values[key] for key, _low, _high in DEPTH_CONTROL_FIELDS]
        previous_model = _stage1_model_name(graph)
        model = body.get("model", previous_model)
        if not isinstance(model, str) or (model != previous_model and model not in self._stage1_model_catalog()):
            raise HttpError(400, "Choose an installed Z-Image Turbo model from the list.")
        if values != current or node["widgets_values"][:3] != ordered or model != previous_model:
            _write_depth_values(graph, values)
            _write_stage1_model(graph, model)
            graph["revision"] = int(graph.get("revision") or 0) + 1
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=master.parent,
                                                  prefix=".stage1-depth-", suffix=".tmp", delete=False) as fh:
                    temporary = Path(fh.name)
                    json.dump(graph, fh, indent=1, ensure_ascii=False)
                if master.read_bytes() != original:
                    raise HttpError(409, "The workflow was just changed elsewhere. Reload Settings and try again.")
                characters.replace_with_retry(temporary, master)
            except OSError as error:
                raise HttpError(500, f"The workflow could not be saved: {error}") from None
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        for _ in range(20):
            try:
                _, generated_graph, applied = self._read_stage1_depth(generated)
                if applied == values and _stage1_model_name(generated_graph) == model:
                    self._json(200, {"ok": True, "values": values, "model": model, "applied": True})
                    return
            except HttpError:
                pass
            time.sleep(0.25)
        self._json(200, {"ok": True, "values": values, "model": model, "applied": False})

    def _comfy_start(self):
        try:
            comfy = launch.request_start(self._settings(), ROOT)
        except launch.LaunchError as error:
            raise HttpError(400, str(error)) from None
        self._json(200, {"ok": True, "comfy": comfy})

    def _comfy_restart(self):
        if runner.snapshot()["active"]:
            raise HttpError(409, "A run is active. Stop it before restarting ComfyUI.")
        try:
            comfy = launch.request_restart(self._settings(), ROOT)
        except launch.LaunchError as error:
            raise HttpError(400, str(error)) from None
        self._json(200, {"ok": True, "comfy": comfy})

    def _stages(self):
        settings = self._settings()
        _directory, data = characters.current(ROOT, settings)
        result = stages.read_tab_stages(settings, ROOT, data)
        result["wardrobes"] = []
        if result["master"] == stages.TAB_WORKFLOWS["creation"]:
            for item in characters.list_characters(ROOT):
                if not {14,15,16}.issubset(item["done"]):
                    continue
                try:
                    _, _, files = runner.wardrobe_files(ROOT, settings, item["folder"])
                except (HttpError, OSError):
                    continue
                result["wardrobes"].append(dict(item, files=files))
        self._json(200, result)

    # ----- API: characters -----

    def _list_characters(self):
        settings = self._settings()
        current = settings.get("current_character")
        items = characters.list_characters(ROOT)
        if current and not any(item["folder"] == current for item in items):
            current = None
        self._json(200, {"current": current, "characters": items})

    def _create_character(self):
        body = self._read_body()
        self._no_run()
        directory, data = characters.create(ROOT, body.get("name"))
        settings_store.update(ROOT, {"current_character": directory.name})
        self._json(200, {"ok": True, "character": data})

    def _open_character(self):
        body = self._read_body()
        self._no_run()
        directory = characters.find(ROOT, body.get("folder"))
        if directory is None:
            raise HttpError(404, "Character not found.")
        data = characters.read_character(directory)
        settings_store.update(ROOT, {"current_character": directory.name})
        self._json(200, {"ok": True, "character": data})

    def _save_input(self):
        body = self._read_body()
        stage_number, node = body.get("stage"), body.get("node")
        if isinstance(node, str) and node.isdecimal():
            node = int(node)
        value = body.get("value")
        if not _whole_number(stage_number) or not _whole_number(node):
            raise HttpError(400, "stage and node must be whole numbers.")
        if value is not None and not isinstance(value, str):
            raise HttpError(400, "value must be text.")
        settings = self._settings()
        directory, _data = self._current(settings)
        self._no_run()
        stages.check_editable(settings, ROOT, stage_number, node)
        data = characters.set_input(directory, stage_number, node, value)
        self._json(200, {"ok": True, "stage": stage_number, "node": node,
                         "value": (data.get("inputs") or {}).get(str(stage_number), {}).get(str(node))})

    def _save_prompt(self):
        body = self._read_body()
        tab, stage, key, value = (body.get(k) for k in ("tab", "stage", "key", "value"))
        if not isinstance(tab, str) or tab not in stages.TAB_WORKFLOWS:
            raise HttpError(400, "Choose a valid workflow tab.")
        if not _whole_number(stage) or not isinstance(key, str):
            raise HttpError(400, "Choose a stage and prompt field.")
        if "value" not in body or (value is not None and
                                    (not isinstance(value, str) or len(value) > 24000)):
            raise HttpError(400, "Prompt must be text (up to 24,000 characters), or null to restore.")
        settings = self._settings()
        opts = stages.tab_settings(settings, tab)
        master = opts["master_workflow"]
        if tab == "creation" and stages.prompts_save_to_workflow(master, stage):
            if value is None:
                raise HttpError(400, "Enter prompt text to save to the workflow JSON.")
            return self._save_master_prompt(opts, stage, key, value, body.get("expected"))
        directory, data = self._current(settings)
        if body.get("folder") != directory.name:
            raise HttpError(409, "The open project changed. Reopen it before saving.")
        self._no_run()
        workflow, _path = stages.load_stage(opts, ROOT, stage)
        fields = {item["key"]: item for item in stages.project_prompt_inputs(workflow, master, stage, data)}
        if key not in fields:
            raise HttpError(400, "This text is not a prompt widget in the current workflow.")
        row = fields[key]
        if body.get("expected") != row["text"] or body.get("overridden") is not row["overridden"]:
            raise HttpError(409, "This prompt changed. Reload the project before saving.")
        characters.set_workflow_prompt(directory, master, stage, key, value)
        self._json(200, {"ok": True, "text": row["default"] if value is None else value,
                         "overridden": value is not None})

    def _save_master_prompt(self, opts, stage, key, value, expected):
        self._no_run()
        workflow, _ = stages.load_stage(opts, ROOT, stage)
        master_name = opts["master_workflow"]
        fields = {row["key"]: row for row in stages.project_prompt_inputs(workflow, master_name, stage, None)}
        if key not in fields:
            raise HttpError(400, "This text is not an editable prompt in this stage.")
        if fields[key]["text"] != expected:
            raise HttpError(409, "This prompt changed elsewhere. Reload before saving.")
        master = (ROOT / opts["workflows_folder"]).resolve() / master_name
        original = master.read_bytes()
        graph = json.loads(original)
        node_id, field = key.split("/", 1)
        node = next((n for n in graph.get("nodes", []) if str(n.get("id")) == node_id), {})
        named = node.get("widgets_values_named") or {}
        values = node.get("widgets_values") or []
        if field not in named:
            raise HttpError(409, "The active master prompt widget has changed.")
        index = list(named).index(field)
        if index >= len(values) or values[index] != expected or named[field] != expected:
            raise HttpError(409, "The active master prompt changed. Reload before saving.")
        if value != expected:
            named[field] = values[index] = value
            graph["revision"] = int(graph.get("revision") or 0) + 1
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=master.parent,
                                                  prefix=".prompt-", suffix=".tmp", delete=False) as fh:
                    temporary = Path(fh.name)
                    json.dump(graph, fh, ensure_ascii=False, indent=1)
                if master.read_bytes() != original:
                    raise HttpError(409, "The workflow changed elsewhere. Reload before saving.")
                characters.replace_with_retry(temporary, master)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        for _ in range(20):
            try:
                stage_graph, _ = stages.load_stage(opts, ROOT, stage)
                rows = stages.project_prompt_inputs(stage_graph, master_name, stage, None)
                if any(r["key"] == key and r["text"] == value for r in rows):
                    return self._json(200, {"ok": True, "text": value, "overridden": False, "applied": True})
            except (OSError, ValueError, HttpError):
                pass
            time.sleep(.25)
        self._json(200, {"ok": True, "text": value, "overridden": False, "applied": False})

    def _save_align(self):
        body = self._read_body()
        stage_number, node = body.get("stage"), body.get("node")
        if isinstance(node, str) and node.isdecimal():
            node = int(node)
        if not _whole_number(stage_number) or not _whole_number(node):
            raise HttpError(400, "stage and node must be whole numbers.")
        values = characters.align_values(body.get("values"))  # 400 with the field and its range
        settings = self._settings()
        directory, _data = self._current(settings)
        self._no_run()
        stages.check_align(settings, ROOT, stage_number, node)
        characters.set_align(directory, stage_number, node, values)
        self._json(200, {"ok": True, "values": values})

    def _mpfb_editor(self):
        body = self._read_body()
        action = body.get("action")
        if action not in ("open", "use", "stock"):
            raise HttpError(400, "Choose open, use, or stock for the MPFB editor.")
        self._no_run()
        directory, _data = self._current(self._settings())
        if body.get("character") != directory.name:
            raise HttpError(409, "The open character changed. Refresh before using MPFB.")
        workflow, _path = stages.load_stage(self._settings(), ROOT, 26)
        nodes = stages.workflow_nodes(workflow)
        loader = next((node for node in nodes if node.get("title") == "INPUT : Native MPFB editor project"
                       and node.get("type") == "PrimitiveStringMultiline"), None)
        painter = next((node for node in nodes if node.get("type") == "CharacterStudioReferencePaint"
                        and any(i.get("name") == "mpfb_native_project" for i in node.get("inputs", []))), None)
        if loader is None or painter is None:
            raise HttpError(409, "The active Stage 26 workflow has no MPFB editor.")
        stages.check_editable(self._settings(), ROOT, 26, loader["id"])
        config = json.loads(painter["widgets_values_named"]["mpfb_shape_trial"])["native_mpfb"]
        editor_path = directory / "Stage026" / "MPFB_Editable.blend"
        if not editor_path.resolve().is_relative_to(directory.resolve()):
            raise HttpError(403, "The editor project must stay in this character's folder.")
        if action == "open":
            editors = self.server.__dict__.setdefault("mpfb_editors", {})
            for path, process in list(editors.items()):
                if process.poll() is not None:
                    del editors[path]
            if editor_path in editors:
                self._json(200, {"ok":True, "alreadyOpen":True})
                return
            template = Path(config["template"])
            blender = Path(config["blender"])
            if not template.is_file() or not blender.is_file():
                raise HttpError(404, "The configured editable MPFB template or Blender executable was not found.")
            editor_path.parent.mkdir(parents=True, exist_ok=True)
            if not editor_path.exists():
                shutil.copyfile(template, editor_path)
            try:
                editors[editor_path] = subprocess.Popen(
                    [str(blender), "--disable-autoexec", str(editor_path)],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            except OSError as error:
                raise HttpError(500, f"Could not open Blender: {error}") from None
        elif action == "use":
            if not editor_path.is_file():
                raise HttpError(404, "Open the MPFB editor and save the body first.")
            characters.set_input(directory, 26, loader["id"], editor_path.as_posix())
        else:
            characters.set_input(directory, 26, loader["id"], None)
        self._json(200, {"ok":True})

    # ----- API: runs -----

    def _advisor_control(self):
        body = self._read_body()
        with self.server.advisor.lock:
            self._json(200, self.server.advisor.control(body, self._settings()))

    def _get_run(self):
        if self.server.advisor.owns_runner():
            # A roster character is not the character open in the editor.
            self._json(200, {"active": False, "steps": [], "message": ""})
        else:
            self._json(200, runner.snapshot())

    def _start_run(self):
        body = self._read_body()
        mode = body.get("mode")
        if mode == "selection":
            selection = body.get("stages")
            if not isinstance(selection, list) or not selection or not all(_whole_number(i) for i in selection):
                raise HttpError(400, "Select valid stage numbers.")
            settings = stages.tab_settings(self._settings(), body.get("tab"))
            if body.get("master") != settings.get("master_workflow"):
                raise HttpError(409, "The workflow changed. Refresh before running.")
            if "character" in body and body["character"] != settings.get("current_character"):
                raise HttpError(409, "The open character changed. Refresh before running.")
            if body.get("tab") == "creation" and 1 in selection:
                master, generated = self._stage1_paths()
                _, saved_graph, requested = self._read_stage1_depth(master)
                _, live_graph, active = self._read_stage1_depth(generated)
                if active != requested or _stage1_model_name(saved_graph) != _stage1_model_name(live_graph):
                    raise HttpError(409, "Stage 1 is refreshing its saved workflow settings. Try again in a moment.")
            snapshot = runner.start(ROOT, settings, mode, selection, wardrobe=body.get("wardrobe"),
                                    asset_name=body.get("assetName"), asset_product=body.get("assetProduct"))
            self._json(200, {"ok": True, "run": snapshot})
            return
        if mode not in runner.MODES:
            raise HttpError(400, "mode must be one, from or all.")
        stage_number = None
        if mode != "all":
            stage_number = body.get("stage")
            if not _whole_number(stage_number):
                raise HttpError(400, "stage must be a whole number from 1.")
        snapshot = runner.start(ROOT, self._settings(), mode, stage_number)
        self._json(200, {"ok": True, "run": snapshot})

    def _stop_run(self):
        stopping = runner.stop()
        self._json(200, {"ok": True, "stopping": stopping})

    def _pause_run(self):
        body = self._read_body()
        if not isinstance(body.get("paused"), bool):
            raise HttpError(400, "paused must be true or false.")
        runner.pause(body["paused"])
        self._json(200, {"ok": True, "run": runner.snapshot()})

    def _stop_stage(self):
        body = self._read_body()
        if not _whole_number(body.get("stage")):
            raise HttpError(400, "stage must be a whole number from 1.")
        runner.stop_stage(body["stage"])
        self._json(200, {"ok": True, "run": runner.snapshot()})


def main():
    parser = argparse.ArgumentParser(description="Character Studio v2 server")
    parser.add_argument("--port", type=int, help="override the port from settings/settings.json")
    args = parser.parse_args()
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    settings, warning = settings_store.load(ROOT)
    if warning:
        log(f"Settings warning: {warning}")
    port = settings["port"] if args.port is None else args.port
    if not 1024 <= port <= 65535:
        parser.error("--port must be from 1024 to 65535")
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError as error:
        print(f"Port {port} could not be opened: {error}", file=sys.stderr, flush=True)
        return 1
    server.running_port = port
    runner.recover(ROOT)
    server.advisor = AdvisorQueue(ROOT)
    log(f"Character Studio v2 listening on http://127.0.0.1:{port}/ (folder {ROOT})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
