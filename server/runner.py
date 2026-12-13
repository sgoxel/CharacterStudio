"""Runs of Character Studio v2: stages of the current character sent to ComfyUI (API2.md, "Running a stage").

One run at a time, in one background thread. For each stage: the workflow is converted to an API prompt
(workflow_api.to_prompt), loader inputs are fed from the character's earlier results, the prompt is queued
with POST /prompt and polled until its history says it finished. Results are copied into the character
folder and recorded in character.json. Stop interrupts ComfyUI and ends the run with the stage "stopped".
HTTP uses the standard library; live progress uses ComfyUI's bundled aiohttp WebSocket client.
ComfyUI is reached without any proxy.
"""
import json
import math
import shutil
import secrets
import struct
import subprocess
import threading
import time
import traceback
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import characters
import latest_output
import stages
import workflow_api
from characters import ApiError, output_dir
from comfyui import launch

CLIENT_ID = "character-studio-v2"
CHARACTER_SUBFOLDER = "CharacterStudio-v2"
POLL_SECONDS = 2.0
MISSES_LIMIT = 15  # consecutive failed polls (about 30 s) before the stage is failed
ERROR_TEXT_LIMIT = 600
LOADER_TEXT = {"PrimitiveStringMultiline", "PrimitiveString"}
MODEL_LOADERS = {"Load3DAdvanced", "Load3D"}
GEOMETRY_LOADER = "CharacterStudioGeometryCheckpointFile"
GEOMETRY_SUFFIX = ".csgeo.pt"
NATIVE_MESH_SUFFIX = ".csmesh.pt"
NATIVE_CACHE_LOADERS = {
    "CharacterStudioLoadNativeMesh": NATIVE_MESH_SUFFIX,
    "CharacterStudioLoadVoxelColors": ".csvox.pt",
}
NATIVE_CACHE_DIR = "CharacterStudioCache"
HANDOFF_NODES = {"CharacterStudioHeadBodySplit"}
HANDOFF_FILES = (("head-1024.png", "head.png"), ("body-1024.png", "body.png"), ("split_info.json", "split_info.json"))
SPLIT_FOLDER = "advisor_head_body_split"
MODES = ("one", "from", "all")
NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))

_LOCK = threading.Lock()
_STATE = {"active": False, "mode": None, "stages": [], "current": None, "message": "", "run": None, "steps": []}


class StageError(Exception):
    """A stage failed; the message is shown to the user and kept in character.json."""

    def __init__(self, message, cancel_queue=False):
        super().__init__(message)
        self.message = message
        self.cancel_queue = cancel_queue


class ComfyError(Exception):
    """ComfyUI could not be reached or answered with something that is not JSON."""


class Run:
    def __init__(self, root, settings, directory, numbers, mode):
        self.root = root
        self.settings = settings
        self.directory = directory
        self.folder = directory.name
        self.numbers = numbers
        self.mode = mode
        self.roster = False
        self.wardrobe = None
        self.asset_name = None
        self.asset_product = None
        self.comfy_url = settings["comfy_url"].rstrip("/")
        self.object_info = None  # one live schema snapshot per queue, never across runs
        comfy = Path(settings["comfy_path"])
        self.comfy_output = comfy / "output"
        self.comfy_input = comfy / "input"
        self.comfy_temp = comfy / "temp"
        self.stop = threading.Event()
        self.prompt_id = None
        self.client_id = CLIENT_ID+"-"+secrets.token_hex(8)
        self.pending = list(numbers)
        self.latest_review = {}
        self.executing = None
        self.paused = False
        self.stage_stop = threading.Event()
        self.blocked_stage = None
        self.prompt = {}
        self.steps = []
        self.progress = {"connected": False}
        self.progress_stop = threading.Event()
        self.progress_ready = threading.Event()


# ----- small helpers -----

def now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def kind_of(name):
    suffix = Path(name).suffix.lower()
    if suffix in (".png", ".jpg", ".jpeg", ".webp"):
        return "image"
    if suffix in (".glb", ".gltf", ".obj", ".fbx"):
        return "model"
    if suffix in (".json", ".txt"):
        return "text"
    return "other"


def _request(comfy_url, method, path, body=None, timeout=10):
    """(HTTP status, parsed JSON or None). Raises ComfyError when ComfyUI cannot be reached."""
    data, headers = None, {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(comfy_url + path, data=data, method=method, headers=headers)
    try:
        with NO_PROXY.open(request, timeout=timeout) as response:
            status, raw = response.status, response.read()
    except urllib.error.HTTPError as error:
        status, raw = error.code, error.read()
    except (urllib.error.URLError, OSError, ValueError) as error:
        raise ComfyError(f"ComfyUI did not answer: {error}") from None
    try:
        parsed = json.loads(raw.decode("utf-8")) if raw else None
    except (UnicodeDecodeError, ValueError):
        parsed = None
    return status, parsed


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _object_info(run, refresh=False):
    if refresh or run.object_info is None:
        status, data = _request(run.comfy_url, "GET", "/object_info", timeout=30)
        if status != 200 or not isinstance(data, dict):
            raise StageError("ComfyUI returned no node list (/object_info).")
        run.object_info = data
    return run.object_info


def _interrupt(comfy_url, prompt_id):
    """Drop this prompt; only interrupt when it is the running ComfyUI job."""
    # Delete first, then use ComfyUI's targeted interrupt. This also covers a
    # prompt moving from waiting to running during cancellation.
    for path, body in (("/queue", {"delete": [prompt_id]}), ("/interrupt", {"prompt_id": prompt_id})):
        try:
            _request(comfy_url, "POST", path, body)
        except ComfyError:
            pass


def _copy(source, target, skip_same_size=False):
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if skip_same_size and target.is_file() and target.stat().st_size == source.stat().st_size:
            return
        shutil.copyfile(source, target)
    except OSError as error:
        raise StageError(f"{source.name} could not be copied for the next stage: {error}") from None


def _set_message(text):
    with _LOCK:
        _STATE["message"] = text


def _step_event(run, kind, data, stamp):
    """Update every node row; caller owns _LOCK."""
    if not run.steps:
        return
    group = run.steps[-1]
    prompt_id = data.get("prompt_id")
    if prompt_id and group["promptId"] and prompt_id != group["promptId"]:
        return
    if prompt_id:
        group["promptId"] = prompt_id
    rows = group["nodes"]

    def update(node_id, state, value=None, maximum=None, display=None):
        if node_id is None:
            return
        node_id = str(node_id)
        if node_id not in rows:
            node = run.prompt.get(str(display)) or {}
            rows[node_id] = {"id": node_id, "name": (node.get("_meta") or {}).get("title") or node.get("class_type") or "ComfyUI node",
                             "status": "pending", "percent": None}
        row = rows[node_id]
        if state == "running" and row["status"] in ("finished", "cached"):
            return
        percent = row.get("percent")
        if _is_number(value) and _is_number(maximum) and maximum > 0 and (maximum != 1 or value != 0):
            percent = round(max(0., min(100., 100.*value/maximum)), 1)
        if state in ("finished", "cached"):
            percent = 100.
        if row["status"] == "pending" and state != "cached":
            row["started"] = stamp
        changed = (state, percent, value, maximum) != (row["status"], row.get("percent"), row.get("value"), row.get("max"))
        if changed:
            row.update(status=state, percent=percent, lastProgressAt=stamp)
        if value is not None:
            row.update(value=value, max=maximum)
        if state in ("finished", "cached", "error", "stopped") and "finished" not in row:
            row["finished"] = stamp
        if state == "running":
            group["status"] = "running"

    if kind == "execution_cached":
        for node_id in data.get("nodes") or []:
            update(node_id, "cached")
    elif kind == "progress_state":
        for node_id, node in (data.get("nodes") or {}).items():
            if node.get("state") in ("running", "finished", "error"):
                update(node_id, node["state"], node.get("value"), node.get("max"), node.get("real_node_id") or node.get("display_node_id"))
    elif kind in ("executing", "progress", "executed"):
        update(data.get("node") or run.progress.get("nodeId"), "finished" if kind == "executed" else "running",
               data.get("value"), data.get("max"), data.get("display_node"))
    elif kind in ("execution_error", "execution_interrupted"):
        update(data.get("node_id") or run.progress.get("nodeId"), "error" if kind == "execution_error" else "stopped")


def _finish_steps(run, status):
    with _LOCK:
        if not run.steps:
            return
        group = run.steps[-1]
        group["status"] = status
        stamp = time.time()
        for row in group["nodes"].values():
            if row["status"] in ("pending", "running"):
                row.update(status="unreported" if status == "done" else "stopped", finished=stamp)


def _progress_event(run, event):
    """Keep ComfyUI progress for this run, independent of browser connections."""
    kind, data = event.get("type"), event.get("data") or {}
    if kind not in ("execution_start", "executing", "progress", "progress_state", "execution_error", "execution_interrupted", "execution_cached", "executed"):
        return
    stamp = time.time()
    with _LOCK:
        _step_event(run, kind, data, stamp)
        progress = run.progress
        prompt_id = data.get("prompt_id")
        if kind == "execution_start":
            run.progress = {"connected": True, "promptId": prompt_id, "lastProgressAt": stamp}
            return
        if prompt_id and prompt_id != progress.get("promptId"):
            if prompt_id != run.prompt_id:
                return
            progress.update(promptId=prompt_id, lastProgressAt=stamp)
        if not prompt_id and kind == "executing" and run.prompt_id:
            progress["promptId"] = run.prompt_id
        node_id = data.get("node")
        value, maximum = None, None
        finished = False
        if kind == "progress_state":
            states = data.get("nodes") or {}
            node_id = progress.get("nodeId")
            state = states.get(node_id)
            if not state or state.get("state") not in ("running", "finished"):
                running = [(key, item) for key, item in states.items() if item.get("state") == "running"]
                if not running:
                    return
                node_id, state = running[-1]
            value, maximum = state.get("value"), state.get("max")
            data = {**data, "display_node": state.get("real_node_id") or state.get("display_node_id")}
            finished = state.get("state") == "finished"
        elif kind == "progress":
            value, maximum = data.get("value"), data.get("max")
            node_id = node_id or progress.get("nodeId")
        elif kind in ("execution_error", "execution_interrupted"):
            progress["lastProgressAt"] = stamp
            progress["error"] = str(data.get("exception_message") or "Execution interrupted")[:ERROR_TEXT_LIMIT]
            return
        if node_id is None:
            return
        node_id = str(node_id)
        if node_id != progress.get("nodeId"):
            node = run.prompt.get(node_id) or run.prompt.get(str(data.get("display_node"))) or {}
            progress.update(nodeId=node_id, nodeName=(node.get("_meta") or {}).get("title") or node.get("class_type") or "ComfyUI node",
                            nodeStarted=stamp, nodePercent=None, value=None, max=None, lastProgressAt=stamp)
        if kind == "executing":
            return
        percent = None
        if _is_number(value) and _is_number(maximum) and maximum > 0:
            # Registry default 0/1 means this node has not supplied step progress.
            if maximum != 1 or value != 0:
                percent = round(max(0., min(100., 100.*value/maximum)), 1)
        if finished:
            percent = 100.
        if (percent, value, maximum) != (progress.get("nodePercent"), progress.get("value"), progress.get("max")):
            progress.update(nodePercent=percent, value=value, max=maximum, lastProgressAt=stamp)


def _watch_progress(run):
    import asyncio

    async def watch():
        import aiohttp  # already bundled with the ComfyUI portable Python
        from urllib.parse import urlsplit, urlunsplit
        url = urlsplit(run.comfy_url)
        address = urlunsplit(("wss" if url.scheme == "https" else "ws", url.netloc, url.path.rstrip("/")+"/ws", "clientId="+run.client_id, ""))
        async with aiohttp.ClientSession(trust_env=False) as session:
            while not run.progress_stop.is_set():
                try:
                    async with session.ws_connect(address, heartbeat=15, timeout=aiohttp.ClientWSTimeout(ws_close=2)) as socket:
                        with _LOCK:
                            run.progress.update(connected=True, connectionError=None)
                        run.progress_ready.set()
                        while not run.progress_stop.is_set():
                            try:
                                message = await socket.receive(timeout=1)
                            except asyncio.TimeoutError:
                                continue
                            if message.type == aiohttp.WSMsgType.TEXT:
                                _progress_event(run, json.loads(message.data))
                            elif message.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.CLOSING, aiohttp.WSMsgType.ERROR):
                                break
                except (aiohttp.ClientError, OSError, ValueError) as error:
                    with _LOCK:
                        run.progress["connectionError"] = str(error)[:ERROR_TEXT_LIMIT]
                finally:
                    with _LOCK:
                        run.progress["connected"] = False
                await asyncio.sleep(1)
    try:
        asyncio.run(watch())
    except Exception as error:
        with _LOCK:
            run.progress.update(connected=False, connectionError=str(error)[:ERROR_TEXT_LIMIT])


def _set_current(number, status, prompt_id, started):
    with _LOCK:
        _STATE["current"] = {"stage": number, "status": status, "promptId": prompt_id, "started": started, "comfyCheckedAt": time.time()}


def _stage_write(run, number, fields):
    def mutate(data):
        stages_map = data.setdefault("stages", {})
        record = stages_map.get(str(number)) if isinstance(stages_map.get(str(number)), dict) else {}
        record.update(fields)
        stages_map[str(number)] = record
    return characters.update(run.directory, mutate)


# ----- feeding inputs -----

def _source_file(run, data, source, title, directory=None):
    """(relative file name, absolute path) of the earlier result a loader input points to."""
    number = source.get("stage")
    record = characters.stage_record(data, number)
    if (record or {}).get("draftCheck", {}).get("valid") is False:
        raise StageError(f"Stage {number} rejected its draft pose. Generate a valid T-pose before continuing.")
    if (record or {}).get("sheetCheck", {}).get("valid") is False:
        raise StageError(f"Stage {number} rejected its turnaround sheet. Rerun it with a suitable draft before continuing.")
    if (record or {}).get("meshCheck", {}).get("valid") is False:
        raise StageError(f"Stage {number} produced a flat mesh. Rerun Stage {number} before continuing.")
    outputs = (record or {}).get("outputs") or {}
    entries = outputs.get(str(source.get("node"))) if isinstance(outputs, dict) else None
    entries = [entry for entry in entries or [] if isinstance(entry, dict) and isinstance(entry.get("file"), str)]
    chosen = next((entry for entry in entries if entry.get("slot") == source.get("slot")), None)
    chosen = chosen or (entries[0] if entries else None)
    path = stages.inside(directory or run.directory, chosen["file"]) if chosen else None
    if path is None or not path.is_file():
        raise StageError(f"Stage {number} has no result for '{title}'. Run Stage {number} first.")
    if run is not None and not stages.current_reference_file(run.settings["master_workflow"],number,chosen["file"]):
        raise StageError(f"Stage {number} has a previous reference. Rerun that stage for the current route.")
    return chosen["file"], path


def _feed_loader(run, title, source, api_node, data, directory=None):
    if api_node['class_type'] in LOADER_TEXT:
        text = stages.source_text(run.settings, run.root, data, source)
        if text is not None:
            api_node['inputs']['value'] = text
            return text
    relative, path = _source_file(run, data, source, title, directory)
    name = Path(relative).name
    stage_folder = Path(relative).parent.name
    node_type = api_node["class_type"]
    inputs = api_node["inputs"]
    if node_type == "LoadImageOutput":
        target = run.comfy_output / CHARACTER_SUBFOLDER / run.folder / stage_folder / name
        _copy(path, target, skip_same_size=True)
        value = f"{CHARACTER_SUBFOLDER}/{run.folder}/{stage_folder}/{name} [output]"
        inputs["image"] = value
        return value
    if node_type in NATIVE_CACHE_LOADERS:
        suffix = NATIVE_CACHE_LOADERS[node_type]
        if not name.endswith(suffix):
            raise StageError(f"'{title}' needs a native cache ({suffix}).")
        stat = path.stat()
        # ComfyUI maps these files into memory. Reuse a staged version without
        # overwriting the file while a previously loaded mesh still uses it.
        version = f"{stat.st_mtime_ns}-{stat.st_size}"
        target = stages.inside(run.comfy_output / NATIVE_CACHE_DIR,
                               str(Path(CHARACTER_SUBFOLDER) / run.folder / version / relative))
        if target is None:
            raise StageError(f"'{title}' has an invalid native cache path.")
        _copy(path, target, skip_same_size=True)
        value = str(target)
        inputs["filename"] = value
        return value
    if node_type == GEOMETRY_LOADER:
        target = Path(CHARACTER_SUBFOLDER) / run.folder / stage_folder / name
        _copy(path, run.comfy_output / target, skip_same_size=True)
        value = target.as_posix()
        inputs["filename"] = value
        return value
    if node_type in MODEL_LOADERS:
        folder = directory.name if directory else run.folder
        target = run.comfy_input / "3d" / CHARACTER_SUBFOLDER / folder / name
        _copy(path, target, skip_same_size=not directory)
        value = f"3d/{CHARACTER_SUBFOLDER}/{folder}/{name}"
        inputs["model_file"] = value
        return value
    if node_type in LOADER_TEXT:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, ValueError) as error:
            raise StageError(f"'{title}' could not be read: {error}") from None
        inputs["value"] = text
        return text
    raise StageError(f"'{title}' is fed by a {node_type} node, which the runner cannot fill.")


def _declared_inputs(info, class_type):
    """Every input name of a node class in object_info (required and optional), or an empty set."""
    spec = (info or {}).get(class_type)
    if not isinstance(spec, dict):
        return set()
    names = set()
    for group in ("required", "optional"):
        names.update((spec.get("input") or {}).get(group) or {})
    return names


DRAFT_POSE_ATTEMPTS = 5


def _standard_prompt_with_separator(value):
    # Character Prompt + Standard Prompt can use an empty delimiter. Keep the
    # saved master intact and ensure the submitted Standard Prompt starts ". ".
    content = value.lstrip()
    if content.startswith("."):
        content = content[1:].lstrip()
    return ". " + content if content else value


def _feed_inputs(run, number, workflow, prompt, data, info):
    """Set loader and text inputs of the API prompt. Returns {node id: value used}."""
    meta, from_map, titles = stages.workflow_meta(workflow)
    nodes_by_title = {}
    for node in stages.workflow_nodes(workflow):
        title = node.get("title") if isinstance(node.get("title"), str) else ""
        nodes_by_title.setdefault(title, node)
    used = {}
    for entry in meta.get("inputs") or []:
        if not isinstance(entry, dict) or not isinstance(entry.get("title"), str):
            continue
        source = entry.get("from")
        if not isinstance(source, dict):
            continue
        node = nodes_by_title.get(entry["title"])
        key = str(entry["node"]) if "node" in entry else str(node["id"]) if node else None
        if key is None or key not in prompt:  # missing or muted in the workflow
            continue
        if number in (23,31) and run.wardrobe and source["stage"] in (14,15,16):
            donor, saved = run.wardrobe
            used[key] = _feed_loader(run, entry["title"], source, prompt[key], saved, donor)
        else:
            used[key] = _feed_loader(run, entry["title"], source, prompt[key], data)
    overrides = (data.get("inputs") or {}).get(str(number)) or {}
    for key, api_node in prompt.items():
        if key in used or api_node.get("class_type") not in LOADER_TEXT:
            continue
        title = (api_node.get("_meta") or {}).get("title") or ""
        if stages.classify(title, titles) != "input":
            continue
        if isinstance(overrides.get(key), str):
            api_node["inputs"]["value"] = overrides[key]
        v = api_node["inputs"].get("value")
        if (number == 1 and isinstance(v, str)
                and " ".join(title.casefold().split()) == "input: standard prompt"):
            v = _standard_prompt_with_separator(v)
            api_node["inputs"]["value"] = v
        used[key] = v
    for key, api_node in prompt.items():  # widget overrides, e.g. the alignment values of the align node
        widgets = overrides.get(key)
        if not isinstance(widgets, dict):
            continue
        # A workflow saved before a widget existed has no entry for it in the prompt, yet the node accepts it:
        # the override is sent when the node class declares the widget too.
        known = set(api_node["inputs"]) | _declared_inputs(info, api_node.get("class_type"))
        applied = {name: value for name, value in widgets.items()
                   if name in known and _is_number(value)}
        for name, value in applied.items():
            api_node["inputs"][name] = value
        if applied:
            used[key] = applied
    # Keep refined views for the established projection. Add the original
    # turnaround back as a separate rear-only detail input, never as a replacement.
    paint_nodes = [(key, node) for key, node in prompt.items()
                   if node.get('class_type') == 'CharacterStudioReferencePaint'
                   and node.get('inputs', {}).get('part_mode', 'full_character') == 'full_character'
                   and 'back_detail_image' not in node.get('inputs', {})
                   and 'back_detail_image' in _declared_inputs(info, node.get('class_type'))]
    if paint_nodes and characters.stage_record(data, 3):
        reference_workflow, _ = stages.load_stage(run.settings, run.root, 3)
        back = next((node for node in stages.workflow_nodes(reference_workflow)
                     if 'output' in str(node.get('title', '')).lower()
                     and 'back' in str(node.get('title', '')).lower()
                     and any(output.get('type') == 'IMAGE' for output in node.get('outputs') or [])), None)
        if back is not None:
            source = {'stage': 3, 'node': back['id'], 'slot': 0}
            entries = (characters.stage_record(data, 3).get('outputs') or {}).get(str(back['id'])) or []
            if any(entry.get('file') and (run.directory / entry['file']).is_file() for entry in entries):
                loader_key = str(max([int(k) for k in prompt if str(k).isdigit()] + [0]) + 1)
                loader = {'class_type': 'LoadImageOutput', 'inputs': {},
                          '_meta': {'title': 'Original turnaround back detail'}}
                used[loader_key] = _feed_loader(run, 'Original turnaround back detail', source, loader, data)
                prompt[loader_key] = loader
                for key, node in paint_nodes:
                    node['inputs']['back_detail_image'] = [loader_key, 0]
    return used


def _rejection_text(status, reply, prompt):
    head = f"ComfyUI rejected the prompt (HTTP {status})."
    parts = []
    if isinstance(reply, dict):
        error = reply.get("error")
        if isinstance(error, dict) and error.get("message"):
            head = str(error["message"])
            if error.get("details"):
                head += f" {error['details']}"
        elif isinstance(error, str) and error:
            head = error
        for node_id, info in (reply.get("node_errors") or {}).items():
            if not isinstance(info, dict):
                continue
            title = ((prompt.get(str(node_id)) or {}).get("_meta") or {}).get("title") or info.get("class_type") or node_id
            messages = []
            for item in info.get("errors") or []:
                if isinstance(item, dict):
                    text = str(item.get("message") or "")
                    if item.get("details"):
                        text += f" ({item['details']})"
                    messages.append(text)
            parts.append(f"{title}: {'; '.join(messages) or 'invalid'}")
    text = head + (" " + " | ".join(parts) if parts else "")
    return text[:ERROR_TEXT_LIMIT]


def _sampler_seeds(workflow, prompt, info, retry=False, previous=None):
    previous = previous or {}
    definitions = {d['id']: d for d in (workflow.get('definitions') or {}).get('subgraphs', [])}
    saved = {}
    def visit(graph, prefix=''):
        for node in graph.get('nodes', []):
            key = prefix+str(node['id'])
            if node['type'] in definitions:
                visit(definitions[node['type']], key+':')
            elif node['type'] in ('KSampler', 'KSamplerAdvanced'):
                values = node.get('widgets_values_named')
                if not isinstance(values, dict):
                    values = dict(zip(workflow_api.widget_order(info.get(node['type'], {})), node.get('widgets_values') or []))
                saved[key] = values.get('control_after_generate', 'fixed')
    visit(workflow)
    seeds = {}
    for key, node in prompt.items():
        if node['class_type'] not in ('KSampler', 'KSamplerAdvanced'):
            continue
        name = 'noise_seed' if node['class_type'] == 'KSamplerAdvanced' else 'seed'
        value = node['inputs'].get(name)
        if retry or saved.get(key) == 'randomize':
            fresh = secrets.randbelow(2**53)
            while fresh == value or fresh == previous.get(key):
                fresh = secrets.randbelow(2**53)
            node['inputs'][name] = value = fresh
        seeds[key] = value
    return seeds


def _mesh_dimensions(path):
    # GLB POSITION bounds are mandatory in glTF; read JSON only, not the large vertex buffer.
    with path.open('rb') as handle:
        magic, version, length = struct.unpack('<4sII', handle.read(12))
        chunk_length, chunk_type = struct.unpack('<II', handle.read(8))
        if magic != b'glTF' or version != 2 or chunk_type != 0x4e4f534a:
            raise StageError(f'{path.name}: invalid GLB header.')
        doc = json.loads(handle.read(chunk_length))
    identity = [1.,0.,0.,0., 0.,1.,0.,0., 0.,0.,1.,0., 0.,0.,0.,1.]
    def multiply(a, b):
        return [sum(a[k*4+r]*b[c*4+k] for k in range(4)) for c in range(4) for r in range(4)]
    def matrix(node):
        if 'matrix' in node: return node['matrix']
        x,y,z,w = node.get('rotation', [0,0,0,1])
        sx,sy,sz = node.get('scale', [1,1,1]); tx,ty,tz = node.get('translation', [0,0,0])
        return [(1-2*y*y-2*z*z)*sx,(2*x*y+2*z*w)*sx,(2*x*z-2*y*w)*sx,0,
                (2*x*y-2*z*w)*sy,(1-2*x*x-2*z*z)*sy,(2*y*z+2*x*w)*sy,0,
                (2*x*z+2*y*w)*sz,(2*y*z-2*x*w)*sz,(1-2*x*x-2*y*y)*sz,0,tx,ty,tz,1]
    low, high = [math.inf]*3, [-math.inf]*3
    nodes = doc.get('nodes', [])
    def visit(index, parent):
        node = nodes[index]; world = multiply(parent, matrix(node))
        if 'mesh' in node:
            for primitive in doc['meshes'][node['mesh']]['primitives']:
                if primitive.get('mode', 4) != 4: continue
                accessor = doc['accessors'][primitive['attributes']['POSITION']]
                if not accessor.get('count'): continue
                if 'min' not in accessor or 'max' not in accessor:
                    raise StageError(f'{path.name}: POSITION bounds missing; cannot check mesh dimensions.')
                for bits in range(8):
                    point = [accessor['max' if bits & (1 << axis) else 'min'][axis] for axis in range(3)]+[1]
                    for axis in range(3):
                        value = sum(world[k*4+axis]*point[k] for k in range(4))
                        low[axis] = min(low[axis],value); high[axis] = max(high[axis],value)
        for child in node.get('children', []): visit(child, world)
    scenes = doc.get('scenes', [])
    roots = scenes[doc.get('scene', 0)].get('nodes', []) if scenes else [i for i in range(len(nodes)) if not any(i in n.get('children', []) for n in nodes)]
    for index in roots: visit(index, identity)
    sizes = [high[i]-low[i] for i in range(3)]
    return _mesh_extent_check(path, sizes)


def _mesh_extent_check(path, sizes):
    if not all(isinstance(value, (float, int)) and math.isfinite(value) and value >= 0 for value in sizes):
        raise StageError(f'{path.name}: no measurable triangle mesh.')
    flat = [axis for axis in range(3) if sizes[axis] == 0 or sizes[axis] < .10*min(sizes[i] for i in range(3) if i != axis)]
    return {'file': path.name, 'dimensions': dict(zip('xyz', sizes)), 'flatAxes': ['xyz'[i] for i in flat], 'valid': not flat}


def _reference_node(prompt, role, *labels):
    role = role.strip().casefold()
    labels = {label.strip().casefold() for label in labels}
    for key, node in prompt.items():
        title = (node.get("_meta") or {}).get("title", "")
        prefix, _, label = title.partition(":")
        if prefix.strip().casefold() == role and label.strip().casefold() in labels:
            return key
    return None


def _turnaround_nodes(number, prompt):
    if number == 60:
        draft = _reference_node(prompt, "input", "base character front t-pose")
        sheet = _reference_node(prompt, "output", "Qwen three-view body sheet")
        return (draft, sheet, 3) if draft and sheet else None
    if number != 2:
        return None
    draft = _reference_node(prompt, "input", "draft reference image")
    sheet = _reference_node(prompt, "output", "turnaround sheet", "character sheet")
    return (draft, sheet, 4) if draft and sheet else None


def _sheet_pixels(path):
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        size = (max(1, round(image.width * 256 / image.height)), 256)
        return np.asarray(image.convert("RGB").resize(size, Image.Resampling.BOX))


def _sheet_foreground(pixels, *, estimate_by_row=False):
    import numpy as np
    from scipy import ndimage

    height, width = pixels.shape[:2]
    corner = min(8, width, height)
    if estimate_by_row:
        # Stage 1 can have a softly lit studio backdrop. Compare each image
        # row to its margins so a backdrop gradient is not counted as a limb.
        edges = np.concatenate((pixels[:, :corner], pixels[:, -corner:]), axis=1)
        background = np.median(edges, axis=1, keepdims=True)
        tolerance, closing = 9, 3
    else:
        samples = [pixels[y:y+corner, x:x+corner].reshape(-1, 3)
                   for y in (0, height-corner) for x in (0, width-corner)]
        background = np.median(np.concatenate(samples), axis=0)
        tolerance, closing = (4 if background.max() <= 8 else 18), 2
    foreground = np.abs(pixels - background).max(axis=2) > tolerance
    # Close small gaps in shadowed clothing and keep the main silhouette.
    labels, _ = ndimage.label(ndimage.binary_closing(foreground, iterations=closing))
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    subject = labels == sizes.argmax() if sizes.max() else foreground
    return subject, subject & foreground


def _turnaround_pose(subject, name, *, minimum_frame_height=.62, maximum_arm_tilt=11.3):
    import numpy as np

    y, x = np.where(subject)
    if not len(y):
        return {"issues": ["character silhouette could not be measured"]}
    height = int(np.ptp(y)) + 1
    if height < minimum_frame_height * subject.shape[0]:
        return {"issues": ["full head-to-foot silhouette could not be measured"]}

    level = (y - y.min()) / height
    upper = (level >= .12) & (level <= .42)
    torso = (level >= .38) & (level <= .48)
    if not upper.any() or not torso.any():
        return {"issues": ["arm and torso silhouettes could not be measured"]}
    lo, hi = np.percentile(x[upper], [.3, 99.7])
    torso_left, torso_right = np.percentile(x[torso], [3, 97])
    body_width = torso_right - torso_left
    spread = float((hi-lo) / height)
    issues = []
    values = {"armSpanToHeight": round(spread, 3), "issues": issues}
    if name in ("left", "right"):
        if spread > .30 and hi-lo > 1.65 * body_width:
            issues.append("arm projects sideways in the profile; expected an I shape")
        return values

    # Measure each arm beyond its own torso edge. Body width and height
    # do not determine how long the arm must be.
    angles = []
    angled = False
    for edge, tip, direction in ((torso_left, lo, -1), (torso_right, hi, 1)):
        length = (tip-edge) * direction
        if length < 6:
            issues.append("arms do not extend to both sides in a T shape")
            break
        reach = (x-edge) * direction / length
        inner = upper & (reach >= .12) & (reach <= .36)
        outer = upper & (reach >= .69) & (reach <= .94)
        if not inner.any() or not outer.any():
            issues.append("arm silhouette is interrupted")
            break
        rise = float(np.median(y[outer]) - np.median(y[inner]))
        run = abs(float(np.median(x[outer]) - np.median(x[inner])))
        angle = math.degrees(math.atan2(rise, run))
        angles.append(round(angle, 1))
        # A small pixel tolerance avoids rejecting short arms for raster noise.
        angled |= abs(rise) > 2.5 and abs(angle) > maximum_arm_tilt
    values["armTiltDegrees"] = angles
    if angled:
        issues.append("arms are angled; expected level arms in a T shape")
    return values


def _foreground_highlights(pixels, foreground):
    import numpy as np

    if not foreground.any():
        return 0.
    luminance = pixels[foreground] @ np.array([.2126, .7152, .0722])
    return float(np.percentile(luminance, 90))


def _turnaround_quality(draft_path, sheet_path, view_count=4):
    import numpy as np
    from PIL import Image

    if view_count == 3:
        with Image.open(sheet_path) as image:
            if image.size != (3072, 1024):
                return {"valid": False, "issues": ["expected 3072 x 1024 with front, left and back only"], "views": {}}

    draft = _sheet_pixels(draft_path)
    _, draft_fg = _sheet_foreground(draft)
    reference = _foreground_highlights(draft, draft_fg)
    sheet = _sheet_pixels(sheet_path)
    if not view_count-.5 <= sheet.shape[1] / sheet.shape[0] <= view_count+.5:
        return {"valid": False, "issues": [f"expected a single row of {view_count} views"], "views": {}}
    # A low highlight percentile in even one view indicates underexposure.
    # Compare to the source subject and cap the cutoff so a bright source
    # does not reject a normally lit interpretation of its dark materials.
    cutoff = min(90., reference * .60)
    issues, views = [], {}
    for name, pixels in zip(("front", "left", "back", "right"), np.array_split(sheet, view_count, axis=1)):
        subject, foreground = _sheet_foreground(pixels)
        # Turnaround views allow small arm slopes from armor and projection.
        view = _turnaround_pose(subject, name, maximum_arm_tilt=15.)
        brightness = _foreground_highlights(pixels, foreground)
        view["foregroundBrightness"] = round(brightness, 1)
        if brightness < cutoff:
            view["issues"].append("character is too dark relative to the draft")
        issues.extend(f"{name}: {issue}" for issue in view["issues"])
        views[name] = view
    return {"valid": not issues, "issues": issues, "views": views,
            "draftBrightness": round(reference, 1), "minimumBrightness": round(cutoff, 1)}


def _saved_image(run, entry, node):
    images = (entry.get("outputs") or {}).get(node, {}).get("images") or []
    item = next((image for image in images if image.get("type") == "output"), None)
    return stages.inside(run.comfy_output, str(Path(item.get("subfolder", "")) / item["filename"])) if item else None


def _draft_arm_geometry(subject):
    """Check sustained reach and arm shape, not an isolated wide pixel."""
    import numpy as np

    pose = _turnaround_pose(subject, "front", minimum_frame_height=.25)
    if pose["issues"]:
        return pose
    y, x = np.where(subject)
    height = int(np.ptp(y)) + 1
    level = (y - y.min()) / height
    torso = (.38 <= level) & (level <= .48)
    arm_area = (.12 <= level) & (level <= .42)
    edges = np.percentile(x[torso], [3, 97])
    tips = np.percentile(x[arm_area], [.3, 99.7])
    arm_reach, elbow_turn = [], []
    for side, edge, tip, direction in zip(("left on image", "right on image"), edges, tips, (-1, 1)):
        length = (tip - edge) * direction
        arm_reach.append(round(float(length / height), 3))
        if length < max(6, .125 * height):
            pose["issues"].append(f"arm on the {side} falls short of a full T-pose reach")
            elbow_turn.append(None)
            continue
        reach = (x - edge) * direction / length
        centers = []
        for a, b in ((.18,.32), (.45,.56), (.70,.85)):
            section = arm_area & (reach >= a) & (reach <= b)
            if not section.any():
                break
            centers.append((float(np.median(reach[section]) * length), float(np.median(y[section]))))
        if len(centers) != 3:
            pose["issues"].append(f"arm silhouette on the {side} is not continuous")
            elbow_turn.append(None)
            continue
        upper, lower = [math.degrees(math.atan2(by-ay, bx-ax))
                        for (ax,ay),(bx,by) in zip(centers, centers[1:])]
        bend = abs(upper - lower)
        elbow_turn.append(round(bend, 1))
        if bend > 34 and max(abs(upper), abs(lower)) > 24:
            pose["issues"].append(f"arm on the {side} bends; expected a straight elbow")
    return {**pose, "armReachToHeight": arm_reach, "elbowTurnDegrees": elbow_turn}


def _check_draft_pose(run, node, entry):
    path = _saved_image(run, entry, node)
    if not path or not path.is_file():
        raise StageError("T-pose check could not find its saved reference.")
    try:
        subject, _ = _sheet_foreground(_sheet_pixels(path), estimate_by_row=True)
        pose = _draft_arm_geometry(subject)
    except (OSError, ValueError) as error:
        raise StageError(f"T-pose check could not read its reference: {error}") from None
    return {"valid": not pose["issues"], **pose}


def _check_turnaround(run, nodes, used, entry):
    draft_node, sheet_node, view_count = nodes
    draft = stages.inside(run.comfy_output, str(used.get(draft_node, "")).removesuffix(" [output]"))
    sheet = _saved_image(run, entry, sheet_node)
    if not draft or not draft.is_file() or not sheet or not sheet.is_file():
        raise StageError("Stage 2 quality check could not find the draft or saved turnaround sheet.")
    try:
        return _turnaround_quality(draft, sheet, view_count)
    except (OSError, ValueError) as error:
        raise StageError(f"Stage 2 quality check could not read its images: {error}") from None


def _check_generated_meshes(run, prompt, entry):
    if not any(n['class_type'] == 'Trellis2ShapeStage' for n in prompt.values()):
        return None
    checks = []
    for output in (entry.get('outputs') or {}).values():
        for items in output.values():
            if not isinstance(items, list): continue
            for item in items:
                if not isinstance(item, dict) or item.get('type') != 'output': continue
                filename = str(item.get('filename', ''))
                if not filename.lower().endswith(('.glb', GEOMETRY_SUFFIX, NATIVE_MESH_SUFFIX)): continue
                path = stages.inside(run.comfy_output, str(Path(item.get('subfolder') or '') / filename))
                if path is None or not path.is_file():
                    raise StageError('Generated mesh file missing; cannot check mesh dimensions.')
                if filename.lower().endswith(NATIVE_MESH_SUFFIX):
                    batches = item.get('mesh_dimensions')
                    if not isinstance(batches, list) or not batches:
                        raise StageError(f'{path.name}: native mesh dimensions missing; rerun with the updated saver.')
                    for sizes in batches:
                        if not isinstance(sizes, list) or len(sizes) != 3:
                            raise StageError(f'{path.name}: no measurable triangle mesh.')
                        checks.append(_mesh_extent_check(path, sizes))
                elif filename.lower().endswith(GEOMETRY_SUFFIX):
                    dimensions = item.get('dimensions') or {}
                    checks.append(_mesh_extent_check(path, [dimensions.get(axis) for axis in 'xyz']))
                else:
                    checks.append(_mesh_dimensions(path))
    if not checks: raise StageError('Mesh generation produced no saved mesh to validate.')
    return {'valid': all(c['valid'] for c in checks), 'threshold': .10, 'files': checks}


def _submit(run, number, retry=False, previous_seeds=None):
    """Build the API prompt of Stage `number`, copy its inputs and queue it. Returns (prompt id, inputs used, prompt)."""
    try:
        workflow, _path = stages.load_stage(run.settings, run.root, number)
    except ApiError as error:
        raise StageError(error.message) from None
    data = characters.read_character(run.directory) or {}
    run.latest_workflow = json.loads(json.dumps(workflow))
    project_prompts = stages.bind_project_prompts(workflow, run.settings["master_workflow"], number, data)
    refreshed = False
    while True:
        info = _object_info(run, refresh=refreshed)
        prompt, problems = workflow_api.to_prompt(workflow, info)
        if problems:
            if refreshed:
                raise StageError("This stage cannot be sent: " + "; ".join(problems[:3]))
            refreshed = True  # a node type may be newer than the cached node list
            continue
        used = _feed_inputs(run, number, workflow, prompt, data, info)
        if number == 26 and run.settings["master_workflow"] == stages.TAB_WORKFLOWS["creation"]:
            previous = (characters.stage_record(data, number) or {}).get("outputs", {}).get("3023", [])
            relative = previous[0].get("file") if previous else None
            if isinstance(relative, str) and relative.startswith("Stage026/") and relative.endswith(".glb"):
                baseline = stages.inside(run.directory, relative)
                input_node = prompt.get("6719", {}).get("inputs")
                if baseline and baseline.is_file() and input_node and isinstance(input_node.get("value"), str):
                    options = json.loads(input_node["value"] or "{}")
                    options["review_previous_geometry"] = str(baseline)
                    input_node["value"] = json.dumps(options)
                    used["reviewPreviousGeometry"] = relative
        if project_prompts:
            used["workflowPrompts"] = project_prompts
        _sampler_seeds(workflow, prompt, info, retry, previous_seeds)
        with _LOCK:
            run.prompt = prompt
            run.progress = {"connected": run.progress.get("connected", False)}
            run.steps.append({"stage": number, "attempt": 1+sum(group["stage"] == number for group in run.steps),
                              "promptId": None, "status": "queued",
                              "nodes": {str(key): {"id": str(key), "name": (node.get("_meta") or {}).get("title") or node["class_type"],
                                                    "status": "pending", "percent": None} for key, node in prompt.items()}})
        try:
            if any(node["class_type"] == GEOMETRY_LOADER for node in prompt.values()):
                _request(run.comfy_url, "POST", "/free", {"unload_models": True, "free_memory": True})
            status, reply = _request(run.comfy_url, "POST", "/prompt",
                                     {"prompt": prompt, "client_id": run.client_id}, timeout=30)
        except ComfyError as error:
            raise StageError(str(error)) from None
        if status == 200 and isinstance(reply, dict) and reply.get("prompt_id") and not reply.get("node_errors"):
            return reply["prompt_id"], used, prompt
        if status == 200 and isinstance(reply, dict) and reply.get("prompt_id"):
            _interrupt(run.comfy_url, reply["prompt_id"])  # queued with node errors: drop it
        raise StageError(_rejection_text(status, reply, prompt))


# The review names the per-axis sizes sx, sy, sz (the node's width, height and depth); the record uses the widget names.
REVIEW_AXES = (("sx", "width"), ("sy", "height"), ("sz", "depth"))


def _review_values(values):
    """{"x","y","z","scale","width","height","depth"} from a review's values, or None when x, y, z or scale is missing.
    A review without sx, sy, sz (older node) means 100 % for each axis."""
    if not isinstance(values, dict):
        return None
    clean = {}
    for key in ("x", "y", "z", "scale"):
        if not _is_number(values.get(key)):
            return None
        clean[key] = float(values[key])
    for review_key, key in REVIEW_AXES:
        value = values.get(review_key, values.get(key))
        clean[key] = float(value) if _is_number(value) else 100.0
    return clean


def _align_of(entry):
    """The align record of a finished stage: {"node", "auto", "values"} from the first cs_align review, or None."""
    for node_key, node_out in (entry.get("outputs") or {}).items():
        reviews = node_out.get("cs_align") if isinstance(node_out, dict) else None
        if not isinstance(reviews, list) or not reviews or not isinstance(reviews[0], dict):
            continue
        review = reviews[0]
        return {"node": int(node_key) if str(node_key).isdecimal() else node_key,
                "auto": review.get("auto") if isinstance(review.get("auto"), dict) else None,
                "values": _review_values(review.get("values"))}
    return None


def _history_finished(entry):
    if not isinstance(entry, dict):
        return False
    status = entry.get("status") if isinstance(entry.get("status"), dict) else {}
    return bool(status.get("completed")) or status.get("status_str") in ("success", "error")


def _history_error(entry):
    status = entry.get("status") if isinstance(entry.get("status"), dict) else {}
    messages = [item for item in status.get("messages") or [] if isinstance(item, list) and len(item) == 2]
    for name, data in messages:
        if name == "execution_error" and isinstance(data, dict):
            node_type = data.get("node_type") or "A node"
            text = str(data.get("exception_message") or "").strip()[:ERROR_TEXT_LIMIT]
            return f"{node_type}: {text}" if text else f"{node_type} failed."
    for name, _data in messages:
        if name == "execution_interrupted":
            return "ComfyUI was interrupted."
    return "ComfyUI reported an error without details."


def _wait(run, number, prompt_id, started):
    """Poll until the prompt has a history entry. Returns ("finished", entry) or ("stopped", None)."""
    misses = absent = 0
    while True:
        try:
            _status, history = _request(run.comfy_url, "GET", f"/history/{prompt_id}")
            entry = history.get(prompt_id) if isinstance(history, dict) else None
            if _history_finished(entry):
                # Cached nodes can be recovered from history after a dropped socket.
                for kind, data in (entry.get("status") or {}).get("messages") or []:
                    if kind == "execution_cached":
                        _progress_event(run, {"type": kind, "data": data})
                _finish_steps(run, "done" if _history_success(entry) else "error")
                return "finished", entry
            if run.stop.is_set() or run.stage_stop.is_set():
                _interrupt(run.comfy_url, prompt_id)
                _finish_steps(run, "stopped")
                return "stopped", None
            queue_status, queue = _request(run.comfy_url, "GET", "/queue")
            running = {item[1] for item in (queue or {}).get("queue_running", [])
                       if isinstance(item, list) and len(item) > 1}
            if run.roster and queue_status == 200 and isinstance(queue, dict):
                pending = {item[1] for item in queue.get("queue_pending", [])
                           if isinstance(item, list) and len(item) > 1}
                absent = 0 if prompt_id in running or prompt_id in pending else absent + 1
                if absent >= 3:
                    raise StageError("ComfyUI lost the stage ticket. Resume to retry the stage.")
            _set_current(number, "running" if prompt_id in running else "queued", prompt_id, started)
            misses = 0
        except ComfyError as error:
            if run.stop.is_set() or run.stage_stop.is_set():
                return "stopped", None
            misses += 1
            if misses >= MISSES_LIMIT:
                raise StageError(f"ComfyUI stopped answering while the stage ran. {error}") from None
        run.stop.wait(POLL_SECONDS)


def _newest_split_folder(run, queued_at):
    base = run.comfy_temp / SPLIT_FOLDER
    best = None
    try:
        candidates = [folder for folder in base.iterdir() if folder.is_dir()]
    except OSError:
        return None
    for folder in candidates:
        marker = folder / "split_info.json"
        if not marker.is_file():
            continue
        modified = marker.stat().st_mtime
        if modified < queued_at - 1 or (best is not None and modified <= best[0]):
            continue
        best = (modified, folder)
    return best[1] if best else None


def _collect_previews(run, number, prompt, entry):
    previews = []
    for node_id, output in (entry.get("outputs") or {}).items():
        node = prompt.get(node_id, {})
        if node.get("class_type") != stages.PREVIEW_3D or not isinstance(output, dict):
            continue
        files = [item["filename"] for item in output.get("3d") or []
                 if isinstance(item, dict) and item.get("type") == "temp" and not item.get("subfolder")
                 and stages.is_preview_file(item.get("filename"))]
        if files:
            saved = []
            for name in files:
                source = stages.inside(run.comfy_temp, name)
                relative = f"Stage{number:03d}/previews/{name}"
                if source and source.is_file():
                    try:
                        _copy(source, run.directory / relative)
                    except StageError as error:
                        # Preview saving should not throw away a completed mesh.
                        print(f"Stage {number} preview could not be saved: {error.message}", flush=True)
                    else:
                        saved.append(relative)
            previews.append({"node": node_id, "title": (node.get("_meta") or {}).get("title"),
                             "files": files, "saved": saved})
    return previews


def _collect(run, number, prompt, entry, queued_at):
    """Copy the saved files and the head/body handoff into the stage folder. Returns the outputs map."""
    stage_name = f"Stage{number:03d}"
    stage_dir = run.directory / stage_name
    outputs = {}

    def add(node_key, relative):
        bucket = outputs.setdefault(str(node_key), [])
        bucket.append({"file": f"{stage_name}/{relative}", "kind": kind_of(relative), "slot": len(bucket)})

    for node_key, node_out in (entry.get("outputs") or {}).items():
        if not isinstance(node_out, dict):
            continue
        for values in node_out.values():
            if not isinstance(values, list):
                continue
            for item in values:
                if not (isinstance(item, dict) and isinstance(item.get("filename"), str)
                        and item.get("type") == "output"):
                    continue
                name = Path(item["filename"]).name
                sub = item.get("subfolder") or ""
                source = stages.inside(run.comfy_output, f"{sub}/{item['filename']}" if sub else item["filename"])
                if source is None or not source.is_file():
                    raise StageError(f"ComfyUI reported {item['filename']} but the file is missing.")
                if name.endswith(tuple(NATIVE_CACHE_LOADERS.values())) and source.is_relative_to(run.comfy_output.resolve() / NATIVE_CACHE_DIR):
                    name = source.relative_to(run.comfy_output.resolve() / NATIVE_CACHE_DIR).as_posix()
                _copy(source, stage_dir / name)
                add(node_key, name)
    handoff_nodes = [key for key, node in prompt.items() if node.get("class_type") in HANDOFF_NODES]
    for node_key in handoff_nodes:
        folder = _newest_split_folder(run, queued_at)
        if folder is None:
            raise StageError(f"{prompt[node_key]['class_type']} finished but its files were not found in "
                             f"ComfyUI temp/{SPLIT_FOLDER}.")
        for source_name, target_name in HANDOFF_FILES:
            source = folder / source_name
            if not source.is_file():
                raise StageError(f"{source_name} is missing in {folder}.")
            _copy(source, stage_dir / target_name)
            add(node_key, target_name)
    return outputs


def _run_stage(run, number):
    """Run one stage. Returns "done" or "stopped"; raises StageError after recording the failure."""
    started = now_iso()
    started_at = time.time()
    previous_fit = (characters.stage_record(characters.read_character(run.directory) or {}, number) or {}) if number == 26 else {}
    _set_current(number, "queued", None, started)
    _stage_write(run, number, {"status": "queued", "promptId": None, "started": started, "finished": None,
                               "seconds": None, "error": None, "inputsUsed": {}, "previews": [],
                               "wardrobeSource": run.wardrobe[0].name if run.wardrobe and number in (23,31) else None})

    def finish(fields):
        finished = now_iso()
        seconds = round(time.time() - started_at, 1)
        _stage_write(run, number, {"finished": finished, "seconds": seconds, **fields})

    try:
        attempts, image_attempts, seeds = [], [], {}
        for attempt in range(1, (DRAFT_POSE_ATTEMPTS if number == 1 else 3) + 1):
            if run.stop.is_set() or run.stage_stop.is_set():
                finish({'status': 'stopped', 'error': None})
                return 'stopped'
            prompt_id, used, prompt = _submit(run, number, retry=attempt > 1, previous_seeds=seeds)
            queued_at = time.time()
            seeds = {key: node['inputs'].get('noise_seed' if node['class_type'] == 'KSamplerAdvanced' else 'seed')
                     for key, node in prompt.items() if node['class_type'] in ('KSampler', 'KSamplerAdvanced')}
            run.prompt_id = prompt_id
            _stage_write(run, number, {'promptId': prompt_id, 'inputsUsed': used, 'samplerSeeds': seeds,
                                      'attempt': attempt, 'meshAttempts': attempts})
            _set_current(number, 'queued', prompt_id, started)
            outcome, entry = _wait(run, number, prompt_id, started)
            run.prompt_id = None
            if outcome == 'stopped' or run.stop.is_set() or run.stage_stop.is_set():
                finish({'status': 'stopped', 'error': None})
                return 'stopped'
            if not _history_success(entry):
                raise StageError(_history_error(entry))
            draft_node = _reference_node(prompt, "output", "draft reference image") if number == 1 else None
            if number == 1 and run.settings.get("master_workflow") == stages.TAB_WORKFLOWS["creation"]:
                draft_node = _reference_node(prompt, "output", "base character front t-pose")
                if not draft_node:
                    raise StageError("The Stage 1 base T-pose reference output is missing.", cancel_queue=True)
            if number == 25 and run.settings.get("master_workflow") == stages.TAB_WORKFLOWS["creation"]:
                draft_node = _reference_node(prompt, "output", "matched MPFB body front")
                if not draft_node:
                    raise StageError("The Stage 2 T-pose reference output is missing.", cancel_queue=True)
            turnaround_nodes = _turnaround_nodes(number, prompt)
            if draft_node or turnaround_nodes:
                if draft_node:
                    check = _check_draft_pose(run, draft_node, entry)
                    prefix, label = "draft", "Body reference T-pose" if number == 25 else "Draft T-pose"
                    guidance = ""
                else:
                    check = _check_turnaround(run, turnaround_nodes, used, entry)
                    prefix, label = "sheet", "Turnaround"
                    guidance = " Review the Stage 1 draft before trying again."
                check_key = f"{prefix}Check"
                image_attempts.append({"attempt": attempt, "promptId": prompt_id,
                                       "samplerSeeds": seeds, check_key: check})
                _stage_write(run, number, {check_key: check, f"{prefix}Attempts": image_attempts})
                if check["valid"]:
                    break
                reason = "; ".join(check["issues"])
                limit = (DRAFT_POSE_ATTEMPTS if number == 1 else 3) if draft_node else 2
                if attempt >= limit:
                    rejected = _collect(run, number, prompt, entry, queued_at)
                    _stage_write(run, number, {"outputs": rejected})
                    raise StageError(f"{label} rejected after {limit} attempts. {reason}.{guidance}", cancel_queue=True)
                _set_message(f"Stage {number}: {reason}. Retrying ({attempt + 1}/{limit}) with a different seed.")
                continue
            check = _check_generated_meshes(run, prompt, entry)
            attempts.append({'attempt': attempt, 'promptId': prompt_id, 'samplerSeeds': seeds, 'meshCheck': check})
            _stage_write(run, number, {'meshCheck': check or {}, 'meshAttempts': attempts})
            if check is None or check['valid']:
                break
            if attempt == 3:
                raise StageError('Mesh stayed flat after 3 attempts with different sampler seeds. '
                                 'An axis is less than 10% of both other axes. Process stopped; downstream stages cancelled.', cancel_queue=True)
            _set_message(f'Stage {number}: flat mesh detected; retrying ({attempt+1}/3) with fresh seeds.')
        outputs = _collect(run, number, prompt, entry, queued_at)
        if run.stop.is_set() or run.stage_stop.is_set():
            finish({"status": "stopped", "error": None, "outputs": outputs})
            return "stopped"
        previews = _collect_previews(run, number, prompt, entry) if number >= 4 else []
        result = {"status": "done", "error": None, "outputs": outputs, "align": _align_of(entry),
                  "previews": previews, "namedOutputs": [], "namedOutputError": None}
        try:
            result["namedOutputs"] = characters.publish_named_outputs(
                run.root, run.directory, number, outputs, previews, prompt, stages.MODEL_SAVERS,
                category=stages.output_category(run.settings), asset_name=run.asset_name)
        except (OSError, RuntimeError, ValueError, ApiError) as error:
            # Export paths never affect the native receipt or next-stage handoff.
            result["namedOutputError"] = str(error)
            print(f"Stage {number} named output not published: {error}", flush=True)
        if number == 26:
            def first_fit_file(files, node):
                entries = files.get(str(node)) or []
                return entries[0].get("file") if entries else None
            manual = False
            raw = used.get("6719")
            if isinstance(raw, str):
                try:
                    manual = bool(json.loads(raw).get("mpfb_profile"))
                except (ValueError, AttributeError):
                    pass
            earlier = previous_fit.get("outputs") or {}
            earlier_review = previous_fit.get("fitReview") or {}
            result["fitReview"] = {
                "previousPaint": first_fit_file(earlier, 3016),
                "automaticGeometry": (earlier_review.get("automaticGeometry") or first_fit_file(earlier, 3023))
                    if manual else first_fit_file(outputs, 3023),
            }
        finish(result)
        try:
            run.latest_review[number] = latest_output.review_record(
                run.directory, number, outputs, prompt, seconds=round(time.time() - started_at, 1),
                attempts=attempt, check=check)
        except (OSError, RuntimeError, ValueError) as error:
            print(f"Stage {number} public review summary unavailable: {error}", flush=True)
        with _LOCK:
            last_stage = not run.pending
        if last_stage and not run.stop.is_set() and not run.stage_stop.is_set():
            try:
                latest = latest_output.bundle(run.root, run.directory, number, outputs, run.latest_workflow,
                    comfy=run.settings["comfy_path"], master=run.settings["master_workflow"], finished=now_iso(),
                    review=list(run.latest_review.values()))
                if latest:
                    published = latest_output.publish(run.root, latest)
                    _stage_write(run, number, {"latestOutput": {"saved": True, "published": published}})
            except (OSError, RuntimeError, ValueError, TimeoutError, subprocess.SubprocessError) as error:
                _stage_write(run, number, {"latestOutput": {"error": str(error)}})
        return "done"
    except StageError as error:
        if run.stop.is_set() or run.stage_stop.is_set():
            _finish_steps(run, "stopped")
            run.prompt_id = None
            finish({"status": "stopped", "error": None})
            return "stopped"
        _finish_steps(run, "error")
        run.prompt_id = None
        finish({"status": "error", "error": error.message})
        raise


def _history_success(entry):
    status = entry.get("status") if isinstance(entry.get("status"), dict) else {}
    return status.get("status_str") == "success"


def _worker(run):
    monitor = threading.Thread(target=_watch_progress, args=(run,), daemon=True, name="comfy-progress")
    monitor.start()
    run.progress_ready.wait(timeout=3)
    text = ""
    try:
        while True:
            # Dispatch and release ownership under the same lock as enqueue. An
            # enqueue at the last stage boundary cannot be lost to worker exit.
            with _LOCK:
                if run.stop.is_set() or not run.pending:
                    _STATE.update(active=False, current=None, run=None,
                                  message="Stopped. Remaining queue cancelled." if run.stop.is_set()
                                  else text or "Done: all queued stages finished.")
                    return
                if run.paused:
                    number = None
                else:
                    number = run.pending.pop(0)
                    run.executing = number
                    run.stage_stop.clear()
                    _STATE["message"] = f"Stage {number}: running."
            if number is None:
                run.stop.wait(0.2)
                continue
            try:
                outcome = _run_stage(run, number)
                text = f"Stage {number} finished."
            except StageError as error:
                outcome, text = "error", f"Stage {number} failed: {error.message}"
                if error.cancel_queue:
                    with _LOCK:
                        run.pending.clear()
            with _LOCK:
                run.executing = None
                _STATE["current"] = None
                if outcome != "done":
                    run.paused = True
                    run.blocked_stage = number
                    if outcome == "stopped":
                        text = f"Stage {number} stopped."
                elif run.blocked_stage == number:
                    run.blocked_stage = None
                _STATE["message"] = text + (" Queue paused; review before resuming." if run.paused and run.pending else "")
    except Exception as error:  # a bug must not leave the run active
        traceback.print_exc()
        text = f"Internal error: {error}"
    finally:
        with _LOCK:
            if _STATE["run"] is run:
                _STATE.update(active=False, current=None, message=text or _STATE["message"], run=None)
        run.progress_stop.set()
        monitor.join(timeout=4)
        run.stop.set()


def _pick_numbers(root, settings, mode, stage):
    _folder, _master, files = stages.stage_files(settings, root)
    numbers = list(files)
    if not numbers:
        raise ApiError(400, "No stage workflow files were found in the workflows folder.")
    if mode == "selection":
        if not stage or stage != [n for n in numbers if n in set(stage)]:
            raise ApiError(400, "Select existing stages in workflow order.")
        return list(stage)
    if mode == "all":
        return numbers
    if stage not in files:
        raise ApiError(400, f"Stage {stage} does not exist.")
    return [stage] if mode == "one" else numbers[numbers.index(stage):]


# ----- public API (used by app.py) -----

def snapshot():
    """The body of GET /api/run."""
    with _LOCK:
        current = dict(_STATE["current"]) if _STATE["current"] else None
        run = _STATE["run"]
        if current and run:
            progress = dict(run.progress)
            if progress.get("promptId") == current.get("promptId"):
                current["progress"] = progress
            else:
                current["progress"] = {"connected": progress.get("connected", False)}
        return {"active": _STATE["active"], "mode": _STATE["mode"], "stages": list(_STATE["stages"]),
                "current": current, "message": _STATE["message"],
                "steps": [{**group, "nodes": [dict(row) for row in group["nodes"].values()]} for group in _STATE["steps"]],
                "pending": list(run.pending) if run else [], "paused": bool(run and run.paused),
                "stopping": bool(run and run.stop.is_set()),
                "executing": run.executing if run else None}


def wardrobe_files(root, settings, folder):
    directory = characters.find(root, folder)
    data = characters.read_character(directory) if directory else None
    if not data:
        raise ApiError(400, "Open a saved clothing set.")
    fit_settings = stages.tab_settings(settings, "tryon") if settings["master_workflow"] in stages.V12_WORKFLOWS else settings
    fit_id = 31 if settings["master_workflow"] in stages.V12_WORKFLOWS else 23
    workflow, _ = stages.load_stage(fit_settings, root, fit_id)
    files = {}
    for entry in stages.workflow_meta(workflow)[0]["inputs"]:
        src = entry["from"]
        number = src["stage"]
        if number not in (14,15,16):
            continue
        if (characters.stage_record(data, number) or {}).get("status") != "done":
            raise ApiError(409, f"Complete clothing Stage {number} first.")
        try:
            name, path = _source_file(None, data, src, entry["title"], directory)
        except StageError as exc:
            raise ApiError(409, str(exc)) from None
        if path.suffix.lower() != ".glb" or not path.stat().st_size:
            raise ApiError(409, "A painted garment GLB is missing.")
        files[number] = {"name":name, "url":stages.character_url(folder,name), "exists":True}
    if len(files) != 3:
        raise ApiError(409, "The current workflow needs a matching wardrobe.")
    return directory, data, files


def start(root, settings, mode, stage, *, directory=None, wardrobe=None, asset_name=None, asset_product=None):
    """Append stages to this character's queue, or start its single worker."""
    numbers = _pick_numbers(root, settings, mode, stage)
    explicit = directory is not None
    if not explicit:
        directory, _data = characters.current(root, settings)
    if directory is None:
        raise ApiError(409, "Create or open a character first.")
    tab = settings.get("_workflow_tab")
    if stages.output_category(settings) in characters.DESIGN_OUTPUT_CATEGORIES and asset_name is None:
        raise ApiError(400, "Enter an asset name for this design before running.")
    if asset_name is not None or asset_product is not None:
        if (stages.output_category(settings) not in characters.DESIGN_OUTPUT_CATEGORIES
                or tab not in stages.TAB_WORKFLOWS or stages.TAB_WORKFLOWS[tab] != settings.get("master_workflow")
                or not isinstance(asset_product, str) or not asset_product.isascii()
                or not asset_product.isdecimal() or len(asset_product) > 3):
            raise ApiError(400, "Choose a valid design product for this asset name.")
        asset_name = characters.clean_asset_name(asset_name)
    if wardrobe is not None:
        if not isinstance(wardrobe, str) or not (23 in numbers or 31 in numbers) or not set(numbers) <= {22,23,24,31,32,33,34,122}:
            raise ApiError(400, "Select a fitting workflow.")
        wardrobe = wardrobe_files(root, settings, wardrobe)[:2]
    if launch.restarting():
        raise ApiError(409, "ComfyUI is restarting. Start the run when it is online again.")
    if not launch.is_online(settings["comfy_url"]):
        raise ApiError(409, "ComfyUI is not running.")
    with _LOCK:
        run = _STATE["run"]
        if _STATE["active"] and run:
            if run.stop.is_set():
                raise ApiError(409, "The queue is stopping. Wait before adding stages.")
            if wardrobe or run.wardrobe:
                raise ApiError(409, "Finish the current queue before changing the fit.")
            if run.directory != directory or run.settings != settings:
                raise ApiError(409, "The active queue belongs to another character or configuration.")
            if (run.asset_name, run.asset_product) != (asset_name, asset_product):
                raise ApiError(409, "Finish the current queue before changing the named asset.")
            for number in numbers:
                if number != run.executing and number not in run.pending:
                    if number == run.blocked_stage:
                        run.pending.insert(0, number)
                    else:
                        run.pending.append(number)
            _STATE["stages"] = ([run.executing] if run.executing is not None else []) + list(run.pending)
            create_worker = False
        else:
            create_worker = True
            run = Run(root, settings, directory, numbers, mode)
            run.roster = explicit
            run.wardrobe = wardrobe
            run.asset_name, run.asset_product = asset_name, asset_product
            if asset_name is not None:
                characters.set_asset_name(directory, tab, asset_product, asset_name)
            _STATE.update(active=True, mode=mode, stages=list(numbers), current=None,
                          message=f"Starting Stage {numbers[0]}.", run=run, steps=run.steps)
    if create_worker:
        threading.Thread(target=_worker, args=(run,), name="character-run", daemon=True).start()
    return snapshot()


def pause(paused):
    """Hold/resume dispatch. A running ComfyUI prompt completes before pausing."""
    with _LOCK:
        run = _STATE["run"]
        if not run or run.stop.is_set():
            return False
        run.paused = paused
        _STATE["message"] = ("Pause requested; the current stage will finish first." if paused and run.executing is not None
                             else "Queue paused." if paused else "Queue resumed.")
    return True


def stop_stage(number):
    """Cancel a pending stage or interrupt the current stage and hold its successors."""
    with _LOCK:
        run = _STATE["run"]
        if not run:
            return False
        if number != run.executing:
            if number not in run.pending:
                return False
            run.pending.remove(number)
            _STATE["message"] = f"Stage {number} removed from queue."
            return True
        run.stage_stop.set()
        run.paused = True
        prompt_id = run.prompt_id
        _STATE["message"] = f"Stopping Stage {number}; remaining queue paused."
    if prompt_id:
        _interrupt(run.comfy_url, prompt_id)
    return True


def stop():
    """Ask the active run to stop. Returns False when no run is active."""
    with _LOCK:
        run = _STATE["run"]
        if not _STATE["active"] or run is None:
            return False
    run.stop.set()
    prompt_id = run.prompt_id
    if prompt_id:
        _interrupt(run.comfy_url, prompt_id)
    return True


def recover(root):
    """At server start: stages still marked queued or running were cut off by a restart, so they become errors."""
    try:
        entries = list(output_dir(root).iterdir())
    except OSError:
        return
    for directory in entries:
        if not directory.is_dir() or characters.read_character(directory) is None:
            continue

        def mutate(data):
            for record in (data.get("stages") or {}).values():
                if isinstance(record, dict) and record.get("status") in ("queued", "running"):
                    record.update(status="error", error="The Studio server stopped before this stage finished.")
        characters.update(directory, mutate)
