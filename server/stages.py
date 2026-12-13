"""Stage list for the Character Creation page (GET /api/stages) and stage workflow helpers.

Rules (API.md, API2.md): a node whose title contains the word INPUT is an input, one whose
title contains the word OUTPUT is an output (OUTPUT wins when both). Results of a run are
read from the current character (character.json). Temporary 3D previews are served from ComfyUI's temp folder.
Nothing here writes to disk.
"""
import json
import os
import re
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from characters import ALIGN_DEFAULTS, ALIGN_LIMITS, ApiError, OUTPUT_CATEGORY_BY_TAB, output_dir, stage_record

INPUT_TITLE = re.compile(r"\bINPUT\b", re.IGNORECASE)
OUTPUT_TITLE = re.compile(r"\bOUTPUT\b", re.IGNORECASE)
LEADING_WORD = re.compile(r"^(INPUT|OUTPUT)\b", re.IGNORECASE)
IMAGE_LOADERS = {"LoadImage", "LoadImageOutput"}
MODEL_LOADERS = {"Load3D", "Load3DAdvanced"}
TEXT_NODES = {"PrimitiveStringMultiline", "PrimitiveString"}
IMAGE_SAVERS = {"SaveImage", "SaveImageAdvanced"}
MODEL_SAVERS = {"Save3D", "Save3DAdvanced"}
PREVIEW_3D = "Preview3DAdvanced"
PREVIEW_FILENAME = re.compile(r"preview3d_advanced_[0-9a-f]{32}\.glb")

GEOMETRY_LOADER = "CharacterStudioGeometryCheckpointFile"
GEOMETRY_SAVER = "CharacterStudioSaveGeometryCheckpoint"
NATIVE_CACHE_LOADERS = {"CharacterStudioLoadNativeMesh", "CharacterStudioLoadVoxelColors"}
NATIVE_CACHE_SAVERS = {"CharacterStudioSaveNativeMesh", "CharacterStudioSaveVoxelColors"}
HANDOFF_NODES = {"CharacterStudioHeadBodySplit"}
ALIGN_NODE = "CharacterStudioHeadBodyAlign"
ALIGN_INPUTS = ("head_model", "body_model")
ALIGN_REFERENCES = ("front_image", "side_image")  # the Stage 3 views the Align node calibrates against
ALIGN_RANGES = {"xyz": [-500, 500, 0.5], "scale": [50, 200, 0.1], "axis": [50, 200, 0.1]}
NOT_SAVED = "This output is not saved to a file."
HANDOFF_NOTE = "Its images and split info are kept for the next stages when this stage runs."
TEXT_LIMIT = 200_000


def is_preview_file(name):
    return isinstance(name, str) and PREVIEW_FILENAME.fullmatch(name) is not None


def iso(timestamp):
    return datetime.fromtimestamp(timestamp).astimezone().isoformat(timespec="seconds")


def inside(base, relative):
    """Resolved path of `relative` under `base`, or None when it would leave `base`."""
    try:
        base = Path(base).resolve()
        target = (base / relative).resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    return target if target.is_relative_to(base) else None


def _modified(path):
    try:
        return iso(path.stat().st_mtime)
    except OSError:
        return None


def character_url(folder, name):
    return f"/files/character/{folder}/{quote(name, safe='/')}"


def stage_number_of(path_name, stem):
    match = re.match(rf"^{re.escape(stem)}_Stage(\d+)\.json$", path_name)
    return int(match.group(1)) if match else None


def _order_auto_stages(order, registry):
    auto=set(registry.get("automatic", ())) & set(order)
    if not auto:
        return order
    present=set(order)
    explicit=[n for n in order if n not in auto]
    incoming={n:set() for n in order}
    for a,b in zip(explicit,explicit[1:]):
        incoming[b].add(a)
    dependencies=registry.get("dependencies",{})
    for n in auto:
        incoming[n].update(set(dependencies.get(str(n),())) & present)
        for target in registry.get("consumers",{}).get(str(n),()):
            if target in present:
                incoming[target].add(n)
    result=[]
    todo=set(order)
    rank={n:i for i,n in enumerate(order)}
    while todo:
        ready=[n for n in todo if not incoming[n]]
        if not ready:
            return order
        n=min(ready,key=lambda x:(0 if x in auto and dependencies.get(str(x)) else
                                  2 if x in auto else 1,rank[x]))
        todo.remove(n)
        result.append(n)
        for needs in incoming.values():
            needs.discard(n)
    return result


TAB_WORKFLOWS = {
    "creation": "Character_Base_v12.json",
    "clothes": "Clothing_Sets_v12.json",
    "armor": "Armor_Sets_v12.json",
    "hair": "Hair_Creation_v12.json",
    "headwear": "Headwear_and_Hair_v12.json",
    "accessories": "Accessories_v12.json",
    "tryon": "Try_On_v12.json",
    "export": "Web_Export_v12.json",
    "testing": "Character_Creation_v12.json",
}
V12_WORKFLOWS = frozenset(TAB_WORKFLOWS.values())


def tab_settings(settings, tab):
    if tab not in TAB_WORKFLOWS:
        raise ApiError(400, "Choose a valid workflow tab.")
    return {**settings, "master_workflow": TAB_WORKFLOWS[tab], "_workflow_tab": tab}


def output_category(settings):
    master = settings.get("master_workflow")
    tab = settings.get("_workflow_tab")
    if tab in TAB_WORKFLOWS and TAB_WORKFLOWS[tab] == master:
        return OUTPUT_CATEGORY_BY_TAB[tab]
    return next((OUTPUT_CATEGORY_BY_TAB[key] for key, name in TAB_WORKFLOWS.items() if name == master),
                OUTPUT_CATEGORY_BY_TAB["testing"])


def _stage_files(settings, root):
    """(folder, master name, {number: path}) of the stage workflows found in the workflows folder."""
    folder = (Path(root) / settings["workflows_folder"]).resolve()
    master_name = settings["master_workflow"]
    stem = Path(master_name).stem
    found = {}
    try:
        for name in os.listdir(folder):
            number = stage_number_of(name, stem)
            if number is not None:
                found[number] = folder / name
    except OSError:
        pass
    # The separate wardrobe reference precedes the original garment stages.
    order = sorted(found)
    if stem == "Character_Creation_v12" and 121 in found and 3 in found:
        order.remove(121)
        order.insert(order.index(3), 121)
    if stem == "Character_Creation_v12" and all(n in found for n in (1, 25, 60, 61)):
        first_body = [25, 60, 61]
        order = [n for n in order if n not in first_body]
        pos = order.index(1) + 1
        order[pos:pos] = first_body
    if master_name in V12_WORKFLOWS and master_name != TAB_WORKFLOWS["testing"]:
        try:
            meta = json.loads((folder / master_name).read_text(encoding="utf-8"))["extra"]["character_studio_tab"]
            declared = [n for n in meta["stageOrder"] if n in found]
            order = declared + [n for n in order if n not in declared]
        except (OSError, KeyError, TypeError, ValueError):
            pass
    registry_path = folder.parent / "settings" / f"{stem}.stage-ids.json"
    try:
        order = _order_auto_stages(order, json.loads(registry_path.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return folder, master_name, {i: found[i] for i in order}


def stage_files(settings, root):
    """Run selection is always confined to its own workflow."""
    return _stage_files(settings, root)


def production_files(settings, root):
    files = {}
    for tab in TAB_WORKFLOWS:
        if tab == "testing":
            continue
        _, _, listing = _stage_files(tab_settings(settings, tab), root)
        for number, path in listing.items():
            files.setdefault(number, path)
    return files


def load_stage(settings, root, number):
    """(workflow dict, path) of Stage `number`; ApiError 404 when there is no such stage."""
    _folder, _master, files = stage_files(settings, root)
    path = files.get(number)
    if path is None and _master in V12_WORKFLOWS and _master != TAB_WORKFLOWS["testing"]:
        # Reading an earlier saved input must never pull a graph from Testing.
        path = production_files(settings, root).get(number)
    if path is None:
        raise ApiError(404, f"Stage {number} does not exist.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ApiError(500, f"Stage {number} could not be read: {error}") from None
    if not isinstance(data, dict):
        raise ApiError(500, f"Stage {number} does not hold a workflow object.")
    return data, path


def workflow_meta(workflow):
    """(stage meta dict, {title: from or None} for the declared inputs, [titles of the declared inputs])."""
    extra = workflow.get("extra") if isinstance(workflow.get("extra"), dict) else {}
    meta = extra.get("character_studio") if isinstance(extra.get("character_studio"), dict) else {}
    from_map, titles = {}, []
    for entry in meta.get("inputs") or []:
        if isinstance(entry, dict) and isinstance(entry.get("title"), str):
            source = entry.get("from")
            titles.append(entry["title"])
            from_map.setdefault(entry["title"], source if isinstance(source, dict) else None)
    return meta, from_map, titles


def workflow_nodes(workflow):
    nodes = workflow.get("nodes") if isinstance(workflow.get("nodes"), list) else []
    return sorted((node for node in nodes if isinstance(node, dict)), key=_position)


def source_text(settings, root, character, source, seen=None):
    """Current value of a source text constant; None means a computed/file result.

    Stage inputs are values, not results of sampling. Follow declared text-input
    handoffs and prefer this character's saved edits to the workflow default.
    Never substitute a downstream placeholder for a missing computed output.
    """
    if not isinstance(source, dict) or source.get('slot', 0) != 0:
        return None
    token = (str(source.get('stage')), str(source.get('node')))
    seen = set() if seen is None else set(seen)
    if token in seen:
        return None
    seen.add(token)
    try:
        workflow, _ = load_stage(settings, root, source.get('stage'))
    except ApiError:
        return None
    node = next((n for n in workflow_nodes(workflow) if str(n.get('id')) == token[1]), None)
    if node is None or node.get('type') not in TEXT_NODES or node.get('mode') in (2, 4):
        return None
    _, from_map, _ = workflow_meta(workflow)
    parent = from_map.get(node.get('title'))
    if isinstance(parent, dict):
        return source_text(settings, root, character, parent, seen)
    if any(i.get('name') == 'value' and i.get('link') is not None for i in node.get('inputs') or []):
        return None
    overrides = ((character or {}).get('inputs') or {}).get(token[0]) or {}
    value = overrides.get(token[1]) if isinstance(overrides, dict) else None
    if isinstance(value, str):
        return value
    named = node.get('widgets_values_named')
    values = named if isinstance(named, dict) and 'value' in named else node.get('widgets_values')
    value = values.get('value') if isinstance(values, dict) else values[0] if isinstance(values, list) and values else None
    return value if isinstance(value, str) else None


def check_align(settings, root, number, node_id):
    """ApiError unless node `node_id` of Stage `number` is the head/body alignment node."""
    workflow, _path = load_stage(settings, root, number)
    for node in workflow_nodes(workflow):
        if str(node.get("id")) != str(node_id):
            continue
        if node.get("type") == ALIGN_NODE:
            return
        raise ApiError(400, f"Node {node_id} of Stage {number} is not the head and body alignment node.")
    raise ApiError(400, f"Stage {number} has no node {node_id}.")


def check_editable(settings, root, number, node_id):
    """ApiError unless node `node_id` is a text input of Stage `number` that has no source from a stage."""
    workflow, _path = load_stage(settings, root, number)
    _meta, from_map, titles = workflow_meta(workflow)
    for node in workflow_nodes(workflow):
        if str(node.get("id")) != str(node_id):
            continue
        title = node.get("title") if isinstance(node.get("title"), str) else ""
        sourced = from_map.get(title) is not None
        if node.get("type") in TEXT_NODES and classify(title, titles) == "input" and not sourced:
            return
        raise ApiError(400, f"Node {node_id} of Stage {number} is not an editable text input.")
    raise ApiError(400, f"Stage {number} has no node {node_id}.")


def _position(node):
    pos = node.get("pos")
    try:
        x, y = float(pos[0]), float(pos[1])
    except (TypeError, ValueError, IndexError):
        x, y = 0.0, 0.0
    return (y, x, str(node.get("id")))


class _Context:
    """Character data needed to describe one stage: its results and text overrides."""

    def __init__(self, character, char_dir, settings=None, root=None):
        self.character = character
        self.char_dir = char_dir
        self.folder = character.get("folder") if character else None
        self.settings, self.root = settings, root

    def file_entry(self, relative):
        target = inside(self.char_dir, relative) if self.char_dir else None
        exists = bool(target and target.is_file())
        return {"name": relative, "url": character_url(self.folder, relative) if target else None,
                "exists": exists}

    def saved_input(self, value):
        """Preview saved ComfyUI loader inputs that have no stage handoff."""
        if not isinstance(value, str) or not value or not self.settings:
            return None
        name = value.replace(chr(92), "/")
        area = "output" if name.endswith(" [output]") else "input"
        name = name.removesuffix(f" [{area}]")
        if not name or name.startswith("/") or ":" in name or ".." in name.split("/"):
            return None
        target = inside(Path(self.settings["comfy_path"]) / area, name)
        exists = bool(target and target.is_file())
        return {"name": name, "url": f"/files/{area}/{quote(name, safe='/')}",
                "exists": exists, "modified": _modified(target) if exists else None}

    def source(self, source):
        """The character's file for a loader's `from` {stage, node, slot}, or None."""
        if not self.character or not isinstance(source, dict):
            return None
        record = stage_record(self.character, source.get("stage"))
        if any((record or {}).get(check, {}).get("valid") is False for check in ("draftCheck", "sheetCheck")):
            return None
        outputs = (record or {}).get("outputs") or {}
        entries = outputs.get(str(source.get("node"))) if isinstance(outputs, dict) else None
        if not isinstance(entries, list) or not entries:
            return None
        chosen = next((e for e in entries if isinstance(e, dict) and e.get("slot") == source.get("slot")), None)
        chosen = chosen or next((e for e in entries if isinstance(e, dict)), None)
        if chosen is None or not isinstance(chosen.get("file"), str):
            return None
        return self.file_entry(chosen["file"])

    def text_of(self, entry):
        """Text of a character file (utf-8), or None."""
        if not entry or not entry.get("exists") or not self.char_dir:
            return None
        target = inside(self.char_dir, entry["name"])
        try:
            return target.read_text(encoding="utf-8")[:TEXT_LIMIT]
        except (OSError, ValueError, TypeError):
            return None

    def override(self, number, node_id):
        if not self.character:
            return None
        bucket = (self.character.get("inputs") or {}).get(str(number))
        return bucket.get(str(node_id)) if isinstance(bucket, dict) else None

    def files(self, entries):
        """Recorded outputs of one node, as the page lists them."""
        result = []
        for entry in entries or []:
            if isinstance(entry, dict) and isinstance(entry.get("file"), str):
                result.append({"name": entry["file"], "url": character_url(self.folder, entry["file"]),
                               "kind": entry.get("kind") or "other"})
        return result


def classify(title, input_titles):
    """'input', 'output' or None for a node title.

    1. A title equal to a title listed in extra.character_studio.inputs is an input.
    2. Otherwise a title that starts with the word INPUT or OUTPUT decides.
    3. Otherwise a title containing the word OUTPUT is an output, one containing INPUT an input.
    """
    text = title.strip()
    if text in {name.strip() for name in input_titles if isinstance(name, str)}:
        return "input"
    leading = LEADING_WORD.match(text)
    if leading:
        return "input" if leading.group(1).upper() == "INPUT" else "output"
    if OUTPUT_TITLE.search(text):
        return "output"
    if INPUT_TITLE.search(text):
        return "input"
    return None


def _link_origin(workflow, link_id):
    """Id of the node that feeds link `link_id` (ComfyUI links are [id, origin, origin slot, target, ...])."""
    for link in workflow.get("links") or []:
        if isinstance(link, list) and len(link) >= 4 and link[0] == link_id:
            return link[1]
        if isinstance(link, dict) and link.get("id") == link_id:
            return link.get("origin_id")
    return None


def _align_input(workflow, node, input_name, nodes, from_map, ctx):
    """{"name", "url"} of the character file that feeds the align node's input `input_name`, or None.

    The input is wired to an INPUT loader node; that loader's `from` names the earlier stage result.
    """
    link_id = None
    for item in node.get("inputs") or []:
        if isinstance(item, dict) and item.get("name") == input_name:
            link_id = item.get("link")
    if link_id is None:
        return None
    origin = nodes.get(str(_link_origin(workflow, link_id)))
    if origin is None:
        return None
    title = origin.get("title") if isinstance(origin.get("title"), str) else ""
    entry = ctx.source(from_map.get(title))
    if entry is None or not entry["exists"]:
        return None
    return {"name": entry["name"], "url": entry["url"]}


def _align_merged(workflow, number, ctx, titles):
    """Newest model file recorded for this stage's OUTPUT node that saves a 3D model, or None."""
    record = stage_record(ctx.character, number) if ctx.character else None
    recorded = (record or {}).get("outputs") or {}
    for node in workflow_nodes(workflow):
        title = node.get("title") if isinstance(node.get("title"), str) else ""
        if classify(title, titles) != "output" or node.get("type") not in MODEL_SAVERS:
            continue
        found = [item for item in ctx.files(recorded.get(str(node.get("id"))) if isinstance(recorded, dict) else None)
                 if item["kind"] == "model" and ctx.file_entry(item["name"])["exists"]]
        if found:
            return {"name": found[-1]["name"], "url": found[-1]["url"]}
    return None


def _applied(stored):
    """The values the last run used, as the page shows them: x, y, z, scale, width, height, depth (absent = 100)."""
    if not isinstance(stored, dict):
        return None
    values = {}
    for key, default in ALIGN_DEFAULTS.items():
        value = stored.get(key)
        values[key] = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else float(default)
    return values


def _align_block(workflow, number, ctx, from_map, titles):
    """The `align` object of a stage whose workflow has the head/body alignment node, else None."""
    node = next((item for item in workflow_nodes(workflow) if item.get("type") == ALIGN_NODE), None)
    if node is None:
        return None
    nodes = {str(item.get("id")): item for item in workflow_nodes(workflow)}
    record = stage_record(ctx.character, number) if ctx.character else None
    stored = (record or {}).get("align")
    stored = stored if isinstance(stored, dict) else {}
    widgets = ctx.override(number, node.get("id"))
    widgets = widgets if isinstance(widgets, dict) else {}
    saved = {}
    for key, widget, _low, _high, _label in ALIGN_LIMITS:
        value = widgets.get(widget)
        saved[key] = value if isinstance(value, (int, float)) and not isinstance(value, bool) else ALIGN_DEFAULTS[key]
    return {
        "node": node.get("id"),
        "head": _align_input(workflow, node, ALIGN_INPUTS[0], nodes, from_map, ctx),
        "body": _align_input(workflow, node, ALIGN_INPUTS[1], nodes, from_map, ctx),
        "merged": _align_merged(workflow, number, ctx, titles),
        "references": {
            "front": _align_input(workflow, node, ALIGN_REFERENCES[0], nodes, from_map, ctx),
            "side": _align_input(workflow, node, ALIGN_REFERENCES[1], nodes, from_map, ctx),
        },
        "auto": stored.get("auto") if isinstance(stored.get("auto"), dict) else None,
        "applied": _applied(stored.get("values")),
        "saved": saved,
        "ranges": ALIGN_RANGES,
    }


def _first_value(node):
    values = node.get("widgets_values")
    return values[0] if isinstance(values, list) and values else None


def _input_item(node, from_map, number, ctx):
    node_type = node.get("type") or ""
    title = node.get("title") if isinstance(node.get("title"), str) else ""
    values = node.get("widgets_values")
    first = _first_value(node)
    source = from_map.get(title)
    item = {"node": node.get("id"), "title": title, "nodeType": node_type, "from": source}
    if node_type in IMAGE_LOADERS or node_type in MODEL_LOADERS:
        kind = "image" if node_type in IMAGE_LOADERS else "model"
        item.update(kind=kind, value=first, file=ctx.source(source) if source else ctx.saved_input(first))
    elif node_type == GEOMETRY_LOADER or node_type in NATIVE_CACHE_LOADERS:
        item.update(kind="checkpoint", value=first, file=ctx.source(source) if source else None)
    elif node_type in TEXT_NODES:
        if source:  # filled by an earlier stage's result: show that text, not an editable box
            text = source_text(ctx.settings, ctx.root, ctx.character, source) if ctx.settings and ctx.root else None
            entry = ctx.source(source) if text is None else None
            if text is None:
                text = ctx.text_of(entry)
            item.update(kind="text", value=text if text is not None else first, file=entry, editable=False)
        else:
            override = ctx.override(number, node.get("id"))
            item.update(kind="text", value=override if override is not None else first,
                        file=None, editable=True)
    else:
        item.update(kind="other", value=values if isinstance(values, list) else None)
    return item


def _output_item(node, ctx, number):
    node_type = node.get("type") or ""
    title = node.get("title") if isinstance(node.get("title"), str) else ""
    first = _first_value(node)
    record = stage_record(ctx.character, number) if ctx.character else None
    recorded = (record or {}).get("outputs") or {}
    files = ctx.files(recorded.get(str(node.get("id"))) if isinstance(recorded, dict) else None)
    item = {"node": node.get("id"), "title": title, "nodeType": node_type}
    if node_type in IMAGE_SAVERS or node_type in MODEL_SAVERS:
        kind = "image" if node_type in IMAGE_SAVERS else "model"
        prefix = first if isinstance(first, str) else None
        note = None if prefix else "No filename prefix is set on this node."
        item.update(kind=kind, prefix=prefix, files=files, count=len(files), note=note)
    elif node_type in NATIVE_CACHE_SAVERS:
        item.update(kind="checkpoint", prefix=first, files=files, count=len(files), note=None)
    else:
        if files or node_type == GEOMETRY_SAVER:
            note = None
        elif node_type in HANDOFF_NODES:
            note = HANDOFF_NOTE
        else:
            note = NOT_SAVED
        item.update(kind="other", prefix=None, files=files, count=len(files), note=note)
    return item


def _preview_items(nodes, record, ctx, number):
    settings = ctx.settings
    temp = Path(settings["comfy_path"]) / "temp" if settings and settings.get("comfy_path") else None
    recorded = {str(item["node"]): item for item in (record or {}).get("previews") or []
                if isinstance(item, dict) and "node" in item}
    configured = {str(node["id"]): node for node in nodes
                  if node.get("type") == PREVIEW_3D and node.get("mode") not in (2, 4)}
    for node_id in dict.fromkeys((*configured, *recorded)):
        result = recorded.get(node_id, {})
        title = configured.get(node_id, {}).get("title") or result.get("title")
        title = title or f"Preview 3D #{node_id}"
        names = result.get("files") or []
        files = []
        saved = {}
        for relative in result.get("saved") or []:
            if not isinstance(relative, str):
                continue
            name = relative.rsplit("/", 1)[-1]
            if not is_preview_file(name) or relative != f"Stage{number:03d}/previews/{name}":
                continue
            entry = ctx.file_entry(relative)
            if entry["exists"]:
                saved[name] = entry["url"]
        for index, name in enumerate(names, start=1):
            if not is_preview_file(name):
                continue
            url = saved.get(name)
            if not url and temp is not None:
                path = inside(temp, name)
                if path and path.is_file():
                    url = f"/files/preview/{name}"
            if url:
                label = title if len(names) == 1 else f"{title} ({index})"
                files.append({"name": label, "kind": "model", "url": url})
        note = "Preview expired. Run this stage again to regenerate it." if names and not files else None
        yield {"node": node_id, "title": title, "nodeType": PREVIEW_3D, "kind": "model",
               "files": files, "count": len(files), "note": note}


def current_reference_file(master_name, number, name):
    """Old concept/body/side files remain on disk, but cannot feed the revised route."""
    prefixes={1:"Character_Concept_",25:"Prepared_Body_Reference_",
              60:"Qwen_Prepared_Body_Turnaround_",61:"Qwen_Prepared_Body_"}
    if master_name in V12_WORKFLOWS and master_name != TAB_WORKFLOWS["testing"]:
        prefixes.update({i:"BaseBald_" for i in (1,26,27,28,60,61,62,63)})
    prefix=prefixes.get(number)
    filename=Path(name).name
    if master_name == TAB_WORKFLOWS["creation"] and number == 26:
        if re.fullmatch(r"Stage4_NMKD_4096_(Front|Left|Right|Back)_\d{5,}\.png",filename):
            return True
    return (master_name not in V12_WORKFLOWS or not prefix or
            filename.startswith(prefix))


def _prompt_widgets(workflow):
    """Find editable, unwired text widgets that ultimately feed a real output."""
    meta, _from, titles = workflow_meta(workflow)
    nodes = {str(n["id"]): n for n in workflow_nodes(workflow)}
    incoming = {}
    for link in workflow.get("links") or []:
        if isinstance(link, dict):
            a, b = link["origin_id"], link["target_id"]
        else:
            _, a, _, b, *_ = link
        incoming.setdefault(str(b), set()).add(str(a))
    pending = [key for key, n in nodes.items()
               if classify(n.get("title") or "", titles) == "output"]
    reachable = set()
    while pending:
        key = pending.pop()
        if key not in reachable:
            reachable.add(key)
            pending.extend(incoming.get(key, ()))

    for key, node in nodes.items():
        if key not in reachable or node.get("mode", 0) in (2, 4):
            continue
        title = node.get("title") or node.get("type") or "Prompt"
        kind = node.get("type")
        named = node.get("widgets_values_named") or {}
        raw = node.get("widgets_values")
        linked = {item.get("name") for item in node.get("inputs", ())
                  if item.get("link") is not None}
        fields = {"prompt": "Positive prompt", "positive_prompt": "Positive prompt",
                  "negative_prompt": "Negative prompt", "system_prompt": "System prompt"}
        if kind == "CLIPTextEncode":
            fields["text"] = "Text prompt"
        if kind in TEXT_NODES and classify(title, titles) != "input":
            fields["value"] = "Generic prompt"
        if kind == "StringConcatenate":
            fields.update(string_a="Prompt text A", string_b="Prompt text B")

        for field, label in fields.items():
            value = named.get(field)
            if value is None and field in ("text", "value") and isinstance(raw, list) and raw:
                value = raw[0]
            if isinstance(value, str) and field not in linked:
                if field == "value" and value.lstrip().startswith(("{", "[")):
                    continue  # JSON settings, not a human prompt.
                yield node, field, f"{title} / {label}", value


def _project_prompt_values(character, master, stage):
    return (character or {}).get("workflowPrompts", {}).get(master, {}).get(str(stage), {})


def prompts_save_to_workflow(master, stage):
    return master == TAB_WORKFLOWS["creation"] and stage in (1, 60)


def project_prompt_inputs(workflow, master, stage, character):
    saved = _project_prompt_values(character, master, stage)
    rows = []
    shared = prompts_save_to_workflow(master, stage)
    for node, field, label, default in _prompt_widgets(workflow):
        key = f"{node['id']}/{field}"
        legacy = saved.get(key)
        rows.append({"key": key, "label": label, "text": default if shared else saved.get(key, default),
                     "default": default, "overridden": not shared and key in saved,
                     "saveToJson": shared,
                     "legacyProjectText": legacy if shared and isinstance(legacy, str) and legacy != default else None})
    return rows


def bind_project_prompts(workflow, master, stage, character):
    """Bind declared native widget text into the job copy, never onto disk."""
    if prompts_save_to_workflow(master, stage):
        return {}  # The workflow is authoritative; keep but do not apply older project text.
    saved = _project_prompt_values(character, master, stage)
    used = {}
    if not saved:
        return used
    for node, field, _label, _default in _prompt_widgets(workflow):
        key = f"{node['id']}/{field}"
        if isinstance(saved.get(key), str):
            node.setdefault("widgets_values_named", {})[field] = saved[key]
            used[key] = saved[key]
    return used


def _read_stage(path, number, ctx):
    stage = {"number": number, "file": path.name, "title": f"Stage {number}",
             "modified": _modified(path), "problems": [], "inputs": [], "outputs": [], "align": None,
             "run": stage_record(ctx.character, number) if ctx.character else None}
    try:
        workflow = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        stage["problems"] = [f"This stage file could not be read: {error}"]
        return stage
    if not isinstance(workflow, dict):
        stage["problems"] = ["This stage file does not hold a workflow object."]
        return stage
    extra = workflow.get("extra") if isinstance(workflow.get("extra"), dict) else {}
    meta = extra.get("character_studio") if isinstance(extra.get("character_studio"), dict) else {}
    stage["automaticStageId"] = bool(meta.get("automaticStageId"))
    if isinstance(meta.get("stageTitle"), str) and meta["stageTitle"]:
        stage["title"] = meta["stageTitle"]
    if isinstance(meta.get("problems"), list):
        stage["problems"] = [str(problem) for problem in meta["problems"]]
    meta, from_map, titles = workflow_meta(workflow)
    nodes = workflow_nodes(workflow)
    stage["promptInputs"] = project_prompt_inputs(workflow, (ctx.settings or {}).get("master_workflow") or meta.get("generatedFrom"), number, ctx.character)
    for node in nodes:
        if number >= 4 and node.get("type") == PREVIEW_3D:
            continue
        title = node.get("title") if isinstance(node.get("title"), str) else ""
        role = classify(title, titles)
        if role == "output":
            output = _output_item(node, ctx, number)
            files=output.get("files",[])
            fresh=[f for f in files if current_reference_file(meta.get("generatedFrom"),number,f["name"])]
            if files and not fresh:
                output.update(files=[],count=0,note="Previous reference retained. Run this stage again for the revised route.")
                stage["run"]=None
            stage["outputs"].append(output)
        elif role == "input":
            item = _input_item(node, from_map, number, ctx)
            src=item.get("from")
            file=item.get("file")
            if src and file and not current_reference_file(meta.get("generatedFrom"),src.get("stage"),file["name"]):
                item.update(file=None,previousReference=True)
            stage["inputs"].append(item)
            if node.get('type') in TEXT_NODES and item.get('from') and ctx.settings and ctx.root:
                if source_text(ctx.settings, ctx.root, ctx.character, item['from']) is not None:
                    stale = f"{title}: text from stage {item['from'].get('stage')}; fill it in before running"
                    stage['problems'] = [p for p in stage['problems'] if p != stale]
    run = stage["run"] or {}
    if run.get("status") == "done" and run.get("outputs") and stage["outputs"]:
        if all(str(output["node"]) not in run["outputs"] for output in stage["outputs"]):
            stage["run"] = None
    if number >= 4:
        stage["outputs"].extend(_preview_items(nodes, run, ctx, number))
    stage["align"] = _align_block(workflow, number, ctx, from_map, titles)
    if number == 26:
        saved_review = run.get("fitReview") or {}
        stage["fitReview"] = {}
        for field, suffix in (("previousPaint", ".png"), ("automaticGeometry", ".glb")):
            relative = saved_review.get(field)
            if isinstance(relative, str) and relative.startswith("Stage026/") and relative.endswith(suffix):
                file = ctx.file_entry(relative)
                if file["exists"]:
                    stage["fitReview"][field] = file
        painter = next((node for node in nodes if node.get("id") == 3022
                        and node.get("type") == "CharacterStudioReferencePaint"), None)
        if painter:
            linked = next((item.get("link") for item in painter.get("inputs", ())
                           if item.get("name") == "model_3d"), None)
            source_id = next((edge[1] for edge in workflow.get("links") or []
                              if isinstance(edge, list) and len(edge) >= 2 and edge[0] == linked), None)
            model_loader = next((node for node in nodes
                                 if node.get("id") == source_id and node.get("type") in MODEL_LOADERS), None)
            if model_loader:
                model_path = (model_loader.get("widgets_values_named") or {}).get("model_file")
                if isinstance(model_path, str) and model_path.lower().endswith(".glb"):
                    stock = ctx.saved_input(model_path)
                    if stock and stock.get("exists"):
                        stage["fitStockMesh"] = stock
            value = (painter.get("widgets_values_named") or {}).get("mpfb_shape_trial", "")
            try:
                stage["fitCamera"] = json.loads(value).get("camera")
            except (ValueError, AttributeError, TypeError):
                pass
    return stage


def read_stages(settings, root, character=None):
    """The response of GET /api/stages. Never raises for a missing or broken file."""
    folder, master_name, files = stage_files(settings, root)
    master = folder / master_name
    char_dir = None
    summary = None
    if character and character.get("folder"):
        char_dir = output_dir(root) / character["folder"]
        summary = {"folder": character["folder"], "name": character.get("name") or character["folder"],
                   "assetNames": character.get("assetNames") or {}}
    ctx = _Context(character, char_dir, settings, root)
    result = {"master": master_name, "masterModified": _modified(master), "folder": str(folder),
              "character": summary, "stages": []}
    if not master.is_file():
        result["error"] = f"Master workflow not found: {master}"
        return result
    result["stages"] = [_read_stage(path, number, ctx) for number, path in files.items()]
    return result


def read_tab_stages(settings, root, character=None):
    listing = {tab: read_stages(tab_settings(settings, tab), root, character)
               for tab in TAB_WORKFLOWS}
    current = listing["creation"]
    all_stages = {}
    for tab, pane in listing.items():
        if tab != "testing":
            for stage in pane["stages"]:
                all_stages.setdefault(stage["number"], stage)
    return {**current, "stages": list(all_stages.values()), "tabs": listing}
