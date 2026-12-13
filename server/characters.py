"""Characters of Character Studio v2: ROOT/output/<YYYYMMDD>_<Name>/ with character.json.

A character folder holds character.json and one StageNNN folder per stage with results.
character.json is written atomically (temp file + os.replace) under LOCK, so the run thread
and HTTP threads never interleave a read-modify-write.
"""
import hashlib
import json
import re
import shutil
import tempfile
import unicodedata
import math
import os
import threading
import time
from datetime import datetime
from pathlib import Path

NAME_LIMIT = 60
OUTPUT_FOLDER = "output"
CHARACTER_FILE = "character.json"
TEMP_FILE = "character.json.tmp"

# Head/body alignment (Stage 7): the widget names of CharacterStudioHeadBodyAlign and their limits.
# width, height and depth are the per-axis head sizes (the node's optional width_percent ... depth_percent inputs);
# a saved align without them, or a request without them, means 100 %.
ALIGN_LIMITS = (  # (value key, widget name, low, high, label)
    ("x", "move_x_mm", -500, 500, "X"),
    ("y", "move_y_mm", -500, 500, "Y"),
    ("z", "move_z_mm", -500, 500, "Z"),
    ("scale", "size_percent", 50, 200, "Size"),
    ("width", "width_percent", 50, 200, "Width"),
    ("height", "height_percent", 50, 200, "Height"),
    ("depth", "depth_percent", 50, 200, "Depth"),
)
ALIGN_OPTIONAL = ("width", "height", "depth")
ALIGN_DEFAULTS = {"x": 0, "y": 0, "z": 0, "scale": 100, "width": 100, "height": 100, "depth": 100}

LOCK = threading.RLock()


class ApiError(Exception):
    """An error the HTTP layer returns as {"ok": false, "error": message} with this status."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status
        self.message = message


def output_dir(root):
    return Path(root) / OUTPUT_FOLDER


# Named handoff for people, separate from workflow-native StageNNN storage.
OUTPUT_CATEGORY_BY_TAB = {
    "creation": "characters", "clothes": "clothes", "armor": "armor",
    "hair": "hair", "headwear": "headwear", "accessories": "accessories",
    "tryon": "try_on", "export": "web_export", "testing": "testing",
}
DESIGN_OUTPUT_CATEGORIES = frozenset({"hair", "clothes", "armor", "headwear", "accessories"})
OUTPUT_CATEGORIES = frozenset(OUTPUT_CATEGORY_BY_TAB.values())
EXPORT_OWNER = ".project-source.json"
EXPORT_LOCK = threading.RLock()
WINDOWS_DEVICES = {"CON", "PRN", "AUX", "NUL", *(f"{stem}{i}" for stem in ("COM", "LPT") for i in range(10))}


def export_slug(name):
    """A Windows-safe folder part; keep Unicode letters and the user's case."""
    slug = slugify(unicodedata.normalize("NFC", clean_name(name))).strip("_-")
    if not slug:
        slug = "Character"
    return "_" + slug if slug.upper() in WINDOWS_DEVICES else slug


def _local_child(parent, name):
    """Do not follow a file symlink or a directory reparse point."""
    child = parent / name
    if child.is_symlink() or (getattr(child, "is_junction", lambda: False)()
                             or child.resolve() != parent.resolve() / name):
        raise OSError(f"Unexpected link at {child.name}.")
    return child


def _export_folder(root, directory, category, name):
    output = output_dir(root).resolve()
    directory = Path(directory)
    if directory.resolve() != output / directory.name:
        raise OSError("The character does not belong to this Studio output folder.")
    exports = _local_child(output, category)
    exports.mkdir(exist_ok=True)
    slug = export_slug(name)
    token = hashlib.sha256(directory.name.encode("utf-8")).hexdigest()[:12]
    for i in range(128):
        alias = slug if i == 0 else f"{slug}__{token}" if i == 1 else f"{slug}__{token}_{i}"
        matches = sorted((p for p in exports.iterdir() if p.name.casefold() == alias.casefold()),
                         key=lambda p: p.name)
        if matches:
            candidate = matches[0]
            try:
                owner = _local_child(_local_child(exports, candidate.name), EXPORT_OWNER)
                if len(matches) == 1 and json.loads(owner.read_text(encoding="utf-8")) == {"source": directory.name}:
                    return candidate
            except (OSError, ValueError):
                pass  # An unknown or unrelated folder is reserved; never claim it.
            continue
        target = _local_child(exports, alias)
        try:
            target.mkdir()
        except FileExistsError:
            continue
        with (target / EXPORT_OWNER).open("x", encoding="utf-8") as owner:
            json.dump({"source": directory.name}, owner, ensure_ascii=False)
        return target
    raise OSError("No unique folder for this character's named exports.")


def _export_digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _stage_export_copy(source, folder, expected=None):
    """Return a complete verified private copy on the target volume."""
    with tempfile.NamedTemporaryFile(dir=folder, prefix=".stage-export-", suffix=".tmp", delete=False) as f:
        temp = Path(f.name)
        try:
            with source.open("rb") as original:
                shutil.copyfileobj(original, f, 1024 * 1024)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        digest = _export_digest(temp)
        if digest != (expected if expected is not None else _export_digest(source)):
            raise OSError(f"Model copy verification failed: {source.name}.")
        return temp, digest
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def publish_named_outputs(root, directory, number, outputs, previews, prompt, model_savers,
                          *, category="characters", asset_name=None):
    """Publish byte-identical files after a successful stage; leave native receipts alone.

    Stable names are convenience copies. Replaced versions are archived by digest,
    without duplicating the current version or changing the workflow-native file.
    """
    if type(number) is not int or number < 1 or category not in OUTPUT_CATEGORIES:
        raise OSError("Invalid permanent stage ID or output category.")
    candidates = []
    for node, entries in outputs.items():
        if not isinstance(node, str) or not node.isascii() or not node.isdecimal():
            continue
        info = prompt.get(node, {})
        title = (info.get("_meta") or {}).get("title") or ""
        preferred = info.get("class_type") in model_savers and title.strip().upper().startswith("OUTPUT")
        for row in entries:
            native = row.get("file")
            slot = row.get("slot")
            if isinstance(native, str) and type(slot) is int and slot >= 0:
                candidates.append((False, not preferred, int(node), slot, native, row.get("kind") or "other", title))
    collected = {row[4] for row in candidates}
    for preview in previews:
        node = str(preview.get("node"))
        if not node.isascii() or not node.isdecimal():
            continue
        for slot, native in enumerate(preview.get("saved") or ()):
            if isinstance(native, str) and native not in collected:
                candidates.append((True, True, int(node), slot, native, "preview", preview.get("title") or ""))
    if not candidates:
        return []
    candidates.sort(key=lambda item: item[:5])
    if len({(preview, node, slot) for preview, _, node, slot, *_ in candidates}) != len(candidates):
        raise OSError("Duplicate output slots were not exported.")
    primary = next((i for i, (preview, _, _, _, native, kind, _) in enumerate(candidates)
                    if not preview and kind == "model" and Path(native).suffix.lower() == ".glb"), None)
    directory = Path(directory)
    with EXPORT_LOCK:
        data = read_character(directory)
        if data is None:
            raise OSError("The character receipt is not readable.")
        if category in DESIGN_OUTPUT_CATEGORIES:
            if asset_name is None:
                raise OSError(f"Set an asset name to publish named {category} files.")
            display_name = clean_asset_name(asset_name)
        else:
            display_name = data.get("name") or directory.name
        folder = _export_folder(root, directory, category, display_name)
        revisions = _local_child(folder, "_revisions")
        revisions.mkdir(exist_ok=True)
        versions = _local_child(revisions, f"ID{number}")
        versions.mkdir(exist_ok=True)
        artifacts, plan = [], []
        base = output_dir(root).resolve()
        manifest = _local_child(folder, f"ID{number}_Manifest.json")
        metadata = {"stageId": number, "sourceProject": directory.name, "outputs": artifacts}
        if category != "characters":
            metadata["category"] = category
            metadata["name"] = display_name
        known = {}
        if manifest.exists():
            prior = json.loads(manifest.read_text(encoding="utf-8"))
            if (not isinstance(prior, dict) or prior.get("stageId") != number
                    or prior.get("sourceProject") != directory.name):
                raise OSError(f"Existing {manifest.name} belongs to a different export.")
            known = {row["file"]: row for bucket in ("outputs", "retainedOutputs")
                     for row in (prior.get(bucket) or []) if isinstance(row, dict)
                     and isinstance(row.get("file"), str)}
        # Plan with native files and prior manifest before touching latest aliases.
        # In a normal run only the native output and named copy occupy disk.
        required = 1024 * 1024
        for i, (preview, _, node, slot, native, kind, title) in enumerate(candidates):
            relative = Path(native)
            source = (directory / relative).resolve()
            if (relative.is_absolute() or not relative.parts or relative.parts[0] != f"Stage{number:03d}"
                    or ".." in relative.parts or not source.is_relative_to(directory.resolve())
                    or not source.is_file()):
                raise OSError("A named export has an invalid native output path.")
            suffix = ("".join(relative.suffixes[-2:]).lower()
                      if relative.name.lower().endswith((".csgeo.pt", ".csmesh.pt", ".csvox.pt"))
                      else relative.suffix.lower())
            if not re.fullmatch(r"(?:\.[a-z0-9]{1,12}){1,2}", suffix):
                suffix = ".bin"
            output_base = f"ID{number}_{'Preview' if preview else 'Output'}"
            if i != primary:
                output_base += f"_Node{node}_{slot+1:02d}"
            alias = _local_child(folder, output_base + suffix)
            name = alias.relative_to(base).as_posix()
            old = known.pop(name, None)
            old_digest, old_revision = None, None
            if alias.exists():
                old_digest = _export_digest(alias)
                if old is None or old.get("sha256") != old_digest:
                    raise OSError(f"Existing {alias.name} does not match its named output manifest.")
                old_revision = _local_child(versions, f"{output_base}_{old_digest}{suffix}")
                if old_revision.exists() and _export_digest(old_revision) != old_digest:
                    raise OSError(f"Existing {alias.name} does not have a verified prior revision.")
            elif old is not None:
                raise OSError(f"Existing {manifest.name} refers to a missing latest file: {alias.name}.")
            digest = _export_digest(source)
            revision = _local_child(versions, f"{output_base}_{digest}{suffix}")
            if revision.exists() and _export_digest(revision) != digest:
                raise OSError(f"Named output revision verification failed: {alias.name}.")
            if digest != old_digest:
                required += source.stat().st_size
                if old_revision is not None:
                    required += alias.stat().st_size * (1 if old_revision.exists() else 2)
                plan.append((source, alias, digest, old_digest, old_revision))
            row = {"source": native, "file": name, "sha256": digest, "node": node, "slot": slot,
                   "kind": kind, "title": title,
                   "revision": revision.relative_to(base).as_posix() if revision.exists() else None}
            if old_revision is not None and old_digest != digest:
                row["previousRevision"] = old_revision.relative_to(base).as_posix()
            elif old and isinstance(old.get("previousRevision"), str):
                row["previousRevision"] = old["previousRevision"]
            artifacts.append(row)
        if known:
            metadata["retainedOutputs"] = list(known.values())
        if shutil.disk_usage(folder).free < required:
            raise OSError("Not enough disk space to safely publish and verify named outputs.")
        temporary, staged, promoted = [], [], []
        try:
            for source, alias, digest, old_digest, old_revision in plan:
                pending, _ = _stage_export_copy(source, folder, digest)
                temporary.append(pending)
                rollback = None
                if old_revision is not None:
                    rollback, _ = _stage_export_copy(alias, folder, old_digest)
                    temporary.append(rollback)
                    if not old_revision.exists():
                        archive, _ = _stage_export_copy(rollback, versions, old_digest)
                        temporary.append(archive)
                        try:
                            if os.name == "nt":
                                os.rename(archive, old_revision)  # Windows rename won't clobber.
                            else:
                                os.link(archive, old_revision)
                        except FileExistsError:
                            pass
                    if _export_digest(old_revision) != old_digest:
                        raise OSError(f"Named output revision verification failed: {alias.name}.")
                staged.append((pending, alias, digest, rollback))
            with tempfile.NamedTemporaryFile(dir=folder, prefix=".stage-export-", suffix=".tmp",
                                             delete=False, mode="w", encoding="utf-8") as f:
                manifest_pending = Path(f.name)
                temporary.append(manifest_pending)
                json.dump(metadata, f, ensure_ascii=False, indent=2)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            try:
                for pending, alias, digest, rollback in staged:
                    replace_with_retry(pending, alias)
                    promoted.append((alias, digest, rollback))
                replace_with_retry(manifest_pending, manifest)
            except OSError as failure:
                # A multi-file directory is not one atomic rename on Windows.
                # Keep the old manifest; restore only our verified promotions.
                problems = []
                for alias, digest, rollback in reversed(promoted):
                    try:
                        if _export_digest(alias) != digest:
                            raise OSError("Latest file changed during publishing.")
                        if rollback is not None:
                            replace_with_retry(rollback, alias)
                        else:
                            alias.unlink()
                    except OSError as error:
                        problems.append(f"{alias.name}: {error}")
                if problems:
                    raise OSError(f"{failure}; named output rollback incomplete: {'; '.join(problems)}") from failure
                raise
        finally:
            for path in temporary:
                path.unlink(missing_ok=True)
        return artifacts


def safe_folder(folder):
    """A single folder name: no separators, no dot names, no drive or NUL characters."""
    return (isinstance(folder, str) and folder not in ("", ".", "..") and len(folder) <= 120
            and not any(ch in folder for ch in "/\\:\0"))


def clean_name(value):
    """Trimmed name with inner whitespace collapsed, at most NAME_LIMIT characters."""
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise ApiError(400, "The name must be text.")
    text = " ".join(value.split())[:NAME_LIMIT]
    if not text:
        raise ApiError(400, "Enter a name for the character.")
    return text


def slugify(name):
    """Folder part of a name: whitespace becomes '_', only letters, digits, '_' and '-' are kept."""
    underscored = "_".join(name.split(" "))
    kept = "".join(ch for ch in underscored if ch.isalpha() or ch.isdecimal() or ch in "_-")
    return kept[:NAME_LIMIT]


def clean_asset_name(value):
    label = clean_name(value)
    if not any(ch.isalpha() or ch.isdecimal() for ch in label):
        raise ApiError(400, "An asset name needs at least one letter or digit.")
    return label


def set_asset_name(directory, tab, product, value):
    def mutate(data):
        data.setdefault("assetNames", {}).setdefault(tab, {})[product] = value
    return update(directory, mutate)


def read_character(directory):
    """The parsed character.json of a folder, or None when missing or broken."""
    try:
        data = json.loads((Path(directory) / CHARACTER_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if not isinstance(data.get("inputs"), dict):
        data["inputs"] = {}
    if not isinstance(data.get("stages"), dict):
        data["stages"] = {}
    return data


def write_character(directory, data):
    """Atomic write of character.json. Call with LOCK held."""
    directory = Path(directory)
    temp = directory / TEMP_FILE
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    replace_with_retry(temp, directory / CHARACTER_FILE)


def replace_with_retry(source, target, attempts=8):
    """os.replace that waits out a short Windows sharing violation (another thread may be reading the file)."""
    for attempt in range(attempts):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


def update(directory, mutate):
    """Read character.json, call mutate(data), write it back. Returns the new data."""
    with LOCK:
        data = read_character(directory)
        if data is None:
            raise ApiError(404, "The character folder has no readable character.json.")
        mutate(data)
        write_character(directory, data)
        return data


def find(root, folder):
    """Directory of an existing character folder, or None."""
    if not safe_folder(folder):
        return None
    directory = output_dir(root) / folder
    if not directory.is_dir() or not (directory / CHARACTER_FILE).is_file():
        return None
    return directory


def current(root, settings):
    """(directory, data) of the current character, or (None, None)."""
    directory = find(root, settings.get("current_character"))
    if directory is None:
        return None, None
    data = read_character(directory)
    if data is None:
        return None, None
    return directory, data


def create(root, name):
    """Create the folder and character.json for `name`. Returns (directory, data)."""
    clean = clean_name(name)
    slug = slugify(clean)
    if not slug:
        raise ApiError(400, "The name needs at least one letter or digit.")
    folder = f"{datetime.now().strftime('%Y%m%d')}_{slug}"
    base = output_dir(root)
    with LOCK:
        base.mkdir(parents=True, exist_ok=True)
        directory = base / folder
        try:
            directory.mkdir()
        except FileExistsError:
            raise ApiError(400, f"A character folder named {folder} already exists. Open it instead.") from None
        data = {"name": clean, "folder": folder, "created": datetime.now().astimezone().isoformat(timespec="seconds"),
                "inputs": {}, "stages": {}}
        write_character(directory, data)
    return directory, data


def _summary(directory, data):
    stages = data.get("stages") or {}
    done = sorted(int(key) for key, record in stages.items()
                  if key.isdecimal() and isinstance(record, dict) and record.get("status") == "done")
    moments = [record.get(field) for record in stages.values() if isinstance(record, dict)
               for field in ("finished", "started") if isinstance(record.get(field), str)]
    return {"folder": directory.name, "name": data.get("name") or directory.name,
            "created": data.get("created"), "done": done,
            "lastRun": max(moments) if moments else None}


def list_characters(root):
    """Summaries of every character folder, newest first."""
    base = output_dir(root)
    items = []
    try:
        entries = list(os.scandir(base))
    except OSError:
        return items
    for entry in entries:
        if not entry.is_dir():
            continue
        directory = Path(entry.path)
        data = read_character(directory)
        if data is not None and (directory / CHARACTER_FILE).is_file():
            items.append(_summary(directory, data))
    items.sort(key=lambda item: (item.get("created") or "", item["folder"]), reverse=True)
    return items


def align_values(values):
    """{"x","y","z","scale","width","height","depth"} as floats, or ApiError 400 naming the first field that is not
    a number or out of range. width, height and depth may be left out: they are then 100."""
    if not isinstance(values, dict):
        raise ApiError(400, "values must be an object with x, y, z and scale.")
    clean = {}
    for key, _widget, low, high, label in ALIGN_LIMITS:
        if key in ALIGN_OPTIONAL and key not in values:
            clean[key] = float(ALIGN_DEFAULTS[key])
            continue
        value = values.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ApiError(400, f"{label} must be a number from {low} to {high}.")
        if not low <= value <= high:
            raise ApiError(400, f"{label} must be from {low} to {high}.")
        clean[key] = float(value)
    return clean


def set_align(directory, stage, node, values):
    """Save the alignment values (clean output of align_values) as widget overrides of the align node.

    The override is an object {"move_x_mm", "move_y_mm", "move_z_mm", "size_percent", "width_percent",
    "height_percent", "depth_percent"}; other keys of an existing object are kept.
    """
    def mutate(data):
        inputs = data.setdefault("inputs", {})
        bucket = inputs.setdefault(str(stage), {})
        current = bucket.get(str(node))
        widgets = dict(current) if isinstance(current, dict) else {}
        for key, widget, _low, _high, _label in ALIGN_LIMITS:
            widgets[widget] = values[key]
        bucket[str(node)] = widgets
    return update(directory, mutate)


def set_input(directory, stage, node, value):
    """Save (or with an empty value clear) the text override of one input node."""
    def mutate(data):
        inputs = data.setdefault("inputs", {})
        bucket = inputs.setdefault(str(stage), {})
        if value is None or value == "":
            bucket.pop(str(node), None)
            if not bucket:
                inputs.pop(str(stage), None)
        else:
            bucket[str(node)] = value
    return update(directory, mutate)


def set_workflow_prompt(directory, master, stage, key, value):
    """Save one prompt on a character project, namespaced by native workflow and stage."""
    def mutate(data):
        prompts = data.setdefault("workflowPrompts", {})
        workflow = prompts.setdefault(master, {})
        fields = workflow.setdefault(str(stage), {})
        if value is None:
            fields.pop(key, None)
            if not fields:
                workflow.pop(str(stage), None)
            if not workflow:
                prompts.pop(master, None)
            if not prompts:
                data.pop("workflowPrompts", None)
        else:
            fields[key] = value
    return update(directory, mutate)


def stage_record(data, number):
    record = data.get("stages", {}).get(str(number))
    return record if isinstance(record, dict) else None
