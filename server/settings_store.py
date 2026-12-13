"""Settings of Character Studio v2: settings/settings.json under ROOT, with defaults.

Only the keys in DEFAULTS are kept. A missing file means defaults; a broken file
also falls back to defaults (load() reports why, so the server can log it).

current_character is written by the server (the character the user opened or created),
not by the Settings form: validate() refuses it as an unknown setting.
"""
import json
import os
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

DEFAULTS = {
    "comfy_path": os.environ.get("CHARACTER_STUDIO_COMFYUI", str(Path.home() / "ComfyUI")),
    "comfy_url": "http://127.0.0.1:8188",
    "workflows_folder": "comfyui_workflows",
    "master_workflow": "Character_Base_v12.json",
    "port": 8191,
    "current_character": None,
}
INTERNAL = {"current_character"}

# Serialises read-modify-write of the settings file between HTTP and run threads.
LOCK = threading.RLock()


class SettingsError(ValueError):
    """A setting value the user may fix; the message is shown to them."""


def settings_file(root):
    return Path(root) / "settings" / "settings.json"


def _safe_folder_name(value):
    return (isinstance(value, str) and value not in ("", ".", "..")
            and not any(ch in value for ch in "/\\:\0") and len(value) <= 120)


def _check(key, value, strict=True):
    """Return the cleaned value or raise SettingsError. strict=False skips filesystem checks."""
    if key == "port":
        if isinstance(value, bool) or not isinstance(value, int) or not 1024 <= value <= 65535:
            raise SettingsError("port must be a whole number from 1024 to 65535.")
        return value
    if key == "current_character":
        return value if _safe_folder_name(value) else None
    if not isinstance(value, str) or not value.strip():
        raise SettingsError(f"{key} must be a non-empty text value.")
    value = value.strip()
    if key == "comfy_path":
        if strict and not (Path(value) / "main.py").is_file():
            raise SettingsError(f"comfy_path must be the ComfyUI folder that contains main.py. Not found: {value}")
        return value
    if key == "comfy_url":
        parts = urlsplit(value)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise SettingsError("comfy_url must start with http:// or https:// and name a host, e.g. http://127.0.0.1:8188")
        try:
            parts.port  # raises ValueError for a bad port number
        except ValueError:
            raise SettingsError("comfy_url has an invalid port number.") from None
        return value.rstrip("/")
    if key == "master_workflow":
        if not value.lower().endswith(".json") or "/" in value or "\\" in value:
            raise SettingsError("master_workflow must be the file name of a .json workflow in the workflows folder.")
        return value
    return value  # workflows_folder: a relative (to ROOT) or absolute folder path


def validate(update):
    """Validate the keys of a POST body. Returns the cleaned subset or raises SettingsError."""
    if not isinstance(update, dict):
        raise SettingsError("The settings must be sent as a JSON object.")
    clean = {}
    for key, value in update.items():
        if key not in DEFAULTS or key in INTERNAL:
            raise SettingsError(f"Unknown setting: {key}.")
        clean[key] = _check(key, value)
    return clean


def load(root):
    """Return (settings, warning). warning is None or a text describing a problem with the file."""
    settings = dict(DEFAULTS)
    path = settings_file(root)
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return settings, None
    except OSError as error:
        return settings, f"Could not read {path}; defaults are used: {error}"
    try:
        data = json.loads(raw)
    except ValueError as error:
        return settings, f"{path} is not valid JSON; defaults are used: {error}"
    if not isinstance(data, dict):
        return settings, f"{path} must hold a JSON object; defaults are used."
    warnings = []
    for key in DEFAULTS:
        if key in data:
            try:
                settings[key] = _check(key, data[key], strict=False)
            except SettingsError as error:
                warnings.append(f"{key}: {error}")
    return settings, ("; ".join(warnings) or None)


def save(root, settings):
    """Write the complete settings object atomically."""
    path = settings_file(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name("settings.json.tmp")
    temp.write_text(json.dumps(settings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for attempt in range(8):  # a short Windows sharing violation is waited out
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.05 * (attempt + 1))


def update(root, changes):
    """Merge `changes` into the saved settings under LOCK. Returns the merged settings."""
    with LOCK:
        current, _warning = load(root)
        merged = {**current, **changes}
        save(root, merged)
        return merged
