"""Character Studio Stage Workflows: keeps one isolated sub workflow per stage of each master workflow in config.json.
A background watcher regenerates the subs next to the master whenever the master is saved
(see stage_workflows.py). Paths in config.json are relative to the ComfyUI folder (or absolute)."""
import json
from pathlib import Path

import folder_paths

from .stage_workflows import move_masters, watch

_config = json.loads((Path(__file__).parent/'config.json').read_text(encoding='utf-8'))
_base = Path(folder_paths.base_path)
_path = lambda p: str(p if Path(p).is_absolute() else _base/p)
move_masters([(_path(m['from']), _path(m['to'])) for m in _config.get('move', [])])
watch([_path(m) for m in _config['masters']],
      {'output': folder_paths.get_output_directory(), 'input': folder_paths.get_input_directory()},
      float(_config.get('check_seconds', 2)))

from .geometry_checkpoint import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

from . import native_cache

NODE_CLASS_MAPPINGS = {**NODE_CLASS_MAPPINGS, **native_cache.NODE_CLASS_MAPPINGS}
NODE_DISPLAY_NAME_MAPPINGS = {**NODE_DISPLAY_NAME_MAPPINGS, **native_cache.NODE_DISPLAY_NAME_MAPPINGS}

WEB_DIRECTORY = "./web"
