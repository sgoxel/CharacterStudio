"""Lossless ComfyUI checkpoints for native TRELLIS voxels and meshes."""
import inspect
import logging
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

import comfy.model_management
import folder_paths
from comfy_api.latest import Types


DIRECTORY = "CharacterStudioCache"
CATEGORY = "Character Studio/Cache"
MESH_SUFFIX = ".csmesh.pt"
VOXEL_SUFFIX = ".csvox.pt"
MESH_FIELDS = frozenset(inspect.signature(Types.MESH).parameters)


_METADATA_TAG = "CharacterStudio.native-cache.v2"


def _pack_bytes(raw):
    return torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy())


def _cpu(value):
    # Keep the serialized representation compatible with weights_only=True.
    if isinstance(value, (np.ndarray, np.generic)):
        array = np.asarray(value)
        if array.dtype.hasobject or array.dtype.fields is not None or array.dtype.metadata is not None:
            raise ValueError(f"Unsupported NumPy dtype in native cache: {array.dtype!r}.")
        kind = "array" if isinstance(value, np.ndarray) else "scalar"
        return (_METADATA_TAG, kind, array.dtype.str, array.shape, _pack_bytes(array.tobytes()))
    if type(value) is bytes:
        return (_METADATA_TAG, "bytes", _pack_bytes(value))
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        if not all(type(key) in (str, int, float, bool, bytes, type(None)) for key in value):
            raise ValueError("Native cache metadata keys must be primitive values.")
        return {key: _cpu(item) for key, item in value.items()}
    if type(value) in (list, tuple):
        items = type(value)(_cpu(item) for item in value)
        if type(value) is tuple and value and type(value[0]) is str and value[0] == _METADATA_TAG:
            return (_METADATA_TAG, "tuple", list(items))
        return items
    if type(value) in (str, int, float, bool, bytes, type(None)):
        return value
    raise ValueError(f"Unsupported metadata value in native cache: {type(value).__name__}.")



def _unpack_bytes(data):
    if not isinstance(data, torch.Tensor) or data.dtype != torch.uint8 or data.ndim != 1:
        raise ValueError("Invalid binary metadata in native cache.")
    return data.numpy().tobytes()


def _restore_metadata(value):
    if type(value) is dict:
        return {key: _restore_metadata(item) for key, item in value.items()}
    if type(value) is list:
        return [_restore_metadata(item) for item in value]
    if type(value) is not tuple:
        return value
    if not value or type(value[0]) is not str or value[0] != _METADATA_TAG:
        return tuple(_restore_metadata(item) for item in value)
    if len(value) == 3 and value[1] == "tuple" and type(value[2]) is list:
        return tuple(_restore_metadata(item) for item in value[2])
    if len(value) == 3 and value[1] == "bytes":
        return _unpack_bytes(value[2])
    if len(value) != 5 or value[1] not in ("array", "scalar"):
        raise ValueError("Invalid NumPy metadata in native cache.")
    _, kind, dtype_text, shape, data = value
    if (type(dtype_text) is not str or type(shape) is not tuple
            or any(type(size) is not int or size < 0 for size in shape)
            or (kind == "scalar" and shape != ())):
        raise ValueError("Invalid NumPy metadata in native cache.")
    dtype = np.dtype(dtype_text)
    if (dtype.hasobject or dtype.fields is not None or dtype.metadata is not None
            or not isinstance(data, torch.Tensor) or data.numel() != math.prod(shape) * dtype.itemsize):
        raise ValueError("Invalid NumPy data in native cache.")
    raw = _unpack_bytes(data)
    array = (np.frombuffer(raw, dtype=dtype).copy().reshape(shape)
             if dtype.itemsize else np.empty(shape, dtype=dtype))
    return array[()] if kind == "scalar" else array


def _mesh_fields(data):
    extra = {name: value for name, value in data.items() if name not in MESH_FIELDS}
    for name in extra:
        if not isinstance(name, str) or name.startswith("__") or hasattr(Types.MESH, name):
            raise ValueError(f"Unsupported native mesh attribute: {name!r}.")
    return extra


def _mesh_dimensions(data):
    vertices = data["vertices"]
    counts = data.get("vertex_counts")
    result = []
    for index, batch in enumerate(vertices):
        points = batch if counts is None else batch[:int(counts[index])]
        if not points.numel():
            result.append(None)
            continue
        low, high = points.amin(dim=0).tolist(), points.amax(dim=0).tolist()
        sizes = [b - a for a, b in zip(low, high)]
        result.append(sizes if all(math.isfinite(size) for size in sizes) else None)
    return result


def _root():
    return (Path(folder_paths.get_output_directory()).resolve() / DIRECTORY)


def _path(filename, suffix):
    root = _root()
    path = (root / filename).resolve()
    if not path.is_relative_to(root) or not path.name.endswith(suffix) or not path.is_file():
        raise ValueError(f"Cache file '{filename}' is missing. Save a {suffix} file under output/{DIRECTORY} first.")
    return path


def _save(payload, prefix, suffix):
    root = _root()
    prefix = prefix.strip()
    if not prefix or not (root / prefix).resolve().is_relative_to(root):
        raise ValueError(f"Use a filename prefix relative to output/{DIRECTORY}.")
    folder, stem, counter, _, _ = folder_paths.get_save_image_path(prefix, str(root))
    folder = Path(folder).resolve()
    if not folder.is_relative_to(root):
        raise ValueError(f"Cache files must stay under output/{DIRECTORY}.")
    path = folder / f"{stem}_{counter:05d}{suffix}"
    with NamedTemporaryFile(dir=folder, suffix=".tmp", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        torch.save({"version": 2, **payload}, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    relative = path.relative_to(root).as_posix()
    logging.info("[Character Studio Cache] Saved %s/%s", DIRECTORY, relative)
    return {"ui": {"cache_files": [{"filename": path.name,
                                   "subfolder": (Path(DIRECTORY) / path.parent.relative_to(root)).as_posix(),
                                   "type": "output"}]},
            "result": (str(path),)}


def _load(filename, suffix, kind):
    blob = torch.load(_path(filename, suffix), map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(blob, dict) or blob.get("version") not in (1, 2) or blob.get("kind") != kind:
        raise ValueError(f"'{filename}' is not a supported Character Studio {kind} cache.")
    return _restore_metadata(blob["data"]) if blob["version"] == 2 else blob["data"]


class _SaveCache:
    CATEGORY = CATEGORY
    FUNCTION = "save"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            cls.socket: (cls.socket_type,),
            "filename_prefix": ("STRING", {"default": cls.socket,
                "tooltip": f"Filename or subfolder/name under ComfyUI output/{DIRECTORY}."}),
            "save_cache": ("BOOLEAN", {"default": True, "tooltip": "Turn off to pass through without writing a file."}),
        }}


class _LoadCache:
    CATEGORY = CATEGORY
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"filename": ("STRING", {
            "default": "",
            "tooltip": f"Saved cache path or a filename relative to output/{DIRECTORY}.",
        })}}

    @classmethod
    def VALIDATE_INPUTS(cls, filename=None):
        # ComfyUI resolves a connected filename only when the upstream saver runs.
        if filename is not None:
            try:
                _path(filename, cls.suffix)
            except ValueError as error:
                return str(error)
        return True

    @classmethod
    def IS_CHANGED(cls, filename=None):
        if filename is not None:
            stat = _path(filename, cls.suffix).stat()
            return (stat.st_mtime_ns, stat.st_size)


class CharacterStudioSaveVoxelColors(_SaveCache):
    socket = "voxel_colors"
    socket_type = "VOXEL"
    RETURN_TYPES = ("VOXEL", "STRING")
    RETURN_NAMES = ("voxel_colors", "cache_path")
    DESCRIPTION = "Save sparse voxel coordinates, color/PBR channels and resolution, and return the full cache path."

    def save(self, voxel_colors, filename_prefix, save_cache=True):
        if not save_cache:
            return (voxel_colors, "")
        if voxel_colors.voxel_colors is None:
            raise ValueError("Connect a VOXEL output with decoded colors, such as TRELLIS node #1066.")
        data = {"data": _cpu(voxel_colors.data), "voxel_colors": _cpu(voxel_colors.voxel_colors),
                "resolution": voxel_colors.resolution}
        result = _save({"kind": "voxels", "data": data}, filename_prefix, VOXEL_SUFFIX)
        result["result"] = (voxel_colors, *result["result"])
        return result


class CharacterStudioLoadVoxelColors(_LoadCache):
    suffix = VOXEL_SUFFIX
    RETURN_TYPES = ("VOXEL",)
    RETURN_NAMES = ("voxel_colors",)
    DESCRIPTION = "Restore native sparse TRELLIS voxel colors for projection or PBR baking."

    def load(self, filename):
        data = _load(filename, self.suffix, "voxels")
        device = comfy.model_management.intermediate_device()
        return (Types.VOXEL(data["data"].to(device), data["voxel_colors"].to(device), data["resolution"]),)


class CharacterStudioSaveNativeMesh(_SaveCache):
    socket = "mesh"
    socket_type = "MESH"
    RETURN_TYPES = ("MESH", "STRING")
    RETURN_NAMES = ("mesh", "cache_path")
    DESCRIPTION = "Save the native mesh losslessly and return the full cache path."

    def save(self, mesh, filename_prefix, save_cache=True):
        if not save_cache:
            return (mesh, "")
        data = _cpu(vars(mesh))
        _mesh_fields(data)
        dimensions = _mesh_dimensions(data)
        result = _save({"kind": "mesh", "data": data}, filename_prefix, MESH_SUFFIX)
        result["ui"]["cache_files"][0]["mesh_dimensions"] = dimensions
        result["result"] = (mesh, *result["result"])
        return result


class CharacterStudioLoadNativeMesh(_LoadCache):
    suffix = MESH_SUFFIX
    RETURN_TYPES = ("MESH",)
    RETURN_NAMES = ("mesh",)
    DESCRIPTION = "Restore the exact native MESH from a full cache path or a cache-relative filename."

    def load(self, filename):
        data = _load(filename, self.suffix, "mesh")
        extra = _mesh_fields(data)
        mesh = Types.MESH(**{name: value for name, value in data.items() if name in MESH_FIELDS})
        vars(mesh).update(extra)
        return (mesh,)


NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls in (
    CharacterStudioSaveVoxelColors, CharacterStudioLoadVoxelColors,
    CharacterStudioSaveNativeMesh, CharacterStudioLoadNativeMesh,
)}
NODE_DISPLAY_NAME_MAPPINGS = {
    "CharacterStudioSaveVoxelColors": "Character Studio - Save Voxel Colors",
    "CharacterStudioLoadVoxelColors": "Character Studio - Load Voxel Colors",
    "CharacterStudioSaveNativeMesh": "Character Studio - Save Native Mesh",
    "CharacterStudioLoadNativeMesh": "Character Studio - Load Native Mesh",
}
