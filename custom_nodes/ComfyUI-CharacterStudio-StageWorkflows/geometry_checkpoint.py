"""Lossless checkpoint between TRELLIS shape and texture stages."""
import os
from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

import comfy.model_management
import folder_paths
from comfy_api.latest import Types
from comfy.ldm.trellis2.vae import SparseTensor


TYPE = "CHARACTER_GEOMETRY_CHECKPOINT"
SUFFIX = ".csgeo.pt"
MESH_FIELDS = ("vertices", "faces", "uvs", "vertex_colors", "vertex_counts", "face_counts")
LATENT_FIELDS = ("samples", "coords", "coord_counts", "coord_resolution", "model_frame", "type")


def _cpu(value):
    return value.detach().cpu() if isinstance(value, torch.Tensor) else value


def _mesh_dict(mesh):
    return {name: _cpu(getattr(mesh, name)) for name in MESH_FIELDS}


def _mesh_dimensions(mesh):
    vertices = mesh.vertices if mesh.vertices.ndim == 2 else mesh.vertices[0]
    if mesh.vertex_counts is not None:
        vertices = vertices[:int(mesh.vertex_counts[0])]
    if not vertices.numel():
        raise ValueError("Geometry checkpoint contains an empty mesh.")
    return dict(zip("xyz", (vertices.amax(0) - vertices.amin(0)).tolist()))


def _verify_closed_mesh(mesh):
    """Audit the indexed surface after identifying exact UV seam copies."""
    vertices = mesh["vertices"]
    faces = mesh["faces"]
    batched = vertices.ndim == 3
    for index in range(len(vertices) if batched else 1):
        v = vertices[index] if batched else vertices
        f = faces[index] if batched else faces
        if mesh["vertex_counts"] is not None:
            v = v[:int(mesh["vertex_counts"][index])]
            f = f[:int(mesh["face_counts"][index])]
        v = np.ascontiguousarray(v.detach().cpu().numpy(), dtype=np.float32)
        f = f.detach().cpu().numpy()
        if not len(v) or not len(f) or not np.isfinite(v).all() or f.min() < 0 or f.max() >= len(v):
            raise RuntimeError("Stage 4 geometry is empty or contains invalid vertices or face indices.")
        positions = v.view([("x", "f4"), ("y", "f4"), ("z", "f4")]).ravel()
        _, remap = np.unique(positions, return_inverse=True)
        f = remap.astype(np.uint32)[f]
        collapsed = int(np.count_nonzero((f[:,0] == f[:,1]) | (f[:,1] == f[:,2]) | (f[:,2] == f[:,0])))
        edges = np.empty(3 * len(f), dtype=np.uint64)
        for corner in range(3):
            a, b = f[:, corner], f[:, (corner + 1) % 3]
            edges[corner*len(f):(corner+1)*len(f)] = (
                (np.minimum(a, b).astype(np.uint64) << 33)
                | (np.maximum(a, b).astype(np.uint64) << 1)
                | (a > b)
            )
        edges.sort()
        starts = np.flatnonzero(np.r_[True, (edges[:-1] >> 1) != (edges[1:] >> 1), True])
        counts = np.diff(starts)
        pairs = starts[:-1][counts == 2]
        boundary = int(np.count_nonzero(counts == 1))
        nonmanifold = int(np.count_nonzero(counts > 2))
        winding = int(np.count_nonzero((edges[pairs] & 1) == (edges[pairs+1] & 1)))
        if boundary or nonmanifold or winding or collapsed:
            raise RuntimeError(
                f"Stage 4 geometry failed its closed-surface check: {boundary:,} open edges, "
                f"{nonmanifold:,} non-manifold edges, {winding:,} inconsistent edges, "
                f"and {collapsed:,} collapsed triangles. Rebuild Stage 4 before texturing."
            )
        print(f"[Character Studio Geometry] Closed-surface check passed ({len(f):,} triangles).", flush=True)


def _path(filename):
    root = Path(folder_paths.get_output_directory()).resolve()
    path = (root / filename).resolve()
    if not path.is_relative_to(root) or not path.name.endswith(SUFFIX) or not path.is_file():
        raise ValueError(f"Geometry checkpoint is missing from ComfyUI output: {filename}")
    return path


class CharacterStudioSaveGeometryCheckpoint:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "shape_latent": ("LATENT",),
            "shape_subdivides": ("SHAPE_SUBDIVIDES",),
            "uv_mesh": ("MESH",),
            "visibility_mesh": ("MESH",),
            "filename_prefix": ("STRING", {"default": "CharacterStudio-v5/04_geometry"}),
        }}

    OUTPUT_NODE = True
    RETURN_TYPES = (TYPE,)
    RETURN_NAMES = ("checkpoint",)
    FUNCTION = "save"
    CATEGORY = "Character Studio/Workflow"

    def save(self, shape_latent, shape_subdivides, uv_mesh, visibility_mesh, filename_prefix):
        folder, prefix, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory())
        name = f"{prefix}_{counter:05d}{SUFFIX}"
        dimensions = _mesh_dimensions(visibility_mesh)
        uv_data = _mesh_dict(uv_mesh)
        _verify_closed_mesh(uv_data)
        data = {
            "version": 1,
            "shape_latent": {name: _cpu(shape_latent[name]) for name in LATENT_FIELDS if name in shape_latent},
            "shape_subdivides": [
                {"feats": _cpu(sparse.feats), "coords": _cpu(sparse.coords),
                 "shape": tuple(sparse.shape),
                 "scale": [(value.numerator, value.denominator) for value in map(Fraction, sparse._scale)]}
                for sparse in shape_subdivides
            ],
            "uv_mesh": uv_data,
            "visibility_mesh": _mesh_dict(visibility_mesh),
        }
        with NamedTemporaryFile(dir=folder, suffix=".tmp", delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            torch.save(data, temporary_path)
            os.replace(temporary_path, Path(folder) / name)
        finally:
            temporary_path.unlink(missing_ok=True)
        filename = (Path(subfolder) / name).as_posix()
        return {"ui": {"checkpoints": [{"filename": name, "subfolder": subfolder,
                                       "type": "output", "dimensions": dimensions}]},
                "result": (filename,)}


class CharacterStudioGeometryCheckpointFile:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"filename": ("STRING", {"default": ""})}}

    RETURN_TYPES = (TYPE,)
    FUNCTION = "select"
    CATEGORY = "Character Studio/Workflow"

    @classmethod
    def IS_CHANGED(cls, filename):
        return _path(filename).stat().st_mtime_ns

    def select(self, filename):
        return (filename,)


class CharacterStudioRestoreGeometryCheckpoint:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"checkpoint": (TYPE,)}}

    RETURN_TYPES = ("LATENT", "SHAPE_SUBDIVIDES", "MESH", "MESH")
    RETURN_NAMES = ("shape_latent", "shape_subdivides", "uv_mesh", "visibility_mesh")
    FUNCTION = "restore"
    CATEGORY = "Character Studio/Workflow"

    def restore(self, checkpoint):
        data = torch.load(_path(checkpoint), map_location="cpu", weights_only=True, mmap=True)
        if data.get("version") != 1:
            raise ValueError("Unsupported Character Studio geometry checkpoint version.")
        _verify_closed_mesh(data["uv_mesh"])
        subdivides = [
            SparseTensor(feats=item["feats"], coords=item["coords"], shape=torch.Size(item["shape"]),
                         scale=tuple(Fraction(*value) for value in item["scale"]))
            for item in data["shape_subdivides"]
        ]
        latent = data["shape_latent"]
        latent["coords"] = latent["coords"].to(comfy.model_management.get_torch_device())
        return (latent, subdivides, Types.MESH(**data["uv_mesh"]),
                Types.MESH(**data["visibility_mesh"]))


NODE_CLASS_MAPPINGS = {
    cls.__name__: cls for cls in (
        CharacterStudioSaveGeometryCheckpoint,
        CharacterStudioGeometryCheckpointFile,
        CharacterStudioRestoreGeometryCheckpoint,
    )
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "CharacterStudioSaveGeometryCheckpoint": "Character Studio - Save Geometry Checkpoint",
    "CharacterStudioGeometryCheckpointFile": "Character Studio - Geometry Checkpoint File",
    "CharacterStudioRestoreGeometryCheckpoint": "Character Studio - Restore Geometry Checkpoint",
}
