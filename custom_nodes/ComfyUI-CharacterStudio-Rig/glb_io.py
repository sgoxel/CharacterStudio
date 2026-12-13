"""GLB reading, scene traversal and skin writing for Character Studio Rig Humanoid.

Reader and scene traversal follow the other Character Studio nodes (Reference Paint): accessors are decoded
with numpy, node transforms are applied to get world-space primitives. Mesh bytes stay untouched: a re-scale
only replaces the POSITION accessors, the skin adds JOINTS_0 / WEIGHTS_0 and one new buffer per new accessor,
and the image textures are copied byte for byte.
"""
import copy
import json
import struct

import numpy as np

GLB_MAGIC = 0x46546C67
JSON_CHUNK = 0x4E4F534A
BIN_CHUNK = 0x004E4942
_DTYPES = {5120: 'i1', 5121: 'u1', 5122: 'i2', 5123: 'u2', 5125: 'u4', 5126: 'f4'}
_COUNTS = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


def read_glb(raw):
    if len(raw) < 20:
        raise ValueError('A valid embedded GLB is required')
    magic, version, length = struct.unpack_from('<III', raw, 0)
    if magic != GLB_MAGIC or version != 2 or length != len(raw):
        raise ValueError('A valid embedded GLB (version 2) is required')
    view = memoryview(raw)
    chunks, offset = [], 12
    while offset < len(raw):
        if offset + 8 > len(raw):
            raise ValueError('The GLB has a truncated chunk header')
        size, kind = struct.unpack_from('<II', raw, offset)
        offset += 8
        if offset + size > len(raw):
            raise ValueError('The GLB has a truncated chunk')
        chunks.append((kind, view[offset:offset + size]))
        offset += size
    if not chunks or chunks[0][0] != JSON_CHUNK:
        raise ValueError('The GLB has no JSON chunk')
    model = json.loads(bytes(chunks[0][1]).decode('utf-8'))
    binary = next((data for kind, data in chunks[1:] if kind == BIN_CHUNK), memoryview(b''))
    return model, binary


def accessor(model, binary, index):
    acc = model['accessors'][index]
    if 'sparse' in acc:
        raise ValueError('Sparse accessors are not supported')
    if 'bufferView' not in acc:
        raise ValueError('Accessors without a buffer view are not supported')
    view = model['bufferViews'][acc['bufferView']]
    dtype = np.dtype('<' + _DTYPES[acc['componentType']])
    width = _COUNTS[acc['type']]
    stride = view.get('byteStride', width * dtype.itemsize)
    start = view.get('byteOffset', 0) + acc.get('byteOffset', 0)
    values = np.ndarray((acc['count'], width), dtype=dtype, buffer=binary, offset=start,
                        strides=(stride, dtype.itemsize)).copy()
    if acc.get('normalized'):
        if dtype.kind == 'u':
            values = values.astype(np.float64) / float(np.iinfo(dtype).max)
        else:
            values = np.maximum(values.astype(np.float64) / float(-np.iinfo(dtype).min), -1.0)
    return values


def _quaternion_matrix(q):
    x, y, z, w = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _local_matrix(node):
    if 'matrix' in node:
        return np.array(node['matrix'], np.float64).reshape(4, 4).T
    local = np.eye(4)
    local[:3, :3] = _quaternion_matrix(node.get('rotation', [0, 0, 0, 1])) @ np.diag(node.get('scale', [1, 1, 1]))
    local[:3, 3] = node.get('translation', [0, 0, 0])
    return local


def add_accessor(model, blobs, values, type_name, minmax=False):
    """Append a new accessor of fresh data; the bytes ride into the GLB via write_glb's '__view' blob."""
    values = np.ascontiguousarray(values)
    # glTF buffers are little endian; native little endian needs no conversion (byteorder '=').
    values = values.astype(values.dtype.newbyteorder('<'), copy=False)
    component = {('f', 4): 5126, ('u', 1): 5121, ('u', 2): 5123, ('u', 4): 5125, ('i', 2): 5122}[
        (values.dtype.kind, values.dtype.itemsize)]
    acc = {'componentType': component, 'count': int(values.shape[0]), 'type': type_name}
    if minmax:
        flat = values.reshape(len(values), -1).astype(np.float64)
        acc['min'] = [float(v) for v in flat.min(0)]
        acc['max'] = [float(v) for v in flat.max(0)]
    blobs.append(values.tobytes())
    acc['__view'] = len(blobs) - 1
    model.setdefault('accessors', []).append(acc)
    return len(model['accessors']) - 1


def primitives(model, binary):
    """Triangle primitives of the default scene in glTF world space: mesh, primitive number, node, world
    positions and indices; POSITION accessor index and morph targets are checked."""
    nodes = model.get('nodes', [])
    if model.get('scenes'):
        roots = model['scenes'][model.get('scene', 0)].get('nodes', [])
    else:
        children = {c for node in nodes for c in node.get('children', [])}
        roots = [i for i in range(len(nodes)) if i not in children]
    out, used = [], set()

    def visit(index, parent, depth):
        if depth > 64:
            raise ValueError('The node hierarchy is too deep')
        node = nodes[index]
        if node.get('skin') is not None:
            raise ValueError('The mesh is already rigged; rig the painted mesh once')
        world = parent @ _local_matrix(node)
        if 'mesh' in node:
            if node['mesh'] in used:
                raise ValueError('A mesh is used by several nodes; rigging needs each mesh once')
            used.add(node['mesh'])
            if node.get('children'):
                raise ValueError('A mesh node carries children; rigging needs mesh nodes without children')
            for number, prim in enumerate(model['meshes'][node['mesh']]['primitives']):
                if prim.get('mode', 4) != 4:
                    raise ValueError('Only triangle primitives can be rigged')
                if prim.get('targets'):
                    raise ValueError('Morph targets are not supported by this rig')
                attributes = prim.get('attributes', {})
                if 'POSITION' not in attributes:
                    raise ValueError('Every primitive needs POSITION to be rigged')
                position = accessor(model, binary, attributes['POSITION']).astype(np.float64)
                world_position = (np.c_[position, np.ones(len(position))] @ world.T)[:, :3]
                if 'indices' in prim:
                    indices = accessor(model, binary, prim['indices']).astype(np.int64).reshape(-1, 3)
                else:
                    indices = np.arange(len(position), dtype=np.int64).reshape(-1, 3)
                out.append({'mesh': node['mesh'], 'primitive': number, 'node': index,
                            'world': world_position, 'indices': indices})
        for child in node.get('children', []):
            visit(child, world, depth + 1)

    for root in roots:
        visit(root, np.eye(4), 0)
    return out


def _collect_view_refs(obj, found):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == 'bufferView' and isinstance(value, int):
                found.add(value)
            _collect_view_refs(value, found)
    elif isinstance(obj, list):
        for value in obj:
            _collect_view_refs(value, found)


def _remap_view_refs(obj, mapping):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == 'bufferView' and isinstance(value, int):
                obj[key] = mapping[value]
            _remap_view_refs(value, mapping)
    elif isinstance(obj, list):
        for value in obj:
            _remap_view_refs(value, mapping)


def _pad4(data):
    data = bytes(data)
    return data + b'\0' * (-len(data) % 4)


def _chunk(kind, data):
    return struct.pack('<II', len(data), kind) + data


def write_glb(m, binary, blobs):
    """Pack `m` into GLB bytes. Accessors carrying '__view': n get blobs[n] as a new buffer view; accessors
    with a bufferView keep their bytes byte for byte. Textures and every other model part are untouched."""
    old_views = m.pop('bufferViews', [])
    accessors = m.get('accessors', [])

    referenced = set()
    _collect_view_refs(m, referenced)
    new_views, parts, offset, view_map = [], [], 0, {}
    for old in sorted(referenced):
        view = old_views[old]
        start = view.get('byteOffset', 0)
        data = bytes(binary[start:start + view['byteLength']])
        entry = {k: v for k, v in view.items() if k not in ('buffer', 'byteOffset', 'byteLength')}
        entry.update({'buffer': 0, 'byteOffset': offset, 'byteLength': len(data)})
        view_map[old] = len(new_views)
        new_views.append(entry)
        padded = _pad4(data)
        parts.append(padded)
        offset += len(padded)
    for accessor_entry in accessors:
        if 'bufferView' in accessor_entry:
            accessor_entry['bufferView'] = view_map[accessor_entry['bufferView']]
    for accessor_entry in accessors:
        if '__view' in accessor_entry:
            data = bytes(blobs[accessor_entry.pop('__view')])
            new_views.append({'buffer': 0, 'byteOffset': offset, 'byteLength': len(data)})
            accessor_entry['bufferView'] = len(new_views) - 1
            padded = _pad4(data)
            parts.append(padded)
            offset += len(padded)

    data_all = b''.join(parts)
    m['bufferViews'] = new_views
    m['buffers'] = [{'byteLength': len(data_all)}]
    document = json.dumps(m, separators=(',', ':')).encode('utf-8')
    document += b' ' * (-len(document) % 4)
    body = _chunk(JSON_CHUNK, document) + _chunk(BIN_CHUNK, data_all)
    return struct.pack('<III', GLB_MAGIC, 2, 12 + len(body)) + body


def validate(glb_bytes, expected_triangles, expected_images):
    """Re-read the written GLB the way v1's rig validator did; raises on anything a game loader would hate."""
    model, binary = read_glb(glb_bytes)
    if model.get('animations'):
        raise ValueError('The rigged GLB must carry no animation clips')
    if not model.get('skins'):
        raise ValueError('The rigged GLB has no skin')
    nodes = model['nodes']
    joint_ids = {index for skin in model['skins'] for index in skin['joints']}
    if any(not 0 <= index < len(nodes) for index in joint_ids):
        raise ValueError('Invalid skin joints')
    names = {nodes[index].get('name') for index in joint_ids}
    if not _REQUIRED <= names:
        raise ValueError('Missing humanoid bones')
    children = {index: node.get('children', []) for index, node in enumerate(nodes)}
    by_name = {nodes[index].get('name'): index for index in joint_ids}
    for spec in _SPECS:
        if spec['parent'] and by_name[spec['name']] not in children[by_name[spec['parent']]]:
            raise ValueError('Invalid humanoid hierarchy')
    joint_count = max(len(skin['joints']) for skin in model['skins'])
    triangles = 0
    for mesh in model['meshes']:
        for prim in mesh['primitives']:
            if 'indices' in prim:
                triangles += model['accessors'][prim['indices']]['count'] // 3
            else:
                triangles += model['accessors'][prim['attributes']['POSITION']]['count'] // 3
    if triangles != expected_triangles:
        raise ValueError('Rigging changed the triangle count')
    images = len(model.get('images', []))
    if images != expected_images:
        raise ValueError('Rigging changed the texture count')
    maximum_influences, vertices, total_weight_check = 0, 0, True
    for mesh in model['meshes']:
        for prim in mesh['primitives']:
            attributes = prim['attributes']
            joints = accessor(model, binary, attributes['JOINTS_0'])
            weights = accessor(model, binary, attributes['WEIGHTS_0']).astype(np.float64)
            if joints.max() >= joint_count:
                raise ValueError('Invalid joint index')
            if not np.isfinite(weights).all() or weights.min() < 0 or weights.max() > 1.0001:
                raise ValueError('Invalid skin weights')
            sums = weights.sum(1)
            if not np.allclose(sums, 1.0, atol=2e-4):
                raise ValueError('Skin weights do not add up to 1')
            maximum_influences = max(maximum_influences, int((weights > 0).sum(1).max()))
            vertices += len(weights)
    if maximum_influences > 4:
        raise ValueError('The rig exceeds four influences per vertex')
    return {'triangles': int(triangles), 'vertices': int(vertices), 'bones': len(names),
            'maxInfluences': maximum_influences, 'textures': images}


# Populated by rig_profile at import (kept here so validate() stays self-contained).
from . import rig_profile as _rig_profile  # noqa: E402

_SPECS = _rig_profile.bone_specs()
_REQUIRED = {spec['name'] for spec in _SPECS}
