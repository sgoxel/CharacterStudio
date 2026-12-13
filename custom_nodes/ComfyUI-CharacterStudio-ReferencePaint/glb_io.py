"""GLB reading, scene traversal and material repainting for Character Studio Reference Paint.

Mesh bytes are never re-encoded: accessors are copied byte for byte, only the buffer views that
are still referenced are kept (old atlases are dropped), and each painted material gets new
base colour, metallic-roughness and normal textures.
"""
import copy
import io
import json
import struct

import numpy as np
from PIL import Image

GLB_MAGIC = 0x46546C67
JSON_CHUNK = 0x4E4F534A
BIN_CHUNK = 0x004E4942
_DTYPES = {5120: 'i1', 5121: 'u1', 5122: 'i2', 5123: 'u2', 5125: 'u4', 5126: 'f4'}
_COUNTS = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}


def read_glb(raw):
    if len(raw) < 20:
        raise ValueError('A valid embedded GLB is required')
    magic, version, length = struct.unpack_from('<III', raw, 0)
    if magic != GLB_MAGIC or version != 2 or length != len(raw):
        raise ValueError('A valid embedded GLB (version 2) is required')
    # Chunks are memoryviews over the input bytes (no second copy of the binary chunk).
    view = memoryview(raw)
    chunks, offset = [], 12
    while offset < len(raw):
        size, kind = struct.unpack_from('<II', raw, offset)
        offset += 8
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


NO_UV_MESSAGE = ('The mesh has no UVs: add an Unwrap UVs node before Reference Paint (e.g. after WTiVo)')


def _primitive(model, binary, prim, world, mesh, number, normals=True, strict=True):
    """One triangle primitive in world space. A primitive without a material gets a new one (pbr, doubleSided),
    which the primitive is re-pointed to. strict=False (texture source) allows a primitive without TEXCOORD_0;
    its uv is then None. normals=False skips the NORMAL accessor."""
    if prim.get('mode', 4) != 4:
        raise ValueError('Only triangle primitives can be painted')
    attributes = prim.get('attributes', {})
    if 'POSITION' not in attributes:
        raise ValueError('Every primitive needs POSITION to be painted')
    if strict and 'TEXCOORD_0' not in attributes:
        raise ValueError(NO_UV_MESSAGE)
    if 'material' not in prim:
        materials = model.setdefault('materials', [])
        materials.append({'doubleSided': True, 'pbrMetallicRoughness': {}})
        prim['material'] = len(materials) - 1
    position = accessor(model, binary, attributes['POSITION']).astype(np.float64)
    world_position = (np.c_[position, np.ones(len(position))] @ world.T)[:, :3]
    normal_values = None
    if normals and 'NORMAL' in attributes:
        normal_values = accessor(model, binary, attributes['NORMAL']).astype(np.float64)
        normal_values = normal_values @ np.linalg.inv(world[:3, :3]).T
        normal_values /= np.maximum(np.linalg.norm(normal_values, axis=1, keepdims=True), 1e-12)
    uv = None
    if 'TEXCOORD_0' in attributes:
        uv = accessor(model, binary, attributes['TEXCOORD_0']).astype(np.float64)
    if 'indices' in prim:
        indices = accessor(model, binary, prim['indices']).astype(np.int64).reshape(-1, 3)
    else:
        indices = np.arange(len(position), dtype=np.int64).reshape(-1, 3)
    return {'mesh': mesh, 'primitive': number, 'material': prim['material'], 'world': world_position,
            'normals': normal_values, 'uv': uv, 'indices': indices}


def primitives(model, binary, normals=True, strict=True):
    """Triangle primitives of the default scene, positioned in glTF world space (see _primitive)."""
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
            raise ValueError('Skinned meshes are not supported; paint the mesh before rigging')
        world = parent @ _local_matrix(node)
        if 'mesh' in node:
            if node['mesh'] in used:
                raise ValueError('A mesh is used by several nodes; paint needs each mesh once')
            used.add(node['mesh'])
            for number, prim in enumerate(model['meshes'][node['mesh']]['primitives']):
                out.append(_primitive(model, binary, prim, world, node['mesh'], number, normals, strict))
        for child in node.get('children', []):
            visit(child, world, depth + 1)

    for root in roots:
        visit(root, np.eye(4), 0)
    return out


def _image_bytes(model, binary, texture_index):
    texture = model['textures'][texture_index]
    image = model['images'][texture['source']]
    if 'bufferView' not in image:
        raise ValueError('Images must be embedded in the GLB')
    view = model['bufferViews'][image['bufferView']]
    start = view.get('byteOffset', 0)
    return binary[start:start + view['byteLength']]


def decode_texture(model, binary, texture_index):
    picture = Image.open(io.BytesIO(_image_bytes(model, binary, texture_index)))
    picture.load()
    return picture


def texture_dims(model, binary, texture_index):
    """(width, height) of an embedded texture, read from its header only."""
    return Image.open(io.BytesIO(_image_bytes(model, binary, texture_index))).size


def repaint(model, binary, paints):
    """paints: {material index: {'baseColor', 'metallicRoughness', 'normal'}} with PNG bytes.

    Slots are optional: a baseColor-only pass retains the existing normal and
    metallic-roughness textures and properties. Returns new GLB bytes; other
    material properties (doubleSided included) are preserved.
    """
    m = copy.deepcopy(model)
    textures = m.setdefault('textures', [])
    images = m.setdefault('images', [])
    blobs = []

    def sampler_of(info):
        if not info or 'index' not in info:
            return None
        return textures[info['index']].get('sampler')

    def add_texture(png, sampler):
        blobs.append(png)
        images.append({'mimeType': 'image/png', '__blob': len(blobs) - 1})
        texture = {'source': len(images) - 1}
        if sampler is not None:
            texture['sampler'] = sampler
        textures.append(texture)
        return len(textures) - 1

    for material_index, slots in paints.items():
        material = m['materials'][material_index]
        pbr = material.setdefault('pbrMetallicRoughness', {})
        base_sampler = sampler_of(pbr.get('baseColorTexture'))
        mr_sampler = sampler_of(pbr.get('metallicRoughnessTexture'))
        normal_sampler = sampler_of(material.get('normalTexture'))
        if 'baseColor' in slots:
            info = dict(pbr.get('baseColorTexture') or {})
            info['index'] = add_texture(slots['baseColor'], base_sampler)
            pbr['baseColorTexture'] = info
            pbr['baseColorFactor'] = [1.0, 1.0, 1.0, 1.0]
        if 'metallicRoughness' in slots:
            pbr['metallicRoughnessTexture'] = {'index': add_texture(slots['metallicRoughness'], mr_sampler)}
            pbr['metallicFactor'] = 1.0
            pbr['roughnessFactor'] = 1.0
        if 'normal' in slots:
            material['normalTexture'] = {'index': add_texture(slots['normal'], normal_sampler), 'scale': 1.0}
    return _write(m, binary, blobs)


def _collect_texture_refs(obj, found):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key.endswith('Texture') and isinstance(value, dict) and 'index' in value:
                found.add(value['index'])
            _collect_texture_refs(value, found)
    elif isinstance(obj, list):
        for value in obj:
            _collect_texture_refs(value, found)


def _remap_texture_refs(obj, mapping):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key.endswith('Texture') and isinstance(value, dict) and 'index' in value:
                value['index'] = mapping[value['index']]
            _remap_texture_refs(value, mapping)
    elif isinstance(obj, list):
        for value in obj:
            _remap_texture_refs(value, mapping)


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


def _write(m, binary, blobs):
    old_views = m.pop('bufferViews', [])
    materials = m.get('materials', [])

    # Keep only textures that some material uses, and only the images they point to.
    used = set()
    _collect_texture_refs(materials, used)
    texture_keep = sorted(used)
    texture_map = {old: new for new, old in enumerate(texture_keep)}
    _remap_texture_refs(materials, texture_map)
    textures = [m['textures'][t] for t in texture_keep]
    image_keep = sorted({t['source'] for t in textures if 'source' in t})
    image_map = {old: new for new, old in enumerate(image_keep)}
    for texture in textures:
        if 'source' in texture:
            texture['source'] = image_map[texture['source']]
    images = [m['images'][i] for i in image_keep]
    m['textures'] = textures
    m['images'] = images

    # Keep the buffer views that accessors or embedded images still reference, in their order.
    referenced = set()
    _collect_view_refs(m, referenced)
    chunks, new_views, offset = [], [], 0
    view_map = {}
    for old in sorted(referenced):
        view = old_views[old]
        start = view.get('byteOffset', 0)
        data = binary[start:start + view['byteLength']]
        entry = {k: v for k, v in view.items() if k not in ('buffer', 'byteOffset', 'byteLength')}
        entry.update({'buffer': 0, 'byteOffset': offset, 'byteLength': len(data)})
        new_views.append(entry)
        view_map[old] = len(new_views) - 1
        padded = _pad4(data)
        chunks.append(padded)
        offset += len(padded)
    _remap_view_refs(m, view_map)
    for image in images:
        if '__blob' in image:
            data = blobs[image.pop('__blob')]
            new_views.append({'buffer': 0, 'byteOffset': offset, 'byteLength': len(data)})
            image['bufferView'] = len(new_views) - 1
            padded = _pad4(data)
            chunks.append(padded)
            offset += len(padded)

    data_all = b''.join(chunks)
    m['bufferViews'] = new_views
    m['buffers'] = [{'byteLength': len(data_all)}]
    document = json.dumps(m, separators=(',', ':')).encode('utf-8')
    document += b' ' * (-len(document) % 4)
    body = _chunk(JSON_CHUNK, document) + _chunk(BIN_CHUNK, data_all)
    return struct.pack('<III', GLB_MAGIC, 2, 12 + len(body)) + body
