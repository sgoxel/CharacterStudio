"""Minimal GLB reader and packer for the Character Studio GLB to KTX2 node.

Accessor data is copied byte for byte. Only the buffer views that accessors or images still reference are kept,
in their original order and 4-byte aligned; views of removed images are dropped. Image blobs given to pack() are
appended as new buffer views.
"""
import json
import struct

GLB_MAGIC = 0x46546C67
JSON_CHUNK = 0x4E4F534A
BIN_CHUNK = 0x004E4942


def read_glb(raw):
    """Returns (model dict, binary bytes) of an embedded GLB 2.0 file."""
    if len(raw) < 20:
        raise ValueError('A valid embedded GLB is required')
    magic, version, length = struct.unpack_from('<III', raw, 0)
    if magic != GLB_MAGIC or version != 2 or length != len(raw):
        raise ValueError('A valid embedded GLB (version 2) is required')
    chunks, offset = [], 12
    while offset < len(raw):
        if offset + 8 > len(raw):
            raise ValueError('The GLB has a truncated chunk header')
        size, kind = struct.unpack_from('<II', raw, offset)
        offset += 8
        if offset + size > len(raw):
            raise ValueError('The GLB has a truncated chunk')
        chunks.append((kind, bytes(raw[offset:offset + size])))
        offset += size
    if not chunks or chunks[0][0] != JSON_CHUNK:
        raise ValueError('The GLB has no JSON chunk')
    model = json.loads(chunks[0][1].decode('utf-8'))
    binary = next((data for kind, data in chunks[1:] if kind == BIN_CHUNK), b'')
    return model, binary


def image_bytes(model, binary, image_index):
    """Embedded bytes of one image (images must live in a buffer view of the GLB)."""
    image = model['images'][image_index]
    if 'bufferView' not in image:
        raise ValueError('Images must be embedded in the GLB')
    view = model['bufferViews'][image['bufferView']]
    start = view.get('byteOffset', 0)
    return binary[start:start + view['byteLength']]


def _pad4(data):
    return data + b'\0' * (-len(data) % 4)


def _chunk(kind, data):
    return struct.pack('<II', len(data), kind) + data


def pack(model, binary, blobs):
    """Returns GLB bytes for `model`, updating it in place.

    An image with the key '__blob': n gets blobs[n] as its new embedded data (a new buffer view). Images and
    accessors that keep a buffer view have their 'bufferView' index remapped. The model needs no 'bufferViews'
    list on input; it is rebuilt, and 'buffers' is replaced by a single embedded buffer.
    """
    old_views = model.pop('bufferViews', [])
    accessors = model.get('accessors', [])
    images = model.get('images', [])

    referenced = set()
    for accessor in accessors:
        if 'bufferView' in accessor:
            referenced.add(accessor['bufferView'])
    for image in images:
        if 'bufferView' in image:
            referenced.add(image['bufferView'])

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

    for accessor in accessors:
        if 'bufferView' in accessor:
            accessor['bufferView'] = view_map[accessor['bufferView']]
    for image in images:
        if '__blob' in image:
            data = bytes(blobs[image.pop('__blob')])
            new_views.append({'buffer': 0, 'byteOffset': offset, 'byteLength': len(data)})
            image['bufferView'] = len(new_views) - 1
            padded = _pad4(data)
            parts.append(padded)
            offset += len(padded)
        elif 'bufferView' in image:
            image['bufferView'] = view_map[image['bufferView']]

    data_all = b''.join(parts)
    model['bufferViews'] = new_views
    model['buffers'] = [{'byteLength': len(data_all)}]
    document = json.dumps(model, separators=(',', ':')).encode('utf-8')
    document += b' ' * (-len(document) % 4)
    body = _chunk(JSON_CHUNK, document) + _chunk(BIN_CHUNK, data_all)
    return struct.pack('<III', GLB_MAGIC, 2, 12 + len(body)) + body
