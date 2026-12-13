import io
import json
import struct

from PIL import Image


COLOR_SLOTS = {'baseColorTexture', 'emissiveTexture', 'sheenColorTexture', 'specularColorTexture'}
TEXTURE_EXTENSIONS = {'image/webp': 'EXT_texture_webp', 'image/ktx2': 'KHR_texture_basisu'}


def texture_slots(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, dict) and key.endswith('Texture') and 'index' in item:
                yield item['index'], key in COLOR_SLOTS
            else:
                yield from texture_slots(item)
    elif isinstance(value, list):
        for item in value:
            yield from texture_slots(item)


def texture_source(texture):
    webp = texture.get('extensions', {}).get('EXT_texture_webp')
    return webp['source'] if webp else texture.get('source')


def repack_textures(raw, encode):
    magic, version, length, json_len, json_type = struct.unpack_from('<5I', raw)
    bin_len, bin_type = struct.unpack_from('<2I', raw, 20 + json_len)
    if (magic, version, length, json_type, bin_type) != (0x46546c67, 2, len(raw), 0x4e4f534a, 0x004e4942):
        raise ValueError('Expected a self-contained GLB 2.0 file.')
    doc = json.loads(raw[20:20 + json_len])
    if not doc.get('images'):
        return raw
    if len(doc['buffers']) != 1 or doc['buffers'][0].get('uri') or any(
        'EXT_meshopt_compression' in view.get('extensions', {}) or
        'KHR_meshopt_compression' in view.get('extensions', {}) for view in doc['bufferViews']
    ):
        raise ValueError('Texture packing requires one embedded buffer without Meshopt compression.')
    bin_data = memoryview(raw)[28 + json_len:28 + json_len + bin_len]
    textures = doc.get('textures', [])
    sources = [texture_source(texture) for texture in textures]
    if any(source is None for source in sources):
        raise ValueError('Texture packing expects core or WebP GLB images as input.')
    roles = [set() for _ in doc['images']]
    for texture_index, is_color in texture_slots(doc.get('materials', [])):
        roles[sources[texture_index]].add(is_color)

    replacements = {}
    for image_index, image in enumerate(doc['images']):
        if 'bufferView' not in image:
            raise ValueError('Texture packing requires embedded images.')
        view_index = image['bufferView']
        if view_index in replacements:
            raise ValueError('Texture packing expects distinct image buffer views.')
        view = doc['bufferViews'][view_index]
        start = view.get('byteOffset', 0)
        payload = bytes(bin_data[start:start + view['byteLength']])
        is_color = roles[image_index] == {True}
        mime, replacement = encode(payload, is_color, roles[image_index] == {True, False})
        image['mimeType'] = mime
        replacements[view_index] = replacement

    for key in ('extensionsUsed', 'extensionsRequired'):
        extensions = doc.get(key, [])
        if 'EXT_texture_webp' in extensions:
            extensions.remove('EXT_texture_webp')
            if not extensions:
                del doc[key]

    for texture, source in zip(textures, sources):
        extensions = texture.get('extensions', {})
        extensions.pop('EXT_texture_webp', None)
        if not extensions:
            texture.pop('extensions', None)
        texture['source'] = source
        extension = TEXTURE_EXTENSIONS.get(doc['images'][source]['mimeType'])
        if extension:
            del texture['source']
            texture.setdefault('extensions', {})[extension] = {'source': source}
            for key in ('extensionsUsed', 'extensionsRequired'):
                extensions = doc.setdefault(key, [])
                if extension not in extensions:
                    extensions.append(extension)

    data = bytearray()
    for i, view in enumerate(doc['bufferViews']):
        start = view.get('byteOffset', 0)
        length = view['byteLength']
        alignment = -len(data) % 4
        data.extend(b'\x00' * alignment)
        view['byteOffset'] = len(data)
        if i in replacements:
            replacement = replacements[i]
            view['byteLength'] = len(replacement)
            data.extend(replacement)
        else:
            data.extend(bin_data[start:start + length])
    doc['buffers'][0]['byteLength'] = len(data)
    data.extend(b'\x00' * (-len(data) % 4))
    metadata = json.dumps(doc, separators=(',', ':')).encode('utf-8')
    metadata += b' ' * (-len(metadata) % 4)
    return (struct.pack('<5I', magic, version, 28 + len(metadata) + len(data), len(metadata), json_type)
            + metadata + struct.pack('<2I', len(data), bin_type) + data)


def compact_web_glb(raw, quality):
    def encode(payload, is_color, shared):
        with Image.open(io.BytesIO(payload)) as image:
            max_size = 2048 if is_color or shared else 1024
            longest = max(image.size)
            if longest > max_size:
                image = image.resize(tuple(max(1, round(edge * max_size / longest)) for edge in image.size),
                                     Image.Resampling.LANCZOS)
            encoded = io.BytesIO()
            has_alpha = 'A' in image.getbands() or 'transparency' in image.info
            image = image.convert('RGBA' if has_alpha else 'RGB')
            if is_color:
                image.save(encoded, format='WEBP', quality=quality, method=4, exact=True)
                return 'image/webp', encoded.getvalue()
            image.save(encoded, format='PNG')
            return 'image/png', encoded.getvalue()

    return repack_textures(raw, encode)
