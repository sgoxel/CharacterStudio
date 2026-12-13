"""Character Studio GLB to KTX2: encodes the embedded textures of a GLB with KTX-Software `ktx create` and rewrites
the GLB to use KHR_texture_basisu.

Colour slots (baseColor, emissive, ...) are encoded as sRGB; data slots (metallicRoughness, normal, occlusion, ...)
are encoded as linear. The ktx executable (KTX-Software 4.4.x) is never bundled; find_ktx locates it.
No ComfyUI import here, so the core runs and tests without ComfyUI.
"""
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

from . import glb_io

KTX_EXTENSION = 'KHR_texture_basisu'
KTX2_IDENTIFIER = b'\xabKTX 20\xbb\r\n\x1a\n'
KTX_RELEASES = 'https://github.com/KhronosGroup/KTX-Software/releases'
WINDOWS_DEFAULT_KTX = r'C:\Program Files\KTX-Software\bin\ktx.exe'
PACKAGE_DIR = Path(__file__).resolve().parent
CODECS = ('etc1s', 'uastc')
QUALITIES = ('balanced', 'high')
ROLES = ('colour', 'data')
# Material slots that hold colour (sRGB). Every other texture slot is data (linear).
COLOUR_SLOTS = frozenset({'baseColorTexture', 'emissiveTexture', 'diffuseTexture', 'specularColorTexture',
                          'sheenColorTexture'})
SLOT_LABELS = {'baseColorTexture': 'baseColor', 'metallicRoughnessTexture': 'metallicRoughness',
               'normalTexture': 'normal', 'occlusionTexture': 'occlusion', 'emissiveTexture': 'emissive'}
# quality -> (--clevel, --qlevel) for ETC1S
ETC1S_LEVELS = {'balanced': (1, 128), 'high': (3, 255)}
# quality -> (--uastc-quality, --zstd) for UASTC
UASTC_LEVELS = {'balanced': (2, 18), 'high': (3, 20)}
UNSUPPORTED_EXTENSIONS = ('KHR_draco_mesh_compression', 'EXT_meshopt_compression')
ENCODE_TIMEOUT_S = 900
VERSION_TIMEOUT_S = 60
CREATE_NO_WINDOW = 0x08000000

MISSING_KTX = (
    'ktx (KTX-Software 4.4.x) was not found. Install KTX-Software 4.4.x from '
    f'{KTX_RELEASES} (Windows x64 installer), or set the ktx_path input to the full path of ktx.exe '
    '(or set the CS_KTX environment variable).')


def find_ktx(ktx_path='', environ=None, which=None, platform=None, package_dir=None):
    """Path of the ktx executable. Order: ktx_path input, CS_KTX, <package>/bin/ktx(.exe), PATH, Windows default."""
    environ = os.environ if environ is None else environ
    which = shutil.which if which is None else which
    windows = (sys.platform if platform is None else platform).startswith('win')
    explicit = str(ktx_path or '').strip()
    if explicit:
        return _existing_file(explicit, 'ktx_path')
    env_value = str(environ.get('CS_KTX', '') or '').strip()
    if env_value:
        return _existing_file(env_value, 'the CS_KTX environment variable')
    bundled = Path(package_dir or PACKAGE_DIR) / 'bin' / ('ktx.exe' if windows else 'ktx')
    if bundled.is_file():
        return str(bundled)
    on_path = which('ktx')
    if on_path:
        return on_path
    if os.path.isfile(WINDOWS_DEFAULT_KTX):
        return WINDOWS_DEFAULT_KTX
    raise RuntimeError(MISSING_KTX)


def _existing_file(path, label):
    if not os.path.isfile(path):
        raise RuntimeError(f'{label} points to a file that does not exist: {path}')
    return path


def _run(args, timeout):
    kwargs = {'capture_output': True, 'timeout': timeout, 'check': False}
    if sys.platform == 'win32':
        kwargs['creationflags'] = getattr(subprocess, 'CREATE_NO_WINDOW', CREATE_NO_WINDOW)
    return subprocess.run([str(arg) for arg in args], **kwargs)


def ktx_version(ktx):
    """First line of `ktx --version`."""
    try:
        result = _run([ktx, '--version'], VERSION_TIMEOUT_S)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f'{ktx} --version timed out') from error
    except OSError as error:
        raise RuntimeError(f'Could not start {ktx}: {error}') from error
    text = result.stdout.decode('utf-8', 'replace').strip()
    if result.returncode != 0 or not text:
        stderr = result.stderr.decode('utf-8', 'replace').strip()
        raise RuntimeError(f'{ktx} --version failed (exit {result.returncode}): {stderr}')
    return text.splitlines()[0].strip()


def create_command(ktx, source, target, role, codec, quality, mipmaps):
    """`ktx create` argument list for one image.

    role: 'colour' (R8G8B8A8_SRGB, input and output transfer function sRGB) or 'data' (R8G8B8A8_UNORM, linear).
    codec: 'etc1s' (--encode basis-lz) or 'uastc' (--encode uastc).
    quality: 'balanced' or 'high' (see ETC1S_LEVELS and UASTC_LEVELS).
    """
    if role not in ROLES:
        raise ValueError(f'Unknown role {role!r}')
    if codec not in CODECS:
        raise ValueError(f'Unknown codec {codec!r}')
    if quality not in QUALITIES:
        raise ValueError(f'Unknown quality {quality!r}')
    if role == 'colour':
        args = [ktx, 'create', '--format', 'R8G8B8A8_SRGB', '--assign-tf', 'srgb']
    else:
        args = [ktx, 'create', '--format', 'R8G8B8A8_UNORM', '--assign-tf', 'linear']
    if codec == 'etc1s':
        clevel, qlevel = ETC1S_LEVELS[quality]
        args += ['--encode', 'basis-lz', '--clevel', str(clevel), '--qlevel', str(qlevel)]
    else:
        uastc_quality, zstd = UASTC_LEVELS[quality]
        args += ['--encode', 'uastc', '--uastc-quality', str(uastc_quality), '--zstd', str(zstd)]
    if mipmaps:
        args.append('--generate-mipmap')
    args += [str(source), str(target)]
    return args


def _encode(ktx, args, target):
    try:
        result = _run(args, ENCODE_TIMEOUT_S)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f'ktx create timed out after {ENCODE_TIMEOUT_S} s: {" ".join(map(str, args))}') from error
    except OSError as error:
        raise RuntimeError(f'Could not start {ktx}: {error}') from error
    if result.returncode != 0:
        stderr = result.stderr.decode('utf-8', 'replace').strip()
        raise RuntimeError(f'ktx create failed (exit {result.returncode}) for {Path(str(args[-2])).name}:\n'
                           f'{stderr}\ncommand: {" ".join(map(str, args))}')
    if not target.is_file():
        raise RuntimeError(f'ktx create did not write {target.name}')
    data = target.read_bytes()
    if len(data) < 80 or data[:12] != KTX2_IDENTIFIER:
        raise RuntimeError(f'ktx create wrote {target.name}, which is not a KTX2 file')
    return data


def _rgba_png(data):
    image = Image.open(io.BytesIO(data))
    image.load()
    out = io.BytesIO()
    image.convert('RGBA').save(out, format='PNG')
    return out.getvalue()


def _texture_refs(obj, found):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key.endswith('Texture') and isinstance(value, dict) and 'index' in value:
                found.append((key, value['index']))
            _texture_refs(value, found)
    elif isinstance(obj, list):
        for value in obj:
            _texture_refs(value, found)


def _remap_refs(obj, mapping):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key.endswith('Texture') and isinstance(value, dict) and 'index' in value:
                value['index'] = mapping[value['index']]
            _remap_refs(value, mapping)
    elif isinstance(obj, list):
        for value in obj:
            _remap_refs(value, mapping)


def _check_model(model):
    buffers = model.get('buffers', [])
    if len(buffers) > 1 or any('uri' in buffer for buffer in buffers):
        raise ValueError('Only a single embedded GLB buffer is supported')
    bad = sorted(set(model.get('extensionsUsed', [])) & set(UNSUPPORTED_EXTENSIONS))
    if bad:
        raise ValueError(f'Compressed meshes are not supported ({", ".join(bad)})')
    if KTX_EXTENSION in model.get('extensionsUsed', []):
        raise ValueError('The GLB already uses KHR_texture_basisu; convert the original textured model')


def _plan(model):
    """Textures used by materials (kept, in order), their source images and each image's role.

    Textures and images that no material uses are dropped, as in the paint output. An image used by a colour slot
    and a data slot is encoded with its colour role.
    """
    refs = []
    _texture_refs(model.get('materials', []), refs)
    if not refs:
        raise ValueError('The GLB has no material textures to convert')
    textures = model.get('textures', [])
    images = model.get('images', [])
    used_textures = sorted({index for _, index in refs})
    source_of = {}
    for texture_index in used_textures:
        if texture_index >= len(textures):
            raise ValueError(f'Texture {texture_index} does not exist')
        source = textures[texture_index].get('source')
        if source is None or source >= len(images):
            raise ValueError(f'Texture {texture_index} has no image')
        source_of[texture_index] = source
    slots = {}
    for key, texture_index in refs:
        keys = slots.setdefault(source_of[texture_index], [])
        if key not in keys:
            keys.append(key)
    info = {}
    for image_index in sorted(slots):
        keys = slots[image_index]
        role = 'colour' if any(key in COLOUR_SLOTS for key in keys) else 'data'
        labels = [SLOT_LABELS.get(key, key[:-len('Texture')]) for key in keys]
        info[image_index] = {'slots': labels, 'role': role}
    return {'textures': used_textures, 'texture_source': source_of, 'images': sorted(info), 'info': info}


def _rebuild(model, binary, plan, encoded, keep_png_fallback):
    old_images = model.get('images', [])
    old_textures = model.get('textures', [])
    texture_map = {old: new for new, old in enumerate(plan['textures'])}

    images, image_keep = [], {}
    if keep_png_fallback:
        for index in plan['images']:
            image_keep[index] = len(images)
            images.append(old_images[index])
    ktx_images, blobs = {}, []
    for index in plan['images']:
        entry = {'mimeType': 'image/ktx2', '__blob': len(blobs)}
        if 'name' in old_images[index]:
            entry['name'] = old_images[index]['name']
        ktx_images[index] = len(images)
        images.append(entry)
        blobs.append(encoded[index])

    textures = []
    for texture_index in plan['textures']:
        texture = dict(old_textures[texture_index])
        source = plan['texture_source'][texture_index]
        if keep_png_fallback:
            texture['source'] = image_keep[source]
        else:
            texture.pop('source', None)
        extensions = dict(texture.get('extensions', {}))
        extensions[KTX_EXTENSION] = {'source': ktx_images[source]}
        texture['extensions'] = extensions
        textures.append(texture)

    model['textures'] = textures
    model['images'] = images
    _remap_refs(model.get('materials', []), texture_map)

    used = list(model.get('extensionsUsed', []))
    if KTX_EXTENSION not in used:
        used.append(KTX_EXTENSION)
    model['extensionsUsed'] = used
    if not keep_png_fallback:
        required = list(model.get('extensionsRequired', []))
        if KTX_EXTENSION not in required:
            required.append(KTX_EXTENSION)
        model['extensionsRequired'] = required
    return glb_io.pack(model, binary, blobs)


def convert_glb(raw, *, work_root, color_codec='etc1s', data_codec='uastc', quality='balanced', mipmaps=True,
                keep_png_fallback=False, ktx_path='', environ=None, which=None):
    """Converts the material textures of a GLB to KTX2. Returns {'glb': bytes, 'report': dict}.

    work_root: folder for the intermediate PNG and KTX2 files (a deterministic subfolder is created and removed).
    """
    if color_codec not in CODECS or data_codec not in CODECS:
        raise ValueError(f'Codecs must be one of {CODECS}')
    if quality not in QUALITIES:
        raise ValueError(f'Quality must be one of {QUALITIES}')
    ktx = find_ktx(ktx_path, environ=environ, which=which)
    version = ktx_version(ktx)
    model, binary = glb_io.read_glb(raw)
    _check_model(model)
    plan = _plan(model)

    settings = {'color_codec': color_codec, 'data_codec': data_codec, 'quality': quality, 'mipmaps': bool(mipmaps),
                'keep_png_fallback': bool(keep_png_fallback)}
    digest = hashlib.sha256(raw)
    digest.update(json.dumps(settings, sort_keys=True).encode('utf-8'))
    digest.update(version.encode('utf-8'))
    key = digest.hexdigest()[:16]
    root = Path(work_root) / 'cs_ktx2'
    work = root / key
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    try:
        encoded, entries = {}, []
        for index in plan['images']:
            info = plan['info'][index]
            role = info['role']
            codec = color_codec if role == 'colour' else data_codec
            fmt = 'R8G8B8A8_SRGB' if role == 'colour' else 'R8G8B8A8_UNORM'
            data = glb_io.image_bytes(model, binary, index)
            source = work / f'image-{index}.png'
            target = work / f'image-{index}.ktx2'
            source.write_bytes(_rgba_png(data))
            args = create_command(ktx, source, target, role, codec, quality, mipmaps)
            ktx2 = _encode(ktx, args, target)
            encoded[index] = ktx2
            entries.append({'image': index, 'slots': info['slots'], 'role': role, 'codec': codec, 'format': fmt,
                            'mime': model['images'][index].get('mimeType', 'unknown'),
                            'source_bytes': len(data), 'ktx2_bytes': len(ktx2),
                            'command': [str(arg) for arg in args]})
        new_raw = _rebuild(model, binary, plan, encoded, keep_png_fallback)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        try:
            root.rmdir()
        except OSError:
            pass

    warnings = []
    if '4.4' not in version:
        warnings.append(f'ktx reports "{version}"; KTX-Software 4.4.x is the tested version')
    before, after = len(raw), len(new_raw)
    pieces = [f"{'+'.join(e['slots'])} {e['codec']} {e['source_bytes']:,} -> {e['ktx2_bytes']:,} bytes"
              for e in entries]
    summary = (f'[Character Studio GLB to KTX2] {len(entries)} textures: {"; ".join(pieces)}; '
               f'GLB {before:,} -> {after:,} bytes; encoder {version} ({ktx}); '
               f'PNG fallback {"kept" if keep_png_fallback else "removed"}')
    report = {'summary': summary, 'ktx': {'path': ktx, 'version': version}, 'settings': settings,
              'glb_bytes': {'before': before, 'after': after}, 'images': entries, 'warnings': warnings}
    return {'glb': new_raw, 'report': report}
