"""Convert character GLBs using configurable Blender export settings."""
import copy
import io
import json
import os
from pathlib import Path
import struct
import sys
import subprocess
from tempfile import TemporaryDirectory
import time

import comfy.model_management
from comfy_api.latest import Types
import folder_paths

from .glb_textures import compact_web_glb


def lit_skin_glb(raw, skin_metallic=0.0):
    magic, version, length, json_length, chunk_type = struct.unpack_from('<IIIII', raw)
    if (magic, version, length, chunk_type) != (0x46546c67, 2, len(raw), 0x4e4f534a):
        raise ValueError('Connect a valid GLB 2.0 file.')
    document = json.loads(raw[20:20 + json_length])
    materials = document.get('materials', [])
    if not materials:
        return raw
    factor = materials[0].get('pbrMetallicRoughness', {}).get('baseColorFactor', [1., 1., 1., 1.])
    changed = False
    for material in materials:
        name = material.get('name', '')
        if name != 'Unlit face' and not name.startswith('Face lighting transition '):
            continue
        extensions = material.get('extensions', {})
        if 'KHR_materials_unlit' not in extensions and 'emissiveTexture' not in material:
            continue
        extensions.pop('KHR_materials_unlit', None)
        if not extensions:
            material.pop('extensions', None)
        material.pop('emissiveTexture', None)
        material.pop('emissiveFactor', None)
        pbr = material['pbrMetallicRoughness']
        pbr['baseColorFactor'] = copy.deepcopy(factor)
        pbr['metallicFactor'] = skin_metallic
        changed = True
    if not changed:
        return raw
    if not any('KHR_materials_unlit' in m.get('extensions', {}) for m in materials):
        for key in ('extensionsUsed', 'extensionsRequired'):
            if key in document:
                document[key] = [ext for ext in document[key] if ext != 'KHR_materials_unlit']
    payload = json.dumps(document, separators=(',', ':')).encode()
    payload += b' ' * ((-len(payload)) % 4)
    chunks = raw[20 + json_length:]
    header = struct.pack('<IIIII', magic, version, 20 + len(payload) + len(chunks),
                         len(payload), chunk_type)
    return header + payload + chunks


class CharacterStudioViewerGLB:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            'required': {
                'model_3d': ('MESH,FILE_3D_GLB,FILE_3D', {
                    'tooltip': 'Connect a textured MESH directly, or a GLB from a 3D file node.',
                }),
                'blender_path': ('STRING', {'default': '__BLENDER_EXE__'}),
            },
            'optional': {
                'target_triangles': ('INT', {
                    'default': 100000, 'min': 0, 'max': 20000000, 'step': 1,
                    'tooltip': 'Approximate triangle target across eligible meshes. 0 skips decimation.',
                }),
                'max_texture_size': ('INT', {
                    'default': 4096, 'min': 0, 'max': 16384, 'step': 1,
                    'tooltip': 'Maximum longest edge in pixels. Keeps aspect ratio and never upscales. 0 keeps original dimensions.',
                }),
                'image_format': (['AUTO', 'JPEG', 'WEBP', 'NONE'], {
                    'default': 'AUTO',
                    'tooltip': 'AUTO follows Blender format selection. JPEG uses PNG when alpha is needed. WEBP uses EXT_texture_webp. NONE omits textures.',
                }),
                'image_quality': ('INT', {
                    'default': 75, 'min': 0, 'max': 100,
                    'tooltip': 'Quality for images encoded as JPEG or WebP. PNG and reused images are unaffected.',
                }),
                'geometry_compression': (['NONE', 'DRACO', 'MESHOPT'], {
                    'default': 'NONE',
                    'tooltip': 'Optional glTF geometry compression. The target viewer must support the selected codec.',
                }),
                'min_mesh_faces': ('INT', {
                    'default': 1000, 'min': 0, 'max': 20000000, 'step': 1,
                    'tooltip': 'Protect mesh objects with this many polygons or fewer from decimation.',
                }),
                'decimate_symmetry': (['NONE', 'X', 'Y', 'Z'], {
                    'default': 'NONE',
                    'tooltip': 'Preserve symmetry during decimation around the chosen Blender object axis.',
                }),
                'decimate_triangulate': ('BOOLEAN', {
                    'default': False, 'tooltip': 'Keep the triangulation produced by the collapse modifier.',
                }),
                'webp_fallback': ('BOOLEAN', {
                    'default': False, 'tooltip': 'For WEBP export, include a PNG or JPEG fallback for viewers without WebP support. Increases file size.',
                }),
                'draco_level': ('INT', {
                    'default': 6, 'min': 0, 'max': 6, 'tooltip': 'Draco encoding effort. Higher values trade speed for compression.',
                }),
                'draco_position_bits': ('INT', {'default': 14, 'min': 0, 'max': 30}),
                'draco_normal_bits': ('INT', {'default': 10, 'min': 0, 'max': 30}),
                'draco_uv_bits': ('INT', {'default': 12, 'min': 0, 'max': 30}),
                'draco_color_bits': ('INT', {'default': 10, 'min': 0, 'max': 30}),
                'draco_generic_bits': ('INT', {'default': 12, 'min': 0, 'max': 30}),
                'export_normals': ('BOOLEAN', {'default': True}),
                'export_tangents': ('BOOLEAN', {'default': False}),
                'export_vertex_colors': (['MATERIAL', 'ACTIVE', 'NONE'], {
                    'default': 'MATERIAL', 'tooltip': 'Keep material-driven colors, export the active color attribute, or omit vertex colors.',
                }),
                'face_lit': ('BOOLEAN', {
                    'default': True, 'tooltip': 'Convert Character Studio unlit face materials to lit PBR.',
                }),
                'skin_metallic': ('FLOAT', {
                    'default': 0.0, 'min': 0.0, 'max': 1.0, 'step': 0.01,
                    'tooltip': 'Metallicity of face materials converted by face_lit.',
                }),
                'merge_face_transitions': ('BOOLEAN', {
                    'default': True, 'tooltip': 'Combine the face transition material slots when face_lit is enabled.',
                }),
                'verify_reimport': ('BOOLEAN', {
                    'default': True, 'tooltip': 'Reopen the exported GLB in Blender and check its mesh and UV coordinates.',
                }),
                'unlit': ('BOOLEAN', {
                    'default': False, 'tooltip': 'MESH input only. Export the whole mesh unlit when face_unlit is off.',
                }),
                'face_unlit': ('BOOLEAN', {
                    'default': True, 'tooltip': 'MESH input only. Use the upstream face material mask during serialization.',
                }),
                'skin_brightness': ('FLOAT', {
                    'default': 1.1, 'min': 0.0, 'max': 3.0, 'step': 0.05,
                    'tooltip': 'MESH input only. Brightness for the unlit face during serialization.',
                }),
                'simplification_mode': (['LEGACY', 'PROTECTED', 'PROTECTED_WEIGHTED'], {
                    'default': 'LEGACY',
                    'tooltip': 'PROTECTED locks the face. PROTECTED_WEIGHTED prioritizes the face while allowing simplification at lower budgets. Both verify closed topology.',
                }),
                'rebake_source': ('MESH,FILE_3D_GLB,FILE_3D', {
                    'tooltip': 'Optional Stage 7 textured mesh. Reprojects base color onto the target LOD after reduction.',
                }),
                'texture_profile': (['UNIFORM', 'WEB_NPC'], {
                    'default': 'UNIFORM',
                    'tooltip': 'WEB_NPC exports color maps as WebP up to 2048px and data maps as PNG up to 1024px. Uses image_quality and overrides image_format and webp_fallback.',
                }),
                'hand_repair': ('BOOLEAN', {
                    'default': False,
                    'tooltip': 'On a protected 100K T-pose mesh, trim verified short protrusions. Pause for hand review if fingers cannot be confirmed separate. Does not guess a cut through fused digits.',
                }),
                'preserve_material_colors': ('BOOLEAN', {
                    'default': False,
                    'tooltip': 'When rebaking color, retain the incoming atlas where the ray finds a different material or misses.',
                }),
            },
        }

    RETURN_TYPES = ('FILE_3D_GLB',)
    RETURN_NAMES = ('model_3d',)
    FUNCTION = 'convert'
    CATEGORY = 'Character Studio/3D'
    DESCRIPTION = (
        'Convert a textured mesh or optimize an existing GLB in Blender. '
        'Defaults to roughly 100,000 triangles and a 4096px texture limit.'
    )

    def convert(self, model_3d, blender_path, rebake_source=None, **options):
        defaults = {name: config['default'] for name, (_, config) in self.INPUT_TYPES()['optional'].items() if 'default' in config}
        settings = {**defaults, **options}
        if settings.pop('hand_repair'):
            if (settings['target_triangles'] != 100_000 or
                    settings['simplification_mode'] not in {'PROTECTED','PROTECTED_WEIGHTED'} or
                    rebake_source is not None):
                raise ValueError('Hand repair requires a protected 100K geometry export.')
            settings['hand_validation_python'] = sys.executable
        texture_profile = settings.pop('texture_profile')
        if texture_profile == 'WEB_NPC':
            settings.update(image_format='AUTO', webp_fallback=False)
        face_lit = settings.pop('face_lit')
        skin_metallic = settings.pop('skin_metallic')
        settings['merge_face_transitions'] &= face_lit
        blender = Path(blender_path.strip().strip('"')).expanduser()
        if not blender.is_file() or blender.suffix.lower() != '.exe':
            raise ValueError(f'Select the Blender executable: {blender}')
        unlit = settings.pop('unlit')
        face_unlit = settings.pop('face_unlit')
        skin_brightness = settings.pop('skin_brightness')
        if isinstance(model_3d, Types.MESH):
            from comfy_extras.nodes_save_3d import MeshToFile3D

            model_3d, = MeshToFile3D.execute(
                model_3d, unlit=unlit, face_unlit=face_unlit, skin_brightness=skin_brightness
            ).result
        raw = model_3d.get_bytes()
        if len(raw) < 20 or raw[:4] != b'glTF':
            raise ValueError('Connect a GLB file.')
        with TemporaryDirectory(prefix='cs_viewer_glb_', dir=folder_paths.get_temp_directory()) as temp:
            work = Path(temp)
            source = work / 'source.glb'
            target = work / 'viewer.glb'
            log_path = work / 'blender.log'
            source.write_bytes(lit_skin_glb(raw, skin_metallic) if face_lit else raw)
            if rebake_source is not None:
                if isinstance(rebake_source, Types.MESH):
                    from comfy_extras.nodes_save_3d import MeshToFile3D
                    rebake_source, = MeshToFile3D.execute(
                        rebake_source, unlit=False, face_unlit=False, skin_brightness=1.1
                    ).result
                high = work / 'stage7_color_source.glb'
                high.write_bytes(rebake_source.get_bytes())
                settings['rebake_source_path'] = str(high)

            worker = Path(__file__).with_name('viewer_worker.py')
            command = [str(blender.resolve()), '--background', '--factory-startup',
                       '--python-exit-code', '1', '--python', str(worker), '--', str(source), str(target),
                       json.dumps(settings, separators=(',', ':'))]
            with log_path.open('w', encoding='utf-8') as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                           creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
                deadline = time.monotonic() + 900
                try:
                    while process.poll() is None:
                        comfy.model_management.throw_exception_if_processing_interrupted()
                        if time.monotonic() >= deadline:
                            raise TimeoutError('Blender Viewer GLB conversion exceeded 15 minutes.')
                        time.sleep(.25)
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait()
            if process.returncode or not target.is_file():
                tail = log_path.read_text(encoding='utf-8', errors='replace')[-5000:]
                raise RuntimeError(f'Blender Viewer GLB conversion failed:\n{tail}')
            if 'hand_validation_python' in settings or settings.get('preserve_material_colors'):
                for line in log_path.read_text(encoding='utf-8', errors='replace').splitlines():
                    if line.startswith(('HAND_QA ', 'REBAKE material guard ')):
                        print(f'[Character Studio] {line}', flush=True)
            result = target.read_bytes()
        if texture_profile == 'WEB_NPC':
            result = compact_web_glb(result, settings['image_quality'])
        return (Types.File3D(io.BytesIO(result), file_format='glb'),)


NODE_CLASS_MAPPINGS = {'CharacterStudioViewerGLB': CharacterStudioViewerGLB}
NODE_DISPLAY_NAME_MAPPINGS = {'CharacterStudioViewerGLB': 'Character Studio - Viewer GLB'}
