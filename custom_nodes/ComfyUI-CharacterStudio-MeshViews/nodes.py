"""Four high-resolution, white-background GLB views, generated inside ComfyUI."""
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

import folder_paths

HERE = Path(__file__).resolve().parent
VIEW_NAMES = ('front', 'left', 'back', 'right')
FILE_TYPES = 'FILE_3D_GLB,FILE_3D'


def find_blender(value=''):
    """An explicit path wins; otherwise discover the installed Blender binary."""
    value = str(value).strip().strip('"')
    if value:
        candidate = Path(value).expanduser()
        if candidate.is_file():
            return str(candidate.resolve())
        located = shutil.which(value)
        if located:
            return located
        raise ValueError(f'Blender executable was not found: {value}')
    if os.environ.get('BLENDER_PATH'):
        return find_blender(os.environ['BLENDER_PATH'])
    roots = [Path(os.environ.get('ProgramFiles', 'C:/Program Files')) / 'Blender Foundation',
             Path('D:/Tools/Blender')]
    candidates = [path for root in roots for path in root.glob('*/blender.exe') if path.is_file()]
    if candidates:
        newest = max(candidates, key=lambda path: tuple(int(n) for n in re.findall(r'\d+', path.parent.name)[:3]))
        return str(newest.resolve())
    located = shutil.which('blender')
    if located:
        return located
    raise ValueError('Blender was not found. Set blender_path to the installed blender executable.')


def file_bytes(model):
    if (getattr(model, 'format', None) or 'glb').lower() != 'glb':
        raise ValueError('Connect a GLB file, such as the Stage 7 merged mesh.')
    raw = model.get_bytes()
    if not isinstance(raw, bytes) or raw[:4] != b'glTF':
        raise ValueError('model_3d is not a valid binary GLB.')
    return raw


def run_blender(executable, request, log_path, timeout=900):
    """Separate hidden process: never touches an open Blender session."""
    import comfy.model_management as mm
    command = [executable, '--background', '--factory-startup', '--python-exit-code', '1',
               '--python', str(HERE / 'render_worker.py'), '--', str(request)]
    started = time.monotonic()
    with log_path.open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        try:
            while process.poll() is None:
                mm.throw_exception_if_processing_interrupted()
                if time.monotonic() - started > timeout:
                    raise TimeoutError(f'Mesh-view render exceeded {timeout} seconds. See {log_path}')
                time.sleep(.25)
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    if process.returncode:
        tail = log_path.read_text(encoding='utf-8', errors='replace')[-5000:]
        raise RuntimeError(f'Blender could not render the mesh views. See {log_path}\n{tail}')


def wardrobe_rulers(rgb, info):
    """Draw calibrated rulers on orthographic QA images, not paint sources."""
    n=rgb.width
    scale=n/float(info['orthographic_span'])
    floor=float(info['bounds_blender'][0][2])
    middle=float(info['center_gltf'][1])
    ground=n*.5+(middle-floor)*scale
    pitch=.2
    while pitch*scale<n*.045:pitch*=2
    x0=round(n*.031); y0=round(n*.969)
    line=(29,89,146,155);text=(20,63,110,255)
    sheet=Image.new('RGBA',rgb.size)
    d=ImageDraw.Draw(sheet)
    try:font=ImageFont.truetype('segoeui.ttf',max(11,round(n*.014)))
    except OSError:font=ImageFont.load_default()
    tick=max(5,round(n*.004))
    d.line((x0,round(n*.026),x0,y0+tick),fill=line,width=max(1,n//1450))
    d.line((x0,y0,round(n*.972),y0),fill=line,width=max(1,n//1450))
    for j in range(int(float(info['orthographic_span'])/pitch)+1):
        y=round(ground-j*pitch*scale)
        if not n*.017<=y<=y0+tick:continue
        d.line((x0-tick,y,x0+tick,y),fill=line)
        d.line((x0+tick,y,round(n*.963),y),fill=(33,98,158,51))
        d.text((x0+tick*2,y-tick),f'{j*pitch*100:.0f}',fill=text,font=font,stroke_width=max(1,n//1300),stroke_fill=(255,255,255,220))
    for j in range(-int(n/scale/pitch),int(n/scale/pitch)+1):
        x=round(n*.5+j*pitch*scale)
        if not n*.086<=x<=n*.941:continue
        d.line((x,y0-tick,x,y0+tick),fill=line)
        d.text((x,y0+tick+2),f'{j*pitch*100:.0f}',anchor='mt',fill=text,font=font)
    d.text((x0+tick,round(n*.006)),'cm',fill=text,font=font)
    return Image.alpha_composite(rgb.convert('RGBA'),sheet).convert('RGB')


def render_mesh_views(raw, resolution=2048, padding=.05, supersample=2, blender_path='', side_yaw=90.0, ruler_overlay=False, material_preview=False):
    resolution, supersample = int(resolution), int(supersample)
    padding = float(padding)
    if not 256 <= resolution <= 8192 or supersample not in (1, 2):
        raise ValueError('Resolution must be 256..8192 and supersample must be 1 or 2.')
    if resolution * supersample > 8192:
        raise ValueError('resolution × supersample must be at most 8192. Use supersample=1 for an 8192px output.')
    if not .01 <= padding <= .25:
        raise ValueError('Padding must be between .01 and .25 per image edge.')
    executable = find_blender(blender_path)
    params = {'resolution': resolution, 'padding': padding, 'supersample': supersample}
    if float(side_yaw) != 90.0:
        params['side_yaw'] = float(side_yaw)
    if ruler_overlay:
        params['ruler_overlay'] = True
    if material_preview:params['material_preview'] = True
    digest = hashlib.sha256(raw)
    digest.update(json.dumps(params, sort_keys=True).encode())
    digest.update((HERE / 'render_worker.py').read_bytes())
    digest.update(str(Path(executable).stat().st_mtime_ns).encode())
    key = digest.hexdigest()[:20]
    relative = f'cs_mesh_views/{key}'
    work = Path(folder_paths.get_temp_directory()) / relative
    work.mkdir(parents=True, exist_ok=True)
    completed = work / 'render_info.json'
    paths = [work / f'{name}.png' for name in VIEW_NAMES]
    cached = completed.is_file() and all(path.is_file() for path in paths)
    if not cached:
        source = work / 'source.glb'
        source.write_bytes(raw)
        request = work / 'request.json'
        request.write_text(json.dumps({**params, 'source': str(source), 'output_dir': str(work)}), encoding='utf-8')
        print(f'[Character Studio Mesh Views] Rendering four {resolution}px views, supersample {supersample}x', flush=True)
        run_blender(executable, request, work / 'render.log')
        info = json.loads((work / 'cameras.json').read_text(encoding='utf-8'))
        for name, target in zip(VIEW_NAMES, paths):
            raw_path = work / f'{name}.raw.png'
            with Image.open(raw_path) as picture:
                rgba = picture.convert('RGBA')
                white = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
                white.alpha_composite(rgba)
                rgb = white.convert('RGB')
                if rgb.size != (resolution, resolution):
                    rgb = rgb.resize((resolution, resolution), Image.Resampling.LANCZOS)
                if ruler_overlay:
                    rgb=wardrobe_rulers(rgb,info)
                rgb.save(target)
            raw_path.unlink()
        info.update({'version': 1, 'method': 'unlit orthographic mesh views on white',
                     'source_sha256': hashlib.sha256(raw).hexdigest(), **params,
                     'rulers': ('cm above sole; horizontal cm relative to the image centreline' if ruler_overlay else None),
                     'view_order': list(VIEW_NAMES), 'background_rgb': [255, 255, 255],
                     'files': {name: {'filename': f'{name}.png', 'subfolder': relative, 'type': 'temp'}
                               for name in VIEW_NAMES},
                     'projection_note': 'Keep the images square and retain framing during refinement. '
                                        'Camera data is metadata; Reference Paint currently fits its inputs separately.'})
        completed.write_text(json.dumps(info, indent=2), encoding='utf-8')
        source.unlink()
    info = json.loads(completed.read_text(encoding='utf-8'))
    tensors = []
    for path in paths:
        with Image.open(path) as image:
            if image.size != (resolution, resolution):
                raise ValueError(f'Cached render has an unexpected size: {path}')
            array = np.array(image.convert('RGB'), dtype=np.float32) / 255.
        tensors.append(torch.from_numpy(array)[None])
    return tensors, info


class CharacterStudioMeshViews:
    CATEGORY = 'Character Studio'
    FUNCTION = 'render'
    RETURN_TYPES = ('IMAGE', 'IMAGE', 'IMAGE', 'IMAGE', 'STRING')
    RETURN_NAMES = ('front', 'left', 'back', 'right', 'render_info')
    OUTPUT_NODE = True
    DESCRIPTION = ('Renders a Stage 7 merged GLB from front, character-left, back and character-right, '
                   'centered on white squares. Unlit original textures, shared orthographic scale and height, '
                   'no grid, shadows or perspective. Default 2048px, 2x supersampling. '
                   'Returns four IMAGEs for refinement/Save Image and exact camera metadata. Requires Blender.')

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'model_3d': (FILE_TYPES, {'tooltip': 'Connect Stage 7 Head / Body Align output, or Load 3D of its merged GLB.'}),
            'resolution': ('INT', {'default': 2048, 'min': 256, 'max': 8192, 'step': 256}),
            'padding': ('FLOAT', {'default': .05, 'min': .01, 'max': .25, 'step': .01,
                                  'tooltip': 'White margin at each edge; one framing scale is shared by all views.'}),
            'supersample': ('INT', {'default': 2, 'min': 1, 'max': 2, 'step': 1,
                                    'tooltip': '2 renders at twice the resolution then downsamples. Internal maximum 8192px.'}),
        }, 'optional': {
            'blender_path': ('STRING', {'default': '', 'tooltip': 'Empty finds installed Blender automatically; otherwise the blender executable path.'}),
            'side_yaw': ('FLOAT', {'default': 90.0, 'min': 10.0, 'max': 135.0, 'step': 1.0}),
            'ruler_overlay': ('BOOLEAN', {'default': False, 'tooltip': 'Draw orthographic centimetre rulers and guides on QA views only.'}),
            'material_preview': ('BOOLEAN', {'default': False, 'tooltip': 'Use studio lighting for metal and material review. Leave disabled for texture donors.'}),
        }}

    def render(self, model_3d, resolution, padding, supersample, blender_path='', side_yaw=90.0, ruler_overlay=False, material_preview=False):
        tensors, info = render_mesh_views(file_bytes(model_3d), resolution, padding, supersample, blender_path, side_yaw, ruler_overlay, material_preview)
        return {'ui': {'images': [info['files'][name] for name in VIEW_NAMES]},
                'result': (*tensors, json.dumps(info))}


NODE_CLASS_MAPPINGS = {'CharacterStudioMeshViews': CharacterStudioMeshViews}
NODE_DISPLAY_NAME_MAPPINGS = {'CharacterStudioMeshViews': 'Character Studio Mesh Views (Front / Left / Back / Right)'}
