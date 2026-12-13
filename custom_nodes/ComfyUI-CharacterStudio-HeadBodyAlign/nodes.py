"""Character Studio Head / Body Align: place the head GLB on the body GLB and merge them into one GLB.

Same placement as Character Studio Stage 5: an automatic placement from the reference (the split info from the
Character Studio Head / Body Split node), plus a manual adjustment (move x / y / z in mm, uniform size in %). The node's
3D review panel shows head and body together; Auto Align returns to the automatic placement. The output is one GLB with
the body unchanged and the head as a second part (positions baked). Nothing is made watertight here.
"""
import hashlib
import json
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

import folder_paths
from . import align_core, glb_data

FILE_TYPES = 'FILE_3D_GLB,FILE_3D'
# Face landmark detector: the one the Head / Body Split node runs on the reference (same model on both sides).
FACE_WORKER = Path(__file__).resolve().parent.parent/'ComfyUI-CharacterStudio-HeadBodySplit'/'studio'/'face_landmarks_worker.py'


def head_face(head_raw, model, binary, head_pts, folder):
    """Face landmarks (eyes, nose, mouth, chin) of the head mesh, from a front render. Cached per head."""
    cache = folder/'head-face-v2.json'  # v2: landmarks checked for plausibility by the worker
    if cache.is_file(): return json.loads(cache.read_text(encoding='utf-8'))
    if not (FACE_WORKER.parent/'runtime'/'.complete').is_file():
        return {'error': 'face detector not ready: run Character Studio Head / Body Split once'}
    image, mapping = align_core.render_front(head_pts, align_core.colours(model, binary))
    image.save(folder/'head-front.png')
    done = subprocess.run([sys.executable, '-u', '-X', 'utf8', '-s', str(FACE_WORKER), str(folder/'head-front.png'),
                           str(folder/'head-face-dense.json')], cwd=str(FACE_WORKER.parent), capture_output=True, text=True)
    dense = None
    if done.returncode == 0: dense = json.loads((folder/'head-face-dense.json').read_text()).get('densePoints')
    result = {'mesh': align_core.mesh_landmarks(dense, mapping)} if dense else \
        {'error': 'no face found on the head front render' + (f' ({done.stderr.strip()[-300:]})' if done.returncode else '')}
    if dense: cache.write_text(json.dumps(result), encoding='utf-8')
    return result


def file_bytes(model):
    if (model.format or 'glb') != 'glb': raise ValueError(f'A GLB model is needed, got {model.format!r}')
    return model.get_bytes()


def to_pil(image):
    return Image.fromarray(np.clip(np.round(image[0, ..., :3].cpu().numpy()*255), 0, 255).astype(np.uint8))


def temp_copy(raw, name, folder):
    """Copy for the review panel in ComfyUI's temp folder (served by /view?type=temp)."""
    path = Path(folder_paths.get_temp_directory())/'cs_head_body_align'/folder/name
    if not path.is_file() or path.stat().st_size != len(raw):
        path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(raw)
    return {'filename': name, 'subfolder': f'cs_head_body_align/{folder}', 'type': 'temp'}


class CharacterStudioHeadBodyAlign:
    DESCRIPTION = ('Places the head on the body as Character Studio Stage 5 does and merges both into one GLB. '
                   'Auto Align = the automatic placement from the reference: the head with its hair fitted to the reference '
                   'head silhouette - width, height and position from the front image, depth and front/back position from '
                   'the side image (face landmarks give the starting point); the move / size values adjust it. '
                   'Run once to see head and body in the 3D review; adjust, then run again to merge.')
    CATEGORY = 'Character Studio'
    RETURN_TYPES = ('FILE_3D_GLB',)
    RETURN_NAMES = ('model_3d',)
    FUNCTION = 'align'
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        pct = lambda tip: ('FLOAT', {'default': 100.0, 'min': 50.0, 'max': 200.0, 'step': 0.1, 'tooltip': tip})
        mm = lambda tip: ('FLOAT', {'default': 0.0, 'min': -500.0, 'max': 500.0, 'step': 0.5, 'tooltip': tip})
        return {'required': {
            'head_model': (FILE_TYPES, {'tooltip': 'Head GLB (face, hair and neck to the neck base).'}),
            'body_model': (FILE_TYPES, {'tooltip': 'Headless body GLB.'}),
            'split_info': ('STRING', {'forceInput': True,
                                      'tooltip': 'split_info from Character Studio Head / Body Split (reference measures).'}),
            'height_m': ('FLOAT', {'default': 1.70, 'min': 0.3, 'max': 5.0, 'step': 0.01,
                                   'tooltip': 'Character height in metres; only turns the move values into millimetres.'}),
            'move_x_mm': mm('Head left (-) / right (+).'),
            'move_y_mm': mm('Head down (-) / up (+).'),
            'move_z_mm': mm('Head back (-) / forward (+).'),
            'size_percent': ('FLOAT', {'default': 100.0, 'min': 50.0, 'max': 200.0, 'step': 0.1,
                                       'tooltip': 'Uniform head size about its centre, % of the automatic placement.'}),
        }, 'optional': {'width_percent': pct('Head width (x) about its centre, % of the automatic placement.'),
                        'height_percent': pct('Head height (y) about its centre, % of the automatic placement.'),
                        'depth_percent': pct('Head depth (z, front to back) about its centre, % of the automatic placement.'),
                        'front_image': ('IMAGE', {'tooltip': 'Front reference, shown beside the 3D review.'}),
                        'side_image': ('IMAGE', {'tooltip': 'Side (profile) reference on black or white, or a 4-view sheet '
                                                 '(front, left, back, right: the left view is used). Auto Align then '
                                                 'also matches the head depth and size from the side.'})}}

    def align(self, head_model, body_model, split_info, height_m, move_x_mm, move_y_mm, move_z_mm, size_percent,
              width_percent=100.0, height_percent=100.0, depth_percent=100.0,
              front_image=None, side_image=None):
        from comfy_api.latest import Types
        info = json.loads(split_info) if isinstance(split_info, str) else dict(split_info)
        if info.get('mode') == 'modular_neck_stitch':
            merged, report = align_core.stitch_modular_neck(file_bytes(body_model), file_bytes(head_model),
                                                          float(info.get('gap_m', .012)), float(info.get('tone_match', 0.)),
                                                          float(info.get('head_cut_fraction', .06)),
                                                          bool(info.get('dedupe_exact_faces', False)))
            print('[Character Studio Modular Neck Stitch] '+json.dumps(report), flush=True)
            return {'result': (Types.File3D(BytesIO(merged), file_format='glb'),)}
        if info.get('mode') in ('scalp_hair', 'scalp_only'):
            hair_raw, body_raw = file_bytes(head_model), file_bytes(body_model)
            options = {'height_m': height_m, 'move_mm': [move_x_mm, move_y_mm, move_z_mm],
                       'percent': [width_percent, height_percent, depth_percent],
                       'size_percent': size_percent, 'head_only': info.get('mode') == 'scalp_only'}
            merged, report = align_core.fit_hair(body_raw, hair_raw, options)
            print('[Character Studio Scalp Fit] '+json.dumps(report), flush=True)
            return {'result': (Types.File3D(BytesIO(merged), file_format='glb'),)}
        ref = info.get('reference', info)
        missing = [k for k in ['feetRow', 'crownRow', 'armLineRow', 'spanPx', 'spanCentreX', 'headAreaPx',
                               'headCentroidPx', 'neckCutRow'] if k not in ref]
        if missing: raise ValueError(f'split_info is missing {missing}; connect split_info from the Head / Body Split node')
        head_raw, body_raw = file_bytes(head_model), file_bytes(body_model)
        key = hashlib.sha256(head_raw[:1 << 20]+body_raw[:1 << 20]+str(len(head_raw)+len(body_raw)).encode()
                             + json.dumps(ref, sort_keys=True).encode()
                             + (side_image[0].cpu().numpy().tobytes()[::97] if side_image is not None else b'')).hexdigest()[:16]
        head_glb = glb_data.read(head_raw)[:2]
        head_pts = align_core.positions(*head_glb)
        body_pts = align_core.positions(*glb_data.read(body_raw)[:2])
        folder = Path(folder_paths.get_temp_directory())/'cs_head_body_align'/key; folder.mkdir(parents=True, exist_ok=True)
        face, face_note = None, None
        if info.get('faceLandmarks'):
            found = head_face(head_raw, *head_glb, head_pts, folder)
            if 'mesh' in found: face = {'mesh': found['mesh'], 'reference': info['faceLandmarks']}
            else: face_note = found['error']
        else: face_note = 'split_info has no face landmarks (re-run the Head / Body Split node)'
        side = None
        if side_image is not None:
            side = to_pil(side_image)
            if side.width >= 3.5*side.height: side = side.crop((side.width//4, 0, side.width//2, side.height))
        auto = align_core.auto_placement(body_pts, head_pts, ref, float(height_m), side, face,
                                         to_pil(front_image) if front_image is not None else None)
        if face_note: auto['faceNote'] = face_note+'; size and position from the head outline'
        values = {'x': move_x_mm, 'y': move_y_mm, 'z': move_z_mm, 'scale': size_percent,
                  'sx': width_percent, 'sy': height_percent, 'sz': depth_percent}
        S, T = align_core.final_transform(auto, values)
        merged = align_core.merge(body_raw, head_raw, S, T, auto.get('bodyTransform'), auto.get('bodyProfile'))
        review = {'head': temp_copy(head_raw, 'head.glb', key), 'body': temp_copy(body_raw, 'body.glb', key),
                  'auto': auto, 'values': values}
        for name, picture in [('front', to_pil(front_image) if front_image is not None else None), ('side', side)]:
            if picture is None: continue
            picture.save(folder/(name+'.png'))
            review[name] = {'filename': name+'.png', 'subfolder': f'cs_head_body_align/{key}', 'type': 'temp'}
        print(f"[Character Studio Head/Body Align] auto scale {auto['scale']:.4f}, adjustment {values}, "
              f"overlap {auto['overlap']/auto['unitsPerMm']:.1f} mm"
              + (f"; face landmarks {len(auto['landmarks']['keys'])}, error {auto['landmarks']['rmsMm']:.1f} mm rms"
                 if auto['landmarks'] else f"; {auto.get('faceNote')}")
              + (f"; head silhouette fit {auto['silhouettes']}" if auto.get('silhouettes') else '')
              + (f"; side fit IoU {auto['side']['iou']:.2f}, size x{auto['side']['sizeFactor']:.3f}" if auto['side'] else '')
              + (f"; {auto['warning']}" if auto['warning'] else ''), flush=True)
        return {'ui': {'cs_align': [review]}, 'result': (Types.File3D(BytesIO(merged), file_format='glb'),)}


NODE_CLASS_MAPPINGS = {'CharacterStudioHeadBodyAlign': CharacterStudioHeadBodyAlign}
NODE_DISPLAY_NAME_MAPPINGS = {'CharacterStudioHeadBodyAlign': 'Character Studio Head / Body Align'}
