"""Character Studio head/body split from one mask on the original reference.

Face and portrait semantics plus SAM2 define the head, hair and visible neck.
The body is the complementary foreground; connected clothing stays on the body.
Each final part receives one size-appropriate NMKD pass, with source-faithful
head enhancement and shared-mask alignment measurements.
"""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

import folder_paths

HERE = Path(__file__).resolve().parent
STUDIO = HERE/'studio'
# Studio runtime pieces the split needs (models and private packages). Copied once into this node's folder, so the
# node does not depend on Character Studio afterwards.
RUNTIME_PARTS = ['face-detection', 'face-landmarks', 'face-landmarks-v2', 'face-parser-v3', 'portrait-parser',
                 'site-packages', 'head-segmentation']


# MediaPipe face mesh indices (as in Character Studio head_references.LANDMARKS) used for head placement.
FACE_LANDMARKS = {'forehead': 10, 'eye_l': 468, 'eye_r': 473, 'eye_in_l': 133, 'eye_in_r': 362, 'eye_out_l': 33,
                  'eye_out_r': 263, 'sellion': 168, 'nose_tip': 1, 'subnasale': 2, 'lip_center': 13,
                  'mouth_l': 61, 'mouth_r': 291, 'chin': 152}


def ensure_runtime():
    runtime = STUDIO/'runtime'
    marker = runtime/'.complete'
    if marker.is_file(): return
    config = json.loads((HERE/'config.json').read_text(encoding='utf-8'))
    source = Path(config['studio_runtime'])
    missing = [part for part in RUNTIME_PARTS if not (source/part).is_dir()]
    if missing: raise RuntimeError(f'Studio runtime folder {source} is missing {missing}; set studio_runtime in {HERE/"config.json"}')
    print('[Character Studio Head/Body Split] one-time copy of the segmentation models into', runtime, flush=True)
    for part in RUNTIME_PARTS:
        shutil.copytree(source/part, runtime/part, dirs_exist_ok=True)
    marker.write_text(json.dumps({'source': str(source), 'parts': RUNTIME_PARTS}), encoding='utf-8')


def to_pil(image):
    """ComfyUI IMAGE (first of the batch) -> 8-bit RGB, the same pixels LoadImage read."""
    array = image[0, ..., :3].cpu().numpy()
    return Image.fromarray(np.clip(np.round(array*255), 0, 255).astype(np.uint8))


def to_tensor(picture):
    return torch.from_numpy(np.asarray(picture.convert('RGB')).astype(np.float32)/255.)[None]


def upscale_with(model, picture):
    """ComfyUI 'Upscale Image (using Model)', then 8-bit like SaveImage (the Studio saved and reloaded this PNG)."""
    from comfy_extras.nodes_upscale_model import ImageUpscaleWithModel
    output = ImageUpscaleWithModel.execute(model, to_tensor(picture))
    result = output.result[0] if hasattr(output, 'result') else output[0]
    return Image.fromarray(np.clip(255.*result[0].cpu().numpy(), 0, 255).astype(np.uint8))


def model_scale(model):
    return int(round(float(getattr(model, 'scale', 0))))


def upscale_factor(width, height):
    """Studio rule: upscale only until the shorter side reaches 1024 px (none at 1024 or more)."""
    shorter = min(width, height)
    if shorter >= 1024: return 1
    return next((f for f in (2, 4) if shorter*f >= 1024), 8)


def square(picture, models, size=1024, preserve_lines=False, background=(255, 255, 255)):
    """Proper NMKD model for the part, then fitted (aspect kept) on a square with the input background."""
    factor = upscale_factor(*picture.size)
    if factor > 1:
        original = picture
        picture = upscale_with(models[factor], picture)
        if preserve_lines:
            baseline = np.asarray(original.resize(picture.size, Image.Resampling.LANCZOS), np.float32)
            detail = np.clip(np.asarray(picture, np.float32)-baseline, -8., 8.)
            picture = Image.fromarray(np.uint8(np.clip(np.round(baseline+detail), 0, 255)))
    scale = size/max(picture.size)
    fitted = picture.resize((max(1, round(picture.width*scale)), max(1, round(picture.height*scale))), Image.Resampling.LANCZOS)
    canvas = Image.new('RGB', (size, size), background)
    canvas.paste(fitted, ((size-fitted.width)//2, (size-fitted.height)//2))
    return canvas, factor


def square_mask(alpha, factor, size=1024):
    """Fit the extraction alpha to the same dimensions and centred padding as square()."""
    width, height = alpha.width*factor, alpha.height*factor
    if factor > 1:
        alpha = alpha.resize((width, height), Image.Resampling.LANCZOS)
    scale = size/max(width, height)
    fitted = alpha.resize((max(1, round(width*scale)), max(1, round(height*scale))), Image.Resampling.LANCZOS)
    canvas = Image.new('L', (size, size), 0)
    canvas.paste(fitted, ((size-fitted.width)//2, (size-fitted.height)//2))
    return canvas


def input_background(image):
    rgb = np.asarray(image)[..., :3]
    border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    return (0, 0, 0) if np.median(border, axis=0).max() < 128 else (255, 255, 255)


def on_background(rgba, background):
    canvas = Image.new('RGBA', rgba.size, (*background, 255))
    canvas.alpha_composite(rgba.convert('RGBA'))
    return canvas.convert('RGB')


# --- Studio body mask (projection_core.panel_mask, cropped_trellis.connected_from / prepare), unchanged -------------
def _grow_within(seed, allowed):
    """Grow seed through allowed pixels (4-connected) until it stops changing."""
    region = seed & allowed
    while True:
        grown = region.copy()
        grown[1:] |= region[:-1];grown[:-1] |= region[1:]
        grown[:, 1:] |= region[:, :-1];grown[:, :-1] |= region[:, 1:]
        grown &= allowed
        if (grown == region).all():
            return region
        region = grown


def panel_mask(image, threshold=242, factor=8):
    """Character pixels excluding border-connected near-white / near-black background."""
    rgb = image[..., :3].astype(np.float32)
    white = (rgb.max(axis=-1) <= 255-threshold if input_background(image) == (0, 0, 0)
             else rgb.min(axis=-1) >= threshold)
    if image.shape[-1] == 4:
        white |= image[..., 3] <= 127
    height, width = white.shape
    h, w = height // factor, width // factor
    blocks = white[:h * factor, :w * factor].reshape(h, factor, w, factor).all(axis=(1, 3))
    border = np.zeros_like(blocks);border[0] = border[-1] = True;border[:, 0] = border[:, -1] = True
    coarse = _grow_within(border, blocks)
    seed = np.zeros_like(white)
    seed[:h * factor, :w * factor] = np.repeat(np.repeat(coarse, factor, 0), factor, 1)
    seed[0] = seed[-1] = True;seed[:, 0] = seed[:, -1] = True
    return ~_grow_within(seed, white)


def connected_from(mask, seed, step=4):
    """Pixels of mask connected (8-way, at 1/step resolution) to mask & seed. Pure numpy geodesic growth."""
    h, w = mask.shape; H, W = -(-h//step), -(-w//step)
    def small(m):
        p = np.zeros((H*step, W*step), bool); p[:h, :w] = m
        return p.reshape(H, step, W, step).any((1, 3))
    region, grown = small(mask), small(mask & seed)
    while True:
        p = np.pad(grown, 1)
        nxt = region & (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
                        | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:])
        if (nxt == grown).all(): break
        grown = nxt
    return np.repeat(np.repeat(grown, step, 0), step, 1)[:h, :w]


def body_part(source, meta, context):
    """Complementary source masks; detached head-edge fragments never belong to the body."""
    x0, y0, x1, y1 = meta['contextSourceBox']
    head = Image.new('L', source.size)
    head.paste(context.resize((x1-x0, y1-y0), Image.Resampling.LANCZOS), (x0, y0))
    foreground = panel_mask(np.asarray(source)).astype(bool)
    head_mask = foreground & (np.asarray(head) >= 128)
    # Assign antialiased hair-edge fragments to the head, never to the body.
    near = np.asarray(Image.fromarray(head_mask.astype(np.uint8)*255).filter(ImageFilter.MaxFilter(5))) > 0
    upper = np.arange(source.height)[:, None] < meta['neckCutSourceY']
    body = foreground & ~head_mask
    joined = connected_from(body, np.arange(source.height)[:, None] >= meta['neckCutSourceY'], step=1)
    head_mask |= body & ~joined & near & upper
    body = foreground & ~head_mask
    return Image.fromarray(np.dstack([np.asarray(source), body.astype(np.uint8)*255])), body


def reference_measures(source, meta, context):
    """Character Studio cropped_trellis.reference_measures: figure feet / crown rows, T-pose arm line, fingertip span and
    its centre, head mask area, centroid and bottom row, and the neck cut row (all in reference pixels)."""
    figure = panel_mask(np.asarray(source)).astype(bool)
    rows = np.where(figure.any(1))[0]
    left = np.array([np.where(r)[0].min() if r.any() else 0 for r in figure])
    right = np.array([np.where(r)[0].max() if r.any() else 0 for r in figure])
    width = np.where(figure.any(1), right-left, 0)
    span = int(width.max()); arms = np.where(width >= .8*span)[0]
    hy, hx = np.where(np.asarray(context) > 127)
    return {'feetRow': int(rows.max()), 'crownRow': int(rows.min()), 'armLineRow': float(arms.mean()), 'spanPx': span,
            'spanCentreX': float((left[arms].min()+right[arms].max())/2),
            'headAreaPx': int(len(hy)), 'headCentroidPx': [float(hx.mean()), float(hy.mean())],
            'headBottomRow': int(hy.max()), 'neckCutRow': float(meta.get('roundedNeckTrim', {}).get('centreSourceY', meta['neckCutSourceY']))}


def run_split(script, args, log):
    command = [sys.executable, '-u', '-X', 'utf8', '-s', str(script), *args]
    with open(log, 'a', encoding='utf-8') as handle:
        done = subprocess.run(command, cwd=str(STUDIO), stdout=handle, stderr=subprocess.STDOUT)
    if done.returncode:
        tail = Path(log).read_text(encoding='utf-8', errors='replace')[-3000:]
        raise RuntimeError(f'Head/body segmentation failed (see {log}):\n{tail}')


class CharacterStudioHeadBodySplit:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'image': ('IMAGE', {'tooltip': 'Full-body front T-pose reference on a solid black or white background; output keeps that background.'}),
            'upscale_model_2x': ('UPSCALE_MODEL', {'tooltip': '2x NMKD model (Load Upscale Model).'}),
            'upscale_model_4x': ('UPSCALE_MODEL', {'tooltip': '4x NMKD model (Load Upscale Model).'}),
            'upscale_model_8x': ('UPSCALE_MODEL', {'tooltip': '8x NMKD model (Load Upscale Model), used once after masking if required by the crop size.'}),
        }}

    RETURN_TYPES = ('IMAGE', 'IMAGE', 'STRING', 'MASK', 'MASK')
    OUTPUT_NODE = True  # a stage that ends with this node (no Save node after it) can run on its own
    RETURN_NAMES = ('head', 'body', 'split_info', 'head_mask', 'body_mask')
    FUNCTION = 'split'
    CATEGORY = 'Character Studio'
    DESCRIPTION = ('Character Studio head and body split: shared semantic neck/clothing boundary. Head (with hair and neck) '
                   'and headless body, each upscaled with the matching NMKD model (shorter side to at least 1024 px) '
                   'and fitted on a 1024 x 1024 square preserving the input black/white background. head_mask and body_mask match these images (white foreground). split_info carries the reference measures for the Head / Body Align node.')

    def split(self, image, upscale_model_2x, upscale_model_4x, upscale_model_8x):
        models = {2: upscale_model_2x, 4: upscale_model_4x, 8: upscale_model_8x}
        for factor, model in models.items():
            if model_scale(model) != factor:
                raise ValueError(f'upscale_model_{factor}x is a {model_scale(model)}x model; connect a {factor}x NMKD model')
        ensure_runtime()
        source = to_pil(image)
        digest = hashlib.sha256(np.asarray(source).tobytes()).hexdigest()[:16]
        work = Path(folder_paths.get_temp_directory())/'advisor_head_body_split'/digest
        shutil.rmtree(work, ignore_errors=True); (work/'mask').mkdir(parents=True)
        reference = work/'front.png'; source.save(reference)
        background = input_background(source)
        if background == (0, 0, 0):
            # Parsers expect white; normalize only border-connected background for analysis.
            # Export pixels below are always taken from the original source.
            analysis = np.asarray(source).copy()
            analysis[~panel_mask(analysis)] = 255
            reference = work/'front-analysis.png'
            Image.fromarray(analysis).save(reference)
        script = STUDIO/'head_reference_extraction.py'; log = work/'split.log'
        base = ['--image', str(reference), '--output', str(work/'mask')]
        # Mask original reference pixels first; NMKD is applied once to each final part.
        run_split(script, base, log)
        meta = json.loads((work/'mask/extraction.json').read_text())
        context_alpha = Image.open(work/'mask/head-context.png').getchannel('A')
        x0, y0, x1, y1 = meta['contextSourceBox']
        head_alpha = Image.new('L', source.size)
        head_alpha.paste(context_alpha.resize((x1-x0, y1-y0), Image.Resampling.LANCZOS), (x0, y0))
        foreground = panel_mask(np.asarray(source)).astype(bool)
        head_mask = foreground & (np.asarray(head_alpha) >= 128)
        body_rgba, body = body_part(source, meta, context_alpha)
        head_mask = foreground & ~body
        # Preserve the smooth SAM outline for the enlarged head. Its RGB is
        # the original reference enlarged with Lanczos, never pre-sharpened.
        head_rgba = Image.open(work/'mask/head-rgba.png')
        if background == (0, 0, 0):
            original_crop = source.crop(meta['contextSourceBox']).resize(tuple(meta['contextSize']), Image.Resampling.LANCZOS)
            original_crop = original_crop.crop(meta['headCropInContext']).convert('RGBA')
            original_crop.putalpha(head_rgba.getchannel('A'))
            head_rgba = original_crop
        Image.fromarray(head_mask.astype(np.uint8)*255).save(work/'head-mask-source.png')
        Image.fromarray(body.astype(np.uint8)*255).save(work/'body-mask-source.png')
        overlay = np.asarray(source).copy()
        overlay[head_mask] = np.uint8(overlay[head_mask]*.55+np.array([40,210,120])*.45)
        overlay[body] = np.uint8(overlay[body]*.75+np.array([70,120,245])*.25)
        Image.fromarray(overlay).save(work/'split-overlay.png')
        partition = {'overlap_pixels': int((head_mask & body).sum()),
                     'missing_foreground_pixels': int((foreground & ~(head_mask | body)).sum()),
                     'head_source_pixels': int(head_mask.sum()), 'body_source_pixels': int(body.sum())}
        # Face landmarks of the reference (same detector the align node uses on the head mesh render).
        run_split(STUDIO/'face_landmarks_worker.py', [str(reference), str(work/'face-landmarks.json')], log)
        dense = json.loads((work/'face-landmarks.json').read_text()).get('densePoints') or []
        face = {name: dense[i] for name, i in FACE_LANDMARKS.items() if i < len(dense)}
        info = {'version': 2, 'reference': reference_measures(source, meta, Image.fromarray(head_mask.astype(np.uint8)*255)), 'faceLandmarks': face,
                'sourceSize': list(source.size), 'contextSourceBox': meta['contextSourceBox'],
                'neckCutSourceY': meta['neckCutSourceY'], 'landmarksSource': meta['landmarksSource'],
                'roundedNeckTrim': meta['roundedNeckTrim'],
                'backgroundRGB': list(background),
                'partition': partition, 'boundary': 'rounded skin neck cap; hair preserved'}
        ys, xs = np.where(body)
        body_rgba = body_rgba.crop((max(0, int(xs.min())-8), max(0, int(ys.min())-8),
                                    min(source.width, int(xs.max())+9), min(source.height, int(ys.max())+9)))
        head_square, head_factor = square(on_background(head_rgba, background), models, preserve_lines=True, background=background)
        body_square, body_factor = square(on_background(body_rgba, background), models, background=background)
        head_square_mask = square_mask(head_rgba.getchannel('A'), head_factor)
        body_square_mask = square_mask(body_rgba.getchannel('A'), body_factor)
        head_square_mask.save(work/'head-mask-1024.png'); body_square_mask.save(work/'body-mask-1024.png')
        head_square.save(work/'head-1024.png'); body_square.save(work/'body-1024.png')
        (work/'split_info.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
        (work/'split.json').write_text(json.dumps({**meta, 'headUpscale': head_factor, 'bodyUpscale': body_factor,
                                                   'backgroundRGB': list(background), 'headSize': list(head_rgba.size), 'bodySize': list(body_rgba.size),
                                                   'partition': partition, 'headEnhancement': 'one NMKD pass; RGB deviation limited to 8 from source Lanczos'}, indent=2))
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        print(f'[Character Studio Head/Body Split] head {head_rgba.size} x{head_factor}, body {body_rgba.size} x{body_factor} -> 1024 squares; {work}', flush=True)
        return (to_tensor(head_square), to_tensor(body_square), json.dumps(info),
                torch.from_numpy(np.asarray(head_square_mask).astype(np.float32)/255.)[None],
                torch.from_numpy(np.asarray(body_square_mask).astype(np.float32)/255.)[None])


NODE_CLASS_MAPPINGS = {'CharacterStudioHeadBodySplit': CharacterStudioHeadBodySplit}
NODE_DISPLAY_NAME_MAPPINGS = {'CharacterStudioHeadBodySplit': 'Character Studio Head / Body Split (1024)'}
