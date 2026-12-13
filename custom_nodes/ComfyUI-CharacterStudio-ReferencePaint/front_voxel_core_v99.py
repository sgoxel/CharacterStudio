"""Project reference views onto visible TRELLIS colour voxels before texture baking."""
from .front_voxel_core import eye_skin_region, clean_eye_skin

import copy
import json
import logging

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.sparse import coo_matrix, diags
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.interpolate import RBFInterpolator
from scipy.spatial import ConvexHull, cKDTree

import comfy.utils
import comfy.model_management
from comfy_api.latest import Types
from .projection_core import sample, view_coords, vertex_normals, basis
from .projection_raster import rasterise


FRONT = {"+Z": (0., 0., -1.), "-Z": (0., 0., 1.),
         "+X": (-1., 0., 0.), "-X": (1., 0., 0.)}
# Keys of the (character's left, back, right) views for each front axis (Y-up).
SIDES = {'+Z': ('+X', '-Z', '-X'), '-Z': ('-X', '+Z', '+X'), '+X': ('-Z', '-X', '+Z'), '-X': ('+Z', '+X', '-Z')}
UP = (0., 1., 0.)
VIEW_NAMES = ('front', 'left', 'back', 'right')
# Facing ramp of the front view's exclusive claim (unguarded, unfeathered facing).
CLAIM_RAMP = (.2, .45)
# Front view only: the hair guard applies where the front faces the camera less than this (|n.d|).
FRONT_HAIR_FACING = .7
# A side/back view votes "hair" on a voxel when it sees it at least this well (raw weight) and its sample is dark.
HAIR_VOTE_WEIGHT = .25
# A depth step larger than this many voxels between neighbouring pixels is an occlusion edge.
EDGE_DEPTH_GAP_VOXELS = 12
# Automatic background detection: foreground components smaller than this fraction of the largest one are specks (e.g. upscaler edge lines) and are dropped.
FOREGROUND_MIN_FRACTION = .01


def foreground(image, mask, meaning):
    if mask is not None and (meaning == 'foreground' or np.any(mask)):
        return np.clip(1. - mask if meaning == 'background (LoadImage)' else mask, 0., 1.), None
    if image.shape[-1] == 4:
        return np.clip(image[..., 3], 0., 1.), None
    rgb = image[..., :3]
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    background = np.median(border, axis=0)
    # Adaptive: a clean solid background needs a tight threshold so dark clothing is not absorbed.
    dev = np.max(np.abs(border - background), axis=-1)
    thr = float(np.clip(3.0 * np.percentile(dev, 95) + 0.008, 0.012, 0.06))
    similar = np.max(np.abs(rgb - background), axis=-1) < thr
    seed = np.zeros_like(similar)
    seed[0] = similar[0]; seed[-1] = similar[-1]
    seed[:, 0] = similar[:, 0]; seed[:, -1] = similar[:, -1]
    fg = ~ndimage.binary_propagation(seed, mask=similar)
    if fg.any():
        labels, count = ndimage.label(fg)
        if count > 1:
            sizes = np.bincount(labels.ravel())
            keep = sizes >= FOREGROUND_MIN_FRACTION * sizes[1:].max()
            keep[0] = False
            fg = keep[labels]
    return fg.astype(np.float32), thr


def occlusion_edges(depth, covered, depth_gap):
    """Covered pixels that jump in depth by more than depth_gap to a covered 4-neighbour.

    Silhouette pixels (uncovered neighbours) are not edges here; alpha feathering handles the silhouette."""
    height, width = covered.shape
    dense = np.where(covered, depth, 0.).astype(np.float32)
    padded_cov = np.pad(covered, 1, mode='edge')
    padded_depth = np.pad(dense, 1, mode='edge')
    edge = np.zeros_like(covered)
    for dy, dx in ((0, 1), (2, 1), (1, 0), (1, 2)):
        neighbour_cov = padded_cov[dy:dy + height, dx:dx + width]
        neighbour_depth = padded_depth[dy:dy + height, dx:dx + width]
        edge |= neighbour_cov & (np.abs(dense - neighbour_depth) > depth_gap)
    return covered & edge


def project_item(verts, faces, image, alpha, key, alignment,
                 scale_percent, offset_x, offset_y, feather_pixels, strength,
                 projection_resolution, facing_start, facing_full, edge_guard_pixels,
                 voxel_size):
    direction = np.array(FRONT[key], dtype=np.float32)
    coords = view_coords(verts, direction, up=UP)
    scale, offset, raster_scale, rh, rw = frame_fit(
        coords, alpha, image.shape, alignment, scale_percent, offset_x, offset_y, projection_resolution)
    ids, bary, depth = rasterise((coords[:, :2] * scale + offset) * raster_scale,
                                 coords[:, 2], faces, rw, rh)
    covered = ids >= 0
    facing = np.zeros((rh, rw), dtype=np.float32)
    if covered.any():
        # Per-pixel face normal: independent of triangle winding and vertex-normal summation.
        tri = verts[faces[ids[covered]]]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        facing[covered] = np.abs(n @ direction)
        # Normalized convolution over covered pixels only suppresses voxel-mesh staircase noise.
        cov = covered.astype(np.float32)
        facing = np.where(covered, ndimage.gaussian_filter(facing * cov, 1.5)
                          / np.maximum(ndimage.gaussian_filter(cov, 1.5), 1e-6), 0.).astype(np.float32)
    t = np.clip((facing - facing_start) / max(facing_full - facing_start, 1e-6), 0., 1.)
    weights = t * t * (3 - 2 * t)
    # Exclusive claim: smoothstep of the unguarded, unfeathered facing. Other views may only paint the remainder.
    tc = np.clip((facing - CLAIM_RAMP[0]) / (CLAIM_RAMP[1] - CLAIM_RAMP[0]), 0., 1.)
    claim = np.where(covered, tc * tc * (3 - 2 * tc), 0.).astype(np.float32)
    # Surfaces next to a large depth jump (occlusion edge) take colour from the other view.
    radius = int(round(edge_guard_pixels))
    if radius > 0:
        edge = occlusion_edges(depth, covered, EDGE_DEPTH_GAP_VOXELS * voxel_size)
        edge = ndimage.binary_dilation(edge, iterations=radius)
        weights[edge] = 0.
    if feather_pixels > 0:
        # Padding makes image boundaries part of the mask boundary as well.
        distance = ndimage.distance_transform_edt(np.pad(alpha > .5, 1))[1:-1, 1:-1]
        alpha = alpha * np.clip((distance - .5) / feather_pixels, 0., 1.)
    yy, xx = np.mgrid[:rh, :rw]
    weights *= sample(alpha[..., None], (xx.ravel() + .5) / raster_scale[0],
                      (yy.ravel() + .5) / raster_scale[1])[:, 0].reshape(rh, rw) * strength
    weights[~covered] = 0.
    preview = np.asarray(Image.fromarray((np.clip(image[..., :3], 0, 1) * 255).astype(np.uint8)).resize((rw, rh)), dtype=np.float32) / 255.
    edge = covered & ~ndimage.binary_erosion(covered)
    preview[edge] = [0., 1., 1.]
    return direction, scale, offset, raster_scale, depth, weights, preview, claim, facing, ids


def skin_like(c):
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    mx, mn = c.max(axis=-1), c.min(axis=-1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    return (r > g) & (g >= b * .9) & (r - b > .08) & (mx > .35) & (sat >= .12) & (sat <= .65)


def dark_like(c):
    return c.max(axis=-1) < .24


def hair_reject(sampled, native):
    """Skin sampled onto dark native (or dark onto skin) is a hair/skin mix-up between views."""
    return (skin_like(sampled) & dark_like(native)) | (dark_like(sampled) & skin_like(native))


def hair_colour_coords(view, xy, colour_xy, hair_region=None):
    parts, reference = view.get('native_parts'), view.get('reference_parts')
    if parts is None or reference is None or reference.get('hair_nearest') is None:
        return colour_xy
    local = (colour_xy - reference['box']) * (512. / reference['side'])
    native_hair = parts_at(parts, xy * view['raster_scale'], 'hair')
    if hair_region is not None:
        native_hair = np.maximum(native_hair, hair_region)
    distance = sample_grid(reference['hair_distance'], local[:, 0], local[:, 1])
    replace = (native_hair > .65) & (parts_at(reference, colour_xy, 'face') > .5) & (distance <= 40.)
    if not replace.any():
        return colour_xy
    pixel = np.floor(local[replace]).astype(np.int64).clip(0, 511)
    nearest = reference['hair_nearest'][:, pixel[:, 1], pixel[:, 0]][::-1].T
    result = colour_xy.copy()
    result[replace] = (nearest + .5) * (reference['side'] / 512.) + reference['box']
    return result


def hair_boundary_weight(view, xy):
    parts, reference = view.get('native_parts'), view.get('reference_parts')
    if parts is None or reference is None or 'hair' not in reference:
        return np.zeros(len(xy), np.float32)
    local = xy * view['raster_scale']
    native_face = smoothstep((parts_at(parts, local, 'face') - .35) / .3)
    reference_hair = smoothstep((parts_at(reference, xy, 'hair') - .35) / .3)
    nearby = np.zeros(len(xy), np.float32)
    if parts.get('hair_distance') is not None:
        nearby = 1. - smoothstep((parts_at(parts, local, 'hair_distance') - 8.) / 4.)
    if view.get('brow_y') is not None:
        nearby = np.maximum(nearby, smoothstep((view['brow_y'] - xy[:, 1]) / max(.08 * view['face_width'], 1.)))
    if view.get('brow_y') is not None and parts.get('hair_distance') is not None and reference.get('hair_distance') is not None:
        edge = 1. - smoothstep((parts_at(parts, local, 'hair_distance') - 5.) / 3.)
        close_reference = (parts_at(reference, xy, 'hair_distance') <= 40.).astype(np.float32)
        above_brow = smoothstep((view['brow_y'] - xy[:, 1]) / max(.04 * view['face_width'], 1.))
        reference_hair = np.maximum(reference_hair, edge * close_reference * above_brow)
    sensitive = np.zeros(len(xy), np.float32) if 'protected_features' not in parts else smoothstep((parts_at(parts, local, 'protected_features') - .2) / .4)
    return native_face * reference_hair * nearby * (1. - sensitive)


def hair_sample_weight(view, xy, colour_xy, rgb):
    parts = view.get('native_parts')
    if parts is None:
        return np.ones(len(xy), np.float32)
    hair = smoothstep((parts_at(parts, xy * view['raster_scale'], 'hair') - .35) / .4)
    reference = view.get('reference_parts')
    skin = skin_like(rgb).astype(np.float32) if reference is None else smoothstep((parts_at(reference, colour_xy) - .3) / .4)
    return 1. - hair * skin


def view_samples(points, view, tolerance, warp=None, sample_all=False, full=False, extra_tolerance=None, also=None):
    """Visibility-gated weight, RGB and front-claim of one view for each voxel point.

    warp maps the pixel coordinates used for colour only (visibility and weight keep the plain projection).
    sample_all samples colour for every visible voxel (and every voxel in the boolean array `also`).
    full also returns (visible, colour coordinates).
    extra_tolerance(xy) gives the per-point widening of the depth tolerance (view pixel frame, e.g. eye fix)."""
    projected = view_coords(points, view['direction'], up=UP)
    xy = projected[:, :2] * view['scale'] + view['offset']
    pixel = np.floor(xy * view['raster_scale']).astype(np.int64)
    depth = view['depth']
    rh, rw = depth.shape
    inside = (pixel[:, 0] >= 0) & (pixel[:, 0] < rw) & (pixel[:, 1] >= 0) & (pixel[:, 1] < rh)
    px, py = pixel[:, 0].clip(0, rw - 1), pixel[:, 1].clip(0, rh - 1)
    tol = tolerance if extra_tolerance is None else tolerance + extra_tolerance(xy)
    visible = inside & (np.abs(projected[:, 2] - depth[py, px]) <= tol)
    w = np.where(visible, view['weights'][py, px], 0.).astype(np.float32)
    rgb = np.zeros((len(points), 3), dtype=np.float32)
    xy_colour = xy if warp is None else warp(xy)
    active = visible if sample_all else w > 0
    if sample_all and also is not None:
        active = active | also
    if active.any():
        rgb[active] = sample(view['image'][..., :3], xy_colour[active, 0], xy_colour[active, 1])
    claim = np.where(visible, view['claim'][py, px], 0.).astype(np.float32)
    facing = np.where(visible, view['facing'][py, px], 0.).astype(np.float32)
    protection = hair_sample_weight(view, xy, xy_colour, rgb)
    w *= protection
    claim *= protection
    if full:
        return w, rgb, claim, facing, visible, xy_colour
    return w, rgb, claim, facing


def widened_visible(points, view, tolerance, extra_tolerance):
    """Number of points that are visible only thanks to the widened tolerance."""
    projected = view_coords(points, view['direction'], up=UP)
    xy = projected[:, :2] * view['scale'] + view['offset']
    pixel = np.floor(xy * view['raster_scale']).astype(np.int64)
    depth = view['depth']
    rh, rw = depth.shape
    inside = (pixel[:, 0] >= 0) & (pixel[:, 0] < rw) & (pixel[:, 1] >= 0) & (pixel[:, 1] < rh)
    gap = np.abs(projected[:, 2] - depth[pixel[:, 1].clip(0, rh - 1), pixel[:, 0].clip(0, rw - 1)])
    return int((inside & (gap <= tolerance + extra_tolerance(xy)) & ~(gap <= tolerance)).sum())


def head_parts(image, alpha, native=False):
    """Reuse the installed local face-parts parser on a bounded head/neck crop."""
    import importlib.util
    import sys
    from pathlib import Path
    studio = Path(__file__).resolve().parent.parent / 'ComfyUI-CharacterStudio-HeadBodySplit' / 'studio'
    model = studio / 'runtime' / 'face-parser-v3'
    source = studio / 'comfy_nodes' / 'ComfyUI-Advisor-Face' / 'parsing.py'
    if not source.is_file() or not (model / 'model.safetensors').is_file():
        return None
    box = head_box(alpha)
    if box is None:
        return None
    key = 'character_studio_existing_parts_parser'
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[key] = module
    x0, y0, side = box
    rgb = np.uint8(np.clip(image[..., :3], 0, 1) * 255. + .5)
    crop = Image.fromarray(rgb[y0:y0 + side, x0:x0 + side]).resize((512, 512), Image.Resampling.LANCZOS)
    probs, names = sys.modules[key].probabilities(crop, str(model))
    keys = ('skin', 'nose', 'eye_g', 'l_eye', 'r_eye', 'l_brow', 'r_brow', 'l_ear', 'r_ear',
            'mouth', 'u_lip', 'l_lip', 'ear_r', 'neck', 'neck_l')
    skin = probs[[names[name] for name in keys if name in names]].sum(0)
    face_keys = ('skin', 'nose', 'eye_g', 'l_eye', 'r_eye', 'l_brow', 'r_brow', 'mouth', 'u_lip', 'l_lip')
    face_part = probs[[names[name] for name in face_keys if name in names]].sum(0).astype(np.float32)
    neck_part = probs[names['neck']].astype(np.float32)
    portrait_used = False
    portrait_skin = None
    portrait_protected = None
    portrait_path = studio / 'runtime' / 'portrait-parser'
    if native and (portrait_path / 'model.safetensors').is_file():
        portrait, body_names = sys.modules[key].probabilities(crop, str(portrait_path))
        portrait_skin = portrait[body_names['face']].astype(np.float32)
        protected_names = ('hat', 'upper-clothes', 'dress', 'scarf', 'bag', 'left-arm', 'right-arm', 'left-leg', 'right-leg', 'skirt', 'pants', 'belt', 'left-shoe', 'right-shoe')
        portrait_protected = portrait[[body_names[name] for name in protected_names if name in body_names]].sum(0).astype(np.float32)
        portrait_used = True
    if native:
        connected = ndimage.binary_fill_holes(ndimage.binary_closing(skin > .5, iterations=2))
        skin = np.maximum(skin, connected.astype(np.float32))
    ear = probs[[names[name] for name in ('l_ear', 'r_ear') if name in names]].sum(0)
    if not native:
        interior = ndimage.distance_transform_edt(skin > .6)
        skin *= np.clip(interior / 1.5, 0., 1.)
    hair = probs[names['hair']].astype(np.float32)
    trusted_hair = ndimage.binary_erosion(hair > .65, iterations=1)
    hair_distance, hair_nearest = (None, None)
    if trusted_hair.any():
        if native:
            hair_distance = ndimage.distance_transform_edt(~trusted_hair)
        else:
            hair_distance, hair_nearest = ndimage.distance_transform_edt(~trusted_hair, return_indices=True)
    feature_names = ('nose', 'eye_g', 'l_eye', 'r_eye', 'l_brow', 'r_brow', 'mouth', 'u_lip', 'l_lip')
    protected_features = probs[[names[name] for name in feature_names if name in names]].sum(0).astype(np.float32)
    return {'portrait_protected': portrait_protected, 'protected_features': protected_features, 'hair_distance': hair_distance, 'hair_nearest': hair_nearest, 'skin': skin.astype(np.float32), 'face': face_part, 'neck': neck_part, 'ear': ear.astype(np.float32), 'hair': probs[names['hair']].astype(np.float32), 'box': np.array([x0, y0], np.float32), 'side': side, 'image_shape': np.array(image.shape[1::-1]), 'portrait_used': portrait_used, 'portrait_skin': portrait_skin, 'preview': np.asarray(crop, dtype=np.uint8)}


def body_skin_parts(image, alpha, native=False):
    import sys
    from pathlib import Path
    key = 'character_studio_existing_parts_parser'
    model = Path(__file__).resolve().parent.parent / 'ComfyUI-CharacterStudio-HeadBodySplit' / 'studio' / 'runtime' / 'portrait-parser'
    if key not in sys.modules or not (model / 'model.safetensors').is_file():
        return None
    rgb = Image.fromarray(np.uint8(np.clip(image[..., :3], 0, 1) * 255. + .5)).resize((512, 512), Image.Resampling.LANCZOS)
    probs, names = sys.modules[key].probabilities(rgb, str(model))
    allowed = [names[name] for name in ('left-arm', 'right-arm', 'left-leg', 'right-leg') if name in names]
    if not allowed:
        return None
    skin = probs[allowed].sum(0).astype(np.float32)
    if native:
        skin = np.maximum(skin, ndimage.binary_fill_holes(ndimage.binary_closing(skin > .55, iterations=2)))
    clothing = [names[name] for name in ('hat', 'upper-clothes', 'dress', 'scarf', 'bag', 'skirt', 'pants', 'belt', 'left-shoe', 'right-shoe') if name in names]
    blocked = probs[clothing].sum(0) > .8 if clothing else np.zeros(skin.shape, bool)
    foreground = np.asarray(Image.fromarray(alpha.astype(np.float32)).resize((512, 512), Image.Resampling.BILINEAR))
    return {'skin': skin * foreground * ~blocked, 'protected': blocked.astype(np.float32) * foreground, 'shape': np.array(image.shape[1::-1], np.float32)}


def body_skin_at(parts, xy, part='skin'):
    if parts is None:
        return np.zeros(len(xy), np.float32)
    local = xy * (512. / parts['shape'])
    return sample_grid(parts[part], local[:, 0], local[:, 1])


def ear_regions(parts):
    mask = ndimage.binary_closing(parts['ear'] > .15, iterations=2)
    labels, count = ndimage.label(mask)
    groups = []
    for label in range(1, count + 1):
        y, x = np.where(labels == label)
        if len(x) >= 20:
            groups.append(np.stack([x, y], axis=1))
    # Upper/lower helix fragments belong to one ear; left/right ears do not overlap in X.
    merged = True
    while merged:
        merged = False
        for i in range(len(groups)):
            lo, hi = groups[i].min(0), groups[i].max(0) + 1
            for j in range(i + 1, len(groups)):
                other_lo, other_hi = groups[j].min(0), groups[j].max(0) + 1
                width = max(hi[0] - lo[0], other_hi[0] - other_lo[0])
                x_overlap = min(hi[0], other_hi[0]) - max(lo[0], other_lo[0])
                y_gap = max(0, max(lo[1], other_lo[1]) - min(hi[1], other_hi[1]))
                if x_overlap >= -.2 * width and y_gap <= width:
                    groups[i] = np.concatenate([groups[i], groups.pop(j)])
                    merged = True
                    break
            if merged:
                break
    regions = []
    for points in groups:
        lo, hi = points.min(0), points.max(0) + 1
        selected = np.zeros((512, 512), bool)
        selected[points[:, 1], points[:, 0]] = True
        envelope = selected
        if np.linalg.matrix_rank(points - points.mean(axis=0)) == 2:
            envelope = polygon_mask(points[ConvexHull(points).vertices], (512, 512))
        envelope = np.clip(ndimage.distance_transform_edt(envelope) / 1.5, 0., 1.).astype(np.float32)
        regions.append({'centre': (lo + hi) * .5, 'size': hi - lo, 'envelope': envelope,
                        'mask': smoothstep((parts['ear'] - .1) / .25) * selected})
    return sorted(regions, key=lambda region: int((region['mask'] > .1).sum()), reverse=True)[:2]


def align_ears(native, reference, allow_skin_fallback=True):
    if native is None or reference is None:
        return []
    targets = ear_regions(reference)
    ratio = native['image_shape'] / reference['image_shape']
    for target in targets:
        pixel = reference['box'] + target['centre'] * (reference['side'] / 512.)
        target['native_centre'] = (pixel * ratio - native['box']) * (512. / native['side'])
    sources = ear_regions(native)
    if not sources and allow_skin_fallback:
        # Fragmented TRELLIS ear colour may be labelled skin rather than ear.
        # Search only near an actual reference ear, then fill the local skin component.
        yy, xx = np.mgrid[:512, :512]
        ear_skin = native['skin'] if native.get('portrait_skin') is None else np.maximum(native['skin'], native['portrait_skin'])
        for target in targets:
            centre = target['native_centre']
            extent = target['size'] * (reference['side'] / native['side']) * ratio
            window = (np.abs(xx - centre[0]) <= extent[0] * .85) & (np.abs(yy - centre[1]) <= extent[1] * .85)
            labels, count = ndimage.label(ndimage.binary_closing((ear_skin > .4) & window, iterations=2))
            candidates = []
            for label in range(1, count + 1):
                y, x = np.where(labels == label)
                if len(x) >= 30:
                    candidates.append(np.stack([x, y], axis=1))
            if not candidates:
                continue
            points = min(candidates, key=lambda points: np.linalg.norm((points.mean(axis=0) - centre) / np.maximum(extent, 1.)))
            if np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
                continue
            hull = points[ConvexHull(points).vertices]
            inside = polygon_mask(hull, (512, 512))
            mask = np.clip(ndimage.distance_transform_edt(inside) / 2., 0., 1.).astype(np.float32)
            lo, hi = points.min(axis=0), points.max(axis=0) + 1
            sources.append({'centre': (lo + hi) * .5, 'size': hi - lo, 'mask': mask,
                            'method': 'local native skin component near reference ear'})
    maps = []
    for region in sources:
        if not targets:
            break
        target = min(targets, key=lambda item: np.linalg.norm(item['native_centre'] - region['centre']))
        scale = target['size'] / np.maximum(region['size'], 1.)
        if np.linalg.norm(target['native_centre'] - region['centre']) > 100 or (scale < .5).any() or (scale > 2.).any():
            continue
        maps.append({'source': region, 'target': target['centre'], 'scale': scale, 'reference_mask': target['envelope']})
        native['skin'] = np.maximum(native['skin'], region['mask'])
        targets = [item for item in targets if item is not target]
    return maps


def ear_colour_coords(xy, colour_xy, view):
    native, reference = view['native_parts'], view['reference_parts']
    local = (xy * view['raster_scale'] - native['box']) * (512. / native['side'])
    for mapping in view['ear_warps']:
        source = mapping['source']
        weight = sample_grid(source['mask'], local[:, 0], local[:, 1])
        inside = (local[:, 0] >= 0) & (local[:, 0] < 512) & (local[:, 1] >= 0) & (local[:, 1] < 512)
        weight *= inside
        target = (local - source['centre']) * mapping['scale'] + mapping['target']
        target = reference['box'] + target * (reference['side'] / 512.)
        colour_xy += weight[:, None] * (target - colour_xy)
    return colour_xy


def parts_at(parts, xy, field='skin'):
    local = (xy - parts['box']) * (512. / parts['side'])
    inside = (local[:, 0] >= 0) & (local[:, 0] < 512) & (local[:, 1] >= 0) & (local[:, 1] < 512)
    return sample_grid(parts[field], local[:, 0], local[:, 1]) * inside


def ear_strength(view, xy):
    result = np.zeros(len(xy), np.float32)
    if not view.get('ear_warps'):
        return result
    parts = view['native_parts']
    local = (xy * view['raster_scale'] - parts['box']) * (512. / parts['side'])
    inside = (local[:, 0] >= 0) & (local[:, 0] < 512) & (local[:, 1] >= 0) & (local[:, 1] < 512)
    for mapping in view['ear_warps']:
        result = np.maximum(result, sample_grid(mapping['source']['mask'], local[:, 0], local[:, 1]) * inside)
    return result


def alignment_comparison(views):
    rows = []
    for name in ('front', 'left', 'right'):
        view = views.get(name, {})
        native, reference = view.get('native_parts'), view.get('reference_parts')
        if native is None or reference is None:
            continue
        image = native['preview'].copy()
        for mapping in view.get('ear_warps', []):
            mask = mapping['source']['mask'] > .1
            edge = mask & ~ndimage.binary_erosion(mask)
            image[edge] = [0, 220, 255]
        left = Image.fromarray(image)
        right = Image.fromarray(reference['preview'])
        draw = ImageDraw.Draw(right)
        for mapping in view.get('ear_warps', []):
            centre = mapping['target']
            radius = mapping['source']['size'] * mapping['scale'] * .5
            draw.rectangle([tuple(centre - radius), tuple(centre + radius)], outline=(255, 200, 60), width=2)
        row = Image.new('RGB', (1024, 540), (25, 25, 25))
        row.paste(left, (0, 28)); row.paste(right, (512, 28))
        draw = ImageDraw.Draw(row)
        draw.text((8, 8), name + ' / native (cyan: registered region)', fill='white')
        draw.text((520, 8), 'reference (gold: matched ear region)', fill='white')
        rows.append(np.asarray(row, np.float32) / 255.)
    return np.concatenate(rows, axis=0) if rows else None


def head_surface(verts, faces, view):
    parts = view['native_parts']
    size = 1024
    factor = size / parts['side']
    coords = view_coords(verts, view['direction'], up=UP)
    xy = ((coords[:, :2] * view['scale'] + view['offset']) * view['raster_scale'] - parts['box']) * factor
    corners = xy[faces]
    selected = np.flatnonzero((corners.max(axis=1) >= 0).all(axis=1) & (corners.min(axis=1) < size).all(axis=1))
    del corners
    ids, _, depth = rasterise(xy, coords[:, 2], faces[selected], size, size)
    hit = ids >= 0
    ids[hit] = selected[ids[hit]]
    return {'ids': ids, 'depth': depth, 'box': parts['box'], 'factor': factor}


def skin_surface_guard(native, region, reference_skin, protected):
    return skin_like(native) & (region > .9) & (reference_skin > .8) & ~protected


def cleanup_skin_atlas(texture, skin_weight, hair, protected, covered, reference_colour, strength=1., surface_points=None):
    result = texture.copy()
    stats = {'skin_smoothed_texels': 0, 'skin_repaired_texels': 0, 'hair_island_repaired_texels': 0,
             'protected_feature_texels': int((protected & covered).sum()), 'protected_feature_texels_changed': 0}
    if strength <= 0:
        return result, stats
    selected = (skin_weight > .5) & covered & ~hair & ~protected
    colour = texture[selected, :3]
    donor = reference_colour[selected]
    luminance = np.array([.2126, .7152, .0722], np.float32)
    dark = (donor - colour) @ luminance
    difference = np.linalg.norm(donor - colour, axis=1)
    threshold = np.maximum(.035, .12 * (donor @ luminance))
    repair = smoothstep((dark - threshold) / .08) * smoothstep((difference - .10) / .12)
    repair *= np.clip(strength, 0., 1.)
    result[selected, :3] = colour * (1. - repair[:, None]) + donor * repair[:, None]
    stats['skin_repaired_texels'] = int((repair > .01).sum())
    labels, count = ndimage.label(covered, structure=np.ones((3, 3), bool))
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    known = (skin_weight > .5) & covered & ~hair & ~protected
    if known.any():
        palette = np.median(result[known, :3], axis=0)
        ratio = result[..., :3] / np.maximum(result[..., :3].sum(axis=-1, keepdims=True), 1e-8)
        palette_ratio = palette / max(float(palette.sum()), 1e-8)
        context_skin = (np.linalg.norm(ratio - palette_ratio, axis=-1) < .07) & ((result[..., :3] @ luminance) > .65 * float(palette @ luminance))
        known |= context_skin & covered & ~hair & ~protected
    source_ids = np.flatnonzero(known)
    source_rgb = result.reshape(-1, result.shape[-1])[source_ids, :3].copy()
    source_tree = cKDTree(surface_points(source_ids)) if surface_points is not None and len(source_ids) else None
    skin_counts = np.bincount(labels[known], minlength=count + 1)
    hair_counts = np.bincount(labels[hair], minlength=count + 1)
    charts = (skin_counts >= 8) & (skin_counts >= .35 * sizes) & (hair_counts < .15 * sizes)
    charts[0] = False
    chart_repairs = 0
    for label, box in enumerate(ndimage.find_objects(labels), 1):
        if not charts[label] or box is None:
            continue
        chart = labels[box] == label
        rgb = result[box][..., :3]
        donors = known[box] & chart
        palette = np.median(rgb[donors], axis=0)
        light = rgb @ luminance
        donors &= light >= .65 * float(palette @ luminance)
        reference_match = (skin_weight[box] > .5) & (np.linalg.norm(rgb - reference_colour[box], axis=-1) < .08)
        targets = chart & ~protected[box] & ~reference_match & (light < .9 * float(palette @ luminance))
        if not targets.any() or not donors.any():
            continue
        source_yx = np.column_stack(np.where(donors))
        target_yx = np.column_stack(np.where(targets))
        if source_tree is None:
            distance, nearest = cKDTree(source_yx).query(target_yx, k=min(16, len(source_yx)))
            colours = rgb[donors]
        else:
            target_ids = (target_yx[:, 0] + box[0].start) * texture.shape[1] + target_yx[:, 1] + box[1].start
            distance, nearest = source_tree.query(surface_points(target_ids), k=min(32, len(source_ids)))
            colours = source_rgb
        if nearest.ndim == 1:
            distance, nearest = distance[:, None], nearest[:, None]
        weight = 1. / np.maximum(distance, 1e-8) ** 2
        donor_rgb = colours[nearest]
        replacement = (donor_rgb * weight[..., None]).sum(axis=1) / weight.sum(axis=1, keepdims=True)
        delta = (replacement - rgb[targets]) @ luminance
        palette_light = max(float(palette @ luminance), 1e-8)
        fade = smoothstep((.85 * palette_light - light[targets]) / (.3 * palette_light))
        blend = fade * smoothstep((delta - .02) / .10) * np.clip(strength, 0., 1.)
        rgb[targets] = rgb[targets] * (1. - blend[:, None]) + replacement * blend[:, None]
        chart_repairs += int((blend > .01).sum())
    stats['skin_chart_repaired_texels'] = chart_repairs
    stats['protected_feature_texels_changed'] = int(np.any(result[protected, :3] != texture[protected, :3], axis=1).sum())
    return result, stats


def paint_uv(verts, faces, uvs, image, alpha, base_color, direction, scale, offset,
             raster_scale, depth, strength, feather_pixels, tolerance, views=None, face=None):
    from comfy_extras.nodes_mesh_postprocess import _normalize_uvs_to_unit
    height, width = base_color.shape[:2]
    uvs = _normalize_uvs_to_unit(uvs)
    ids, bary, _ = rasterise(uvs * [width, height], np.zeros(len(verts), np.float32),
                             faces, width, height)
    covered = ids >= 0
    result = base_color.copy()
    distance = ndimage.distance_transform_edt(np.pad(alpha > .5, 1))[1:-1, 1:-1]
    feather = alpha * np.clip((distance - .5) / max(feather_pixels, 1.), 0., 1.)
    normals = vertex_normals(verts, faces) if face is None else None
    canonical_faces = None
    if face is not None:
        _, canonical = np.unique(verts, axis=0, return_inverse=True)
        canonical_faces = canonical[faces]
    skin_atlas = np.zeros(covered.shape, np.float32) if face is not None else None
    skin_reference = np.zeros((*covered.shape, 3), np.float32) if face is not None else None
    hair_atlas = np.zeros(covered.shape, bool) if face is not None else None
    protected_atlas = np.zeros(covered.shape, bool) if face is not None else None
    head_buffers = {} if face is None else {name: head_surface(verts, faces, view) for name, view in views.items() if view.get('native_parts') is not None}
    ear_texels, ear_full, ear_blend = 0, 0, 0.
    hair_texels = 0
    skin_guard_texels = 0
    indices = np.flatnonzero(covered)
    changed = 0
    rh, rw = depth.shape
    for start in range(0, len(indices), 262144):
        comfy.model_management.throw_exception_if_processing_interrupted()
        sel = indices[start:start + 262144]
        face_ids = ids.ravel()[sel]
        tri = faces[face_ids]
        weights = bary.reshape(-1, 3)[sel]
        points = (verts[tri] * weights[..., None]).sum(axis=1)
        if normals is not None:
            normal = (normals[tri] * weights[..., None]).sum(axis=1)
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
        if face is not None:
            colour_sum = np.zeros((len(points), 3), np.float32)
            weight_sum = np.zeros(len(points), np.float32)
            keep = np.ones(len(points), np.float32)
            native = base_color.reshape(-1, base_color.shape[-1])[sel, :3]
            front_cover = np.zeros(len(points), np.float32)
            ear_any = np.zeros(len(points), bool)
            hair_any = np.zeros(len(points), bool)
            skin_any = np.zeros(len(points), np.float32)
            skin_guard_any = np.zeros(len(points), bool)
            skin_colour_sum = np.zeros((len(points), 3), np.float32)
            skin_weight_sum = np.zeros(len(points), np.float32)
            protected_any = np.zeros(len(points), bool)
            hair_colour_sum = np.zeros((len(points), 3), np.float32)
            hair_weight_sum = np.zeros(len(points), np.float32)
            hair_keep = np.ones(len(points), np.float32)
            for name in ('front', 'left', 'right', 'back'):
                view = views.get(name)
                if view is None:
                    continue
                projected = view_coords(points, view['direction'], up=UP)
                xy = projected[:, :2] * view['scale'] + view['offset']
                pixel = np.floor(xy * view['raster_scale']).astype(np.int64)
                vh, vw = view['depth'].shape
                inside = (pixel[:, 0] >= 0) & (pixel[:, 0] < vw) & (pixel[:, 1] >= 0) & (pixel[:, 1] < vh)
                px, py = pixel[:, 0].clip(0, vw - 1), pixel[:, 1].clip(0, vh - 1)
                body_visible = inside & (np.abs(projected[:, 2] - view['depth'][py, px]) <= tolerance)
                body_nearest = view['surface_ids'][py, px].clip(0)
                body_vertices = canonical_faces[body_nearest]
                body_visible &= (canonical_faces[face_ids, :, None] == body_vertices[:, None, :]).any(axis=(1, 2))
                surface = head_buffers.get(name)
                if surface is None:
                    visible = inside & (np.abs(projected[:, 2] - view['depth'][py, px]) <= tolerance)
                    nearest = view['surface_ids'][py, px].clip(0)
                else:
                    head_xy = (xy * view['raster_scale'] - surface['box']) * surface['factor']
                    head_pixel = np.floor(head_xy).astype(np.int64)
                    hh, hw = surface['depth'].shape
                    head_inside = (head_pixel[:, 0] >= 0) & (head_pixel[:, 0] < hw) & (head_pixel[:, 1] >= 0) & (head_pixel[:, 1] < hh)
                    hx, hy = head_pixel[:, 0].clip(0, hw - 1), head_pixel[:, 1].clip(0, hh - 1)
                    visible = head_inside & (np.abs(projected[:, 2] - surface['depth'][hy, hx]) <= tolerance)
                    nearest = surface['ids'][hy, hx].clip(0)
                current_vertices, visible_vertices = canonical_faces[face_ids], canonical_faces[nearest]
                shared = (current_vertices[:, :, None] == visible_vertices[:, None, :]).any(axis=(1, 2))
                visible &= shared
                coincident = visible & (face_ids != nearest) & (np.sort(current_vertices, axis=1) == np.sort(visible_vertices, axis=1)).all(axis=1)
                if coincident.any():
                    idx = np.flatnonzero(coincident)
                    current, other = verts[tri[idx]], verts[faces[nearest[idx]]]
                    n0 = np.cross(current[:, 1] - current[:, 0], current[:, 2] - current[:, 0])
                    n1 = np.cross(other[:, 1] - other[:, 0], other[:, 2] - other[:, 0])
                    visible[idx[(n0 * n1).sum(axis=1) <= 0]] = False
                body_native = body_skin_at(view.get('native_body_skin'), xy * view['raster_scale'])
                body_reference = body_skin_at(view.get('reference_body_skin'), xy)
                protected_any |= body_visible & (body_skin_at(view.get('native_body_skin'), xy * view['raster_scale'], 'protected') > .5)
                body_weight = smoothstep((np.minimum(body_native, body_reference) - .5) / .3) * body_visible
                body_support = body_weight * (view['facing'][py, px] > .1)
                body_active = body_support > .5
                if body_active.any():
                    guide_weight = body_support[body_active] * np.maximum(view['facing'][py[body_active], px[body_active]], .02) ** 4
                    skin_colour_sum[body_active] += sample(view['image'][..., :3], xy[body_active, 0], xy[body_active, 1]) * guide_weight[:, None]
                    skin_weight_sum[body_active] += guide_weight
                    skin_any = np.maximum(skin_any, body_support)
                if name == 'back':
                    continue
                parts = view.get('native_parts')
                reference = view.get('reference_parts')
                if parts is None:
                    region = face['mask'] if name == 'front' else view.get('face_mask')
                    weight = np.zeros(len(points), np.float32) if region is None else sample_grid(region, xy[:, 0], xy[:, 1])
                else:
                    weight = smoothstep((parts_at(parts, xy * view['raster_scale']) - .2) / .5)
                ear = ear_strength(view, xy)
                hair_region = np.zeros(len(points), np.float32) if parts is None or 'hair' not in parts else smoothstep((parts_at(parts, xy * view['raster_scale'], 'hair') - .35) / .3) * (1. - ear)
                hair_region = np.maximum(hair_region, hair_boundary_weight(view, xy) * (1. - ear))
                if parts is not None and parts.get('portrait_protected') is not None:
                    hair_region *= 1. - smoothstep((parts_at(parts, xy * view['raster_scale'], 'portrait_protected') - .5) / .3)
                if parts is not None:
                    native_xy = xy * view['raster_scale']
                    sensitive = np.zeros(len(points), np.float32) if 'protected_features' not in parts else parts_at(parts, native_xy, 'protected_features')
                    neck = np.zeros(len(points), np.float32) if 'neck' not in parts else parts_at(parts, native_xy, 'neck')
                    clothes = np.zeros(len(points), np.float32) if parts.get('portrait_protected') is None else parts_at(parts, native_xy, 'portrait_protected')
                    feature_mask = face.get('skin_features') if name == 'front' else view.get('skin_features')
                    protected_any |= visible & (((sensitive > .7) if feature_mask is None else False) | (clothes > .5))
                    if 'face' in parts:
                        skin_any = np.maximum(skin_any, smoothstep((np.maximum(parts_at(parts, native_xy, 'face'), neck) - .2) / .5) * visible * (1. - hair_region))
                if name == 'front':
                    if parts is not None:
                        face_region = sample_grid(face['mask'], xy[:, 0], xy[:, 1])
                        neck_region = parts_at(parts, xy * view['raster_scale'], 'neck')
                        weight *= np.maximum(np.maximum(face_region, neck_region), ear)
                else:
                    profile_region = view.get('face_mask')
                    profile = np.zeros(len(points), np.float32) if profile_region is None else sample_grid(profile_region, xy[:, 0], xy[:, 1])
                    if parts is not None:
                        profile *= smoothstep((parts_at(parts, xy * view['raster_scale'], 'face') - .2) / .5)
                    weight *= np.maximum(ear, profile)
                weight = np.maximum(weight, hair_region)
                # Surface ownership handles occlusion; winding cannot leave visible folds unpainted.
                region_weight = weight.copy()
                facing = view['facing'][py, px]
                weight *= visible * (facing > .02)
                if name == 'front':
                    front_feature = sample_grid(face['features'], xy[:, 0], xy[:, 1]) if face.get('features') is not None else np.zeros(len(points), np.float32)
                    weight = np.maximum(weight, front_feature * region_weight * visible * (facing > 0))
                    front_cover = smoothstep((facing - .15) / .35) * visible * weight
                else:
                    weight *= 1. - front_cover
                warp = face['warp'] if name == 'front' else view.get('warp')
                active_view = weight > 0
                if not active_view.any():
                    continue
                colour_xy = xy[active_view].copy() if warp is None else warp(xy[active_view])
                skin_xy = colour_xy.copy()
                hair_fraction = hair_region[active_view, None]
                colour_xy = colour_xy * (1. - hair_fraction) + xy[active_view] * hair_fraction
                skin_surface = np.zeros(len(points), bool)
                if parts is not None and reference is not None:
                    region = face['mask'] if name == 'front' else view.get('face_mask')
                    face_region = np.zeros(len(points), np.float32) if region is None else sample_grid(region, xy[:, 0], xy[:, 1])
                    native_neck = parts_at(parts, xy * view['raster_scale'], 'neck')
                    reference_skin = np.maximum(face_region[active_view] * parts_at(reference, skin_xy, 'face'),
                                                native_neck[active_view] * parts_at(reference, skin_xy, 'neck'))
                    feature_mask = face.get('skin_features') if name == 'front' else view.get('skin_features')
                    guarded = protected_any.copy()
                    if feature_mask is not None:
                        guarded |= sample_grid(feature_mask, xy[:, 0], xy[:, 1]) > .5
                    skin_surface[active_view] = skin_surface_guard(native[active_view],
                        np.maximum(face_region, native_neck)[active_view], reference_skin, guarded[active_view])
                    hair_region[skin_surface] = 0.
                    skin_any = np.maximum(skin_any, skin_surface * visible)
                    skin_guard_any |= skin_surface & visible
                if parts is not None and view.get('reference_parts') is not None and 'face' in view['reference_parts']:
                    colour_xy = hair_colour_coords(view, xy[active_view], colour_xy, hair_region[active_view])
                colour_xy[skin_surface[active_view]] = skin_xy[skin_surface[active_view]]
                if view.get('ear_warps'):
                    colour_xy = ear_colour_coords(xy[active_view], colour_xy, view)
                weight[active_view] *= sample_grid(view['alpha'], colour_xy[:, 0], colour_xy[:, 1]) * strength
                rgb = np.zeros((len(points), 3), np.float32)
                rgb[active_view] = sample(view['image'][..., :3], colour_xy[:, 0], colour_xy[:, 1])
                hair_match = np.zeros(len(points), np.float32)
                if parts is not None and view.get('reference_parts') is not None:
                    reference = view['reference_parts']
                    reference_skin = parts_at(reference, colour_xy)
                    reference_ok = smoothstep((reference_skin - .25) / .5)
                    if name != 'front':
                        reference_ok *= smoothstep((parts_at(reference, colour_xy, 'face') - .2) / .5)
                    native_xy = xy[active_view] * view['raster_scale']
                    if 'face' in parts and 'neck' in reference:
                        reference_ok *= 1. - parts_at(parts, native_xy, 'face') * parts_at(reference, colour_xy, 'neck')
                        reference_ok *= 1. - parts_at(parts, native_xy, 'neck') * parts_at(reference, colour_xy, 'face')
                    if 'ear' in reference and 'face' in parts and 'neck' in parts:
                        reference_ok *= 1. - np.maximum(parts_at(parts, native_xy, 'face'), parts_at(parts, native_xy, 'neck')) * parts_at(reference, colour_xy, 'ear')
                    native_local = (native_xy - parts['box']) * (512. / parts['side'])
                    reference_local = (colour_xy - reference['box']) * (512. / reference['side'])
                    for mapping in view.get('ear_warps', []):
                        source_ear = sample_grid(mapping['source']['mask'], native_local[:, 0], native_local[:, 1])
                        reference_ear = sample_grid(mapping['reference_mask'], reference_local[:, 0], reference_local[:, 1])
                        reference_ok = np.maximum(reference_ok, source_ear * reference_ear)
                    if 'hair' in reference:
                        hair_match[active_view] = hair_region[active_view] * smoothstep((parts_at(reference, colour_xy, 'hair') - .35) / .3)
                    reference_ok *= 1. - hair_region[active_view]
                    reference_ok = np.maximum(reference_ok, hair_match[active_view])
                    weight[active_view] *= reference_ok
                if parts is not None and 'hair' in parts:
                    hair = parts_at(parts, xy * view['raster_scale'], 'hair') * ~skin_surface
                    ear_any |= (ear > .5) & visible
                    weight *= np.maximum(1. - smoothstep((hair - .35) / .3) * (1. - ear), hair_match)
                    hair_any |= (hair_match > .5) & visible
                if parts is not None and reference is not None:
                    native_xy = xy[active_view] * view['raster_scale']
                    donor_face = parts_at(reference, colour_xy, 'face')
                    donor_neck = parts_at(reference, colour_xy, 'neck')
                    matched_skin = np.maximum(parts_at(parts, native_xy, 'face') * donor_face,
                                              parts_at(parts, native_xy, 'neck') * donor_neck)
                    guide_weight = np.zeros(len(points), np.float32)
                    matched_skin = np.maximum(matched_skin, skin_surface[active_view] * donor_face)
                    matched_ear = np.clip(2. * ear[active_view] * parts_at(reference, colour_xy, 'ear'), 0., 1.)
                    matched_skin = np.maximum(matched_skin, matched_ear)
                    skin_any[active_view] = np.maximum(skin_any[active_view], matched_ear)
                    guide_weight[active_view] = smoothstep((matched_skin - .4) / .4)
                    guide_weight *= visible * np.maximum(facing, .02) ** 4 * (1. - hair_region)
                    skin_colour_sum += rgb * guide_weight[:, None]
                    skin_weight_sum += guide_weight
                features = face.get('features') if name == 'front' else view.get('features')
                feature = np.zeros(len(points), np.float32) if features is None else sample_grid(features, xy[:, 0], xy[:, 1])
                skin_features = face.get('skin_features') if name == 'front' else view.get('skin_features')
                if skin_features is not None:
                    protected_any |= visible & (sample_grid(skin_features, xy[:, 0], xy[:, 1]) > .5)
                native_hair = (native.max(axis=1) < .4) & ~skin_like(native)
                crossed = (skin_like(native) & (rgb.max(axis=1) < .42)) | (native_hair & skin_like(rgb))
                if parts is None:
                    weight[crossed & (feature < .5)] = 0.
                if parts is not None:
                    feature_guard = np.zeros(len(points), bool) if skin_features is None else sample_grid(skin_features, xy[:, 0], xy[:, 1]) > .5
                    below_brow = np.ones(len(points), bool) if view.get('brow_y') is None else xy[:, 1] >= view['brow_y']
                    skin_crossing = skin_like(native) & (rgb.max(axis=1) < .42) & ~feature_guard & below_brow
                    weight[skin_crossing] = 0.
                if name == 'front':
                    front_region = sample_grid(face['mask'], xy[:, 0], xy[:, 1])
                    front_cover = np.maximum(smoothstep((facing - .15) / .35) * front_region, front_feature) * visible * weight * (1. - ear) * (1. - hair_region)
                colour_weight = weight * np.maximum(facing, .02) ** 4
                colour_sum += rgb * colour_weight[:, None]
                weight_sum += colour_weight
                hair_colour_sum += rgb * (colour_weight * hair_match)[:, None]
                hair_weight_sum += colour_weight * hair_match
                hair_keep *= 1. - weight * hair_match
                keep *= 1. - weight
            blend = 1. - keep
            rgb = np.divide(colour_sum, weight_sum[:, None], out=np.zeros_like(colour_sum), where=weight_sum[:, None] > 0)
            confirmed_hair = hair_any & ~ear_any & ~skin_guard_any & (hair_weight_sum > 0)
            rgb[confirmed_hair] = hair_colour_sum[confirmed_hair] / hair_weight_sum[confirmed_hair, None]
            blend[confirmed_hair] = 1. - hair_keep[confirmed_hair]
            hair_texels += int((confirmed_hair & (blend > 0)).sum())
            skin_guard_texels += int(skin_guard_any.sum())
            skin_atlas.ravel()[sel] = skin_any * ~confirmed_hair * (skin_weight_sum > .01)
            skin_reference.reshape(-1, 3)[sel] = np.divide(skin_colour_sum, skin_weight_sum[:, None], out=np.zeros_like(skin_colour_sum), where=skin_weight_sum[:, None] > 0)
            hair_atlas.ravel()[sel] = confirmed_hair & (blend > 0)
            protected_atlas.ravel()[sel] = protected_any
            ear_texels += int(ear_any.sum())
            ear_full += int((ear_any & (blend > .95)).sum())
            ear_blend += float(blend[ear_any].sum())
        else:
            projected = view_coords(points, direction, up=UP)
            xy = projected[:, :2] * scale + offset
            pixel = np.floor(xy * raster_scale).astype(np.int64)
            inside = (pixel[:, 0] >= 0) & (pixel[:, 0] < rw) & (pixel[:, 1] >= 0) & (pixel[:, 1] < rh)
            px, py = pixel[:, 0].clip(0, rw - 1), pixel[:, 1].clip(0, rh - 1)
            visible = inside & (np.abs(projected[:, 2] - depth[py, px]) <= tolerance)
            facing = np.clip(-(normal @ direction) / .35, 0., 1.)
            blend = sample_grid(feather, xy[:, 0], xy[:, 1]) * facing * visible * strength
            rgb = sample(image[..., :3], xy[:, 0], xy[:, 1])
        active = blend > 0
        target = sel[active]
        w = blend[active, None]
        result.reshape(-1, result.shape[-1])[target, :3] = base_color.reshape(-1, base_color.shape[-1])[target, :3] * (1 - w) + rgb[active] * w
        changed += int(active.sum())
    cleanup_stats = {}
    if face is not None:
        def surface_points(selected):
            tri = faces[ids.ravel()[selected]]
            weights = bary.reshape(-1, 3)[selected]
            return (verts[tri] * weights[..., None]).sum(axis=1)
        result, cleanup_stats = cleanup_skin_atlas(result, skin_atlas, hair_atlas, protected_atlas, covered, skin_reference, strength, surface_points)
    # Extend chart-edge RGB into empty atlas padding so filtered texture reads
    # do not mix the new front detail with the old bake at UV seams.
    if strength > 0:
        distance, nearest = ndimage.distance_transform_edt(~covered, return_indices=True)
        painted = np.any(result[..., :3] != base_color[..., :3], axis=-1)
        padding = (~covered) & (distance <= 4) & painted[nearest[0], nearest[1]]
        result[padding, :3] = result[nearest[0][padding], nearest[1][padding], :3]
    return result, changed, {**cleanup_stats, 'skin_surface_guard_texels': skin_guard_texels, 'painted_hair_texels': hair_texels, 'visible_ear_texels': ear_texels, 'fully_painted_ear_texels': ear_full, 'mean_ear_blend': round(ear_blend / max(ear_texels, 1), 4)}




# ---- Eye fix (Character Studio v1 socket smoothing, adapted to the front view) ----
# Crop fed to the face landmarker; the head is small in a full-body front image.
EYE_CROP = 512
# Share of a snapped vertex's offset from the front surface that is kept, tried in this order (socket walls).
_EYE_MODEL = None           # FaceLandmarkerModel, loaded once per process


def eye_model():
    """MediaPipe FaceLandmarkerModel from the ComfyUI detection folder (cached)."""
    global _EYE_MODEL
    if _EYE_MODEL is None:
        import folder_paths
        from comfy_extras.nodes_mediapipe import FaceLandmarkerModel
        path = folder_paths.get_full_path_or_raise('detection', 'mediapipe_face_fp32.safetensors')
        _EYE_MODEL = FaceLandmarkerModel(comfy.utils.load_torch_file(path, safe_load=True))
    return _EYE_MODEL


def head_box(alpha):
    """Square head crop (x0, y0, side) in front-image pixels, from the foreground alpha."""
    height, width = alpha.shape
    yy, xx = np.where(alpha > .5)
    if not len(yy):
        return None
    top, bottom = int(yy.min()), int(yy.max())
    fg_height = bottom - top + 1
    cols = xx[yy <= top + .12 * fg_height]
    if not len(cols):
        cols = xx
    centre_x = (int(cols.min()) + int(cols.max()) + 1) / 2
    side = max(1, min(int(round(.22 * fg_height)), height, width))
    x0 = int(np.clip(round(centre_x - side / 2), 0, width - side))
    y0 = int(np.clip(round(top - .02 * fg_height), 0, height - side))
    return x0, y0, side


def detect_landmarks(image, alpha):
    """MediaPipe face landmarks (478, 2) in front-image pixels, detected on a square head crop.

    Returns (landmarks, None) or (None, reason). Never raises for detection failures."""
    from PIL import Image as PILImage
    box = head_box(alpha)
    if box is None:
        return None, 'no foreground to crop the head from'
    x0, y0, side = box
    rgb = (np.clip(image[..., :3], 0, 1) * 255. + .5).astype(np.uint8)
    crop = PILImage.fromarray(rgb[y0:y0 + side, x0:x0 + side]).resize(
        (EYE_CROP, EYE_CROP), PILImage.Resampling.LANCZOS)
    crop = np.asarray(crop, dtype=np.uint8)
    model = eye_model()
    faces = []
    for variant in ('full', 'short'):
        faces = model.detect_batch([crop], num_faces=1, score_thresh=.3, variant=variant)[0]
        if faces:
            break
    if not faces:
        return None, 'no face detected (full and short detectors)'
    landmarks = np.asarray(faces[0]['landmarks_xy'], np.float64)
    if landmarks.ndim != 2 or not np.isfinite(landmarks).all():
        return None, 'face landmarks not finite'
    return landmarks * (side / EYE_CROP) + [x0, y0], None


def detect_eyes(image, alpha):
    """Left/right eye polygons in front-image pixels.

    Returns (polygons, None) or (None, reason). Never raises for detection failures."""
    from comfy_extras.nodes_mediapipe import _ordered_rings
    landmarks, reason = detect_landmarks(image, alpha)
    if landmarks is None:
        return None, reason
    x0, y0, side = head_box(alpha)
    scale = side / EYE_CROP
    model = eye_model()
    polys = []
    for region in ('left_eye', 'right_eye'):
        rings = _ordered_rings(model.connection_sets[region])
        if not rings:
            return None, f'no {region} ring in landmark topology'
        polys.append(landmarks[max(rings, key=len)])
    # The checks below measure in crop pixels, as before (front pixel - crop origin, over the crop scale).
    centres = np.array([(p.mean(axis=0) - [x0, y0]) / scale for p in polys])
    order = np.argsort(centres[:, 0])
    polys = [polys[i] for i in order]
    centres = centres[order]
    spacing = float(np.linalg.norm(centres[1] - centres[0]))
    if not 20. < spacing < 200.:
        return None, f'eye spacing {spacing:.1f}px in crop is implausible'
    if abs(float(centres[1, 1] - centres[0, 1])) > spacing * .3:
        return None, 'face is not upright enough for the eye fix'
    if np.any(centres < 50) or np.any(centres > EYE_CROP - 50):
        return None, 'eyes too close to the crop boundary'
    return polys, None


def frame_fit(coords, alpha, image_shape, alignment, scale_percent, offset_x, offset_y, projection_resolution):
    """Front-view fit shared by project_item and the eye fix: pixel = (u, v) * scale + offset."""
    height, width = image_shape[:2]
    lo, hi = coords[:, :2].min(axis=0), coords[:, :2].max(axis=0)
    if alignment == 'fit foreground' and np.any(alpha > .5):
        yy, xx = np.where(alpha > .5)
        scale = (yy.max() - yy.min() + 1) / max(hi[1] - lo[1], 1e-9)
        centre = np.array([(xx.min() + xx.max() + 1) / 2, (yy.min() + yy.max() + 1) / 2])
        mesh_centre = (lo + hi) / 2
    else:
        scale = min(width, height)
        centre = np.array([width / 2, height / 2])
        mesh_centre = np.zeros(2)
    scale *= scale_percent / 100.
    offset = centre - mesh_centre * scale + [offset_x, offset_y]
    ratio = min(1., projection_resolution / max(height, width))
    rh, rw = max(1, round(height * ratio)), max(1, round(width * ratio))
    raster_scale = np.array([rw / width, rh / height])
    return scale, offset, raster_scale, rh, rw


def smoothstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)





def sample_grid(grid, x, y):
    """Bilinear sample of a 2-D raster at continuous pixel coordinates (pixel centres at +.5)."""
    return sample(grid[..., None], x, y)[:, 0]


def raw_head_parts(image, alpha, crop_box=None):
    """Use the installed local face-parts parser on the foreground head crop."""
    import importlib.util
    import sys
    from pathlib import Path
    studio = Path(__file__).resolve().parent.parent / 'ComfyUI-CharacterStudio-HeadBodySplit' / 'studio'
    model = studio / 'runtime' / 'face-parser-v3'
    source = studio / 'comfy_nodes' / 'ComfyUI-Advisor-Face' / 'parsing.py'
    if not source.is_file() or not (model / 'model.safetensors').is_file():
        return None
    key = 'character_studio_existing_parts_parser'
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, source)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); sys.modules[key] = module
    box = head_box(alpha) if crop_box is None else crop_box
    if box is None:
        return None
    x0, y0, side = box
    crop = Image.fromarray(np.uint8(np.clip(image[y0:y0+side, x0:x0+side, :3], 0., 1.)*255+.5)).resize((512,512), Image.Resampling.LANCZOS)
    probs, names = sys.modules[key].probabilities(crop, str(model))
    return box, probs, names



def eye_hair_guard(image, alpha, protect_brows=True):
    """Protect hair, headwear and eyebrows with the installed local face-parts parser."""
    parts = raw_head_parts(image, alpha)
    if parts is None:
        return None
    (x0, y0, side), probs, names = parts
    protected = ('hair','hat','l_brow','r_brow') if protect_brows else ('hair','hat')
    ids = [names[name] for name in protected if name in names]
    hair = np.isin(probs.argmax(0), ids)
    hair = ndimage.binary_dilation(hair, iterations=2)
    distance = ndimage.distance_transform_edt(~hair)
    allowed = smoothstep(distance / 5.) * ~hair
    guard = np.ones(alpha.shape, np.float32)
    guard[y0:y0+side, x0:x0+side] = np.asarray(Image.fromarray(allowed.astype(np.float32)).resize((side,side), Image.Resampling.BILINEAR))
    return guard




def connected_face_weights(verts, faces, weights):
    """Discard disconnected non-face detections; keep adjacent facial and ear regions."""
    ids = np.flatnonzero(weights > 0)
    if not len(ids):
        return weights
    mapping = np.full(len(weights), -1, np.int32)
    mapping[ids] = np.arange(len(ids))
    positions, weld = np.unique(np.round(verts[ids], 7), axis=0, return_inverse=True)
    selected = faces[(weights[faces] > 0).sum(axis=1) >= 2]
    edges = np.concatenate([selected[:, [0,1]], selected[:, [1,2]], selected[:, [2,0]]])
    edges = edges[(weights[edges] > 0).all(axis=1)]
    edges = weld[mapping[edges]]
    graph = coo_matrix((np.ones(len(edges), np.uint8), (edges[:,0], edges[:,1])), shape=(len(positions), len(positions)))
    count, components = connected_components(graph, directed=False)
    labels = components[weld]
    score = np.bincount(labels, weights=weights[ids], minlength=count)
    seed = verts[ids[labels == int(score.argmax())]]
    lo, hi = seed.min(axis=0), seed.max(axis=0)
    width = max(float(np.ptp(seed[:, [0,2]], axis=0).max()), 1e-6)
    height = max(float(hi[1] - lo[1]), 1e-6)
    centres = np.stack([np.bincount(labels, weights=verts[ids,c] * weights[ids], minlength=count)
                        / np.maximum(score, 1e-9) for c in range(3)], axis=1)
    keep = ((centres >= lo - [width*.25, 0., width*.25])
            & (centres <= hi + [width*.25, height*.1, width*.25])).all(axis=1)
    result = weights.copy()
    result[ids[~keep[labels]]] = 0.
    return result


def face_material_weights(verts, faces, views, tolerance):
    """Visible semantic face coverage from front/profile images, excluding hair, neck and clothing."""
    weights = np.zeros(len(verts), np.float32)
    for name in ('front', 'left', 'right'):
        if name not in views:
            continue
        view = views[name]
        parts = raw_head_parts(view['image'], view['alpha'])
        if parts is None:
            continue
        (x0, y0, side), probs, names = parts
        allowed = [names[key] for key in ('skin','nose','l_eye','r_eye','l_brow','r_brow','mouth','u_lip','l_lip','l_ear','r_ear') if key in names]
        labels = probs.argmax(0)
        mask = np.isin(labels, allowed) & (probs[allowed].sum(0) > .5)
        # Feather only inward, so real hair and clothing can never enter the unlit region.
        mask = smoothstep(ndimage.distance_transform_edt(mask) / 12.) * mask
        projected = view_coords(verts, view['direction'], up=UP)
        xy = projected[:, :2] * view['scale'] + view['offset']
        local = (xy - [x0, y0]) * (512. / side)
        selected = sample_grid(mask.astype(np.float32), local[:, 0], local[:, 1])
        selected *= (local[:, 0] >= 0) & (local[:, 0] < 512) & (local[:, 1] >= 0) & (local[:, 1] < 512)
        pixel = np.floor(xy * view['raster_scale']).astype(np.int64)
        h, w = view['depth'].shape
        inside = (pixel[:, 0] >= 0) & (pixel[:, 0] < w) & (pixel[:, 1] >= 0) & (pixel[:, 1] < h)
        nearest = view['depth'][pixel[:, 1].clip(0, h-1), pixel[:, 0].clip(0, w-1)]
        visible = inside & np.isfinite(nearest) & (np.abs(projected[:, 2] - nearest) <= tolerance)
        weights = np.maximum(weights, selected * visible)
    return connected_face_weights(verts, faces, weights)





def smooth_mesh_region(verts, faces, weights, strength=.85, radius=None, max_displacement=None):
    """Gradual geometry-only Laplacian relaxation with a soft local selection.

    The radius is in model units. Protected/open boundaries stay fixed; exact
    UV position aliases share the deformation. Triangle orientation is checked per step.
    """
    original = np.asarray(verts)
    points = np.asarray(verts,np.float64)
    faces = np.asarray(faces,np.int64)
    weights = np.clip(np.asarray(weights,np.float64),0.,1.)
    active = weights>1e-5
    info={'method':'iterative local mesh relaxation','strength':float(strength),
          'changed_vertices':0,'boundary_mode':'protected and open boundaries fixed'}
    if not active.any() or strength<=0:
        return original.copy(),info
    triangles=faces[np.any(active[faces],axis=1)]
    if not len(triangles):
        return original.copy(),info
    ids=np.unique(triangles)
    remap=np.full(len(points),-1,np.int64);remap[ids]=np.arange(len(ids))
    local,weld=np.unique(points[ids],axis=0,return_inverse=True)
    local_faces=weld[remap[triangles]]
    edges=np.concatenate([local_faces[:,[0,1]],local_faces[:,[1,2]],local_faces[:,[2,0]]])
    edges=np.sort(edges,axis=1);edges=edges[edges[:,0]!=edges[:,1]]
    edges,counts=np.unique(edges,axis=0,return_counts=True)
    if not len(edges):
        return original.copy(),info
    boundary=np.zeros(len(local),bool);boundary[edges[counts==1].ravel()]=True
    soft=np.ones(len(local));np.minimum.at(soft,weld,weights[ids]);soft[soft<=1e-5]=0.;soft[boundary]=0.
    length=np.linalg.norm(local[edges[:,0]]-local[edges[:,1]],axis=1)
    typical=max(float(np.median(length)),np.finfo(float).eps)
    radius=4.*typical if radius is None else float(radius)
    row=np.r_[edges[:,0],edges[:,1]];col=np.r_[edges[:,1],edges[:,0]]
    # A real open edge follows its own curve, rather than being pinned or pulled into a hole.
    allowed=~boundary[row] | np.tile(counts==1,2)
    value=np.tile(1./np.maximum(length,.25*typical),2)
    graph=coo_matrix((value[allowed],(row[allowed],col[allowed])),shape=(len(local),len(local))).tocsr()
    degree=np.asarray(graph.sum(axis=1)).ravel()
    graph=diags(1./np.maximum(degree,np.finfo(float).eps))@graph
    steps=max(8,int(np.ceil(3.*(radius/typical)**2)))
    current=local.copy();accepted_steps=0;minimum_step=.35
    for _ in range(steps):
        laplacian=graph@current-current
        previous=current[local_faces]
        pn=np.cross(previous[:,1]-previous[:,0],previous[:,2]-previous[:,0])
        pa=np.linalg.norm(pn,axis=1)
        reliable=pa>max(float(np.ptp(local,axis=0).max())**2*1e-15,1e-25)
        step=.35*float(strength)
        for _ in range(12):
            proposal=current+step*soft[:,None]*laplacian
            tt=proposal[local_faces]
            nn=np.cross(tt[:,1]-tt[:,0],tt[:,2]-tt[:,0])
            valid=~reliable | ((np.sum(nn*pn,axis=1)>0.) & (np.linalg.norm(nn,axis=1)>.2*pa))
            if valid.all():
                break
            step*=.5
        if not valid.all():
            break
        current=proposal;accepted_steps+=1;minimum_step=min(minimum_step,step)
    info.update(accepted_steps=accepted_steps,minimum_step=minimum_step)
    delta=current-local
    if max_displacement is not None:
        maximum=float(np.linalg.norm(delta,axis=1).max(initial=0))
        delta*=min(1.,float(max_displacement)/max(maximum,1e-12))
    old_tri=points[triangles]
    normals=np.cross(old_tri[:,1]-old_tri[:,0],old_tri[:,2]-old_tri[:,0])
    area=np.linalg.norm(normals,axis=1)
    good=area>max(float(np.ptp(local,axis=0).max())**2*1e-13,1e-24)
    factors=np.ones(len(local))
    for attempt in range(64):
        result=original.copy()
        result[ids]=(points[ids]+(factors[:,None]*delta)[weld]).astype(original.dtype)
        t=result[triangles].astype(np.float64)
        n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
        invalid=good & (np.linalg.norm(n,axis=1)<1e-4*area)
        if not invalid.any() and np.isfinite(t).all():
            displacement=np.linalg.norm(result.astype(np.float64)-points,axis=1)
            info.update(changed_vertices=int(np.count_nonzero(displacement)),
                        max_displacement=float(displacement.max(initial=0)),radius=radius,
                        locally_constrained_vertices=int(np.count_nonzero(factors<1.)),
                        step_orientation_checks=True,new_collapsed_triangles=0,
                        outside_selection_unchanged=bool(np.array_equal(result[~active],original[~active])))
            return result,info
        constrained=np.unique(local_faces[invalid]);factors[constrained]*=.5
        factors[constrained[factors[constrained]<.02]]=0.
    info['reason']='local numerical constraints could not be satisfied'
    return original.copy(),info



def eye_smoothing_guard(image, alpha, crop_box=None):
    """Only face skin, eyes and brows are eligible; glasses/hair/headwear are pinned."""
    parts = raw_head_parts(image, alpha, crop_box=crop_box)
    if parts is None:
        return None
    (x0,y0,side), probs, names = parts
    allowed = [names[k] for k in ('skin','l_eye','r_eye','l_brow','r_brow') if k in names]
    labels = probs.argmax(0)
    face = np.isin(labels, allowed)
    # Inward fade excludes all accessory classes (including glasses and earrings).
    distance = ndimage.distance_transform_edt(face)
    mask = smoothstep(distance/4.) * face
    guard = np.zeros(alpha.shape,np.float32)
    guard[y0:y0+side,x0:x0+side] = np.asarray(Image.fromarray(mask.astype(np.float32)).resize((side,side),Image.Resampling.BILINEAR))
    return guard




def reduce_eyelash_projection(vertices, faces, direction, eye_polygons,
                               scale, offset, protection_mask):
    '''Retract protrusions above each eye while retaining projected contours.'''
    if protection_mask is None:
        return vertices, 0.0

    projected = view_coords(vertices, direction, up=UP)
    image_points = projected[:, :2] * scale + offset
    depth = projected[:, 2]
    displacement = np.zeros(len(vertices), dtype=np.float64)

    for polygon in eye_polygons:
        width = float(np.ptp(polygon[:, 0]))
        if not np.isfinite(polygon).all() or width < 2:
            continue
        centre = np.mean(polygon, axis=0) - [0., .12 * width]
        origin = np.floor(centre - 1.6 * width)
        size = int(np.ceil(3.2 * width))
        local = image_points - origin
        inside = ((local >= 0) & (local < size)).all(axis=1)
        if not inside.any():
            continue

        # Include triangles crossing the crop boundary so support remains continuous.
        corners = local[faces]
        intersects = ((corners.max(axis=1) > 0) & (corners.min(axis=1) < size)).all(axis=1)
        ids, _, surface = rasterise(local, depth, faces[intersects], size, size)
        yy, xx = np.mgrid[:size, :size]
        x = xx + origin[0] + .5
        y = yy + origin[1] + .5
        mask = sample_grid(protection_mask, x.ravel(), y.ravel()).reshape(ids.shape)
        known = (ids >= 0) & (mask > .5)
        if not known.any():
            continue

        sigma = (.29 * width, .22 * width)
        support = ndimage.gaussian_filter(known.astype(float), sigma)
        bed = ndimage.gaussian_filter(np.where(known, surface, 0.), sigma)
        bed /= np.maximum(support, 1e-6)
        radius = np.hypot((x - centre[0]) / (1.10 * width),
                          (y - centre[1]) / (.52 * width))
        feather = (1. - smoothstep((radius - .55) / .45)) * mask
        feather *= smoothstep((support - .05) / .30)

        pixels = local[inside]
        amount = sample_grid(feather, pixels[:, 0], pixels[:, 1])
        baseline = sample_grid(bed, pixels[:, 0], pixels[:, 1])
        eye_size = width / scale
        cap = .55 * eye_size
        excess = np.maximum(0., baseline - depth[inside] + .09 * eye_size)
        # The depth mapping stays monotone and keeps overlapping layers ordered.
        retraction = amount * .88 * cap * np.tanh(excess / cap)
        displacement[inside] = np.maximum(displacement[inside], retraction)

    result = vertices.copy()
    moved = displacement > 0
    result[moved] = vertices[moved] + displacement[moved, None] * np.asarray(direction)
    return result, float(displacement.max(initial=0.))


def smooth_eye_sockets(verts, faces, direction, alpha, polys, alignment, scale_percent,
                       offset_x, offset_y, projection_resolution, hair_guard=None, native_data=None):
    """Apply the same mesh smoother independently to eye and brow selections."""
    points = np.asarray(verts,np.float64)
    coords = view_coords(points,direction,up=UP)
    scale,offset,rs,rh,rw = frame_fit(coords,alpha,alpha.shape,alignment,scale_percent,
                                     offset_x,offset_y,projection_resolution)
    xy = coords[:,:2]*scale+offset
    pix = xy*rs
    covered,bary,depth = rasterise(pix,coords[:,2],faces,rw,rh)
    depth = np.where(covered>=0,depth,np.inf)
    if native_data is not None:
        native_points,native_rgb,_=native_data
        hx,hy,side=head_box((covered>=0).astype(np.float32))
        yy,xx=np.mgrid[:512,:512]
        px=np.floor(hx+(xx+.5)*side/512.).astype(int).clip(0,rw-1)
        py=np.floor(hy+(yy+.5)*side/512.).astype(int).clip(0,rh-1)
        triangles=covered[py,px];visible=triangles>=0
        hit=(points[faces[triangles[visible]]]*bary[py[visible],px[visible],:,None]).sum(axis=1)
        margin=.1*float(np.ptp(hit,axis=0).max())
        near=((native_points>=hit.min(0)-margin)&(native_points<=hit.max(0)+margin)).all(axis=1)
        source=native_points[near];colours=native_rgb[near]
        if not len(source):
            raise ValueError('native colour points do not cover the head surface')
        tree=cKDTree(source)
        distance,index=tree.query(hit,k=min(3,len(source)))
        if distance.ndim==1:
            rgb=colours[index]
        else:
            confidence=1./np.maximum(distance,1e-8)
            confidence/=confidence.sum(axis=1,keepdims=True)
            rgb=(colours[index]*confidence[:,:,None]).sum(axis=1)
        native_image=np.zeros((512,512,3),np.float32);native_image[visible]=rgb
        native_guard=eye_smoothing_guard(native_image,visible.astype(np.float32),crop_box=(0,0,512))
        if native_guard is None:
            raise ValueError('local face-parts parser is required to protect native hair and accessories')
        guard=np.zeros((rh,rw),np.float32)
        guard[hy:hy+side,hx:hx+side]=np.asarray(Image.fromarray(native_guard).resize((side,side),Image.Resampling.BILINEAR))
        hair_guard=np.asarray(Image.fromarray(guard).resize(alpha.shape[1::-1],Image.Resampling.BILINEAR))
    weights = np.zeros(len(points),np.float64)
    area = np.zeros((rh,rw),np.float32)
    yy,xx = np.mgrid[:rh,:rw]
    widths = []
    eye_midpoint = float(np.mean([np.asarray(poly)[:,0].mean() for poly in polys]))
    for poly in polys:
        poly = np.asarray(poly,np.float64)
        width = float(np.ptp(poly[:,0]))
        if width <= 0 or not np.isfinite(poly).all():
            continue
        widths.append(width/scale)
        centre = poly.mean(axis=0)
        # Eye opening plus brow ridge; soft boundary is proportional to this eye.
        centre = centre + [0.,-.35*width]
        radius = np.sqrt(((xy[:,0]-centre[0])/(1.45*width))**2+
                         ((xy[:,1]-centre[1])/(1.30*width))**2)
        local = 1.-smoothstep((radius-.78)/.22)
        local *= smoothstep((np.abs(xy[:,0]-eye_midpoint)-.15*width)/(.30*width))
        xi=np.floor(pix[:,0]).astype(np.int64);yi=np.floor(pix[:,1]).astype(np.int64)
        inside=(xi>=0)&(xi<rw)&(yi>=0)&(yi<rh)
        nearest=depth[yi.clip(0,rh-1),xi.clip(0,rw-1)]
        # Restrict the selection to the front facial layer, never the back of the head.
        local *= (inside & np.isfinite(nearest)) * (1.-smoothstep((np.abs(coords[:,2]-nearest)-.65*width/scale)/(.45*width/scale)))
        weights = np.maximum(weights,local)
        r=np.sqrt((((xx+.5)/rs[0]-centre[0])/(1.45*width))**2+
                  (((yy+.5)/rs[1]-centre[1])/(1.30*width))**2)
        area=np.maximum(area,(1.-smoothstep((r-.78)/.22)).astype(np.float32))
    if hair_guard is not None:
        guard=np.asarray(hair_guard,np.float32)
        weights*=sample_grid(guard,xy[:,0],xy[:,1])
        area*=np.asarray(Image.fromarray(guard).resize((rw,rh),Image.Resampling.BILINEAR))
    cap = .18*float(np.median(widths)) if widths else 0.
    result,validation=smooth_mesh_region(verts,faces,weights,radius=cap*1.5,max_displacement=cap)
    result, lash_motion = reduce_eyelash_projection(
        result, faces, direction, polys, scale, offset, hair_guard)
    validation['eyelash_max_retraction'] = lash_motion
    validation['max_displacement'] = float(np.linalg.norm(result - points, axis=1).max(initial=0.))
    mm=max(float(np.ptp(points[:,1]))/1780.,np.finfo(float).eps)
    changed=np.any(result!=np.asarray(verts),axis=1)
    validation.update(faceIndicesUnchanged=True, outsideSelectionUnchanged=bool(np.array_equal(result[weights==0],np.asarray(verts)[weights==0])),
                      maxDisplacement_mm=validation.get('max_displacement',0.)/mm,
                      mirroring=False, reference_shape_replacement=False)
    return result, {'changed_vertices':int(changed.sum()),'max_displacement_mm':validation.get('max_displacement',0.)/mm,
                    'validation':validation,'paint_area':np.asarray(Image.fromarray(area).resize(alpha.shape[1::-1],Image.Resampling.BILINEAR))}



def run_eye_fix(verts, faces, image, alpha, front_axis, alignment, scale_percent,
                offset_x, offset_y, projection_resolution, native_data=None):
    """Smooth eye and brow geometry with a protected, feathered facial selection.

    Returns (vertices, report, extra). extra is None unless the fix was applied; then it holds the eye polygons
    (front-image pixels), the maximum displacement in model units and the model-unit size of 1 mm."""
    report = {'enabled': True, 'applied': False, 'reason': None, 'eyes_px': None,
              'changed_vertices': 0, 'max_displacement_mm': 0., 'validation': None}
    try:
        polys, reason = detect_eyes(image, alpha)
    except Exception as error:
        if type(error).__name__ == 'InterruptProcessingException':
            raise
        polys, reason = None, f'eye detection error: {type(error).__name__}: {error}'
    if polys is None:
        report['reason'] = reason
        return verts, report, None
    report['eyes_px'] = [[round(float(x), 2), round(float(y), 2)] for x, y in (p.mean(axis=0) for p in polys)]
    try:
        hair_guard = eye_smoothing_guard(image, alpha) if native_data is None else None
        if hair_guard is None and native_data is None:
            report['reason'] = 'local face-parts parser is required to protect hair and accessories during eye/brow smoothing'
            return verts, report, None
        new_verts, detail = smooth_eye_sockets(verts, faces, FRONT[front_axis], alpha, polys, alignment,
                                               scale_percent, offset_x, offset_y, projection_resolution, hair_guard=hair_guard, native_data=native_data)
    except ValueError as error:
        report['reason'] = str(error)
        return verts, report, None
    except Exception as error:
        if type(error).__name__ == 'InterruptProcessingException':
            raise
        report['reason'] = f'eye fix error: {type(error).__name__}: {error}'
        return verts, report, None
    report['method'] = 'gradual eye/brow mesh relaxation through the complete front volume'
    report['selection_source'] = 'native voxel colour semantics' if native_data is not None else 'supplied reference semantics'
    report.update(applied=True, changed_vertices=detail['changed_vertices'],
                  max_displacement_mm=detail['max_displacement_mm'], validation=detail['validation'])
    mm = float(np.ptp(np.asarray(verts, np.float64)[:, 1])) / 1780.
    return new_verts.astype(verts.dtype), report, {'polys': polys, 'mm': mm,
                                                   'max_displacement': detail['max_displacement_mm'] * mm, 'paint_area': detail['paint_area']}














# ---- Face mode (face painted from the front image only, aligned by face landmarks) ----
# Every size is a fraction of the reference face width (x-extent of the face oval).
FACE_LANDMARKS = 468        # landmarks used for the alignment fit (iris points left out)
FACE_SCALE = (.85, 1.18)    # accepted alignment scale
FACE_ROTATION_DEG = 10.     # accepted alignment rotation
FACE_SHIFT = .25            # accepted displacement of the face centre
FACE_SHRINK = .04           # face mask inset from the oval
FACE_FEATHER = .10          # width of the mask ramps
FACE_ZONE_GROW = .35        # tone-match zone grown outward from the oval
FACE_DEPTH = 1.0            # tone-match zone reach behind the nose tip
FACE_DEPTH_RAMP = .15       # depth ramp of the tone-match zone
FACE_THROUGH = .25          # face mask paints through voxels up to this far behind the nearest front surface
FACE_TONE_MIN_PAIRS = 2000  # fewer face colour pairs than this: no tone match
FACE_TONE_MAX_PAIRS = 400000
FACE_TONE_GAIN = (.6, 1.6)  # accepted gain per tone bin (pure gain, no offset)
FACE_TONE_BINS = 12         # tone bins over sqrt(luminance) in [0, 1]
FACE_TONE_BIN_MIN = 200     # pairs a tone bin needs to get a gain
# Darkness agreement (face mode, head zone outside the face): per view, blurred dark/light agreement of the reference image and the native render.
FACE_AGREE_START = .55      # below this agreement a view loses its weight in the zone (smoothstep ramp up to FULL)
FACE_AGREE_FULL = .85       # agreement at or above this vetoes nothing
FACE_AGREE_SIGMA = .03      # blur sigma as a fraction of the reference face width (converted to raster pixels)
TONE_LUMA = np.array([.2126, .7152, .0722])
# Report histogram of face voxels by depth behind the nearest front surface (voxel units): inner edges and bin names.
HIDDEN_BIN_EDGES = (-6., 6., 12., 24., 48., 96.)
HIDDEN_BIN_KEYS = ('<-6', '-6..6', '6..12', '12..24', '24..48', '48..96', '>96')


def to_raster(grid, front):
    """Image-sized grid sampled at the centres of the front depth buffer's pixels."""
    rh, rw = front['depth'].shape
    yy, xx = np.mgrid[:rh, :rw]
    scale_x, scale_y = front['raster_scale']
    return sample_grid(grid, (xx.ravel() + .5) / scale_x, (yy.ravel() + .5) / scale_y).reshape(rh, rw)


def splat_front(points, rgb, front, tolerance, extra_tolerance=None):
    """Voxel colours as the front view sees them: (rh, rw, 3) colours and (rh, rw) silhouette alpha.

    Visible voxels are averaged per raster pixel; silhouette pixels without one take the nearest colour."""
    depth = front['depth']
    rh, rw = depth.shape
    rgb = np.clip(rgb, 0, 1)
    colour_sum = np.zeros((rh * rw, 3))
    count = np.zeros(rh * rw)
    for start in range(0, len(points), 262144):
        comfy.model_management.throw_exception_if_processing_interrupted()
        projected = view_coords(points[start:start + 262144], front['direction'], up=UP)
        xy = projected[:, :2] * front['scale'] + front['offset']
        pixel = np.floor(xy * front['raster_scale']).astype(np.int64)
        inside = (pixel[:, 0] >= 0) & (pixel[:, 0] < rw) & (pixel[:, 1] >= 0) & (pixel[:, 1] < rh)
        px, py = pixel[:, 0].clip(0, rw - 1), pixel[:, 1].clip(0, rh - 1)
        tol = tolerance if extra_tolerance is None else tolerance + extra_tolerance(xy)
        visible = inside & (np.abs(projected[:, 2] - depth[py, px]) <= tol)
        cell = (py * rw + px)[visible]
        block = rgb[start:start + 262144][visible]
        for c in range(3):
            colour_sum[:, c] += np.bincount(cell, weights=block[:, c], minlength=rh * rw)
        count += np.bincount(cell, minlength=rh * rw)
    covered = (count > 0).reshape(rh, rw)
    mean = (colour_sum / np.maximum(count, 1.)[:, None]).reshape(rh, rw, 3)
    image = np.where(covered[..., None], mean, 0.)
    silhouette = np.isfinite(depth)
    if covered.any() and not covered.all():
        _, (near_y, near_x) = ndimage.distance_transform_edt(~covered, return_indices=True)
        fill = silhouette & ~covered
        image[fill] = image[near_y[fill], near_x[fill]]
    return np.where(silhouette[..., None], image, 0.).astype(np.float32), silhouette.astype(np.float32)


def similarity(src, dst):
    """Umeyama 2-D similarity fit without reflection: dst ~= s * src @ R.T + t. Returns (s, R, t)."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    mu_src, mu_dst = src.mean(axis=0), dst.mean(axis=0)
    x, y = src - mu_src, dst - mu_dst
    u, sv, vt = np.linalg.svd(y.T @ x / len(src))
    d = 1. if np.linalg.det(u) * np.linalg.det(vt) >= 0 else -1.
    rot = u @ np.diag([1., d]) @ vt
    var = float((x * x).sum() / len(src))
    if not var > 0:
        raise ValueError('degenerate landmarks')
    s = float((sv[0] + d * sv[1]) / var)
    return s, rot, mu_dst - s * rot @ mu_src


def landmark_rms(a, b):
    return round(float(np.sqrt(((a - b) ** 2).sum(axis=1).mean())), 3)


def face_oval(landmarks):
    """Ordered face-oval polygon (K, 2): the longest ring of the face_oval topology."""
    from comfy_extras.nodes_mediapipe import _ordered_rings
    rings = _ordered_rings(eye_model().connection_sets['face_oval'])
    return np.asarray(landmarks, np.float64)[max(rings, key=len)]


def face_warp(mask, s, rot, shift, mesh, reference, feature_ids=None):
    """Smooth colour-coordinate correction for eyelids/lips; leaves geometry and the face border intact."""
    sets = eye_model().connection_sets
    if feature_ids is None:
        feature_ids = sorted({i for name in ('left_eye', 'right_eye', 'left_eyebrow', 'right_eyebrow', 'lips', 'nose', 'face_oval')
                              for edge in sets[name] for i in edge if i < FACE_LANDMARKS})
    control = mesh[feature_ids]
    width = max(float(np.ptp(control[:, 0])), 1.)
    centre = control.mean(axis=0)
    residual = reference[feature_ids] - (s * control @ rot.T + shift)
    length = np.linalg.norm(residual, axis=1, keepdims=True)
    residual *= np.minimum(1., .08 * width / np.maximum(length, 1e-9))
    normalized, unique = np.unique(np.round((control - centre) / width, 5), axis=0, return_index=True)
    field = RBFInterpolator(normalized, residual[unique] / width, kernel='thin_plate_spline', smoothing=.002)
    brow_ids = sorted({i for name in ('left_eyebrow', 'right_eyebrow') for edge in sets[name] for i in edge})
    brow_y = mesh[brow_ids, 1]
    brow_y = brow_y[np.isfinite(brow_y)]
    brow_edge = float(np.quantile(brow_y, .15)) if len(brow_y) else None

    def warp(xy):
        m = sample_grid(mask, xy[:, 0], xy[:, 1])
        if brow_edge is not None:
            m *= smoothstep((xy[:, 1] - (brow_edge - .12 * width)) / (.12 * width))
        aligned = s * xy @ rot.T + shift
        active = np.flatnonzero(m > 0)
        for start in range(0, len(active), 32768):
            sel = active[start:start + 32768]
            correction = field((xy[sel] - centre) / width) * width
            length = np.linalg.norm(correction, axis=1, keepdims=True)
            correction *= np.minimum(1., .08 * width / np.maximum(length, 1e-9))
            aligned[sel] += correction
        return xy + m[:, None] * (aligned - xy)
    return warp


def polygon_mask(points, shape):
    canvas = Image.new('L', (shape[1], shape[0]), 0)
    ImageDraw.Draw(canvas).polygon([(float(x), float(y)) for x, y in points], fill=1)
    return np.asarray(canvas) > 0


def eye_area_mask(polys, shape, radius):
    """Image-sized float32 mask: the eye polygons grown by `radius` pixels, edge softened (gaussian sigma 1.5)."""
    area = np.zeros(shape, bool)
    for poly in polys:
        area |= polygon_mask(poly, shape)
    if not area.any():
        return np.zeros(shape, np.float32)
    grown = ndimage.distance_transform_edt(~area) <= radius
    return np.clip(ndimage.gaussian_filter(grown.astype(np.float32), 1.5), 0., 1.).astype(np.float32)


def face_masks(oval, shape, width):
    """Face mask (oval inset and feathered inward) and tone-match zone (oval grown and feathered outward)."""
    inside = polygon_mask(oval, shape)
    depth_in = ndimage.distance_transform_edt(inside)
    face = smoothstep((depth_in - FACE_SHRINK * width) / (FACE_FEATHER * width))
    depth_out = ndimage.distance_transform_edt(~inside)
    zone = 1. - smoothstep((depth_out - FACE_ZONE_GROW * width) / (FACE_FEATHER * width))
    return face.astype(np.float32), zone.astype(np.float32)


def cheek_mask(oval, landmarks, shape, width):
    """Soft cheek coverage, excluding the eye row, mouth corridor and chin tip."""
    inside = polygon_mask(oval, shape)
    edge = smoothstep(ndimage.distance_transform_edt(inside) / max(.025 * width, 1.))
    x = np.arange(shape[1], dtype=np.float32)[None, :] + .5
    y = np.arange(shape[0], dtype=np.float32)[:, None] + .5
    centre = float(landmarks[1, 0])
    mouth_half = max(abs(float(landmarks[i, 0]) - centre) for i in (61, 291))
    lateral = smoothstep((np.abs(x - centre) - mouth_half - .025 * width) / max(.04 * width, 1.))
    eye_y = max(float(landmarks[i, 1]) for i in (33, 263))
    below_eyes = smoothstep((y - eye_y - .08 * width) / max(.05 * width, 1.))
    above_chin = smoothstep((float(landmarks[152, 1]) - .06 * width - y) / max(.05 * width, 1.))
    return (edge * lateral * below_eyes * above_chin).astype(np.float32)


def face_terms(points, front, face):
    """Face mask and tone-match zone at each voxel point (front pixel frame, depth as in view_samples)."""
    projected = view_coords(points, front['direction'], up=UP)
    xy = projected[:, :2] * front['scale'] + front['offset']
    mask = sample_grid(face['mask'], xy[:, 0], xy[:, 1])
    behind = smoothstep((projected[:, 2] - face['nose_depth'] - face['reach']) / face['ramp'])
    zone = sample_grid(face['zone'], xy[:, 0], xy[:, 1]) * (1. - behind)
    return mask.astype(np.float32), zone.astype(np.float32)


def face_behind(points, front, face):
    """(depth behind the nearest front surface in the 3x3 raster neighbourhood, front pixel frame xy).

    Positive = behind. NaN where the point is outside the raster or no surface is covered nearby."""
    projected = view_coords(points, front['direction'], up=UP)
    xy = projected[:, :2] * front['scale'] + front['offset']
    pixel = np.floor(xy * front['raster_scale']).astype(np.int64)
    rh, rw = front['depth'].shape
    inside = (pixel[:, 0] >= 0) & (pixel[:, 0] < rw) & (pixel[:, 1] >= 0) & (pixel[:, 1] < rh)
    px, py = pixel[:, 0].clip(0, rw - 1), pixel[:, 1].clip(0, rh - 1)
    nearest = face['front_depth'][py, px]
    behind = np.where(inside & np.isfinite(nearest), projected[:, 2] - np.where(np.isfinite(nearest), nearest, 0.), np.nan)
    return behind.astype(np.float32), xy


def face_presence(points, front, face, tolerance, extra_tolerance=None, terms=None):
    """0..1 presence of each voxel point at the front surface for face painting (terms = face_behind result).

    1 within the tolerance of the nearest front surface, falling smoothly to 0 at face['through'] behind it;
    0 in front of it by more than the tolerance, outside the raster or where nothing is covered."""
    behind, xy = face_behind(points, front, face) if terms is None else terms
    tol = tolerance if extra_tolerance is None else tolerance + extra_tolerance(xy)
    usable = np.isfinite(behind)
    behind = np.where(usable, behind, -np.inf)
    ramp = smoothstep((behind - tol) / np.maximum(face['through'] - tol, 1e-9))
    return np.where(usable & (behind >= -tol), np.where(behind <= tol, 1., 1. - ramp), 0.).astype(np.float32)


def tone_pairs(points, native, front, face, tolerance, extra_tolerance=None):
    """(native, front) colour pairs the front view sees opaquely: deep inside the face mask, or in the
    tone-match zone where the front view also has its ordinary weight (w > .9)."""
    kept_native, kept_front = [], []
    for start in range(0, len(points), 262144):
        comfy.model_management.throw_exception_if_processing_interrupted()
        block = points[start:start + 262144]
        mask, _ = face_terms(block, front, face)
        w, rgb, _, _, visible, xy = view_samples(block, front, tolerance, warp=face['warp'],
                                                 sample_all=True, full=True, extra_tolerance=extra_tolerance)
        # Zone at the unwarped front position, without the depth factor of face_terms.
        projected = view_coords(block, front['direction'], up=UP)
        plain = projected[:, :2] * front['scale'] + front['offset']
        zone = sample_grid(face['zone'], plain[:, 0], plain[:, 1])
        keep = visible & (sample_grid(front['alpha'], xy[:, 0], xy[:, 1]) > .5) & ((mask > .9) | ((zone > .5) & (w > .9)))
        kept_native.append(native[start:start + 262144][keep])
        kept_front.append(rgb[keep])
    return np.concatenate(kept_native), np.concatenate(kept_front)


def tone_curve(native, target):
    """Luminance-dependent gain: per bin of sqrt(luminance), target ~= gain * native per channel (median ratio).

    Returns (positions, gains, counts) of the bins with at least FACE_TONE_BIN_MIN pairs. positions is the median
    sqrt(luminance) of each bin; bins are disjoint and visited in order, so positions ascend. None when no bin is valid."""
    native, target = np.asarray(native, np.float64), np.asarray(target, np.float64)
    root = np.sqrt(np.clip(native @ TONE_LUMA, 0., 1.))
    index = np.minimum((root * FACE_TONE_BINS).astype(np.int64), FACE_TONE_BINS - 1)
    positions, gains, counts = [], [], []
    for b in range(FACE_TONE_BINS):
        sel = index == b
        if int(sel.sum()) < FACE_TONE_BIN_MIN:
            continue
        gain = np.median(target[sel], axis=0) / np.maximum(np.median(native[sel], axis=0), 1e-4)
        positions.append(float(np.median(root[sel])))
        gains.append(np.clip(gain, *FACE_TONE_GAIN))
        counts.append(int(sel.sum()))
    if not positions:
        return None
    return np.array(positions), np.array(gains), counts


def tone_apply(curve, native):
    """native * gain(luminance): per channel gain interpolated over sqrt(luminance) (end values held outside), clipped to [0, 1]."""
    positions, gains = curve[0], curve[1]
    root = np.sqrt(np.clip(np.asarray(native, np.float64) @ TONE_LUMA, 0., 1.))
    gain = np.stack([np.interp(root, positions, gains[:, c]) for c in range(3)], axis=-1)
    return np.clip(native * gain, 0., 1.)


def face_setup(front, image, alpha, points, native, tolerance, strength, extra_tolerance=None):
    """Face-mode alignment, masks and tone fit for one item. Returns (face, report); face is None when skipped.

    Never raises for detection or data problems: the item then paints as with face mode off.
    InterruptProcessingException is re-raised."""
    report = {'enabled': True, 'applied': False, 'reason': None, 'alignment': 'identity', 'alignment_reason': None,
              'scale': None, 'rotation_deg': None, 'shift_px': None, 'rms_before_px': None, 'rms_after_px': None,
              'face_width_px': None, 'face_voxels': 0, 'side_blocked_voxels': 0, 'tone_match': 'face mode not applied'}
    try:
        reference, reason = detect_landmarks(image, alpha)
        if reference is None:
            report['reason'] = f'no reference face: {reason}'
            return None, report
        reference_oval = face_oval(reference)
        width = float(np.ptp(reference_oval[:, 0]))
        report['face_width_px'] = round(width, 2)
        if not width > 0:
            report['reason'] = 'reference face oval has no width'
            return None, report
        splat, silhouette = splat_front(points, native, front, tolerance, extra_tolerance)
        mesh, reason = detect_landmarks(splat, silhouette)
        aligned, oval = None, reference_oval
        if mesh is None:
            report['alignment_reason'] = f'no face in the mesh render: {reason}'
        else:
            mesh = mesh / front['raster_scale']
            src, dst = mesh[:FACE_LANDMARKS], reference[:FACE_LANDMARKS]
            s, rot, shift = similarity(src, dst)
            mesh_oval = face_oval(mesh)
            centre = mesh_oval.mean(axis=0)
            move = float(np.linalg.norm(s * centre @ rot.T + shift - centre))
            angle = float(np.degrees(np.arctan2(rot[1, 0], rot[0, 0])))
            report.update(scale=round(s, 4), rotation_deg=round(angle, 3), shift_px=round(move, 2),
                          rms_before_px=landmark_rms(src, dst),
                          rms_after_px=landmark_rms(s * src @ rot.T + shift, dst))
            problems = [text for ok, text in (
                (FACE_SCALE[0] <= s <= FACE_SCALE[1], f'scale {s:.3f} outside {FACE_SCALE}'),
                (abs(angle) <= FACE_ROTATION_DEG, f'rotation {angle:.2f} deg beyond {FACE_ROTATION_DEG}'),
                (move <= FACE_SHIFT * width, f'face shift {move:.1f}px beyond {FACE_SHIFT} face widths')) if not ok]
            if problems:
                report['alignment_reason'] = '; '.join(problems)
            else:
                aligned, oval = (s, rot, shift), mesh_oval
        face_mask, zone_mask = face_masks(oval, alpha.shape, width)
        seen = np.isfinite(front['depth']) & (to_raster(face_mask, front) > .5)
        if not seen.any():
            report['reason'] = 'face region not visible in the mesh depth buffer'
            return None, report
        view_scale = float(front['scale'])
        near = ndimage.minimum_filter(np.where(np.isfinite(front['depth']), front['depth'], np.inf), size=3)
        cheek_guard = eye_hair_guard(image, alpha)
        face = {'mask': face_mask, 'zone': zone_mask,
                'cheeks': cheek_mask(oval, reference if aligned is None else mesh, alpha.shape, width),
                'cheek_guard': cheek_guard,
                'nose_depth': float(front['depth'][seen].min()),
                'reach': FACE_DEPTH * width / view_scale, 'ramp': FACE_DEPTH_RAMP * width / view_scale,
                'through': FACE_THROUGH * width / view_scale, 'front_depth': near,
                'warp': None if aligned is None else face_warp(face_mask, *aligned, mesh, reference), 'tone': None, 'width': width}
        if mesh is not None:
            d, right, up = basis(front['direction'], UP)
            pixel = mesh * front['raster_scale']
            finite_depth = np.isfinite(near)
            depth = sample_grid(np.where(finite_depth, near, 0.), pixel[:, 0], pixel[:, 1])
            valid_depth = sample_grid(finite_depth.astype(np.float32), pixel[:, 0], pixel[:, 1]) > .99
            uv = (mesh - front['offset']) / front['scale']
            face['landmark_world'] = uv[:, :1] * right - uv[:, 1:] * up + depth[:, None] * d
            face['landmark_world'][~valid_depth] = np.nan
            from comfy_extras.nodes_mediapipe import _ordered_rings
            sets = eye_model().connection_sets
            polygons = [mesh[ring] for name in ('left_eye', 'right_eye', 'lips') for ring in _ordered_rings(sets[name])]
            polygons.append(mesh[[168, 98, 2, 327]])
            face['features'] = eye_area_mask(polygons, alpha.shape, .02 * width)
            skin_polygons = polygons + [mesh[sorted({i for edge in sets[name] for i in edge})][ConvexHull(mesh[sorted({i for edge in sets[name] for i in edge})]).vertices] for name in ('left_eyebrow', 'right_eyebrow')]
            face['skin_features'] = eye_area_mask(skin_polygons, alpha.shape, .02 * width)
        if aligned is not None:
            report['alignment'] = 'landmarks + regularized feature warp'
            feature_ids = sorted({i for name in ('left_eye', 'right_eye', 'lips', 'nose')
                                  for edge in eye_model().connection_sets[name] for i in edge if i < FACE_LANDMARKS})
            report['feature_rms_after_px'] = landmark_rms(face['warp'](mesh[feature_ids]), reference[feature_ids])
        if strength <= 0:
            report['tone_match'] = 'strength is 0'
        else:
            pairs_native, pairs_front = tone_pairs(points, native, front, face, tolerance, extra_tolerance)
            if len(pairs_native) < FACE_TONE_MIN_PAIRS:
                report['tone_match'] = f'only {len(pairs_native)} face pairs, need {FACE_TONE_MIN_PAIRS}'
            else:
                stride = -(-len(pairs_native) // FACE_TONE_MAX_PAIRS)
                curve = tone_curve(pairs_native[::stride], pairs_front[::stride])
                if curve is None:
                    report['tone_match'] = 'no tone bin has enough pairs'
                else:
                    face['tone'] = curve
                    report['tone_match'] = {'pairs': len(pairs_native[::stride]),
                                            'bins': [{'lum': round(float(p) ** 2, 3), 'n': n,
                                                      'gain': [round(float(g), 3) for g in gain]}
                                                     for p, gain, n in zip(*curve)]}
        report['applied'] = True
        return face, report
    except Exception as error:
        if type(error).__name__ == 'InterruptProcessingException':
            raise
        report['reason'] = f'face mode error: {type(error).__name__}: {error}'
        return None, report


def side_face_alignment(view, face):
    report = {'applied': False, 'reason': None}
    if 'landmark_world' not in face:
        report['reason'] = 'no geometric face anchors'
        return report
    reference, reason = detect_landmarks(view['image'], view['alpha'])
    if reference is None:
        report['reason'] = 'reference: ' + str(reason)
        return report
    anchors = face['landmark_world']
    projected = view_coords(anchors, view['direction'], up=UP)
    mesh = projected[:, :2] * view['scale'] + view['offset']
    sets = eye_model().connection_sets
    eye_sets = [sorted({i for edge in sets[name] for i in edge}) for name in ('left_eye', 'right_eye')]
    visible_eye = max(eye_sets, key=lambda ids: np.ptp(reference[ids, 0]))
    oval_ids = sorted({i for edge in sets['face_oval'] for i in edge})
    camera_side = -view['direction']
    nearest = anchors @ camera_side
    finite_oval = nearest[oval_ids][np.isfinite(nearest[oval_ids])]
    if not len(finite_oval):
        report['reason'] = 'no visible face-oval anchors'
        return report
    centre_depth = float(np.median(finite_oval))
    near_oval = [i for i in oval_ids if nearest[i] >= centre_depth]
    ids = sorted(set(visible_eye + near_oval + [1, 2, 4, 6, 10, 13, 14, 17, 61, 152, 168, 291]))
    ids = [i for i in ids if np.isfinite(mesh[i]).all()]
    if len(ids) < 6 or np.linalg.matrix_rank(mesh[ids] - mesh[ids].mean(0)) < 2:
        report['reason'] = 'insufficient visible geometric anchors'
        return report
    src, dst = mesh[ids], reference[ids]
    s, rot, shift = similarity(src, dst)
    width = max(float(np.ptp(reference[ids, 0])), 1.)
    angle = float(np.degrees(np.arctan2(rot[1, 0], rot[0, 0])))
    move = float(np.linalg.norm(s * src.mean(0) @ rot.T + shift - src.mean(0)))
    if not (.75 <= s <= 1.3 and abs(angle) <= 18. and move <= .5 * width):
        report['reason'] = f'profile alignment outside bounds: scale={s:.3f}, angle={angle:.2f}, shift={move:.1f}'
        return report
    hull = src[ConvexHull(src).vertices]
    inside = polygon_mask(hull, view['alpha'].shape)
    outward = ndimage.distance_transform_edt(~inside)
    mask = (1. - smoothstep(outward / max(.10 * width, 1.))).astype(np.float32)
    view['warp'] = face_warp(mask, s, rot, shift, mesh, reference, ids)
    view['face_mask'] = mask
    from comfy_extras.nodes_mediapipe import _ordered_rings
    polygons = [mesh[ring] for name in ('left_eye', 'right_eye', 'lips')
                for ring in _ordered_rings(sets[name])]
    view['features'] = eye_area_mask(polygons, view['alpha'].shape, .06 * width) * mask
    skin_polygons = [mesh[ring] for name in ('left_eye', 'right_eye', 'lips') for ring in _ordered_rings(sets[name]) if name == 'lips' or set(ring).issubset(set(visible_eye))]
    skin_polygons.append(mesh[[168, 98, 2, 327]])
    for name in ('left_eyebrow', 'right_eyebrow'):
        brow = mesh[sorted({i for edge in sets[name] for i in edge})]
        if np.isfinite(brow).all() and np.linalg.matrix_rank(brow - brow.mean(0)) == 2:
            skin_polygons.append(brow[ConvexHull(brow).vertices])
    view['skin_features'] = eye_area_mask(skin_polygons, view['alpha'].shape, .02 * width) * mask
    report.update(applied=True, method='projected 3-D facial anchors', anchors=len(ids),
                  scale=round(s, 4), rotation_deg=round(angle, 3), shift_px=round(move, 2),
                  rms_before_px=landmark_rms(src, dst), rms_after_px=landmark_rms(view['warp'](src), dst))
    return report


def face_view_blend(m, presence, w_face, a_front, claim_front, sides):
    """Front owns its claimed surface; sides paint unclaimed areas and the boundary ramp."""
    front_weight = np.clip(m * w_face + (1. - m) * a_front, 0., 1.).astype(np.float32)
    claim = np.maximum(claim_front, m * presence)
    keep = np.ones_like(front_weight)
    weight_sum = np.zeros_like(front_weight)
    colour_sum = np.zeros(front_weight.shape + (3,), dtype=np.float32)
    for weight, _, rgb in sides:
        weight = weight * (1. - claim)
        keep *= 1. - weight
        weight_sum += weight
        colour_sum += weight[:, None] * rgb
    side_weight = (1. - keep).astype(np.float32)
    side_colour = (colour_sum / np.maximum(weight_sum, 1e-6)[:, None]).astype(np.float32)
    return front_weight, side_weight, side_colour


def dark_agreement(view, native_render, sigma):
    """Per raster pixel 0..1: do the reference image and the native voxel render agree on dark vs light around it.

    Both dark maps and the valid mask (silhouette and reference alpha > .5) are blurred by sigma; where the blurred
    valid mask is below .05 there is no evidence and the agreement is 1."""
    rh, rw = view['depth'].shape
    yy, xx = np.mgrid[:rh, :rw]
    xy = np.column_stack(((xx.ravel() + .5) / view['raster_scale'][0], (yy.ravel() + .5) / view['raster_scale'][1]))
    if view.get('warp') is not None:
        xy = view['warp'](xy)
    ref_alpha = (sample_grid(view['alpha'], xy[:, 0], xy[:, 1]) > .5).reshape(rh, rw)
    ref_rgb = sample(view['image'][..., :3], xy[:, 0], xy[:, 1]).reshape(rh, rw, 3)
    silhouette = np.isfinite(view['depth'])
    ref_dark = (ref_alpha & dark_like(ref_rgb)).astype(np.float32)
    nat_dark = (silhouette & dark_like(native_render)).astype(np.float32)
    valid = (silhouette & ref_alpha).astype(np.float32)
    ref_blur = ndimage.gaussian_filter(ref_dark, sigma)
    nat_blur = ndimage.gaussian_filter(nat_dark, sigma)
    valid_blur = ndimage.gaussian_filter(valid, sigma)
    agreement = np.clip(1. - np.abs(ref_blur - nat_blur) / np.maximum(valid_blur, 1e-3), 0., 1.)
    agreement = np.where(valid_blur < .05, 1., agreement)
    return smoothstep((agreement - FACE_AGREE_START) / (FACE_AGREE_FULL - FACE_AGREE_START)).astype(np.float32)


def agreement_samples(points, view):
    """Darkness agreement of each voxel point at its nearest pixel of a view's raster (1 outside the raster)."""
    projected = view_coords(points, view['direction'], up=UP)
    xy = projected[:, :2] * view['scale'] + view['offset']
    pixel = np.floor(xy * view['raster_scale']).astype(np.int64)
    rh, rw = view['depth'].shape
    inside = (pixel[:, 0] >= 0) & (pixel[:, 0] < rw) & (pixel[:, 1] >= 0) & (pixel[:, 1] < rh)
    px, py = pixel[:, 0].clip(0, rw - 1), pixel[:, 1].clip(0, rh - 1)
    return np.where(inside, view['agree'][py, px], 1.).astype(np.float32)


def paint(voxel_colors, mesh, front_image, strength=1., front_axis='+Z',
          alignment='fit foreground', scale_percent=100., offset_x=0., offset_y=0.,
          feather_pixels=4., depth_tolerance_voxels=6., projection_resolution=4096,
          mask_meaning='background (LoadImage)', front_mask=None, base_color=None,
          left_image=None, back_image=None, right_image=None,
          facing_start=.45, facing_full=.75, edge_guard_pixels=2., eye_fix=True, face_mode=True, eye_skin_cleanup=True, face_material_mask=False):
    voxels = voxel_colors
    colors = voxels.voxel_colors.clone()
    coords = voxels.data.detach().cpu().numpy()
    batches = coords[:, 0] if coords.shape[-1] == 4 else np.zeros(len(coords), dtype=np.int32)
    view_images = {'front': front_image.detach().cpu().float().numpy()}
    for name, tensor in (('left', left_image), ('back', back_image), ('right', right_image)):
        if tensor is not None:
            view_images[name] = tensor.detach().cpu().float().numpy()
    view_keys = {'front': front_axis, 'left': SIDES[front_axis][0],
                 'back': SIDES[front_axis][1], 'right': SIDES[front_axis][2]}
    names = [name for name in VIEW_NAMES if name in view_images]
    masks = front_mask.detach().cpu().float().numpy() if front_mask is not None else None
    tolerance = depth_tolerance_voxels / voxels.resolution
    voxel_size = 1. / voxels.resolution
    previews, coverage, reports, textures = [], [], [], []
    bases = base_color.detach().cpu().float().numpy() if base_color is not None else None
    count = mesh.vertices.shape[0]
    progress = comfy.utils.ProgressBar(count)
    material_weights = []
    eye_vertices = None
    for batch in range(count):
        comfy.model_management.throw_exception_if_processing_interrupted()
        nv = int(mesh.vertex_counts[batch]) if mesh.vertex_counts is not None else mesh.vertices.shape[1]
        nf = int(mesh.face_counts[batch]) if mesh.face_counts is not None else mesh.faces.shape[1]
        verts = mesh.vertices[batch, :nv].detach().cpu().float().numpy()
        faces = mesh.faces[batch, :nf].detach().cpu().numpy().astype(np.int64)
        indices = np.flatnonzero(batches == batch)
        native_data = None
        if eye_fix or face_mode:
            points_all = (coords[indices, -3:].astype(np.float32) + .5) / voxels.resolution - .5
            native_all = colors[torch.as_tensor(indices, device=colors.device, dtype=torch.long), :3]
            native_np = native_all.detach().cpu().float().numpy()
            native_data = (points_all, native_np, tolerance)
        eye_report = {'enabled': bool(eye_fix), 'applied': False, 'reason': None, 'eyes_px': None,
                      'changed_vertices': 0, 'max_displacement_mm': 0., 'validation': None}
        eye_data = None
        if eye_fix:
            front_stack = view_images['front']
            eye_image = front_stack[min(batch, len(front_stack) - 1)]
            eye_mask = None
            if masks is not None:
                eye_mask = masks[min(batch, len(masks) - 1)]
                if eye_mask.shape != eye_image.shape[:2]:
                    eye_mask = np.asarray(Image.fromarray(eye_mask).resize(eye_image.shape[1::-1], Image.Resampling.BILINEAR))
            eye_alpha, _ = foreground(eye_image, eye_mask, mask_meaning)
            verts, eye_report, eye_data = run_eye_fix(verts, faces, eye_image, eye_alpha, front_axis, alignment,
                                            scale_percent, offset_x, offset_y, projection_resolution, native_data=native_data)
            if eye_report['applied']:
                logging.info('[Character Studio Eye Fix] %s: %d vertices, max movement %.3f mm',
                             eye_report['method'], eye_report['changed_vertices'], eye_report['max_displacement_mm'])
            else:
                logging.warning('[Character Studio Eye Fix] Skipped: %s', eye_report['reason'])
            if eye_report['applied']:
                if eye_vertices is None:
                    eye_vertices = mesh.vertices.detach().clone()
                eye_vertices[batch, :nv] = torch.as_tensor(verts, device=eye_vertices.device, dtype=eye_vertices.dtype)
        views = {}
        for name in names:
            stack = view_images[name]
            image = stack[min(batch, len(stack) - 1)]
            mask = None
            if name == 'front' and masks is not None:
                mask = masks[min(batch, len(masks) - 1)]
                if mask.shape != image.shape[:2]:
                    mask = np.asarray(Image.fromarray(mask).resize(image.shape[1::-1], Image.Resampling.BILINEAR))
            alpha, bg_thr = foreground(image, mask, mask_meaning)
            direction, scale, offset, raster_scale, depth, weights, preview, claim, facing, surface_ids = project_item(
                verts, faces, image, alpha, view_keys[name], alignment,
                scale_percent, offset_x, offset_y, feather_pixels, strength,
                projection_resolution, facing_start, facing_full, edge_guard_pixels,
                voxel_size)
            views[name] = {'image': image, 'alpha': alpha, 'direction': direction, 'scale': scale,
                           'offset': offset, 'raster_scale': raster_scale, 'depth': depth,
                           'weights': weights, 'claim': claim, 'facing': facing, 'surface_ids': surface_ids, 'preview': preview, 'background_threshold': bg_thr}
        front = views['front']
        eye_extra = None
        if eye_data is not None:
            # The mesh moved in the sockets, the voxels did not: the front view's depth tolerance grows there.
            eye_area = eye_data['paint_area']
            eye_max = eye_data['max_displacement']
            eye_report['paint_tolerance_extra_voxels'] = round(eye_max * voxels.resolution, 2)

            def eye_extra(xy):
                return sample_grid(eye_area, xy[:, 0], xy[:, 1]) * eye_max
        others = [name for name in names if name != 'front']
        face, face_report = None, {'enabled': False}
        if face_mode:
            face, face_report = face_setup(front, front['image'], front['alpha'], points_all,
                                           native_np, tolerance, strength, eye_extra)
            if face is not None:
                front['warp'] = face['warp']
        if face is not None:
            face_report['profiles'] = {}
            for name in ('left', 'right'):
                if name in views:
                    face_report['profiles'][name] = side_face_alignment(views[name], face)
            for name, view in views.items():
                native_render, _ = splat_front(points_all, native_np, view, tolerance, eye_extra if name == 'front' else None)
                sigma = max(FACE_AGREE_SIGMA * face['width'] * float(view['raster_scale'][0]), 1.)
                view['agree'] = dark_agreement(view, native_render, sigma)
                if name != 'back':
                    if 'landmark_world' in face:
                        anchor_xy = view_coords(face['landmark_world'], view['direction'], up=UP)[:, :2] * view['scale'] + view['offset']
                        sets = eye_model().connection_sets
                        brow_ids = sorted({i for key in ('left_eyebrow', 'right_eyebrow') for edge in sets[key] for i in edge})
                        brow_y = anchor_xy[brow_ids, 1]
                        brow_y = brow_y[np.isfinite(brow_y)]
                        finite_xy = anchor_xy[np.isfinite(anchor_xy).all(axis=1)]
                        view['brow_y'] = float(np.quantile(brow_y, .15)) if len(brow_y) else None
                        view['face_width'] = max(float(np.ptp(finite_xy[:, 0])), 1.) if len(finite_xy) else 1.
                    view['native_parts'] = head_parts(native_render, np.isfinite(view['depth']).astype(np.float32), native=True)
                    view['reference_parts'] = head_parts(view['image'], view['alpha'])
                    view['ear_warps'] = align_ears(view['native_parts'], view['reference_parts'], allow_skin_fallback=name != 'front')
                if bases is not None:
                    view['native_body_skin'] = body_skin_parts(native_render, np.isfinite(view['depth']).astype(np.float32), native=True)
                    view['reference_body_skin'] = body_skin_parts(view['image'], view['alpha'])
        if face_material_mask:
            material_weights.append(face_material_weights(verts, faces, views, max(tolerance * 2., voxel_size * 4.)))
        eye_skin, skin_reason = None, 'eye fix or eye skin cleanup disabled'
        if eye_fix and eye_skin_cleanup:
            eye_skin, skin_reason = eye_skin_region(front['image'], front['alpha'])
        skin_cleaned = 0
        tone = None if face is None else face['tone']
        changed = 0
        counts = {name: 0 for name in names}
        rejected = {name: 0 for name in names}
        hair_votes = {name: 0 for name in names}
        hair_vote_overrides = 0
        cheek_front_voxels = 0
        face_voxels = 0
        side_blocked = 0
        agreement_vetoed = 0
        eye_area_voxels = 0
        through_voxels = 0
        hidden_hist = np.zeros(len(HIDDEN_BIN_KEYS), dtype=np.int64)
        for start in range(0, len(indices), 262144):
            comfy.model_management.throw_exception_if_processing_interrupted()
            sel = indices[start:start + 262144]
            points = (coords[sel, -3:].astype(np.float32) + .5) / voxels.resolution - .5
            sel_index = torch.as_tensor(sel, device=colors.device, dtype=torch.long)
            native = colors[sel_index, :3].detach().cpu().float().numpy()
            if face is None:
                w_front, rgb_front, claim_front, facing_front = view_samples(points, front, tolerance, extra_tolerance=eye_extra)
                guard = np.ones(len(sel), dtype=bool)
            else:
                m, zone = face_terms(points, front, face)
                depth_terms = face_behind(points, front, face)
                presence_depth = face_presence(points, front, face, tolerance, eye_extra, depth_terms)
                w_front, rgb_front, claim_front, facing_front, visible_front, xy_colour = view_samples(
                    points, front, tolerance, warp=face['warp'], sample_all=True, full=True, extra_tolerance=eye_extra,
                    also=presence_depth > 0)
                # Reference skin owns the visible cheek up to a softly feathered oval boundary.
                cheek = sample_grid(face['cheeks'], depth_terms[1][:, 0], depth_terms[1][:, 1])
                cheek *= skin_like(rgb_front) & (sample_grid(front['alpha'], xy_colour[:, 0], xy_colour[:, 1]) > .95)
                if face['cheek_guard'] is not None:
                    cheek *= sample_grid(face['cheek_guard'], xy_colour[:, 0], xy_colour[:, 1])
                cheek *= presence_depth
                cheek_front_voxels += int(np.count_nonzero(cheek > .5))
                m = np.maximum(m, cheek)
                # The hair guards do not apply inside the face mask.
                guard = m < .5
            if eye_extra is not None:
                eye_area_voxels += widened_visible(points, front, tolerance, eye_extra)
            side_samples = {name: view_samples(points, views[name], tolerance, warp=views[name].get('warp')) for name in others}
            # Side/back views that see a voxel well and find it dark vote "hair". Where the front image shows
            # skin there (geometry/image mismatch, e.g. a hair lock beside the face), the front yields to them.
            override = np.zeros(len(sel), dtype=bool)
            if others:
                votes = {name: (side_samples[name][0] >= HAIR_VOTE_WEIGHT) & dark_like(side_samples[name][1])
                         for name in others}
                hair_vote = np.zeros(len(sel), dtype=bool)
                for vote in votes.values():
                    hair_vote |= vote
                override = hair_vote & (w_front > 0) & (claim_front < 1.) & skin_like(rgb_front) & guard
                if override.any():
                    hair_vote_overrides += int(override.sum())
                    for name in others:
                        hair_votes[name] += int((votes[name] & override).sum())
                    w_front = np.where(override, 0., w_front).astype(np.float32)
                    claim_front = np.where(override, 0., claim_front).astype(np.float32)
            bad = (w_front > 0) & hair_reject(rgb_front, native) & (facing_front < FRONT_HAIR_FACING) & guard
            rejected['front'] += int(bad.sum())
            w_front = np.where(bad, 0., w_front).astype(np.float32)
            if face is not None:
                # Inside the face mask the front view paints from the aligned colour position, weighted by its alpha.
                # Paint-through: voxels just behind the nearest front surface (lash/lid walls, strand edges) paint too.
                presence = np.maximum(visible_front.astype(np.float32), presence_depth)
                w_face = presence * sample_grid(front['alpha'], xy_colour[:, 0], xy_colour[:, 1]) * strength
                front_xy = view_coords(points, front['direction'], up=UP)[:, :2] * front['scale'] + front['offset']
                w_face *= hair_sample_weight(front, front_xy, xy_colour, rgb_front)
                # Ordinary-rule front weight. The face blend happens after the side views (face_view_blend).
                a_front = w_front
                # Darkness agreement veto in the zone; the face weight w_face is not touched.
                front_veto = zone * (1. - cheek) * (1. - agreement_samples(points, front))
                vetoed = (a_front > 0) & (front_veto > .5)
                a_front = a_front * (1. - front_veto)
                face_voxels += int(((m > .5) & (presence > 0)).sum())
                face_core = m > .5
                through_voxels += int((face_core & ~visible_front & (presence_depth > 0)).sum())
                known = face_core & np.isfinite(depth_terms[0])
                hidden_hist += np.bincount(np.searchsorted(HIDDEN_BIN_EDGES, depth_terms[0][known] * voxels.resolution, side='right'),
                                           minlength=len(HIDDEN_BIN_KEYS))
            keep = np.ones(len(sel), dtype=np.float32)
            weight_sum = np.zeros(len(sel), dtype=np.float32)
            colour_sum = np.zeros((len(sel), 3), dtype=np.float32)
            side_guarded = []
            for name in others:
                w_side, rgb_side, _, facing_side = side_samples[name]
                if face is None:
                    # Where the front view claims the surface, side views only paint the remainder.
                    w_side = w_side * (1. - claim_front)
                # A dark sample on an overridden voxel is the hair evidence itself, not a hair/skin mix-up.
                bad = (w_side > 0) & hair_reject(rgb_side, native) & ~(override & dark_like(rgb_side))
                feature = np.zeros(len(sel), dtype=np.float32)
                if face is not None and views[name].get('features') is not None:
                    projected = view_coords(points, views[name]['direction'], up=UP)
                    xy = projected[:, :2] * views[name]['scale'] + views[name]['offset']
                    feature = sample_grid(views[name]['features'], xy[:, 0], xy[:, 1])
                    bad &= feature < .5
                rejected[name] += int(bad.sum())
                w_side = np.where(bad, 0., w_side).astype(np.float32)
                if face is not None:
                    side_veto = zone * (1. - agreement_samples(points, views[name])) * (1. - feature)
                    vetoed |= (w_side > 0) & (side_veto > .5)
                    w_side = w_side * (1. - side_veto)
                counts[name] += int((w_side > 0).sum())
                if face is None:
                    keep *= 1. - w_side
                    weight_sum += w_side
                    colour_sum += w_side[:, None] * rgb_side
                else:
                    side_guarded.append((w_side, facing_side, rgb_side))
            if face is None:
                side_weight = 1. - keep
                side_colour = colour_sum / np.maximum(weight_sum, 1e-6)[:, None]
            else:
                # Face alignment changes front sampling, not ownership of the body or face.
                aligned_cover = np.zeros(len(sel), dtype=np.float32)
                for name, (weight, _, _) in zip(others, side_guarded):
                    if views[name].get('warp') is not None:
                        aligned_cover = np.maximum(aligned_cover, weight)
                blend_mask = m * (1. - aligned_cover * (1. - smoothstep((facing_front - .2) / .55)))
                w_front, side_weight, side_colour = face_view_blend(blend_mask, presence, w_face, a_front, claim_front, side_guarded)
                side_total = sum((w for w, _, _ in side_guarded), np.zeros(len(sel), dtype=np.float32))
                side_blocked += int(((side_total > 0) & (m * presence > .5)).sum())
                agreement_vetoed += int(vetoed.sum())
            counts['front'] += int((w_front > 0).sum())
            active = (w_front > 0) | (side_weight > 0)
            if active.any():
                target = torch.as_tensor(sel[active], device=colors.device, dtype=torch.long)

                def to_tensor(values):
                    return torch.as_tensor(values, device=colors.device, dtype=colors.dtype)

                blend_front = to_tensor(w_front[active, None])
                blend_side = to_tensor(side_weight[active, None])
                side_rgb = to_tensor(side_colour[active])
                front_rgb = to_tensor(rgb_front[active])
                native_t = colors[target, :3]
                side_mix = native_t * (1 - blend_side) + side_rgb * blend_side
                colors[target, :3] = side_mix * (1 - blend_front) + front_rgb * blend_front
                changed += int(active.sum())
            if tone is not None:
                # The native share left in the face zone is tone-matched to the front image (face mode only).
                remaining = zone * (1. - w_front) * (1. - side_weight)
                toned = remaining > 0
                if toned.any():
                    native_zone = native[toned]
                    goal = tone_apply(tone, native_zone)
                    shift = remaining[toned, None] * (goal - native_zone)
                    index = torch.as_tensor(sel[toned], device=colors.device, dtype=torch.long)
                    colors[index, :3] = colors[index, :3] + torch.as_tensor(shift, device=colors.device, dtype=colors.dtype)
                    changed += int((toned & ~active).sum())
            if eye_skin is not None and strength > 0:
                _, donor, _, facing, visible, xy = view_samples(points, front, tolerance,
                    warp=None if face is None else face['warp'], sample_all=True, full=True, extra_tolerance=eye_extra)
                current = colors[sel_index, :3].detach().cpu().float().numpy()
                cleaned, n_cleaned = clean_eye_skin(current, donor, xy, visible, facing, eye_skin, strength)
                if n_cleaned:
                    colors[sel_index, :3] = torch.as_tensor(cleaned, device=colors.device, dtype=colors.dtype)
                skin_cleaned += n_cleaned
        preview = front['preview']
        if bases is not None and face is not None:
            comparison = alignment_comparison(views)
            if comparison is not None:
                preview = comparison
        previews.append(torch.from_numpy(preview.astype(np.float32)))
        coverage_map = front['weights']
        if face is not None:
            coverage_map = np.maximum(front['weights'], to_raster(face['mask'], front) * np.isfinite(front['depth']))
        coverage.append(torch.from_numpy(coverage_map.astype(np.float32)))
        reports.append({'version': '9.9', 'batch': batch, 'painted_voxels': changed, 'total_voxels': len(indices),
                        'hair_vote_overrides': hair_vote_overrides, 'eye_area_voxels': eye_area_voxels,
                        'front_axis': front_axis, 'scale': float(front['scale']), 'offset': front['offset'].tolist(),
                        'material_channels_preserved': True, 'semantic_hair_protection': face is not None,
                        'facing': 'face-normal |n.d|, gaussian 1.5px', 'background_threshold': front['background_threshold'],
                        'facing_start': facing_start, 'facing_full': facing_full,
                        'edge_guard_pixels': edge_guard_pixels,
                        'front_claim_ramp': list(CLAIM_RAMP), 'edge_depth_gap_voxels': EDGE_DEPTH_GAP_VOXELS,
                        'views': {name: {'painted_voxels': counts[name], 'scale': float(view['scale']),
                                         'offset': view['offset'].tolist(),
                                         'background_threshold': view['background_threshold'],
                                         'hair_guard_rejected': rejected[name],
                                         'hair_votes': hair_votes[name]}
                                  for name, view in views.items()}})
        if bases is not None:
            uv = mesh.uvs[batch, :nv].detach().cpu().float().numpy()
            texture, painted_texels, uv_stats = paint_uv(
                verts, faces, uv, front['image'], front['alpha'], bases[min(batch, len(bases) - 1)],
                front['direction'], front['scale'], front['offset'], front['raster_scale'],
                front['depth'], strength, feather_pixels, min(tolerance, 2. * voxel_size) if face is not None else tolerance, views, face)
            textures.append(torch.from_numpy(texture))
            reports[-1]['painted_texels'] = painted_texels
            reports[-1]['uv_coverage'] = uv_stats
            reports[-1]['uv_visibility'] = 'nearest surface triangle neighbourhood across UV seams' if face is not None else 'signed front surface'
            reports[-1]['uv_detail'] = 'frontal face/neck plus semantic multiview hair/face and registered ears' if face is not None else 'front projection'
            reports[-1]['semantic_skin'] = {name: view.get('native_parts') is not None and view.get('reference_parts') is not None for name, view in views.items() if name != 'back'}
            reports[-1]['semantic_ear_alignment'] = {name: len(view.get('ear_warps', [])) for name, view in views.items() if name != 'back'}
            reports[-1]['ear_registration'] = {name: [{'native_centre': mapping['source']['centre'].tolist(), 'native_size': mapping['source']['size'].tolist(), 'reference_centre': mapping['target'].tolist(), 'scale': mapping['scale'].tolist(), 'native_crop_box': view['native_parts']['box'].tolist(), 'native_crop_side': view['native_parts']['side'], 'reference_crop_box': view['reference_parts']['box'].tolist(), 'reference_crop_side': view['reference_parts']['side']} for mapping in view.get('ear_warps', [])] for name, view in views.items() if name != 'back'}
            reports[-1]['semantic_ear_sources'] = {name: [mapping['source'].get('method', 'native ear class') for mapping in view.get('ear_warps', [])] for name, view in views.items() if name != 'back'}
            reports[-1]['portrait_protection'] = {name: view.get('native_parts', {}).get('portrait_used', False) for name, view in views.items() if view.get('native_parts') is not None}
            reports[-1]['ear_detection'] = {name: {'native_peak': float(view['native_parts']['ear'].max()), 'reference_peak': float(view['reference_parts']['ear'].max()), 'native_regions': len(ear_regions(view['native_parts'])), 'reference_regions': len(ear_regions(view['reference_parts']))} for name, view in views.items() if view.get('native_parts') is not None and view.get('reference_parts') is not None}
        eye_report['skin_cleanup'] = {'enabled': bool(eye_skin_cleanup and eye_fix), 'changed_voxels': skin_cleaned, 'reason': skin_reason, 'stage': 'voxel RGB before baking'}
        reports[-1]['eye_fix'] = eye_report
        if face is not None:
            face_report.update(cheek_front_voxels=cheek_front_voxels, cheek_blend='reference skin, soft oval boundary; voxel RGB before bake',
                               face_voxels=face_voxels, side_blocked_voxels=side_blocked, through_voxels=through_voxels,
                               hidden_depth_hist={key: int(n) for key, n in zip(HIDDEN_BIN_KEYS, hidden_hist)},
                               through_band_voxels=round(face['through'] * voxels.resolution, 1), agreement_vetoed=agreement_vetoed)
        reports[-1]['face_mode'] = face_report
        progress.update(1)
    # Image/mask batches must have a common preview size when source aspect ratios vary.
    ph, pw = previews[0].shape[:2]
    mh, mw = coverage[0].shape[:2]
    for i in range(1, len(previews)):
        if previews[i].shape[:2] != (ph, pw):
            previews[i] = torch.nn.functional.interpolate(previews[i].permute(2, 0, 1)[None], (ph, pw), mode='bilinear', align_corners=False)[0].permute(1, 2, 0)
        if coverage[i].shape[:2] != (mh, mw):
            coverage[i] = torch.nn.functional.interpolate(coverage[i][None, None], (mh, mw), mode='bilinear', align_corners=False)[0, 0]
    mesh_out = mesh
    if eye_vertices is not None:
        # Shallow copy: faces, UVs and other attributes are shared; normals/tangents are recomputed downstream.
        mesh_out = copy.copy(mesh)
        mesh_out.vertices = eye_vertices
        for attr in ('normals', 'tangents'):
            if getattr(mesh_out, attr, None) is not None:
                setattr(mesh_out, attr, None)
    if material_weights:
        mesh_out = copy.copy(mesh_out)
        mesh_out.material = dict(mesh_out.material or {})
        padded = np.zeros(tuple(mesh.vertices.shape[:2]), np.float32)
        for i, weights in enumerate(material_weights):
            padded[i, :len(weights)] = weights
            reports[i]['face_material_mask'] = {'vertices': int(np.count_nonzero(weights)), 'full_unlit_vertices': int(np.count_nonzero(weights >= .999)), 'source': 'visible front/profile semantic face regions'}
        mesh_out.material['unlit_vertex_weights'] = padded
    return (Types.VOXEL(voxels.data, colors, voxels.resolution), torch.stack(previews),
            torch.stack(coverage), json.dumps(reports, indent=2),
            torch.stack(textures) if textures else None, mesh_out)
