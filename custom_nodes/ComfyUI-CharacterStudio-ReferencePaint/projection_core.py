"""Multi-view texture projection from an approved four-view sheet. numpy only.

Coordinates are Blender's: Z up, the character faces -Y. Images are arrays with
row 0 at the top. Texture arrays use row 0 = v 1 (PNG order).

1. Each texel of a UV layout gets its 3D position and normal (UV rasterisation).
2. Each sheet panel is fitted to the mesh silhouette seen from its direction; the
   two side panels are matched to +X / -X by silhouette overlap.
3. Texels take a weighted blend of the panels that see them: weight is
   |normal . view|^sharpness, zero where occluded or outside the character.
4. Texels no panel sees well (coverage below a threshold) are gaps. They are
   filled from extra rendered views (inpainted by SDXL in the Studio) and finally
   by push-pull colour spreading, which also pads UV islands.
"""
import math

import numpy as np

DIRECTIONS = {'front': (0., 1., 0.), 'back': (0., -1., 0.), '+x': (-1., 0., 0.), '-x': (1., 0., 0.)}
UP = np.array([0., 0., 1.])


def normalise(v):
    v = np.asarray(v, dtype=np.float64)
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(length == 0, 1, length)


def basis(direction, up=None):
    d = normalise(direction)
    up = UP if up is None else normalise(up)
    if abs(float(np.dot(d, up))) > .99:
        up = np.array([0., 1., 0.])
    right = normalise(np.cross(d, up))
    return d, right, np.cross(right, d)


def view_coords(points, direction, up=None):
    """(u right, v down, depth away from the camera) for points seen along direction."""
    d, right, upv = basis(direction, up)
    return np.stack([points @ right, -(points @ upv), points @ d], axis=-1)


def vertex_normals(verts, tris):
    face = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    normals = np.zeros_like(verts)
    for corner in range(3):
        np.add.at(normals, tris[:, corner], face)
    return normalise(normals)


def rasterise(xy, depth, tris, width, height):
    """Per-pixel triangle id (-1 = empty), barycentrics and depth; nearest triangle wins.

    xy are pixel coordinates (x right, y down); pixel centres sit at +0.5.
    """
    if len(tris)>50000:
        from projection_raster import rasterise as dense_rasterise
        return dense_rasterise(xy,depth,tris,width,height)
    tri_id = np.full((height, width), -1, dtype=np.int32)
    bary = np.zeros((height, width, 3), dtype=np.float32)
    zbuf = np.full((height, width), np.inf, dtype=np.float32)
    corners = xy[tris]
    lo = np.floor(corners.min(axis=1) - .5).astype(int)
    hi = np.ceil(corners.max(axis=1) - .5).astype(int)
    for index in range(len(tris)):
        x0, y0 = max(lo[index, 0], 0), max(lo[index, 1], 0)
        x1, y1 = min(hi[index, 0], width - 1), min(hi[index, 1], height - 1)
        if x1 < x0 or y1 < y0:
            continue
        (ax, ay), (bx, by), (cx, cy) = corners[index]
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(area) < 1e-12:
            continue
        px, py = np.meshgrid(np.arange(x0, x1 + 1) + .5, np.arange(y0, y1 + 1) + .5)
        w0 = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / area
        w1 = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / area
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue
        z = w0 * depth[tris[index, 0]] + w1 * depth[tris[index, 1]] + w2 * depth[tris[index, 2]]
        region = zbuf[y0:y1 + 1, x0:x1 + 1]
        write = inside & (z < region)
        if not write.any():
            continue
        region[write] = z[write]
        tri_id[y0:y1 + 1, x0:x1 + 1][write] = index
        bary[y0:y1 + 1, x0:x1 + 1][write] = np.stack([w0, w1, w2], axis=-1)[write]
    return tri_id, bary, zbuf


def texel_surface(verts, tris, uvs, size, vnormals=None, vertex_priority=None):
    """UV-rasterise: per texel triangle id, 3D position and normal (texture row 0 = v 1).

    vnormals: smooth per-vertex normals; pass them when verts are split per corner.
    """
    xy = np.stack([uvs[:, 0] * size, (1 - uvs[:, 1]) * size], axis=-1)
    depth=np.zeros(len(uvs)) if vertex_priority is None else np.asarray(vertex_priority)
    tri_id, bary, _ = rasterise(xy, depth, tris, size, size)
    covered = tri_id >= 0
    ids = tri_id[covered]
    weights = bary[covered][..., None]
    positions = np.zeros((size, size, 3), dtype=np.float32)
    normals = np.zeros((size, size, 3), dtype=np.float32)
    vnormals = vertex_normals(verts, tris) if vnormals is None else vnormals
    positions[covered] = (weights * verts[tris[ids]]).sum(axis=1)
    normals[covered] = normalise((weights * vnormals[tris[ids]]).sum(axis=1))
    return {'covered': covered, 'positions': positions, 'normals': normals}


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
    """Character pixels on a white (or transparent) background.

    Only near-white pixels connected to the image border are background, so light
    clothing inside the silhouette (cream linen, white shirts) stays character.
    """
    rgb = image[..., :3].astype(np.float32)
    white = rgb.min(axis=-1) >= threshold
    if image.shape[-1] == 4:
        white |= image[..., 3] <= 127
    height, width = white.shape
    # Coarse flood fill first (blocks that are entirely white), then refine at full size.
    h, w = height // factor, width // factor
    blocks = white[:h * factor, :w * factor].reshape(h, factor, w, factor).all(axis=(1, 3))
    border = np.zeros_like(blocks);border[0] = border[-1] = True;border[:, 0] = border[:, -1] = True
    coarse = _grow_within(border, blocks)
    seed = np.zeros_like(white)
    seed[:h * factor, :w * factor] = np.repeat(np.repeat(coarse, factor, 0), factor, 1)
    seed[0] = seed[-1] = True;seed[:, 0] = seed[:, -1] = True
    return ~_grow_within(seed, white)


def bbox(mask, minimum=2):
    rows = np.where(mask.sum(axis=1) >= minimum)[0]
    cols = np.where(mask.sum(axis=0) >= minimum)[0]
    if not len(rows) or not len(cols):
        raise ValueError('A sheet panel has no character on it')
    return cols[0], rows[0], cols[-1] + 1, rows[-1] + 1


def silhouette(verts, tris, direction, grid=256, up=None):
    """Mesh silhouette in view coordinates on a square grid, with its frame."""
    coords = view_coords(verts, direction, up)
    lo, hi = coords[:, :2].min(axis=0), coords[:, :2].max(axis=0)
    extent = float((hi - lo).max()) * 1.02
    centre = (lo + hi) / 2
    scale = grid / extent
    xy = (coords[:, :2] - centre) * scale + grid / 2
    tri_id, _, _ = rasterise(xy, coords[:, 2], tris, grid, grid)
    return tri_id >= 0, centre, scale, lo, hi


def fit_panel(mask, verts, tris, direction, search=True):
    """Map from view coordinates to panel pixels: pixel = coord * scale + offset.

    Height sets the scale, bounding-box centres the position; a small search then
    maximises silhouette overlap (IoU). Returns (scale, offset (2,), iou).
    """
    sil, centre, sil_scale, lo, hi = silhouette(verts, tris, direction)
    x0, y0, x1, y1 = bbox(mask)
    scale = (y1 - y0) / float(hi[1] - lo[1])
    offset = np.array([(x0 + x1) / 2, (y0 + y1) / 2]) - (lo + hi) / 2 * scale
    # Compare on a coarse grid: panel pixels -> view coords -> silhouette grid.
    step = max(1, mask.shape[0] // 256)
    small = mask[::step, ::step]
    py, px = np.mgrid[0:small.shape[0], 0:small.shape[1]]
    px = (px + .5) * step
    py = (py + .5) * step

    def iou(s, o):
        u = (px - o[0]) / s
        v = (py - o[1]) / s
        gx = np.floor((u - centre[0]) * sil_scale + sil.shape[1] / 2).astype(int)
        gy = np.floor((v - centre[1]) * sil_scale + sil.shape[0] / 2).astype(int)
        valid = (gx >= 0) & (gx < sil.shape[1]) & (gy >= 0) & (gy < sil.shape[0])
        mesh = np.zeros_like(small)
        mesh[valid] = sil[gy[valid], gx[valid]]
        union = (mesh | small).sum()
        return (mesh & small).sum() / union if union else 0.

    best = (iou(scale, offset), scale, offset)
    if search:
        span = (y1 - y0) * .03
        for factor in [.97, .985, 1., 1.015, 1.03]:
            for dx in np.linspace(-span, span, 5):
                for dy in np.linspace(-span, span, 5):
                    s = scale * factor
                    o = np.array([(x0 + x1) / 2, (y0 + y1) / 2]) - (lo + hi) / 2 * s + [dx, dy]
                    value = iou(s, o)
                    if value > best[0]:
                        best = (value, s, o)
    return best[1], best[2], best[0]


def character_columns(mask, count=4, gap=4):
    """Column ranges of the characters on a sheet, found from empty columns between them.

    Sheets are not always split into exact quarters: an outstretched hand can cross
    into the neighbouring panel. Runs separated by >= gap empty columns are merged,
    smallest first into their nearest neighbour, until count remain.
    """
    filled = mask.sum(axis=0) >= 2
    runs, start, empty, end = [], None, 0, 0
    for x, value in enumerate(filled):
        if value:
            if start is None:
                start = x
            empty, end = 0, x
        elif start is not None:
            empty += 1
            if empty >= gap:
                runs.append([start, end + 1]);start = None
    if start is not None:
        runs.append([start, end + 1])
    if len(runs) < count:
        raise ValueError(f'Found {len(runs)} characters on the four-view sheet; expected {count}')
    weight = lambda run: int(mask[:, run[0]:run[1]].sum())
    while len(runs) > count:
        index = min(range(len(runs)), key=lambda i: weight(runs[i]))
        neighbours = [i for i in (index - 1, index + 1) if 0 <= i < len(runs)]
        other = min(neighbours, key=lambda i: min(abs(runs[i][1] - runs[index][0]), abs(runs[index][1] - runs[i][0])))
        runs[other] = [min(runs[other][0], runs[index][0]), max(runs[other][1], runs[index][1])]
        runs.pop(index)
    return runs


def plan_sheet(sheet, verts, tris):
    """Find the four characters and fit each to a camera direction.

    Left to right: front, a side, back, the other side. The sides are matched to
    +X / -X by whichever pairing overlaps the mesh silhouettes better.
    """
    full = panel_mask(sheet)
    masks = []
    for x0, x1 in character_columns(full):
        mask = np.zeros_like(full)
        mask[:, x0:x1] = full[:, x0:x1]
        masks.append(mask)
    views = []
    for index, name in [(0, 'front'), (2, 'back')]:
        scale, offset, score = fit_panel(masks[index], verts, tris, DIRECTIONS[name])
        views.append({'panel': index, 'name': name, 'direction': DIRECTIONS[name], 'scale': scale, 'offset': offset, 'iou': score})
    pairings = []
    for first, second in [('+x', '-x'), ('-x', '+x')]:
        a = fit_panel(masks[1], verts, tris, DIRECTIONS[first])
        b = fit_panel(masks[3], verts, tris, DIRECTIONS[second])
        pairings.append((a[2] + b[2], first, second, a, b))
    _, first, second, a, b = max(pairings, key=lambda item: item[0])
    for index, name, fit in [(1, first, a), (3, second, b)]:
        views.append({'panel': index, 'name': 'side ' + name, 'direction': DIRECTIONS[name], 'scale': fit[0], 'offset': fit[1], 'iou': fit[2]})
    return sorted(views, key=lambda view: view['panel']), masks


def sample(image, x, y):
    """Bilinear sample of an (H, W, C) image at float pixel coordinates."""
    height, width = image.shape[:2]
    x = np.clip(x - .5, 0, width - 1.001)
    y = np.clip(y - .5, 0, height - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    img = image.astype(np.float32)
    top = img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx
    bottom = img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bottom * fy


def erode(mask, radius):
    out = mask.copy()
    for _ in range(radius):
        shrunk = out.copy()
        shrunk[1:] &= out[:-1]
        shrunk[:-1] &= out[1:]
        shrunk[:, 1:] &= out[:, :-1]
        shrunk[:, :-1] &= out[:, 1:]
        out = shrunk
    return out


def dilate(mask, radius):
    return ~erode(~mask, radius)


def depth_buffer(verts, tris, direction, scale, offset, width, height, up=None):
    coords = view_coords(verts, direction, up)
    xy = coords[:, :2] * scale + offset
    return rasterise(xy, coords[:, 2], tris, width, height)


def project_views(surface, verts, tris, views, sharpness=3., depth_tolerance=.012, up=None):
    """Weighted colour, total weight and coverage per texel from fitted views.

    views: dicts with direction, scale, offset, image (H, W, 3/4 uint8/float) and
    optional mask (H, W bool) of usable pixels. Coverage is the best single-view
    facing factor of a visible, unmasked texel (0..1).
    """
    covered = surface['covered']
    positions, normals = surface['positions'][covered], surface['normals'][covered]
    extent = float(np.ptp(verts, axis=0).max())
    colour = np.zeros((len(positions), 3), dtype=np.float64)
    weight = np.zeros(len(positions), dtype=np.float64)
    coverage = np.zeros(len(positions), dtype=np.float64)
    for view in views:
        image = view['image']
        height, width = image.shape[:2]
        _, _, zbuf = depth_buffer(verts, tris, view['direction'], view['scale'], view['offset'], width, height, view.get('up', up))
        coords = view_coords(positions, view['direction'], view.get('up', up))
        x = coords[:, 0] * view['scale'] + view['offset'][0]
        y = coords[:, 1] * view['scale'] + view['offset'][1]
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        xi = np.clip(x.astype(int), 0, width - 1)
        yi = np.clip(y.astype(int), 0, height - 1)
        # Visible when no surface in this view is meaningfully closer (3x3 nearest).
        nearest = np.full(len(positions), np.inf)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nearest = np.minimum(nearest, zbuf[np.clip(yi + dy, 0, height - 1), np.clip(xi + dx, 0, width - 1)])
        visible = inside & (coords[:, 2] <= nearest + depth_tolerance * extent)
        usable = view.get('mask')
        if usable is not None:
            visible &= usable[yi, xi]
        facing = np.abs(normals @ normalise(view['direction']))
        w = np.where(visible, facing ** sharpness, 0.)
        if view.get('opacity') is not None:w*=sample(view['opacity'][...,None],x,y)[:,0]
        if not w.any():
            continue
        colour += w[:, None] * sample(image[..., :3], x, y)
        weight += w
        coverage = np.maximum(coverage, np.where(visible, facing, 0.))
    full = lambda values, fill: _scatter(covered, values, fill)
    rgb = np.where(weight[:, None] > 0, colour / np.maximum(weight, 1e-9)[:, None], 0)
    return full(rgb.astype(np.float32), 0.), full(weight.astype(np.float32), 0.), full(coverage.astype(np.float32), 0.)


def _scatter(covered, values, fill):
    shape = covered.shape + values.shape[1:]
    out = np.full(shape, fill, dtype=values.dtype)
    out[covered] = values
    return out


def sheet_views(sheet, verts, tris, edge=3):
    """Fitted sheet views with each character's mask (eroded to skip the white rim)."""
    views, masks = plan_sheet(sheet, verts, tris)
    for view in views:
        view['image'] = sheet
        view['mask'] = erode(masks[view['panel']], edge)
    return views


def push_pull(colour, valid):
    """Fill invalid texels from valid neighbours across a mip pyramid (also pads UV islands)."""
    levels = []
    c = np.where(valid[..., None], colour, 0).astype(np.float64)
    w = valid.astype(np.float64)
    while min(c.shape[:2]) > 1:
        levels.append((c, w))
        h, wd = c.shape[0] // 2 * 2, c.shape[1] // 2 * 2
        cc = c[:h, :wd].reshape(h // 2, 2, wd // 2, 2, -1)
        ww = w[:h, :wd].reshape(h // 2, 2, wd // 2, 2)
        w2 = ww.sum(axis=(1, 3))
        c2 = (cc * ww[..., None]).sum(axis=(1, 3)) / np.maximum(w2, 1e-9)[..., None]
        c, w = c2, np.minimum(w2, 1)
    filled = c
    for c, w in reversed(levels):
        up = np.repeat(np.repeat(filled, 2, axis=0), 2, axis=1)
        up = np.pad(up, ((0, c.shape[0] - up.shape[0]), (0, c.shape[1] - up.shape[1]), (0, 0)), mode='edge')
        filled = np.where(w[..., None] > 0, c * w[..., None] + up * (1 - w[..., None]), up)
    return filled.astype(np.float32)


def smoothstep(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


FILL_DIRECTIONS = [
    ('top', (0., 0., -1.), (0., 1., 0.)), ('below', (0., 0., 1.), (0., 1., 0.)),
    ('front-left', (.68, .68, -.27), None), ('front-right', (-.68, .68, -.27), None),
    ('back-left', (.68, -.68, -.27), None), ('back-right', (-.68, -.68, -.27), None),
]


def frame_view(verts, direction, up, size, margin=.06):
    coords = view_coords(verts, direction, up)
    lo, hi = coords[:, :2].min(axis=0), coords[:, :2].max(axis=0)
    scale = size * (1 - 2 * margin) / float((hi - lo).max())
    offset = np.array([size / 2, size / 2]) - (lo + hi) / 2 * scale
    return scale, offset


def render_view(verts, tris, uvs, texture, direction, scale, offset, size, up=None, gap=None, background=255.):
    """Render the textured mesh; also return the gap mask (texels flagged in gap) and mesh mask."""
    tri_id, bary, _ = depth_buffer(verts, tris, direction, scale, offset, size, size, up)
    hit = tri_id >= 0
    uv = (bary[hit][..., None] * uvs[tris[tri_id[hit]]]).sum(axis=1)
    tx = uv[:, 0] * texture.shape[1]
    ty = (1 - uv[:, 1]) * texture.shape[0]
    image = np.full((size, size, 3), background, dtype=np.float32)
    image[hit] = sample(texture, tx, ty)
    holes = np.zeros((size, size), dtype=bool)
    if gap is not None:
        gi = np.clip(ty.astype(int), 0, gap.shape[0] - 1)
        gj = np.clip(tx.astype(int), 0, gap.shape[1] - 1)
        holes[hit] = gap[gi, gj]
    return image, holes, hit


def fill_views(verts, tris, uvs, texture, gap, size=1024, minimum_pixels=400):
    """Views (and their inpaint masks) that show the most gap texels. Drops views with little gap."""
    out = []
    for name, direction, up in FILL_DIRECTIONS:
        scale, offset = frame_view(verts, direction, up, size)
        image, holes, hit = render_view(verts, tris, uvs, texture, direction, scale, offset, size, up, gap)
        if holes.sum() < minimum_pixels:
            continue
        out.append({'name': name, 'direction': direction, 'up': up, 'scale': scale, 'offset': offset,
                    'image': image, 'mask': dilate(holes, 6) & dilate(hit, 2), 'mesh': hit})
    return out


def _blur3(grid):
    out = grid.copy()
    for axis in range(3):
        out = (np.roll(out, 1, axis) + out + np.roll(out, -1, axis)) / 3
    return out


def _trilinear(grid, points):
    res = grid.shape[0]
    p = np.clip(points * res - .5, 0, res - 1.001)
    i = np.floor(p).astype(int);f = p - i
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out = out + w[:, None] * grid[np.minimum(i[:, 0] + dx, res - 1), np.minimum(i[:, 1] + dy, res - 1), np.minimum(i[:, 2] + dz, res - 1)]
    return out


def spatial_fill(points, colours, weights, queries, resolution=128):
    """Colour at query points from nearby weighted points in 3D (smooth voxel push-pull).

    Unlike spreading across the UV layout, this follows the surface: the top of an
    arm takes the colour of the same arm's sides. Empty voxels are filled from
    blurred coarser levels and the result is sampled trilinearly, so it has no blocks.
    """
    lo = points.min(axis=0) - 1e-6
    size = float((np.maximum(points.max(axis=0), queries.max(axis=0)) - np.minimum(lo, queries.min(axis=0))).max()) * 1.01
    lo = np.minimum(lo, queries.min(axis=0))
    res = resolution
    idx = np.clip(((points - lo) / size * res).astype(int), 0, res - 1)
    flat = (idx[:, 0] * res + idx[:, 1]) * res + idx[:, 2]
    csum = np.zeros((res ** 3, 3));wsum = np.zeros(res ** 3)
    np.add.at(csum, flat, colours * weights[:, None]);np.add.at(wsum, flat, weights)
    levels = [(csum.reshape(res, res, res, 3), wsum.reshape(res, res, res))]
    while res > 1:
        c, w = levels[-1]
        res //= 2
        levels.append((c.reshape(res, 2, res, 2, res, 2, 3).sum(axis=(1, 3, 5)), w.reshape(res, 2, res, 2, res, 2).sum(axis=(1, 3, 5))))
    c, w = levels[-1]
    filled = c / np.maximum(w, 1e-9)[..., None]
    for c, w in reversed(levels[:-1]):
        up = _blur3(np.repeat(np.repeat(np.repeat(filled, 2, 0), 2, 1), 2, 2))
        known = (w > 0)[..., None]
        filled = np.where(known, c / np.maximum(w, 1e-9)[..., None], up)
    return _trilinear(_blur3(filled), (queries - lo) / size)


def combine(projected, weight, coverage, covered, positions, fill_colour=None, fill_weight=None, low=.22, high=.42, fallback_colour=None):
    """Final albedo: sheet projection where well covered, gap fill elsewhere, UV padding.

    Gap fill is the inpainted extra views when given, otherwise 3D colour spreading
    from confidently covered texels. The two blend smoothly by coverage.
    """
    alpha = smoothstep(coverage, low, high)
    if fallback_colour is not None:
        if fallback_colour.shape != projected.shape or not np.isfinite(fallback_colour).all():
            raise ValueError('Approved gap texture must match the projection atlas and contain finite colours')
        # Visible texels keep pure projection; unseen texels keep pure Approved.
        # Blend only the narrow low-confidence boundary to avoid a hard seam.
        alpha = np.where(weight > 0, alpha, 0.)[..., None]
        return push_pull(alpha * projected + (1 - alpha) * fallback_colour, covered)
    confident = covered & (weight > 0) & (alpha >= .999)
    gaps = covered & (alpha < .999)
    colour = projected.copy()
    if gaps.any() and confident.any():
        stride = max(1, int(confident.sum() // 400000))
        source = np.flatnonzero(confident.ravel())[::stride]
        flat_positions = positions.reshape(-1, 3)
        flat_colour = projected.reshape(-1, 3)
        fill = np.zeros_like(projected)
        fill.reshape(-1, 3)[gaps.ravel()] = spatial_fill(flat_positions[source], flat_colour[source], np.ones(len(source)), flat_positions[gaps.ravel()])
        if fill_colour is not None:
            ai = gaps & (fill_weight > 0)
            fill[ai] = fill_colour[ai]
        a = np.where(weight > 0, alpha, 0.)[..., None]
        colour = np.where(gaps[..., None], a * projected + (1 - a) * fill, projected)
    return push_pull(colour, covered)
