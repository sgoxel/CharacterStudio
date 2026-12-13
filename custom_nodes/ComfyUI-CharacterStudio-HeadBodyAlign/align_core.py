"""Head-on-body placement and GLB merge (Character Studio Stage 5, without Blender).

Axes are glTF: x right, y up, z front. The automatic placement is the Character Studio one
(cropped_trellis_assemble.py), ported from Blender to numpy:
- reference pixels -> body units from T-pose landmarks found in the reference and in the body mesh: feet and the arm
  line (vertical scale), fingertip span (horizontal);
- head size and front position from the face: eyes, nose, mouth and chin found (MediaPipe) on a front render of the
  head mesh are fitted onto the same points of the reference (least squares, uniform scale). Without face landmarks:
  head size from its front silhouette area against the reference head mask area, moved to the mask centroid;
- depth: the front of the head's neck base lines up with the front of the body at the neck cut (or at the body's top,
  if the body ends below the cut);
- the head sinks just enough (4% of the head size, at most 8%) for its neck base to overlap the collar.
Manual adjustment on top of it (the Studio Stage 5 controls): move x / y / z in mm and uniform scale in % about the
head centre. Head and body stay separate parts in one GLB; nothing is cut, bridged or made watertight.
"""
import copy
import json
import struct

import numpy as np
from PIL import Image

try:
    from . import glb_data as glb
except ImportError:  # run outside the package (tests)
    import glb_data as glb


def positions(model, binary):
    """World positions of every mesh primitive (node TRS / matrix applied), one array."""
    out = []

    def visit(index, parent):
        node = model['nodes'][index]
        local = node_matrix(node)
        world = parent@local
        if 'mesh' in node:
            for part in model['meshes'][node['mesh']]['primitives']:
                v = glb.accessor(model, binary, part['attributes']['POSITION']).astype(np.float64)
                out.append(v@world[:3, :3].T+world[:3, 3])
        for child in node.get('children', []): visit(child, world)
    for index in model['scenes'][model.get('scene', 0)]['nodes']: visit(index, np.eye(4))
    return np.concatenate(out)


def node_matrix(node):
    if 'matrix' in node: return np.array(node['matrix'], float).reshape(4, 4).T
    x, y, z, w = node.get('rotation', [0, 0, 0, 1])
    r = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                  [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                  [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    m = np.eye(4); m[:3, :3] = r@np.diag(node.get('scale', [1, 1, 1])); m[:3, 3] = node.get('translation', [0, 0, 0])
    return m


def silhouette(p, cells=400):
    """Front (x, y) silhouette area and centroid of a point set, splatted on a grid (as in Character Studio)."""
    lo, hi = p[:, [0, 1]].min(0), p[:, [0, 1]].max(0); size = float(max(hi-lo))/cells
    g = np.zeros((cells+3, cells+3), bool); ij = ((p[:, [0, 1]]-lo)/size).astype(int)+1
    g[ij[:, 0], ij[:, 1]] = True
    g = g | np.roll(g, 1, 0) | np.roll(g, -1, 0) | np.roll(g, 1, 1) | np.roll(g, -1, 1)  # close splat gaps
    ii, jj = np.where(g)
    return len(ii)*size*size, lo+(np.c_[ii, jj].mean(0)-1+.5)*size


# --- Face landmarks ------------------------------------------------------------------------------------------------
FIT_KEYS = ['eye_l', 'eye_r', 'eye_in_l', 'eye_in_r', 'eye_out_l', 'eye_out_r', 'nose_tip', 'subnasale',
            'lip_center', 'mouth_l', 'mouth_r', 'chin']
FACE_LANDMARKS = {'forehead': 10, 'eye_l': 468, 'eye_r': 473, 'eye_in_l': 133, 'eye_in_r': 362, 'eye_out_l': 33,
                  'eye_out_r': 263, 'sellion': 168, 'nose_tip': 1, 'subnasale': 2, 'lip_center': 13,
                  'mouth_l': 61, 'mouth_r': 291, 'chin': 152}


def colours(model, binary):
    """Base colour of every vertex (texture sampled at its UV, else vertex colour, else grey), in positions() order."""
    import io
    out = []

    def visit(index):
        node = model['nodes'][index]
        if 'mesh' in node:
            for part in model['meshes'][node['mesh']]['primitives']:
                a = part['attributes']; n = model['accessors'][a['POSITION']]['count']; c = None
                try:
                    tex = model['materials'][part['material']]['pbrMetallicRoughness']['baseColorTexture']['index']
                    img = np.asarray(Image.open(io.BytesIO(glb.image_bytes(model, binary, model['textures'][tex]['source']))).convert('RGB'))
                    uv = glb.accessor(model, binary, a['TEXCOORD_0']).astype(float)
                    x = np.clip((uv[:, 0] % 1)*img.shape[1], 0, img.shape[1]-1).astype(int)
                    y = np.clip((uv[:, 1] % 1)*img.shape[0], 0, img.shape[0]-1).astype(int)
                    c = img[y, x]
                except (KeyError, IndexError, ValueError, TypeError):
                    if 'COLOR_0' in a:
                        v = glb.accessor(model, binary, a['COLOR_0']).astype(float)[:, :3]
                        c = np.clip(v*(255 if v.max() <= 1.5 else 1), 0, 255).astype(np.uint8)
                out.append(c if c is not None else np.full((n, 3), 160, np.uint8))
        for child in node.get('children', []): visit(child)
    for index in model['scenes'][model.get('scene', 0)]['nodes']: visit(index)
    return np.concatenate(out)


def render_front(points, cols, size=1024):
    """Orthographic front view (camera on +z) on white; the front-most point wins. Returns image and the mapping."""
    lo, hi = points[:, :2].min(0), points[:, :2].max(0); span = float(max(hi-lo))*1.04
    centre = (lo+hi)/2; x0, y1 = centre[0]-span/2, centre[1]+span/2
    # Hidden points: a point splat shows the surface behind wherever the front surface has a gap between its points
    # (speckled faces on dense TRELLIS heads). Keep only points near the front-most depth of a coarse z-buffer.
    coarse = 256
    uc = np.clip(((points[:, 0]-x0)/span*coarse).astype(int), 0, coarse-1); vc = np.clip(((y1-points[:, 1])/span*coarse).astype(int), 0, coarse-1)
    front = np.full((coarse, coarse), -np.inf); np.maximum.at(front, (vc, uc), points[:, 2])
    visible = points[:, 2] >= front[vc, uc]-.01*span
    points, cols = points[visible], cols[visible]
    u = np.clip(((points[:, 0]-x0)/span*size).astype(int), 0, size-1); v = np.clip(((y1-points[:, 1])/span*size).astype(int), 0, size-1)
    order = np.argsort(points[:, 2])
    img = np.full((size, size, 3), 255, np.uint8); filled = np.zeros((size, size), bool)
    img[v[order], u[order]] = cols[order]; filled[v[order], u[order]] = True
    for _ in range(3):  # close sub-pixel gaps between points
        grow = filled.copy()
        for dy, dx in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            src = np.roll(np.roll(filled, dy, 0), dx, 1) & ~grow
            img[src] = np.roll(np.roll(img, dy, 0), dx, 1)[src]; grow |= src
        filled = grow
    return Image.fromarray(img), {'x0': x0, 'y1': y1, 'span': span, 'size': size}


def mesh_landmarks(dense, mapping):
    """Detected landmark pixels of the front render -> head mesh x, y."""
    k = mapping['span']/mapping['size']
    return {name: [mapping['x0']+dense[i][0]*k, mapping['y1']-dense[i][1]*k]
            for name, i in FACE_LANDMARKS.items() if i < len(dense)}


def fit_landmarks(mesh, reference, world):
    """Uniform scale s and x, y move so the mesh face landmarks land on the reference's (least squares)."""
    keys = [k for k in FIT_KEYS if k in mesh and k in reference]
    if len(keys) < 4: return None
    m = np.array([mesh[k] for k in keys], float); r = np.array([world(*reference[k]) for k in keys], float)
    mc, rc = m.mean(0), r.mean(0)
    s = float(((m-mc)*(r-rc)).sum()/((m-mc)**2).sum())
    # Width and height separately (eye spacing / mouth width vs eye-to-chin), kept within 15 % of the uniform fit.
    axis = np.clip(((m-mc)*(r-rc)).sum(0)/((m-mc)**2).sum(0), .85*s, 1.15*s)
    t = rc-axis*mc
    residual = np.sqrt(((m*axis+t-r)**2).sum(1))
    # Every landmark found on both sides, for comparison guides: reference in world x, y; mesh in the head's own x, y
    # (a viewer places it with the head transform: S*mesh + T).
    points = {k: {'reference': [float(v) for v in world(*reference[k])], 'mesh': [float(v) for v in mesh[k]]}
              for k in mesh if k in reference}
    return {'scale': s, 'scaleXY': axis.tolist(), 'xy': t.tolist(), 'keys': keys,
            'rms': float(np.sqrt((residual**2).mean())), 'max': float(residual.max()), 'points': points}


# --- Side reference ----------------------------------------------------------------------------------------------

def figure_mask(image, threshold=242):
    """Character mask excluding border-connected white/black or transparent background."""
    rgb=np.asarray(image.convert('RGB')).astype(np.int16)
    border=np.concatenate((rgb[0],rgb[-1],rgb[:,0],rgb[:,-1]))
    background=rgb.max(2)<=255-threshold if np.median(border,axis=0).max()<128 else rgb.min(2)>=threshold
    if 'A' in image.getbands():
        background |= np.asarray(image.getchannel('A'))<=127
    bg=np.zeros_like(background); bg[0]=background[0]; bg[-1]=background[-1]; bg[:,0]=background[:,0]; bg[:,-1]=background[:,-1]
    while True:
        g=bg.copy(); g[1:]|=bg[:-1]; g[:-1]|=bg[1:]; g[:,1:]|=bg[:,:-1]; g[:,:-1]|=bg[:,1:]; g&=background
        if (g==bg).all(): return ~bg
        bg=g

def splat(u,v,shape):
    m=np.zeros(shape,bool); ok=(u>=0)&(u<shape[1])&(v>=0)&(v<shape[0]); m[v[ok],u[ok]]=True
    m=m|np.roll(m,1,0)|np.roll(m,-1,0)|np.roll(m,1,1)|np.roll(m,-1,1); return m

def best_shift(a,b):
    """Integer shift (dy,dx) of a that best overlaps b (circular FFT cross-correlation)."""
    F=np.fft.rfft2(b.astype(np.float32))*np.conj(np.fft.rfft2(a.astype(np.float32)))
    c=np.fft.irfft2(F,s=b.shape); i=np.unravel_index(np.argmax(c),c.shape)
    dy,dx=[x if x<=s//2 else x-s for x,s in zip(i,b.shape)]; return dy,dx

def side_fit(body, head_placed, side_image, ref, auto, work=512, band=None):
    """Calibrate the side reference to the body (scale, offsets, facing) by silhouette overlap below the neck cut,
    then return where the head's side silhouette belongs: depth and height of its centroid and its area."""
    picture=side_image.convert('RGB'); r=work/picture.height
    small=figure_mask(picture.resize((round(picture.width*r),work),Image.Resampling.LANCZOS))
    rows=np.flatnonzero(small.any(1)); crown_s,feet_s=rows.min(),rows.max()
    k_v=auto['unitsPerPixel']; feet_y=float(body[:,1].min())
    cut_y=feet_y+(ref['feetRow']-ref['neckCutRow'])*k_v
    k0=k_v*(ref['feetRow']-ref['crownRow'])/(feet_s-crown_s)   # body units per small pixel (same figure height)
    low=body[body[:,1]<cut_y]
    best=None
    for sign in (1,-1):
        for f in np.linspace(.9,1.1,21):
            k=k0*f; cv=feet_s+feet_y/k
            u=np.round(small.shape[1]/2+sign*low[:,2]/k).astype(int); v=np.round(cv-low[:,1]/k).astype(int)
            m=splat(u,v,small.shape)
            cutv=int(cv-cut_y/k); target=small.copy(); target[:max(cutv,0)]=False
            dy,dx=best_shift(m,target); mm=np.roll(np.roll(m,dy,0),dx,1)
            iou=(mm&target).sum()/max((mm|target).sum(),1)
            if best is None or iou>best[0]: best=(iou,sign,k,cv+dy,small.shape[1]/2+dx,f)
    iou,sign,k,cv,cu,f=best
    # Calibrated: small-pixel (u,v) <-> world (z,y):  u = cu + sign*z/k,  v = cv - y/k
    cutv=cv-cut_y/k
    head_px=small.copy(); head_px[int(np.ceil(cutv)):]=False
    hv,hu=np.nonzero(head_px)
    target={'z':float(sign*(hu.mean()-cu)*k),'y':float((cv-hv.mean())*k),'area':float(len(hv)*k*k)}
    h=head_placed[head_placed[:,1]>=cut_y]
    hz,hy=h[:,2],h[:,1]
    hu2=np.round(cu+sign*hz/k).astype(int); hv2=np.round(cv-hy/k).astype(int); hm=splat(hu2,hv2,small.shape); hm[int(np.ceil(cutv)):]=False
    mv,mu=np.nonzero(hm)
    current={'z':float(sign*(mu.mean()-cu)*k),'y':float((cv-mv.mean())*k),'area':float(len(mv)*k*k)}
    # Face profile: at the nose tip and mouth heights the front edge of the side silhouette is the face itself (above,
    # hair can hang in front of the forehead; below, the chin meets neck and hair). Front edge of the reference there
    # minus the placed head's front edge = how far the head must move forward.
    profile=None
    if band is not None:
        hv_all=np.round(cv-hy/k).astype(int); gaps=[]
        for y in band:
            for v in range(int(np.round(cv-(y+8*auto.get('unitsPerMm',0))/k)), int(np.round(cv-(y-8*auto.get('unitsPerMm',0))/k))+1):
                if v<0 or v>=head_px.shape[0] or v>=cutv: continue
                cols=np.flatnonzero(head_px[v]); sel=hz[hv_all==v]
                if len(cols)<2 or len(sel)<20: continue
                gaps.append(float((sign*(cols-cu)*k).max()-np.percentile(sel,99.5)))
        if len(gaps)>=3: profile={'rows':len(gaps),'shift':float(np.median(gaps))}
    # Calibration in the side image's own pixels (U right, V down): U = U0 + sign*z/w, V = V0 - y/w (w = world per pixel).
    calibration={'worldPerPx':float(k*r),'originPx':[float(cu/r),float(cv/r)],'originWorld':[0.,0.],'sign':int(sign),
                 'axes':['z','y'],'size':[picture.width,picture.height]}
    return {'iou':float(iou),'facing':'+z left' if sign<0 else '+z right','scaleFactor':float(f),'unitsPerPixel':k*r,
            'target':target,'current':current,'calibration':calibration,'profile':profile}


def silhouette_fit(placed, mask, origin, w, sign, axis, cut_v, centre, vertical=True):
    """Overall fit of the head (hair included) to the reference head silhouette above the neck cut, in one view.
    placed: head points (world); mask: reference figure mask (full image pixels); pixel U = U0 + sign*(h - H0)/w,
    V = V0 - (y - Y0)/w with origin = (U0, V0, H0, Y0); axis: 0 (front: x) or 2 (side: z). Searches a size factor
    across (fh) and, if vertical, up/down (fv) about `centre`, plus the shift, for the best overlap (IoU).
    Returns (fh, fv, dh, dy, iou) with dh/dy world moves after scaling."""
    U0, V0, H0, Y0 = origin
    cut = int(np.floor(cut_v))
    ref = mask[:cut].copy()
    rows, cols = np.nonzero(ref)
    if len(rows) < 50: return None
    pad = int(.5*max(rows.max()-rows.min(), cols.max()-cols.min()))
    r0, c0 = max(rows.min()-pad, 0), max(cols.min()-pad, 0)
    r1, c1 = min(cut, rows.max()+pad), min(mask.shape[1], cols.max()+pad)
    target = ref[r0:r1, c0:c1]
    keep = placed[:, 1] >= Y0+(V0-cut)*w-3*w  # points above the cut (a little below, for the splat)
    P = placed[keep][::max(1, int(keep.sum()//400000))]
    def score(fh, fv):
        h = centre[axis]+(P[:, axis]-centre[axis])*fh; y = centre[1]+(P[:, 1]-centre[1])*fv
        u = np.round(U0+sign*(h-H0)/w).astype(int)-c0; v = np.round(V0-(y-Y0)/w).astype(int)-r0
        m = splat(u, v, target.shape); m[max(cut-r0, 0):] = False
        dy, dx = best_shift(m, target)
        lim = .25*max(target.shape)
        if abs(dy) > lim or abs(dx) > lim: return -1, 0, 0
        mm = np.roll(np.roll(m, dy, 0), dx, 1); mm[max(cut-r0, 0):] = False
        return (mm & target).sum()/max((mm | target).sum(), 1), dx, dy
    best = (-1, 1., 1., 0, 0)
    grid = np.arange(.82, 1.25, .03)
    for fh in grid:
        for fv in (grid if vertical else [1.]):
            i, dx, dy = score(fh, fv)
            if i > best[0]: best = (i, fh, fv, dx, dy)
    fine = np.arange(-.03, .031, .006)
    for fh in best[1]+fine:
        for fv in (best[2]+fine if vertical else [1.]):
            i, dx, dy = score(fh, fv)
            if i > best[0]: best = (i, fh, fv, dx, dy)
    iou, fh, fv, dx, dy = best
    return float(fh), float(fv), float(sign*dx*w), float(-dy*w if vertical else 0.), float(iou)


def fit_body_depth(body, image, calibration, cut):
    """Global torso/leg depth registration; preserve the mesh's local shape and topology."""
    mask=figure_mask(image)
    w=calibration['worldPerPx']; u0,v0=calibration['originPx']; sign=calibration['sign']
    rows=np.round(v0-body[:,1]/w).astype(int)
    low=float(np.percentile(body[:,1],10))
    ratios=[]; pairs=[]
    for row in range(mask.shape[0]):
        y=(v0-row)*w
        if not low<y<cut: continue
        cols=np.flatnonzero(mask[row]); z=body[rows==row,2]
        if len(cols)<4 or len(z)<20: continue
        source=np.percentile(z,[2,98]); target=np.sort(sign*(cols[[0,-1]]-u0)*w)
        if source[1]-source[0] < 4*w: continue
        ratios.append((target[1]-target[0])/(source[1]-source[0]))
        pairs.append((source.mean(),target.mean()))
    if not ratios: return 1.,0.
    factor=float(np.clip(np.median(ratios),.85,1.15))
    shift=float(np.median([target-source*factor for source,target in pairs]))
    return factor,shift


def fit_body_profile(body, front, side, front_cal, side_cal, arm_y, feet_y):
    """Smooth cross-section fit below the arms; hands and neck retain their registration."""
    height=float(body[:,1].max()-feet_y)
    low,high=feet_y+.06*height,arm_y-.025*height
    levels=np.linspace(low,high,64)
    values=np.tile([1.,0.,1.,0.],(len(levels),1))
    order=np.argsort(body[:,1]); sorted_body=body[order]; ys=sorted_body[:,1]
    for axis,image,cal,column in [(0,front,front_cal,0),(2,side,side_cal,2)]:
        if image is None or cal is None: continue
        mask=figure_mask(image); w=cal['worldPerPx']; u0,v0=cal['originPx']; h0,y0=cal.get('originWorld',[0.,0.]); sign=cal['sign']
        for index,y in enumerate(levels):
            row=int(round(v0-(y-y0)/w))
            target=[]
            for rr in range(max(0,row-2),min(mask.shape[0],row+3)):
                cols=np.flatnonzero(mask[rr])
                if len(cols)>3: target.append(np.sort(h0+sign*(cols[[0,-1]]-u0)*w))
            a,b=np.searchsorted(ys,[y-3*w,y+3*w]); section=sorted_body[a:b,axis]
            if len(section)<20 or not target: continue
            source=np.percentile(section,[1,99]); bounds=np.median(target,axis=0)
            if source[1]-source[0]<4*w: continue
            factor=float(np.clip((bounds[1]-bounds[0])/(source[1]-source[0]),.70,1.25))
            values[index,column]=factor
            values[index,column+1]=bounds.mean()-source.mean()*factor
    kernel=np.array([1,2,3,4,3,2,1],float); kernel/=kernel.sum()
    for column,identity in enumerate([1.,0.,1.,0.]):
        values[:,column]=np.convolve(np.pad(values[:,column],(3,3),mode='edge'),kernel,mode='valid')
        # Fade into the unchanged boot base and shoulder/arm region.
        weight=np.minimum(np.arange(64)/6,np.arange(63,-1,-1)/6).clip(0,1)
        weight=weight*weight*(3-2*weight)
        values[:,column]=identity+(values[:,column]-identity)*weight
    return {'y':levels.tolist(),'sections':values.tolist(),'method':'smooth front/side cross-sections below arms; unchanged shoulder/hand and neck regions'}


def fitted_body_points(points, transform, profile):
    p=points*np.array(transform['scale'])+np.array(transform['position'])
    if profile:
        levels=np.array(profile['y']); sections=np.array(profile['sections'])
        sx,dx,sz,dz=[np.interp(p[:,1],levels,sections[:,i]) for i in range(4)]
        p[:,0]=p[:,0]*sx+dx; p[:,2]=p[:,2]*sz+dz
    return p


def registered_body(raw, transform, profile):
    """Bake reference fitting into body vertices/normals; retain UVs, indices and textures."""
    model,binary,_=glb.read(raw); result=copy.deepcopy(model); data=bytearray(binary)
    def attribute(index,array):
        data.extend(b'\0'*((-len(data))%4)); start=len(data); data.extend(array.astype('<f4').tobytes())
        result['bufferViews'].append({'buffer':0,'byteOffset':start,'byteLength':len(data)-start})
        accessor=result['accessors'][index]; accessor['bufferView']=len(result['bufferViews'])-1; accessor['byteOffset']=0
        accessor['min']=array.min(0).tolist(); accessor['max']=array.max(0).tolist()
    baked=set()
    def visit(index,parent):
        source=model['nodes'][index]; world=parent@node_matrix(source); node=result['nodes'][index]
        for key in ['matrix','translation','rotation','scale']: node.pop(key,None)
        if 'mesh' in source:
            for part in result['meshes'][source['mesh']]['primitives']:
                key=part['attributes']['POSITION']
                if key in baked: continue
                baked.add(key)
                points=glb.accessor(model,binary,key).astype(float)@world[:3,:3].T+world[:3,3]
                attribute(key,fitted_body_points(points,transform,profile))
                normal_key=part['attributes'].get('NORMAL')
                if normal_key is not None:
                    normal=glb.accessor(model,binary,normal_key).astype(float)@np.linalg.inv(world[:3,:3])
                    normal/=np.array(transform['scale'])
                    q=points*np.array(transform['scale'])+np.array(transform['position'])
                    levels=np.array(profile['y']); sections=np.array(profile['sections'])
                    sx,dx,sz,dz=[np.interp(q[:,1],levels,sections[:,i]) for i in range(4)]
                    derivative=np.gradient(sections,levels,axis=0)
                    dsx,ddx,dsz,ddz=[np.interp(q[:,1],levels,derivative[:,i],left=0.,right=0.) for i in range(4)]
                    normal[:,0]/=sx; normal[:,2]/=sz
                    normal[:,1]-=(q[:,0]*dsx+ddx)*normal[:,0]+(q[:,2]*dsz+ddz)*normal[:,2]
                    normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)
                    attribute(normal_key,normal)
        for child in source.get('children',[]):visit(child,world)
    for index in model['scenes'][model.get('scene',0)]['nodes']:visit(index,np.eye(4))
    result['buffers']=[{'byteLength':len(data)}]
    doc=json.dumps(result,separators=(',',':')).encode();doc+=b' '*((-len(doc))%4);data.extend(b'\0'*((-len(data))%4))
    chunks=b''.join(struct.pack('<II',len(v),k)+bytes(v) for k,v in [(0x4e4f534a,doc),(0x004e4942,data)])
    return struct.pack('<III',0x46546c67,2,len(chunks)+12)+chunks


def auto_placement(body, head, ref, height_m, side_image=None, face=None, front_image=None):
    """Automatic placement: uniform scale s and translation t with head' = s*head + t. Plus what the review needs."""
    body=body.copy()
    body_scale=np.ones(3); body_translation=np.zeros(3)
    blo, bhi = body.min(0), body.max(0)
    span = bhi[0]-blo[0]; mid_x = (blo[0]+bhi[0])/2
    hands = body[np.abs(body[:, 0]-mid_x) > .4*span]
    arm_y = float(np.median(hands[:, 1])); feet_y = float(blo[1])
    k_v = (arm_y-feet_y)/(ref['feetRow']-ref['armLineRow'])
    k_h = float(span)/ref['spanPx']
    # One uniform front-reference pixel scale for feet, arms and head. Register
    # the body's horizontal span instead of stretching the reference image.
    body_scale[0]=k_v/k_h
    body_translation[0]=mid_x*(1.-body_scale[0])
    body[:,0]=body[:,0]*body_scale[0]+body_translation[0]
    k_h=k_v

    def world(px, py):
        return mid_x+(px-ref['spanCentreX'])*k_h, feet_y+(ref['feetRow']-py)*k_v
    area, centroid = silhouette(head)
    s = float(np.sqrt(ref['headAreaPx'])*k_v/np.sqrt(area))
    target = np.array(world(*ref['headCentroidPx']))
    t = np.array([target[0]-centroid[0]*s, target[1]-centroid[1]*s, -head[:, 2].mean()*s])
    S = np.array([s, s, s])  # width, height, depth scale
    landmarks = None
    if face:
        # Face landmarks (eyes, nose, mouth, chin) of the head render matched to the reference's: size and front
        # position from the face itself. The head outline (hair volume differs from the reference) is not used.
        landmarks = fit_landmarks(face['mesh'], face['reference'],
                                  lambda px, py: (mid_x+(px-ref['spanCentreX'])*k_v, feet_y+(ref['feetRow']-py)*k_v))
        if landmarks and not .7 < landmarks['scale']/s < 1.43:
            # A face fit far from the head outline's size is a failed detection, not a different head: ignore it.
            landmarks = None
        if landmarks:
            # Uniform: a per-axis fit follows the drawing style (e.g. large anime eyes widen the head); the per-axis
            # values are reported, manual width / height / depth adjust them.
            s = landmarks['scale']; S = np.array([s, s, s])
            t = np.array([*landmarks['xy'], -head[:, 2].mean()*s])
            target = np.array([float(t[0]+centroid[0]*s), float(t[1]+centroid[1]*s)])
    placed = head*S+t
    head_width = float(np.sqrt(ref['headAreaPx'])*k_v)
    cut = float(world(ref['spanCentreX'], ref['neckCutRow'])[1])
    centre_x = target_x = float(target[0])
    band, core = head_width*.06, head_width*.25
    body_top = float(body[np.abs(body[:, 0]-centre_x) < core, 1].max())
    cut = min(cut, body_top)  # a body that ends below the reference cut is measured at its top
    body_ring = body[(np.abs(body[:, 0]-centre_x) < core) & (np.abs(body[:, 1]-cut) < band)]
    head_ring = placed[(np.abs(placed[:, 0]-centre_x) < core) & (placed[:, 1] < np.percentile(placed[:, 1], 1)+band*2)]
    if len(body_ring) < 20 or len(head_ring) < 20:
        raise ValueError(f'Could not measure the neck base (body {len(body_ring)}, head {len(head_ring)} points)')
    depth = float(body_ring[:, 2].max()-head_ring[:, 2].max())  # glTF front is +z
    t[2] += depth; placed[:, 2] += depth

    def resize(i, f, d, c):  # size factor f about c and move d along axis i, on the placed points and the transform
        nonlocal placed, t, S
        placed[:, i] = c+(placed[:, i]-c)*f+d; t[i] = c+(t[i]-c)*f+d; S[i] *= f
    silhouettes = {}
    if front_image is not None:
        # Overall front fit: the head with its hair against the reference head silhouette above the neck cut
        # (width, height, left/right, up/down). The face fit above is the starting point.
        c = placed.mean(0)
        found = silhouette_fit(placed, figure_mask(front_image), (ref['spanCentreX'], ref['feetRow'], mid_x, feet_y),
                               k_v, 1, 0, ref['neckCutRow'], c)
        if found:
            fh, fv, dh, dy, iou = found
            resize(0, fh, dh, c[0]); resize(1, fv, dy, c[1])
            silhouettes['front'] = {'iou': iou, 'width': fh, 'height': fv}
    head_bottom = float(np.percentile(placed[:, 1], .5))
    sink = max(0., .04*head_width-(body_top-head_bottom))
    warning = None
    if sink > .08*head_width:
        warning = f'The head would need to move {sink/head_width:.0%} of its size down to reach the body; moved 8%'
        sink = .08*head_width
    t[1] -= sink; placed[:, 1] -= sink
    side = None
    if side_image is not None:
        # Side reference, calibrated to the body by silhouette overlap below the neck cut (scale, offsets, facing).
        # Depth comes from the side alone; the head size is the geometric mean of the front (exact by construction)
        # and the side silhouette ratios; the height is the mean of the front and side centroid heights.
        placed[:, 1] += sink; t[1] += sink
        band = None
        if landmarks:
            band = [landmarks['points'][key]['reference'][1] for key in ('nose_tip', 'lip_center') if key in landmarks['points']] or None
        unitsPerMm = (ref['feetRow']-ref['crownRow'])*k_v/(height_m*1000)
        side = side_fit(body, placed, side_image, ref, {'unitsPerPixel': k_v, 'unitsPerMm': unitsPerMm}, band=band)
        body_scale[2],body_translation[2]=fit_body_depth(body,side_image,side['calibration'],cut)
        body[:,2]=body[:,2]*body_scale[2]+body_translation[2]
        side=side_fit(body,placed,side_image,ref,{'unitsPerPixel':k_v,'unitsPerMm':unitsPerMm},band=band)
        target, current = side['target'], side['current']
        # With face landmarks, size and height are already set by the face: the side gives the depth only.
        q = 1. if landmarks else float(np.sqrt(np.sqrt(target['area']/current['area'])))
        centre = np.array([float(target_x), current['y'], current['z']])
        placed = (placed-centre)*q+centre; S = S*q; t = (t-centre)*q+centre
        shift = np.array([0., 0. if landmarks else (target['y']-current['y'])/2, target['z']-current['z']])
        if landmarks and side.get('profile'):
            shift[2] = side['profile']['shift']  # depth position from the face profile (nose, mouth), not the hair
        placed += shift; t += shift
        side.update(sizeFactor=q)
        cal = side['calibration']
        if 'front' in silhouettes:
            # Overall side fit (head with hair): depth and front/back position; height stays as the front set it.
            c = placed.mean(0)
            found = silhouette_fit(placed, figure_mask(side_image), (*cal['originPx'], 0., 0.), cal['worldPerPx'],
                                   cal['sign'], 2, cal['originPx'][1]-cut/cal['worldPerPx'], c, vertical=False)
            if found:
                fh, _, dh, _, iou = found
                resize(2, fh, dh, c[2])
                silhouettes['side'] = {'iou': iou, 'depth': fh}
        head_bottom = float(np.percentile(placed[:, 1], .5))
        sink = max(0., .04*head_width-(body_top-head_bottom))
        if sink > .08*head_width:
            warning = f'The head would need to move {sink/head_width:.0%} of its size down to reach the body; moved 8%'
            sink = .08*head_width
        t[1] -= sink; placed[:, 1] -= sink
    lo, hi = placed.min(0), placed.max(0)
    if landmarks:
        landmarks = {**landmarks, 'rmsMm': landmarks['rms']/((ref['feetRow']-ref['crownRow'])*k_v/(height_m*1000)),
                     'maxMm': landmarks['max']/((ref['feetRow']-ref['crownRow'])*k_v/(height_m*1000)),
                     'sinkMm': sink/((ref['feetRow']-ref['crownRow'])*k_v/(height_m*1000))}
    front_cal={'worldPerPx':float(k_v),'originPx':[float(ref['spanCentreX']),float(ref['feetRow'])],
               'originWorld':[float(mid_x),float(feet_y)],'sign':1,'axes':['x','y']}
    body_profile=fit_body_profile(body,front_image,side_image,front_cal,side['calibration'] if side else None,arm_y,feet_y)
    return {'bodyProfile':body_profile,'bodyTransform': {'scale':body_scale.tolist(),'position':body_translation.tolist()},
            'scale': float(np.cbrt(S.prod())), 'scaleXYZ': S.tolist(), 'translation': t.tolist(), 'silhouettes': silhouettes,
            'pivot': ((lo+hi)/2).tolist(), 'side': side, 'landmarks': landmarks,
            'unitsPerMm': float((ref['feetRow']-ref['crownRow'])*k_v/(height_m*1000)),
            'unitsPerPixel': k_v, 'headWidth': head_width, 'neckDepthMove': depth, 'sink': sink,
            # Reference image -> world, so a viewer can show the reference at the model's exact scale and position:
            # front (reference pixels of split_info): x = X0 + (U - U0)*w, y = Y0 + (V0 - V)*w; side: see side_fit.
            'calibration': {'front': {'worldPerPx': float(k_v), 'originPx': [float(ref['spanCentreX']), float(ref['feetRow'])],
                                      'originWorld': [float(mid_x), float(feet_y)], 'sign': 1, 'axes': ['x', 'y']},
                            'side': side['calibration'] if side else None},
            'overlap': body_top-float(np.percentile(placed[:, 1], .5)), 'warning': warning}


def final_transform(auto, values):
    """Auto placement, then the manual adjustment about the placed head's centre: head' = S*head + T with S per axis.
    values: x, y, z (mm), scale (% of all axes), sx, sy, sz (% width, height, depth)."""
    k = float(values.get('scale', 100))/100*np.array([values.get(a, 100) for a in ('sx', 'sy', 'sz')], float)/100
    u = auto['unitsPerMm']; c = np.array(auto['pivot'])
    move = np.array([values.get('x', 0), values.get('y', 0), values.get('z', 0)], float)*u
    S = np.array(auto.get('scaleXYZ') or [auto['scale']]*3, float)*k
    T = k*np.array(auto['translation'])+(1-k)*c+move
    return S, T


def merge(body_raw, head_raw, S, T, body_transform=None, body_profile=None):
    """One GLB: body globally registered, head appended with S*p + T baked into its positions (S per axis or uniform); normals are
    turned with the node rotations and corrected for a per-axis scale."""
    if body_profile:
        body_raw=registered_body(body_raw,body_transform,body_profile)
        body_transform=None
    base, bb, _ = glb.read(body_raw); patch, pb, _ = glb.read(head_raw)
    result = copy.deepcopy(base)
    if body_transform:
        transform=np.eye(4); transform[:3,:3]=np.diag(body_transform['scale']); transform[:3,3]=body_transform['position']
        for index in result['scenes'][result.get('scene',0)]['nodes']:
            node=result['nodes'][index]; matrix=transform@node_matrix(node)
            for key in ['translation','rotation','scale']: node.pop(key,None)
            node['matrix']=matrix.T.reshape(-1).tolist()
    data = bytearray(bb); data.extend(b'\0'*((-len(data)) % 4)); binary_offset = len(data); data.extend(pb)
    names = ['bufferViews', 'accessors', 'images', 'samplers', 'textures', 'materials', 'meshes', 'nodes']
    offsets = {name: len(result.get(name, [])) for name in names}
    patch = copy.deepcopy(patch)
    # Bake each head node's world transform and the placement into new POSITION data.
    baked = {}

    def visit(index, parent):
        node = patch['nodes'][index]; world = parent@node_matrix(node)
        for key in ['matrix', 'translation', 'rotation', 'scale']: node.pop(key, None)
        if 'mesh' in node:
            for part in patch['meshes'][node['mesh']]['primitives']:
                a = part['attributes']['POSITION']
                if a in baked: continue
                v = glb.accessor(patch, pb, a).astype(np.float64)@world[:3, :3].T+world[:3, 3]
                baked[a] = (v*S+T).astype('<f4')
                n = part['attributes'].get('NORMAL')
                if n is not None and n not in baked:
                    normal = glb.accessor(patch, pb, n).astype(np.float64)@np.linalg.inv(world[:3, :3])  # = (inv(W).T @ n.T).T
                    normal = normal/np.asarray(S, float)
                    baked[n] = (normal/np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)).astype('<f4')
        for child in node.get('children', []): visit(child, world)
    for index in patch['scenes'][patch.get('scene', 0)]['nodes']: visit(index, np.eye(4))
    for view in patch.get('bufferViews', []): view['buffer'] = 0; view['byteOffset'] = view.get('byteOffset', 0)+binary_offset
    for accessor in patch.get('accessors', []):
        if 'bufferView' in accessor: accessor['bufferView'] += offsets['bufferViews']
    for a, v in baked.items():
        data.extend(b'\0'*((-len(data)) % 4)); start = len(data); data.extend(v.tobytes())
        patch['bufferViews'].append({'buffer': 0, 'byteOffset': start, 'byteLength': v.nbytes, 'target': 34962})
        accessor = patch['accessors'][a]; accessor['bufferView'] = offsets['bufferViews']+len(patch['bufferViews'])-1
        accessor.pop('byteOffset', None); accessor.pop('normalized', None); accessor['componentType'] = 5126
        accessor['min'] = v.min(0).tolist(); accessor['max'] = v.max(0).tolist()
    for image in patch.get('images', []):
        if 'bufferView' in image: image['bufferView'] += offsets['bufferViews']
    for tex in patch.get('textures', []):
        if 'source' in tex: tex['source'] += offsets['images']
        if 'sampler' in tex: tex['sampler'] += offsets['samplers']

    def remap(value):
        if isinstance(value, dict):
            for k, v in value.items():
                if k == 'index': value[k] += offsets['textures']
                else: remap(v)
        elif isinstance(value, list):
            for v in value: remap(v)
    for mat in patch.get('materials', []): remap(mat)
    for mesh in patch['meshes']:
        for p in mesh['primitives']:
            p['attributes'] = {k: v+offsets['accessors'] for k, v in p['attributes'].items()}
            if 'indices' in p: p['indices'] += offsets['accessors']
            if 'material' in p: p['material'] += offsets['materials']
    for node in patch['nodes']:
        if 'mesh' in node: node['mesh'] += offsets['meshes']
        if 'children' in node: node['children'] = [i+offsets['nodes'] for i in node['children']]
    for name in names: result.setdefault(name, []).extend(patch.get(name, []))
    for ext in patch.get('extensionsUsed', []):
        if ext not in result.setdefault('extensionsUsed', []): result['extensionsUsed'].append(ext)
    scene = result['scenes'][result.get('scene', 0)]
    scene['nodes'] = list(scene['nodes'])+[i+offsets['nodes'] for i in patch['scenes'][patch.get('scene', 0)]['nodes']]
    for i, node in enumerate(result['nodes']):
        if 'mesh' in node and 'name' not in node: node['name'] = 'body' if i < offsets['nodes'] else 'head'
    result['buffers'] = [{'byteLength': len(data)}]
    doc = json.dumps(result, separators=(',', ':')).encode(); doc += b' '*((-len(doc)) % 4)
    data.extend(b'\0'*((-len(data)) % 4))
    chunks = b''.join(struct.pack('<II', len(v), k)+bytes(v) for k, v in [(0x4e4f534a, doc), (0x004e4942, data)])
    return struct.pack('<III', 0x46546c67, 2, len(chunks)+12)+chunks


def fit_hair(body_raw, hair_raw, options):
    """Fit an independently reconstructed short hairstyle in Y-up glTF space.

    Keep bald body and hair materials/UVs as separate meshes in one GLB.
    This is a first alignment proposal; tile coverage, clipping and animation
    are acceptance checks after the test stage, not implied by a successful fit.
    """
    body, body_bin, _ = glb.read(body_raw)
    hair, hair_bin, _ = glb.read(hair_raw)
    if body.get('skins') or hair.get('skins'):
        raise ValueError('Assemble before rigging; expected two static GLBs')
    def prims(doc):
        return [x for mesh in doc.get('meshes', []) for x in mesh.get('primitives', [])]
    for doc in (body, hair):
        pp=prims(doc)
        if not pp or any('TEXCOORD_0' not in x.get('attributes',{}) or 'material' not in x for x in pp):
            raise ValueError('Scalp fit requires separate, UV-textured body and hair meshes')
    p=positions(body, body_bin); h=positions(hair, hair_bin)
    if len(p)<1000 or len(h)<100 or not np.isfinite(p).all() or not np.isfinite(h).all():
        raise ValueError('Unreliable body or hair geometry')
    if options.get('head_only'):
        # Fit on the local bald head instead of inferring head proportions
        # from the whole body. All source vertex/material data remain separate.
        p=np.unique(p,axis=0); h=np.unique(h,axis=0)
        low,high=np.percentile(p,[.15,99.85],axis=0)
        hlo,hhi=np.percentile(h,[.15,99.85],axis=0)
        extent=high-low
        if np.any(hhi-hlo<=1e-5) or np.any(extent<=1e-5):
            raise ValueError('Collapsed scalp or hairstyle')
        # Head-only local offsets are fractions of head height. Graph trims
        # can adjust them in millimetres without rebaking the component UVs.
        height=extent[1]
        scaling=extent*np.array([.94,.63,1.015])/(hhi-hlo)
        scaling*=np.asarray(options['percent'],float)/100.*float(options['size_percent'])/100.
        center=(low+high)*.5
        center[1]=high[1]+.026*height-(hhi[1]-hlo[1])*scaling[1]*.5
        translation=center-(hhi+hlo)*.5*scaling
        translation+=np.asarray(options['move_mm'],float)*height/(float(options['height_m'])*1000.)
        placed=merge(body_raw,hair_raw,scaling,translation)
        read, _, _=glb.read(placed)
        if len(prims(read))!=len(prims(body))+len(prims(hair)):
            raise ValueError('Independent hair/head primitives were lost')
        return placed, {'stage':'head-only scalp fit', 'scale':scaling.tolist(), 'translation':translation.tolist(),
                        'head_primitives':len(prims(body)), 'hair_primitives':len(prims(hair)), 'weld_hair':False}
    bottom,top=np.percentile(p[:,1],[.1,99.9]); height=float(top-bottom)
    if height<=0: raise ValueError('Bald body has invalid height')
    skull=p[(p[:,1]>top-.092*height)&(p[:,1]<top+.004*height)]
    if len(skull)<100: raise ValueError('Insufficient upper-head vertices')
    low,high=np.percentile(skull,[3,97],axis=0)
    hlo,hhi=np.percentile(h,[.8,99.2],axis=0)
    if np.any(hhi-hlo<=height*1e-5): raise ValueError('The independent hairstyle is flat or collapsed')
    scalp=high-low
    if not (.035*height<scalp[0]<.33*height and .045*height<scalp[2]<.37*height):
        raise ValueError('Upper mesh extent is not a plausible head; check orientation')
    target=np.array([scalp[0]*1.08,.110*height,scalp[2]*1.09])
    dim=target/(hhi-hlo)
    if dim.max()/dim.min()>2.4:raise ValueError('Independent hair aspect ratio is not plausible for this scalp')
    manual=np.asarray(options['percent'],float)/100.*float(options['size_percent'])/100.
    scaling=dim*manual
    center=(low+high)*.5
    center[1]=top+.006*height-(hhi[1]-hlo[1])*scaling[1]*.5
    center[2]-=.002*height
    translation=center-(hhi+hlo)*.5*scaling
    translation+=np.asarray(options['move_mm'],float)*height/(float(options['height_m'])*1000.)
    placed=merge(body_raw,hair_raw,scaling,translation)
    read, _, _=glb.read(placed)
    if len(prims(read))!=len(prims(body))+len(prims(hair)):
        raise ValueError('Independent material primitives were lost during assembly')
    return placed, {'body_primitives':len(prims(body)), 'hair_primitives':len(prims(hair)),
                    'scale':scaling.tolist(), 'translation':translation.tolist(),
                    'body_height':height,'mesh_weld':False,'stage':'geometric fit candidate'}

def stitch_modular_neck(body_raw, styled_raw, gap_m=.012, tone_match=0., head_cut_fraction=.06, dedupe_exact_faces=False):
    """Join exact body and head boundary edges through a narrow colour-matched strip."""
    import io
    from collections import Counter, defaultdict
    from scipy.spatial import cKDTree
    from trimesh.intersections import slice_faces_plane

    if not .004 <= gap_m <= .025:
        raise ValueError('Neck transition gap must be between 4 and 25 mm')
    bm, bb, _ = glb.read(body_raw)
    hm, hb, _ = glb.read(styled_raw)

    def mesh(document, binary, primitive):
        at=primitive['attributes']
        pos=glb.accessor(document,binary,at['POSITION']).astype(np.float64)
        tri=glb.accessor(document,binary,primitive['indices']).reshape(-1,3)
        uv=glb.accessor(document,binary,at['TEXCOORD_0'])
        if 'NORMAL' in at:
            normal=glb.accessor(document,binary,at['NORMAL']).astype(np.float64)
        else:
            unique, i=np.unique(np.round(pos,6),axis=0,return_inverse=True)
            i=np.asarray(i).reshape(-1)
            trip=pos[tri]
            cross=np.cross(trip[:,1]-trip[:,0],trip[:,2]-trip[:,0])
            normal=np.zeros((len(unique),3))
            np.add.at(normal,i[tri].reshape(-1),np.repeat(cross,3,axis=0))
            normal=normal[i]
            normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)
        return pos,tri,uv,normal

    def edge_loop(v,tri,plane):
        coord, ids=np.unique(np.round(v,6),axis=0,return_inverse=True)
        ids=np.asarray(ids).reshape(-1)
        edge=Counter()
        raw={}
        for tri0 in tri:
            for xi,yi in zip(tri0,np.roll(tri0,-1)):
                i,j=int(ids[xi]),int(ids[yi]); e=tuple(sorted((i,j)))
                edge[e]+=1
                raw[e]=(i,j,int(xi),int(yi))
        hits=[raw[e] for e,c in edge.items() if c==1 and
              all(abs(coord[i,1]-plane)<2e-6 for i in e)]
        adjacency=defaultdict(set); key_to_orig={}
        for i,j,x,y in hits:
            adjacency[i].add(j);adjacency[j].add(i)
            key_to_orig.setdefault(i,x);key_to_orig.setdefault(j,y)
        if len(adjacency)<12 or any(len(x)!=2 for x in adjacency.values()):
            raise ValueError('Expected a degree-two neck ring')
        # Position/UV candidates share the exact same rim point, including UV splits.
        center=(coord[list(adjacency)][:,[0,2]].min(0)+coord[list(adjacency)][:,[0,2]].max(0))*.5
        def angle(i):
            x,z=coord[i,[0,2]]-center
            return float(np.arctan2(x,z)%(2*np.pi))
        first=min(adjacency,key=lambda j:abs(np.angle(np.exp(1j*angle(j)))))
        ring=[first];prev=first;cur=next(iter(adjacency[first]))
        while cur!=first and len(ring)<=len(adjacency):
            ring.append(cur);prev,cur=cur,next(j for j in adjacency[cur] if j!=prev)
        if cur!=first or len(ring)!=len(adjacency):
            raise ValueError('Expected one connected neck contour')
        p=coord[ring][:,[0,2]]
        if np.sum(p[:,1]*np.roll(p[:,0],-1)-p[:,0]*np.roll(p[:,1],-1))<0:
            ring=ring[:1]+ring[:0:-1];p=coord[ring][:,[0,2]]
        directed={(i,j) for i,j,_,_ in hits}
        sign=sum((x,y) in directed for x,y in zip(ring,ring[1:]+ring[:1]))
        if sign not in (0,len(ring)):
            raise ValueError('Neck boundary has inconsistent winding')
        length=np.linalg.norm(np.roll(p,-1,axis=0)-p,axis=1)
        param=np.r_[0.,np.cumsum(length[:-1])]/length.sum()*(2*np.pi)
        return np.array([key_to_orig[i] for i in ring]), param, sign==len(ring)

    if len(bm['meshes'])!=1 or len(hm['meshes'])!=2 or len(bm['nodes'])!=1 or len(hm['nodes'])!=2:
        raise ValueError('Expected one posed body, one bald head and one separately fitted hair mesh')
    bp=bm['meshes'][0]['primitives'][0]
    hp=hm['meshes'][0]['primitives'][0]
    bv,bf,bu,bn=mesh(bm,bb,bp)
    hv,hf,hu,hn=mesh(hm,hb,hp)
    body_cut=float(bv[:,1].max())
    if not .02 <= head_cut_fraction <= .40:
        raise ValueError("Head neck-cut fraction must be between .02 and .40")
    head_cut=float(hv[:,1].min()+head_cut_fraction*np.ptp(hv[:,1]))
    hv0,hf0,hu0=slice_faces_plane(hv,hf,(0,1,0),(0,head_cut,0),uv=hu)
    bi,ba,bd=edge_loop(bv,bf,body_cut)
    hi,ha,hd=edge_loop(hv0,hf0,head_cut)
    if bd==hd:raise ValueError('Opposing neck boundary winding was expected')
    axes=[0,2]
    bcenter=(bv[bi][:,axes].min(0)+bv[bi][:,axes].max(0))*.5
    hcenter=(hv0[hi][:,axes].min(0)+hv0[hi][:,axes].max(0))*.5
    scale=np.array([.31,.31,.286])
    S=np.clip(np.ptp(bv[bi][:,axes],axis=0)/np.ptp(hv0[hi][:,axes],axis=0),.27,.36)
    scale[0]=.5*(scale[0]+S[0]);scale[2]=.5*(scale[2]+S[1])
    shift=np.array([bcenter[0]-scale[0]*hcenter[0],body_cut+gap_m-scale[1]*head_cut,bcenter[1]-scale[2]*hcenter[1]])
    merged=merge(body_raw,styled_raw,scale,shift)
    model,binary,_=glb.read(merged)
    data=bytearray(binary)
    def put(array, target):
        array=np.ascontiguousarray(array,dtype='<u4' if target==34963 else '<f4')
        data.extend(b'\0'*((-len(data))%4))
        o=len(data);data.extend(array.tobytes());model['bufferViews'].append({'buffer':0,'byteOffset':o,'byteLength':array.nbytes,'target':target})
        count=int(len(array));parts=array.shape[1] if array.ndim>1 else 1
        obj={'bufferView':len(model['bufferViews'])-1,'componentType':5125 if target==34963 else 5126,'count':count,'type':'SCALAR' if parts==1 else f'VEC{parts}'}
        if target==34962 and parts==3:obj.update(min=array.min(0).tolist(),max=array.max(0).tolist())
        model['accessors'].append(obj);return len(model['accessors'])-1
    # New neck vertices inherit nearby original normals, adjusted for fit scale.
    _,near=cKDTree(hv).query(hv0)
    nv=hn[near]/scale
    nv/=np.maximum(np.linalg.norm(nv,axis=1,keepdims=True),1e-12)
    H=(hv0*scale+shift).astype('<f4')
    fitted=model['meshes'][1]['primitives'][0]
    fitted['attributes'].update(POSITION=put(H,34962),TEXCOORD_0=put(hu0,34962),NORMAL=put(nv,34962))
    fitted['attributes'].pop('TANGENT',None)
    removed_exact = {'head':0, 'hair':0}
    def drop_duplicate_planes(pos, uv, faces):
        # Same points AND existing texture coordinates. Distinct UV islands
        # and nearby surfaces are never welded or approximated here.
        attrs=np.concatenate((np.asarray(pos,dtype='<f4'),np.asarray(uv,dtype='<f4')),axis=1)
        _, keys=np.unique(attrs,axis=0,return_inverse=True)
        triangle_keys=np.sort(keys.reshape(-1)[faces],axis=1)
        _, keep=np.unique(triangle_keys,axis=0,return_index=True)
        return faces[np.sort(keep)], int(len(faces)-len(keep))
    if dedupe_exact_faces:
        hf0,removed_exact['head']=drop_duplicate_planes(H,hu0,hf0)
        hair=model['meshes'][2]['primitives'][0]
        hp2=hair['attributes']
        hv2=glb.accessor(model,binary,hp2['POSITION'])
        hu2=glb.accessor(model,binary,hp2['TEXCOORD_0'])
        hf2=glb.accessor(model,binary,hair['indices']).reshape(-1,3)
        selected,removed_exact['hair']=drop_duplicate_planes(hv2,hu2,hf2)
        if removed_exact['hair']:hair['indices']=put(selected.reshape(-1),34963)
    fitted['indices']=put(hf0.reshape(-1),34963)
    B=bv[bi].astype('<f4')
    Q=H[hi]
    P=np.concatenate((B,Q))
    # Sequence zipper, advancing the next angular endpoint on either rim.
    m,n=len(B),len(Q); i=j=0; strip=[]
    aa=np.r_[ba,ba[0]+2*np.pi]; hh=np.r_[ha,ha[0]+2*np.pi]
    while i<m or j<n:
        l=i%m; u=m+j%n
        if j>=n or (i<m and aa[i+1]<=hh[j+1]):
            strip.append((l,(i+1)%m,u));i+=1
        else:
            strip.append((l,m+(j+1)%n,u));j+=1
    F=np.array(strip,dtype=np.int32)
    if bd:F=F[:,[0,2,1]]
    edge=Counter(tuple(sorted((int(i),int(j)))) for t in F for i,j in zip(t,np.roll(t,-1)))
    expect={tuple(sorted((i,(i+1)%m))) for i in range(m)}|{tuple(sorted((m+i,m+(i+1)%n))) for i in range(n)}
    if {x for x,c in edge.items() if c==1}!=expect or any(v>2 for v in edge.values()):
        raise ValueError('Stitch failed boundary incidence check')
    cross=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]])
    if np.min(np.linalg.norm(cross,axis=1))<1e-10:
        raise ValueError('Stitch created a degenerate triangle')
    def sample(doc,buf,prim,uv):
        tex=doc['materials'][prim['material']]['pbrMetallicRoughness']['baseColorTexture']['index']
        image=doc['textures'][tex]['source']
        rgb=np.array(Image.open(io.BytesIO(glb.image_bytes(doc,buf,image))).convert('RGB'),np.float64)/255.
        w=uv*np.array(rgb.shape[:2][::-1])-.5;x,y=np.floor(w).astype(int).T;fx,fy=(w-np.floor(w)).T
        x0=np.clip(x,0,rgb.shape[1]-1);x1=np.clip(x+1,0,rgb.shape[1]-1)
        y0=np.clip(y,0,rgb.shape[0]-1);y1=np.clip(y+1,0,rgb.shape[0]-1)
        c0=(1-fx[:,None])*rgb[y0,x0]+fx[:,None]*rgb[y0,x1]
        c1=(1-fx[:,None])*rgb[y1,x0]+fx[:,None]*rgb[y1,x1]
        c=(1-fy[:,None])*c0+fy[:,None]*c1
        return np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
    if not 0. <= tone_match <= 1.:
        raise ValueError('Tone match must lie in [0, 1]')
    def base_index(doc, prim):
        t=doc['materials'][prim['material']]['pbrMetallicRoughness']['baseColorTexture']['index']
        return doc['textures'][t]['source']

    def image_srgb(doc, raw, prim):
        return np.asarray(Image.open(io.BytesIO(glb.image_bytes(doc,raw,base_index(doc,prim)))).convert('RGB'))

    def rgb_at(img, uv):
        xy=np.clip((uv*np.array([img.shape[1],img.shape[0]])).astype(int), [0,0], [img.shape[1]-1,img.shape[0]-1])
        return img[xy[:,1],xy[:,0]].astype(np.float32)

    def smooth(v, lo, hi):
        t=np.clip((v-lo)/(hi-lo),0.,1.)
        return t*t*(3.-2.*t)

    def body_neutral(img):
        s=img.astype(np.float32)
        rr,gg,bb=s[...,0],s[...,1],s[...,2]
        skin=smooth(rr,72,122)*smooth(rr-gg,5,20)*smooth(gg-bb,4,19)
        # Preserve apparel shades and the original light/dark texture detail.
        new=s+skin[...,None]*np.array([-17.,-6.,15.],np.float32)*tone_match
        return new,skin

    if tone_match:
        import importlib.util
        from pathlib import Path
        from scipy.ndimage import distance_transform_edt, gaussian_filter1d
        raster_path=Path(__file__).parent.parent/'ComfyUI-CharacterStudio-ReferencePaint'/'projection_raster.py'
        spec=importlib.util.spec_from_file_location('_cs_neck_uv_raster',raster_path)
        ras=importlib.util.module_from_spec(spec);spec.loader.exec_module(ras)
        Body=image_srgb(bm,bb,bp);Head=image_srgb(hm,hb,hp)
        neutral,skin=body_neutral(Body)
        def theta(points,center):
            return np.arctan2(points[...,0]-center[0],points[...,2]-center[1])%(2*np.pi)
        bc=rgb_at(neutral,bu[bi])
        hc=rgb_at(Head,hu0[hi])
        tb,th=theta(bv[bi],bcenter),theta(hv0[hi],hcenter)
        axis=np.linspace(0,2*np.pi,144,endpoint=False)
        def rim(ts,col):
            return np.stack([np.interp(axis,ts,row,period=2*np.pi) for row in col.T],axis=-1)
        lr=rim(tb,bc);hr=rim(th,hc)
        is_skin=(lr[:,0]>97.)&((lr[:,0]-lr[:,2])>16.)
        if is_skin.sum()<15:raise ValueError('Too few reliable skin samples near the body neck')
        # Do not use dark garment or gray bake seams as skin donor colors.
        for i in range(3):lr[:,i]=np.interp(axis,axis[is_skin],lr[is_skin,i],period=2*np.pi)
        good=(hr[:,0]>105.)&((hr[:,0]-hr[:,2])>14.)
        if good.sum()<15:raise ValueError('Too few reliable skin samples near the head neck')
        for i in range(3):hr[:,i]=np.interp(axis,axis[good],hr[good,i],period=2*np.pi)
        shared=gaussian_filter1d(.55*lr+.45*hr,2.4,axis=0,mode='wrap')
        def harmonize(img,vu,tri,uv,plane,ctr,fade,signed,mask=None):
            ih,iw=img.shape[:2]
            rimtri=tri[np.min(np.abs(vu[tri,1]-plane),axis=1)<fade+1e-4]
            idx,bary,depth=ras.rasterise(uv*np.array([iw,ih]),np.zeros(len(vu)),
                                         rimtri,iw,ih)
            yp,xp=np.nonzero(idx>=0)
            aps=(vu[rimtri[idx[yp,xp]]]*bary[yp,xp][...,None]).sum(1)
            wgt=(1.-smooth((aps[:,1]-plane)*signed,0.,fade))*tone_match
            if mask is not None:wgt*=np.maximum(mask[yp,xp],smooth(img[yp,xp,0],75.,140.)*.17)
            t=theta(aps,ctr)
            color=np.stack([np.interp(t,axis,row,period=2*np.pi) for row in shared.T],axis=-1)
            correction=np.zeros_like(img,dtype=np.float32)
            correction[yp,xp]=(color-img[yp,xp])*wgt[:,None]
            # Include nearby atlas padding, but do not leak into other UV islands.
            covered=idx>=0
            dist, nearest=distance_transform_edt(~covered,return_indices=True)
            yy,xx=np.nonzero((dist>0)&(dist<=2.0))
            correction[yy,xx]=correction[nearest[0,yy,xx],nearest[1,yy,xx]]
            return np.uint8(np.clip(img+correction+.5,0,255))
        BC=harmonize(neutral,bv,bf,bu,body_cut,bcenter,.090,-1.,skin)
        HC=harmonize(Head,hv0,hf0,hu0,head_cut,hcenter,.160,1.)
        for mi,img in [(base_index(bm,bp),BC),(len(bm['images'])+base_index(hm,hp),HC)]:
            payload=io.BytesIO();Image.fromarray(img).save(payload,format='PNG')
            data.extend(bytes((-len(data))%4));offset=len(data);newpng=payload.getvalue();data.extend(newpng)
            vv=model['images'][mi]['bufferView']
            model['bufferViews'][vv].update(byteOffset=offset,byteLength=len(newpng))
        c=np.concatenate((rgb_at(BC,bu[bi]),rgb_at(HC,hu0[hi])))/255.
        col=np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
    else:
        col=np.concatenate((sample(bm,bb,bp,bu[bi]),sample(hm,hb,hp,hu0[hi])))
    no=np.concatenate((bn[bi],nv[hi]))
    mat=len(model['materials']);model['materials'].append({'name':'Seam - matched painted neck rim','pbrMetallicRoughness':{'baseColorFactor':[1.,1.,1.,1.],'roughnessFactor':.88,'metallicFactor':0.}})
    mi=len(model['meshes']);model['meshes'].append({'name':'Neck Stitch','primitives':[{'attributes':{'POSITION':put(P,34962),'NORMAL':put(no,34962),'COLOR_0':put(col,34962)},'indices':put(F.reshape(-1),34963),'material':mat}]})
    node=len(model['nodes']);model['nodes'].append({'name':'Neck Stitch','mesh':mi});model['scenes'][model.get('scene',0)]['nodes'].append(node)
    data.extend(b'\0'*((-len(data))%4));model['buffers'][0]['byteLength']=len(data)
    j=json.dumps(model,separators=(',',':')).encode();j+=b' '*((-len(j))%4)
    payload=struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(data),0x004e4942)+data
    return struct.pack('<III',0x46546c67,2,len(payload)+12)+payload, {'body_rim_vertices':m,'head_rim_vertices':n,'stitch_triangles':len(F),'head_scale':scale.tolist(),'transition_mm':gap_m*1000., 'neck_tone_strength':tone_match,'head_cut_fraction':head_cut_fraction,'removed_exact_faces':removed_exact}
