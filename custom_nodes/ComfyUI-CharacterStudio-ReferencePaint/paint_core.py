"""Character Studio Reference Paint: paints a merged head + body GLB from the four separated Stage 3 views
(front, left, back, right; each a white-background image).

The silhouette fit, IoU, view sampling and weighted blend are the v1 "Projection v2" code
(projection_core.py, unchanged). This module adds the owner rules: front priority with a grazing
blend, the native colour fallback (colour matched to the reference), skin and hair classes, the
glTF metallic-roughness rules and a detail normal map per material.

Coordinates: glTF is Y-up and the character faces +Z. The projection code uses Blender's frame
(Z up, faces -Y): b = (x, -z, y), and v_blender = 1 - v_gltf, so atlas row r is glTF v = r / H.
"""
import io
import hashlib
import sys
import time

import numpy as np
from PIL import Image, ImageFilter

from . import glb_io
from . import projection_core as core
from . import projection_raster as _raster

# projection_core imports its dense rasteriser by top-level name; point that name at our copy.
sys.modules.setdefault('projection_raster', _raster)

PANEL_MIN_IOU = 0.6
FRONT_LO, FRONT_HI = 0.15, 0.35        # grazing blend between the front view and the other views
FRONT_PAINTED = 0.35                    # front-painted: visible in front with facing >= this
NATIVE_LO, NATIVE_HI = 0.22, 0.42      # coverage below LO -> native fill; above HI -> projection
SKIN_LAB_LO, SKIN_LAB_HI = 10., 18.    # soft skin mask (Lab distance)
HAIR_L_MARGIN = 15.
SKIN_RADIUS_FRACTION = 0.015             # 1.5 % of the mesh height (25 mm on a 1.70 m character)
SKIN_ROUGHNESS, HAIR_ROUGHNESS = 0.88, 0.80
K_ARMOUR, K_SKIN, K_HAIR = 1.0, 0.15, 0.5
HEIGHT_UNIT_LEVELS = 10.               # height = luminance / 10 levels, so k = 1 gives moderate slopes
BLUR_RADIUS = 4
DEPTH_TOLERANCE = 0.012
CHUNK = 1 << 20
BG_MIN, BG_RANGE = 200., 30.           # background-like: light (min rgb >= 200) and unsaturated (range <= 30)
BG_NEAR_PX = 24                         # pockets this close to the outline / to background are background
BG_HALO_PX = 2                          # halo removed along every background pixel
SPATIAL_NEAR, SPATIAL_FAR = 0.015, 0.04  # hidden texel: 100 % spatial colour up to NEAR, 100 % native from FAR
SPATIAL_CELL = 0.004                    # painted-surface distance cell (fraction of the mesh height)
SPATIAL_GRID_CELL = 0.01                # colour grid cell (fraction of the mesh height) or finer
SPATIAL_QUERY_CHUNK = 1 << 19
BG_CLOSE = 18.                          # pocket pixels must be this close (per channel) to the image's own background
HAIR_SOFT = 4.                           # hair classification ramp: native L* margin 15 +- 4
FACE_BELOW, FACE_ABOVE = 0.17, 0.15      # face zone around the nose point, as fractions of the head primitive height
FACE_FRONT_FACING = 0.5                  # front-facing texels inside the face zone are never hair
SKIN_REJECT_LO, SKIN_REJECT_HI = 12., 22.  # side/back samples this close (Lab) to the skin colour do not land on hair
EXPOSED_SKIN_LAB = 18.                   # view-image skin mask: Lab distance to the measured skin colour
EXPOSED_SKIN_HUE, EXPOSED_SHADE = 14., 30.   # also skin: same hue (a*, b* distance) and at most this much darker
EXPOSED_CLOSE_PX = 2                     # thin dark lines (ear contours, shading) are bridged before measuring thickness
EXPOSED_OPEN = 0.004                     # skin thickness (opening radius, fraction of the figure height, >= 2 px) of real skin
REJECT_FLOOR = 0.02                      # a hair sample weight factor below this is a full rejection
METAL_LO, METAL_HI = 96., 160.          # native metallic ramp: spatial weight x (1 - smoothstep(B, LO, HI))
HEAD_REGION_FRACTION = 0.13              # single-primitive mesh: the head region is the top 13 % of the mesh height (above the neck)
DEFAULT_ATLAS = 4096                     # atlas size of a target without a base colour texture (texture_size 0)
GREY_BASE, GREY_ROUGHNESS = 128., 0.8    # no texture and no texture_source: native colour grey, roughness 0.8, metal 0
SOURCE_NEAREST = 6                       # nearest source vertices whose triangles are searched for the closest point
SOURCE_LOCATE_CHUNK = 1 << 14            # texels per nearest-surface query chunk (bounds the candidate arrays)
SOURCE_MAX_MEDIAN = 0.05                 # texture_source whose median texel distance exceeds 5 % of the height does not line up

# ---------------------------------------------------------------- colour


_RGB_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                        [0.2126729, 0.7151522, 0.0721750],
                        [0.0193339, 0.1191920, 0.9503041]], np.float32)
_XYZ_TO_RGB = np.linalg.inv(_RGB_TO_XYZ).astype(np.float32)
_WHITE = np.array([0.95047, 1.0, 1.08883], np.float32)


def rgb_to_lab(rgb):
    """sRGB 0..255 -> CIE Lab (D65), float32, same shape."""
    c = np.asarray(rgb, np.float32) / 255.
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)
    xyz = (lin @ _RGB_TO_XYZ.T) / _WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16. / 116.)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])],
                    axis=-1).astype(np.float32)


def lab_to_rgb(lab):
    lab = np.asarray(lab, np.float32)
    fy = (lab[..., 0] + 16) / 116.
    f = np.stack([fy + lab[..., 1] / 500., fy, fy - lab[..., 2] / 200.], axis=-1)
    xyz = np.where(f > 0.206897, f ** 3, (f - 16. / 116.) / 7.787) * _WHITE
    lin = np.clip(xyz @ _XYZ_TO_RGB.T, 0, 1)
    c = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    return np.clip(c * 255., 0, 255).astype(np.float32)


def _hex(rgb):
    r, g, b = [int(round(float(v))) for v in np.clip(rgb, 0, 255)]
    return f'#{r:02x}{g:02x}{b:02x}'


# ---------------------------------------------------------------- mesh preparation


def uniform_full_body_resize(raw, transform, camera=None, fit=None):
    # Scale and place the whole scene, preserving every vertex, UV and index accessor.
    factor=float(transform['factor'])
    offset=np.asarray(transform['offset_world'],np.float64)
    if not .70 <= factor <= 1.35 or offset.shape != (3,) or not np.isfinite(offset).all() or np.max(np.abs(offset)) > 1.0:
        raise ValueError('Uniform full-body registration is outside the diagnostic range')
    model,binary=glb_io.read_glb(raw)
    scene=model['scenes'][model.get('scene',0)]
    if fit is not None:
        from scipy.interpolate import RBFInterpolator
        data=np.asarray(fit['anchors'],np.float64)
        if data.ndim != 2 or data.shape[1] != 4 or not 20 <= len(data) <= 350 or not np.isfinite(data).all():
            raise ValueError('Invalid front landmark fit')
        scale=float(camera['scale'])
        pixel_center=np.asarray(camera['offset'],np.float64)
        if len(scene['nodes']) != 1 or len(model.get('meshes',[])) != 1:
            raise ValueError('Front landmark fit expects the intact single-mesh MPFB template')
        node=model['nodes'][scene['nodes'][0]]
        mesh=model['meshes'][node['mesh']]
        if len(mesh['primitives']) != 1 or not np.array_equal(glb_io._local_matrix(node),np.eye(4)):
            raise ValueError('Front landmark fit expects the native untransformed MPFB primitive')
        p=mesh['primitives'][0]
        pos=glb_io.accessor(model,binary,p['attributes']['POSITION']).astype(np.float64)
        normal=glb_io.accessor(model,binary,p['attributes']['NORMAL']).astype(np.float64)
        Q=(pos[:,:2]*factor+offset[:2])*[scale,-scale]+pixel_center
        R=RBFInterpolator(data[:,:2],data[:,2:]-data[:,:2],kernel='thin_plate_spline',
                          smoothing=float(fit['smoothing']),degree=1)
        def F(points):
            displacement = R(points)
            if fit.get('below_head') is not None:
                start, end = fit['below_head']
                displacement *= core.smoothstep(points[:,1],start,end)[:,None]
            return points+displacement
        shift=F(Q)-Q
        if float(np.abs(shift).max()) > 65.0:
            raise ValueError('An MPFB local fit displacement exceeded its 65 px guardrail')
        dx=(F(Q+[1,0])-F(Q-[1,0]))*.5
        dy=(F(Q+[0,1])-F(Q-[0,1]))*.5
        det=dx[:,0]*dy[:,1]-dx[:,1]*dy[:,0]
        if det.min() < .27 or det.max() > 2.4:
            raise ValueError('Front local fit would fold or severely distort the mesh')
        pos[:,:2]+=shift/[scale*factor,-scale*factor]
        J=np.zeros((len(pos),3,3),np.float64)
        J[:,0,0]=dx[:,0];J[:,1,0]=-dx[:,1];J[:,0,1]=-dy[:,0];J[:,1,1]=dy[:,1];J[:,2,2]=1
        normal=np.linalg.solve(J.transpose(0,2,1),normal[...,None])[...,0]
        normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1.e-12)
        out=bytearray(binary)
        for attr,value in (('POSITION',pos),('NORMAL',normal)):
            access=model['accessors'][p['attributes'][attr]]
            view=model['bufferViews'][access['bufferView']]
            if access['componentType'] != 5126 or access['type'] != 'VEC3' or view.get('byteStride',12)!=12:
                raise ValueError('MPFB local fit requires tightly packed float geometry')
            start=int(view.get('byteOffset',0))+int(access.get('byteOffset',0))
            value=value.astype('<f4')
            data_bytes=value.tobytes()
            out[start:start+len(data_bytes)]=data_bytes
            if attr=='POSITION':
                access['min']=value.min(0).astype(float).tolist()
                access['max']=value.max(0).astype(float).tolist()
        binary=bytes(out)
    index=len(model['nodes'])
    model['nodes'].append({'name':'Uniform MPFB front-reference fit','scale':[factor]*3,
                           'translation':offset.tolist(),'children':list(scene['nodes'])})
    scene['nodes']=[index]
    return glb_io._write(model,binary,[])



# Native MPFB targets, not percentage stretches of the whole GLB.
MPFB_BODY_PROFILE = {
    'head_width': ('head/head-scale-horiz',),
    'head_depth': ('head/head-scale-depth',),
    'upper_arm': ('arms/l-upperarm-scale-horiz','arms/r-upperarm-scale-horiz'),
    'forearm': ('arms/l-lowerarm-scale-horiz','arms/r-lowerarm-scale-horiz'),
    'torso_width': ('torso/torso-scale-horiz',),
    'torso_depth': ('torso/torso-scale-depth',),
    'hip_width': ('hip/hip-scale-horiz',),
    'hip_depth': ('hip/hip-scale-depth',),
    'thigh': ('legs/l-upperleg-scale-horiz','legs/r-upperleg-scale-horiz'),
    'calf': ('legs/l-lowerleg-scale-horiz','legs/r-lowerleg-scale-horiz'),
    'chest': ('torso/measure-bust-circ',),
    'waist': ('torso/measure-waist-circ',),
}


def mpfb_normalize_profile(values):
    if not isinstance(values, dict) or values.keys() - MPFB_BODY_PROFILE.keys():
        raise ValueError('Unknown native MPFB body target')
    for key,value in values.items():
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not -1 <= value <= 1:
            raise ValueError(f'MPFB target {key} must be between -1 and 1')
    return {key:float(value) for key,value in values.items()}


def mpfb_body_depth(raw):
    """Physical thickness of the final mesh; not a comparison to a side image."""
    model,binary = glb_io.read_glb(raw)
    vertices = glb_io.primitives(model,binary)[0]['world']
    feet = vertices[:,1].min()
    height = np.ptp(vertices[:,1])
    mid = (vertices[:,0].min()+vertices[:,0].max())*.5
    if not np.isfinite(height) or height <= 0:
        return {}
    depth = {}
    for key,rel,half_width in (('head',.94,.12),('chest',.76,.10),
                               ('waist',.64,.10),('hips',.53,.14)):
        lane = (np.abs((vertices[:,1]-feet)/height-rel) <= .021) & (
                np.abs(vertices[:,0]-mid) < height*half_width)
        if lane.sum() >= 12:
            depth[key] = round(float(np.ptp(vertices[lane,2]))*100,1)
    return depth


def _mpfb_side_reference(image, expected, silhouette=None, nose_to_neck=False):
    """Measure a clean orthographic profile after Stage 61's existing mask crop."""
    from scipy import ndimage
    img = np.asarray(image,dtype=np.float32)[...,:3]
    if img.ndim!=3 or img.shape[0]<320 or img.shape[1]<320:
        raise ValueError('Stage 61 must supply a full-size profile view')
    bg = np.median(np.concatenate((img[0],img[-1],img[:,0],img[:,-1])),axis=0)
    if np.ptp(bg)>10:
        raise ValueError('Stage 61 profile does not have a clean neutral background')
    if silhouette is None:
        mask = np.max(np.abs(img-bg),axis=-1)>14
    else:
        silhouette=np.asarray(silhouette)
        if silhouette.shape[:2]!=img.shape[:2]:
            raise ValueError('Profile and Stage 61 silhouette dimensions differ')
        mask=silhouette[...,0]>127
    mask = ndimage.binary_closing(mask,iterations=2)
    labels,n = ndimage.label(mask)
    if not n:
        raise ValueError('Stage 61 profile has no visible silhouette')
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    main = sizes.argmax()
    mask = ndimage.binary_fill_holes(labels==main)
    ys,xs = np.nonzero(mask)
    top,bottom = int(ys.min()),int(ys.max())+1
    h = bottom-top
    if h < img.shape[0]*.62 or (xs.max()-xs.min())/h>.49:
        raise ValueError('Stage 61 profile must show the whole body from the side, not head-only or front')
    if min(top,img.shape[0]-bottom,int(xs.min()),img.shape[1]-1-int(xs.max()))<3:
        raise ValueError('Stage 61 profile is clipped; regenerate the sheet before fitting depth')
    if sizes[main] < .94 * sizes.sum():
        raise ValueError('Stage 61 profile includes another disconnected figure or shadow')
    def rows(rel,half=.011):
        y = bottom-rel*h
        left,right=[],[]
        for j in range(max(top,int(y-half*h)),min(bottom,int(y+half*h)+1)):
            x=np.flatnonzero(mask[j])
            if x.size>2:
                left.append(x[0]);right.append(x[-1]+1)
        if len(left)<4:
            raise ValueError('Stage 61 profile has a missing body section')
        return float(np.median(left)),float(np.median(right))
    if nose_to_neck:
        # Compare the center at the nose tip to the center of the neck below the jaw.
        # The scalp crown and eyebrow rows can have nearly equal centers in a true side view.
        origin=rows(.850,.010)
        nose=rows(.917,.009)
    else:
        origin=rows(.984,.010)
        nose=rows(.941,.012)
    nose_direction=((nose[0]+nose[1])-(origin[0]+origin[1]))*.5/h
    if expected*nose_direction < -.012:
        raise ValueError('Stage 61 left/right profiles point the wrong way or repeat the same side')
    widths={}
    for name,rel in (('head',.94),('chest',.76),('waist',.64),('hips',.53)):
        left,right=rows(rel,.017)
        widths[name]=(right-left)/h
    return widths,expected*nose_direction


def mpfb_fit_side_depth(raw, left, right, manual=(), left_mask=None, right_mask=None):
    """Use the two Qwen profiles as a bounded Z-only guide, not real-world measurements."""
    from scipy.interpolate import PchipInterpolator
    L,l_dir=_mpfb_side_reference(left,-1,left_mask)
    R,r_dir=_mpfb_side_reference(right,1,right_mask)
    if max(l_dir,r_dir)<.008:
        raise ValueError('The Qwen profiles do not show an unambiguous side; review both Stage 61 images')
    doc,binary=glb_io.read_glb(raw)
    geom=glb_io.primitives(doc,binary)[0]
    prim=doc['meshes'][geom['mesh']]['primitives'][geom['primitive']]
    pos=glb_io.accessor(doc,binary,prim['attributes']['POSITION']).astype(np.float64)
    normal=glb_io.accessor(doc,binary,prim['attributes']['NORMAL']).astype(np.float64)
    height=float(np.ptp(pos[:,1]))
    if not np.isfinite(height) or height<=0:
        raise ValueError('Stage 26 body has no valid height')
    offset=pos[:,1].min()
    y=(pos[:,1]-offset)/height
    mid=(pos[:,0].min()+pos[:,0].max())*.5
    before=mpfb_body_depth(raw)
    world_height=float(np.ptp(geom['world'][:,1]))
    samples={}
    controls=[(.34,1.),(.88,1.)]
    centers=[]
    eligible=0
    manual=set(manual)
    locked=set()
    if 'torso_depth' in manual:locked.update(('chest','waist'))
    if 'hip_depth' in manual:locked.add('hips')
    for name,rel,half_width in (('hips',.53,.14),('waist',.64,.10),('chest',.76,.10),('head',.94,.12)):
        avg=(L[name]+R[name])*.5
        mismatch=abs(L[name]-R[name])
        lane=(np.abs(y-rel)<=.021)&(np.abs(pos[:,0]-mid)<height*half_width)
        current=float(np.ptp(pos[lane,2]))/height if lane.sum()>=12 else 0.
        accepted=current>0 and .04<avg<.38 and mismatch<=max(.020,.18*avg) and .65<=avg/current<=1.5
        applied=accepted and name!='head' and name not in locked
        if accepted and name!='head':
            eligible+=1
        scale=float(np.clip(avg/current,.90,1.10)) if applied else 1.
        if name!='head':
            controls.append((rel,scale))
            if applied:
                z=pos[lane,2]
                centers.append((float(z.min())+float(z.max()))*.5)
        samples[name]={'left_cm':round(L[name]*world_height*100,1),
                       'right_cm':round(R[name]*world_height*100,1),
                       'before_cm':before.get(name),'scale':round(scale,4),
                       'used':bool(applied),'manual':name in locked}
    if eligible<2:
        raise ValueError('The two Stage 61 views do not agree on enough body sections to fit depth')
    center=float(np.median(centers)) if centers else float(np.median(pos[:,2]))
    fit=np.array(sorted(controls))
    spline=PchipInterpolator(fit[:,0],fit[:,1],extrapolate=False)
    where=(y>=fit[0,0])&(y<=fit[-1,0])
    r=np.ones(len(y)); rp=np.zeros(len(y))
    r[where]=spline(y[where]);rp[where]=spline.derivative()(y[where])/height
    target=pos.copy()
    target[:,2]=center+(pos[:,2]-center)*r
    normal[:,2]/=r
    normal[:,1]-=rp*(pos[:,2]-center)*normal[:,2]
    normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1.e-12)
    tris=geom['indices']
    a,b=pos[tris],target[tris]
    n0=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]);n1=np.cross(b[:,1]-b[:,0],b[:,2]-b[:,0])
    if not np.isfinite(target).all() or np.any((np.linalg.norm(n0,axis=1)>1.e-12)&((n0*n1).sum(axis=1)<=0)):
        raise ValueError('Side depth fit would fold a body triangle')
    out=bytearray(binary)
    for name,array in (('POSITION',target),('NORMAL',normal)):
        acc=doc['accessors'][prim['attributes'][name]]
        view=doc['bufferViews'][acc['bufferView']]
        np.ndarray(array.shape,dtype='<f4',buffer=out,
                   offset=view.get('byteOffset',0)+acc.get('byteOffset',0),
                   strides=(view.get('byteStride',12),4))[:]=array
        if name=='POSITION':
            acc.update(min=array.min(axis=0).tolist(),max=array.max(axis=0).tolist())
    mesh=glb_io._write(doc,bytes(out),[])
    after=mpfb_body_depth(mesh)
    for name in samples:samples[name]['after_cm']=after.get(name)
    return mesh,{'source':'Stage 61 Qwen left/right','sections':samples,
                 'moved_vertices':int(np.count_nonzero(np.abs(target[:,2]-pos[:,2])>1.e-7)),
                 'head':'review only; native eye fit is preserved'}


def mpfb_attach_profile(raw, receipt):
    model,binary = glb_io.read_glb(raw)
    model.setdefault('extras',{})['cs_mpfb_body_profile'] = receipt
    return glb_io._write(model,binary,[])


def mpfb_a_pose_angle(mask):
    """Return the bilateral descending arm slope in a complete front mask."""
    y,x=np.where(mask)
    if len(x)<100:return None
    H=float(y.max()-y.min())
    if H<.65*mask.shape[0] or not .49<(x.max()-x.min())/H<.84:return None
    centres=x[y<=y.min()+.1*H]
    if len(centres)<10:return None
    mid=float(np.median(centres))
    angle=[]
    for sign in (-1,1):
        reach=(mid-x.min()) if sign<0 else (x.max()-mid)
        vals=[]
        for f in np.linspace(.51,.82,9):
            dist=reach*f
            hits=np.flatnonzero(mask[:,int(round(mid+sign*dist))])
            if len(hits)<4 or len(hits)>.105*H:return None
            cy=float(np.median(hits))
            if not .17<(cy-y.min())/H<.48:return None
            vals.append((dist,cy))
        u,v=np.asarray(vals).T
        slope,offset=np.polyfit(u,v,1)
        w=float(np.degrees(np.arctan(slope)))
        if not 27.<w<60. or float(np.max(np.abs(v-(slope*u+offset))))>.017*H:return None
        angle.append(w)
    return float(np.mean(angle)) if abs(angle[0]-angle[1])<=10. else None

def mpfb_a_pose_reference(front):
    """Recognize an A-pose only from a neutral-background front image."""
    from scipy import ndimage
    z=np.asarray(front,np.float32)[...,:3]
    stride=max(1,min(z.shape[:2])//1024)
    z=z[::stride,::stride]
    edge=np.concatenate((z[0],z[-1],z[:,0],z[:,-1]))
    bg=np.median(edge,axis=0)
    noise=np.max(np.abs(edge-bg),axis=1)
    threshold=max(7.,float(np.percentile(noise,99))+4.)
    if np.ptp(bg)>4 or threshold>16:return None
    mask=np.max(np.abs(z-bg),axis=2)>threshold
    labels,_=ndimage.label(mask); sizes=np.bincount(labels.ravel()); sizes[0]=0
    if sizes.max()<.035*mask.size:return None
    return mpfb_a_pose_angle(labels==sizes.argmax())

def mpfb_repair_local_fold(stock, target, triangles, native_ids):
    """Bounded projection inside an accepted pose; leave broad failures alone."""
    s=stock[triangles]
    c=np.cross(s[:,1]-s[:,0],s[:,2]-s[:,0])
    lengths=np.linalg.norm(c,axis=1)
    active=lengths>1e-12
    unit=c/np.maximum(lengths[:,None],1e-12)
    def signed(shape):
        s=shape[triangles]
        return np.einsum('ij,ij->i',np.cross(s[:,1]-s[:,0],s[:,2]-s[:,0]),unit)
    before=signed(target)
    bad=active&(before<=0)
    if not bad.any():return target, None
    if bad.sum()>8:return target, None
    _,group=np.unique(native_ids,return_inverse=True)
    support=np.unique(group[triangles[bad]])
    if support.size>24:return target,None
    members={k:np.flatnonzero(group==k) for k in support}
    if any(len(np.unique(group[triangle]))!=3 for triangle in triangles[bad]):return target,None
    out=target.astype(np.float64,copy=True)
    margin=np.where(bad,.22*lengths,0.)
    for _ in range(24):
        failing=np.flatnonzero(active&(signed(out)<=margin))
        if not len(failing):break
        for i in failing:
            ids=triangles[i]
            if any(k not in members for k in group[ids]):return target,None
            x,y,z=out[ids]; n=unit[i]
            g1=np.cross(z-x,n);g2=np.cross(n,y-x); g=np.array([-g1-g2,g1,g2])
            denom=float(np.sum(g*g))
            if denom<=1e-18:return target,None
            q=float(np.dot(np.cross(y-x,z-x),n))
            for k,delta in zip(group[ids],g*((margin[i]+.03*lengths[i]-q)/denom)):
                out[members[k]]+=delta
    out=out.astype(np.float32)
    disp=np.linalg.norm(out-target,axis=1)
    maxdisp=float(disp.max())
    if (active&(signed(out)<=margin)).any() or maxdisp>.003*np.ptp(stock[:,1]):
        return target,None
    return out,{'triangles_corrected':int(bad.sum()),'vertices_corrected':int(np.count_nonzero(disp>1e-7)),
                'max_offset_model_units':maxdisp}

def mpfb_load_native_body(raw, project, template, blender, eye_body_fit=None, body_profile=None, native_catalog=None, auto_measurements=None, a_pose_angle=None):
    """Read a saved MPFB body shape through Blender's evaluated mesh and preserve the existing UV layout."""
    import base64
    import json
    import os
    import subprocess
    import tempfile
    import zlib
    from pathlib import Path
    from scipy.spatial import cKDTree
    from comfy.model_management import throw_exception_if_processing_interrupted

    for path in (project, template):
        if Path(path).suffix.lower() != '.blend' or not Path(path).is_file():
            raise ValueError('The MPFB editor needs a saved Blender project and its original template')
    worker = r"""
import bpy, numpy as np, sys, json
from mathutils import Vector, Quaternion
from math import radians

template, project, output, options_file = sys.argv[sys.argv.index('--')+1:]
from pathlib import Path
options=json.loads(Path(options_file).read_text(encoding="utf8"))
weights=options["weights"]
targets=options["targets"]
catalog=options["catalog"]
measurements=options["measurements"]
pose_values={}
pose_rest={}
pose_by_bone={}
if weights is not None:
    bpy.ops.preferences.addon_enable(module="bl_ext.blender_org.mpfb")
    import bl_ext.blender_org.mpfb as mpfb
    from bl_ext.blender_org.mpfb.services.targetservice import TargetService
    from bl_ext.blender_org.mpfb.services.objectservice import ObjectService
    from bl_ext.blender_org.mpfb.entities.objectproperties import HumanObjectProperties
    from pathlib import Path
    target_root=Path(mpfb.__file__).parent/"data"/"targets"

def native_target(obj, file, level=None):
    if not file:return 0.
    path=target_root/file
    name=TargetService.filename_to_shapekey_name(str(path))
    if level is None:return float(TargetService.get_target_value(obj,name))
    blocks=obj.data.shape_keys.key_blocks
    key=blocks.get(name)
    if key is None and level:
        key=TargetService.load_target(obj,str(path),weight=min(1.,level),name=name)
    if key is not None:
        # Blender clamps assignments to the shape key limits, even when Python sends a higher value.
        if level > key.slider_max:
            key.slider_max=float(level)
        TargetService.set_target_value(obj,name,level)
        if abs(float(key.value)-level)>1e-6:
            raise ValueError('Blender clamped an MPFB shape target '+name)

def read_native(obj):
    return {r['id']:{'value':round(float(pose_values.get(r['id'],0.) if 'bone' in r else
      HumanObjectProperties.get_value(r['macro'],entity_reference=obj) if 'macro' in r
      else native_target(obj,r['positive'])-native_target(obj,r.get('negative'))),6)}
      for r in catalog}

def reset_pose(obj):
    pose_values.clear();pose_rest.clear();pose_by_bone.clear()
    controls=[r for r in catalog or [] if 'bone' in r]
    if not controls:return
    arms=[m.object for m in obj.modifiers if m.type=='ARMATURE' and m.object]
    if len(arms)!=1:raise ValueError('Pose fit requires the existing native MPFB armature')
    rig=arms[0]
    for r in controls:
        name=r['bone']; bone=rig.pose.bones.get(name)
        if bone is None:raise ValueError('Missing native MPFB pose bone: '+name)
        rot=(rig.matrix_world@bone.matrix).to_quaternion()
        pose_rest[r['id']]=rot.inverted()@Vector(r['axis'])
        if name not in pose_by_bone:
            pose_by_bone[name]=[bone,bone.matrix_basis.to_quaternion(),[]]
        pose_by_bone[name][2].append(r['id'])

def change_pose(values):
    if not any(k in pose_rest for k in values):return
    pose_values.update({k:v for k,v in values.items() if k in pose_rest})
    for bone,base,keys in pose_by_bone.values():
        rot=base.copy()
        for key in keys:rot=rot@Quaternion(pose_rest[key],radians(pose_values.get(key,0.)))
        if bone.rotation_mode=='QUATERNION':bone.rotation_quaternion=rot
        else:bone.rotation_euler=rot.to_euler(bone.rotation_mode)


def set_native(obj, values):
    changed=False
    for r in catalog:
        if 'macro' in r and r['id'] in values:
            k=r['macro']; v=values[r['id']]
            if abs(float(HumanObjectProperties.get_value(k,entity_reference=obj))-v)>1e-7:
                HumanObjectProperties.set_value(k,v,entity_reference=obj); changed=True
    if changed:
        ObjectService.activate_blender_object(obj)
        TargetService.reapply_macro_details(obj,remove_zero_weight_targets=False)
    for r in catalog:
        if 'macro' not in r and 'bone' not in r and r['id'] in values:
            v=values[r['id']]
            native_target(obj,r['positive'],max(0.,v))
            if r.get('negative'):native_target(obj,r['negative'],max(0.,-v))
    change_pose(values)
    bpy.context.view_layer.update()

def native_world_vertices(obj):
    obj=obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    v=np.empty(len(obj.data.vertices)*3,dtype=np.float32); obj.data.vertices.foreach_get('co',v)
    m=np.array(obj.matrix_world)
    return v.reshape(-1,3)@m[:3,:3].T+m[:3,3]

def extend_manual_macros(obj, settings):
    # Extend the authored response, not the bounded phenotype property.
    rows={r['id']:r for r in catalog if 'macro' in r}
    if not settings:return {}
    def coefficients():
        return {k:float(obj.data.shape_keys.key_blocks[k].value)
                for k in TargetService.get_current_macro_targets(obj, decode_names=False)}
    base_values={k:float(HumanObjectProperties.get_value(r['macro'],entity_reference=obj))
                 for k,r in rows.items()}
    base_geometry=native_world_vertices(obj)
    base=coefficients()
    delta={}
    reports={}
    for k,value in settings.items():
        if abs(base_values[k]-1.)>1e-6:
            raise ValueError('MPFB macro could not reach its native upper endpoint: '+k)
        anchor=float(rows[k].get('default',.5))
        if not 0. <= anchor < 1.:
            raise ValueError('Invalid MPFB macro extension anchor: '+k)
        try:
            set_native(obj,{k:anchor})
            probe=coefficients()
            if float(np.max(np.abs(native_world_vertices(obj)-base_geometry))) < 1e-6:
                raise ValueError('MPFB macro has no visible native response for this body: '+k)
        finally:
            set_native(obj,base_values)
        slope=(value-1.)/(1.-anchor)
        for name in base.keys()|probe.keys():
            d=(base.get(name,0.)-probe.get(name,0.))*slope
            if abs(d)>1e-8:delta[name]=delta.get(name,0.)+d
        reports[k]={'value':float(value),'native_value':1.,
                    'extension':'native_shape_key_response','anchor':anchor}
    for name,d in delta.items():
        key=obj.data.shape_keys.key_blocks[name]
        weight=base.get(name,0.)+d
        if weight < key.slider_min:key.slider_min=float(weight)
        if weight > key.slider_max:key.slider_max=float(weight)
        TargetService.set_target_value(obj,name,weight)
        if abs(float(key.value)-weight)>1e-6:
            raise ValueError('Blender clamped an extended MPFB macro shape key: '+name)
    bpy.context.view_layer.update()
    return reports

def features_for(obj, features):
    v=native_world_vertices(obj)[stock_map]
    height=float(np.ptp(v[:,2])); y=(v[:,2]-v[:,2].min())/height
    if not np.isfinite(y).all() or height<=0:return None
    sides={'front':v[:,0], 'left':v[:,1], 'right':-v[:,1]}
    centre={k:(float(a.min())+float(a.max()))*.5 for k,a in sides.items()}
    counts={}
    i,j=contour_edges.T; lo=np.minimum(y[i],y[j]);hi=np.maximum(y[i],y[j])
    values=[]
    for view,rel,kind,_ in features:
        key=(view,rel)
        if key not in counts:
            flag=(lo<=rel)&(hi>rel)
            ii,jj=i[flag],j[flag]
            if ii.size<2:return None
            weight=(rel-y[ii])/(y[jj]-y[ii]); x=sides[view]
            hit=x[ii]+weight*(x[jj]-x[ii])
            counts[key]=(float(hit.min()),float(hit.max()))
        a,b=counts[key]
        values.append((centre[view]-a)/height if kind=='left' else (b-centre[view])/height)
    return np.array(values)


def pose_features_for(obj, records):
    v=native_world_vertices(obj)[stock_map]
    X,Y,Z=v.T; H=float(np.ptp(Z));z=(Z-Z.min())/H
    axes={'arm_left':X,'arm_right':-X,'left':Y,'right':-Y}
    j,k=contour_edges.T
    values=[]
    for view,f,_ in records:
        x=axes[view];mid=(x.min()+x.max())*.5
        if view.startswith('arm_'):
            edge=x[j];other=x[k];line=mid+(x.max()-mid)*f;values_on=z;origin=0.;divisor=1.
        else:
            edge=z[j];other=z[k];line=f;values_on=x;origin=mid;divisor=H
        sel=(np.minimum(edge,other)<=line)&(np.maximum(edge,other)>line)
        if not sel.any():return None
        a,b=j[sel],k[sel];t=(line-edge[sel])/(other[sel]-edge[sel])
        q=values_on[a]+t*(values_on[b]-values_on[a])
        values.append(((q.min()+q.max())*.5-origin)/divisor)
    return np.array(values)

def fit_detected_pose(obj,ref,initial,full_score):
    records=ref['pose_observations']
    target=np.array([o[2] for o in records])
    detected=pose_features_for(obj,records)
    if detected is None:raise ValueError('Native rig did not intersect measured pose guides')
    rows=[r for r in catalog if 'bone' in r and not r.get('distal')]
    names={v:np.array([i for i,o in enumerate(records) if o[0]==v]) for v in ('arm_left','arm_right','left','right')}
    avg=lambda v:{axis:float(np.sqrt(np.mean((target[idx]-v[idx])**2))) for axis,idx in names.items() if idx.size}
    before=avg(detected); best=sum(before.values())/len(before); best_values={}
    J=[]
    for r in rows:
        k=r['id']; x=initial[k];probe=.8 if x+.8<=r['max'] else -.8
        try:
            set_native(obj,{k:x+probe});candidate=pose_features_for(obj,records)
        finally:set_native(obj,{k:x})
        J.append((candidate-detected)/probe if candidate is not None else np.zeros_like(detected))
    A=np.column_stack(J)
    # Small damped joint rotations, scored on real projected centers rather than limb thickness.
    d=A.T@np.linalg.solve(A@A.T+(.017**2)*np.eye(len(records)),target-detected)
    after=before
    for fraction in (1.,.7,.45,.25,.125):
        trial={}
        for r,step in zip(rows,d):
            key=r['id'];x=initial[key]
            z=round(float(np.clip(x+np.clip(fraction*step,-5.,5.),r['min'],r['max'])),1)
            if abs(z-x)>.09:trial[key]=z
        if not trial:continue
        try:
            set_native(obj,trial)
            if not topology_is_valid(obj):continue
            measured=pose_features_for(obj,records)
            if measured is None:continue
            views=avg(measured)
            if any(views[v]>before[v]+.0015 for v in before):continue
            score=sum(views.values())/len(views)
            if score+.00012<best:best=score;best_values=trial;after=views
        finally:set_native(obj,{k:initial[k] for k in trial})
    set_native(obj,best_values)
    return best_values,{'method':'Orthographic silhouette centerlines; not inferred occluded joints',
       'reference_height_px':ref['reference_height_px'],'observations':records,
       'before_center_error':before,'after_center_error':after,'pose_evaluated':len(rows),
       'body_pose_guard_tolerance':.0015,'selected_degrees':best_values,
       'status':'improved' if best_values else ('already_aligned' if best<=.002 else 'not_aligned')}

def topology_is_valid(obj):
    j=native_world_vertices(obj)[:,[0,2,1]]*[1,1,-1]
    fitted=j[stock_map][stock_triangles]
    n=np.cross(fitted[:,1]-fitted[:,0],fitted[:,2]-fitted[:,0])
    return bool(np.isfinite(fitted).all() and not np.any(guard_faces & ((stock_normals*n).sum(axis=1)<=0)))

def refine_visible_regions(obj,ref,initial,chosen):
    features=ref['features'];target=np.array([f[3] for f in features])
    windows=ref['local_windows']; views=('front','left','right')
    masks={name:{v:np.array([i for i,x in enumerate(features) if x[0]==v and lo<=x[1]<=min(hi,.735 if name=='chest' and v=='front' else hi)])
                 for v in views} for name,(lo,hi) in windows.items()}
    inside=np.unique(np.concatenate([idx for group in masks.values() for idx in group.values()]))
    outside=np.setdiff1d(np.arange(len(target)),inside)
    if not len(inside) or any(len(idx)==0 for group in masks.values() for idx in group.values()):
        return chosen,None,{'status':'Not measurable in all three views'}
    zone_error=lambda v:{name:{view:float(np.sqrt(np.mean((target[idx]-v[idx])**2)))
                              for view,idx in group.items()} for name,group in masks.items()}
    avg=lambda e:float(np.mean([v for group in e.values() for v in group.values()]))
    base_values=dict(initial,**chosen)
    set_native(obj,chosen)
    base=features_for(obj,features);start=zone_error(base)
    accepted={};best=avg(start);body_pose=pose_features_for(obj,ref['pose_observations'])
    selected=base;applied=start;probes=[]; J=[]; used=[]
    allowed={'phenotype/cupsize','phenotype/firmness','torso/measure-bust-circ-decr-incr',
             'torso/measure-underbust-circ-decr-incr','torso/measure-hips-circ-decr-incr',
             'breast/breast-dist-decr-incr','breast/breast-trans-down-up',
             'breast/breast-volume-vert-down-up','buttocks/buttocks-volume-decr-incr',
             'hip/hip-scale-depth-decr-incr','hip/hip-scale-horiz-decr-incr',
             'hip/hip-scale-vert-decr-incr','hip/hip-trans-backward-forward','hip/hip-trans-down-up'}
    for row in [x for x in catalog if x['id'] in allowed and x['id'] not in ref.get('chest_form_held',())]:
        k=row['id']; prior=base_values[k];delta=.08 if prior+.08<=row['max'] else -.08
        try:
            set_native(obj,{k:prior+delta});q=features_for(obj,features)
        finally:set_native(obj,{k:prior})
        probes.append(k)
        if q is not None and np.linalg.norm((q-base)[inside])/abs(delta)>.004:
            J.append((q-base)/delta);used.append(row)
    rejected={'pose':0,'regions':0,'outside':0,'topology':0}
    if J:
        A=np.column_stack(J)
        outside_start=float(np.sqrt(np.mean((target[outside]-base[outside])**2)))
        def consider(proposal,region=None):
            nonlocal best,accepted,selected,applied
            if not proposal:return
            try:
                set_native(obj,proposal)
                if not topology_is_valid(obj):rejected['topology']+=1;return
                q=features_for(obj,features);chk=pose_features_for(obj,ref['pose_observations'])
                guard=[i for i,(v,f,_) in enumerate(ref['pose_observations'])
                       if v.startswith('arm_') or not any(lo<=f<=hi for lo,hi in windows.values())]
                if q is None or chk is None or np.max(np.abs(chk[guard]-body_pose[guard]))>.002:
                    rejected['pose']+=1;return
                other=float(np.sqrt(np.mean((target[outside]-q[outside])**2)))
                if other>outside_start+.0006:rejected['outside']+=1;return
                errors=zone_error(q)
                if any(errors[z][v]>start[z][v]+.00012 for z in windows for v in views):
                    rejected['regions']+=1;return
                if region:
                    focus=float(np.mean(list(errors[region].values())))
                    if focus<regional_best[region][0]:regional_best[region]=(focus,proposal)
                if avg(errors)+.00012<best:
                    best=avg(errors);accepted=proposal;selected=q;applied=errors
            finally:set_native(obj,{k:base_values[k] for k in proposal})

        regional_best={k:(float(np.mean(list(start[k].values()))),{}) for k in windows}
        hip=lambda k:('hip' in k or 'buttocks' in k)
        modes={None:np.ones(len(used),dtype=bool),
               'chest':np.array([not hip(row['id']) for row in used],dtype=bool),
               'hips':np.array([hip(row['id']) for row in used],dtype=bool)}
        cap=ref.get('regional_cap',.15)
        for region,mode in modes.items():
            rows=[row for row,keep in zip(used,mode) if keep]
            if not rows:continue
            for side_bias in (1.,1.8,3.):
                weights=np.full(len(target),.45)
                for name,group in masks.items():
                    for view,indices in group.items():
                        weight=2.5 if name==region else 1.
                        weights[indices]=weight*(side_bias if view!='front' else 1.)
                B=A[:,mode]*weights[:,None]
                delta=np.linalg.solve(B.T@B+.075**2*np.eye(B.shape[1]),B.T@((target-base)*weights))
                for f in (1.,.65,.40,.20):
                    proposal={}
                    for row,dx in zip(rows,delta):
                        k=row['id'];prior=base_values[k]
                        lo=max(row['min'],initial[k]-cap);hi=min(row['max'],initial[k]+cap)
                        v=round(float(np.clip(prior+f*dx,lo,hi)),2)
                        if abs(v-prior)>.009:proposal[k]=v
                    consider(proposal,region)
        consider({**regional_best['chest'][1],**regional_best['hips'][1]})
    set_native(obj,initial)
    report={'status':'Applied measured regional improvement' if accepted else 'No safe regional improvement; retained prior fit',
            'zones_bottom_to_top':windows,'before_normalized_rms':start,'after_normalized_rms':applied,
            'evaluated':probes,'applied':accepted,'rejected':rejected,
            'note':'Separate native chest and hip trials plus combined candidates. No view/region regression above 0.12 px RMS; joint angles unchanged.'}
    return {**chosen,**accepted},selected,report

def refine_distal_and_chest(obj,ref,initial,chosen):
    # Use chest edge errors and distal hand landmarks; lock unrelated regions.
    ordinary=ref['features']; normal_goal=np.array([f[3] for f in ordinary])
    views=('front','left','right')
    view_idx={v:np.array([i for i,k in enumerate(ordinary) if k[0]==v]) for v in views}
    hip_idx={v:np.array([i for i,k in enumerate(ordinary) if k[0]==v and .47<=k[1]<=.594]) for v in views}
    chest=ref.get('chest_close_features',[])
    hand=dict(ref.get('hand_features',{}))
    detail_goal=np.r_[[k[3] for k in chest],*[hand[k] for k in hand]]
    chest_idx={v:np.array([i for i,k in enumerate(chest) if k[0]==v],dtype=int) for v in views}
    hand_len=9 if ref.get('hand_plane') else 5
    hand_idx={k:np.arange(len(chest)+hand_len*j,len(chest)+hand_len*(j+1)) for j,k in enumerate(hand)}
    groups={**{'chest_'+v:i for v,i in chest_idx.items() if i.size},**hand_idx}
    pose_guard=np.array([i for i,(v,f,x) in enumerate(ref['pose_observations'])
                         if not v.startswith('arm_') or f<=.63],dtype=int)
    def detailed():
        vals=features_for(obj,chest)
        if vals is None:return None
        v=native_world_vertices(obj)[stock_map]; X,Y,Z=v.T; H=float(np.ptp(Z)); z=(Z-Z.min())/H
        j,k=contour_edges.T; mids=(X.min()+X.max())*.5
        extras=[]
        for tag in hand:
            x=X if tag=='image_right' else -X; mid=mids if tag=='image_right' else -mids
            reach=x.max()-mid
            extras.append(reach/H);bands=[]
            for f in (.83,.89,.94,.97):
                line=mid+reach*f
                sel=(np.minimum(x[j],x[k])<=line)&(np.maximum(x[j],x[k])>line)
                if not sel.any():return None
                a,b=j[sel],k[sel];t=(line-x[a])/(x[b]-x[a]);yy=z[a]+t*(z[b]-z[a])
                extras.append(float((yy.min()+yy.max())*.5));bands.append(float(yy.max()-yy.min()))
            if ref.get('hand_plane'):extras.extend(bands)
        return np.r_[vals,extras]
    def errs(goal,raw,idx):
        return {k:float(np.sqrt(np.mean((goal[ii]-raw[ii])**2))) for k,ii in idx.items() if ii.size}
    set_native(obj,chosen)
    base=detailed(); normal=features_for(obj,ordinary); posed=pose_features_for(obj,ref['pose_observations'])
    if base is None or normal is None or posed is None:
        set_native(obj,initial)
        return chosen,None,{'status':'Unmeasurable reference'}
    s0=errs(detail_goal,base,groups); v0=errs(normal_goal,normal,view_idx); h0=errs(normal_goal,normal,hip_idx)
    best_values=dict(initial,**chosen); best_detail=base; best_normal=normal
    baseline_values=dict(best_values)
    edits={}; tested={}; rejected={'topology':0,'other_views':0,'pose':0,'detail':0}
    front_edges=[i for i,(v,f,k,a) in enumerate(chest) if (v,k) in (('left','left'),('right','right'))]
    chest_rows=lambda key:key in ('phenotype/cupsize','phenotype/firmness','breast/breast-point-decr-incr',
        'breast/breast-dist-decr-incr','breast/breast-trans-down-up','breast/breast-volume-vert-down-up',
        'torso/measure-bust-circ-decr-incr','torso/measure-frontchest-dist-decr-incr',
        'torso/measure-underbust-circ-decr-incr','torso/torso-muscle-pectoral-decr-incr',
        'torso/torso-scale-depth-decr-incr')
    distal_rows=lambda key:key.startswith('hands/') or (key.startswith('pose/') and key.endswith(('_shoulder','_elbow'))) or \
        (key.startswith('arms/') and ('lowerarm-scale-horiz' in key or 'length' in key))
    for mode in (('hands','chest','wrist','plane') if ref.get('hand_plane') else ('hands','chest','wrist')):
        chosen_groups=[k for k in groups if k.startswith('chest_')] if mode=='chest' else list(hand)
        if not chosen_groups:continue
        selected=[x for x in catalog if (distal_rows(x['id']) if mode=='hands' else chest_rows(x['id'])
                  and x['id'] not in ref.get('chest_form_held',())
                  if mode=='chest' else x.get('distal')=='wrist_pitch' if mode=='wrist'
                  else x.get('distal') in ('wrist_roll','finger_pitch','wrist_pitch'))]
        tested[mode]=[x['id'] for x in selected]
        weight=np.zeros(len(base))
        for k in chosen_groups:
            ii=groups[k]; weight[ii]=1. if k!='chest_front' else 1.4
            if mode=='hands':weight[ii[0]]=1.7;weight[ii[3:5]]=1.45
            if mode=='wrist':weight[ii[0]]=1.7;weight[ii[3:5]]=2.2
            if mode=='plane':weight[ii[0]]=1.9;weight[ii[1:5]]=1.45;weight[ii[5:]]=2.5
            elif mode in ('hands','wrist') and hand_len==9:weight[ii[5:]]*=.26
        if mode=='chest':
            weight[front_edges]*=1.8
            if ref.get('hand_plane'):
                for v,kind in (('left','left'),('right','right')):
                    ids=np.array([i for i,(vv,f,k,t) in enumerate(chest) if vv==v and k==kind])
                    if len(ids)>4:
                        curve=detail_goal[ids]; tip=np.argmax(curve-np.linspace(curve[0],curve[-1],len(curve)))
                        weight[ids]*=1+.85*np.exp(-((np.arange(len(ids))-tip)/3.3)**2)
        objective=lambda q:float(np.mean(((detail_goal-q)*weight)**2))
        for _ in range(2):
            start=best_detail.copy(); saved=dict(best_values); axes=[]; usable=[]
            for row in selected:
                k=row['id'];old=saved[k];d=(.6 if 'bone' in row else .08)
                if old+d>row['max']:d=-d
                try:
                    set_native(obj,{k:old+d});v=detailed()
                finally:set_native(obj,{k:old})
                if v is not None and np.linalg.norm((v-start)*weight)>.0002:
                    unit=5. if 'bone' in row else 1.
                    axes.append((v-start)*weight*unit/d);usable.append((row,unit))
            if not axes:break
            A=np.column_stack(axes); g=(detail_goal-start)*weight
            proposals=[]
            for damp in (.028,.065,.12):
                dm=np.linalg.solve(A.T@A+damp*damp*np.eye(A.shape[1]),A.T@g)
                for scale in (1.,.65,.35):
                    proposals.append(dm*scale)
            for j,(row,unit) in enumerate(usable):
                d=np.zeros(len(usable));a=A[:,j]; dd=float(a@g/(a@a+.003))
                d[j]=dd;proposals.append(d)
            for steps in proposals:
                update={}
                for (row,unit),dx in zip(usable,steps):
                    k=row['id']; old=saved[k];cap=(12. if row.get('distal')!='finger_pitch' else 8.) if mode in ('wrist','plane') else 2.8 if 'bone' in row else (.33 if mode=='hands' else .37)
                    val=round(float(np.clip(old+dx*unit,max(row['min'],baseline_values[k]-cap),min(row['max'],baseline_values[k]+cap))),3)
                    if abs(val-old)>.005:update[k]=val
                if not update:continue
                try:
                    set_native(obj,update)
                    if not topology_is_valid(obj):rejected['topology']+=1;continue
                    v=detailed(); q=features_for(obj,ordinary); j=pose_features_for(obj,ref['pose_observations'])
                    if v is None or q is None or j is None or np.max(np.abs(j[pose_guard]-posed[pose_guard]))>.006:
                        rejected['pose']+=1;continue
                    sc=errs(normal_goal,q,view_idx); hp=errs(normal_goal,q,hip_idx);cur=errs(detail_goal,v,groups)
                    if any(sc[k]>v0[k]+.00045 for k in views) or any(hp[k]>h0[k]+.00025 for k in h0):
                        rejected['other_views']+=1;continue
                    prev=errs(detail_goal,start,groups)
                    if any(cur[k]>prev[k]+.00035 for k in groups):
                        rejected['detail']+=1;continue
                    if mode=='chest' and front_edges and (np.mean(v[front_edges]-start[front_edges])<-.00012):
                        rejected['detail']+=1;continue
                    if objective(v)+1e-8<objective(best_detail):
                        best_values=dict(saved,**update);best_detail=v;best_normal=q
                finally:set_native(obj,{k:saved[k] for k in update})
            changed={k:v for k,v in best_values.items() if v!=saved[k]}
            if not changed:break
            set_native(obj,changed);edits.update(changed)
    set_native(obj,initial)
    return {**chosen,**edits},best_normal,{'status':'Applied only measured native improvements' if edits else 'No safe improvement',
        'evaluated':tested,'applied':edits,'normalized_rms_before':s0,'normalized_rms_after':errs(detail_goal,best_detail,groups),
        'hands_reference':hand,'hands_before':{k:base[ii].tolist() for k,ii in hand_idx.items()},
        'hands_after':{k:best_detail[ii].tolist() for k,ii in hand_idx.items()},
        'visible_chest_forward_mean_delta':float(np.mean(best_detail[front_edges]-base[front_edges])) if front_edges else None,
        'balanced_chest':({'mode':'equal_weight_profiles','before_shared_rms':{k:v for k,v in s0.items() if k.startswith('chest_')},
            'after_shared_rms':{k:v for k,v in errs(detail_goal,best_detail,groups).items() if k.startswith('chest_')},
            'original_profile_rms':errs(np.array([r[3] for r in ref['chest_bilateral_balance']['original_detail']]),best_detail,{k:v for k,v in groups.items() if k.startswith('chest_')})}
            if ref.get('chest_bilateral_balance') else None),
        'rejected':rejected,'note':'Front fingertip reach, elevation and visible hand-band thickness. Native wrist pitch/roll and finger-base angles are separately guarded. Chest crest and contour use both side views.'}


def refine_limb_sections(obj,ref,initial,chosen):
    records=ref['limb_sections']
    if not records:return chosen,None,{'status':'No visible T-pose limb sections'}
    target=np.array([r[3] for r in records])
    groups={n:np.array([i for i,r in enumerate(records) if r[0].startswith(prefixes)],dtype=int)
            for n,prefixes in [('armpits',('armpit',)),('arms',('upper_arm','elbow_region','forearm')),('inner legs',('inner_leg',))]}
    groups={k:v for k,v in groups.items() if len(v)}
    def merge_cut(points,axis,line):
        tri=points[stock_triangles]
        aa=tri[:,:,axis];bb=tri[:,:,1-axis]
        use=(aa.min(axis=1)<=line)&(aa.max(axis=1)>line)
        aa,bb=aa[use],bb[use]
        other=np.roll(aa,1,axis=1); dst=np.roll(bb,1,axis=1)
        cross=(np.minimum(aa,other)<=line)&(np.maximum(aa,other)>line)
        edges=bb+np.divide((line-aa)*(dst-bb),other-aa,out=np.zeros_like(bb),where=cross)
        low=np.where(cross,edges,np.inf).min(axis=1);high=np.where(cross,edges,-np.inf).max(axis=1)
        intervals=[]
        for l,r in sorted(zip(low,high)):
            if l>r:continue
            if intervals and l<=intervals[-1][1]+.00065:intervals[-1][1]=max(r,intervals[-1][1])
            else:intervals.append([l,r])
        return intervals
    def observed():
        v=native_world_vertices(obj)[stock_map]; H=float(np.ptp(v[:,2]))
        xy=np.column_stack(((v[:,0]-(v[:,0].min()+v[:,0].max())*.5)/H,(v[:,2]-v[:,2].min())/H))
        cuts={}; vals=[]
        for key,kind,line,_ in records:
            axis=0 if kind.startswith('arm_') or kind=='gap_start' else 1
            if (axis,line) not in cuts:cuts[axis,line]=merge_cut(xy,axis,line)
            cc=cuts[axis,line]
            if kind=='gap_start':
                # Exact front intersection at the marked corridor, not a width measured below it.
                center=[l for l,r in cc if l<.56<=r]
                if not center:return None
                vals.append(max(.37,min(.56,center[0])))
            elif axis==0:
                cc=[(max(l,.66),min(r,.90)) for l,r in cc if l<.90 and r>.66]
                if not cc:return None
                vals.append(max(r for l,r in cc) if kind=='arm_high' else min(l for l,r in cc))
            elif any(l<=0<=r for l,r in cc):
                vals.append(0.)
            else:
                side=[r for l,r in cc if r<0] if kind=='gap_left' else [l for l,r in cc if l>0]
                if not side:return None
                vals.append(max(side) if kind=='gap_left' else min(side))
        return np.array(vals)
    def error(goal,arr,indices):return {k:float(np.sqrt(np.mean((goal[ix]-arr[ix])**2))) for k,ix in indices.items()}
    ordinary=ref['features']; goal=np.array([f[3] for f in ordinary])
    # Front arm rows are the target, not a guard against correcting the target.
    # Protect central head/torso and lower legs separately and keep both profiles.
    guards={v:np.array([i for i,r in enumerate(ordinary) if r[0]==v and
        (v!='front' or r[1]<.34 or .49<=r[1]<=.67 or r[1]>.87)],dtype=int)
        for v in ('front','left','right')}
    for v in ('left','right'):
        guards[v+' hip']=np.array([i for i,r in enumerate(ordinary) if r[0]==v and .405<=r[1]<=.595],dtype=int)
    set_native(obj,chosen)
    base=observed(); normal=features_for(obj,ordinary)
    if base is None or normal is None:
        set_native(obj,initial)
        return chosen,None,{'status':'Mesh section not measurable'}
    m=error(target,base,groups); protection=error(goal,normal,guards)
    axes=['left','right']; pose_guard=[i for i,(v,f,_) in enumerate(ref['pose_observations']) if v in axes or f>=.84]
    p0=pose_features_for(obj,ref['pose_observations'])
    baseline=dict(initial,**chosen); selected={}; result=m; out=normal
    best=float(np.mean(list(m.values()))); tested=[]; J=[]; steps=[]; independent=[]
    byid={r['id']:r for r in catalog}
    settings=[('arms',n) for n in ('upperarm-muscle','upperarm-scale-vert','upperarm-shoulder-muscle',
                'upperarm-scale-horiz','lowerarm-muscle','lowerarm-scale-vert','lowerarm-scale-horiz')]
    settings += [('legs',n) for n in ('leg-valgus','upperleg-fat','upperleg-muscle','upperleg-scale-horiz','upperleg-scale-vert','upperleg-scale-depth')]
    controls=[[f'{area}/{s}-{name}-decr-incr' for s in ('l','r')] for area,name in settings]
    controls += [[f'arms/{key}-decr-incr'] for key in ('measure-upperarm-circ','measure-upperarm-length','measure-lowerarm-length')]
    controls += [['legs/measure-thigh-circ-decr-incr'],['torso/measure-shoulder-dist-decr-incr'],
                 ['pelvis/pelvis-tone-decr-incr'],['hip/hip-scale-vert-decr-incr'],
                 ['hip/hip-trans-down-up'],['hip/hip-scale-horiz-decr-incr'],
                 ['hip/hip-scale-depth-decr-incr']]
    for key in ('shoulder','elbow','hip','knee'):
        controls.append([f'pose/{side}_{key}' for side in ('left','right')])
    for keys in controls:
        if any(k not in byid for k in keys):continue
        is_pose='bone' in byid[keys[0]]
        probe=1. if is_pose else .07
        # Probe both physical directions. Choose the response pointing toward the observed residual.
        candidates=[]
        for direction in (-1,1):
            trial={k:float(np.clip(baseline[k]+probe*direction,byid[k]['min'],byid[k]['max'])) for k in keys}
            try:
                set_native(obj,trial);q=observed()
                if q is not None:candidates.append((float(np.dot(target-base,q-base)),q,trial))
            finally:set_native(obj,{k:baseline[k] for k in keys})
        tested.extend(keys)
        if not candidates:continue
        _,q,trial=max(candidates,key=lambda c:c[0])
        if np.linalg.norm(q-base)<.00012:continue
        J.append(q-base);steps.append({k:v-baseline[k] for k,v in trial.items()})
        independent.extend({k:v-baseline[k] for k,v in trial0.items()}
            for _,q0,trial0 in candidates if np.linalg.norm(q0-base)>=.00012)
    rejected={'topology':0,'outside':0,'limb':0,'pose':0}
    if J:
        A=np.column_stack(J)
        def consider(amount, vectors=None):
            nonlocal best,selected,result,out
            vectors=steps if vectors is None else vectors
            proposal={}
            for q,steps0 in zip(amount,vectors):
                for k,step in steps0.items():
                    row=byid[k]; is_pose='bone' in row
                    cap=2. if is_pose else (.42 if k in ('hip/hip-scale-vert-decr-incr','hip/hip-trans-down-up') else .18)
                    low=max(row['min'],baseline[k]-cap); high=min(row['max'],baseline[k]+cap)
                    now=round(float(np.clip(baseline[k]+q*step,low,high)),1 if is_pose else 3)
                    if abs(now-baseline[k])>.0006:proposal[k]=now
            if not proposal:return
            try:
                set_native(obj,proposal)
                if not topology_is_valid(obj):rejected['topology']+=1;return
                q=observed()
                if q is None:return
                e=error(target,q,groups)
                if any(e[k]>m[k]+.0005 for k in groups):
                    rejected['limb']+=1;return
                valid=features_for(obj,ordinary)
                if valid is None or any(n>protection[k]+(.0013 if k=='front' else .001)
                    for k,n in error(goal,valid,guards).items()):
                    rejected['outside']+=1;return
                pose=pose_features_for(obj,ref['pose_observations'])
                if pose is None or p0 is None or np.max(np.abs(pose[pose_guard]-p0[pose_guard]))>.002:
                    rejected['pose']+=1;return
                rank=float(np.mean(list(e.values())))
                if rank+.00016<best:best,selected,result,out=rank,proposal,e,valid
            finally:set_native(obj,{k:baseline[k] for k in proposal})
        for group in (None,*groups):
            weight=np.ones(len(target))
            if group:weight[groups[group]]=2.3
            else:
                for ix in groups.values():weight[ix]=1/np.sqrt(len(ix))
            B=A*weight[:,None]
            fit=np.linalg.solve(B.T@B+(max(.00075,.12*np.linalg.norm(B,ord=2))**2)*np.eye(B.shape[1]),B.T@((target-base)*weight))
            for s in (1.,.60,.32):consider(np.clip(fit*s,-2.35,2.35))
        for d in independent:
            for scale in (.55,1.25,1.85):consider([scale],[d])
        # Native pelvis vertical scale moves the bottom edge preferentially; combine
        # small lifts with the existing hip translation rather than moving all thighs.
        if 'inner legs' in groups:
            hkeys={'hip/hip-scale-vert-decr-incr':-.07,'hip/hip-trans-down-up':.07}
            if all(k in byid for k in hkeys):
                for blend in ((1.,0.),(2.,.3),(3.,.55),(4.,.75),(5.,1.2)):
                    consider(blend,[{k:v} for k,v in hkeys.items()])
    set_native(obj,initial)
    return {**chosen,**selected},(out if selected else None),{
        'status':'Applied guarded improvement' if selected else 'No safe measured improvement; kept prior fit',
        'baseline_normalized_rms':m,'selected_normalized_rms':result,
        'controls_probed':tested,'controls_applied':selected,'rejected':rejected,
        'method':'Matched front orthographic section edges; side profiles, lower hips, distal pose and triangle integrity guarded.'}


def fit_head_profile(obj, reference, initial, body_weights):
    # Dedicated native pass: translate the head first, then adjust skull depth
    # only when it improves both profiles without undoing the centre alignment.
    position='head/head-trans-backward-forward'
    depth='head/head-scale-depth-decr-incr'
    if not reference or any(k not in initial for k in (position,depth)):
        return {},{'status':'Skipped: insufficient reliable side-head measurements'}
    limits={r['id']:(r['min'],r['max']) for r in catalog if r['id'] in (position,depth)}
    original={k:body_weights.get(k,initial[k]) for k in (position,depth)}
    desired=np.asarray([r[3] for r in reference],dtype=float).reshape(-1,2)
    plane=np.asarray([r[0] for r in reference[::2]])
    def measure():
        p=features_for(obj,reference)
        if p is None:return None
        diff=p.reshape(-1,2)-desired
        center=(diff[:,1]-diff[:,0])*.5
        half_depth=(diff[:,1]+diff[:,0])*.5
        return {'center':float(np.sqrt(np.mean(center**2))),
                'depth':float(np.sqrt(np.mean(half_depth**2))),
                'contour':float(np.sqrt(np.mean(diff**2))),
                'views':{view:float(np.sqrt(np.mean(diff[plane==view]**2)))
                         for view in ('left','right') if (plane==view).any()}}
    set_native(obj,body_weights)
    baseline=measure()
    if baseline is None:
        return {},{'status':'Skipped: no complete native head profile'}
    selected=dict(original)
    trials=0
    checks={}
    def test(candidate):
        nonlocal trials
        key=tuple(candidate.values())
        if key in checks:return checks[key]
        trials+=1
        set_native(obj,candidate)
        measured=measure() if topology_is_valid(obj) else None
        checks[key]=measured
        return measured
    def refine(axis, metric, anchor, guard):
        best=anchor
        bound=limits[axis]
        for steps in (np.arange(-1.,1.01,.25),np.arange(-.20,.21,.05)):
            base=selected[axis] if len(steps)!=9 or steps[0]>-.9 else original[axis]
            for delta in steps:
                value=round(float(np.clip(base+delta,*bound)),2)
                if value==selected[axis]:continue
                trial={**selected,axis:value}
                measured=test(trial)
                if measured is None or not guard(measured):continue
                if measured[metric]+.0001<best[metric]:
                    selected[axis]=value
                    best=measured
        return best
    def views_ok(m,prior,tol):
        return all(v<=prior['views'][k]+tol for k,v in m['views'].items())
    # A width mismatch can keep edge RMS high; do not let it override the
    # median-axis translation choice unless a profile actually gets worse.
    try:
        placed=refine(position,'center',baseline,
                      lambda m:views_ok(m,baseline,.00045) and m['depth']<=baseline['depth']+.0005)
        sized=refine(depth,'depth',placed,
                     lambda m:views_ok(m,placed,.0003) and m['center']<=placed['center']+.00065)
        if sized['contour']+.00015>=baseline['contour']:
            selected=dict(original); sized=baseline
    finally:
        set_native(obj,original)
    applied={k:v for k,v in selected.items() if abs(v-original[k])>.009}
    return applied,{'status':'Applied measured native head position/depth' if applied else 'No safe head-profile improvement',
                    'before':baseline,'after_position':placed,'after':sized,
                    'applied':applied,'trials':trials,'samples_by_view':{k:int(np.sum(plane==k)) for k in ('left','right')},
                    'units':'fraction of whole reference height','front_identity_controls_held':True}



def fit_native_chest_shape(obj, records, baseline):
    # Jointly fit chest volume/firmness before surface alignment.
    keys=('phenotype/cupsize','phenotype/firmness')
    seed={k:baseline[k] for k in keys}
    if len(records)<48:return {},{'status':'insufficient side profile'}
    e0,e1=contour_edges.T
    anatomical=np.all(np.abs(stock_vertices[contour_edges,0])<.117*np.ptp(stock_vertices[:,1]),axis=1)
    i,j=e0[anatomical],e1[anatomical]
    f=np.linspace(.645,.817,87)
    group={}
    for name,y,edge,value in records:
        group.setdefault(name,{}).setdefault(y,{})[edge]=value
    vals=[]
    for name in ('left','right'):
        front='left' if name=='left' else 'right'
        back='right' if name=='left' else 'left'
        usable=[(y,a[front],a[back]) for y,a in sorted(group.get(name,{}).items()) if front in a and back in a]
        if len(usable)<15:return {},{'status':'insufficient paired rows'}
        vals.append(np.array(usable))
    rows=vals[0][:,0]
    if vals[1].shape!=vals[0].shape or not np.allclose(rows,vals[1][:,0]):
        return {},{'status':'inconsistent side rows'}
    goals=np.array([a[:,1]+a[:,2] for a in vals])
    if np.max(abs(goals[0]-goals[1]))>.009:return {},{'status':'side references disagree'}
    lo=(rows>=.668)&(rows<=.711); core=(rows>.711)&(rows<=.755)
    main=lo|core; anchors=(rows<.668)|(rows>.781)
    hold=(np.arange(len(rows))//3)%4==1
    span=np.array([np.mean(goals[:,anchors],axis=1)]).T
    # Compare chest prominence over the neighbouring rib profile, not arbitrary image offset.
    def observe():
        p=native_world_vertices(obj)[stock_map]
        H=float(np.ptp(p[:,2])); y=(p[:,2]-p[:,2].min())/H
        yy=y[j]-y[i]; z=p[:,1]
        low=np.minimum(y[i],y[j]); high=np.maximum(y[i],y[j])
        widths=[]
        for l in f:
            use=(low<=l)&(l<high)
            hit=z[i[use]]+((l-y[i[use]])/yy[use])*(z[j[use]]-z[i[use]])
            if len(hit)<2:return None
            widths.append(np.ptp(hit)/H)
        return np.array(widths)
    def evaluate(curve):
        best=None
        for shift in np.linspace(-.018,.018,13):
            fitted=np.interp(rows-shift,f,curve)
            error=(fitted-np.mean(fitted[anchors]))[None,:]-(goals-span)
            train=main&~hold; test=main&hold
            rms=lambda ii:np.sqrt(np.mean(error[:,ii]**2,axis=1))
            # Use the upper and lower edges of the visible cup without treating
            # overall height or translation as a size adjustment.
            v=float(np.mean(rms(train)))+.07*abs(shift)
            if best is None or v<best[0]:best=(v,rms(test),float(np.mean(rms(lo))),shift)
        return best
    begin=observe()
    if begin is None:return {},{'status':'no measurable torso contour'}
    before=evaluate(begin);best=(before,seed)
    count=0
    def visit(cup,firm):
        nonlocal best,count
        pair=dict(zip(keys,(round(float(cup),3),round(float(firm),3))))
        if pair==seed:return
        set_native(obj,pair)
        try:
            curve=observe();count+=1
            if curve is None:return
            rank=evaluate(curve)
            cost=rank[0]+.0007*sum(abs(pair[k]-seed[k]) for k in keys)
            if (cost>best[0][0]-.00012 or np.any(rank[1]>before[1]-.00015) or
                    rank[2]>before[2]+.00055 or not topology_is_valid(obj)):return
            best=((cost,*rank[1:]),pair)
        finally:set_native(obj,seed)
    for cup in np.unique(np.clip(seed[keys[0]]+np.array([-.24,-.12,0.,.12,.24]),.04,.96)):
        for firm in np.unique(np.clip(seed[keys[1]]+np.array([-.32,-.16,0.,.16,.32]),.04,.96)):
            visit(cup,firm)
    c,b=map(best[1].get,keys)
    for cup in np.clip(c+np.array([-.045,0.,.045]),.04,.96):
        for firm in np.clip(b+np.array([-.065,0.,.065]),.04,.96):visit(cup,firm)
    # Fit vertical distribution with the actual MPFB targets. A translated
    # whole profile can conceal a low apex, so score these in the locked frame.
    vertical=('breast/breast-trans-down-up','breast/breast-volume-vert-down-up')
    if all(k in baseline for k in vertical) and anchors.any() and lo.any() and main.sum()>=12 and (main&hold).any():
        seed4={**best[1],**{k:baseline[k] for k in vertical}}
        def locked(curve):
            # Allow for the subsequent bounded lift, tapered at the rib and collar.
            support=np.interp(rows,[.651,.685,.714,.745,.779,.797],[0.,.1,1.,1.,.25,0.])
            shift=np.clip(best[0][3],0.,.012)
            z=np.interp(rows-shift*support,f,curve)
            delta=(z-z[anchors].mean())[None,:]-(goals-span)
            region=(rows>=.668)&(rows<=.777)
            def err(mask):return np.sqrt(np.mean(delta[:,mask]**2,axis=1))
            slope=np.diff(z[region],2)
            return (float(err(region&~hold).mean()+.25*np.max(abs(slope))),err(region&hold),err(lo))
        try:
            set_native(obj,seed4)
            curve=observe()
            if curve is not None:
                base=locked(curve); optimum=base[0]; selected=seed4
                for dc,df in ((0.,0.),(.03,.05),(-.03,.05)):
                    for up in (0.,.15,.30):
                        for fullness in (0.,.2,.4):
                            trial=dict(zip(keys+vertical,(float(np.clip(seed4[keys[0]]+dc,.04,.96)),
                                float(np.clip(seed4[keys[1]]+df,.04,.96)),up,fullness)))
                            set_native(obj,trial); count+=1
                            curve=observe()
                            if curve is None:continue
                            cost,test,lower=locked(curve)
                            cost+=.00015*(up+fullness)+.005*(abs(dc)+abs(df))
                            if (cost<optimum-.00003 and np.all(test<base[1]) and
                                    np.all(lower<=base[2]+.00055) and topology_is_valid(obj)):
                                optimum=cost;selected=trial
                set_native(obj,selected)
                best=(evaluate(observe()),selected)
        finally:set_native(obj,{k:baseline[k] for k in seed4})
    change={k:v for k,v in best[1].items() if abs(v-baseline[k])>1e-6}
    return change,{'status':'applied' if change else 'retained','tested':count,'values':best[1],
                   'before_holdout':before[1].tolist(),'after_holdout':best[0][1].tolist(),
                   'profile_vertical_registration':float(best[0][3])}


def solve_native(obj, ref):
    features=ref['features']; target=np.array([f[3] for f in features])
    initial={k:v['value'] for k,v in read_native(obj).items()}
    original=dict(initial)
    detected_pose=ref.get('pose_order')=='detected_pose_then_shape'
    pose_values_selected={}; pose_report=None
    if detected_pose:
        pose_values_selected,pose_report=fit_detected_pose(obj,ref,initial,None)
        initial.update(pose_values_selected)
        pose_baseline=pose_features_for(obj,ref['pose_observations'])
        pose_goal=np.array([x[2] for x in ref['pose_observations']])
        pose_planes={v:np.array([i for i,x in enumerate(ref['pose_observations']) if x[0]==v])
                     for v in set(x[0] for x in ref['pose_observations'])}
        pose_after={v:float(np.sqrt(np.mean((pose_goal[idx]-pose_baseline[idx])**2))) for v,idx in pose_planes.items()}
    result={'method':'Native MPFB measured slider effects','references':ref['references'],
            'evaluated':0,'pose_evaluated':0,'informative':0,'proposed':{},'limits':'Full front and separate left/right contours; significant per-view regressions are rejected (under 1 px RMS tolerance at 1024 px). Native body and joint-angle probes; cap body change at 0.15 and pose at 5 degrees per run; reject folded geometry.'}
    # Orthographic silhouettes cannot establish identity or absolute height.
    # Measure these sliders too, but don't let them stand in for another feature.
    if detected_pose:
        result['pose_evaluated']=pose_report['pose_evaluated']
        result['pose_phase']=pose_report
        result['order']=['detect reference pose','register height','fit joint angles','fit native body dimensions']
        if pose_report['status']=='not_aligned':
            result['reason']='Pose could not be improved with allowed joint angles; body sizing withheld.'
            return result
    held={'phenotype/'+k for k in ('age','gender','height','african','asian','caucasian')}
    if ref.get('separate_face_shape'):
        held.update(r['id'] for r in catalog if r['id'].split('/',1)[0] in
            ('head','forehead','nose','chin','cheek','ears','eyebrows','eyes','mouth','expression'))
    held.update(ref.get('chest_form_held',()))
    symmetry_held={'asym/asymm-breast-1-l-r','asym/asymm-trunk-1-l-r'} if ref.get('chest_bilateral_balance') else set()
    result['manual_only']=sorted(held)
    if symmetry_held:result['excluded_asymmetry_controls']=sorted(symmetry_held)
    result['manual_only_reason']='Age, gender, ancestry and absolute height are not determined by normalized outlines.'
    base=features_for(obj,features)
    if base is None or not len(target):
        result['reason']='No comparable baseline contour'; return result
    macros={r['id']:initial[r['id']] for r in catalog if 'macro' in r}
    J=[]; ids=[]
    for r in catalog:
        if detected_pose and 'bone' in r:continue
        k=r['id']; x=initial[k]
        unit=8. if 'bone' in r else 1.
        step=.1*unit if x+.1*unit<=r['max'] else -.1*unit
        try:
            set_native(obj,{k:x+step}); v=features_for(obj,features)
        finally:set_native(obj,macros if 'macro' in r else {k:x})
        result['pose_evaluated' if 'bone' in r else 'evaluated']+=1
        if v is None:continue
        d=(v-base)*unit/step
        if k not in held|symmetry_held and np.linalg.norm(d)>.006:J.append(d);ids.append(r)
    result['informative']=len(J)
    base=features_for(obj,features)
    planes={name:np.array([i for i,f in enumerate(features) if f[0]==name])
            for name in ('front','left','right') if any(f[0]==name for f in features)}
    def score(v):
        return {name:float(np.sqrt(np.mean((target[idx]-v[idx])**2)))
                for name,idx in planes.items()} if v is not None else None
    start_score=score(base)
    before=best=float(np.mean(list(start_score.values())));chosen={}; chosen_values=base
    result['views_before']=start_score
    result['rejected_view_regression']=0
    if J:
        A=np.column_stack(J);damping=.13
        trials=[]
        body_ids=np.array(['bone' not in r for r in ids],dtype=bool)
        for side_bias in (1.,1.8,3.):
            weight=np.ones(len(target))
            for name,idx in planes.items():
                if name!='front':weight[idx]=side_bias
            for mode in (body_ids,np.ones(len(ids),dtype=bool)):
                B=A[:,mode]*weight[:,None]
                if not B.shape[1]:continue
                delta=np.zeros(len(ids))
                delta[mode]=B.T@np.linalg.solve(B@B.T+damping**2*np.eye(len(target)),(target-base)*weight)
                trials.extend((delta,f) for f in (1.,.5,.25,.125))
        result['rejected_topology']=0
        for delta, fraction in trials:
            trial={}
            for r,d in zip(ids,delta):
                k=r['id']; x=initial[k]
                pose='bone' in r
                limit=5. if pose else .15
                z=round(float(np.clip(x+np.clip(fraction*d*(8. if pose else 1.),-limit,limit),r['min'],r['max'])),1 if pose else 2)
                if abs(z-x)>(.09 if pose else .014):trial[k]=z
            if not trial:continue
            try:
                set_native(obj,trial)
                if not topology_is_valid(obj):
                    result['rejected_topology']+=1
                    continue
                if detected_pose:
                    check_pose=pose_features_for(obj,ref['pose_observations'])
                    if check_pose is None or any(float(np.sqrt(np.mean((pose_goal[ii]-check_pose[ii])**2)))>
                                                pose_after[k]+.0015 for k,ii in pose_planes.items()):
                        result['rejected_view_regression']+=1
                        continue
                fitted=features_for(obj,features)
                scores=score(fitted)
                if scores is None or any(scores[v]>start_score[v]+.0009 for v in planes):
                    result['rejected_view_regression']+=1
                    continue
                error=float(np.mean(list(scores.values())))
                if error+max(.0002,.008*before)<best:
                    best=error;chosen=trial;chosen_values=fitted
            finally:set_native(obj,{**macros,**{k:initial[k] for k in trial}})
    # Add only a measured pose improvement on top of a safe shape candidate;
    # also try symmetric joint pairs so each side isn't fitted in isolation.
    pose_rows={r['id']:r for r in catalog if 'bone' in r}
    if pose_rows and not detected_pose:
        set_native(obj,chosen)
        pose_baseline=score(chosen_values)
        test_count=0
        for name in ('shoulder','elbow','hip','knee','ankle'):
            pair=[k for k in pose_rows if k.endswith('_'+name)]
            offset_now={k:chosen.get(k,initial[k]) for k in pair}
            best_pose=None
            for sign in (-1.,1.):
                for amount in (.5,1.,2.,3.5):
                    test_count+=1
                    update={k:round(float(np.clip(offset_now[k]+sign*amount,
                        max(pose_rows[k]['min'],initial[k]-5.),
                        min(pose_rows[k]['max'],initial[k]+5.))),1) for k in pair}
                    try:
                        set_native(obj,update)
                        if not topology_is_valid(obj):continue
                        measured=features_for(obj,features); scores=score(measured)
                        if scores is None or any(scores[v]>pose_baseline[v]+.0009 for v in planes):continue
                        if any(scores[v]>start_score[v]+.0009 for v in planes):continue
                        error=float(np.mean(list(scores.values())))
                        if error+.00008<best:best_pose=(update,measured);best=error
                    finally:set_native(obj,offset_now)
            if best_pose:
                updated,chosen_values=best_pose
                set_native(obj,updated)
                chosen.update({k:v for k,v in updated.items() if abs(v-initial[k])>.09})
                for k in updated:
                    if abs(updated[k]-initial[k])<=.09:chosen.pop(k,None)
        set_native(obj,initial)
        result['pose_pair_trials']=test_count
    if detected_pose:
        if ref.get('local_windows') and pose_report and pose_report['status'] in ('improved','already_aligned'):
            chosen,regional_mesh,regional_report=refine_visible_regions(obj,ref,initial,chosen)
            result['regional_refinement']=regional_report
            if regional_mesh is not None:
                chosen_values=regional_mesh
                best=float(np.mean(list(score(chosen_values).values())))
        if ref.get('fine_tune')=='distal_hand_and_chest':
            chosen,new_features,fine_report=refine_distal_and_chest(obj,ref,initial,chosen)
            result['hand_chest_fine_tune']=fine_report
            if new_features is not None:
                chosen_values=new_features
                best=float(np.mean(list(score(chosen_values).values())))
        if ref.get('limb_sections'):
            chosen,limb_fit,limb_report=refine_limb_sections(obj,ref,initial,chosen)
            result['limb_section_refinement']=limb_report
            if limb_fit is not None:
                chosen_values=limb_fit
                best=float(np.mean(list(score(chosen_values).values())))
        chosen={**pose_values_selected,**chosen}
        set_native(obj,original)
        result['limits']='Height-normalized measurement frame, detected front/side pose first, then pose locked during body sizing. Each view and triangle integrity checked.'
    if ref.get('native_chest_shape_curve'):
        base_weights={**initial,**chosen}
        set_native(obj,base_weights)
        # Re-evaluate after joint and general torso alignment; do not fit against stock proportions.
        change,chest_size_report=fit_native_chest_shape(obj,ref['native_chest_shape_curve'],base_weights)
        result['native_chest_shape_fit']=chest_size_report
        if change:
            set_native(obj,change)
            fresh=features_for(obj,features)
            if fresh is not None:
                chosen.update(change);chosen_values=fresh
                best=float(np.mean(list(score(fresh).values())))
        set_native(obj,original)
    if ref.get('head_profile'):
        body_weights={**initial,**chosen}
        head_changes,head_review=fit_head_profile(obj,ref['head_profile'],initial,body_weights)
        result['head_profile_fit']=head_review
        if head_changes:
            chosen.update(head_changes)
            set_native(obj,{**body_weights,**head_changes})
            measured=features_for(obj,features)
            if measured is not None:
                chosen_values=measured
                best=float(np.mean(list(score(measured).values())))
        set_native(obj,original)
    result['views_after']=score(chosen_values)
    result['max_absolute_edge_error_fraction']={v:float(np.max(np.abs(target[idx]-chosen_values[idx]))) for v,idx in planes.items()}
    result['exact_at_sampled_edges']=all(d<=.0005 for d in result['max_absolute_edge_error_fraction'].values())
    result.update(proposed=chosen,before_error=round(before,6),after_error=round(best,6),
         reason='Measured improvement; applied native values.' if chosen else 'No safe measured improvement; kept current values.')
    return result

def read_weights(obj):
    if weights is None:
        return {}
    result={}
    for key,stems in targets.items():
        sides=[]
        for stem in stems:
            pair=[]
            for suffix in ("-incr","-decr"):
                name=TargetService.filename_to_shapekey_name(str(target_root/(stem+suffix+".target.gz")))
                pair.append(TargetService.get_target_value(obj,name))
            sides.append(round(pair[0]-pair[1],6))
        result[key]={"value":sides[0] if all(v==sides[0] for v in sides) else None,
                     "sides":sides}
    return result

def apply_weights(obj):
    for key,value in weights.items():
        for stem in targets[key]:
            for suffix,level in (("-incr",max(value,0)),("-decr",max(-value,0))):
                path=target_root/(stem+suffix+".target.gz")
                name=TargetService.filename_to_shapekey_name(str(path))
                blocks=obj.data.shape_keys.key_blocks
                if name in blocks:
                    TargetService.set_target_value(obj,name,level)
                elif level:
                    TargetService.load_target(obj,str(path),weight=level)
    bpy.context.view_layer.update()

def evaluate(path, capture_eyes=False):
    bpy.ops.wm.open_mainfile(filepath=path, use_scripts=False)
    objects = [obj for obj in bpy.context.scene.objects
               if obj.type == 'MESH' and len(obj.data.vertices) == 19158]
    if len(objects) != 1:
        raise ValueError('Expected exactly one native MPFB base body')
    reset_pose(objects[0])
    starting = read_native(objects[0]) if catalog else read_weights(objects[0])
    solve_report=None
    extended_macros={}
    if capture_eyes and weights:
        if catalog:
            extended_macros={r['id']:weights[r['id']] for r in catalog
                             if 'macro' in r and weights.get(r['id'],0.)>1.}
            if extended_macros and measurements:
                raise ValueError('Extended MPFB macro values require a manual refit.')
            set_native(objects[0],{k:1. if k in extended_macros else v for k,v in weights.items()})
        else:apply_weights(objects[0])
    if capture_eyes and catalog and measurements:
        solve_report=solve_native(objects[0],measurements)
        if solve_report['proposed']:set_native(objects[0],solve_report['proposed'])
    applied = read_native(objects[0]) if catalog else read_weights(objects[0])
    if extended_macros:
        applied.update(extend_manual_macros(objects[0],extended_macros))
    a_angle=options.get('a_pose_angle')
    if capture_eyes and a_angle is not None:
        if not 27.<=float(a_angle)<=60. or not pose_by_bone:
            raise ValueError('A-pose is outside the validated native fitting range')
        # The image slope samples elbow and forearm; the native shoulder baseline
        # is slightly shallower. Keep the user's original values in the receipt.
        change_pose({'pose/'+side+'_shoulder':-(float(a_angle)-3.2)
                     for side in ('left','right')})
        rig=next(m.object for m in objects[0].modifiers if m.type=='ARMATURE')
        for side,sign in (('L',1),('R',-1)):
            for name,share in (('lowerarm01',.30),('lowerarm02',.42),('wrist',.28)):
                bone=rig.pose.bones[name+'.'+side]
                rot=bone.matrix_basis.to_quaternion()@Quaternion(Vector((0,1,0)),radians(-60.*share*sign))
                if bone.rotation_mode=='QUATERNION':bone.rotation_quaternion=rot
                else:bone.rotation_euler=rot.to_euler(bone.rotation_mode)
        bpy.context.view_layer.update()
    state = bpy.context.evaluated_depsgraph_get()
    obj = objects[0].evaluated_get(state)
    data = obj.data
    pos = np.array([obj.matrix_world @ v.co for v in data.vertices], np.float64)
    mx = obj.matrix_world.to_3x3().inverted().transposed()
    normals = np.array([(mx @ v.normal).normalized() for v in data.vertices], np.float64)
    edges = np.empty(len(data.edges)*2, np.int32)
    data.edges.foreach_get('vertices', edges)
    eyes = {}
    if capture_eyes:
        original = objects[0]
        for modifier in original.modifiers:
            if modifier.type == 'MASK':
                modifier.show_viewport=False
        bpy.context.view_layer.update()
        full=original.evaluated_get(bpy.context.evaluated_depsgraph_get())
        # Native MPFB helper-l-eye and helper-r-eye vertex ranges.
        for name,start in [('l',14598),('r',14670)]:
            eye=np.array([full.matrix_world @ full.data.vertices[i].co for i in range(start,start+72)],np.float32)
            eyes[name+'_v']=eye[:,[0,2,1]]*[1,1,-1]
    return pos[:, [0,2,1]] * [1,1,-1], normals[:, [0,2,1]] * [1,1,-1], edges, eyes, starting, applied, solve_report

base, _, edges, _, defaults, _, _ = evaluate(template)
if measurements:
    from mathutils.kdtree import KDTree
    with np.load(options['stock_geometry'],allow_pickle=False) as source:
        stock_vertices=source['positions'];stock_triangles=source['indices']
    kd=KDTree(len(base))
    for idx,pos in enumerate(base):kd.insert(pos,idx)
    kd.balance()
    matches=[kd.find(v) for v in stock_vertices]
    if max(match[2] for match in matches)>1e-6:raise ValueError('MPFB template and exported stock geometry do not match')
    stock_map=np.array([match[1] for match in matches])
    contour_edges=np.unique(np.sort(np.concatenate((stock_triangles[:,[0,1]],stock_triangles[:,[1,2]],stock_triangles[:,[0,2]])),axis=1),axis=0)
    contour_edges=contour_edges[contour_edges[:,0]!=contour_edges[:,1]]
    stock_face=stock_vertices[stock_triangles]
    stock_normals=np.cross(stock_face[:,1]-stock_face[:,0],stock_face[:,2]-stock_face[:,0])
    guard_faces=np.linalg.norm(stock_normals,axis=1)>1e-12
posed, normal, edited_edges, eyes, start, effective, solve_report = evaluate(project,capture_eyes=True)
if base.shape != posed.shape or not np.array_equal(edges, edited_edges):
    raise ValueError('The edited MPFB body must keep the original topology and helper mask')
np.savez(output, base=base, posed=posed, normal=normal,
         profile=np.array(json.dumps({"default":defaults,"before":start,"applied":effective,"auto":solve_report})), **eyes)
"""
    with tempfile.TemporaryDirectory(prefix='cs-mpfb-') as folder:
        archive = Path(folder) / 'body.npz'
        options_file = Path(folder) / 'options.json'
        stock_file = Path(folder) / 'stock_geometry.npz'
        if auto_measurements:
            stock_doc,stock_blob=glb_io.read_glb(raw)
            stock=glb_io.primitives(stock_doc,stock_blob)[0]
            np.savez(stock_file,positions=stock['world'],indices=stock['indices'])
        options_file.write_text(json.dumps({'weights':body_profile,'targets':MPFB_BODY_PROFILE,
                                            'catalog':native_catalog,'measurements':auto_measurements,
                                            'stock_geometry':str(stock_file),'a_pose_angle':a_pose_angle}),encoding='utf8')
        # Keep the existing trusted inline worker below Windows' command-line size limit.
        payload=base64.b64encode(zlib.compress(worker.encode('utf8'))).decode('ascii')
        expr=f"import base64,zlib;exec(zlib.decompress(base64.b64decode({payload!r})).decode('utf8'))"
        command = [blender, '--background', '--factory-startup', '--disable-autoexec',
                   '--python-exit-code', '1', '--python-expr', expr, '--',
                   str(template), str(project), str(archive),
                   str(options_file)]
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as process:
            try:
                deadline = time.monotonic() + (420 if auto_measurements else 90)
                while True:
                    throw_exception_if_processing_interrupted()
                    try:
                        output, _ = process.communicate(timeout=1)
                        break
                    except subprocess.TimeoutExpired:
                        if time.monotonic() > deadline:
                            raise ValueError('Blender took too long to read the saved MPFB project')
                if process.returncode or not archive.is_file():
                    raise ValueError('Could not read the MPFB body. ' + output.decode(errors='replace')[-1000:])
            finally:
                if process.poll() is None:
                    process.kill()
        with np.load(archive, allow_pickle=False) as arrays:
            base, edited, normals = (arrays[name] for name in ('base','posed','normal'))
            editable_eyes = {key:arrays[key].tolist() for key in ('l_v','r_v')}
            profile = json.loads(arrays['profile'].item())

    document, binary = glb_io.read_glb(raw)
    mesh = glb_io.primitives(document, binary)[0]
    positions = mesh['world']
    distance, index = cKDTree(base).query(positions)
    if distance.max() > 1e-6:
        raise ValueError('The selected editable MPFB body does not match the Stage 26 template')
    mapped, normals = edited[index], normals[index]
    movement = np.linalg.norm(mapped-positions,axis=1)
    if not np.isfinite(mapped).all() or not np.isfinite(normals).all():
        raise ValueError('MPFB output has invalid coordinates')
    triangles = mesh['indices']
    original = positions[triangles]
    target = mapped[triangles]
    cross = np.cross(original[:,1]-original[:,0],original[:,2]-original[:,0])
    new_cross = np.cross(target[:,1]-target[:,0],target[:,2]-target[:,0])
    if a_pose_angle is not None:
        adjusted,repair=mpfb_repair_local_fold(positions,mapped,triangles,index)
        if repair is not None:
            changed=np.linalg.norm(adjusted-mapped,axis=1)>1e-7
            mapped=adjusted
            target=mapped[triangles]
            new_cross=np.cross(target[:,1]-target[:,0],target[:,2]-target[:,0])
            _,weld=np.unique(index,return_inverse=True)
            vertex_normal=np.zeros((weld.max()+1,3),np.float64)
            for k in range(3): np.add.at(vertex_normal,weld[triangles[:,k]],new_cross)
            local=np.unique(weld[triangles[changed[triangles].any(axis=1)]])
            affected=np.isin(weld,local)
            normals=normals.copy()
            normals[affected]=core.normalise(vertex_normal[weld[affected]])
        profile['a_pose']={'reference_arm_slope_degrees':float(a_pose_angle),
                           'native_wrist_twist_distributed':True,'local_repair':repair,
                           'saved_profile_unchanged':True}
        movement=np.linalg.norm(mapped-positions,axis=1)
    if np.any((np.linalg.norm(cross,axis=1)>1e-12) & ((cross*new_cross).sum(axis=1)<=0)):
        raise ValueError('The saved MPFB edit flipped or collapsed a body triangle. Reduce the affected adjustment.')
    moved = movement > 1e-7
    automatic_fit = None
    if eye_body_fit is not None and moved.any():
        # Native eyelid targets can spread into the brow and cheek next to the
        # lids. Keep full native registration when an edit reaches the rest of
        # the head or body.
        centres = np.array([editable_eyes[key] for key in ('l_v','r_v')]).mean(axis=1)
        separation = np.linalg.norm(centres[0]-centres[1])
        centre = centres.mean(axis=0)
        eye_area = (np.abs(positions[:,0]-centre[0]) <= 1.35*separation
                    ) & (np.abs(positions[:,1]-centre[1]) <= .85*separation
                    ) & (positions[:,2] >= centre[2]-1.1*separation)
        if np.all(eye_area[moved]):
            reference, camera, fit_upper, qwen_aligned_front = eye_body_fit
            fitted, automatic_fit = mpfb_automatic_width_fit(
                raw, reference, camera, fit_upper_contour=fit_upper, preserve_native_head=True,
                qwen_aligned_front=qwen_aligned_front)
            document, binary = glb_io.read_glb(fitted)
            fitted_mesh = glb_io.primitives(document, binary)[0]
            fitted_attrs = document['meshes'][fitted_mesh['mesh']]['primitives'][fitted_mesh['primitive']]['attributes']
            fitted_pos = glb_io.accessor(document,binary,fitted_attrs['POSITION']).copy()
            fitted_normals = glb_io.accessor(document,binary,fitted_attrs['NORMAL']).copy()
            if not np.array_equal(fitted_pos[moved], positions[moved]):
                raise ValueError('The automatic fit already moved the native eyelid region')
            fitted_pos[moved] = mapped[moved]
            adjacent = np.unique(triangles[moved[triangles].any(axis=1)])
            fitted_normals[adjacent] = normals[adjacent]
            mapped, normals = fitted_pos, fitted_normals
    document.setdefault('extras',{})['cs_mpfb_eye_positions'] = editable_eyes
    if not moved.any():
        return glb_io._write(document,binary,[]), {'vertices_moved':0,'triangles':len(triangles),'body_profile':profile}
    attrs = document['meshes'][mesh['mesh']]['primitives'][mesh['primitive']]['attributes']
    buffer = bytearray(binary)
    for semantic, values in [('POSITION',mapped),('NORMAL',normals)]:
        acc = document['accessors'][attrs[semantic]]
        view = document['bufferViews'][acc['bufferView']]
        np.ndarray(values.shape,dtype='<f4',buffer=buffer,
                   offset=view.get('byteOffset',0)+acc.get('byteOffset',0),
                   strides=(view.get('byteStride',12),4))[:] = values
        if semantic=='POSITION':
            acc.update(min=values.min(0).tolist(),max=values.max(0).tolist())
    return glb_io._write(document, bytes(buffer), []), {
        'vertices_moved':int(moved.sum()),'triangles':len(triangles),
        'uv_and_indices_preserved':True,'automatic_body_fit':automatic_fit,'body_profile':profile}



def mpfb_directional_body_mirror(stock, fitted, source_side):
    """Copy canonical MPFB body correspondences; never average fitted vertices."""
    from pathlib import Path
    from scipy.spatial import cKDTree

    if source_side not in ('screen_left', 'screen_right'):
        raise ValueError('Unknown MPFB symmetry donor side')
    def read(raw):
        doc, data = glb_io.read_glb(raw)
        meshes = glb_io.primitives(doc, data)
        if len(meshes) != 1:
            raise ValueError('Directional MPFB fit requires the original single body primitive')
        g = meshes[0]
        p = doc['meshes'][g['mesh']]['primitives'][g['primitive']]
        return doc, data, g, p
    sd, sb, sg, sp = read(stock)
    doc, data, g, p = read(fitted)
    tags = p['attributes']
    basis = glb_io.accessor(sd, sb, sp['attributes']['POSITION'])
    pos = glb_io.accessor(doc, data, tags['POSITION'])
    norm = glb_io.accessor(doc, data, tags['NORMAL'])
    if basis.shape != pos.shape or not np.array_equal(sg['indices'],g['indices']):
        raise ValueError('Fitted mesh no longer uses the MPFB stock vertex order and topology')
    with np.load(Path(__file__).with_name('hm08_native_mirror.npz'),allow_pickle=False) as asset:
        coords, mir = asset['coords'], asset['mapping']
    distance, ids = cKDTree(coords).query(basis)
    if distance.max() > 1e-6 or not np.array_equal(mir[mir],np.arange(len(mir))):
        raise ValueError('Cannot certify the canonical MPFB mirror map for this template')
    # The stock HM08 neck boundary is between rows at 1.36386 and 1.36590.
    body = (basis[:,1]<1.365) & (coords[mir[ids],1]<1.365)
    mid = np.flatnonzero(body & (mir[ids]==ids))
    sign = -1 if source_side=='screen_left' else 1
    source = np.flatnonzero(body & (sign*(coords[ids,0]-coords[mir[ids],0])>0))
    target = np.flatnonzero(body & (sign*(coords[ids,0]-coords[mir[ids],0])<0))
    groups = {}
    for j in source:
        groups.setdefault(ids[j],[]).append(j)
    stock_normal = glb_io.accessor(sd,sb,sp['attributes']['NORMAL'])
    axis = np.array([-1,1,1],dtype=np.float32)
    # UV seams can duplicate a vertex. Choose its reflected stock normal's twin,
    # not a nearest fitted point; coordinates for the same native ID stay welded.
    donor=[]
    for j in target:
        candidates=groups.get(mir[ids[j]])
        if not candidates:
            raise ValueError('Missing donor for native MPFB mirror pair')
        donor.append(candidates[np.argmax(stock_normal[candidates] @ (stock_normal[j]*axis))])
    if not len(mid) or not len(target):
        raise ValueError('Missing MPFB body or centre seam')
    donor=np.array(donor)
    tris=g['indices'].reshape(-1,3)
    touched=np.zeros(len(pos),bool);touched[np.r_[target,mid]]=True
    faces=tris[touched[tris].any(axis=1)]
    def cross(coords):
        q=coords[faces].astype(np.float64)
        return np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
    old=cross(pos)
    length=np.linalg.norm(old,axis=1)
    valid=length>1e-12
    center=float(np.median(pos[mid,0]))
    nts=norm.copy();nts[target]=norm[donor]*axis
    for offset in (0.,.0001,-.0001,.00025,-.00025,.0005,-.0005,.001,-.001):
        plane=center+offset
        dst=pos.copy()
        dst[target]=pos[donor]*axis
        dst[target,0]+=2*plane
        dst[mid,0]=plane
        new=cross(dst)
        flips=(valid & ((old*new).sum(axis=1)<=0)).sum()
        collapses=(valid & (np.linalg.norm(new,axis=1)<.10*length)).sum()
        crossed=((pos[donor,0]-plane)*sign<=-1e-5).sum()
        if not (flips or collapses or crossed):
            break
    else:
        raise ValueError(f'MPFB symmetry guard refused fit: {flips} flips, {collapses} collapses, {crossed} crossing donors')
    buf=bytearray(data)
    for key,values in [('POSITION',dst),('NORMAL',nts)]:
        a=doc['accessors'][tags[key]]
        v=doc['bufferViews'][a['bufferView']]
        np.ndarray(values.shape,dtype='<f4',buffer=buf,
                   offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',12),4))[:]=values
        if key=='POSITION':
            a.update(min=values.min(0).tolist(),max=values.max(0).tolist())
    metrics={'status':'applied','source':source_side,'mirrored_vertices':len(donor),'seam_vertices':len(mid),
             'head_or_source_vertices_moved':int(np.any(dst[~touched]!=pos[~touched],axis=1).sum()),
             'triangles':len(tris),'flipped':0,'collapsed':0,'crossed':0,'local_plane':plane,
             'uv_and_indices_preserved':True}
    return glb_io._write(doc,bytes(buf),[]),metrics


def mpfb_chest_yaw_regions(stock_positions):
    """Paired chest-tip landmarks in the canonical MPFB topology."""
    from pathlib import Path
    from scipy.spatial import cKDTree
    with np.load(Path(__file__).with_name('hm08_native_mirror.npz'),allow_pickle=False) as data:
        canonical, mirror=data['coords'],data['mapping']
    dist, native=cKDTree(canonical).query(stock_positions)
    if dist.max()>1e-6 or int(mirror[1782])!=8454:
        raise ValueError('Chest direction requires the original HM08 MPFB vertex map.')
    result=[]
    for identifier,side in ((1782,-1),(8454,1)):
        apex=np.flatnonzero(native==identifier)
        if not len(apex):raise ValueError('Missing MPFB chest landmark.')
        pivot=int(apex[0])
        delta=stock_positions-stock_positions[pivot]
        radius=np.linalg.norm(delta / np.array([.063,.069,.062]),axis=1)
        weight=np.clip((1.-radius)/.61,0.,1.)
        weight=weight*weight*(3.-2.*weight)
        idx=np.flatnonzero((weight>0)&(side*stock_positions[:,0]>.015))
        result.append((pivot,side,idx,weight[idx]))
    return result


def mpfb_chest_yaw(stock, raw, degrees):
    """Turn the local chest tip around Y; keep height, apex and unrelated shape settings."""
    src,sbuf=glb_io.read_glb(stock);doc,blob=glb_io.read_glb(raw)
    s=glb_io.primitives(src,sbuf)[0];m=glb_io.primitives(doc,blob)[0]
    if not np.array_equal(s['indices'],m['indices']):
        raise ValueError('Chest direction must preserve the original MPFB topology.')
    attrs=lambda d,p:d['meshes'][p['mesh']]['primitives'][p['primitive']]['attributes']
    a=attrs(doc,m)
    S=glb_io.accessor(src,sbuf,attrs(src,s)['POSITION'])
    V=glb_io.accessor(doc,blob,a['POSITION']);N=glb_io.accessor(doc,blob,a['NORMAL'])
    P=V.copy(); normals=N.copy();t=m['indices'].reshape(-1,3)
    regions=mpfb_chest_yaw_regions(S); touched=np.zeros(len(V),bool)
    for apex,sign,idx,w in regions:
        theta=np.deg2rad(float(degrees)*sign*w); c,d=np.cos(theta),np.sin(theta)
        x,z=(V[idx]-V[apex])[:,[0,2]].T
        P[idx,0]=V[apex,0]+c*x+d*z;P[idx,2]=V[apex,2]-d*x+c*z
        touched[idx]=True
    def cross(v):
        q=v[t].astype(float)
        return np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
    old,new=cross(V),cross(P);o=np.linalg.norm(old,axis=1);q=np.linalg.norm(new,axis=1)
    local=touched[t].any(axis=1)&(o>1e-12)
    if np.any(local&(((old*new).sum(1)<=0)|(q<.35*o)|(q>2.8*o))):
        raise ValueError('Chest direction would fold or over-stretch the mesh. Reduce the angle or another chest adjustment.')
    _,ix=np.unique(np.round(S,7),axis=0,return_inverse=True);ix=ix.reshape(-1)
    f=ix[t].ravel()
    def smooth(face):
        total=np.stack([np.bincount(f,weights=np.repeat(face[:,k],3),minlength=ix.max()+1) for k in range(3)], 1)
        return core.normalise(total[ix])
    mask=np.isin(ix,np.unique(ix[t[local].ravel()]))
    normals[mask]=core.normalise(N[mask]+smooth(new)[mask]-smooth(old)[mask])
    info=[]
    for apex,sign,idx,w in regions:
        inside=idx[w>=1.-1e-7];c,d=np.cos(np.deg2rad(degrees*sign)),np.sin(np.deg2rad(degrees*sign))
        x,z=N[inside][:,[0,2]].T
        normals[inside,0]=c*x+d*z;normals[inside,1]=N[inside,1];normals[inside,2]=-d*x+c*z
        def angles(v):
            return [float(np.degrees(np.arctan2(sign*v[0],v[2]))),
                    float(np.degrees(np.arctan2(v[1],np.hypot(v[0],v[2]))))]
        h0,y0=angles(N[apex]);h1,y1=angles(normals[apex])
        info.append({'side':'image_left' if sign<0 else 'image_right','yaw_before':h0,'yaw_after':h1,
                     'pitch_before':y0,'pitch_after':y1})
    dest=bytearray(blob)
    for name,v in [('POSITION',P),('NORMAL',normals)]:
        ac=doc['accessors'][a[name]];bv=doc['bufferViews'][ac['bufferView']]
        np.ndarray(v.shape,dtype='<f4',buffer=dest,offset=bv.get('byteOffset',0)+ac.get('byteOffset',0),
                   strides=(bv.get('byteStride',12),4))[:]=v
        if name=='POSITION':ac.update(min=v.min(0).tolist(),max=v.max(0).tolist())
    return glb_io._write(doc,bytes(dest),[]), {'degrees':degrees,'landmarks':info,
        'affected_vertices':int(touched.sum()),'triangles':len(t),'folded_triangles':0}


def mpfb_chest_alignment_weights(stock):
    """HM08 paired local morphs: rigid central translation, separate upper-slope relief."""
    regions=mpfb_chest_yaw_regions(stock)
    height=float(np.ptp(stock[:,1]))
    lift=np.zeros(len(stock)); upper=lift.copy()
    def ease(a):
        a=np.clip(a,0.,1.)
        return a*a*a*(10.+a*(-15.+6.*a))
    for pivot,sign,_,_ in regions:
        x,y,z=((stock-stock[pivot])/height).T
        front=ease((z+.056)/.030)
        side=ease((.055-abs(x))/.029)*(sign*stock[:,0]>0.)
        collar=ease((.075-y)/.043)*ease((y+.069)/.040)
        lift=np.maximum(lift,front*side*collar)
        upper=np.maximum(upper,front*side*ease((y-.035)/.022)*ease((.104-y)/.038))
    return lift,upper,[r[0] for r in regions]


def mpfb_ribcage_weight(stock,pivots):
    """Anterior upper cage only; no displacement at the cup core, neck or back."""
    h=float(np.ptp(stock[:,1]))
    y=(stock[:,1]-stock[pivots,1].mean())/h
    front=(stock[:,2]-stock[pivots,2].mean())/h
    x=abs(stock[:,0]-stock[pivots,0].mean())/h
    def ease(v):
        v=np.clip(v,0.,1.)
        return v*v*v*(10.+v*(-15.+6.*v))
    return (ease((y-.040)/.029)*ease((.121-y)/.034)*
            ease((.099-x)/.036)*ease((front+.076)/.038))


def _smooth_chest_fields(stock, triangles, lift, upper, ribs):
    """Diffuse displacement weights over welded edges, never vertex positions."""
    _, ix = np.unique(np.round(stock, 7), axis=0, return_inverse=True)
    ix = ix.reshape(-1)
    faces = ix[triangles]
    edges = np.concatenate([faces[:, [0,1]], faces[:, [1,2]], faces[:, [2,0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    edges = edges[edges[:,0] != edges[:,1]]
    i, j = np.concatenate([edges, edges[:, ::-1]]).T
    fields = np.zeros((int(ix.max())+1, 3))
    np.maximum.at(fields, ix, np.column_stack((lift, upper, ribs)))
    degree = np.bincount(i, minlength=len(fields))
    # Carry the upper slope with the apex, easing into the ribcage.
    fields[:,0] = np.maximum(fields[:,0], .42*fields[:,2])
    for _ in range(10):
        average = np.column_stack([np.bincount(i, weights=col[j], minlength=len(fields))
                                   for col in fields.T]) / np.maximum(degree[:,None], 1)
        fields += .55*(average-fields)
    x = fields[:,0]
    # C1 shoulder to an exactly rigid central region.
    t = np.clip((x-.50)/.44, 0., 1.)
    fields[:,0] = np.where(x < .50, x, .50+.44*t+.62*t*t-.56*t*t*t)
    # Keep the upper controls off the rigid core and fade out trace weights.
    fields[:,1:] *= np.clip((1.-fields[:,0:1])/.18, 0., 1.)
    fade = np.clip((fields-.004)/.018, 0., 1.)
    fields *= fade*fade*(3.-2.*fade)
    return fields[ix].T


def mpfb_chest_roundness(stock,pivots):
    """Rounded upper arc with smooth support on the anterior chest only."""
    x,y,z=stock.astype(float).T
    cx,cy,cz=np.abs(stock[pivots]).mean(axis=0)
    def ease(t):
        t=np.clip(t,0.,1.)
        return t*t*t*(10.-15.*t+6.*t*t)
    # Keep the lower pole and the sternum fixed. The broad lateral plateau
    # prevents the envelope jumping from one row of triangles to another.
    lateral=ease((abs(x)-.008)/.048)*ease((cx+.066-abs(x))/.052)
    front=ease((z-cz+.081)/.055)
    dy=y-cy
    arc=ease((dy+.018)/.051)*ease((.100-dy)/.067)
    return lateral*front*arc


def mpfb_chest_alignment(stock,raw,lift_mm,upper_mm,side_masks=None,rib_mm=0.,round_mm=0.):
    """Mesh-local, shape-preserving chest lift; upper depth is independently adjustable."""
    src,sbuf=glb_io.read_glb(stock); doc,blob=glb_io.read_glb(raw)
    s=glb_io.primitives(src,sbuf)[0]; m=glb_io.primitives(doc,blob)[0]
    if not np.array_equal(s['indices'],m['indices']):
        raise ValueError('Chest alignment requires the intact HM08 topology.')
    attrs=lambda d,p:d['meshes'][p['mesh']]['primitives'][p['primitive']]['attributes']
    a=attrs(doc,m)
    S=glb_io.accessor(src,sbuf,attrs(src,s)['POSITION'])
    V=glb_io.accessor(doc,blob,a['POSITION']); N=glb_io.accessor(doc,blob,a['NORMAL'])
    lift,upper,pivots=mpfb_chest_alignment_weights(S)
    ribs=mpfb_ribcage_weight(S,pivots)
    t=m['indices'].reshape(-1,3)
    lift,upper,ribs=_smooth_chest_fields(S,t,lift,upper,ribs)
    dome=mpfb_chest_roundness(S,pivots)
    touched=(lift>0)|(upper>0)|(ribs>0)|(dome>0)
    def cross(v):
        q=v[t].astype(float)
        return np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
    old=cross(V); area=np.linalg.norm(old,axis=1)
    local=touched[t].any(axis=1)&(area>1e-12)
    def candidate(u,d,r,amount=0.):
        P=V.copy(); P[:,1]+=(lift*u+ribs*r)*.001; P[:,2]+=(upper*d+dome*amount)*.001
        new=cross(P); ar=np.linalg.norm(new,axis=1)
        ok=not np.any(local&(((old*new).sum(1)<=0)|(ar<.55*area)|(ar>1.8*area)))
        return P,new,ok
    report={'roundness_mm':round_mm,'field_version':'smooth_core_v2','status':'manual','lift_mm':lift_mm,'upper_depth_mm':upper_mm,'ribcage_lift_mm':rib_mm}
    if side_masks is not None:
        report.update(status='retained',reason='No trustworthy shape-preserving side-profile improvement')
        try:
            edges=np.unique(np.sort(np.concatenate((t[:,[0,1]],t[:,[1,2]],t[:,[0,2]])),axis=1),axis=0)
            edges=edges[(abs(S[edges,0])<.118*np.ptp(S[:,1])).all(axis=1)]
            i,j=edges.T
            H=float(np.ptp(V[:,1])); chest=float(V[pivots,1].mean())
            ys=chest+np.arange(-.043,.124,.004)*H
            center=.5*(V[:,2].min()+V[:,2].max())
            def profile(p,ys):
                yi,yj=p[i,1],p[j,1]; zi,zj=p[i,2],p[j,2]
                result=[]
                for y in ys:
                    use=(np.minimum(yi,yj)<=y)&(y<np.maximum(yi,yj))
                    z=zi[use]+(y-yi[use])/(yj[use]-yi[use])*(zj[use]-zi[use])
                    if not len(z): raise ValueError('Missing torso contour')
                    result.append((z.min(),z.max()))
                return np.array(result)
            goals=[]
            for direction,mask in zip((-1.,1.),side_masks):
                img=np.asarray(mask)
                if img.ndim==3: img=img[...,0]
                img=np.asarray(Image.fromarray(img.astype(np.uint8)).resize((1024,1024),Image.Resampling.NEAREST))>127
                rr,cc=np.where(img)
                if not len(rr) or np.ptp(rr)<610:raise ValueError('Incomplete side mask')
                top=rr.min(); scale=np.ptp(rr)/H
                def bounds(y):
                    hits=direction*np.flatnonzero(img[round(top+(V[:,1].max()-y)*scale)])
                    if len(hits)<20 or len(hits)<.91*(hits.max()-hits.min()+1):
                        raise ValueError('Side mask contour has a gap or occlusion')
                    return hits.min()/scale,hits.max()/scale
                shift=center-direction*.5*(cc.min()+cc.max())/scale
                goals.append(np.array([bounds(y)[1]+shift for y in ys]))
            goals=np.asarray(goals)
            if np.max(np.abs(goals[0]-goals[1]))>.010*H:
                raise ValueError('Mirrored side contours disagree')
            baseline=profile(V,ys)[:,1]
            # Contiguous held-out blocks; require both sides to improve without trading
            # the lower contour against the upper contour. Zero is always a candidate.
            train=(np.arange(len(ys))//4)%3!=1
            near=ys<chest+.037*H
            def rmse(p,sel):
                return np.sqrt(np.mean((p[None,sel]-goals[:,sel])**2,axis=1))
            old_train, old_test=rmse(baseline,train),rmse(baseline,~train)
            old_lower=rmse(baseline,near)
            best=None
            upper_rows=(ys>chest+.019*H)&(ys<chest+.075*H)
            upper_goal=np.mean(goals[:,upper_rows],axis=0)
            def kink(z):
                residual=np.diff(z[upper_rows],2)-np.diff(upper_goal,2)
                return float(np.sqrt(np.mean(residual**2))+.45*np.max(abs(np.diff(z[upper_rows],2))))
            base_kink=kink(baseline)
            def choices():
                for u in range(0,25,3):
                    for depth in (-18,-12,-6,-3,0,3,6,9,12):
                        for rib in range(0,19,3):
                            if u or depth or rib:yield u,depth,rib,0
                # Refine the best ordinary fit, including a neutral depth option.
                _,u0,d0,r0,*_=best or (None,0,0,0)
                for u in sorted({0,6,12,15,18,21,24,u0}):
                    for depth in sorted({-6,0,3,6,9,12,d0}):
                        for rib in sorted({0,r0}):
                            for amount in (3,6,9,12,15,18):
                                yield u,depth,rib,amount
            for u,depth,rib,amount in choices():
                p,_,ok=candidate(u,depth,rib,amount)
                if not ok:continue
                z=profile(p,ys)[:,1]+center-.5*(p[:,2].min()+p[:,2].max())
                score,held=rmse(z,train),rmse(z,~train)
                if (np.any(score>old_train-.0006) or np.any(held>old_test-.0004) or
                        np.any(rmse(z,near)>old_lower+.00055)):continue
                # Penalize isolated turns more than gradual reference curvature.
                bend=kink(z)
                arc=(ys>chest-.009*H)&(ys<chest+.066*H)
                curvature=np.diff(z[arc],2)-np.diff(goals[:,arc].mean(0),2)
                cost=(float(np.mean(score))+.000012*(u+abs(depth)+rib+amount)
                      +2.1*bend+.75*np.sqrt(np.mean(curvature**2)))
                if best is None or cost<best[0]:best=(cost,u,depth,rib,score,held,bend,amount)
            report['baseline_rmse_px']=(old_test*np.ptp(rr)/H).round(3).tolist()
            if best is not None:
                _,lift_mm,upper_mm,rib_mm,_,held,after_kink,round_mm=best
                report["roundness_mm"]=round_mm
                report.update(status='applied',reason=None,lift_mm=lift_mm,upper_depth_mm=upper_mm,
                    ribcage_lift_mm=rib_mm,heldout_rmse_px=(held*np.ptp(rr)/H).round(3).tolist(),
                    upper_slope_variation_px=[round(e*np.ptp(rr)/H,3) for e in (base_kink,after_kink)])
        except ValueError as err:
            report['reason']=str(err)
    if not (lift_mm or upper_mm or rib_mm or round_mm):
        return raw,report
    P,new,ok=candidate(lift_mm,upper_mm,rib_mm,round_mm)
    if not ok:
        raise ValueError('Chest alignment would fold or stretch the mesh. Reduce the adjustment.')
    report.update(lift_mm=lift_mm,upper_depth_mm=upper_mm,triangles=len(t),folded_triangles=0,
        affected_vertices=int(np.any(P!=V,axis=1).sum()), apex_lift_mm=((P-V)[pivots,1]*1000).round(3).tolist())
    _,ix=np.unique(np.round(S,7),axis=0,return_inverse=True); ix=ix.reshape(-1)
    f=ix[t].ravel()
    def smooth(face):
        total=np.stack([np.bincount(f,weights=np.repeat(face[:,k],3),minlength=ix.max()+1) for k in range(3)],1)
        return core.normalise(total[ix])
    active=np.any(P!=V,axis=1)
    mask=np.isin(ix,np.unique(ix[t[active[t].any(axis=1)].ravel()]))
    normals=N.copy(); normals[mask]=core.normalise(N[mask]+smooth(new)[mask]-smooth(old)[mask])
    dest=bytearray(blob)
    for name,v in [('POSITION',P),('NORMAL',normals)]:
        ac=doc['accessors'][a[name]];bv=doc['bufferViews'][ac['bufferView']]
        np.ndarray(v.shape,dtype='<f4',buffer=dest,offset=bv.get('byteOffset',0)+ac.get('byteOffset',0),
                   strides=(bv.get('byteStride',12),4))[:]=v
        if name=='POSITION':ac.update(min=v.min(0).tolist(),max=v.max(0).tolist())
    return glb_io._write(doc,bytes(dest),[]),report


def _mpfb_upper_contour_geometry(V, t, R, M, K, O, below_head=None):
    """Fit the projected arm edges with a bounded vertical displacement."""
    from scipy import ndimage
    h,w=R.shape
    a,b,c,d=map(float,core.bbox(R)); half=(c-a)/2; H=d-b; center=(a+c)/2
    xy=V[:,:2]*[K,-K]+O
    top=round(b+.108*H); bottom=round(b+.30*H)
    upper0=np.full(w,np.nan);lower0=upper0.copy();upper1=upper0.copy();lower1=upper0.copy()
    for cols,target in ((M,(upper0,lower0)),(R,(upper1,lower1))):
     for x in range(round(a),round(c)):
      rows=np.flatnonzero(cols[top:bottom,x])+top
      if rows.size>=4:
       target[0][x]=rows[0];target[1][x]=rows[-1]
    bands=[]
    Y,X=np.ogrid[:h,:w]; A=np.abs(X-center)/half
    for label,lo,hi in [('shoulders',.15,.37),('arms',.37,.83),('hands',.83,1.04)]:
     bands.append(((A>=lo)&(A<hi)&(Y>b+.105*H)&(Y<b+.30*H),label))
    def scores(r):
     return np.array([(r&R&region).sum()/max(1,(region&(r|R)).sum()) for region,name in bands])
    baseline=scores(M)
    best=None
    for sigma in [10, 13]:
     u0,l0,u1,l1=(np.zeros(len(V)) for i in range(4))
     for sign in [-1,1]:
      col=np.arange(w)
      valid=(sign*(col-center)>.12*half)&np.isfinite(upper0+upper1+lower0+lower1)
      if valid.sum() < 20:
       return None, baseline
      sel=sign*(xy[:,0]-center)>0
      for src,output in ((upper0,u0),(lower0,l0),(upper1,u1),(lower1,l1)):
       filtered=ndimage.gaussian_filter1d(ndimage.median_filter(src[valid],size=5),sigma)
       output[sel]=np.interp(xy[sel,0],col[valid],filtered)
     src_mid=(u0+l0)*.5; dest_mid=(u1+l1)*.5
     ratio=np.clip((l1-u1)/np.maximum(l0-u0,1),.7,1.45)
     xblend=core.smoothstep(abs(xy[:,0]-center)/half,.10,.22)
     yblend=core.smoothstep(xy[:,1],b+.09*H,b+.135*H)*(1-core.smoothstep(xy[:,1],b+.265*H,b+.315*H))
     if below_head is not None:
         start,end = below_head
         outside_head = core.smoothstep(abs(xy[:,0]-center)/half,.14,.20)
         yblend *= np.maximum(outside_head,core.smoothstep(xy[:,1],start,end))
     for amount in [.75, 1.0, 1.04]:
      target=V.copy()
      dy=(dest_mid-src_mid)+np.clip(xy[:,1]-src_mid,-.05*H,.05*H)*(ratio-1)
      target[:,1]-=dy*xblend*yblend*amount/K
      old=V[t]; new=target[t]
      norm=lambda a:np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])
      ca,cb=norm(old),norm(new)
      if np.any((np.linalg.norm(ca,axis=1)>1e-12)&((ca*cb).sum(axis=1)<=0)):continue
      pred=core.rasterise(target[:,:2]*[K,-K]+O,-target[:,2],t,w,h)[0]>=0
      vals=scores(pred)
      if (pred&R).sum()/(pred|R).sum() >= (M&R).sum()/(M|R).sum() and (best is None or vals.mean()>best[0]):
       best=(vals.mean(),vals, target,sigma,amount)
    return best,baseline

def _mpfb_apply_upper_contour(raw, mask, camera, below_head=None):
    model, binary = glb_io.read_glb(raw)
    mesh = glb_io.primitives(model, binary)[0]
    verts, triangles = mesh['world'], mesh['indices']
    scale, offset = float(camera['scale']), np.asarray(camera['offset'])
    h, w = mask.shape
    raster = core.rasterise(verts[:,:2]*[scale,-scale]+offset,-verts[:,2],triangles,w,h)[0]>=0
    candidate, before = _mpfb_upper_contour_geometry(verts, triangles, mask, raster, scale, offset, below_head)
    labels = ('shoulders','arms','hands')
    stats = {'before':dict(zip(labels,before.tolist()))}
    if candidate is None or candidate[0] <= before.mean():
        return raw, stats
    score, measured, target, smooth, amount = candidate
    stats.update(after=dict(zip(labels,measured.tolist())),
                 score=round(float(score*10),2), smoothing=smooth, strength=amount,
                 depth_preserved=True)
    prim = model['meshes'][mesh['mesh']]['primitives'][mesh['primitive']]
    attrs = prim['attributes']
    pos = glb_io.accessor(model,binary,attrs['POSITION']).copy()
    parent = model['nodes'][model['scenes'][model.get('scene',0)]['nodes'][0]]
    pos[:,1] += (target[:,1]-verts[:,1])/float(parent['scale'][1])
    moved = np.abs(target[:,1]-verts[:,1])>1e-8
    affected = np.unique(triangles[moved[triangles].any(axis=1)])
    normals = glb_io.accessor(model,binary,attrs['NORMAL']).copy()
    _, weld = np.unique(np.round(verts,7),axis=0,return_inverse=True)
    welded = np.zeros((int(weld.max())+1,3))
    q = target[triangles]
    face = np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
    for i in range(3):
        np.add.at(welded,weld[triangles[:,i]],face)
    normals[affected] = core.normalise(welded[weld[affected]])
    buf = bytearray(binary)
    for attr, values in [('POSITION',pos),('NORMAL',normals)]:
        acc = model['accessors'][attrs[attr]]
        bv = model['bufferViews'][acc['bufferView']]
        np.ndarray(values.shape,dtype='<f4',buffer=buf,offset=bv.get('byteOffset',0)+acc.get('byteOffset',0),
                   strides=(bv.get('byteStride',12),4))[:] = values
        if attr=='POSITION':
            acc.update(min=values.min(0).tolist(),max=values.max(0).tolist())
    return glb_io._write(model,bytes(buf),[]), stats


def mpfb_automatic_width_fit(raw, front, camera, preserve_native_shape=False, fit_upper_contour=False, preserve_native_head=False, profile_raw=None, qwen_aligned_front=False, a_pose_angle=None):
    """Register the body to the front reference, with optional X-only silhouette fitting."""
    from scipy import ndimage
    m,b=glb_io.read_glb(raw); g=glb_io.primitives(m,b)[0]
    v=g['world']; t=g['indices']
    I=np.asarray(front,np.float32)[...,:3]
    h,w=I.shape[:2]
    K=float(camera['scale']); O=np.asarray(camera['offset'],np.float64)
    if qwen_aligned_front:
        # Stage 3 composites onto a known neutral background. Chroma alone drops
        # grey clothes and disconnects the head and arms from the lower body.
        border=np.concatenate((I[0],I[-1],I[:,0],I[:,-1]))
        background=np.median(border,axis=0)
        difference=np.max(np.abs(I-background),axis=-1)
        border_delta=np.max(np.abs(border-background),axis=-1)
        threshold=max(7.,float(np.percentile(border_delta,99))+4.)
        if np.ptp(background)>4. or threshold>16.:
            raise ValueError('Qwen front must have a plain neutral background')
        if any(np.any(edge > threshold) for edge in
               (difference[0],difference[-1],difference[:,0],difference[:,-1])):
            raise ValueError('The Qwen front figure touches the image border; regenerate Stage 3')
        margin=2.
    else:
        difference=np.ptp(I,axis=-1)
        edge=np.concatenate((difference[0],difference[-1],difference[:,0],difference[:,-1]))
        threshold=max(7.,float(np.percentile(edge,99))+4.)
        if threshold>22.:
            raise ValueError('Automatic width fit needs a plain neutral background')
        margin=.01*min(w,h)
    mask=ndimage.binary_closing(difference>threshold,iterations=max(1,round(h/768)))
    labels,_=ndimage.label(mask); n=np.bincount(labels.ravel()); n[0]=0
    if n.max()<.06*w*h:
        raise ValueError('Automatic width fit could not isolate a full figure')
    mask=ndimage.binary_fill_holes(labels==n.argmax())
    x0,y0,x1,y1=map(float,core.bbox(mask)); H=y1-y0; W=x1-x0
    if min(x0,y0,w-x1,h-y1)<margin or (a_pose_angle is None and not .72<W/H<1.18):
        raise ValueError('Automatic width fit requires an uncropped front-facing T-pose')
    def arm_test(m,bx):
        a,b,c,d=map(float,bx); H=d-b
        for x in (a+(c-a)*.15,a+(c-a)*.85):
            rows=np.where(m[:,round(x)])[0]
            if len(rows)<4 or not .10 < (np.median(rows)-b)/H < .32:
                raise ValueError('Arms do not match a front-facing T-pose')
    if a_pose_angle is None:arm_test(mask,(x0,y0,x1,y1))
    elif mpfb_a_pose_angle(mask) is None:raise ValueError("A-pose reference registration failed")
    factor=H/(K*np.ptp(v[:,1]))
    offset=np.array([((x0+x1)/2-O[0])/K-factor*(v[:,0].min()+v[:,0].max())/2,
                     (O[1]-y0)/K-factor*v[:,1].max(),0.])
    resize={'factor':float(factor),'offset_world':offset.tolist()}
    V=v*factor+offset; Q=V[:,:2]*[K,-K]+O
    M=core.rasterise(Q,-V[:,2],t,w,h)[0]>=0
    a,b,c,d=map(float,core.bbox(M))
    if a_pose_angle is None:arm_test(M,(a,b,c,d))
    else:
        fitted_angle=mpfb_a_pose_angle(M)
        if fitted_angle is None or abs(fitted_angle-a_pose_angle)>12. or abs(W/H-(c-a)/(d-b))>.13:
            raise ValueError("Native A-pose does not match the reference arm slope or span")
    if preserve_native_shape:
        score = float((M & mask).sum() / (M | mask).sum())
        return uniform_full_body_resize(raw,resize), {
            'uniform_scale':float(factor),'overlap_scaled':round(score,5),
            'offset_world':offset.tolist(), 'native_shape_preserved':True}
    below_head = (y0+.145*H,y0+.19*H) if preserve_native_head else None
    center=(x0+x1)/2
    A=[]
    def add(x,y,u):
        if abs(u-x) < .065*H:
            A.append((float(x),float(y),float(u),float(y)))
    def ranges(im,y):
        if not 0<=y<im.shape[0]:return []
        cuts=np.flatnonzero(np.diff(np.r_[False,im[y],False]))
        return [(int(l),int(r)) for l,r in cuts.reshape(-1,2) if r-l>max(3,H*.009)]
    def span(p,q,y):
        for alpha in (0.,.5,1.):
            add((1-alpha)*p[0]+alpha*p[1],y,(1-alpha)*q[0]+alpha*q[1])
    # Sample head/neck more densely, leaving eye, nose and mouth out of the contour fit.
    frac=np.r_[np.linspace(.012,.147,17),np.linspace(.241,.534,19),np.linspace(.548,.952,23)]
    checked=[]
    for f in frac:
        y=int(round(y0+f*H)); L,R=ranges(M,y),ranges(mask,y)
        if not L or not R:continue
        if f<.54:
            L=[s for s in L if s[0]<=center<=s[1]];R=[s for s in R if s[0]<=center<=s[1]]
            if len(L)!=1 or len(R)!=1:continue
        else:
            # Avoid guessing when one image has connected legs and the other has a gap.
            if len(L)!=2 or len(R)!=2:continue
        if any(not .55<(r[1]-r[0])/(l[1]-l[0])<1.55 for l,r in zip(L,R)):continue
        for l,r in zip(L,R):span(l,r,y)
        checked.append((y,len(L)))
    # Toes form several small runs on some rows. Measure the union on
    # each foot instead of dropping a row or treating a toe as a whole leg.
    for f in np.linspace(.956,.995,13):
        y=int(round(y0+f*H))
        for side in (-1,1):
            xs=np.arange(w)
            allowed=(xs-center)*side>0
            L=np.flatnonzero(M[y]&allowed);R=np.flatnonzero(mask[y]&allowed)
            if min(len(L),len(R))<max(12,H*.013):continue
            u,v=int(L[0]),int(L[-1])+1; U,V=int(R[0]),int(R[-1])+1
            if not .52 < (V-U)/(v-u) < 1.6:continue
            add(u,y,U);add(v,y,V)
    # Fit the left and right fingertip extrema horizontally, with a gradual
    # taper through each arm. The pose/arm height remains entirely untouched.
    for src,dst in ((a,x0),(c,x1)):
        sgn=np.sign(center-src)
        for f in np.linspace(0,.65,13):
            x=src+(center-src)*f
            r=np.flatnonzero(M[:,int(np.clip(round(x-sgn*2),0,w-1))])
            r=r[r<y0+.25*H]
            if len(r):
                y=float(np.median(r))
                add(x,y,x+(dst-src)*(1-f/.70))
    for x in np.linspace(max(0,x0-.05*W),min(w-1,x1+.05*W),7):
        for y in (max(0,y0-.04*H),min(h-1,y1+.04*H)):add(x,y,x)
    for y in np.linspace(y0,y1,7):
        for x in (max(0,x0-.08*W),min(w-1,x1+.08*W)):add(x,y,x)
    A=list({(round(x,2),round(y,2)):(x,y,u,z) for x,y,u,z in A}.values())
    def overlap(a,b):
        return float((a&b).sum()/(a|b).sum())
    before=overlap(M,mask)
    def registration_only(reason):
        base=raw if profile_raw is None else profile_raw
        return uniform_full_body_resize(base,resize), {
            'uniform_scale':float(factor),'overlap_scaled':round(before,5),
            'width_fit_status':'registration_only','width_fit_reason':reason,
            'native_shape_preserved':True}
    if len(A)<45 or not any(n==2 for _,n in checked):
        if qwen_aligned_front:
            return registration_only('Too few reliable width measurements')
        raise ValueError('Too few comparable contour widths')
    selected=None
    for smoothing in (24.,55.,100.,180.):
        params={'anchors':A,'smoothing':smoothing,'below_head':below_head}
        try:
            candidate=uniform_full_body_resize(raw,resize,camera,params)
        except ValueError as e:
            if 'guardrail' in str(e) or 'fold' in str(e):continue
            raise
        nm,nb=glb_io.read_glb(candidate); nv=glb_io.primitives(nm,nb)[0]['world']
        fitted=core.rasterise(nv[:,:2]*[K,-K]+O,-nv[:,2],t,w,h)[0]>=0
        score=overlap(fitted,mask)
        strict=abs((core.bbox(fitted)[3]-core.bbox(fitted)[1])-H)<=2
        if strict and score>=.87 and score>before+.015:
            selected=(candidate,{'controls':len(A),'sampled_rows':len(checked),'smoothing':smoothing,
                                  'uniform_scale':float(factor),'overlap_scaled':round(before,5),
                                  'overlap_after_width':round(score,5),
                                  'local_fit_axis':'x'})
            selected_params = params
            break
    if selected is None:
        if qwen_aligned_front:
            return registration_only('No width candidate passed the outline and geometry checks')
        raise ValueError('Automatic width fit did not pass the front outline improvement and geometry checks')
    if profile_raw is not None:
        # Register native edits on the same front fit, not on a fresh uniform-only body.
        _, stats = selected
        fitted = uniform_full_body_resize(profile_raw,resize,camera,selected_params)
        stats['profile_after_front_fit'] = True
        selected = fitted, stats
    if fit_upper_contour:
        fitted, stats = selected
        fitted, upper = _mpfb_apply_upper_contour(fitted, mask, camera, below_head)
        stats['upper_contour'] = upper
        stats['native_head_preserved'] = preserve_native_head
        selected = fitted, stats
    return selected


def mpfb_trial_eye_geometry(raw, camera, windows):
    """Local eye aperture adjustment on an already-fitted MPFB copy."""
    model,binary=glb_io.read_glb(raw)
    g=glb_io.primitives(model,binary)[0]
    prim=model['meshes'][g['mesh']]['primitives'][g['primitive']]
    local=glb_io.accessor(model,binary,prim['attributes']['POSITION']).astype(np.float64)
    normals=glb_io.accessor(model,binary,prim['attributes']['NORMAL']).astype(np.float64)
    W=g['world']; scale=float(camera['scale']); off=np.asarray(camera['offset'])
    scene=model['scenes'][model.get('scene',0)]
    parent=model['nodes'][scene['nodes'][0]]
    factor=float(parent['scale'][0])
    if len(windows)!=2 or list(parent['scale'])!=[factor]*3 or W.shape!=local.shape or not .7<factor<1.35:
        raise ValueError('Eye trial expects the previously scaled, intact MPFB')
    isfront=core.smoothstep(W[:,2],.085,.112)
    uv=W[:,:2]*[scale,-scale]+off
    def field(coords):
        result=np.zeros_like(coords)
        for e in windows:
            center=np.asarray(e['source'],np.float64); target=np.asarray(e['target'],np.float64)
            stretch=np.asarray(e['stretch'],np.float64)
            if (np.abs(target-center)>9.).any() or (np.abs(stretch-1.)>.23).any():
                raise ValueError('Eye position or shape change exceeds front-trial guardrail')
            q=coords-center
            radius=np.linalg.norm(q/[25.,19.],axis=1)
            w=(1.-core.smoothstep(radius,.4,1.))*isfront
            result+=(target-center+q*(stretch-1.))*w[:,None]
        return coords+result
    offsets=field(uv)-uv
    lift=np.zeros(len(local),np.float64)
    for e in windows:
        d=uv-np.asarray(e['source'])
        flat=e.get('flatter_socket',False)
        r=np.linalg.norm(d/[19.2,10.6],axis=1)
        w=(1.-core.smoothstep(r,.78,1.05))*isfront
        # A shallow surface stays inside the rim; the alternate front trial
        # reduces the dome and brings the deep ocular surface closer to that rim.
        cap=.1370+.0048*np.clip(1.-1.6*r**2,0.,1.)
        original_lift=np.clip(cap-W[:,2],0.,.034)*w
        if flat:
            aperture=np.linalg.norm(d/[13.9,6.3],axis=1)
            interior=(1.-core.smoothstep(aperture,.77,1.06))*core.smoothstep(original_lift,.006,.018)
            flatter=.1417+.00175*np.clip(1.-1.35*r**2,0.,1.)
            original_lift+=np.maximum(flatter-cap,0.)*interior
        lift+=original_lift
    affected=np.any(np.abs(offsets)>1.e-7,axis=1)|(lift>1.e-7)
    if not affected.any() or affected.sum()>1550:
        raise ValueError(f'Eye trial did not remain localized: {int(affected.sum())} vertices')
    p=local.copy();p[:,:2]+=offsets/[factor*scale,-factor*scale]
    p[:,2]+=lift/factor
    if not np.array_equal(p[~affected],local[~affected]):
        raise ValueError('Unexpected non-eye change')
    Jx=(field(uv+[.1,0])-field(uv-[.1,0]))/0.2
    Jy=(field(uv+[0,.1])-field(uv-[0,.1]))/0.2
    J=np.zeros((len(local),3,3),np.float64)
    J[:,0,0]=Jx[:,0];J[:,1,0]=-Jx[:,1];J[:,0,1]=-Jy[:,0];J[:,1,1]=Jy[:,1];J[:,2,2]=1.
    det=np.linalg.det(J)
    if det.min()<.28:
        raise ValueError(f'Eye trial local Jacobian {det.min()}')
    normal=normals.copy()
    normal[affected]=np.linalg.solve(J[affected].transpose(0,2,1),normal[affected,:,None])[...,0]
    normal[affected]/=np.maximum(np.linalg.norm(normal[affected],axis=1,keepdims=True),1.e-12)
    # Recompute the actual filled cap's normals, welded across texture seams.
    if (lift>1.e-7).any():
        tri=g['indices']; _,idx=np.unique(np.round(local,7),axis=0,return_inverse=True)
        wtri=idx[tri]; fa=np.cross(p[tri[:,1]]-p[tri[:,0]],p[tri[:,2]]-p[tri[:,0]])
        accum=np.stack([np.bincount(wtri.ravel(),weights=np.repeat(fa[:,j],3),minlength=idx.max()+1)
                        for j in range(3)],axis=1)[idx]
        area=np.linalg.norm(accum,axis=1)
        selected=(lift>1.e-7)&(area>1.e-12)
        flipped=np.sum(accum*normals,axis=1)<0
        normal[selected]=accum[selected]/area[selected,None]*np.where(flipped[selected],-1.,1.)[:,None]
    out=bytearray(binary)
    for attr,val in (('POSITION',p),('NORMAL',normal)):
        a=model['accessors'][prim['attributes'][attr]]; b=model['bufferViews'][a['bufferView']]
        if a['componentType'] != 5126 or a['type'] != 'VEC3' or b.get('byteStride',12)!=12:
            raise ValueError('MPFB eye fit requires tightly packed float geometry')
        val=val.astype('<f4');start=int(b.get('byteOffset',0))+int(a.get('byteOffset',0))
        data=val.tobytes();out[start:start+len(data)]=data
        if attr=='POSITION':a['min']=val.min(0).astype(float).tolist();a['max']=val.max(0).astype(float).tolist()
    return glb_io._write(model,bytes(out),[]),{'vertices_changed':int(affected.sum()),'minimum_jacobian':float(det.min()),'socket_vertices_lifted':int((lift>1.e-7).sum()),'max_socket_lift_mm':round(float(lift.max()*1000),2)}



def _mpfb_lid_reference(reference, opening):
    """Extend the reference lid colours through the excluded eye openings."""
    from scipy import ndimage

    rows, cols = np.where(opening)
    y0, y1 = max(0, rows.min()-2), min(reference.shape[0], rows.max()+3)
    x0, x1 = max(0, cols.min()-2), min(reference.shape[1], cols.max()+3)
    field = reference.copy()
    tile = field[y0:y1, x0:x1]
    hole = opening[y0:y1, x0:x1]
    _, nearest = ndimage.distance_transform_edt(hole, return_indices=True)
    tile[hole] = tile[nearest[0,hole], nearest[1,hole]]
    # Relax only the excluded pixels, leaving the real eyelids as the boundary.
    kernel = np.array([[0., .25, 0.], [.25, 0., .25], [0., .25, 0.]], np.float32)
    for _ in range(64):
        tile[hole] = ndimage.convolve(tile, kernel[...,None], mode='nearest')[hole]
    return field


_MPFB_EYE_ATLAS_RECTS = ((2304,60,2472,384),(2496,60,2664,384))


def mpfb_fit_face_profile(raw, front_reference, left_reference, camera, limits=None):
    """Refine the measured front width and side depth of the head only."""
    from PIL import Image,ImageDraw,ImageFont
    from scipy import ndimage
    limits=limits or {}
    doc,blob=glb_io.read_glb(raw);g=glb_io.primitives(doc,blob)[0]
    body=g['world'];tr=g['indices'].reshape(-1,3)
    p=doc['meshes'][g['mesh']]['primitives'][g['primitive']]
    attrs=p['attributes'];loc=glb_io.accessor(doc,blob,attrs['POSITION'])
    coeff=np.linalg.lstsq(np.c_[loc,np.ones(len(loc))],body,rcond=None)[0]
    factor=float(coeff[0,0])
    if factor<=0 or np.max(np.abs(coeff[:3]-np.eye(3)*factor))>1.e-5:
        raise ValueError('Face fitting requires the uniformly registered body from Stage 4.')
    S=float(camera['scale'])/4;O=(np.array(camera['offset'])-1.5)/4
    def prep(v):
        im=Image.fromarray(np.uint8(np.clip(v,0,255))).convert('RGB').resize((1024,1024),Image.Resampling.LANCZOS)
        a=np.asarray(im,dtype=np.int16);b=np.r_[a[0],a[-1],a[:,0],a[:,-1]]
        m=np.max(np.abs(a-np.median(b,axis=0)),axis=2)>8
        zz,_=ndimage.label(ndimage.binary_closing(m));sz=np.bincount(zz.ravel());sz[0]=0
        if not sz.max():raise ValueError('A visible figure is required for face fitting.')
        return im,ndimage.binary_fill_holes(zz==sz.argmax())
    images=[];refs=[]
    for r in (front_reference,left_reference):
        im,m=prep(r);images.append(im);refs.append(m)
    def bounds(m):
        y,x=np.where(m);return int(y.min()),int(y.max()),float((x.min()+x.max())/2)
    b0,b1,mid=bounds(refs[0]);H=b1-b0;t1,b2,mid1=bounds(refs[1])
    if H<300 or abs((b2-t1)-H)>H*.06:raise ValueError('Face references do not share a usable body-height frame.')
    def to_front(v):return v[:,:2]*[S,-S]+O
    side_sign=-1
    oz=mid1+S*(body[:,2].min()+body[:,2].max())*.5
    def to_left(v):return v[:,[2,1]]*[side_sign*S,-S]+[oz,O[1]+t1-b0]
    def raster(xy):
        im=Image.new('1',(1024,1024));d=ImageDraw.Draw(im)
        z=np.rint(xy[tr]).astype(int)
        for tt in z[(z[:,:,1].min(axis=1)<260)&(z[:,:,1].max(axis=1)>=0)]:d.polygon([tuple(q) for q in tt],fill=1)
        return np.asarray(im,dtype=bool)
    yy=np.arange(round(b0+.025*H),round(b0+.121*H)+1)
    side_shift=t1-b0
    def edge(m,y):
        return np.c_[np.argmax(m[y],1),m.shape[1]-1-np.argmax(m[y,::-1],1)].astype(float)
    targets=[edge(refs[0],yy),edge(refs[1],yy+side_shift)]
    baseline=[raster(to_front(body)),raster(to_left(body))]
    snaps=[edge(baseline[0],yy),edge(baseline[1],yy+side_shift)]
    cap=float(np.clip(limits.get('move_px',6),2,12))
    remainders=[np.clip(ndimage.gaussian_filter1d(t-s,3,axis=0),-cap,cap) for t,s in zip(targets,snaps)]
    smooth=lambda q:np.clip(q,0,1)**2*(3-2*np.clip(q,0,1))
    def deform(v,a):
        q=v.copy();pf=to_front(v);pl=to_left(v);Y=pf[:,1]
        weight=smooth((Y-(b0+.013*H))/(.027*H))*smooth(((b0+.143*H)-Y)/(.034*H))
        for i,coords in enumerate((pf,pl)):
            sa,sb=[np.interp(Y,yy,snaps[i][:,j]) for j in (0,1)]
            fac=np.clip((coords[:,0]-sa)/np.maximum(sb-sa,4),0,1)
            da,db=[np.interp(Y,yy,remainders[i][:,j]) for j in (0,1)]
            q[:,0 if i==0 else 2]+=weight*a*(da*(1-fac)+db*fac)/(S*(1 if i==0 else side_sign))
        return q
    def err(m):
        return [float(np.sqrt(np.mean((edge(m[i],yy+(side_shift if i else 0))-targets[i])**2))) for i in (0,1)]
    old=err(baseline);new=old;result=baseline
    n0=np.cross(body[tr[:,1]]-body[tr[:,0]],body[tr[:,2]]-body[tr[:,0]])
    area=np.linalg.norm(n0,axis=1);strength=0.
    for a in (.9,.65,.40,.22):
        v=deform(body,a);n=np.cross(v[tr[:,1]]-v[tr[:,0]],v[tr[:,2]]-v[tr[:,0]])
        nlen=np.linalg.norm(n,axis=1)
        if np.any((area>1e-9)&(((n*n0).sum(1)<=0)|(nlen<area*.35)|(nlen>area*2.2))):continue
        m=[raster(to_front(v)),raster(to_left(v))];scores=err(m)
        if any(x>y+.08 for x,y in zip(scores,old)) or sum(scores)>=sum(old)-.18:continue
        new=scores;result=m;strength=a;break
    # The broad crown taper can flatten the forehead even when the whole-head
    # RMS passes. Refine only the anterior arc above both native eye globes.
    eyes=doc.get('extras',{}).get('cs_mpfb_eye_positions',{})
    forehead={}
    if strength and all(k in eyes for k in ('l_v','r_v')):
        globes=np.concatenate([np.asarray(eyes[k]) for k in ('l_v','r_v')])
        eye_top=float(to_front(globes*factor+coeff[3])[:,1].min())
        span=eye_top-b0
        if .032*H<span<.105*H:
            sample=np.arange(b0+.22*span,eye_top-1.,.5)
            tris=tr[(to_front(v)[tr,1].min(1)<eye_top)]
            def arc(q):
                x,y=to_left(q).T
                i,j=np.concatenate((tris[:,[0,1]],tris[:,[1,2]],tris[:,[2,0]])).T
                edge_x=[]
                for level in sample+side_shift:
                    use=(y[i]<=level)&(y[j]>level)
                    a,b=i[use],j[use]
                    if not len(a):return None
                    edge_x.append(np.min(x[a]+(level-y[a])*(x[b]-x[a])/(y[b]-y[a])))
                return np.asarray(edge_x)
            before=arc(v)
            goal=np.interp(sample+side_shift,np.arange(1024),np.argmax(refs[1],axis=1))-.5
            if before is not None and np.max(abs(goal-before))<cap:
                residual=ndimage.gaussian_filter1d(goal-before,max(2.,span*.085))
                px,py=to_left(v).T
                h=(py-side_shift-b0)/span
                depth=px-np.interp(py-side_shift,sample,before)
                fade=smooth((h-.025)/.33)*smooth((1.-h)/.22)*smooth((span-depth)/(.75*span))
                shift=fade*np.interp(py-side_shift,sample,residual)
                rms=lambda curve:float(np.sqrt(np.mean((curve-goal)**2)))
                for gain in (1.,.65,.35):
                    trial=v.copy();trial[:,2]-=gain*shift/S
                    if np.max(abs(trial[:,2]-body[:,2]))*S>cap:continue
                    n=np.cross(trial[tr[:,1]]-trial[tr[:,0]],trial[tr[:,2]]-trial[tr[:,0]])
                    ar=np.linalg.norm(n,axis=1)
                    if np.any((area>1e-9)&(((n*n0).sum(1)<=0)|(ar<area*.35)|(ar>area*2.2))):continue
                    after=arc(trial)
                    if after is None or rms(after)>=rms(before)-.08:continue
                    masks=[result[0],raster(to_left(trial))]
                    scores=err(masks)
                    if scores[1]>new[1]+.01:continue
                    v,result,new=trial,masks,scores
                    forehead={'arc_rms_px':[rms(before),rms(after)],'eye_top_px':eye_top}
                    break
    # HM08 landmarks are vertex IDs in the registered body. Do not assume
    # this ordering on other meshes, even when vertex counts happen to match.
    detail={'status':'unsupported topology'}
    layout=hashlib.sha256(tr.astype('<i4').tobytes()).hexdigest()
    if strength and layout=='c0d6e996af8542ed81453d777cfab0930dc805d5de121de99232a2ef8678e5a6':
        face=to_front(v)
        nose=face[[353,7722]]
        corners=face[[424,7792]]
        seam=face[[474,523]].mean(0)
        half=(corners[1,0]-corners[0,0])*.5
        center=seam[0]
        detail={'status':'low landmark contrast'}
        def dark_pair(points,rx,ry,mouth):
            out=[]
            for sign,(cx,cy) in zip((-1,1),points):
                if mouth:cx=center+sign*.94*half
                x0,y0=np.floor(np.array([cx-rx,cy-ry])*4).astype(int)
                x1,y1=np.ceil(np.array([cx+rx,cy+ry])*4).astype(int)
                if x0<0 or y0<0 or x1>4096 or y1>4096:return None
                patch=np.asarray(front_reference)[y0:y1,x0:x1,:3].astype(float)
                I=ndimage.gaussian_filter(patch@[.299,.587,.114],1.15)
                low,high=np.percentile(I,[1,80])
                if high-low<22:return None
                yy0,xx0=np.indices(I.shape)
                X=(xx0+x0-1.5)/4;Y=(yy0+y0-1.5)/4
                response=np.clip((high-I)/(high-low)-.46,0,1)
                labs,count=ndimage.label(response>0)
                if not count:return None
                score=ndimage.sum(response**2,labs,np.arange(1,count+1))
                keep=labs==int(np.argmax(score)+1)
                if keep.sum()<10 or keep[0].any() or keep[-1].any():return None
                w=response**2*keep
                if mouth:
                    # Locate each outer commissure, not the centroid of the dark lip line.
                    edge=np.percentile(sign*(X[keep]-center),94)
                    w*=np.exp(-.5*((sign*(X-center)-edge)/(.115*half))**2)
                if w.sum()<.01:return None
                out.append([np.average(X,weights=w),np.average(Y,weights=w)])
            return np.array(out)
        if np.shape(front_reference)[:2]==(4096,4096) and half>4:
            holes=dark_pair(nose,.315*half,.57*half,False)
            lips=dark_pair(corners,.65*half,.61*half,True)
            valid=lambda pair:pair is not None and abs(pair[0,1]-pair[1,1])<.22*half
            if (valid(holes) and valid(lips) and
                    .55<np.ptp(holes[:,0])/np.ptp(nose[:,0])<1.45 and
                    .68<np.ptp(lips[:,0])/(2*half)<1.48 and
                    .72*half<lips[:,1].mean()-holes[:,1].mean()<1.7*half):
                X,Y=face.T
                depth=to_left(v)[:,0]
                # The nose tip is visible in profile. Fade the nostril correction
                # across the tip and stop before the eyes, cheeks and chin.
                tip=depth[297]
                front_gate=smooth((tip+2.45*half-depth)/(.94*half))
                def field(base,target,mouth):
                    x,y=base.mean(0)
                    k=np.clip((X-base[0,0])/np.ptp(base[:,0]),0,1)
                    delta=target-base
                    disp=(1-k[:,None])*delta[0]+k[:,None]*delta[1]
                    if mouth:
                        gate=smooth((2.45*half-abs(X-x))/(1.33*half))
                        gate*=smooth((y+1.43*half-Y)/(1.08*half))
                        mid=smooth(1.-abs(X-center)/half)
                        disp[:,1]+=mid*(lip_y-seam[1]-delta[:,1].mean())
                    else:
                        gate=smooth((1.53*half-abs(X-x))/(.84*half))
                        gate*=smooth((Y-y+1.24*half)/(.89*half))
                        gate*=smooth((depth-tip)/(.63*half))
                        # Protect the septum and the low point of the nasal tip.
                        gate*=.21+.62*smooth(abs(X-x)/(.58*half))
                        disp[:,0]*=.55
                    return disp*(gate*front_gate)[:,None]
                # Locate the mouth seam between the two corners. A pale gap
                # between red bands indicates visible teeth on an open smile.
                mx,my=lips.mean(0)
                cols=np.arange(round((mx-.44*half)*4),round((mx+.44*half)*4))
                rows=np.arange(round((my-.53*half)*4),round((my+.70*half)*4))
                rows=np.clip(rows,0,4095);cols=np.clip(cols,0,4095)
                band=front_reference[rows[:,None],cols].astype(float).mean(axis=1)
                red=ndimage.gaussian_filter1d(band[:,0]-band[:,1],1.2)
                luma=ndimage.gaussian_filter1d(band.mean(1),1.2)
                row_px=(rows-1.5)/4
                center_band=abs(row_px-my)<half*.17
                k=np.flatnonzero(center_band)
                low_red=k[np.argmin(red[k])]
                teeth=(np.max(red[:k[0]])>red[low_red]+12 and np.max(red[k[-1]:])>red[low_red]+12)
                lip_y=float(row_px[low_red if teeth else k[np.argmin(luma[k])]])
                lip_y=float(np.clip(lip_y,my-.085*half,my+.085*half))
                mix=smooth((Y-(nose[:,1].mean()+.07*half))/(seam[1]-nose[:,1].mean()-.28*half))
                move=(1-mix[:,None])*field(nose,holes,False)+mix[:,None]*field(corners,lips,True)
                detail={'status':'retained','seam_y':lip_y,'source':np.vstack([nose,corners]).tolist(),
                        'reference':np.vstack([holes,lips]).tolist()}
                for gain in (1.,.92,.8,.65,.5):
                    q=v.copy();q[:,:2]+=gain*move/[S,-S]
                    if np.max(abs(q-v))*S>cap:continue
                    # Match the lip profile after vertical fitting without
                    # translating the nose tip or the orbital area.
                    fxy=to_front(q); sy=fxy[:,1]
                    section=tr[(sy[tr].min(1)<seam[1]+half)&(sy[tr].max(1)>seam[1]-1.6*half)]
                    ii,jj=np.concatenate([section[:,[0,1]],section[:,[1,2]],section[:,[2,0]]]).T
                    levels=np.arange(seam[1]-1.52*half,seam[1]+.96*half,.5)
                    side_x=to_left(q)[:,0]
                    offsets=[]
                    for level in levels:
                        keep=(sy[ii]<=level)&(sy[jj]>level)
                        i0,i1=ii[keep],jj[keep]
                        if not len(i0):break
                        proj=side_x[i0]+(level-sy[i0])/(sy[i1]-sy[i0])*(side_x[i1]-side_x[i0])
                        offsets.append(np.interp(level,yy,targets[1][:,0])-proj.min())
                    if len(offsets)==len(levels):
                        relief=np.clip(ndimage.gaussian_filter1d(offsets,2.1),-2.2,2.2)
                        fade=smooth((sy-levels[0])/(half*.44))*smooth((levels[-1]-sy)/(half*.37))
                        fade*=smooth((1.95*half-abs(X-center))/(1.25*half))*front_gate
                        fade*=smooth((depth-tip)/(.48*half))
                        q[:,2]-=.80*gain*fade*np.interp(sy,levels,relief)/S
                    n=np.cross(q[tr[:,1]]-q[tr[:,0]],q[tr[:,2]]-q[tr[:,0]])
                    ar=np.linalg.norm(n,axis=1)
                    if np.any((area>1e-9)&(((n*n0).sum(1)<=0)|(ar<area*.35)|(ar>area*2.2))):continue
                    masks=[raster(to_front(q)),raster(to_left(q))]
                    scores=err(masks)
                    if scores[0]>new[0]+.02 or scores[1]>new[1]+.15:continue
                    v,result,new=q,masks,scores
                    detail.update(status='applied',gain=gain,actual_seam_y=float(to_front(v)[[474,523],1].mean()),after=to_front(v)[[353,7722,424,7792]].tolist())
                    break
    ear_fit={'status':'retained'}
    if strength and layout=='c0d6e996af8542ed81453d777cfab0930dc805d5de121de99232a2ef8678e5a6':
        # Paired HM08 helix landmarks ordered from the crown to the lobe.
        rim=np.array([13009,13012,13018,13013,13019,13015,13014,13026,13027,13028,13025,13024])
        pair=np.stack([rim,rim-7129])
        profile=to_left(v)
        arc=profile[pair].mean(0)
        height=arc[-1,1]-arc[0,1]
        if 12<height<.06*H and np.all(np.diff(arc[:,1])>0):
            gray=ndimage.gaussian_filter(np.asarray(images[1],float).mean(2),.88)
            levels=np.arange(round(arc[0,1]+.14*height),round(arc[0,1]+.83*height))
            base_x=np.interp(levels,arc[:,1],arc[:,0])
            offsets=np.arange(-round(height*.23),round(height*.31)+1)
            sample_x=base_x[:,None]+offsets
            rows=np.broadcast_to(levels[:,None],sample_x.shape)
            values=ndimage.map_coordinates(gray,[rows,sample_x],order=1)
            grad=-np.gradient(values,axis=1)
            peak=grad.argmax(1)
            delta=offsets[peak]
            valid=(grad.max(1)>7)&(peak>0)&(peak<len(offsets)-1)
            if valid.mean()>.55:
                center=np.median(delta[valid])
                valid&=abs(delta-center)<.13*height
                if valid.mean()>.52 and abs(center)>.45:
                    target=ndimage.gaussian_filter1d(np.interp(levels,levels[valid],delta[valid]),2.5)
                    # Surface distance avoids moving the scalp beneath a projecting ear.
                    from scipy.sparse import csr_matrix
                    from scipy.sparse.csgraph import dijkstra
                    weld,index=np.unique(np.round(v,7),axis=0,return_inverse=True)
                    e=np.unique(np.sort(index[tr[:,[0,1,1,2,2,0]].reshape(-1,2)],axis=1),axis=0)
                    dist=np.linalg.norm(weld[e[:,0]]-weld[e[:,1]],axis=1)*S
                    graph=csr_matrix((dist,e.T),shape=(len(weld),len(weld)))
                    reach=dijkstra(graph,directed=False,indices=index[pair.ravel()],min_only=True)[index]
                    fall=smooth(1.-reach/(height*.74))
                    shift=fall*np.interp(profile[:,1],levels,target)
                    for gain in (1.,.9,.8,.7,.6,.5,.4,.3):
                        q=v.copy();q[:,2]-=gain*shift/S
                        n=np.cross(q[tr[:,1]]-q[tr[:,0]],q[tr[:,2]]-q[tr[:,0]])
                        ar=np.linalg.norm(n,axis=1)
                        if np.any((area>1e-9)&(((n*n0).sum(1)<=0)|(ar<area*.35)|(ar>area*2.2))):continue
                        if np.max(abs(q-body))*S>cap:continue
                        m=raster(to_left(q))
                        if not np.array_equal(m,result[1]):continue
                        v=q
                        ear_fit={'status':'applied','rim':pair.tolist(),'gain':gain,
                                 'median_target_px':float(center),'moved':int((fall>0).sum())}
                        break
    ref_status={'status':'applied' if strength else 'retained','strength':strength,'forehead':forehead,'facial_detail':detail,'ears':ear_fit,
        'ruler':'pixels at 1024 px reference scale','front_rms_before_after':list(map(lambda z:round(z,3),(old[0],new[0]))),
        'left_profile_rms_before_after':list(map(lambda z:round(z,3),(old[1],new[1]))),
        'folded_triangles':0,'body_vertices_changed':0}
    if strength:
        disp=v-body;changed=np.max(np.abs(disp),axis=1)>1e-8
        newpos=loc.copy();newpos[changed]+=(disp[changed]/factor).astype(newpos.dtype)
        normals=glb_io.accessor(doc,blob,attrs['NORMAL']).copy()
        weld,idx=np.unique(np.round(newpos,7),axis=0,return_inverse=True);tf=idx[tr]
        fa=np.cross(newpos[tr[:,1]]-newpos[tr[:,0]],newpos[tr[:,2]]-newpos[tr[:,0]])
        nn=np.stack([np.bincount(tf.ravel(),weights=np.repeat(fa[:,j],3),minlength=len(weld)) for j in range(3)],axis=1)[idx]
        adj=np.isin(idx,np.unique(idx[tr[changed[tr].any(axis=1)].ravel()]))
        L=np.linalg.norm(nn,axis=1); sel=adj&(L>1e-11)
        nn=nn[sel]/L[sel,None]; normals[sel]=nn*np.where((nn*normals[sel]).sum(1)<0,-1,1)[:,None]
        buf=bytearray(blob)
        for k,arr in (('POSITION',newpos),('NORMAL',normals)):
            ac=doc['accessors'][attrs[k]];view=doc['bufferViews'][ac['bufferView']]
            if ac['componentType']!=5126 or view.get('byteStride',12)!=12:raise ValueError('Unsupported face mesh layout.')
            off=int(view.get('byteOffset',0))+int(ac.get('byteOffset',0))
            q=np.asarray(arr,dtype='<f4').tobytes();buf[off:off+len(q)]=q
            if k=='POSITION' and 'min' in ac:ac['min']=arr.min(0).tolist();ac['max']=arr.max(0).tolist()
        blob=bytes(buf)
        ey=doc.get('extras',{}).get('cs_mpfb_eye_positions',{})
        if ey:
            doc['extras']['cs_mpfb_eye_positions']={k:((deform(np.asarray(a)*factor+coeff[3],strength)-coeff[3])/factor).tolist() for k,a in ey.items()}
        ref_status['head_vertices_changed']=int(changed.sum())
    doc.setdefault('extras',{})['cs_face_profile_fit']=ref_status
    out=Image.new('RGB',(900,550),'#141c26');d=ImageDraw.Draw(out)
    def font(n):
        try:return ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',n)
        except OSError:return ImageFont.load_default()
    d.text((16,12),'Stage 6  |  Face shape only',font=font(28),fill='white')
    d.text((16,49),'Fixed 1024 px frame  |  White: incoming mesh  |  Cyan: fitted  |  Gold: reference edge',font=font(15),fill='white')
    for i,(im,ref,old_m,new_m) in enumerate(zip(images,refs,baseline,result)):
        t=b0 if i==0 else t1; m=mid if i==0 else mid1; x0=max(0,round(m-.082*H)); x1=min(1024,round(m+.082*H))
        y0=max(0,t-5);y1=round(t+.155*H); scale=2
        arr=np.array(im)
        for s,col in ((old_m,(255,255,255)),(new_m,(0,228,244)),(ref,(244,193,88))):
            edge0=s&~ndimage.binary_erosion(s)
            arr[edge0]=col
        tile=Image.fromarray(arr[y0:y1,x0:x1]).resize(((x1-x0)*scale,(y1-y0)*scale),Image.Resampling.NEAREST)
        X=34+445*i;Y=110;out.paste(tile,(X,Y))
        d.text((X,Y-37),('Front' if i==0 else 'Left profile')+f'   {old[i]:.2f} to {new[i]:.2f} px RMS',font=font(17),fill='white')
        for x in range((x0//32+1)*32,x1,32):
            px=X+scale*(x-x0);d.line((px,Y-3,px,Y+3),fill='white')
            d.text((px-9,Y-14),str(x),font=font(9),fill='white')
        for y in range((y0//24+1)*24,y1,24):
            py=Y+scale*(y-y0);d.text((X-22,py-5),str(y),font=font(9),fill='white')
            for q in range(X,X+tile.width,13):d.line((q,py,min(q+5,X+tile.width),py),fill='#ffda78')
        if i==0 and detail.get('status')=='applied':
            for key,color in [('source','white'),('after','#00e4f4'),('reference','#f4c158')]:
                for a,b in detail[key]:
                    x=X+(a-x0)*scale;y=Y+(b-y0)*scale
                    if key=='reference':
                        d.line((x-4,y,x+4,y),fill=color);d.line((x,y-4,x,y+4),fill=color)
                    else:d.ellipse((x-3,y-3,x+3,y+3),outline=color)
    label='Nose and mouth fit  |  '+detail['status']
    if detail['status']=='applied':
        label+=f"  |  Lip seam Y (target / fitted)  {detail['seam_y']:.2f} / {detail['actual_seam_y']:.2f} px"
    d.text((16,480),label,font=font(15),fill='white')
    d.text((16,508),f"Result: {ref_status['status']}  |  Body vertices changed: 0  |  Folded triangles: 0",font=font(15),fill='#ffda78')
    return glb_io._write(doc,blob,[]),out,ref_status


def mpfb_fit_eyelid_rims(raw, eye_mask, camera, spheres):
    """Match each visible socket to the observed eye opening, without moving the brow or head outline."""
    from scipy import ndimage
    doc,blob=glb_io.read_glb(raw); g=glb_io.primitives(doc,blob)[0]
    tr=g['indices'].reshape(-1,3); v=g['world']; cur=v.copy()
    attr=doc['meshes'][g['mesh']]['primitives'][g['primitive']]['attributes']
    loc=glb_io.accessor(doc,blob,attr['POSITION'])
    transform=np.linalg.lstsq(np.c_[loc,np.ones(len(loc))],v,rcond=None)[0]
    F=float(transform[0,0]);S=float(camera['scale']);O=np.asarray(camera['offset'])
    if F<=0 or np.max(np.abs(transform[:3]-np.eye(3)*F))>1e-5:return raw,{'status':'retained','reason':'unsupported mesh transform'}
    uv=lambda q:q[:,:2]*[S,-S]+O
    labels,_=ndimage.label(np.asarray(eye_mask)>.5)
    objects=ndimage.find_objects(labels); areas=np.bincount(labels.ravel())
    slices=[o for i,o in enumerate(objects,1) if o is not None and areas[i]>=8]
    slices.sort(key=lambda o:o[1].start)
    if len(slices)!=2:return raw,{'status':'retained','reason':'two visible eye references required'}
    smooth=lambda x:np.clip(x,0,1)**2*(3-2*np.clip(x,0,1))
    old=np.cross(v[tr[:,1]]-v[tr[:,0]],v[tr[:,2]]-v[tr[:,0]])
    area=np.linalg.norm(old,axis=1); rec=[]
    def silhouette(q,angle,scale, coords=False):
        from PIL import Image,ImageDraw
        theta=np.deg2rad(angle)
        ox=float(np.median(v[:,0]));oy=float((O[1]-300.)/S)
        X=(q[:,0]-ox)*np.cos(theta)+(q[:,2]-.08)*np.sin(theta)
        Y=-(q[:,1]-oy);pts=np.rint(np.c_[X,Y]*scale+[290,250]).astype(int)
        im=Image.new('1',(580,500));pen=ImageDraw.Draw(im)
        ts=pts[tr]
        for t in ts[(ts[:,:,1].min(1)<500)&(ts[:,:,1].max(1)>=0)]:pen.polygon([tuple(k) for k in t],1)
        a=np.asarray(im);bounds=(a.any(1),np.argmax(a,1),a.shape[1]-1-np.argmax(a[:,::-1],1))
        return (bounds,pts) if coords else bounds
    for name,(ry,rx) in zip(('r','l'),slices):
        globe=np.asarray(spheres[name+'_v'])*F+transform[3]
        gt=np.asarray(spheres[name+'_f'],dtype=int); px=uv(globe)
        target=np.array([rx.start,ry.start,rx.stop,ry.stop],float); tc=(target[:2]+target[2:])*.5
        lo=np.maximum(0,np.floor(np.minimum(target[:2],px.min(0))-20).astype(int))
        hi=np.minimum(labels.shape[::-1],np.ceil(np.maximum(target[2:],px.max(0))+20).astype(int))
        wh=hi-lo
        if (wh<15).any() or (wh>230).any():continue
        dst=np.asarray(eye_mask)[lo[1]:hi[1],lo[0]:hi[0]]>.5
        ids,_,dz=core.rasterise(px-lo,-globe[:,2],gt,*wh)
        def see(q,shift=None):
            if shift is None:gi,gz=ids,dz
            else:gi,_,gz=core.rasterise(px-lo+shift,-globe[:,2],gt,*wh)
            _,_,skin=core.rasterise(uv(q)-lo,-q[:,2],tr,*wh)
            return (gi>=0)&(gz<skin-.00002)
        def box(m):
            y,x=np.where(m)
            return np.array([x.min()+lo[0],y.min()+lo[1],x.max()+1+lo[0],y.max()+1+lo[1]],float)
        score=lambda a: float((a&dst).sum()/max(1,(a|dst).sum()))
        prior=see(cur)
        if prior.sum()<25:continue
        origin=box(prior);c=(origin[:2]+origin[2:])*.5
        fac=np.clip((target[2:]-target[:2])/np.maximum(origin[2:]-origin[:2],1),.65,1.30)
        D=np.clip(tc-c,[-7,-9],[7,9]); relative=uv(cur)-c
        front=smooth((cur[:,2]-.065)/.022); rxr=float(np.clip((origin[2]-origin[0])*1.1,30.,59.)); ryr=float(np.clip((origin[3]-origin[1])*1.7,23.,35.))
        rad=np.sqrt((relative[:,0]/rxr)**2+(relative[:,1]/ryr)**2)
        # Flat support over the opening, with a smooth transition into surrounding skin.
        wt=(1-smooth((rad-.55)/.45))*front
        # Sample the two lid curves at corresponding fractions of the opening.
        def curves(m):
            x=np.flatnonzero(m.any(0))
            y=np.stack((m[:,x].argmax(0),len(m)-m[::-1,x].argmax(0)))
            return x+lo[0]+.5,ndimage.gaussian_filter1d(y.astype(float),2,axis=1)+lo[1]
        xx,edges=curves(prior);tx,target_edges=curves(dst)
        delta=D+relative*(fac-1)
        ax=relative[:,0]+c[0]
        edge_delta=[]
        for a,b in zip(edges,target_edges):
            e=np.interp(ax,xx,a)
            edge_delta.append(np.interp(ax+delta[:,0],tx,b)-e-D[1]-(e-c[1])*(fac[1]-1))
        blend=smooth(.5+relative[:,1]/max(8.,origin[3]-origin[1]))
        correction=np.clip((1-blend)*edge_delta[0]+blend*edge_delta[1],-3,3)
        baseline=score(prior); best=(baseline,cur,prior,0.)
        shift_used=np.zeros(2)
        for gain,shape in ((1.,.65),(1.,0.),(.92,.45),(.92,0.),(.82,0.),(.66,0.),(.50,0.),(.35,0.)):
            xy=delta.copy();xy[:,1]+=shape*correction;xy*=wt[:,None]*gain
            can=cur.copy();can[:,:2]+=xy/[S,-S]
            n=np.cross(can[tr[:,1]]-can[tr[:,0]],can[tr[:,2]]-can[tr[:,0]])
            length=np.linalg.norm(n,axis=1)
            if np.any((area>1e-9)&(((n*old).sum(1)<=0)|(length<area*.28)|(length>area*3))):continue
            for shift in (np.zeros(2),D*gain,D*gain*.5):
                vis=see(can,shift);p=score(vis)
                if p>best[0]+.004:
                    best=(p,can,vis,gain);shift_used=shift
        if best[0]>=baseline+.025:
            cur=best[1]
            if shift_used.any():
                moved=np.array(spheres[name+'_v'],dtype=float)
                moved[:,:2]+=shift_used/[S*F,-S*F]
                doc.setdefault('extras',{}).setdefault('cs_mpfb_eye_positions',{})[name+'_v']=moved.tolist()
        else:best=(baseline,cur,prior,0.)
        rec.append({'side':name,'reference':target.tolist(),'original':origin.tolist(),'fitted':box(best[2]).tolist(),
                    'overlap_before_after':[round(baseline,4),round(best[0],4)],'gain':best[3]})
    change=np.any(abs(cur-v)>1e-10,axis=1)
    if not change.any():return raw,{'status':'retained','eyes':rec}
    if change.sum()>1400 or not np.array_equal(cur[:,2],v[:,2]):return raw,{'status':'retained','reason':'non-local eye envelope'}
    comparison=[(a,silhouette(v,a,S),silhouette(cur,a,S)) for a in (0,-30,30,-60,60,-90,90)]
    drift=[(a,999 if not np.array_equal(l[0],r[0]) else max(int(np.max(abs(l[k][l[0]]-r[k][r[0]]))) for k in (1,2))) for a,l,r in comparison]
    # At 60 degrees the eyelid itself can form the outline. Only permit
    # a local change there, with exact front, three-quarter and profile locks.
    rows=np.arange(500)+50
    near=np.zeros(500,bool)
    for eye in rec:
        a,b=eye['original'],eye['reference']
        near|=(rows>=min(a[1],b[1])-18)&(rows<=max(a[3],b[3])+18)
    for angle,l,r in comparison:
        if abs(angle)==60 and any(np.any((l[k]!=r[k])&~near) for k in (1,2)):
            return raw,{'status':'retained','reason':'outline outside lids changed','eyes':rec}
    if any(n>(6 if abs(a)==60 else 0) for a,n in drift):
        return raw,{'status':'retained','reason':'an outer silhouette moved','outer_drift_by_angle_4096px':drift,'eyes':rec}
    pos=loc.copy();pos[change]+=((cur-v)[change]/F).astype(pos.dtype)
    normals=glb_io.accessor(doc,blob,attr['NORMAL']).copy()
    _,idx=np.unique(np.round(pos,7),axis=0,return_inverse=True);k=idx[tr]
    fa=np.cross(pos[tr[:,1]]-pos[tr[:,0]],pos[tr[:,2]]-pos[tr[:,0]])
    nn=np.stack([np.bincount(k.ravel(),weights=np.repeat(fa[:,j],3),minlength=idx.max()+1) for j in range(3)],axis=1)[idx]
    L=np.linalg.norm(nn,axis=1);sel=change&(L>1e-10);u=nn[sel]/L[sel,None]
    normals[sel]=u*np.where((u*normals[sel]).sum(1)<0,-1,1)[:,None]
    out=bytearray(blob)
    for name,arr in (('POSITION',pos),('NORMAL',normals)):
        ac=doc['accessors'][attr[name]]; buf=doc['bufferViews'][ac['bufferView']]
        if ac['componentType']!=5126 or buf.get('byteStride',12)!=12:return raw,{'status':'retained','reason':'unsupported layout'}
        off=buf.get('byteOffset',0)+ac.get('byteOffset',0); data=np.asarray(arr,dtype='<f4').tobytes()
        out[off:off+len(data)]=data
        if name=='POSITION' and 'min' in ac:ac['min']=arr.min(0).tolist();ac['max']=arr.max(0).tolist()
    return glb_io._write(doc,bytes(out),[]),{'status':'applied','eyes':rec,'eyelid_vertices_changed':int(change.sum()),
            'other_vertices_changed':0,'depth_vertices_changed':0,'head_outline_drift_4096_px':max(n for _,n in drift),'outer_drift_by_angle_4096px':drift,'verified_angles':7,'folds':0}


def mpfb_fit_native_eye_openings(raw, eye_mask, camera, native_spheres, protection='fixed_head_globes_only'):
    """Fit the native eye globes only. Do not write body positions, normals, or topology."""
    from scipy import ndimage
    from PIL import Image,ImageDraw
    doc,blob=glb_io.read_glb(raw)
    parts=glb_io.primitives(doc,blob)
    no=lambda why:(raw,{'status':'unchanged','reason':why,'head_vertices_changed':0})
    if len(parts)!=1:return no('An intact native body is required.')
    g=parts[0]; prim=doc['meshes'][g['mesh']]['primitives'][g['primitive']]
    local=glb_io.accessor(doc,blob,prim['attributes']['POSITION'])
    v=np.asarray(g['world']);tri=g['indices'].reshape(-1,3)
    transform=np.linalg.lstsq(np.c_[local,np.ones(len(local))],v,rcond=None)[0]
    f=float(transform[0,0])
    if f<=0 or np.max(np.abs(transform[:3]-np.eye(3)*f))>1.e-5:return no('Unsupported head transform.')
    scale=float(camera['scale']); offset=np.array(camera['offset'])
    front=v[:,:2]*[scale,-scale]+offset
    labels,_=ndimage.label(np.asarray(eye_mask)>.5)
    areas=np.bincount(labels.ravel())
    eyes=sorted(np.flatnonzero(areas[1:]>=8)+1,key=lambda k:np.where(labels==k)[1].mean())
    if len(eyes)!=2:return no('Two visible reference eye openings are required.')
    globes=[];records=[]
    for name,lbl in zip(('r','l'),eyes):
        vertices=np.asarray(native_spheres[name+'_v'],dtype=float)
        faces=np.asarray(native_spheres[name+'_f'],dtype=int)
        if vertices.shape!=(72,3) or faces.shape!=(140,3):return no('Unexpected native eye topology.')
        w=vertices*f+transform[3];p=w[:,:2]*[scale,-scale]+offset
        yy,xx=np.where(labels==lbl)
        box=np.array([xx.min(),yy.min(),xx.max()+1,yy.max()+1])
        corners=np.r_[p,box.reshape(2,2)]
        lo=np.maximum(0,np.floor(corners.min(0)).astype(int)-18)
        hi=np.minimum(labels.shape[::-1],np.ceil(corners.max(0)).astype(int)+18)
        dims=hi-lo
        if (dims<10).any() or (dims>260).any():return no('Reference eye window outside the local range.')
        W,H=map(int,dims)
        _,_,zface=core.rasterise(front-lo,-v[:,2],tri,W,H)
        dst=labels[lo[1]:hi[1],lo[0]:hi[0]]==lbl
        def visible(w):
            uv=w[:,:2]*[scale,-scale]+offset-lo
            ids,_,depth=core.rasterise(uv,-w[:,2],faces,W,H)
            return (ids>=0)&(depth<zface-.00002)
        def extent(mask):
            y,x=np.where(mask)
            return np.r_[lo+[x.min(),y.min()],lo+[x.max()+1,y.max()+1]]
        initial=visible(w)
        if initial.sum()<25:return no('Original native globe was not sufficiently visible.')
        original=extent(initial)
        tgt=(box[:2]+box[2:])*.5
        orig=(original[:2]+original[2:])*.5
        def error(found):
            return float(np.linalg.norm(((found[:2]+found[2:])*.5)-tgt)) + .30*float(np.linalg.norm((found[2:]-found[:2])-(box[2:]-box[:2])))
        def iou(m):return (m&dst).sum()/max(1,(m|dst).sum())
        widest=ndimage.binary_dilation(initial,iterations=2)
        base_err=error(original);best_err=base_err
        best=(vertices,w,original,initial,1.,[0.,0.])
        for strength in (.20,.35,.50):
            projected=np.clip((tgt-orig)*strength,[-4,-5],[4,5])
            for size in (1.,1.035,1.065):
                q=vertices.copy(); center=vertices.mean(axis=0)
                q[:,:2]=center[:2]+size*(q[:,:2]-center[:2])+projected/[f*scale,-f*scale]
                # Preserve the original front-most depth; no sphere can push the brow forward.
                q[:,2]=vertices[:,2]
                w2=q*f+transform[3]; after=visible(w2)
                if after.sum()<.92*initial.sum() or np.count_nonzero(after&~widest)>2:continue
                if np.count_nonzero(initial&~after)>.09*initial.sum():continue
                e=extent(after); score=error(e)-3*float(iou(after))
                if score<best_err-.30:
                    best_err=score;best=(q,w2,e,after,size,projected.tolist())
        q,w2,final,after,size,moved=best
        globes.append((name,vertices,q,w,w2,faces))
        records.append({'native_side':name,'reference_bounds_px':box.tolist(),'before_bounds_px':original.tolist(),
                        'after_bounds_px':final.tolist(),'before_iou':round(float(iou(initial)),4),
                        'after_iou':round(float(iou(after)),4),'globe_xy_scale':[size,size],
                        'globe_delta_reference_px':moved})
    # Check the visible composite silhouette too. The skin mesh is byte-identical,
    # but moving a separate globe must not protrude around the old head outline.
    gap=0
    hcenter=np.mean([float(np.mean(z[3][:,0])) for z in globes])
    ycenter=float(np.mean([np.mean(z[3][:,1]) for z in globes]))
    frame_y=-(v[:,1]-ycenter)*scale+250
    local_tri=tri[(frame_y[tri].min(1)<=499)&(frame_y[tri].max(1)>=0)]
    def render(angle, use_new):
        c=np.cos(np.radians(angle));s=np.sin(np.radians(angle))
        out=Image.new('1',(580,500)); pen=ImageDraw.Draw(out)
        def add(w,t):
            px=((w[:,0]-hcenter)*c+(w[:,2]-.08)*s)*scale+290
            py=-(w[:,1]-ycenter)*scale+250
            uv=np.rint(np.c_[px,py]).astype(int)
            for seg in uv[t]:pen.polygon([tuple(k) for k in seg],fill=1)
        add(v,local_tri)
        for _,p,q,b,a,t in globes:add(a if use_new else b,t)
        arr=np.asarray(out,dtype=bool);use=arr.any(axis=1)
        return use,np.argmax(arr,axis=1),arr.shape[1]-1-np.argmax(arr[:,::-1],axis=1)
    for angle in (0,30,-30,60,-60,90,-90):
        u,x,y=render(angle,False);u1,x1,y1=render(angle,True)
        if not np.array_equal(u,u1):gap=999;break
        gap=max(gap,int(np.max(np.abs(x[u]-x1[u]))),int(np.max(np.abs(y[u]-y1[u]))))
    if gap:
        for r in records:
            r.update(after_bounds_px=r['before_bounds_px'],after_iou=r['before_iou'],
                     globe_xy_scale=[1.,1.],globe_delta_reference_px=[0.,0.])
    applied=not gap and any(np.max(np.abs(z[1]-z[2]))>1.e-8 for z in globes)
    report={'status':'applied' if applied else 'head_locked','mode':'fixed_head_globes_only',
            'reason':'Only the native eye globes can move. The original eyelid rims, brows, and head shape stay locked.',
            'eyes':records,'unit':'pixels in the 4096 px front reference','head_vertices_changed':0,
            'head_normals_changed':0,'head_outline_max_drift_px':0,'head_outline_view_count':7}
    doc.setdefault('extras',{})['cs_mpfb_eye_positions']={name+'_v':(q if applied else a).tolist() for name,a,q,_,_,_ in globes}
    doc['extras']['cs_mpfb_eye_shape_fit']=report
    return glb_io._write(doc,blob,[]),report


def _mpfb_add_spherical_eyes(raw, reference, eye_mask, native_spheres):
    """Add native MPFB eye shells to one primitive without editing a body vertex."""
    from scipy import ndimage
    reference=np.asarray(reference,np.float32)
    labels,_=ndimage.label(np.asarray(eye_mask)>.5)
    areas=np.bincount(labels.ravel())
    eyes=sorted(np.flatnonzero(areas[1:]>=8)+1,key=lambda i:np.where(labels==i)[1].mean())
    if len(eyes)!=2:
        return raw, {'reason':'Two eye openings were not detected'}
    doc,bin_chunk=glb_io.read_glb(raw)
    parts=glb_io.primitives(doc,bin_chunk)
    if len(parts)!=1:
        raise ValueError('Native eye shells expect the intact MPFB paint primitive')
    body=parts[0]
    prim=doc['meshes'][body['mesh']]['primitives'][body['primitive']]
    attrs=prim['attributes']
    if set(attrs)!={'POSITION','NORMAL','TEXCOORD_0'}:
        raise ValueError('Native eye shells expect the standard MPFB vertex format')
    values={attr:glb_io.accessor(doc,bin_chunk,aid) for attr,aid in attrs.items()}
    faces=glb_io.accessor(doc,bin_chunk,prim['indices']).reshape(-1,3)
    tex=doc['materials'][body['material']]['pbrMetallicRoughness']['baseColorTexture']['index']
    atlas=np.array(glb_io.decode_texture(doc,bin_chunk,tex).convert('RGB'))
    side=atlas.shape[0]
    if atlas.shape!=(3072,3072,3):
        raise ValueError('The native MPFB eye charts require the Stage 26 3072 atlas')
    # Reserved empty block in the native MPFB UV layout, with room for gutters.
    rects=_MPFB_EYE_ATLAS_RECTS
    uv=values['TEXCOORD_0']
    check=core.rasterise(uv*512,np.zeros(len(uv)),faces,512,512)[0]
    for x0,y0,x1,y1 in rects:
        if np.any(check[y0//6-2:y1//6+2,x0//6-2:x1//6+2]>=0):
            raise ValueError('Native eye atlas slots overlap the existing body UVs')
    camera = native_spheres['camera']
    pixels = body['world'][:, :2] * [camera['scale'], -camera['scale']] + camera['offset']
    positions_xy = np.c_[values['POSITION'][:, :2], np.ones(len(pixels))]
    projection = np.linalg.lstsq(positions_xy, pixels, rcond=None)[0]
    if np.max(np.abs(positions_xy @ projection - pixels)) > 1e-3:
        raise ValueError('Native MPFB eye charts need the fixed front registration')
    more={key:[] for key in values}
    extra_faces=[]
    eye_stats=[]
    for index,(name,eye,box) in enumerate(zip(('r','l'),eyes,rects)):
        positions=np.asarray(native_spheres[name+'_v'],np.float32)
        triangles=np.asarray(native_spheres[name+'_f'],np.int32)
        if positions.shape!=(72,3) or triangles.shape!=(140,3) or not np.isfinite(positions).all():
            raise ValueError('Unexpected native MPFB eyeball topology')
        normals=core.vertex_normals(positions,triangles)
        lower=positions[:,:2].min(axis=0)
        spans=np.ptp(positions[:,:2],axis=0)
        u=(positions[:,0]-lower[0])/spans[0]
        v=1.-(positions[:,1]-lower[1])/spans[1]
        x0,y0,x1,y1=box
        more['POSITION'].append(positions)
        more['NORMAL'].append(normals)
        more['TEXCOORD_0'].append(np.c_[(x0+3+u*(x1-x0-6))/side,
                                     (y0+3+v*(y1-y0-6))/side])
        extra_faces.append(triangles+len(values['POSITION'])+index*len(positions))
        mask=labels==eye
        yy,xx=np.where(mask)
        cx,cy=xx.mean(),yy.mean()
        # Use the calibrated camera for the eye charts. The iris stays at its
        # reference pixel even when the globe is offset inside the opening.
        u_grid = (np.arange(x0, x1) + .5 - x0 - 3) / (x1 - x0 - 6)
        v_grid = (np.arange(y0, y1) + .5 - y0 - 3) / (y1 - y0 - 6)
        x_grid, y_grid = np.meshgrid(lower[0] + u_grid * spans[0],
                                      lower[1] + (1 - v_grid) * spans[1])
        xx, yy = np.moveaxis(
            np.stack([x_grid, y_grid, np.ones_like(x_grid)], axis=-1) @ projection, -1, 0)
        socket_box=None
        iris_receipt=None
        source_box=[int(np.where(mask)[1].min()),int(np.where(mask)[0].min()),
                    int(np.where(mask)[1].max())+1,int(np.where(mask)[0].max())+1]
        if native_spheres.get('texture_registration')=='visible_native_socket':
            globe_pixels=np.c_[positions[:,:2],np.ones(len(positions))]@projection
            lo=np.floor(globe_pixels.min(0)).astype(int)-2
            hi=np.ceil(globe_pixels.max(0)).astype(int)+2
            dims=hi-lo
            if (dims<=2).any() or (dims>256).any():
                raise ValueError('The eye globe exceeds the calibrated face region')
            # Raster only the globe's small front window. Compare against the
            # existing face, so the iris lands on the part actually visible.
            parent_z=np.linalg.lstsq(np.c_[values['POSITION'][:,2],np.ones(len(pixels))],body['world'][:,2],rcond=None)[0]
            gd=-(positions[:,2]*parent_z[0]+parent_z[1])
            gb,_,gz=core.rasterise(globe_pixels-lo,gd,triangles,int(dims[0]),int(dims[1]))
            _,_,fz=core.rasterise(pixels-lo,-body['world'][:,2],faces,int(dims[0]),int(dims[1]))
            vy,vx=np.where((gb>=0)&(gz<fz-.00002))
            if len(vx)<25:
                raise ValueError('The native eye globe is hidden by the eyelids; keep the previous painted mesh')
            socket_box=np.array([vx.min()+lo[0],vy.min()+lo[1],vx.max()+lo[0]+1,vy.max()+lo[1]+1],dtype=float)
            src=np.array(source_box,dtype=float)
            sxy=((src[2:]+src[:2])*.5)
            dxy=((socket_box[2:]+socket_box[:2])*.5)
            squeeze=(src[2:]-src[:2])/(socket_box[2:]-socket_box[:2])
            xx=(xx-dxy[0])*squeeze[0]+sxy[0]
            yy=(yy-dxy[1])*squeeze[1]+sxy[1]
            if native_spheres.get('iris_center_policy')=='measured_visible_aperture':
                zy,zx=np.where(mask)
                span=np.maximum(src[2:]-src[:2],1.)
                mid=(src[2:]+src[:2])*.5
                central=(abs(zx+.5-mid[0])<span[0]*.30)&(abs(zy+.5-mid[1])<span[1]*.34)
                if central.sum()>=12:
                    ux,uy=zx[central],zy[central]
                    luma=np.mean(reference[uy,ux],axis=1)
                    q20,q65=np.percentile(luma,[20,65])
                    if q65-q20>=8.:
                        w0=np.square(np.maximum(q65-luma,0.))
                        iris=np.average(np.c_[ux+.5,uy+.5],axis=0,weights=w0)
                        base_iris=dxy+(iris-sxy)/squeeze
                        span2=socket_box[2:]-socket_box[:2]
                        aim=np.maximum(socket_box[:2]+span2*[.23,.27],np.minimum(iris,socket_box[2:]-span2*[.23,.27]))
                        delta=np.clip(aim-base_iris,-span2*[.13,.21],span2*[.13,.21])
                        xx-=delta[0]*squeeze[0];yy-=delta[1]*squeeze[1]
                        iris_receipt={'reference_center_px':iris.round(2).tolist(),
                          'planned_visible_center_px':(base_iris+delta).round(2).tolist(),
                          'registration_delta_px':delta.round(2).tolist(),
                          'estimated_center_error_px_before_after':[round(float(np.linalg.norm(k-iris)),2)
                                               for k in (base_iris,base_iris+delta)]}
        # The far part of the globe has no front donor. Extend eye colour from
        # the opening edge and exclude the surrounding lid and face.
        _,near=ndimage.distance_transform_edt(~mask,return_indices=True)
        xi = np.clip(np.floor(xx).astype(int), 0, mask.shape[1] - 1)
        yi = np.clip(np.floor(yy).astype(int), 0, mask.shape[0] - 1)
        outside=~mask[yi,xi]
        yy[outside]=near[0,yi[outside],xi[outside]]+.5
        xx[outside]=near[1,yi[outside],xi[outside]]+.5
        atlas[y0:y1,x0:x1]=np.uint8(np.clip(core.sample(reference,xx.ravel(),yy.ravel())
                                             .reshape(y1-y0,x1-x0,3)+.5,0,255))
        eye_stats.append({'native_side':name,'source_center_px':[round(float(cx),2),round(float(cy),2)],
                          'source_bounds_px':source_box,'visible_globe_bounds_px':socket_box.tolist() if socket_box is not None else None,
                          'iris_registration':iris_receipt})
    # The head's front projection may still contain reference eye pixels on
    # the lid or socket. Replace that footprint with nearby lid colour.
    opening = ndimage.binary_dilation(np.isin(labels, eyes), iterations=2)
    if native_spheres.get('texture_registration')=='visible_native_socket':
        # Remove the displaced donor eye and its dark lash rim without including
        # the brow or touching the other regions of the face/body atlas.
        for eye_id,e in zip(eyes,eye_stats):
            x0,y0,x1,y1=e['source_bounds_px']; bound=e['visible_globe_bounds_px']
            h=max(4,y1-y0)
            if bound is not None and abs((bound[1]+bound[3]-y0-y1)*.5)>3:
                patch=(labels==eye_id)
                up=max(2,round(.42*h)); across=max(2,round(.10*h))
                patch=ndimage.maximum_filter(patch,size=(2*up+1,2*across+1))
                opening|=patch
    lid_source = _mpfb_lid_reference(reference, opening)
    uv_surface = _surface(_prepare(body), side)
    row, col = np.where(uv_surface['covered'])
    points = uv_surface['positions'][row, col]
    projected = points[:, [0, 2]] * [camera['scale'], -camera['scale']] + camera['offset']
    screen = np.floor(projected).astype(int)
    x = np.clip(screen[:, 0], 0, opening.shape[1] - 1)
    y = np.clip(screen[:, 1], 0, opening.shape[0] - 1)
    # Only the eye footprint and uncovered green texels near its rim need paint.
    rim = ndimage.binary_dilation(opening, iterations=6)
    red, green, blue = atlas[row, col].astype(np.int16).T
    unpainted = (green > red + 25) & (green > blue + 25) & (red < 110)
    select = (opening[y, x] | (rim[y, x] & unpainted)) & (points[:, 1] < 0)
    sampled = core.sample(lid_source, projected[select, 0], projected[select, 1])
    atlas[row[select], col[select]] = np.uint8(sampled + .5)
    head_texels = int(select.sum())
    arrays={attr:np.asarray(np.concatenate([values[attr],*more[attr]]),dtype='<f4') for attr in attrs}
    all_faces=np.concatenate([faces,*extra_faces]).ravel()
    idx_type=5123 if arrays['POSITION'].shape[0]<=65535 else 5125
    indices=np.asarray(all_faces,dtype='<u2' if idx_type==5123 else '<u4')
    buffer=bytearray(bin_chunk)
    def replace_accessor(id,array,component,target):
        while len(buffer)%4:
            buffer.append(0)
        view=len(doc['bufferViews'])
        start=len(buffer)
        buffer.extend(array.tobytes())
        doc['bufferViews'].append({'buffer':0,'byteOffset':start,'byteLength':array.nbytes,'target':target})
        acc=doc['accessors'][id]
        acc.pop('byteOffset',None)
        acc.update(bufferView=view,count=len(array),componentType=component)
        if 'min' in acc:
            acc['min']=np.atleast_1d(array.min(axis=0)).tolist()
        if 'max' in acc:
            acc['max']=np.atleast_1d(array.max(axis=0)).tolist()
    for attr,arr in arrays.items():
        replace_accessor(attrs[attr],arr,5126,34962)
    replace_accessor(prim['indices'],indices,idx_type,34963)
    doc.setdefault('extras',{})['cs_mpfb_eye_registration']={
        'mode':native_spheres.get('texture_registration','registered_front_camera'),'eyes':eye_stats}
    return glb_io.repaint(doc,bytes(buffer),{body['material']:{'baseColor':_png(atlas)}}), {
        'native_eye_spheres':2,'eye_vertices_added':144,'eye_triangles_added':280,
        'body_vertices_moved':0,'head_texels_replaced_with_lid_colour':head_texels,
        'iris_projection':native_spheres.get('texture_registration','registered_front_camera'),'eye_sources':eye_stats}


def _mpfb_fill_native_eye_texture(surface, view, verts, tris, rgb, keep, eye_mask, spheres_own_eyes=False):
    """Cover recessed surfaces with lid colour when separate spheres supply the eyes."""
    from scipy import ndimage
    eye_mask = np.asarray(eye_mask) > .5
    source = view['image']
    if eye_mask.shape != source.shape[:2]:
        raise ValueError('The eye mask must be in the front reference frame')
    labels, _ = ndimage.label(eye_mask)
    count = np.bincount(labels.ravel())
    valid = np.flatnonzero(count[1:] >= 8) + 1
    if len(valid) != 2:
        return rgb, keep, {'texels_added': 0, 'eyes_detected': int(len(valid))}
    direction = core.normalise(view['direction'])
    scale = float(view['scale'])
    offset = np.asarray(view['offset'])
    projected = core.view_coords(verts, direction, view.get('up'))
    unpainted = surface['covered'] & ~keep
    row, col = np.where(unpainted)
    points = core.view_coords(surface['positions'][row,col], direction, view.get('up'))
    xy = points[:,:2]*scale + offset
    updated = keep.copy()
    rgb = rgb.copy()
    summaries = []
    if spheres_own_eyes:
        visible_openings = ndimage.binary_dilation(np.isin(labels, valid), iterations=2)
        lid_source = _mpfb_lid_reference(source, visible_openings)
    for eye in valid:
        outline = labels == eye
        ys, xs = np.where(outline)
        width = xs.max() - xs.min() + 1
        # The front image shows only part of a recessed eye. The additional
        # reach is wider horizontally, so it does not spill into eyebrows or cheeks.
        xmargin = max(3, round(width*.64))
        ymargin = max(2, round((ys.max()-ys.min()+1)*.50))
        dy, dx = np.ogrid[-ymargin:ymargin+1,-xmargin:xmargin+1]
        aperture = (dx/xmargin)**2+(dy/ymargin)**2<=1
        opening = ndimage.binary_dilation(outline, structure=aperture)
        lower = np.maximum([xs.min()-xmargin,ys.min()-ymargin],0)
        upper = np.minimum([xs.max()+xmargin+1,ys.max()+ymargin+1],list(source.shape[:2][::-1]))
        matches = np.flatnonzero(np.all((xy>=lower)&(xy<upper),axis=1))
        px = np.floor(xy[matches]).astype(int)
        matches = matches[opening[px[:,1],px[:,0]]]
        box_w,box_h = upper-lower
        supersample = 4
        ids, _, depths = core.rasterise(
            (projected[:,:2]*scale+offset-lower)*supersample,projected[:,2],
            tris,int(box_w*supersample),int(box_h*supersample))
        pixels = ((xy[matches]-lower)*supersample).astype(int)
        z = depths[pixels[:,1],pixels[:,0]]
        gap = points[matches,2]-z
        mask = (ids[pixels[:,1],pixels[:,0]]>=0)&(gap>=-.004)&(gap<=1.8*width/scale)
        selected = matches[mask]
        rr,cc = row[selected],col[selected]
        donor = xy[selected].copy()
        pixel = np.floor(donor).astype(int)
        if spheres_own_eyes:
            rgb[rr,cc] = core.sample(lid_source, donor[:,0], donor[:,1])
        else:
            eye_region = outline[lower[1]:upper[1],lower[0]:upper[0]]
            _, nearest = ndimage.distance_transform_edt(~eye_region,return_indices=True)
            rx, ry = (pixel - lower).T
            wrap = (gap[mask]>.007) & ~eye_region[ry,rx]
            donor[wrap,0] = lower[0]+nearest[1,ry[wrap],rx[wrap]]+.5
            donor[wrap,1] = lower[1]+nearest[0,ry[wrap],rx[wrap]]+.5
            rgb[rr,cc] = core.sample(source,donor[:,0],donor[:,1])
        updated[rr,cc] = True
        summaries.append({'center_px':[round(float(xs.mean()),2),round(float(ys.mean()),2)],
                          'mask_width_px':int(width),'texels_added':int(len(selected))})
    return rgb, updated, {'eyes_detected':2,'eyes':summaries,
                          'texels_added':int(updated.sum()-keep.sum()),
                          'existing_paint_preserved':True,'geometry_changed':False,
                          'recess_donor':'lid' if spheres_own_eyes else 'eye'}


def mpfb_trial_eye_front_projection(surface, view, verts, tris, rgb, keep, windows):
    """At each eye, use the actual supersampled front ray, not a 3x3 minimum
    that treats a closer neighboring eyelid as covering the entire pixel."""
    covered=surface['covered']; coords=core.view_coords(surface['positions'][covered],view['direction'],view.get('up'))
    K=float(view['scale']); off=np.asarray(view['offset'],np.float64)
    xy=coords[:,:2]*K+off
    vs=core.view_coords(verts,view['direction'],view.get('up'))
    source=view['image']; gapfill=np.zeros(len(coords),bool); colours=np.empty((len(coords),3),np.float32)
    for eye in windows:
        ctr=np.asarray(eye['target'],np.float64); box=np.floor(ctr-[19,13]).astype(int)
        end=np.ceil(ctr+[19,13]).astype(int); size=end-box
        N=8
        ids,_,D=core.rasterise((vs[:,:2]*K+off-box)*N,vs[:,2],tris,int(size[0]*N),int(size[1]*N))
        ring=np.linalg.norm((xy-ctr)/[18.,10.8],axis=1)<1.
        c=np.flatnonzero(ring)
        p=((xy[c]-box)*N).astype(int)
        distance=np.abs(coords[c,2]-D[p[:,1],p[:,0]])
        hit=ids[p[:,1],p[:,0]]>=0
        ok=hit&(distance<=.0026)
        if eye.get('flatter_socket',False):
            # A very small eye-only under-lid paint margin prevents green
            # from showing just around the shallow cap when the model turns.
            # Restrict it by depth and the eye opening; never broaden skin coverage.
            inner=np.linalg.norm((xy[c]-ctr)/[15.2,6.5],axis=1)<1
            behind=coords[c,2]-D[p[:,1],p[:,0]]
            cap_depth=-coords[c,2]
            margin=hit&inner&(cap_depth>=.137)&(cap_depth<=.147)&(behind>=0)&(behind<=.008)
            ok|=margin
        c=c[ok]
        gapfill[c]=True; colours[c]=core.sample(source,xy[c,0],xy[c,1])
    full=keep.copy();full[covered]|=gapfill
    added=int(full.sum()-keep.sum())
    allrgb=rgb.copy(); a=allrgb[covered]; a[gapfill]=colours[gapfill]; allrgb[covered]=a
    return allrgb,full,added


def mpfb_front_voxel_colours(surface, view, verts, tris, rgb, keep, pitch_mm):
    """Raster visibility and sparse V99 colour sampling, baked back to original MPFB UVs."""
    from . import front_voxel_core_v99 as voxel
    pitch=float(pitch_mm)*.001
    if not .00020 <= pitch <= .00120:
        raise ValueError('Unsafe voxel sample spacing')
    if tuple(view['direction']) != (0.,1.,0.):
        # The current fixed MPFB front must look from glTF +Z.
        if not np.allclose(np.asarray(view['direction']),[0,1,0]):
            raise ValueError('MPFB voxel colour trial needs fixed front only')
    image=np.asarray(view['image'],np.float32)/255.0
    H,W=image.shape[:2]
    scale=float(view['scale']); off=np.asarray(view['offset'],np.float64)
    # Keep the exact camera, convert Blender Z-up surface samples to the
    # Y-up coordinates expected by the legacy V99 visibility/color sampler.
    P=verts[:,[0,2,1]]*[1.,1.,-1.]
    pos=surface['positions'][keep][:,[0,2,1]]*[1.,1.,-1.]
    direction=np.asarray(voxel.FRONT['+Z'],np.float64)
    coords=voxel.view_coords(P,direction,up=voxel.UP)
    ids,_,z=voxel.rasterise((coords[:,:2]*scale+off)*2,coords[:,2],tris,W*2,H*2)
    confidence=(ids>=0).astype(np.float32)
    V={'image':image,'depth':z,'direction':direction,'scale':scale,'offset':off,
       'raster_scale':np.array([2.,2.]),'weights':confidence,'claim':confidence,'facing':confidence}
    integer=np.floor(pos/pitch).astype(np.int32)
    indices,inverse=np.unique(integer,axis=0,return_inverse=True)
    inverse=np.asarray(inverse).reshape(-1)
    colours=np.empty((len(indices),3),np.float32)
    visible=np.zeros(len(indices),bool)
    for a in range(0,len(indices),240000):
        stop=min(a+240000,len(indices)); centers=(indices[a:stop]+.5)*pitch
        _,colors,_,_,ok,_=voxel.view_samples(centers,V,tolerance=max(.0015,3*pitch),sample_all=True,full=True)
        colours[a:stop]=colors;visible[a:stop]=ok
    accepted=visible[inverse];paint=rgb[keep].copy()
    paint[accepted]=colours[inverse[accepted]]*255.
    out=rgb.copy();out[keep]=paint
    return out,{'unique_surface_voxels':int(len(indices)),'accepted_texels':int(accepted.sum()),
                'painted_texels':int(len(accepted)),'pitch_mm':float(pitch_mm),
                'color_sampler':'CharacterStudioFrontVoxelPaintV99.view_samples',
                'fallback':'existing front projection, where voxel visibility did not pass'}


def _mpfb_volume_join_repair(out, surf, locked, owners, eye_pending):
    # Fill UV holes only with samples from the same local surface. UV-island
    # continuity is preferred; world positions and normals handle wider holes.
    from scipy import ndimage
    from scipy.spatial import cKDTree
    covered = surf['covered']
    holes = covered & (owners == 0)
    original_donors = covered & ~holes
    island, _ = ndimage.label(covered)
    out_rgb = out.copy()
    if holes.any():
        dist, n = ndimage.distance_transform_edt(~original_donors, return_indices=True)
        near = holes & (dist <= 36) & (island == island[n[0], n[1]])
        # Reject a nearby UV sample if the selected triangles actually fold
        # away across a gap or jump onto another part of a finger or eyelid.
        y, x = np.where(near)
        ny, nx = n[0,y,x], n[1,y,x]
        pp, nn = surf['positions'], surf['normals']
        agrees = (np.linalg.norm(pp[y,x] - pp[ny,nx], axis=1) < .018)
        agrees &= (nn[y,x]*nn[ny,nx]).sum(axis=1) > .25
        y, x, ny, nx = y[agrees], x[agrees], ny[agrees], nx[agrees]
        out_rgb[y,x] = out[ny,nx]
        filled = np.zeros_like(holes); filled[y,x] = True
        del n, dist
        remaining = holes & ~filled
        # Add all immediate hole-border samples to the thinned candidate set.
        edges = ndimage.binary_dilation(holes, iterations=2) & original_donors
        keep = np.zeros_like(holes); keep[::3,::3] = True
        sy, sx = np.where(original_donors & (keep | edges))
        ry, rx = np.where(remaining)
        if len(ry):
            seed = np.column_stack((pp[sy,sx], nn[sy,sx] * .008))
            tree = cKDTree(seed)
            for s in range(0, len(ry), 32768):
                yy,xx = ry[s:s+32768],rx[s:s+32768]
                query = np.column_stack((pp[yy,xx],nn[yy,xx] * .008))
                dd,idx = tree.query(query,k=min(8,len(seed)))
                # Eye holes prefer same local chart when one is present;
                # lips, ankle and finger clusters stay in their local region.
                cy,cx=sy[idx],sx[idx]
                anchor=out[cy[:,0],cx[:,0]].astype(np.float32)
                rgb=out[cy,cx].astype(np.float32)
                delta=np.linalg.norm(rgb-anchor[:,None,:],axis=2)
                weights=np.exp(-delta/22)/(dd+.001)**2
                lock_eye=eye_pending[yy,xx]
                like_chart=island[cy,cx]==island[yy,xx,None]
                weights[lock_eye] *= np.where(like_chart[lock_eye],1.,.02)
                weights/=weights.sum(1,keepdims=True)
                out_rgb[yy,xx]=np.rint((rgb*weights[...,None]).sum(1)).astype(np.uint8)
            filled[ry,rx]=True
        owners[filled]=7
    else:
        filled=np.zeros_like(holes)
    # Feather new material along source join bands, never touch the approved
    # front texels. Hair, shadow and fabric use separate local filters.
    bnd=np.zeros_like(covered)
    for axis in (0,1):
        other=np.roll(owners,1,axis)
        edge=(owners!=other)&(owners!=0)&(other!=0)&covered&np.roll(covered,1,axis)
        bnd|=edge|np.roll(edge,-1,axis)
    distance=ndimage.distance_transform_edt(~bnd)
    region=covered & ~locked & (distance<48)
    rgb=out_rgb.astype(np.float32)
    head=surf['positions'][...,2]>1.52
    # Treat dark head color separately from exposed skin. Elsewhere use local
    # value/chroma to avoid averaging the opaque taupe outfit into adjacent skin.
    label=np.where(head & (rgb[...,0]<153),2, np.where(~head & (rgb[...,0]-rgb[...,1]<33) & (rgb[...,0]<194),1,0))
    for cls in (0,1,2):
        take=region & (label==cls)
        if not take.any():
            continue
        seed=covered & (label==cls)
        weights=ndimage.gaussian_filter(seed.astype(np.float32),8.)
        weight=weights[take]
        blend=np.minimum(.62,np.maximum(0.,(1.-distance[take]/48.)*.72))
        blend*=np.clip((weight-.18)/.30,0.,1.)
        for k in range(3):
            blurred=ndimage.gaussian_filter(np.where(seed,rgb[...,k],0.),8.)[take]/np.maximum(weight,1e-6)
            delta=np.clip(blurred-rgb[...,k][take],-39,39)
            out_rgb[...,k][take]=np.clip(np.rint(rgb[...,k][take]+blend*delta),0,255).astype(np.uint8)
    return out_rgb, int(filled.sum()), int(region.sum())


def _mpfb_harmonize_donor_tone(out, surf, locked, owners):
    # Match diffuse color in exposed skin; do not average facial features
    # into unrelated areas or use fabric samples as skin matches.
    from scipy import ndimage
    xyz=surf['positions']
    X,Y,Z=xyz[...,0],xyz[...,1],xyz[...,2]
    covered=surf['covered']
    ar=out.astype(np.float32)
    r,g,b=ar[...,0],ar[...,1],ar[...,2]
    arms=(abs(X)>.235)&(Z>1.24)&(Z<1.52)
    legs=(Z<.64)&(Z>-.03)
    neck=(Z>=1.43)&(Z<1.52)&(abs(X)<.09)
    # Facial midline and eyes are intentionally excluded. Limit the cleanup
    # to cheeks below the temple and in front of the outer ear.
    cheek=(Z>=1.52)&(Z<1.675)&(abs(X)>.045)&(abs(X)<.103)&(Y<.015)
    flank=(Z>.94)&(Z<1.18)&(abs(X)<.17)
    warm=(r>172)&(r-g<52)&(r-b<83)&(r-b>16)&(g>b+6)
    clean=warm&(r>184)&(g>129)
    tissue=covered & ((arms|legs|neck) | (cheek & (warm|((Z<1.638)&(r>139)))) | (flank&warm))
    targets=tissue&~locked
    corrected=0
    # Local coarse tone from same-part, clean skin; adopt it fully only
    # where a clearly wrong dark/cloth donor landed on an exposed arm.
    for region in (arms,legs,neck,cheek,flank):
        use=targets&region
        seeds=covered&region&clean
        if not use.any() or not seeds.any():
            continue
        # Use consistent left/right estimates with samples pooled in a
        # spatial height band. Restrict by arm position to retain hand tones.
        coord=abs(X) if region is arms else Z
        ss=coord[seeds]
        values=ar[seeds]
        quality=locked[seeds]
        cc=coord[use]
        levels=np.arange(float(cc.min())-.018,float(cc.max())+.036,.028)
        colors=[]
        for level in levels:
            near=abs(ss-level)<.043
            if near.sum()<50:
                near=np.ones_like(near)
            locked_seed=near&quality
            if locked_seed.sum()>450:
                near=locked_seed
            colors.append(np.median(values[near],axis=0))
        colors=np.asarray(colors)
        med=np.column_stack([np.interp(cc,levels,colors[:,i]) for i in range(3)]).astype(np.float32)
        rgb=ar[use]
        luma=np.array([.2126,.7152,.0722],np.float32)
        lum=rgb @ luma
        ml=med @ luma
        residual=np.clip(lum-ml,-14,14)*.48
        chroma=rgb-lum[:,None]
        baseline=med+residual[:,None]+np.clip(chroma-(med-ml[:,None]),-13,13)*.24
        mix=np.full(len(rgb),.54 if region is arms or region is cheek else .40,np.float32)
        if region is arms or region is neck:
            mix[~warm[use]]=.91
        out[use]=np.clip(np.rint(rgb*(1.-mix[:,None])+baseline*mix[:,None]),0,255).astype(np.uint8)
        corrected+=int(use.sum())
    # Cross-fade from the exact front boundary into the corrected surface
    # only where the neighbouring atlas sample is the same UV chart and
    # both samples are plausible skin. Leave ears, lips, pupils and hair
    # ownership to independently classified donors.
    near=locked&clean&tissue
    if near.any():
        d,ii=ndimage.distance_transform_edt(~near,return_indices=True)
        ids,_=ndimage.label(covered)
        j=targets&(d<38)&(ids==ids[ii[0],ii[1]])
        yy,xx=np.where(j)
        iy,ix=ii[0,yy,xx],ii[1,yy,xx]
        near_pos=np.linalg.norm(xyz[yy,xx]-xyz[iy,ix],axis=1)<.025
        yy,xx,iy,ix=yy[near_pos],xx[near_pos],iy[near_pos],ix[near_pos]
        alpha=((1.-d[yy,xx]/38.)**1.4*.82)[:,None]
        old=out[yy,xx].astype(np.float32)
        ref=out[iy,ix].astype(np.float32)
        out[yy,xx]=np.clip(np.rint(old+alpha*np.clip(ref-old,-44,44)),0,255).astype(np.uint8)
    return corrected


def _mpfb_measured_join_patches(out, surf, recipes):
    # Measured orthographic ROIs are mapped back to the actual UV surface.
    yy,xx=np.where(surf['covered'])
    xyz=surf['positions'][yy,xx]; nr=surf['normals'][yy,xx]
    col=out[yy,xx].astype(np.float32); source=col.copy()
    changed=np.zeros(len(yy),bool)
    for cfg in recipes:
        d=np.asarray(cfg['direction'],np.float32)
        xy=core.view_coords(xyz-[0.,0.,cfg['target_y']],d)[:,:2]*cfg['scale']+768.
        facing=-(nr@d); front=-nr[:,1]
        low,high=cfg['height']
        sign=cfg['x_sign']
        eligible=(facing>.19)&(front<cfg['front_max'])&(xyz[:,0]*sign>cfg['x_min'])&(xyz[:,2]>low)&(xyz[:,2]<high)
        ellipse=lambda r:np.linalg.norm((xy-np.asarray(r[:2]))/np.asarray(r[2:]),axis=1)
        rad=ellipse(cfg['target'])
        seeds=np.zeros(len(yy),bool)
        for r in cfg['sources']:
            seeds|=ellipse(r)<1.
        seeds&=(facing>.27)&(xyz[:,0]*sign>0)&(source[:,0]>151)&(source[:,1]>109)&(source[:,0]>source[:,2]+10)
        hit=eligible&(rad<1.)
        if seeds.sum()<50 or not hit.any():
            continue
        base=np.median(source[seeds],axis=0)*cfg['tone']
        old=col[hit]
        new=base+np.clip(old-base,-18,18)*cfg['detail']
        q=np.clip((1.-rad[hit])/.47,0,1)
        a=q*q*(3.-2.*q)*cfg['strength']*np.clip((cfg['front_max']-front[hit])/.12,0,1)
        col[hit]=(1.-a[:,None])*old+a[:,None]*new
        changed[np.flatnonzero(hit)[a>.005]]=True
    out[yy[changed],xx[changed]]=np.clip(np.rint(col[changed]),0,255).astype(np.uint8)
    mask=np.zeros_like(surf['covered'])
    mask[yy[changed],xx[changed]]=True
    return mask


def _mpfb_local_diffuse_cleanup(out, surf, locked):
    from scipy import ndimage
    X,Y,Z=np.moveaxis(surf['positions'],-1,0)
    _,ny,nz=np.moveaxis(surf['normals'],-1,0)
    cover=surf['covered']
    rgb=out.astype(np.float32)
    r,g,b=np.moveaxis(rgb,-1,0)
    skin=(r>133)&(r-g<65)&(r-b>14)&(g>b+5)
    good=cover&skin&(r>172)&(g>122)&(r-g<58)
    down=np.clip((-nz-.18)/.52,0.,1.)
    low_front=np.clip((.64+ny)/.29,0.,1.)
    # The underside of the jaw should carry a soft natural shadow, not a
    # second hard shadow baked in from the original side picture.
    chin=np.clip((Z-1.485)/.025,0.,1.)*np.clip((1.56-Z)/.022,0.,1.)
    chin*=down*low_front*np.clip((.11-abs(X))/.055,0.,1.)*np.clip((.045-Y)/.06,0.,1.)
    chin*=cover
    neighbor=good&(Z>1.505)&(Z<1.59)&(abs(X)<.092)&(nz>-.55)&(Y<.027)
    n=np.count_nonzero(neighbor)
    if n>200:
        anchor=np.median(rgb[neighbor],axis=0)*.91
        select=chin>.02
        old=rgb[select]
        target=anchor+np.clip(old-anchor,-17,17)*.24
        a=chin[select,None]*.96
        rgb[select]=(1-a)*old+a*target
    else:
        select=np.zeros_like(cover)
    # Remove residual sharp lighting changes on uncovered donor surfaces
    # around the neck, arm and lower body; avoid modifying actual outfit edges.
    legs=(Z>.015)&(Z<.72)
    waist=(Z>1.01)&(Z<1.17)&(abs(X)<.17)
    arm=(Z>1.25)&(Z<1.54)&(abs(X)>.265)
    neck=(Z>1.39)&(Z<1.516)&(abs(X)<.112)
    use=cover&~locked&skin&(legs|waist|arm|neck)
    processed=np.zeros_like(cover)
    for zone in (legs,waist,arm,neck):
        take=zone&use
        src=zone&good
        if not take.any() or not src.any():
            continue
        sigma=23. if zone is legs or zone is waist else 17.
        filtered=ndimage.gaussian_filter(src.astype(np.float32),sigma)
        wt=filtered[take]
        blend=np.clip((wt-.15)/.45,0.,1.)*(.65 if zone is neck else .60)
        for j in range(3):
            fc=ndimage.gaussian_filter(np.where(src,rgb[...,j],0.),sigma)[take]/np.maximum(wt,1e-6)
            org=rgb[...,j][take]
            rgb[...,j][take]=org+np.clip(fc-org,-28,28)*blend
        processed|=take
    repair=select|processed
    out[repair]=np.clip(np.rint(rgb[repair]),0,255).astype(np.uint8)
    return select


def _mpfb_register_profile_head(view, verts, tris):
    """Align the side donor's profile edges in the fixed body camera."""
    from scipy import ndimage

    photo = view['image']
    foreground = core.panel_mask(photo)
    left, top, right, bottom = core.bbox(foreground)
    height = bottom - top
    end = min(photo.shape[0], int(round(top + .205 * height)))
    begin = max(0, top - 3)
    coords = core.view_coords(verts, view['direction'], view.get('up'))
    screen = coords[:, :2] * view['scale'] + view['offset']
    mesh = core.rasterise(screen - [0, begin], coords[:, 2], tris, photo.shape[1], end - begin)[0] >= 0
    ref = foreground[begin:end]
    rows = np.arange(begin, end)
    a, b = mesh.argmax(axis=1), mesh.shape[1] - 1 - mesh[:, ::-1].argmax(axis=1)
    u, w = ref.argmax(axis=1), ref.shape[1] - 1 - ref[:, ::-1].argmax(axis=1)
    valid = (b - a > .025 * height) & (w - u > .025 * height)
    valid &= rows < top + .168 * height
    if np.count_nonzero(valid) < .075 * height:
        return
    limit = .012 * height
    delta = np.column_stack([u - a, w - b]).astype(np.float64)
    if np.percentile(np.abs(delta[valid]), 90) > limit:
        return
    for k in range(2):
        delta[:, k] = np.interp(rows, rows[valid], delta[valid, k])
    shift = ndimage.gaussian_filter1d(delta, max(1., height * .0018), axis=0)
    taper = 1. - core.smoothstep(rows, top + .145 * height, top + .202 * height)
    shift *= taper[:, None]
    before = np.abs(delta[valid]).mean()
    after = np.abs((delta - shift)[valid]).mean()
    if after >= before * .8:
        return
    y, x = np.mgrid[begin:end, :photo.shape[1]]
    across = np.clip((x - a[:, None]) / np.maximum(1, b - a)[:, None], 0., 1.)
    donor = x + (1. - across) * shift[:, :1] + across * shift[:, 1:]
    view['image'] = photo.copy()
    view['image'][begin:end] = core.sample(photo, donor + .5, y + .5)
    view['mask'] = view['mask'].copy()
    ix = np.rint(donor).astype(int).clip(0, photo.shape[1]-1)
    view['mask'][begin:end] = view['mask'][y, ix]
    view['profile_edge_error_px'] = [round(float(before), 2), round(float(after), 2)]


def _mpfb_shadow_curve(rgb, strength=1.):
    """Shadow-only tonal curve calibrated against the approved Photos example."""
    luma=np.einsum('...j,j->...',rgb,np.array([.2126,.7152,.0722],np.float32))
    # Median luminance lift from matched before/after pixels; lift vanishes
    # at both the black point and the midtone. Equal RGB deltas preserve
    # channel differences and do not impose the example's skin color.
    lift=np.interp(luma,[0,5,15,25,35,45,55,65,75,85,95,105,115,125,133,255],
                        [0,2,8,13,18,22,23.5,23.9,23,21,18,14,8,1,0,0]).astype(np.float32)
    return np.minimum(lift*strength,255.-np.max(rgb,axis=-1))


def _mpfb_reference_shadow(image, mask):
    """Photos-style shadow lift within the figure; never lift background."""
    delta=_mpfb_shadow_curve(image)*mask
    return np.clip(image+delta[...,None],0,255),int(np.count_nonzero(delta>=.5))


def _mpfb_profile_uv_join(out, surf, editable, side_direct, ear, bad, strength, raw_seed, center):
    """Repair the atlas through near, aligned mesh samples, not packed pixel adjacency."""
    from scipy.spatial import cKDTree
    pp, nn = surf['positions'], surf['normals']
    changed = 0
    for side in (-1, 1):
        for in_ear in (False, True):
            region = (((pp[...,0]-center) * side) > 0) & (ear == in_ear)
            # Fallback uses only direct accepted side samples, and cannot
            # borrow from the cheek to paint the ear, or across the fold.
            seed = region & side_direct & ~bad & raw_seed
            sy,sx = np.where(seed)
            my,mx = np.where(region & editable)
            if len(sy)<12 or not len(my):
                continue
            source = out[sy,sx].astype(np.float32)
            tree = cKDTree(np.column_stack((pp[sy,sx],nn[sy,sx]*.005)))
            for j in range(0,len(my),24576):
                y,x = my[j:j+24576],mx[j:j+24576]
                d,ix = tree.query(np.column_stack((pp[y,x],nn[y,x]*.005)),k=12)
                normal = np.einsum('ij,ikj->ik',nn[y,x],nn[sy[ix],sx[ix]])
                close = (d < (.006 if in_ear else .009)) & (normal > (.70 if in_ear else .76))
                w = np.where(close,np.maximum(normal,0.)**4/(d+.0005)**2,0.)
                n = w.sum(axis=1)
                use = n>0
                if not use.any():
                    continue
                rgb = (source[ix[use]]*w[use,:,None]).sum(axis=1)/n[use,None]
                y,x=y[use],x[use]
                a=np.clip(strength[y,x],0,1)
                old=out[y,x].astype(np.float32)
                out[y,x]=np.rint(old+(rgb-old)*a[:,None]).clip(0,255).astype(np.uint8)
                changed+=int(len(y))
    return changed


def _mpfb_overlap_rgb(old, new, oq, nq, rear, pos):
    """Feather registered donors only. Inputs are sRGB in [0,1]."""
    def ramp(x, lo, hi):
        t = np.clip((x-lo)/(hi-lo), 0., 1.)
        return t*t*(3.-2.*t)

    # Match the admission cutoffs so a newly eligible donor starts at zero.
    authority = (1.-ramp(oq, .26, .77))*ramp(nq, .24, .83)
    rear_weight = rear*ramp(nq, .35, .55)
    z = pos[:, 2]
    waist = ramp(z, .735, .775)*(1.-ramp(z, .975, 1.015))
    chest = ramp(z, 1.16, 1.20)*(1.-ramp(z, 1.41, 1.45))
    chest *= 1.-ramp(np.abs(pos[:, 0]), .20, .24)
    gap = np.abs(old-new).mean(axis=1)
    guard = np.maximum(waist, chest)*ramp(gap, .09, .19)
    # Keep some protection against fabric spill even for rear-facing samples.
    alpha = authority*(.68+.19*rear_weight)*(1.-.63*guard)
    def linear(c):
        return np.where(c <= .04045, c/12.92, ((c+.055)/1.055)**2.4)
    base = linear(old)
    mixed = base+(linear(new)-base)*alpha[:, None]
    rgb = np.where(mixed <= .0031308, 12.92*mixed,
                   1.055*np.maximum(mixed, 0.)**(1./2.4)-.055)
    return np.where(alpha[:, None] > 0, rgb, old), alpha


def _mpfb_register_side_torso(view, verts, tris):
    """Bounded local registration, validated on held-out contour blocks."""
    from scipy import ndimage
    photo=view['image']; fg=view['mask']
    _,top,_,bottom=core.bbox(fg); h=bottom-top
    if h<100:
        return
    start=max(0,int(top+.15*h)); stop=min(photo.shape[0],int(top+.39*h))
    coords=core.view_coords(verts,view['direction'],view.get('up'))
    screen=coords[:,:2]*view['scale']+view['offset']-[0,start]
    mesh=core.rasterise(screen,coords[:,2],tris,photo.shape[1],stop-start)[0]>=0
    ref=fg[start:stop]
    def spans(m):
        a=m.argmax(axis=1); b=m.shape[1]-1-m[:,::-1].argmax(axis=1)
        gaps=(m[:,1:]!=m[:,:-1]).sum(1)
        return a,b,(gaps==2)&(b-a>.022*h)
    a,b,ok1=spans(mesh);u,v,ok2=spans(ref)
    delta=np.column_stack([u-a,v-b]).astype(np.float32)
    valid=ok1&ok2&(np.max(np.abs(delta),axis=1)<.022*h)&(np.ptp(delta,axis=1)<.017*h)
    iy=np.arange(len(delta)); block=max(6,round(h*.01))
    held=(iy//block)%3==1
    train=valid&~held
    check=valid&held
    if train.sum()<40 or check.sum()<18:
        return
    shift=np.interp(iy,iy[train],np.median(delta[train],axis=1))
    factor=np.interp(iy,iy[train],np.clip((v[train]-u[train])/np.maximum(1,b[train]-a[train]) - 1.,-.05,.05))
    factor=ndimage.gaussian_filter1d(factor,max(2.,h*.005))
    shift=ndimage.gaussian_filter1d(shift,max(2.,h*.005))
    dist=ndimage.distance_transform_edt(~valid)
    weight=np.clip(1.-dist/max(4.,.014*h),0.,1.)
    fade=np.minimum(np.clip(iy/(.016*h),0,1),np.clip((len(iy)-1-iy)/(.022*h),0,1))
    shift=np.clip(shift,-.010*h,.010*h)*weight*fade
    factor*=weight*fade
    mid=.5*(a+b)
    modeled=shift[:,None]+factor[:,None]*(np.column_stack([a,b])-mid[:,None])
    orig=np.abs(delta[check]); residual=np.abs(delta[check]-modeled[check])
    if residual.mean() > orig.mean()*.88 or np.any(np.percentile(residual,90,axis=0)>np.percentile(orig,90,axis=0)+.1):
        return
    y,x=np.mgrid[start:stop,:photo.shape[1]]
    xin=x+shift[:,None]+factor[:,None]*np.clip(x-mid[:,None],-.5*(b-a)[:,None],.5*(b-a)[:,None])
    view['image']=photo.copy()
    view['image'][start:stop]=core.sample(photo,xin+.5,y+.5)
    view['mask']=fg.copy()
    view['mask'][start:stop]=fg[y,np.rint(xin).astype(int).clip(0,photo.shape[1]-1)]
    view['torso_registration']={'eligible_rows':int(valid.sum()),'heldout_rows':int(check.sum()),
        'edge_mae_px':[round(float(orig.mean()),2),round(float(residual.mean()),2)],
        'edge_p90_px':[np.round(np.percentile(orig,90,axis=0),2).tolist(),np.round(np.percentile(residual,90,axis=0),2).tolist()],
        'max_shift_px':round(float(np.abs(modeled).max()),2),'max_width_change_pct':round(float(np.abs(factor).max())*100.,2)}


def _mpfb_warm_skin_rgb(rgb):
    r, g, b = np.moveaxis(rgb, -1, 0)
    return ((r-b)>.083)&((r-g)>.025)&((g-b)>.014)&((r-g)<.32)&(g>.20)


def _mpfb_skin_only_guard(out, base, surf, expected, suspect, owned, donors, height):
    """Fallback only on anatomy-supported exposed skin, with same-surface evidence."""
    from scipy import ndimage
    from scipy.spatial import cKDTree
    p,n=surf['positions'],surf['normals']
    valid=surf['covered']
    local_warm=_mpfb_warm_skin_rgb(out.astype(np.float32)/255.)
    # Exclude the matching source mask boundary and the projected strap boundary.
    confident=ndimage.binary_erosion(local_warm & valid,iterations=3)
    seed=confident & expected & ~suspect & (owned!=0)
    unresolved=expected & ~local_warm & ((out.max(-1)-out.min(-1))<29)
    unresolved|=suspect & ~local_warm
    flags=np.zeros(valid.shape,np.uint8)
    changes=suspect & local_warm & (donors>=1)&(donors<=3)
    flags[changes]=donors[changes]
    targets=np.flatnonzero(unresolved)
    if not len(targets) or seed.sum()<64:
        restore=suspect & ~local_warm
        out[restore]=base[restore]
        return flags,0,int(restore.sum())
    anchors=np.flatnonzero(seed)[::3]
    ps=p.reshape(-1,3); ns=n.reshape(-1,3); color=out.reshape(-1,3)
    tree=cKDTree(ps[anchors])
    accepted=0
    for a in range(0,len(targets),20000):
        take=targets[a:a+20000]
        ds,ix=tree.query(ps[take],k=16,distance_upper_bound=.033*height)
        ids=anchors[np.minimum(ix,len(anchors)-1)]
        delta=ps[ids]-ps[take,None,:]
        aligned=np.einsum('nki,ni->nk',ns[ids],ns[take])
        displaced=np.abs(np.einsum('nki,ni->nk',delta,ns[take]))
        allowed=np.isfinite(ds)&(aligned>.36)&(displaced<.011*height)
        weights=np.where(allowed, np.maximum(aligned,0)**2/np.maximum(ds,.002*height)**2, 0.)
        enough=allowed.sum(1)>=5
        weights/=np.maximum(weights.sum(1,keepdims=True),1e-9)
        rgb=color[ids].astype(np.float32)
        solution=np.einsum('nk,nki->ni',weights,rgb)
        scatter=np.einsum('nk,nk->n',weights,np.max(np.abs(rgb-solution[:,None]),axis=-1))
        enough&=(scatter<34)&_mpfb_warm_skin_rgb(solution/255.)
        good=take[enough]
        color[good]=np.rint(solution[enough]).clip(0,255).astype(np.uint8)
        flags.ravel()[good]=7
        accepted+=len(good)
    restore=suspect & ~local_warm & (flags==0)
    out[restore]=base[restore]
    return flags,int(accepted),int(restore.sum())


def _mpfb_lateral_cloth_uv(out, surf, owners, locked, blocked):
    """Same-chart fabric repair for occlusion artifacts, preserving material edges."""
    from scipy import ndimage
    p,n=surf['positions'],surf['normals']
    valid=surf['covered']
    zs=p[...,2][valid]
    xs=p[...,0][valid]
    h=float(np.ptp(zs)); mid=.5*(float(xs.min())+float(xs.max()))
    z=(p[...,2]-float(zs.min()))/h
    x=np.abs(p[...,0]-mid)/h
    cool=(np.ptp(out,axis=-1)<29)&~_mpfb_warm_skin_rgb(out.astype(np.float32)/255.)
    lo=out.min(-1); hi=out.max(-1)
    # Scope to the lateral garment band; no skin, shoulder strap or front texel.
    lateral=valid & (z>.701)&(z<.765)&(x>.048)&(x<.099)&(np.abs(n[...,0])>.54)&(n[...,2]>-.60)
    # In this band the actual output has a contiguous cloth region. Do not
    # synthesize a region where the same mesh is wearing a differently cut top.
    fabric=ndimage.binary_opening(cool & valid,iterations=3)
    seeds=fabric & (lo>64)&(hi<170) & (owners!=0)&(owners!=7) & ~blocked
    occluded=ndimage.binary_dilation(blocked|(owners==7),iterations=14)
    admit=lateral & ~locked & (owners!=0) & cool & (occluded|((lo<58)|(hi>162)))
    # A connected target must be within the actual cloth island, not just near
    # another UV island in the atlas or adjacent to the hem/armhole.
    admit &= ndimage.distance_transform_edt(fabric) >= 4
    labels,count=ndimage.label(valid)
    changed=np.zeros_like(valid)
    for idx in np.unique(labels[admit]):
        if idx==0:continue
        rr,cc=np.where(admit & (labels==idx))
        if not len(rr):continue
        crop=(slice(max(0,rr.min()-110),min(out.shape[0],rr.max()+111)),
              slice(max(0,cc.min()-110),min(out.shape[1],cc.max()+111)))
        region=labels[crop]==idx
        same=seeds[crop]&region
        if np.count_nonzero(same)<48:continue
        tile=out[crop]
        mask=admit[crop]&region
        mass=ndimage.gaussian_filter(same.astype(np.float32),25.)
        d0=ndimage.distance_transform_edt(~same)
        selectable=mask&(mass>.13)&(d0<75.)
        if not selectable.any():continue
        dst=np.stack([ndimage.gaussian_filter(np.where(same,tile[...,j],0).astype(np.float32),25.)[selectable]/mass[selectable]
                      for j in range(3)],axis=-1)
        cur=tile[selectable].astype(np.float32)
        error=np.abs(dst-cur).max(axis=1)
        amount=(.76*np.clip((error-10.)/25.,0,1)*np.clip(mass[selectable]/.34,0,1)
                *np.clip(1.-d0[selectable]/105.,0.,1.))
        changed[crop][selectable]=amount>.08
        tile[selectable]=np.rint(cur+amount[:,None]*np.clip(dst-cur,-72,72)).clip(0,255).astype(np.uint8)
    return changed


def _mpfb_rebuild_covered_cloth(out, surf, locked, owners, blocked):
    """Recover a simple fabric's underarm albedo using both trusted camera interiors."""
    from scipy import ndimage
    p,n=surf['positions'],surf['normals']; valid=surf['covered']
    z0=float(p[...,2][valid].min()); h=float(np.ptp(p[...,2][valid]))
    mid=.5*(float(p[...,0][valid].min())+float(p[...,0][valid].max()))
    x=(p[...,0]-mid)/h; z=(p[...,2]-z0)/h; yaw=n[...,1]
    rgb=out.astype(np.float32)
    mono=(np.ptp(out,axis=-1)<26)&~_mpfb_warm_skin_rgb(rgb/255.)
    apply=valid&~locked&mono&(np.abs(n[...,0])>.55)&(n[...,2]>-.54)
    apply&=(z>.698)&(z<.772)&(np.abs(x)>.045)&(np.abs(x)<.102)
    known=valid&mono&(np.abs(x)<.076)&(np.abs(x)>.012)&(z>.688)&(z<.784)
    trusted_front=known&(owners==6)&(yaw<-.62)&(out.min(-1)>60)&(out.max(-1)<182)
    trusted_back=known&(owners==3)&(yaw>.65)&(out.min(-1)>43)&(out.max(-1)<170)
    # Do not cross the nearest cohesive fabric boundary.
    support=ndimage.distance_transform_edt(ndimage.binary_closing(mono&valid,iterations=2))
    apply&=support>4
    changed=np.zeros_like(valid)
    for sign in (-1,1):
        for start in np.arange(.698,.772,.008):
            take=apply&(x*sign>0)&(z>=start)&(z<start+.008)
            if not take.any():continue
            neighbors=(x*sign>0)&(np.abs(z-(start+.004))<.016)
            f=trusted_front&neighbors; b=trusted_back&neighbors
            if min(f.sum(),b.sum())<80:continue
            front=rgb[f]; back=rgb[b]
            uf=np.median(front,axis=0); ub=np.median(back,axis=0)
            if max(np.median(np.abs(front-uf)),np.median(np.abs(back-ub)))>16:continue
            front_y=np.median(p[...,1][f]);back_y=np.median(p[...,1][b])
            if back_y-front_y<.025*h:continue
            blend=np.clip((p[...,1][take]-front_y)/(back_y-front_y),0,1)
            solution=uf[None]*(1-blend[:,None])+ub[None]*blend[:,None]
            old=rgb[take]
            # Only correct colors unsupported by both otherwise valid bands.
            gap=np.max(np.abs(solution-old),axis=-1)
            suspect=np.clip((gap-12.)/32.,0,1)
            importance=np.clip((np.abs(n[...,0][take])-.53)/.30,0,1)
            boundary=np.clip((support[take]-4)/15.,0,1)
            zfade=np.clip((z[take]-.698)/.013,0,1)*np.clip((.772-z[take])/.014,0,1)
            a=suspect*importance*boundary*zfade*.88
            vals=np.rint(old+a[:,None]*np.clip(solution-old,-72,72)).clip(0,255).astype(np.uint8)
            out[take]=vals
            changed[take]=(a>.1)
    return changed



def _mpfb_exposed_skin_joins(out, surf, owners, center, floor, height):
    """Remove verified neutral shoulder contamination and soften low-confidence leg joins.

    Coordinates are normalized by fitted stature. Require local skin support;
    do not replace a gray garment colour just because it is gray.
    """
    from scipy import ndimage
    from scipy.spatial import cKDTree
    pts, normals = surf['positions'], surf['normals']
    cover = surf['covered'] & (owners != 0)
    x=(pts[...,0]-center)/height
    z=(pts[...,2]-floor)/height
    absx=np.abs(x)
    sample=out.astype(np.float32)
    span=np.ptp(sample,axis=-1)
    warm=_mpfb_warm_skin_rgb(sample/255.)
    lum=sample@np.array([.2126,.7152,.0722],np.float32)
    edited=np.zeros_like(cover)
    report={'shoulder':0,'legs':0,'neutral_shoulder_input_owners':{}}
    cap=cover&(z>.805)&(z<.875)&(absx>.030)&(absx<.157)&(normals[...,2]>.43)
    bad=cap&(span<29)&(lum>64)&(lum<177)
    for i in range(1,7):
        count=int(np.count_nonzero(bad&(owners==i)))
        if count:report['neutral_shoulder_input_owners'][str(i)]=count
    # Fill across UV islands only across nearby, similarly oriented points.
    # Leave trim, hair and direct frontal garment pixels out of the support.
    cap_support=cover&(z>.802)&(z<.875)&(absx>.032)&(absx<.181)&(normals[...,2]>.22)
    cap_support&=warm&(span>=31)&(lum>140)
    cap_support=ndimage.binary_erosion(cap_support,iterations=2)
    for side in (-1,1):
        use=np.flatnonzero(bad&(x*side>0))
        seed=np.flatnonzero(cap_support&(x*side>0))[::4]
        if len(seed)<32 or not len(use):continue
        pp=pts.reshape(-1,3); nn=normals.reshape(-1,3); rgb=out.reshape(-1,3)
        tree=cKDTree(pp[seed])
        for start in range(0,len(use),10000):
            tgt=use[start:start+10000]
            dd,ix=tree.query(pp[tgt],k=32,distance_upper_bound=.078*height)
            ids=seed[np.minimum(ix,len(seed)-1)]
            delta=pp[ids]-pp[tgt,None,:]
            agree=np.einsum('nki,ni->nk',nn[ids],nn[tgt])
            plane=np.abs(np.einsum('nki,ni->nk',delta,nn[tgt]))
            ok=np.isfinite(dd)&(agree>.48)&(plane<.020*height)
            w=np.where(ok,np.maximum(agree,0)**3/np.maximum(dd,.004*height)**1.45,0.)
            w/=np.maximum(w.sum(1,keepdims=True),1e-9)
            donor=rgb[ids].astype(np.float32)
            value=np.einsum('nk,nki->ni',w,donor)
            scatter=np.einsum('nk,nk->n',w,np.max(np.abs(donor-value[:,None]),axis=-1))
            good=(ok.sum(1)>=8)&(scatter<24)&_mpfb_warm_skin_rgb(value/255.)
            flat=tgt[good]
            rgb[flat]=np.rint(value[good]).clip(0,255).astype(np.uint8)
            edited.ravel()[flat]=True
            report['shoulder']+=len(flat)
    # Match the strips on the leg flanks to nearby skin at the same height
    # on the same limb, not to the other leg, feet or a global RGB constant.
    for side in (-1,1):
        leg=cover&(z>.049)&(z<.477)&(x*side>.004)
        direct=leg&(owners==6)&warm&(lum>91)&(span>25)&(-normals[...,1]>.44)
        if direct.sum()<1000:continue
        lev=np.linspace(.04,.49,25)
        lim=z[direct]; ref=sample[direct]
        med=[]
        for v in lev:
            local=np.abs(lim-v)<.027
            med.append(np.median(ref[local],axis=0) if local.sum()>=100 else [np.nan]*3)
        med=np.asarray(med)
        valid=np.isfinite(med[:,0])
        if valid.sum()<17:continue
        roi=leg&(np.abs(normals[...,0])>.23)&(normals[...,1]>-.70)&(lum>49)
        # Never lift dark cloth: a strip must be within a believable skin
        # shadow range and near a lateral surface on both sides of the seam.
        ids=np.where(roi)
        if len(ids[0])==0:continue
        rgb=sample[ids]
        match=np.column_stack([np.interp(z[ids],lev[valid],med[valid,k]) for k in range(3)])
        luma=np.array([.2126,.7152,.0722],np.float32)
        loss=(match-rgb)@luma
        chroma_loss=np.ptp(match,axis=1)-span[ids]
        support=(loss<75)&(chroma_loss>-12)&(rgb[:,0]>=rgb[:,2]-2)&(rgb[:,1]>=rgb[:,2]-3)
        # Smoothstep in both geometry and colour removes the stark boundary
        # while preserving the knee, natural contours and warm skin detail.
        severity=core.smoothstep(loss,4.,38.)*core.smoothstep(chroma_loss,-1.,26.)
        # All credible lateral skin joins use a shared continuous blend;
        # the abrupt colour contrast must not decide where the seam ends.
        shell=core.smoothstep(np.abs(normals[...,0][ids]),.23,.70)
        shell*=core.smoothstep(normals[...,1][ids],-.70,-.29)
        shell*=core.smoothstep(z[ids],.049,.092)*(1.-core.smoothstep(z[ids],.411,.477))
        skin_gate=core.smoothstep(rgb[:,0]-rgb[:,2],7.,17.)*core.smoothstep(loss,-15.,3.)
        a=shell*support*np.maximum(.88*skin_gate,.97*severity)
        mask=a>.018
        if not mask.any():continue
        coords=tuple(v[mask] for v in ids)
        target=match[mask]-4.5+np.clip((rgb[mask]-match[mask])@luma,-15.,12.)[:,None]*.14
        corrected=np.rint(rgb[mask]+a[mask,None]*(target-rgb[mask])).clip(0,255).astype(np.uint8)
        out[coords]=corrected
        edited[coords]=True
        report['legs']+=int(mask.sum())
    return edited, report


def mpfb_ordered_six_view_voxel_fill(glb, images, config):
    """Bake visible voxel samples into only the gaps of a locked front UV atlas."""
    from . import front_voxel_core_v99 as vx
    needs={'front_image','left_image','right_image','back_image','top_image','bottom_image'}
    if set(images)!=needs:
        raise ValueError('Six-view voxel fill requires the approved front and five matching additional images')
    model,binary=glb_io.read_glb(glb);raw=glb_io.primitives(model,binary)
    if len(raw)!=1:
        raise ValueError('Expected the intact fitted MPFB with one primitive')
    p=_prepare(raw[0]);verts,tris=_combined([p])
    mat=p['material']; info=model['materials'][mat]['pbrMetallicRoughness']['baseColorTexture']
    base=np.asarray(glb_io.decode_texture(model,binary,info['index']).convert('RGB'),np.uint8).copy()
    size=len(base)
    if base.shape!=(3072,3072,3):
        raise ValueError('Expected the actual approved 3072 front-colour atlas')
    prepped={}
    shadow_report={}
    already_albedo=bool(config.get('reference_inputs_are_albedo',False))
    # A-pose Stage 8 donors are freshly generated Qwen projections, not the
    # separately extracted front albedo. Keep the front and eye atlas locks.
    a_pose_donors=bool(model.get('extras',{}).get('cs_mpfb_body_profile',{}).get('a_pose'))
    for key,image in images.items():
        if key=='front_image':continue
        im=np.asarray(image,np.float32)[...,:3].copy()
        valid=np.all(abs(im-128)<2.0,axis=-1)
        im[valid]=255.
        prepped[key]=im
    views=plan_views(prepped,verts,tris,part_mode='uncut_mpfb', resolve_polar_up=True, allow_paired_soles=bool(config.get('allow_paired_sole_donor',False)))
    if {v['name'] for v in views}!={'left','right','back','top','bottom'}:
        raise ValueError('Unrecognized extra angle names')
    lookup={v['name']:v for v in views}
    for side in ('left', 'right'):
        _mpfb_register_profile_head(lookup[side], verts, tris)
    if config.get('torso_registration_trial',False):
        for name in ('left','right','back'):
            _mpfb_register_side_torso(lookup[name],verts,tris)
    for name in ('left','right','back'):
        if (already_albedo and not a_pose_donors) or not config.get('guard_front_transition',False):
            break
        view=lookup[name]
        view['image'],shadow_report[name]=_mpfb_reference_shadow(view['image'],view['mask'])
    # Re-register the side donors before voxel sampling. Work in a common
    # nose-left frame and anchor the light/dark transition to the helix.
    registered_ears={}
    ears=model.get('extras',{}).get('cs_face_profile_fit',{}).get('ears',{})
    if ears.get('status')=='applied':
        from scipy import ndimage
        for name in ('left','right'):
            view=lookup[name]; flip=name=='right'
            photo=view['image'][:,::-1] if flip else view['image']
            points=core.view_coords(verts,view['direction'],view.get('up'))
            arc=points[np.asarray(ears['rim'])[int(flip)],:2]*view['scale']+view['offset']
            if flip:arc[:,0]=photo.shape[1]-arc[:,0]
            top,bottom=arc[0,1],arc[-1,1];h=bottom-top
            if h<12 or np.any(np.diff(arc[:,1])<=0):continue
            x0,y0=np.floor([arc[:,0].max()-1.35*h,top-.65*h]).astype(int)
            x1,y1=np.ceil([arc[:,0].max()+.70*h,bottom+.65*h]).astype(int)
            if min(x0,y0)<0 or x1>photo.shape[1] or y1>photo.shape[0]:continue
            patch=photo[y0:y1,x0:x1]
            luminance=ndimage.gaussian_filter(patch.mean(2),max(.8,h*.036))
            def sample(x,y):
                return ndimage.map_coordinates(luminance,[y-y0-.5,x-x0-.5],order=1,mode='nearest')
            # Measure the vertical displacement of the top of the rim.
            scan=np.arange(-round(h*.24),round(.21*h)+1)
            sx,sy=np.meshgrid(arc[0,0]+np.arange(0,.22*h),top+scan)
            step=np.gradient(sample(sx,sy).mean(1))
            dy=float(scan[step.argmax()]) if step.max()>6 else 0.
            rows=np.linspace(top+.13*h,bottom-.15*h,21)
            edge=np.interp(rows,arc[:,1],arc[:,0])
            offsets=np.arange(-round(.23*h),round(.28*h)+1)
            x=edge[:,None]+offsets
            y=np.broadcast_to((rows+dy)[:,None],x.shape)
            grad=-np.gradient(sample(x,y),axis=1)
            peak=grad.argmax(1)
            valid=(peak>0)&(peak<len(offsets)-1)&(grad.max(1)>6)
            if valid.sum()<11:continue
            delta=ndimage.gaussian_filter1d(np.interp(rows,rows[valid],offsets[peak[valid]]),3.)
            yy,xx=np.mgrid[y0:y1,x0:x1]+.5
            def fade(z):
                t=np.clip(z,0.,1.)
                return t*t*(3.-2.*t)
            dx=xx-arc[:,0].max()
            alpha=fade((dx/h+1.25)/.67)*fade((.66-dx/h)/.56)
            alpha*=fade((yy-top+.62*h)/(.62*h))*fade((bottom+.62*h-yy)/(.62*h))
            px=xx+alpha*np.interp(yy,rows,delta)
            py=yy+alpha*dy
            if np.min(np.diff(px,axis=1))<.22 or np.min(np.diff(py,axis=0))<.22:continue
            mapped=core.sample(photo,px,py)
            patch[:]=np.where((alpha>0)[...,None],mapped,patch)
            registered_ears[name]=(arc,h)
            print('[Character Studio] Ear registration',name,float(np.median(delta)),dy,flush=True)
    surf=_surface(p,size)
    covered=surf['covered']
    from scipy import ndimage
    diagnostic_green = (base == [21,195,78]).all(axis=-1)
    original_green = diagnostic_green.copy()
    # Bilinear front paint can leave a narrow fringe of the diagnostic
    # colour. Classify it only next to the known unpainted atlas pixels.
    adjacent = ndimage.binary_dilation(diagnostic_green & covered, iterations=4)
    r, g, b = base.astype(np.int16).transpose(2,0,1)
    mixed_green = adjacent & covered & (g > r + 9) & (g > b + 17) & (r < 175)
    original_green |= mixed_green
    guard_front_transition=bool(config.get('guard_front_transition',False))
    profile_join=guard_front_transition and bool(config.get('repair_joins',False))
    profile=np.zeros_like(covered)
    profile_ear=np.zeros_like(covered)
    profile_weight=np.zeros_like(covered,dtype=np.float32)
    profile_overlap=np.zeros_like(covered)
    side_tone={}
    spill=np.zeros_like(covered)
    gray_front_edge=np.zeros_like(covered)
    garment_front_edge=np.zeros_like(covered)
    spill_strength=np.zeros_like(covered,dtype=np.float32)
    if config.get('correct_grazing_front_spill',False):
        P,N=surf['positions'],surf['normals']
        X,Z=np.abs(P[...,0]),P[...,2]
        # Restrict correction to the reported grazing cheek/ear/scalp
        # zone. All direct frontal texels including eyes, nose and lips
        # are kept byte-for-byte. Annular fade prevents a new hard edge.
        from_front=-N[...,1]
        ear_zone=np.clip((X-.057)/.020,0.,1.)*np.clip((Z-1.523)/.038,0.,1.)*np.clip((1.685-Z)/.023,0.,1.)
        crown_zone=np.clip((X-.042)/.027,0.,1.)*np.clip((Z-1.647)/.037,0.,1.)
        jaw_low=np.clip((1.546-Z)/.017,0.,1.)*np.clip((Z-1.493)/.019,0.,1.)*np.clip((-N[...,2]-.22)/.40,0.,1.)
        grazing=np.clip((.56-from_front)/.37,0.,1.)
        spill_strength=(np.maximum(np.maximum(ear_zone,crown_zone*.85),jaw_low)*grazing).astype(np.float32)
        # The lateral surfaces need side colour even when a grazing front ray
        # reached them. Ease donor authority by normal angle so the frontal
        # torso and the side meet across a band instead of a hard paint edge.
        height = float(np.ptp(verts[:, 2]))
        top = float(verts[:, 2].max())
        below_face = 1. - core.smoothstep(Z, top - .18 * height, top - .125 * height)
        side_facing = core.smoothstep(np.abs(N[...,0]), .32, .82)
        lateral = below_face * side_facing * (1. - core.smoothstep(from_front, .17, .66))
        if np.any(original_green & covered):
            gap_distance = ndimage.distance_transform_edt(~(original_green & covered))
            # Let the side donor take over at the original paint edge. The
            # band tapers into the existing front colour and the frontal zone.
            along_join = (1. - core.smoothstep(gap_distance, 0., size * .025))
            along_join *= below_face * side_facing * (1. - core.smoothstep(from_front, .25, .67))
            lateral = np.maximum(lateral, along_join)
        if guard_front_transition:
            # MPFB front remains authoritative where it actually faces the
            # camera. Give grazing shoulder, underarm and hand surfaces to
            # the later donors instead of retaining a stretched frontal edge.
            mid_x=.5*(float(verts[:,0].min())+float(verts[:,0].max()))
            extremity=core.smoothstep(np.abs(P[...,0]-mid_x),.10*height,.21*height)
            grazing_arm=below_face*extremity*(1.-core.smoothstep(from_front,.15,.55))
            lateral=np.maximum(lateral,grazing_arm)
        spill_strength = np.maximum(spill_strength, lateral.astype(np.float32))
        spill=covered & ~original_green & (spill_strength>.055)
        if guard_front_transition and np.any(original_green & covered):
            # Front projection of the neutral image backdrop can leave an
            # already-painted gray rim next to (but distinct from) the green
            # sentinel. Only look on exposed arm/shoulder grazing surfaces;
            # the center garment and the protected head are not candidates.
            relative_height=(Z-float(verts[:,2].min()))/height
            off_center=np.abs(P[...,0]-mid_x)
            bare_arm=(off_center>.108*height)&(relative_height>.675)&(relative_height<.89)
            achromatic=(np.maximum(np.maximum(r,g),b)-np.minimum(np.minimum(r,g),b)<34)
            gray_front_edge=(covered&~original_green&bare_arm&achromatic&(g>66)&(g<207)
                              &(from_front<.72)&(gap_distance<=size*.035))
            # On the side of the torso, fabric may be gray legitimately;
            # classify by geometric incidence, never by a fabric hue. Leave
            # the chest centre and directly facing garment pixels alone.
            lateral_torso=(relative_height>.43)&(relative_height<.82)&(off_center>.063*height)&(off_center<.185*height)
            garment_front_edge=(covered&~original_green&lateral_torso&(from_front<.37)
                                &(np.abs(N[...,0])>.51)&(gap_distance<=size*.044))
            far_arm_rim=(covered&~original_green&bare_arm&(off_center>.218*height)
                         &(from_front<.57)&(gap_distance<=size*.059))
            gray_front_edge|=far_arm_rim
            spill|=gray_front_edge|garment_front_edge
    if profile_join:
        pp,nn=surf['positions'],surf['normals']
        height=float(np.ptp(verts[:,2]))
        top=float(verts[:,2].max())
        center=.5*(float(verts[:,0].min())+float(verts[:,0].max()))
        ax=np.abs(pp[...,0]-center)/height
        down=(top-pp[...,2])/height
        front=-nn[...,1]
        lateral=np.abs(nn[...,0])
        # Retain the face centre, even where the nose normal is lateral.
        # Bounds are relative to the fitted body, shared by both sides.
        skin_band=covered & (down<.164) & (ax>.018)
        profile_ear=skin_band & (down>.068)&(down<.129)&(ax>.045)
        inner=core.smoothstep(ax,.019,.039)
        depth_fade=1.-core.smoothstep(down,.138,.164)
        incidence=1.-core.smoothstep(front,.33,.83)
        profile_weight=(skin_band*inner*depth_fade*incidence).astype(np.float32)
        profile_weight=np.maximum(profile_weight,profile_ear*(1.-core.smoothstep(front,.46,.86))*.98).astype(np.float32)
        profile=(profile_weight>.075)&(lateral>.16)&~original_green
        profile_overlap=(skin_band&~profile_ear&~original_green&(front>.46)&(front<.84)&(lateral>.37))
        # The front is already sampled into the Stage 6 UV atlas. Apply
        # the same shadow response to those authoritative samples BEFORE
        # later views are assigned; no second camera or UV reprojection.
        # Restrict the edit to genuinely painted texels and keep eye charts.
        if not already_albedo:
            eligible=covered & ~original_green
            for x0,y0,x1,y1 in _MPFB_EYE_ATLAS_RECTS:
                eligible[y0:y1,x0:x1]=False
            values=base[eligible].astype(np.float32)
            lift=_mpfb_shadow_curve(values)
            base[eligible]=np.rint(values+lift[:,None]).clip(0,255).astype(np.uint8)
            src=np.asarray(images['front_image'],np.float32)[...,:3].copy()
            src[np.all(np.abs(src-128.)<2.,axis=-1)]=255.
            _,shadow_report['front']=_mpfb_reference_shadow(src,core.panel_mask(src))
            shadow_report['front_atlas_texels']=int(np.count_nonzero(lift>=.5))
        spill_strength=np.maximum(spill_strength,np.where(profile,profile_weight,0.))
        spill|=profile
    material_enabled=guard_front_transition and bool(config.get('shoulder_material_guard',False)) and bool(config.get('repair_joins',False))
    material_expected=material_suspect=None
    material_reject=0
    if material_enabled:
        pp,nn=surf['positions'],surf['normals']
        hh=float(np.ptp(verts[:,2]))
        xx=np.abs(pp[...,0]-.5*(float(verts[:,0].min())+float(verts[:,0].max())))/hh
        zz=(pp[...,2]-float(verts[:,2].min()))/hh
        # Outer shoulder (away from normal strap placement) and lateral,
        # downward-facing skin at the underarm. Do not claim side torso cloth.
        cap=(zz>.803)&(zz<.857)&(xx>.086)&(xx<.174)&(nn[...,2]>.03)
        pit=(zz>.749)&(zz<.807)&(xx>.088)&(xx<.143)&(nn[...,2]<-.27)&(np.abs(nn[...,0])>.26)
        material_expected=covered&(cap|pit)
        material_suspect=material_expected&~original_green&(np.ptp(base,axis=-1)<28)&(base.min(-1)>42)&(base.max(-1)<218)
        spill|=material_suspect
        spill_strength[material_suspect]=1.
    green=original_green|spill
    unpainted=covered&green
    pos=surf['positions'][unpainted].astype(np.float32)
    norm=surf['normals'][unpainted].astype(np.float32)
    # Do not substitute cheek color for an eyeball, even if another view overlaps.
    cam=config['camera']; xy=pos[:,[0,2]]*[cam['scale'],-cam['scale']]+cam['offset']
    eye=np.zeros(len(pos),bool)
    for e in config.get('eye_windows',[]):
        eye|=(np.linalg.norm((xy-np.asarray(e['target']))/[16.,7.5],axis=1)<1.) & (-pos[:,1]>.112)
    repair_joins=bool(config.get('repair_joins',False))
    if not repair_joins:
        del surf
    pitch=float(config.get('pitch_mm',.42))*.001
    if not .0002<=pitch<=.001:
        raise ValueError('Voxel sampling pitch outside supported MPFB range')
    lattice=np.floor(pos/pitch).astype(np.int32)
    material_need=material_expected[unpainted] if material_enabled else None
    owner=np.zeros(len(pos),np.uint8); colors=np.zeros((len(pos),3),np.float32)
    feather=bool(config.get('feather_registered_overlap',False))
    own_quality=np.zeros(len(pos),np.float32)
    overlap_count=0
    profile_lookup=None
    if profile_join:
        # A narrow reliable-front overlap is sampled in the same voxels but
        # is never made writable. Its only role is measuring the color offset.
        profile_lookup=np.where(profile_overlap & ~unpainted)
        ref_pos=surf['positions'][profile_lookup]
        ref_norm=surf['normals'][profile_lookup]
        ref_rgb=base[profile_lookup].astype(np.float32)/255.
        phase_head=((verts[:,2].max()-pos[:,2])/height)<.164

    corrected_donor_samples=0
    blocked_side_occlusion=0
    blocked_uv_samples=np.zeros(len(pos),bool)
    if guard_front_transition:
        mid_asset_x=.5*(float(verts[:,0].min())+float(verts[:,0].max()))
        asset_floor=float(verts[:,2].min())
        asset_height=float(np.ptp(verts[:,2]))
        face_centers=verts[tris].mean(axis=1)
        face_level=(face_centers[:,2]-asset_floor)/asset_height
        arm_tri=(np.abs(face_centers[:,0]-mid_asset_x)>.167*asset_height)&(face_level>.65)&(face_level<.90)
    for group in [('left','right'),('back',),('top','bottom')]:
        strength=np.zeros(len(pos),np.float32)
        best=np.zeros_like(owner); dest=np.zeros_like(colors)
        for name in group:
            v=lookup[name]; direction=np.asarray(v['direction'],np.float64)
            facing=-(norm@direction)
            primary=(owner==0)
            # Later sources can soften a poorly oriented boundary, but never
            # replace the primary ownership or touch a locked front texel.
            replaceable=primary | ((own_quality<.77)&feather)
            threshold=.20 if name in ('top','bottom') else .24
            region=(pos[:,2] <= v['donor_z_limit']) if 'donor_z_limit' in v else True
            candidates=np.flatnonzero(replaceable & ~eye & (facing>threshold) & region)
            if not len(candidates):continue
            N=2
            sh=v['image'].shape[:2]
            xy_m=core.view_coords(verts,direction,v.get('up'))
            ids,_,D=core.rasterise((xy_m[:,:2]*v['scale']+v['offset'])*N,xy_m[:,2],tris,sh[1]*N,sh[0]*N)
            valid=(ids>=0).astype(np.float32)
            shadow_from_arm=None
            if guard_front_transition and name in ('left','right'):
                # Exact profile references often show a foreshortened hand
                # crossing the garment. Allow for reference/mesh registration
                # drift around that projected arm without masking the arm itself.
                arm_canvas=(ids>=0)&arm_tri[ids.clip(0)]
                margin=max(2,round(min(sh)*N*.007))
                shadow_from_arm=ndimage.maximum_filter(arm_canvas,size=2*margin+1)
            vv={'image':v['image']/255.,'depth':D,'direction':np.asarray(vx.FRONT['+Z']),
                'scale':float(v['scale']),'offset':v['offset'],'raster_scale':np.array([N,N]),
                'weights':valid,'facing':valid,'claim':valid}
            if guard_front_transition:
                alpha=v['mask'].astype(np.float32)[...,None]
                masked_rgb=vv['image']*alpha
            tone=np.zeros(3,np.float32)
            if profile_join and name in ('left','right') and len(ref_pos):
                f0=-(ref_norm@direction)
                take=np.flatnonzero((f0>.40)&(ref_rgb[:,0]-ref_rgb[:,2]>.055))[::3]
                if len(take):
                    coords=core.view_coords(ref_pos[take],direction,v.get('up'))
                    _, seen_rgb, _, _, seen_ok, donor=vx.view_samples(coords*[1.,-1.,-1.],vv,
                        max(.0017,4*pitch),sample_all=True,full=True)
                    alpha0=vx.sample(alpha,donor[:,0],donor[:,1]).reshape(-1)
                    seen_ok&=(alpha0>.98)&(seen_rgb[:,0]-seen_rgb[:,2]>.055)
                    if np.count_nonzero(seen_ok)>=48:
                        delta=ref_rgb[take[seen_ok]]-seen_rgb[seen_ok]
                        q=np.median(delta,axis=0)
                        narrow=(np.max(np.abs(delta-q),axis=1)<.085)
                        if np.count_nonzero(narrow)>=48:
                            # Do not transmit a sharp baked shadow to the side.
                            tone=np.clip(np.median(delta[narrow],axis=0),-.050,.078).astype(np.float32)
                            side_tone[name]={'paired_texels':int(narrow.sum()),'rgb_delta_255':np.rint(255*tone).astype(int).tolist()}
            cells,inv=np.unique(lattice[candidates],axis=0,return_inverse=True); inv=np.asarray(inv).reshape(-1)
            rgb=np.zeros((len(cells),3),np.float32); seen=np.zeros(len(cells),bool)
            blocked_cells=np.zeros(len(cells),bool) if shadow_from_arm is not None else None
            if material_enabled:
                need_cells=np.zeros(len(cells),bool)
                np.logical_or.at(need_cells,inv,material_need[candidates])
                source_skin=ndimage.binary_erosion(_mpfb_warm_skin_rgb(vv['image']) & v['mask'],iterations=max(2,round(min(sh)/650))).astype(np.float32)
            for a in range(0,len(cells),200000):
                hi=min(a+200000,len(cells))
                coords=core.view_coords((cells[a:hi]+.5)*pitch,direction,v.get('up'))
                legacy=coords*[1.,-1.,-1.]
                _,color,_,_,ok,donor=vx.view_samples(legacy,vv,max(.0017,4*pitch),sample_all=True,full=True)
                xy0=np.floor(donor).astype(int)
                usable=v['mask'][xy0[:,1].clip(0,sh[0]-1),xy0[:,0].clip(0,sh[1]-1)]
                ok&=usable
                if shadow_from_arm is not None:
                    p0=(cells[a:hi]+.5)*pitch
                    rel=(p0[:,2]-asset_floor)/asset_height
                    torso=(np.abs(p0[:,0]-mid_asset_x)<.146*asset_height)&(rel>.56)&(rel<.84)
                    raster_xy=np.floor(donor*N).astype(int)
                    bx=np.clip(raster_xy[:,0],0,shadow_from_arm.shape[1]-1)
                    by=np.clip(raster_xy[:,1],0,shadow_from_arm.shape[0]-1)
                    occluded=ok&torso&shadow_from_arm[by,bx]
                    blocked_side_occlusion+=int(occluded.sum())
                    blocked_cells[a:hi]=occluded
                    ok[occluded]=False
                if guard_front_transition and ok.any():
                    # A nearest mask check alone admits white background via
                    # the other three bilinear taps. Renormalize on foreground.
                    ix=np.flatnonzero(ok)
                    gx,gy=donor[ix].T
                    weight=vx.sample(alpha,gx,gy).reshape(-1)
                    ok[ix[weight<.50]]=False
                    edge=(weight>=.50)&(weight<.9999)
                    if edge.any():
                        color[ix[edge]]=vx.sample(masked_rgb,gx[edge],gy[edge])/weight[edge,None]
                        corrected_donor_samples+=int(edge.sum())
                if material_enabled and np.any(need_cells[a:hi]):
                    ix=np.flatnonzero(ok & need_cells[a:hi])
                    if len(ix):
                        gx,gy=donor[ix].T
                        confidence=vx.sample_grid(source_skin,gx,gy)
                        permitted=(confidence>.97)&_mpfb_warm_skin_rgb(color[ix])&(name in ('left','right','back'))
                        material_reject+=int((~permitted).sum())
                        ok[ix[~permitted]]=False
                rgb[a:hi]=color; seen[a:hi]=ok
            if blocked_cells is not None:
                blocked_uv_samples[candidates[blocked_cells[inv]]]=True
            ids0=candidates[seen[inv]]
            take=strength[ids0]<facing[ids0]
            can=ids0[take]
            selected_rgb=rgb[inv[seen[inv]][take]]
            if profile_join and name in ('left','right') and np.any(tone):
                head_select=phase_head[can]
                dz=(verts[:,2].max()-pos[can[head_select],2])/height
                incidence_gate=core.smoothstep(-norm[can[head_select],1],.05,.58)
                selected_rgb[head_select]=np.clip(selected_rgb[head_select]+tone*((1.-core.smoothstep(dz,.117,.164))*incidence_gate)[:,None],0.,1.)
            dest[can]=selected_rgb
            best[can]=['front','left','right','back','top','bottom'].index(name)
            strength[can]=facing[can]
        if feather:
            overlap=(best>0)&(owner>0)
            n=np.flatnonzero(overlap)
            old=colors[n]; new=dest[n]; oq=own_quality[n]; nq=strength[n]
            blend,a=_mpfb_overlap_rgb(old,new,oq,nq,best[n]==3,pos[n])
            colors[n]=blend
            overlap_count+=int((a>.04).sum())
        mask=(best>0)&(owner==0)
        owner[mask]=best[mask];colors[mask]=dest[mask];own_quality[mask]=strength[mask]
    flat=base[unpainted].copy()
    done=owner>0
    flat[done]=np.rint(colors[done]*255).clip(0,255).astype(np.uint8)
    out=base.copy();out[unpainted]=flat
    repaired=0; blended=0; tone_texels=0
    measured=np.zeros_like(covered)
    dilated=covered.copy();dilated[unpainted]=done
    if repair_joins:
        ownership=np.zeros_like(covered,dtype=np.uint8)
        ownership[covered&~green]=6
        ownership[unpainted]=owner
        eye_pending=np.zeros_like(covered);eye_pending[unpainted]=eye
        out,repaired,blended=_mpfb_volume_join_repair(out,surf,covered&~green,ownership,eye_pending)
        if config.get('harmonize_donor_tone',False) or a_pose_donors:
            tone_texels=_mpfb_harmonize_donor_tone(out,surf,covered&~green,ownership)
        # Hand-authored recipes were measured at fixed T-pose positions.
        # A-pose uses registered geometry instead of those fixed offsets.
        if config.get('measured_join_patches') and not a_pose_donors:
            recipes=config['measured_join_patches']
            if profile_join:
                # Do not mix legacy hand-drawn head/neck ellipses into the
                # new geometric projection. Keep the unrelated arm recipes.
                recipes=[r for r in recipes if r['direction'][1]<0]
            measured=_mpfb_measured_join_patches(out,surf,recipes)
        if config.get('local_diffuse_cleanup',False):
            measured|=_mpfb_local_diffuse_cleanup(out,surf,covered&~green)
        dilated=covered&(ownership!=0)
    delegated=0
    if spill.any():
        sel=spill & dilated & ~measured
        safe=spill & ~dilated & ~measured
        a=spill_strength[sel,None]
        if guard_front_transition:
            # Only use full replacement where the front is low-confidence
            # and an actual matching non-front projection reached the texel.
            has_donor=np.zeros_like(covered)
            has_donor[unpainted]=done
            handoff=(a[:,0]>=.50)&has_donor[sel]&~profile[sel]
            a[handoff]=1.
            delegated=int(handoff.sum())
        out[sel]=np.rint(base[sel]*(1.-a)+out[sel]*a).astype(np.uint8)
        out[safe]=base[safe]
    profile_join_texels=0
    if profile_join:
        direct=np.zeros_like(covered)
        direct[unpainted]=(owner==1)|(owner==2)
        o=np.moveaxis(out.astype(np.int16),-1,0)
        base_warm=(r-b>16)&(g-b>4)&(r-g<64)
        out_warm=(o[0]-o[2]>15)&(o[1]-o[2]>4)&(o[0]-o[1]<68)
        raw_seed=out_warm & covered
        # Low-incidence existing shadow, invalid ear samples, and the
        # transition strip only. Surface interpolation includes split UVs.
        bad=(profile_ear & ~out_warm) | (profile & ~base_warm & ~out_warm)
        need=(profile & (profile_weight>.30) & (~direct | ~base_warm)) | bad
        need &= ~measured
        fidelity=np.where(bad,.96,np.where(~base_warm,.82,.46))*np.maximum(profile_weight,np.where(profile_ear,.82,0.))
        profile_join_texels=_mpfb_profile_uv_join(out,surf,need,direct,profile_ear,bad,fidelity,raw_seed,center)
        # Only ear-band pixels newly touched outside the normal editable set
        # are recorded as such; do not mark protected central face.
        measured|=need & profile_ear & (np.any(out!=base,axis=-1))
    # Resolve registered ear folds at native texel centers. Adjacent voxels on
    # opposite sides of a thin helix otherwise share a front or back sample.
    for name,(arc,h) in registered_ears.items():
        view=lookup[name]
        direction=np.asarray(view['direction'])
        axis=surf['positions'][...,0]
        middle=(float(verts[:,0].max())+float(verts[:,0].min()))*.5
        sign=-direction[0]
        scale=view['scale']
        dist=(axis-middle)*sign*scale
        select=covered & (dist>.97*h) & (surf['positions'][...,2]>verts[:,2].max()-.14*np.ptp(verts[:,2]))
        iy,ix=np.where(select)
        if not len(ix):continue
        xyz=surf['positions'][iy,ix]
        xy=core.view_coords(xyz,direction,view.get('up'))[:,:2]*scale+view['offset']
        x,y=xy.T
        local_x=x if name=='left' else view['image'].shape[1]-x
        rel=(local_x-arc[:,0].max())/h
        level=(y-arc[0,1])/h
        weight=fade((rel+.99)/.31)*fade((.32-rel)/.27)
        weight*=fade((level+.24)/.25)*fade((1.25-level)/.27)
        weight*=fade((dist[iy,ix]/h-.97)/.26)
        use=weight>.001
        if not np.any(use):continue
        iy,ix=iy[use],ix[use]
        color=core.sample(view['image'],x[use],y[use])
        # Match the ear's midtone to its existing front-lit skin, excluding
        # the green sentinel and deep shadows. Preserve local fold contrast.
        source=base[iy,ix].astype(np.float32)
        reliable=(~original_green[iy,ix])&(weight[use]>.85)&(source[:,0]>source[:,2]+8)
        reliable&=(source.mean(1)>45)&(color.mean(1)>55)
        if reliable.sum()>64:
            bias=np.median(source[reliable],axis=0)-np.median(color[reliable],axis=0)
            bias=np.clip(bias,-42.,30.)
            center_color=np.median(color[reliable],axis=0)
            detail=np.clip((color-center_color)*.28,-15.,9.)
            color=color+(bias*.82+detail)*fade((color.mean(1)-30.)/65.)[:,None]
            print('[Character Studio] Ear tone',name,bias.tolist(),flush=True)
        mix=weight[use,None]*.98
        mix*=core.sample(view['mask'].astype(np.float32)[...,None],x[use],y[use]).reshape(-1,1)
        out[iy,ix]=np.rint(out[iy,ix]*(1-mix)+color*mix).clip(0,255).astype(np.uint8)
        measured[iy,ix]|=mix[:,0]>0
    gray_front_handoff=0
    garment_front_handoff=0
    if gray_front_edge.any() or garment_front_edge.any():
        gray_input=gray_front_edge[unpainted]
        cloth_input=garment_front_edge[unpainted]
        # A gray texel only cedes fully to a real matching later projection
        # with skin-like chroma distinguishable from the gray source. Green
        # remains handled by the normal unpainted UV path.
        dr,dg,db=np.moveaxis(colors,-1,0)
        baseline=base[unpainted].astype(np.float32)/255.
        credible=(done & (own_quality>=.34) & ((dr-dg)>.029) & ((dg-db)>.014)
                  & ((dr-db)>.065) & (np.max(np.abs(colors-baseline),axis=1)>.063))
        gray_chosen=gray_input&credible
        # On the torso preserve skin OR cloth from the actual corresponding
        # side/back image. Top/bottom cannot take material off garment edges.
        side_or_back=(owner==1)|(owner==2)|(owner==3)
        garment_chosen=cloth_input&side_or_back&(own_quality>=.55)
        chosen=gray_chosen|garment_chosen
        if chosen.any():
            selected=np.zeros_like(covered)
            selected[unpainted]=chosen
            out[selected]=np.rint(colors[chosen]*255).clip(0,255).astype(np.uint8)
            gray_front_handoff=int(gray_chosen.sum())
            garment_front_handoff=int(garment_chosen.sum())
    garment_occlusion_blended=0
    if guard_front_transition and repair_joins and blocked_uv_samples.any():
        # Only recover the shadowed garment region from nearby verified cloth.
        # Do not use arm colors, unpainted pixels, or a different UV island.
        blocked_atlas=np.zeros_like(covered)
        blocked_atlas[unpainted]=blocked_uv_samples
        labels,_=ndimage.label(covered)
        for index in np.unique(labels[blocked_atlas]):
            if index==0:
                continue
            target=blocked_atlas&(labels==index)&dilated
            yy,xx=np.where(target)
            if not len(yy):
                continue
            crop=(slice(max(0,yy.min()-42),min(size,yy.max()+43)),
                  slice(max(0,xx.min()-42),min(size,xx.max()+43)))
            tile=out[crop]
            target=target[crop]
            stable=dilated[crop]&(labels[crop]==index)&~blocked_atlas[crop]&(np.ptp(tile,axis=-1)<24)
            if not stable.any():
                continue
            mass=ndimage.gaussian_filter(stable.astype(np.float32),15.)
            sample=target&(mass>.085)&(np.ptp(tile,axis=-1)<39)
            if not sample.any():
                continue
            fade=np.clip(mass[sample]/.32,0.,1.)*.84
            old=tile[sample].astype(np.float32)
            donor=np.stack([ndimage.gaussian_filter(np.where(stable,tile[...,i],0).astype(np.float32),15.)[sample]/mass[sample]
                            for i in range(3)],axis=-1)
            delta=np.clip(donor-old,-75.,75.)
            tile[sample]=np.rint(old+fade[:,None]*delta).clip(0,255).astype(np.uint8)
            garment_occlusion_blended+=int(np.count_nonzero(sample))
    tiny_background_texels=0
    if guard_front_transition and repair_joins:
        # Repair only isolated near-white pinholes introduced by this paint
        # pass. Require a locally darker, continuous matching surface before
        # borrowing neighbours; broad legitimate white material is untouched.
        bright=(out.min(axis=2)>=242)
        labels,_=ndimage.label(bright & dilated, structure=np.ones((3,3),bool))
        sizes=np.bincount(labels.ravel())
        for component,box in enumerate(ndimage.find_objects(labels),1):
            if box is None or not 2<=sizes[component]<=128:
                continue
            region=tuple(slice(max(0,s.start-9),min(size,s.stop+9)) for s in box)
            local=out[region]
            claim=labels[region]==component
            valid=dilated[region]
            mutable=original_green[region]
            if not (mutable[claim].all() and valid[claim].all()):
                continue
            pos0=surf['positions'][region]
            norm0=surf['normals'][region]
            center=np.median(pos0[claim],axis=0)
            nn=np.median(norm0[claim],axis=0)
            surface=(np.linalg.norm(pos0-center,axis=-1)<=.014)&((norm0*nn).sum(-1)>.55)
            ring0=ndimage.binary_dilation(claim,iterations=8)&~ndimage.binary_dilation(claim,iterations=3)&surface&valid
            if np.count_nonzero(ring0)<28:
                continue
            reference=np.median(local[ring0],axis=0)
            spread=np.median(np.max(np.abs(local[ring0].astype(np.float32)-reference),axis=1))
            if reference.max()>190 or spread>21:
                continue
            fringe=ndimage.binary_dilation(claim,iterations=3)&valid&mutable&surface
            near_white=(local.min(-1)>reference.max()+25)&(np.ptp(local,axis=-1)<24)
            fix=(fringe&near_white)|claim
            donors=valid&surface&~fix&(np.max(np.abs(local.astype(np.float32)-reference),axis=-1)<=25)
            if np.count_nonzero(donors)<20:
                continue
            distance,near=ndimage.distance_transform_edt(~donors,return_indices=True)
            repair=fix&(distance<=8)
            local[repair]=local[near[0][repair],near[1][repair]]
            tiny_background_texels+=int(repair.sum())
    # Refresh the gutters from the final atlas. Stale green or blended pixels
    # outside the islands otherwise leak back into the mesh during filtering.
    material_report={}
    material_diag=[]
    if material_enabled and material_expected.any():
        source_ids=np.zeros_like(covered,dtype=np.uint8)
        source_ids[unpainted]=owner
        flags,nfill,nrestore=_mpfb_skin_only_guard(out,base,surf,material_expected,material_suspect,ownership,source_ids,
                                                   float(np.ptp(verts[:,2])))
        cloth_uv=np.zeros_like(covered)
        if config.get('lateral_cloth_uv_trial',False):
            blocked=np.zeros_like(covered)
            blocked[unpainted]=blocked_uv_samples
            cloth_uv=_mpfb_lateral_cloth_uv(out,surf,ownership,covered&~green,blocked)
            flags[cloth_uv]=8
        fabric_resample=np.zeros_like(covered)
        if config.get('lateral_cloth_rebuild',False):
            blocked=np.zeros_like(covered)
            blocked[unpainted]=blocked_uv_samples
            fabric_resample=_mpfb_rebuild_covered_cloth(out,surf,covered&~green,ownership,blocked)
            flags[fabric_resample]=8
        measured|=(flags>0)|cloth_uv|fabric_resample
        tint=np.array([[42,51,59],[66,169,251],[248,134,54],[95,213,141],[130,104,193],[187,85,130],[159,164,168],[247,218,68],[232,109,215]],np.uint8)
        diag=np.zeros_like(out)
        diag[covered]=tint[ownership[covered]]
        sel=flags>0
        diag[sel]=tint[flags[sel]]
        material_diag=[_png(diag)]
        material_report={'suspect_front':int(material_suspect.sum()),'invalid_camera_voxels':material_reject,
                         'camera_handoff_texels':int(np.count_nonzero(sel&(flags<7))),
                         'surface_fallback_texels':nfill,'restore_original_uncertain':nrestore,'same_chart_cloth_texels':int(cloth_uv.sum()),'fabric_rebuild_texels':int(fabric_resample.sum())}
    exposed_report={}
    if material_enabled and a_pose_donors:
        edits,exposed_report=_mpfb_exposed_skin_joins(out,surf,ownership,mid_asset_x,asset_floor,asset_height)
        measured|=edits
    ring = np.zeros_like(covered)
    if dilated.any():
        dist, nearest = ndimage.distance_transform_edt(~dilated,return_indices=True)
        ring = ~covered & (dist <= size / 256.)
        out[ring] = out[nearest[0][ring], nearest[1][ring]]
    # The front paint owns the native eyeballs, including the chart gutters.
    # Look for the complete 140-triangle eye chart in each reserved region.
    uv = raw[0]['uv'] * size
    eye_regions = 0
    for x0, y0, x1, y1 in _MPFB_EYE_ATLAS_RECTS:
        inside = ((uv[:,0] >= x0) & (uv[:,0] < x1)
                  & (uv[:,1] >= y0) & (uv[:,1] < y1))
        if np.count_nonzero(inside[raw[0]['indices']].all(axis=1)) == 140:
            out[y0:y1, x0:x1] = base[y0:y1, x0:x1]
            eye_regions += 1
    kept=(~green)&(~measured)&(~ring)
    assert np.array_equal(base[kept],out[kept])
    stats={n:int((owner==i).sum()) for i,n in enumerate(['uncovered','left','right','back','top','bottom'])}
    stats['front_locked']=int((covered&~green).sum())
    report={'method':'V99 voxel colors to locked-front native MPFB UV atlas',
            'reference_inputs_are_albedo':already_albedo,'reference_shadow_reduction_pixels':shadow_report,'profile_rgb_alignment':side_tone,'profile_surface_join_texels':profile_join_texels,
            'pitch_mm':pitch*1000,'owners':stats,'uv_atlas':size,'geometry_changed':False,
            'native_eye_atlas_regions_locked':eye_regions,
            'diagnostic_green_fringe_texels':int((mixed_green & ~diagnostic_green).sum()),
            'texture_gutter_texels':int(ring.sum()),
            'background_excluded_donor_voxels':corrected_donor_samples,
            'front_handoff_to_later_views_texels':delegated,
            'tiny_background_texels_repaired':tiny_background_texels,
            'gray_front_edge_candidates':int(gray_front_edge.sum()),
            'gray_front_edge_handoff_texels':gray_front_handoff,
            'lateral_garment_edge_candidates':int(garment_front_edge.sum()),
            'lateral_garment_edge_handoff_texels':garment_front_handoff,
            'side_arm_occlusion_rejected_voxels':blocked_side_occlusion,
            'occluded_garment_same_uv_blend_texels':garment_occlusion_blended,
            'repair_joins':repair_joins,'surface_holes_filled':repaired,'join_band_texels':blended,
            'grazing_front_spill_candidates':int(spill.sum()),'measured_join_texels':int(measured.sum()),'protected_direct_atlas_equal':True,
            'feathered_donor_overlap_samples':overlap_count,
            'donor_overlap_method':'smooth_linear_rgb_v2' if feather else 'disabled',
            'shoulder_material_guard':material_report,'exposed_skin_joins':exposed_report,
            'original_front_kept':int((covered&~original_green&~spill).sum()),
            'remaining_uncovered':stats['uncovered']-repaired,'donor_tone_texels':tone_texels,
            'views':[{'name':'front','mode':'direct frontal RGB preserved; only the marked grazing spill can be corrected' if spill.any() else 'approved RGB texels locked byte-for-byte'}]+
            [{'name':a['name'],'iou':round(a['iou'],4),'mirrored':a['mirrored'],
              'fit_strategy':a['fit_strategy'],'up':a.get('up'),
              'full_body_iou':a.get('full_body_iou'),'sole_source_coverage':a.get('sole_source_coverage'),
              'profile_edge_error_px':a.get('profile_edge_error_px'),'torso_registration':a.get('torso_registration')} for a in views]}
    depth = _Depth(verts, tris)
    if config.get('alignment_review'):
        front = {'name': 'front', 'image': images['front_image'], 'direction': (0., 1., 0.),
                 'scale': cam['scale'], 'offset': cam['offset']}
        review_views = [front] + [lookup[name] for name in ('left', 'right', 'back', 'top', 'bottom')]
        views_png = _six_view_alignment_png(review_views, depth)
    else:
        views_png = _views_png(views, depth)
    return {'glb':glb_io.repaint(model,binary,{mat:{'baseColor':_png(out)}}),'report':report,
            'previews':[_png(out)],'hair_masks':[],'segmentation_previews':material_diag,'views_png':views_png}


def _prepare(p):
    """Blender-frame positions, welded smooth normals and Blender-frame UVs of one primitive."""
    pos = p['world'][:, [0, 2, 1]] * np.array([1., -1., 1.])
    uv = p['uv'].copy()
    uv[:, 1] = 1. - uv[:, 1]
    idx = p['indices']
    if idx.size and (idx.min() < 0 or idx.max() >= len(pos)):
        raise ValueError('A primitive has an index outside its vertex range')
    # Weld by identical position so TRELLIS UV seams do not split the smooth normals.
    uniq, inverse = np.unique(pos, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    welded_tris = inverse[idx]
    a, b, c = pos[idx[:, 0]], pos[idx[:, 1]], pos[idx[:, 2]]
    face = np.cross(b - a, c - a)                           # area weighted
    acc = np.stack([np.bincount(welded_tris.ravel(), weights=np.repeat(face[:, k], 3),
                                minlength=len(uniq)) for k in range(3)], axis=1)
    if p['normals'] is not None:
        attr = p['normals'][:, [0, 2, 1]] * np.array([1., -1., 1.])
        ref = np.stack([np.bincount(inverse, weights=attr[:, k], minlength=len(uniq)) for k in range(3)], axis=1)
        sign = np.where(np.einsum('ij,ij->i', acc, ref) < 0, -1., 1.)
        acc *= sign[:, None]
    else:
        # No NORMAL: the winding alone can be inward, so each connected shell is oriented outward by the sign of its
        # signed volume (a closed shell's volume does not depend on the origin; measured from the mesh centre).
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        count = len(uniq)
        rows = np.concatenate([welded_tris[:, 0], welded_tris[:, 1], welded_tris[:, 2]])
        cols = np.concatenate([welded_tris[:, 1], welded_tris[:, 2], welded_tris[:, 0]])
        graph = coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(count, count))
        _, label = connected_components(graph, directed=False)
        centre = pos.mean(axis=0)
        a0, b0, c0 = pos[idx[:, 0]] - centre, pos[idx[:, 1]] - centre, pos[idx[:, 2]] - centre
        volume = np.einsum('ij,ij->i', a0, np.cross(b0, c0))
        shell_volume = np.bincount(label[welded_tris[:, 0]], weights=volume, minlength=label.max() + 1)
        acc *= np.where(shell_volume < 0, -1., 1.)[label][:, None]
    welded = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
    return {'pos': pos, 'uv': uv, 'idx': idx, 'vnorm': welded[inverse].astype(np.float32),
            'material': p['material'], 'mesh': p['mesh'], 'primitive': p['primitive']}


def _combined(prims):
    verts, tris, base = [], [], 0
    for p in prims:
        verts.append(p['pos'])
        tris.append(p['idx'] + base)
        base += len(p['pos'])
    return np.concatenate(verts), np.concatenate(tris)


def _head_index(prims):
    return int(np.argmax([p['pos'][:, 2].max() for p in prims]))


def _nose(head, keep=None):
    """The most forward front-facing point at mid height of the head (Blender frame).

    keep: optional vertex mask of the head region (the top of a single-primitive mesh); None = all vertices.
    """
    pos, normal = head['pos'], head['vnorm']
    if keep is None:
        keep = np.ones(len(pos), bool)
    z0, z1 = pos[keep, 2].min(), pos[keep, 2].max()
    mid = keep & (pos[:, 2] >= z0 + 0.3 * (z1 - z0)) & (pos[:, 2] <= z0 + 0.7 * (z1 - z0))
    facing = -normal[:, 1]                                  # the front camera looks along +Y
    candidates = np.flatnonzero(mid & (facing > 0.8))
    if candidates.size == 0:
        raise ValueError('Could not find the nose: no front-facing point at mid height on the head')
    return pos[candidates[np.argmin(pos[candidates, 1])]].astype(np.float64)


def _surface(p, size):
    idx = p['idx'].ravel()
    corner_pos = p['pos'][idx].astype(np.float32)
    corner_uv = p['uv'][idx]
    corner_normal = p['vnorm'][idx]
    tris = np.arange(len(idx), dtype=np.int64).reshape(-1, 3)
    return core.texel_surface(corner_pos, tris, corner_uv, size, corner_normal)


# ---------------------------------------------------------------- view fitting


def _fit(mask, verts, tris, direction, silhouettes, up=None):
    """core.fit_panel with the mesh silhouette cached per direction (same arithmetic)."""
    key = (tuple(float(x) for x in direction), tuple(up) if up is not None else None)
    if key not in silhouettes:
        silhouettes[key] = core.silhouette(verts, tris, direction, up=up)
    sil, centre, sil_scale, lo, hi = silhouettes[key]
    x0, y0, x1, y1 = core.bbox(mask)
    scale = (y1 - y0) / float(hi[1] - lo[1])
    offset = np.array([(x0 + x1) / 2, (y0 + y1) / 2]) - (lo + hi) / 2 * scale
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


def background_masks(image, figure):
    """Background of one view: border-connected light region plus pockets between hair strands.

    Background-like pixels are light and unsaturated (min rgb >= 200, max - min <= 30). The
    background is every background-like region connected to the image border, plus every connected
    component of pocket pixels within BG_NEAR_PX of the figure outline or of another background
    component (the near-white pockets enclosed by strands). A pocket pixel must be background-like AND
    within BG_CLOSE per channel of the image's own background colour (median of the border pixels), so
    silver highlights and light cloth, which are light but not background coloured, survive. Components
    farther inside the figure stay character. Returns (background, pocket_pixels) where pocket_pixels
    counts the figure pixels that only the pocket rule removed.
    """
    from scipy import ndimage
    rgb = np.asarray(image, np.float32)[..., :3]
    lo, hi = rgb.min(axis=-1), rgb.max(axis=-1)
    like = (lo >= BG_MIN) & (hi - lo <= BG_RANGE)
    labels, count = ndimage.label(like)
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    reach = np.zeros(count + 1, bool)
    reach[border] = True
    reach[0] = False
    border_bg = reach[labels]
    edge = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    bg_colour = np.median(edge, axis=0)
    candidate = like & (np.abs(rgb - bg_colour).max(axis=-1) <= BG_CLOSE)
    clabels, ccount = ndimage.label(candidate)
    accepted = np.zeros(ccount + 1, bool)
    accepted[np.unique(clabels[border_bg & candidate])] = True
    accepted[0] = False
    outline = figure & ~core.erode(figure, 1)
    for _ in range(8):                                      # pockets next to pockets chain, bounded
        background = border_bg | accepted[clabels]
        near = ndimage.distance_transform_edt(~(outline | background)) <= BG_NEAR_PX
        found = np.unique(clabels[near & candidate])
        found = found[~accepted[found] & (found > 0)]
        if not len(found):
            break
        accepted[found] = True
    background = border_bg | accepted[clabels]
    return background, int((background & ~border_bg & figure).sum())


VIEW_INPUTS = (
    # (input name, view name, Blender direction name, may be mirrored)
    ('front_image', 'front', 'front', False),
    ('left_image', 'left', '+x', True),     # the character's left side is glTF +X
    ('back_image', 'back', 'back', False),
    ('right_image', 'right', '-x', True),   # the character's right side is glTF -X
)



def _fit_wardrobe_ring_polar(image, verts, tris, direction, up):
    """Register a dark open wearable without classifying its center as fabric."""
    from scipy import ndimage
    rgb=np.asarray(image,np.float32)
    dark=(rgb.mean(axis=2)<174)&((rgb[:,:,0]-rgb[:,:,2])>8)
    labels,_=ndimage.label(ndimage.binary_closing(dark,iterations=3))
    counts=np.bincount(labels.ravel()); counts[0]=0
    if not counts.max():raise ValueError('The polar belt reference has no leather ring')
    ring=labels==counts.argmax()
    reference_outline=ndimage.binary_fill_holes(ring)
    sil,center,scale,lo,hi=core.silhouette(verts,tris,direction,up=up)
    mesh_outline=ndimage.binary_fill_holes(sil)
    ref_hole=1.-float(ring.sum())/max(1,reference_outline.sum())
    geo_hole=1.-float(sil.sum())/max(1,mesh_outline.sum())
    if min(ref_hole,geo_hole)<.55 or abs(ref_hole-geo_hole)>.18:
        raise ValueError(f'Polar belt opening mismatch: reference {ref_hole:.2f}, mesh {geo_hole:.2f}')
    key=(tuple(float(x) for x in direction),tuple(up))
    zoom,offset,outline_iou=_fit(reference_outline,verts,tris,direction,{key:(mesh_outline,center,scale,lo,hi)},up=up)
    if outline_iou<.83:raise ValueError(f'Polar belt outer contour does not align ({outline_iou:.2f}, needs .83)')
    step=max(1,ring.shape[0]//256)
    py,px=np.mgrid[0:ring[::step,::step].shape[0],0:ring[::step,::step].shape[1]]
    ix=np.floor((((px+.5)*step-offset[0])/zoom-center[0])*scale+sil.shape[1]/2).astype(int)
    iy=np.floor((((py+.5)*step-offset[1])/zoom-center[1])*scale+sil.shape[0]/2).astype(int)
    valid=(ix>=0)&(ix<sil.shape[1])&(iy>=0)&(iy<sil.shape[0])
    predicted=np.zeros_like(valid);predicted[valid]=sil[iy[valid],ix[valid]]
    measured=ring[::step,::step]
    coverage=float((predicted&measured).sum())/max(1,predicted.sum())
    # Unlike outside silhouette IoU, this tests whether real mesh pixels
    # have an actual donor. Shading on the reference band can make it thicker
    # than the visible 3D edge; the separate closed-hole tests guard topology.
    if coverage<.60:raise ValueError(f'Polar belt real-source coverage {coverage:.2f} is below .60')
    print(f'Waist belt polar QA: outline={outline_iou:.3f} source={coverage:.3f} reference_hole={ref_hole:.3f} mesh_hole={geo_hole:.3f}',flush=True)
    return float(zoom),offset,float(outline_iou),ndimage.binary_erosion(ring,iterations=1),ring


def _fit_paired_sole_donor(mask, verts, tris, direction, up):
    """Recognize two sole silhouettes using the actual bottom-facing feet only."""
    from scipy import ndimage
    labels, count = ndimage.label(mask)
    if count < 2:
        return None
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    largest = np.argsort(areas)[-2:]
    total = int(mask.sum())
    if total < 128 or areas[largest].sum() < .98 * total or min(areas[largest]) < .30 * total:
        return None
    parts = [(labels == i) for i in largest]
    centers = [np.mean(np.argwhere(part), axis=0) for part in parts]
    if abs(centers[0][1] - centers[1][1]) < 1.25 * abs(centers[0][0] - centers[1][0]):
        return None
    z = verts[:,2]
    limit = float(z.min() + .04 * np.ptp(z))
    feet = tris[(z[tris] <= limit).all(axis=1)]
    if len(feet) < 16:
        return None
    keep, idx = np.unique(feet, return_inverse=True)
    vv, ff = verts[keep], idx.reshape(-1,3)
    matches=[]
    for roll in (up, tuple(-a for a in up)):
        scale, offset, iou = _fit(mask, vv, ff, direction, {}, up=roll)
        if iou < max(.72, PANEL_MIN_IOU):
            continue
        uv = core.view_coords(vv, direction, roll)
        raster, _, _ = core.rasterise(uv[:, :2]*scale+offset,uv[:,2],ff,mask.shape[1],mask.shape[0])
        silhouette = raster >= 0
        coverage = [float((part & silhouette).sum()/part.sum()) for part in parts]
        precision = float((mask & silhouette).sum()/max(1,silhouette.sum()))
        if min(coverage) < .82 or precision < .78:
            continue
        matches.append((iou,scale,offset,roll,limit,silhouette,coverage))
    return max(matches,key=lambda item:item[0]) if matches else None


def plan_views(images, verts, tris, part_mode="full_character", resolve_polar_up=False, figure_masks=None, allow_paired_soles=False):
    """Fit each separated view to the mesh silhouette. Directions are fixed by input.

    The side images are also tried mirrored; the better silhouette overlap is used and reported.
    Images of a different size are resampled to the front image size.
    """
    target = np.asarray(images.get('front_image', next(iter(images.values())))).shape[:2]
    silhouettes = {}
    views = []
    polar = (('top_image','top','top',False),('bottom_image','bottom','bottom',False))
    frames={'top':((0.,0.,-1.),(0.,1.,0.)), 'bottom':((0.,0.,1.),(0.,-1.,0.))}
    for key, name, direction_name, may_mirror in VIEW_INPUTS+polar:
        if key not in images:
            continue
        direction,up=frames[name] if name in frames else (core.DIRECTIONS[direction_name],None)
        image = np.asarray(images[key], np.float32)[..., :3]
        if image.shape[:2] != target:
            resized = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8)).resize(target[::-1], Image.BILINEAR)
            image = np.asarray(resized, np.float32)
        image = np.ascontiguousarray(image)
        if part_mode=='wardrobe_ring' and name in frames:
            scale,offset,iou,usable,mask=_fit_wardrobe_ring_polar(image,verts,tris,direction,up)
            views.append({'name':name,'input':key,'direction':direction,'up':up,'scale':scale,
                          'offset':np.asarray(offset,np.float64),'iou':iou,'mirrored':False,
                          'image':image,'mask':usable,'pocket_pixels':int(mask.size-mask.sum()),
                          'fit_strategy':'open_belt_outer_contour_and_source_coverage',
                          'background_pixels':int(mask.size-mask.sum())})
            continue
        explicit = (figure_masks or {}).get(key)
        if explicit is not None and explicit.shape != image.shape[:2]:
            raise ValueError(f'{key} figure mask dimensions differ from the reference')
        mask = core.panel_mask(image) if explicit is None else explicit
        background, pockets = background_masks(image, mask)
        usable = core.erode(mask, 3) & ~core.dilate(background, BG_HALO_PX)
        options = []
        for mirror in ((False, True) if may_mirror else (False,)):
            if mirror:
                img = np.ascontiguousarray(image[:, ::-1])
                msk = np.ascontiguousarray(mask[:, ::-1])
                use = np.ascontiguousarray(usable[:, ::-1])
            else:
                img, msk, use = image, mask, usable
            scale, offset, iou = _fit(msk, verts, tris, direction, silhouettes, up=up)
            options.append((iou, mirror, img, use, scale, offset))
        iou, mirror, img, use, scale, offset = max(options, key=lambda option: option[0])
        fit_strategy = 'complete_mesh'
        if resolve_polar_up and name in frames:
            # Resolve a camera roll of 180 degrees without mirroring anatomy.
            opposite_up = tuple(-x for x in up)
            roll_scale, roll_offset, roll_iou = _fit(mask, verts, tris, direction, silhouettes, up=opposite_up)
            if roll_iou > iou + 0.08:
                up = opposite_up
                iou, scale, offset = roll_iou, roll_scale, roll_offset
                fit_strategy = 'polar_roll_180'
        # An isolated fringe image cannot see the nape through the empty face.
        # Register the donor to the forward part, but keep the complete mesh for
        # visibility, occlusion, and projection. Never change other view fits.
        if part_mode == 'hair_only' and name == 'front' and iou < PANEL_MIN_IOU:
            front_depth = -verts[:, 1]
            extent = float(np.ptp(front_depth))
            centres = front_depth[tris].mean(axis=1)
            for ratio in (.40, .48, .55, .60, .65, .72):
                depth_cut = float(front_depth.min()) + extent * ratio
                kept = tris[centres >= depth_cut]
                if len(kept) < 16:
                    continue
                indices, inv = np.unique(kept.reshape(-1), return_inverse=True)
                alternate_scale, alternate_offset, alternate_iou = _fit(mask, verts[indices], inv.reshape(-1, 3),
                                                                       core.DIRECTIONS[direction_name], {})
                if alternate_iou > iou:
                    iou, scale, offset = alternate_iou, alternate_scale, alternate_offset
                    fit_strategy = 'isolated_front_depth'
        if iou < PANEL_MIN_IOU and allow_paired_soles and name == 'bottom' and part_mode == 'uncut_mpfb':
            fit = _fit_paired_sole_donor(mask, verts, tris, direction, frames['bottom'][1])
            if fit is not None:
                roi_iou, scale, offset, up, limit, sole_sil, coverage = fit
                views.append({'name':name,'input':key,'direction':direction,'up':up,
                              'scale':float(scale),'offset':np.asarray(offset,np.float64),
                              'iou':float(roi_iou),'full_body_iou':float(iou),'mirrored':False,
                              'image':img,'mask':use & sole_sil,'pocket_pixels':pockets,
                              'fit_strategy':'paired_sole_donor_only','donor_z_limit':limit,
                              'donor_region_silhouette':sole_sil,'sole_source_coverage':coverage,
                              'background_pixels':int(background.sum())})
                continue
        if iou < PANEL_MIN_IOU:
            raise ValueError(f'{key} fits the mesh only {iou:.2f} (needs {PANEL_MIN_IOU:.2f}); check that the '
                             f'image shows this view of the character')
        views.append({'name': name, 'input': key, 'direction': direction, 'up': up,
                      'scale': float(scale), 'offset': np.asarray(offset, np.float64), 'iou': float(iou),
                      'mirrored': bool(mirror), 'image': img, 'mask': use, 'pocket_pixels': pockets,
                      'fit_strategy': fit_strategy,
                      'background_pixels': int(background.sum())})
    return views


# ---------------------------------------------------------------- projection


def _sample(image, x, y):
    """Bilinear sample of an (H, W, >=3) float32 image at float pixel coordinates."""
    height, width = image.shape[:2]
    xs = np.clip(x - .5, 0, width - 1.001)
    ys = np.clip(y - .5, 0, height - 1.001)
    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    fx = (xs - x0)[:, None]
    fy = (ys - y0)[:, None]
    rgb = image[..., :3]
    top = rgb[y0, x0] * (1 - fx) + rgb[y0, x0 + 1] * fx
    bottom = rgb[y0 + 1, x0] * (1 - fx) + rgb[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bottom * fy


class _Depth:
    """Depth buffers of the input views, computed once over all triangles of all primitives."""

    def __init__(self, verts, tris):
        self.verts, self.tris, self.cache = verts, tris, {}

    def get(self, view):
        height, width = view['image'].shape[:2]
        off = view['offset']
        key = (tuple(float(x) for x in view['direction']), round(float(view['scale']), 9),
               round(float(off[0]), 6), round(float(off[1]), 6), width, height)
        if key not in self.cache:
            ids, _, zbuf = core.depth_buffer(self.verts, self.tris, view['direction'], view['scale'],
                                             off, width, height, view.get('up'))
            self.cache[key] = (zbuf.astype(np.float32), ids >= 0)
        return self.cache[key]


def _disk(radius):
    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    return x * x + y * y <= radius * radius + 1


def view_exposed_skin(view, skin_lab):
    """Real exposed skin of one view image (ear, nape, neck, cheek, bald scalp) as a soft (H, W) mask.

    Skin mask = Lab distance to the measured skin colour < EXPOSED_SKIN_LAB, or the same hue up to EXPOSED_SHADE darker, inside the figure. Thin dark lines are
    closed (EXPOSED_CLOSE_PX), then the mask is opened with a disk of EXPOSED_OPEN of the figure height (>= 2 px): only
    skin thicker than about twice that survives. Gaps and edges between hair strands are thin and are removed; ears,
    necks and cheeks are not. The result is softened by a 3 px box so the border is not a hard step.
    """
    from scipy import ndimage
    image, figure = view['image'], view['mask']
    ys = np.flatnonzero(figure.any(axis=1))
    height_px = int(ys[-1] - ys[0] + 1) if len(ys) else image.shape[0]
    skin = np.zeros(figure.shape, bool)
    for r in range(0, image.shape[0], 256):
        lab = rgb_to_lab(image[r:r + 256])
        d = np.linalg.norm(lab - skin_lab, axis=-1)
        hue = np.linalg.norm(lab[..., 1:] - skin_lab[1:], axis=-1)
        warm = (hue < EXPOSED_SKIN_HUE) & (lab[..., 0] >= skin_lab[0] - EXPOSED_SHADE)   # shaded skin (ear, under chin)
        skin[r:r + 256] = ((d < EXPOSED_SKIN_LAB) | warm) & figure[r:r + 256]
    skin = ndimage.binary_closing(skin, _disk(EXPOSED_CLOSE_PX))
    skin = ndimage.binary_opening(skin, _disk(max(2, int(round(EXPOSED_OPEN * height_px)))))
    return ndimage.uniform_filter(skin.astype(np.float32), 3, mode='constant')


def project_cpu(surface, verts, tris, views, sharpness, depth, reject=None, depth_tolerance=DEPTH_TOLERANCE,
                semantic_votes=False, signed_facing=False):
    """Project views; on the fixed TRELLIS hair mask accept semantic hair donors only.

    Rejected samples contribute neither colour, weight nor coverage. Missing or
    uncertain reference labels cannot license painting a marked hair surface.
    """
    hair_c = None
    if reject is not None:
        hair_c = reject['hair'][surface['covered']].astype(np.float32)
        stats = reject['stats']
        stats.setdefault('views', {})
        raw_coverage = np.zeros(int(surface['covered'].sum()))
    covered = surface['covered']
    pos = surface['positions'][covered].astype(np.float64)
    nrm = surface['normals'][covered].astype(np.float64)
    extent = float(np.ptp(verts, axis=0).max())
    n = len(pos)
    colour = np.zeros((n, 3))
    weight = np.zeros(n)
    coverage = np.zeros(n)
    best_hair = np.zeros(n) if semantic_votes else None
    best_skin = np.zeros(n) if semantic_votes else None
    for view in views:
        image = view['image']
        height, width = image.shape[:2]
        zbuf, _ = depth.get(view)
        direction = core.normalise(view['direction'])
        scale = float(view['scale'])
        off = view['offset']
        usable = view.get('mask')
        for start in range(0, n, CHUNK):
            end = min(n, start + CHUNK)
            p = pos[start:end]
            coords = core.view_coords(p, view['direction'], view.get('up'))
            x = coords[:, 0] * scale + off[0]
            y = coords[:, 1] * scale + off[1]
            inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
            xi = np.clip(x.astype(int), 0, width - 1)
            yi = np.clip(y.astype(int), 0, height - 1)
            nearest = np.full(len(p), np.inf)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nearest = np.minimum(nearest, zbuf[np.clip(yi + dy, 0, height - 1),
                                                       np.clip(xi + dx, 0, width - 1)])
            visible = inside & (coords[:, 2] <= nearest + depth_tolerance * extent)
            if usable is not None:
                visible &= usable[yi, xi]
            signed = nrm[start:end] @ direction
            facing = np.maximum(-signed, 0.) if signed_facing else np.abs(signed)
            w = np.where(visible, facing ** sharpness, 0.)
            if not w.any():
                continue
            sampled = _sample(image, x, y)
            if semantic_votes:
                best_hair[start:end] = np.maximum(best_hair[start:end],
                    np.where(visible & (facing >= .35), sampled[:, 0], 0.))
                best_skin[start:end] = np.maximum(best_skin[start:end],
                    np.where(visible & (facing >= .35), sampled[:, 1], 0.))
            keep = np.ones(len(p))
            if hair_c is not None:
                raw_coverage[start:end] = np.maximum(raw_coverage[start:end], np.where(visible, facing, 0.))
                rows = np.flatnonzero(visible & (hair_c[start:end] > 0.01))
                entry = stats['views'].setdefault(view['name'], {'hair_samples': 0, 'skinlike': 0,
                                                                    'kept_exposed_skin': 0, 'rejected': 0,
                                                                    'accepted_non_hair_samples': 0})
                if len(rows):
                    if 'parts' in view:
                        # Only confidently labelled reference hair may paint
                        # the fixed native hair region; colour is not the test.
                        part = _sample(view['parts'], x[rows], y[rows])
                        skinlike = (part[:, 0] < .65).astype(np.float32)
                    else:
                        skinlike = np.ones(len(rows))
                    # Image-space skin cannot override mesh-space hair: a neck/ear in
                    # the reference may project onto a different TRELLIS silhouette.
                    hair_rows = hair_c[start:end][rows]
                    factor = np.where((hair_rows >= .5) & (skinlike >= .5), 0., 1.)
                    factor = np.where(factor < REJECT_FLOOR, 0., factor)
                    keep[rows] = factor
                    skin_hit = (hair_rows >= 0.5) & (skinlike > 0.5)
                    entry['hair_samples'] += int(len(rows))
                    entry['skinlike'] += int(skin_hit.sum())
                    entry['rejected'] += int((factor < 0.5).sum())
                    entry['accepted_non_hair_samples'] += int((skin_hit & (factor > 0.)).sum())
            w = w * keep
            colour[start:end] += w[:, None] * sampled
            weight[start:end] += w
            coverage[start:end] = np.maximum(coverage[start:end], np.where(visible, facing, 0.) * keep)
    rgb = np.where(weight[:, None] > 0, colour / np.maximum(weight, 1e-9)[:, None], 0)
    if semantic_votes:
        rgb[:, 0] = best_hair
        rgb[:, 1] = best_skin
    if reject is not None:
        reject['stats']['raw_coverage'] = core._scatter(surface['covered'], raw_coverage.astype(np.float32), 0.)
    return (core._scatter(covered, rgb.astype(np.float32), 0.),
            core._scatter(covered, weight.astype(np.float32), 0.),
            core._scatter(covered, coverage.astype(np.float32), 0.))


class _Projector:
    def __init__(self, verts, tris, sharpness, backend):
        self.verts, self.tris, self.sharpness = verts, tris, sharpness
        self.backend = backend
        self.depth = _Depth(verts, tris)
        self.cuda_depth = {}
        self.notes = []

    def __call__(self, surface, views, reject=None):
        if reject is not None:                                  # the skin rejection is CPU only
            return project_cpu(surface, self.verts, self.tris, views, self.sharpness, self.depth, reject)
        if self.backend == 'cuda':
            try:
                from . import projection_cuda
                return projection_cuda.project_views(surface, self.verts, self.tris, views, self.sharpness,
                                                     depth_cache=self.cuda_depth)
            except Exception as error:  # keep the run going on CPU
                self.backend = 'cpu'
                self.notes.append(f'CUDA projection failed ({error}); the rest of the run used CPU')
        return project_cpu(surface, self.verts, self.tris, views, self.sharpness, self.depth)


def detect_backend():
    try:
        import torch
        if torch.cuda.is_available():
            return 'cuda'
    except Exception:
        pass
    return 'cpu'


# ---------------------------------------------------------------- native atlas


def _target_size(model, binary, prim, texture_size):
    """Atlas size of a target primitive: texture_size if > 0, else its own atlas, else DEFAULT_ATLAS."""
    pbr = model['materials'][prim['material']].get('pbrMetallicRoughness', {})
    atlas = DEFAULT_ATLAS
    if pbr.get('baseColorTexture') is not None:
        width, height = glb_io.texture_dims(model, binary, pbr['baseColorTexture']['index'])
        if width != height:
            raise ValueError('Atlases must be square')
        atlas = width
    return int(texture_size) if texture_size else atlas


def _grey_native(size):
    """No texture and no texture_source: grey native colour, roughness GREY_ROUGHNESS, metallic 0."""
    return {'base': np.full((size, size, 3), GREY_BASE, np.float32),
            'R': np.full((size, size), 255., np.float32),
            'G': np.full((size, size), 255. * GREY_ROUGHNESS, np.float32),
            'B': np.zeros((size, size), np.float32), 'size': size, 'atlas_size': size, 'mode': 'grey'}


def _native(model, binary, prim, size):
    """The target's own atlas resampled to size (mode 'target'), or the grey fallback when it has no base colour texture."""
    material = model['materials'][prim['material']]
    pbr = material.get('pbrMetallicRoughness', {})
    info = pbr.get('baseColorTexture')
    if info is None:
        return _grey_native(size)
    if info.get('texCoord', 0) != 0:
        raise ValueError('Base colour UVs must be TEXCOORD_0')
    base_image = glb_io.decode_texture(model, binary, info['index']).convert('RGB')
    if base_image.width != base_image.height:
        raise ValueError('Atlases must be square')
    atlas_size = base_image.width
    if size != atlas_size:
        base_image = base_image.resize((size, size), Image.LANCZOS)
    factor = np.asarray(pbr.get('baseColorFactor', [1, 1, 1, 1]), np.float32)
    base = np.asarray(base_image, np.float32) * factor[:3]
    rough = float(pbr.get('roughnessFactor', 1.0))
    metal = float(pbr.get('metallicFactor', 1.0))
    mr_info = pbr.get('metallicRoughnessTexture')
    if mr_info is not None:
        mr_image = glb_io.decode_texture(model, binary, mr_info['index']).convert('RGB')
        if mr_image.size != (size, size):
            mr_image = mr_image.resize((size, size), Image.BILINEAR)
        mr = np.asarray(mr_image, np.float32)
        red, green, blue = mr[..., 0], mr[..., 1] * rough, mr[..., 2] * metal
    else:
        red = np.full((size, size), 255., np.float32)
        green = np.full((size, size), 255. * rough, np.float32)
        blue = np.full((size, size), 255. * metal, np.float32)
    return {'base': np.clip(base, 0, 255), 'R': red, 'G': np.clip(green, 0, 255),
            'B': np.clip(blue, 0, 255), 'size': size, 'atlas_size': atlas_size, 'mode': 'target'}


# ---------------------------------------------------------------- texture source (re-meshed target)


def _closest_bary(p, a, b, c):
    """Barycentric coordinates (N, 3) of the point of triangle (a, b, c) closest to p.

    Ericson's closest-point-on-triangle, vectorised: every row takes the first region test that matches.
    Degenerate triangles fall back to the first corner.
    """
    n = len(p)
    out = np.zeros((n, 3))
    done = np.zeros(n, bool)
    zeros, ones = np.zeros(n), np.ones(n)

    def put(mask, bary):
        nonlocal done
        take = mask & ~done
        out[take] = bary[take]
        done |= take

    def ratio(num, den):
        ok = np.abs(den) > 1e-30
        return np.where(ok, num / np.where(ok, den, 1.), 0.)

    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    put((d1 <= 0) & (d2 <= 0), np.stack([ones, zeros, zeros], 1))
    put((d3 >= 0) & (d4 <= d3), np.stack([zeros, ones, zeros], 1))
    v = ratio(d1, d1 - d3)
    put((vc <= 0) & (d1 >= 0) & (d3 <= 0), np.stack([1 - v, v, zeros], 1))
    put((d6 >= 0) & (d5 <= d6), np.stack([zeros, zeros, ones], 1))
    w = ratio(d2, d2 - d6)
    put((vb <= 0) & (d2 >= 0) & (d6 <= 0), np.stack([1 - w, zeros, w], 1))
    w2 = ratio(d4 - d3, (d4 - d3) + (d5 - d6))
    put((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), np.stack([zeros, 1 - w2, w2], 1))
    denom = ratio(ones, va + vb + vc)
    v3, w3 = vb * denom, vc * denom
    put(np.ones(n, bool), np.stack([1 - v3 - w3, v3, w3], 1))
    return out


def _bilinear(image, uv):
    """Bilinear sample of an (H, W, 3) uint8 atlas at glTF uv (repeat wrap; row 0 is v = 0). Returns float32 (N, 3)."""
    height, width = image.shape[:2]
    x = np.clip((uv[:, 0] % 1.) * width - .5, 0, width - 1.)
    y = np.clip((uv[:, 1] % 1.) * height - .5, 0, height - 1.)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    fx = (x - x0).astype(np.float32)[:, None]
    fy = (y - y0).astype(np.float32)[:, None]
    top = image[y0, x0].astype(np.float32) * (1 - fx) + image[y0, x1].astype(np.float32) * fx
    bottom = image[y1, x0].astype(np.float32) * (1 - fx) + image[y1, x1].astype(np.float32) * fx
    return top * (1 - fy) + bottom * fy


def _source_has_textures(raw):
    """True when the texture source has a base colour texture on at least one triangle primitive with UVs."""
    model, binary = glb_io.read_glb(raw)
    for mesh in model.get('meshes', []):
        for prim in mesh.get('primitives', []):
            mat = prim.get('material')
            if mat is None or 'TEXCOORD_0' not in prim.get('attributes', {}):
                continue
            if model['materials'][mat].get('pbrMetallicRoughness', {}).get('baseColorTexture') is not None:
                return True
    return False


class _SourceMaterial:
    """One primitive of the texture source: base colour and metallic-roughness, with the glTF factors applied."""

    def __init__(self, model, binary, index, has_uv):
        pbr = model['materials'][index].get('pbrMetallicRoughness', {})
        self.base_factor = np.asarray(pbr.get('baseColorFactor', [1, 1, 1, 1]), np.float32)[:3]
        self.rough = float(pbr.get('roughnessFactor', 1.0))
        self.metal = float(pbr.get('metallicFactor', 1.0))
        self.base = None
        info = pbr.get('baseColorTexture')
        if info is not None and has_uv:
            if info.get('texCoord', 0) != 0:
                raise ValueError('texture_source base colour UVs must be TEXCOORD_0')
            self.base = np.asarray(glb_io.decode_texture(model, binary, info['index']).convert('RGB'))
        self.mr = None
        info = pbr.get('metallicRoughnessTexture')
        if info is not None and has_uv:
            if info.get('texCoord', 0) != 0:
                raise ValueError('texture_source metallic-roughness UVs must be TEXCOORD_0')
            self.mr = np.asarray(glb_io.decode_texture(model, binary, info['index']).convert('RGB'))

    def sample(self, uv):
        """(base colour, metallic-roughness) 0..255 float32 (N, 3) at glTF uv (N, 2), as _native builds them."""
        n = len(uv)
        if self.base is None:
            base = np.broadcast_to(self.base_factor * 255., (n, 3)).astype(np.float32)
        else:
            base = _bilinear(self.base, uv) * self.base_factor
        if self.mr is None:
            mr = np.broadcast_to(np.array([255., 255. * self.rough, 255. * self.metal], np.float32), (n, 3))
        else:
            mr = _bilinear(self.mr, uv) * np.array([1., self.rough, self.metal], np.float32)
        return np.clip(base, 0, 255).astype(np.float32), np.clip(mr, 0, 255).astype(np.float32)


class _TextureSource:
    """The original textured mesh (Stage 7 merged GLB) as a colour source for a re-meshed target.

    A target texel takes the source surface point nearest to it in 3D: the SOURCE_NEAREST nearest source vertices
    (KD-tree), then the closest point on the triangles around them (all primitives of the source are one set). The
    source colour is read at that point's UV. Both meshes are in the same world space, so the glTF transforms are
    applied the same way. Searching only the triangles of the single nearest vertex is not enough on coarse meshes
    (a flat face's centre can have its nearest corner touch only the wrong triangle), hence several vertices.
    """

    def __init__(self, raw):
        from scipy.spatial import cKDTree
        model, binary = glb_io.read_glb(raw)
        prims = glb_io.primitives(model, binary, normals=False, strict=False)
        if not prims:
            raise ValueError('texture_source contains no triangle mesh')
        pos, uv, tri, owner, self.materials = [], [], [], [], []
        base = 0
        self.head_owner = int(np.argmax([p['world'][:, 1].max() for p in prims]))
        self.separate_head = len(prims) > 1
        self.head_bottom = float(prims[self.head_owner]['world'][:, 1].min())
        self.head_height = float(np.ptp(prims[self.head_owner]['world'][:, 1]))
        for j in range(len(prims)):
            p = prims[j]
            prims[j] = None
            pos.append(p['world'][:, [0, 2, 1]] * np.array([1., -1., 1.]))
            uv.append(p['uv'].astype(np.float32) if p['uv'] is not None
                      else np.zeros((len(p['world']), 2), np.float32))
            tri.append((p['indices'] + base).astype(np.int32))
            owner.append(np.full(len(p['indices']), j, np.int16))
            self.materials.append(_SourceMaterial(model, binary, p['material'], p['uv'] is not None))
            base += len(p['world'])
            del p
        del prims, model, binary
        self.pos = np.concatenate(pos)
        self.uv = np.concatenate(uv)
        self.tri = np.concatenate(tri)
        self.tri_owner = np.concatenate(owner)
        del pos, uv, tri, owner
        self.triangles, self.vertices = int(len(self.tri)), int(len(self.pos))
        flat = self.tri.reshape(-1)
        self.counts = np.bincount(flat, minlength=len(self.pos))
        self.start = np.concatenate([[0], np.cumsum(self.counts)[:-1]]).astype(np.int64)
        order = np.argsort(flat, kind='stable')
        self.corner_tri = (order // 3).astype(np.int32)
        del order, flat
        self.used = np.flatnonzero(self.counts)
        self.tree = cKDTree(self.pos[self.used])

    def locate(self, points):
        """For each point: distance to the source surface (world units), the nearest source triangle and its glTF uv."""
        n = len(points)
        dist = np.empty(n)
        tri_out = np.empty(n, np.int64)
        uv_out = np.empty((n, 2))
        k = min(SOURCE_NEAREST, len(self.used))
        for s in range(0, n, SOURCE_LOCATE_CHUNK):
            p = points[s:s + SOURCE_LOCATE_CHUNK]
            m = len(p)
            _, near = self.tree.query(p, k=k)
            vi = self.used[np.asarray(near).reshape(-1)]
            deg = self.counts[vi]
            pair_q = np.repeat(np.repeat(np.arange(m), k), deg)
            within = np.arange(int(deg.sum())) - np.repeat(np.cumsum(deg) - deg, deg)
            tri = self.corner_tri[np.repeat(self.start[vi], deg) + within].astype(np.int64)
            corners = self.tri[tri]
            a, b, c = self.pos[corners[:, 0]], self.pos[corners[:, 1]], self.pos[corners[:, 2]]
            pts = p[pair_q]
            bary = _closest_bary(pts, a, b, c)
            closest = bary[:, 0:1] * a + bary[:, 1:2] * b + bary[:, 2:3] * c
            d2 = ((pts - closest) ** 2).sum(1)
            order = np.lexsort((d2, pair_q))                     # per query: the closest candidate triangle
            ordered = pair_q[order]
            first = np.ones(len(order), bool)
            first[1:] = ordered[1:] != ordered[:-1]
            pick = order[first]                                  # one entry per query, in query order
            dist[s:s + m] = np.sqrt(d2[pick])
            tri_out[s:s + m] = tri[pick]
            uv_out[s:s + m] = (bary[pick][:, :, None] * self.uv[corners[pick]]).sum(axis=1)
        return dist, tri_out, uv_out

    def transfer(self, points):
        """(distance, base colour, metallic-roughness) of the source at each point; colours 0..255, float32 (N, 3)."""
        dist, tri, uv = self.locate(points)
        owner = self.tri_owner[tri]
        n = len(points)
        base = np.empty((n, 3), np.float32)
        mr = np.empty((n, 3), np.float32)
        for j, material in enumerate(self.materials):
            sel = np.flatnonzero(owner == j)
            if sel.size:
                base[sel], mr[sel] = material.sample(uv[sel])
        return dist, base, mr, (owner == self.head_owner) if self.separate_head else None


def _native_from_source(surface, source, size, height_world):
    """Native atlas of a target primitive copied from the texture source (mode 'source').

    Every covered texel gets the source colour at its nearest source surface point. Uncovered texels of the base colour
    are padded (push-pull) so the detail of the native high-pass does not see zeros at island edges. The transfer
    distances are reported as a percentage of the mesh height.
    """
    covered = surface['covered']
    pts = surface['positions'][covered].astype(np.float64)
    if len(pts) == 0:
        raise ValueError('The target primitive has no texels to paint')
    dist, base, mr, head_region = source.transfer(pts)
    rel = dist / height_world
    stats = {'texels': int(len(pts)), 'median_pct': round(100 * float(np.median(rel)), 3),
             'p95_pct': round(100 * float(np.percentile(rel, 95)), 3),
             'max_pct': round(100 * float(rel.max()), 3)}
    if stats['median_pct'] > 100 * SOURCE_MAX_MEDIAN:
        raise ValueError(f"texture_source does not line up with model_3d: the median texel is "
                         f"{stats['median_pct']:.1f} % of the mesh height from the source surface (limit "
                         f"{100 * SOURCE_MAX_MEDIAN:.0f} %). Both meshes must share one world space.")
    atlas = np.zeros((size, size, 3), np.float32)
    atlas[covered] = base
    atlas = core.push_pull(atlas, covered)
    channels = {}
    for k, name in enumerate(('R', 'G', 'B')):
        channel = np.zeros((size, size), np.float32)
        channel[covered] = mr[:, k]
        channels[name] = channel
    return {'base': np.clip(atlas, 0, 255), 'R': channels['R'], 'G': channels['G'], 'B': channels['B'],
            'size': size, 'atlas_size': size, 'mode': 'source', 'transfer': stats,
            'distance_pct': (100 * rel).astype(np.float32),
            'head_region': None if head_region is None else core._scatter(covered, head_region, False)}


# ---------------------------------------------------------------- native colour match


def match_native(native, projected, coverage, covered, min_samples=64, max_samples=12000):
    """Native colours moved toward the reference palette (v1 native_colour_match idea, one class).

    Pairs: texels both well covered by the projection and native. Lab clusters of the native
    colours get a median offset; uncovered texels take the offset of their nearest cluster,
    weighted by distance. Colours far from every cluster keep their own colour.
    """
    report = {'samples': 0, 'clusters': 0, 'applied': False, 'changed_texels': 0}
    pairs = covered & (coverage >= NATIVE_HI)
    ids = np.flatnonzero(pairs)
    report['samples'] = int(len(ids))
    if len(ids) < min_samples:
        return native, report
    flat_native = native.reshape(-1, 3)
    flat_projected = projected.reshape(-1, 3)
    step = max(1, len(ids) // max_samples)
    sub = ids[::step]
    src_sub = rgb_to_lab(flat_native[sub])
    dst_sub = rgb_to_lab(flat_projected[sub])
    centres = [np.median(src_sub, axis=0)]
    for _ in range(7):
        d2 = ((src_sub[:, None, :] - np.asarray(centres)[None]) ** 2).sum(-1).min(axis=1)
        if d2.max() < 18 ** 2:
            break
        centres.append(src_sub[np.argmax(d2)])
    centres = np.asarray(centres, np.float32)
    for _ in range(5):
        assign = np.argmin(((src_sub[:, None, :] - centres[None]) ** 2).sum(-1), axis=1)
        for i in range(len(centres)):
            if np.any(assign == i):
                centres[i] = np.median(src_sub[assign == i], axis=0)
    d2_sub = ((src_sub[:, None, :] - centres[None]) ** 2).sum(-1)
    weights = np.exp(-d2_sub / (2 * 18 ** 2))
    offsets = np.zeros_like(centres)
    supported = np.zeros(len(centres), bool)
    for i in range(len(centres)):
        chosen = weights[:, i] > .5
        if chosen.sum() < min_samples // 4:
            continue
        delta = dst_sub[chosen] - src_sub[chosen]
        median = np.median(delta, axis=0)
        residual = np.linalg.norm(delta - median, axis=1)
        clean = residual <= max(8., float(np.percentile(residual, 75)))
        offsets[i] = np.clip(np.median(delta[clean], axis=0), [-40, -32, -32], [40, 32, 32])
        supported[i] = True
    report['clusters'] = int(supported.sum())
    if not supported.any():
        return native, report
    matched = native.copy()
    flat_out = matched.reshape(-1, 3)
    targets = np.flatnonzero(covered.ravel())
    changed = 0
    for start in range(0, len(targets), 200000):
        idx = targets[start:start + 200000]
        lab = rgb_to_lab(flat_native[idx])
        d2 = ((lab[:, None, :] - centres[None]) ** 2).sum(-1)
        w = np.exp(-d2 / (2 * 18 ** 2)) * supported
        confidence = np.clip(w.max(axis=1) * 2, 0, 1)
        offset = (w @ offsets) / np.maximum(w.sum(axis=1, keepdims=True), 1e-8)
        rgb = lab_to_rgb(lab + offset * confidence[:, None])
        change = confidence > .001
        flat_out[idx[change]] = rgb[change]
        changed += int(change.sum())
    report.update({'applied': True, 'changed_texels': changed,
                   'offsetsLab': [[round(float(v), 2) for v in row] for row in offsets[supported]]})
    return matched, report


# ---------------------------------------------------------------- hidden-texel fill


class _PaintedSurface:
    """Painted texels (coverage >= NATIVE_HI) of all primitives as a 3D colour source.

    Two lookups on the same sources: the distance to the nearest painted surface (a KD-tree over one
    point per SPATIAL_CELL voxel) and the colour of the painted surface around a point (core.spatial_fill's
    voxel push-pull, a grid cell of at most SPATIAL_GRID_CELL of the mesh height; built once, queried in chunks).
    """

    def __init__(self, stages, verts, height_world, only_hair=False):
        from scipy.spatial import cKDTree
        lo = verts.min(axis=0).astype(np.float64) - 1e-6
        extent = float((verts.max(axis=0) - lo).max())
        res = 64
        while res < 256 and extent * 1.01 / res > SPATIAL_GRID_CELL * height_world:
            res *= 2
        self.lo, self.size, self.res = lo, extent * 1.01, res
        csum = np.zeros((res ** 3, 3), np.float32)
        wsum = np.zeros(res ** 3, np.float32)
        voxel = SPATIAL_CELL * height_world
        keys, sums, counts = [], [], []
        self.sources = 0
        for st in stages.values():
            covered = st['covered']
            keep = st['coverage'][covered] >= NATIVE_HI
            if only_hair:                                       # painted hair texels only (head primitive)
                if st.get('hair') is None:
                    continue
                if st.get('hair_rgb') is None:
                    continue
                keep = st['hair_coverage'][covered] >= NATIVE_HI
                keep &= st['hair'][covered] >= 0.5
            pts = st['pos_c'][keep].astype(np.float64)
            col = st['hair_rgb' if only_hair else 'rgb'][covered][keep]
            self.sources += len(pts)
            if not len(pts):
                continue
            idx = np.clip(((pts - lo) / self.size * res).astype(np.int64), 0, res - 1)
            flat = (idx[:, 0] * res + idx[:, 1]) * res + idx[:, 2]
            for k in range(3):
                csum[:, k] += np.bincount(flat, weights=col[:, k], minlength=res ** 3).astype(np.float32)
            wsum += np.bincount(flat, minlength=res ** 3).astype(np.float32)
            cell = np.floor((pts - lo) / voxel).astype(np.int64)
            key = (cell[:, 0] * 1000003 + cell[:, 1]) * 1000003 + cell[:, 2]
            uniq, inverse = np.unique(key, return_inverse=True)
            inverse = inverse.reshape(-1)
            keys.append(uniq)
            sums.append(np.stack([np.bincount(inverse, weights=pts[:, k], minlength=len(uniq)) for k in range(3)], 1))
            counts.append(np.bincount(inverse, minlength=len(uniq)).astype(np.float64))
            del pts, col, idx, flat, cell, key, inverse
        self.tree = None
        if self.sources:
            key = np.concatenate(keys)
            uniq, inverse = np.unique(key, return_inverse=True)
            inverse = inverse.reshape(-1)
            total = np.concatenate(sums)
            n = np.bincount(inverse, weights=np.concatenate(counts), minlength=len(uniq))
            centre = np.stack([np.bincount(inverse, weights=total[:, k], minlength=len(uniq)) for k in range(3)], 1)
            self.tree = cKDTree(centre / n[:, None])
            self.voxels = int(len(uniq))
            levels = [(csum.reshape(res, res, res, 3), wsum.reshape(res, res, res))]
            r = res
            while r > 1:
                c, w = levels[-1]
                r //= 2
                levels.append((c.reshape(r, 2, r, 2, r, 2, 3).sum(axis=(1, 3, 5)),
                               w.reshape(r, 2, r, 2, r, 2).sum(axis=(1, 3, 5))))
            c, w = levels[-1]
            filled = c / np.maximum(w, 1e-9)[..., None]
            for c, w in reversed(levels[:-1]):
                up = core._blur3(np.repeat(np.repeat(np.repeat(filled, 2, 0), 2, 1), 2, 2))
                filled = np.where((w > 0)[..., None], c / np.maximum(w, 1e-9)[..., None], up)
            self.grid = core._blur3(filled).astype(np.float32)
        del csum, wsum

    def distance(self, points):
        """3D distance of each point to the nearest painted texel (voxel centroid), world units."""
        return self.tree.query(points.astype(np.float64))[0]

    def colour(self, points):
        out = np.empty((len(points), 3), np.float32)
        for start in range(0, len(points), SPATIAL_QUERY_CHUNK):
            q = (points[start:start + SPATIAL_QUERY_CHUNK].astype(np.float64) - self.lo) / self.size
            out[start:start + SPATIAL_QUERY_CHUNK] = core._trilinear(self.grid, q)
        return out


def _lstar(rgb):
    """CIE L* of an (H, W, 3) sRGB atlas, row chunks to bound memory."""
    out = np.empty(rgb.shape[:2], np.float32)
    for r in range(0, rgb.shape[0], 256):
        out[r:r + 256] = rgb_to_lab(rgb[r:r + 256])[..., 0]
    return out


def hidden_fill(st, matched, source, height_world, hair_source=None):
    """Fallback colour for texels the views do not see well.

    Blend by the 3D distance d to the nearest painted texel: d <= SPATIAL_NEAR * height -> the colour of the
    painted surface around the texel; d >= SPATIAL_FAR * height -> the colour-matched native colour (matched);
    smoothstep in between. The spatial weight is multiplied by 1 - smoothstep(native metallic, 96, 160), so metal
    keeps the matched native colour. The spatial colour carries the native high-pass L* (native L* minus its blur,
    the normal-map blur), so filled areas keep the mesh's surface detail.
    Hair texels (st['hair'] >= 0.5, head primitive) take the spatial colour from painted HAIR texels only
    (hair_source), so a hidden strand never gets skin spread onto it from the face, ears or neck nearby.
    Returns (fallback atlas, spatial blend weight atlas, report numbers).
    """
    covered = st['covered']
    weight = np.zeros(covered.shape, np.float32)
    info = {'hidden_texels': 0, 'mean_spatial_weight': 0., 'hidden_hair_texels': 0}
    hidden = st['coverage'][covered] < NATIVE_HI
    info['hidden_texels'] = int(hidden.sum())
    if not hidden.any() or (source.tree is None and (hair_source is None or hair_source.tree is None)):
        return matched, weight, info
    flat_ids = np.flatnonzero(covered.ravel())[hidden]
    pts = st['pos_c'][hidden]
    is_hair = np.zeros(len(flat_ids), bool)
    if st.get('hair') is not None:
        is_hair = st['hair'].reshape(-1)[flat_ids] >= 0.5
    info['hidden_hair_texels'] = int(is_hair.sum())
    d = np.full(len(flat_ids), np.inf)
    for mask, src in ((is_hair, hair_source), (~is_hair, source)):
        if src is not None and src.tree is not None and mask.any():
            d[mask] = src.distance(pts[mask])
    if st['native'].get('mode') == 'grey':
        # No native colour to fall back to: hidden texels take the spatial fill only (wherever painted surface exists).
        s = np.isfinite(d).astype(np.float32)
    else:
        s = (1. - core.smoothstep(d, SPATIAL_NEAR * height_world, SPATIAL_FAR * height_world)).astype(np.float32)
        # Confirmed hair must not fade back to a skin-contaminated native fallback
        # merely because the nearest clean painted strand is farther away.
        s[is_hair & np.isfinite(d)] = 1.
    metal = st['native']['B'].reshape(-1)[flat_ids]
    s *= (1. - core.smoothstep(metal, METAL_LO, METAL_HI)).astype(np.float32)
    s[is_hair & np.isfinite(d)] = 1.
    use = s > 0
    out = matched.copy()
    if use.any():
        flat = out.reshape(-1, 3)
        ids = flat_ids[use]
        spatial = np.zeros((int(use.sum()), 3), np.float32)
        in_hair = is_hair[use]
        for mask, src in ((in_hair, hair_source), (~in_hair, source)):
            if src is not None and src.tree is not None and mask.any():
                spatial[mask] = src.colour(pts[use][mask])
        lstar = _lstar(st['native']['base'])
        detail = (lstar - _blur(lstar)).reshape(-1)[ids]
        # The native high pass can contain the very neck/ear outlines being
        # removed. Repaired hair uses clean donor colour, not that contamination.
        detail[in_hair] = 0.
        del lstar
        lab = rgb_to_lab(spatial)
        lab[:, 0] = np.clip(lab[:, 0] + detail, 0., 100.)
        spatial = lab_to_rgb(lab)
        flat[ids] = s[use, None] * spatial + (1. - s[use, None]) * flat[ids]
        weight.reshape(-1)[ids] = s[use]
    info['mean_spatial_weight'] = round(float(s.mean()), 4)
    return out, weight, info


# ---------------------------------------------------------------- detail normal map


def _box(a, radius, axis):
    a = np.moveaxis(a, axis, 0)
    n = a.shape[0]
    padded = np.concatenate([np.repeat(a[:1], radius, 0), a, np.repeat(a[-1:], radius, 0)], axis=0)
    cs = np.cumsum(padded, axis=0, dtype=np.float64)
    cs = np.concatenate([np.zeros((1,) + cs.shape[1:]), cs], axis=0)
    out = (cs[2 * radius + 1:2 * radius + 1 + n] - cs[:n]) / (2 * radius + 1)
    return np.moveaxis(out.astype(np.float32), 0, axis)


def _blur(a, radius=BLUR_RADIUS):
    """Three box passes per axis: a Gaussian of sigma ~4.5 texels, deterministic, numpy only."""
    out = a
    for _ in range(3):
        out = _box(_box(out, radius, 0), radius, 1)
    return out


def _gradient_cols(h, covered):
    """Per-texel difference along columns. Only pairs of covered texels contribute; else 0."""
    vf = np.zeros(covered.shape, bool)
    vf[:, :-1] = covered[:, :-1] & covered[:, 1:]
    df = np.zeros(h.shape, np.float32)
    df[:, :-1] = h[:, 1:] - h[:, :-1]
    vb = np.zeros(covered.shape, bool)
    vb[:, 1:] = vf[:, :-1]
    db = np.zeros(h.shape, np.float32)
    db[:, 1:] = df[:, :-1]
    total = np.where(vf, df, 0.) + np.where(vb, db, 0.)
    count = vf.astype(np.float32) + vb.astype(np.float32)
    return total / np.maximum(count, 1.)


def normal_map(albedo, covered, k):
    """Tangent-space normal map (glTF convention, RGB = n * 0.5 + 0.5) from the painted albedo."""
    lum = 0.299 * albedo[..., 0] + 0.587 * albedo[..., 1] + 0.114 * albedo[..., 2]
    height = (lum - _blur(lum)) / HEIGHT_UNIT_LEVELS
    gu = _gradient_cols(height, covered)
    gv = _gradient_cols(np.ascontiguousarray(height.T), np.ascontiguousarray(covered.T)).T
    nx = -k * gu                                            # v grows with the image row
    ny = -k * np.ascontiguousarray(gv)
    inv = 1. / np.sqrt(nx * nx + ny * ny + 1.)
    n = np.stack([nx * inv, ny * inv, inv], axis=-1)
    rgb = np.clip(np.floor((n * 0.5 + 0.5) * 255. + 0.5), 0, 255).astype(np.uint8)
    rgb[~covered] = (128, 128, 255)
    return rgb


# ---------------------------------------------------------------- helpers


def _png(array):
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(array, np.uint8)).save(buffer, format='PNG')
    return buffer.getvalue()




def mpfb_manual_fit(raw, settings):
    """Apply an optional adjustment to the fitted body around its center at foot level."""
    limits = {'size': 8., 'width': 8., 'height': 8., 'x': 30., 'y': 30., 'z': 30.}
    if not isinstance(settings, dict) or settings.keys() - limits.keys():
        raise ValueError('Mesh fit adjustments must use size, width, height, x, y and z')
    for key, value in settings.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not -limits[key] <= value <= limits[key]:
            raise ValueError(f'Mesh fit adjustment {key} must be between {-limits[key]} and {limits[key]}')
    if not any(settings.values()):
        return raw
    model, binary = glb_io.read_glb(raw)
    primitive = glb_io.primitives(model, binary)[0]
    lo, hi = primitive['world'].min(axis=0), primitive['world'].max(axis=0)
    anchor = (lo + hi) * .5
    anchor[1] = lo[1]
    uniform = 1. + settings.get('size', 0.) / 100.
    scale = uniform * np.array([1. + settings.get('width', 0.) / 100.,
                                1. + settings.get('height', 0.) / 100., 1.])
    shift = np.array([settings.get(axis, 0.) for axis in ('x', 'y', 'z')]) / 1000.
    scene = model['scenes'][model.get('scene', 0)]
    index = len(model['nodes'])
    model['nodes'].append({'name': 'Manual Stage 26 mesh adjustment', 'scale': scale.tolist(),
                           'translation': (anchor - scale * anchor + shift).tolist(),
                           'children': list(scene['nodes'])})
    scene['nodes'] = [index]
    return glb_io._write(model, binary, [])



def mpfb_refine_body_contours(raw, reference, left, left_mask, camera, chest_mask=None):
    """Fit the measured torso breadth/depth and visible arm bands, not individual characters."""
    from PIL import Image,ImageDraw
    from scipy import ndimage
    doc,blob=glb_io.read_glb(raw);g=glb_io.primitives(doc,blob)[0]
    geo=g['world'];tri=g['indices'].reshape(-1,3)
    pr=doc['meshes'][g['mesh']]['primitives'][g['primitive']]; attrs=pr['attributes']
    loc=glb_io.accessor(doc,blob,attrs['POSITION'])
    scale=float(camera['scale'])/4; O=(np.asarray(camera['offset'])-1.5)/4
    factor=np.linalg.lstsq(np.c_[loc,np.ones(len(loc))],geo,rcond=None)[0]
    F=float(factor[0,0]);skip=lambda why:(raw,{'status':'retained','reason':why})
    if F<=0 or np.max(np.abs(factor[:3]-np.eye(3)*F))>1e-5:return skip('Unrecognized registration.')
    def refmask(im,m=None):
        from PIL import Image
        if m is None:
            a=np.asarray(Image.fromarray(np.uint8(np.clip(im,0,255))).resize((1024,1024)),dtype=np.int16)
            b=np.r_[a[0],a[-1],a[:,0],a[:,-1]]
            bit=np.max(np.abs(a-np.median(b,axis=0)),2)>8
        else:
            a=np.array(m);a=a[...,0] if a.ndim==3 else a
            bit=np.asarray(Image.fromarray(np.uint8(np.clip(a,0,255))).resize((1024,1024),Image.Resampling.NEAREST))>127
        z,_=ndimage.label(ndimage.binary_closing(bit));c=np.bincount(z.ravel());c[0]=0
        return ndimage.binary_fill_holes(z==c.argmax())
    rf=refmask(reference);rs=refmask(left,left_mask)
    Y,X=np.where(rf);Y1,X1=np.where(rs);top,bottom=int(Y.min()),int(Y.max());H=bottom-top
    top1=int(Y1.min()); lateral=(X.min()+X.max())*.5
    if H<600 or abs((Y1.max()-top1)-H)>H*.04:return skip('Front and side do not match body scale.')
    side_scale=float(Y1.max()-top1)/np.ptp(geo[:,1])
    side_off=np.array([(X1.min()+X1.max())*.5+side_scale*(geo[:,2].min()+geo[:,2].max())*.5,top1+side_scale*geo[:,1].max()])
    def screen(v,plane):return v[:,:2]*[scale,-scale]+O if plane==0 else v[:,[2,1]]*[-side_scale,-side_scale]+side_off
    def raster(v,p):
        z=np.rint(screen(v,p)[tri]).astype(int)
        c=Image.new('1',(1024,1024));d=ImageDraw.Draw(c)
        for t in z:d.polygon([tuple(q) for q in t],fill=1)
        return np.asarray(c,dtype=bool)
    base=[raster(geo,0),raster(geo,1)]; ref=[rf,rs]
    oldn=np.cross(geo[tri[:,1]]-geo[tri[:,0]],geo[tri[:,2]]-geo[tri[:,0]])
    olda=np.linalg.norm(oldn,axis=1)
    sm=lambda x:np.clip(x,0,1)**2*(3-2*np.clip(x,0,1))
    def torso_edges(m,y,p):
        a=np.flatnonzero(m[y])
        if not len(a):return None
        r=np.split(a,np.flatnonzero(np.diff(a)>1)+1)
        if p==0:
            r=[q for q in r if abs(q.mean()-lateral)<.10*H and .075*H<len(q)<.30*H]
            if not r:return None
            a=min(r,key=lambda q:abs(q.mean()-lateral))
        return [a[0],a[-1]]
    def sect(m,x):
        w=np.flatnonzero(m[round(top+.12*H):round(top+.38*H),x])+round(top+.12*H)
        r=[q for q in np.split(w,np.flatnonzero(np.diff(w)>1)+1) if 3<len(q)<.115*H]
        if not r:return None
        a=max(r,key=len);return [a[0],a[-1]]
    current=geo.copy(); notes={}
    def valid(q):
        n=np.cross(q[tri[:,1]]-q[tri[:,0]],q[tri[:,2]]-q[tri[:,0]])
        a=np.linalg.norm(n,axis=1);tag=olda>1e-10
        return not np.any(tag&(((n*oldn).sum(1)<=0)|(a<.25*olda)|(a>3.0*olda)))
    def fit_section(phase,p,obs,calc,score_mask):
        nonlocal current
        if len(obs)<8:return
        xx=np.array([o[0] for o in obs]);baseline=np.array([o[1] for o in obs],float)
        goals=np.array([o[2] for o in obs],float)
        diff=np.clip(ndimage.gaussian_filter1d(goals-baseline,2,axis=0),-.033*H,.033*H)
        error=float(np.sqrt(np.mean((baseline-goals)**2)))
        for strength in (.92,.72,.52,.32,.18):
            can=calc(current,xx,baseline,diff,strength)
            if not valid(can):continue
            fresh=raster(can,p);raw=[score_mask(fresh,int(i)) for i in xx]
            if any(q is None for q in raw):continue
            err=float(np.sqrt(np.mean((np.array(raw)-goals)**2)))
            if err>error-.2:continue
            current=can;notes[phase]={'before_px':round(error,2),'after_px':round(err,2),'strength':strength,'sections':len(xx)};return
        notes[phase]={'before_px':round(error,2),'after_px':round(error,2),'status':'retained'}
    for p in (0,1):
        tp=top if p==0 else top1
        hh=H if p==0 else int(Y1.max()-top1)
        ys=np.arange(round(tp+.246*hh),round(tp+(.50 if p==0 else .582)*hh),3)
        bm=raster(current,p);obs=[]
        for y in ys:
            s,t=[torso_edges(m,y,p) for m in (bm,ref[p])]
            if s is not None and t is not None:obs.append((y,s,t))
        def torso(v,xx,e,d,a):
            q=v.copy(); uv=screen(v,p);Y=uv[:,1];X=uv[:,0]
            lo,hi=[np.interp(Y,xx,e[:,i]) for i in (0,1)]
            mix=np.clip((X-lo)/np.maximum(hi-lo,3),0,1)
            move=np.interp(Y,xx,d[:,0])*(1-mix)+np.interp(Y,xx,d[:,1])*mix
            fade=sm((Y-(tp+.220*hh))/(.036*hh))*sm(((tp+(.535 if p==0 else .621)*hh)-Y)/(.044*hh))
            if chest_mask is not None:fade*=1.-chest_mask
            if p==0:fade*=1-sm((abs(X-lateral)-.147*hh)/(.047*hh))
            q[:,0 if p==0 else 2]+=a*move*fade/(scale if p==0 else -side_scale)
            return q
        fit_section('front torso' if p==0 else 'side torso',p,obs,torso,lambda m,y:torso_edges(m,y,p))
    # Fit each arm's length separately before matching vertical section bands.
    # Measurements use a visible wrist-bearing band and the actual fingertip,
    # rather than moving the entire body to match a global aspect ratio.
    def reach_marks(m,sign):
        y0,y1=round(top+.14*H),round(top+.36*H)
        yy,xx=np.nonzero(m[y0:y1]); side=(xx-lateral)*sign>.30*H
        if not side.any():return None
        ex=int((xx[side]*sign).max()*sign);bands=[]
        for dist in range(round(.058*H),round(.111*H),2):
            x=ex-sign*dist
            band=sect(m,x)
            if band is not None:bands.append((band[1]-band[0],abs(dist-.082*H),x))
        if not bands:return None
        wrist=min(bands)[2]
        return np.array([(wrist-lateral)*sign,(ex-lateral)*sign],dtype=float)
    for sign in (-1,1):
        initial=raster(current,0)
        source,target=reach_marks(initial,sign),reach_marks(rf,sign)
        if source is None or target is None:continue
        error=float(np.linalg.norm(target-source))
        support=np.array([.123*H,.238*H,source[0],source[1],source[1]+.017*H])
        if np.any(np.diff(support)<.014*H):continue
        for strength in (1.,.85,.68,.50,.30):
            ext=np.clip((target-source)*strength,-.055*H,.055*H)
            delta=np.r_[0.,.30*ext[0],ext,ext[1]]
            if np.min(np.diff(support+delta)/np.diff(support))<.55:continue
            u=screen(current,0);pos=(u[:,0]-lateral)*sign
            move=np.interp(pos,support,delta)
            allowed=(pos>.119*H)&(u[:,1]>top+.103*H)&(u[:,1]<top+.373*H)
            can=current.copy();can[allowed,0]+=sign*move[allowed]/scale
            if not valid(can):continue
            observed=reach_marks(raster(can,0),sign)
            if observed is None or abs(observed[1]-target[1])>abs(source[1]-target[1]):
                continue
            score=float(np.linalg.norm(observed-target))
            if score<error-.75:
                notes['left reach' if sign<0 else 'right reach']={
                    'before_px':round(error,2),'after_px':round(score,2),'strength':strength,
                    'fingertip_before_after_px':[round(float(abs(k-target[1])),2) for k in (source[1],observed[1])]}
                current=can;break
    for sign in (-1,1):
        bm=raster(current,0);obs=[]
        for f in np.arange(.15,.424,.009):
            x=round(lateral+sign*H*f);s,t=sect(bm,x),sect(rf,x)
            if s is not None and t is not None:obs.append((x,s,t))
        obs.sort(key=lambda z:z[0])
        def arms(v,xx,e,d,a):
            q=v.copy();uv=screen(v,0);X=uv[:,0];Y=uv[:,1]
            blend=np.clip((Y-np.interp(X,xx,e[:,0]))/np.maximum(np.interp(X,xx,e[:,1]-e[:,0]),3),0,1)
            move=(1-blend)*np.interp(X,xx,d[:,0])+blend*np.interp(X,xx,d[:,1])
            axial=(X-lateral)*sign/H;h=(Y-top)/H
            wt=sm((axial-.122)/.043)*sm((.480-axial)/.063)*sm((h-.105)/.055)*sm((.364-h)/.058)
            q[:,1]-=a*move*wt/scale;return q
        fit_section('left arm' if sign<0 else 'right arm',0,obs,arms,sect)
    # Register the distal contours separately; endpoint length alone can leave a low, bent thumb.
    def hand_peak(m, xs, yy, use_soft_peak=False):
        from scipy.signal import find_peaks
        lower=np.array([max(np.where(m[yy,x])[0],default=-1) for x in xs],float)
        if len(lower)<10 or np.any(lower<0):return None
        lower=ndimage.gaussian_filter1d(lower,1.6)
        peaks,p=find_peaks(lower,prominence=max(3.,H*.004),width=2)
        ok=[(p['prominences'][i],j) for i,j in enumerate(peaks) if .12*len(xs)<j<.90*len(xs)]
        if not ok:
            if not use_soft_peak:return None
            window=np.arange(round(.16*len(xs)),round(.90*len(xs)))
            hi=lower[window].max(); j=int(round(window[lower[window]>=hi-1.5].mean()))
            return float(xs[j]),float(yy[0]+lower[j])
        _,j=max(ok);return float(xs[j]),float(yy[0]+lower[j])
    for sign in (-1,1):
        R=reach_marks(rf,sign)
        if R is None:continue
        end=round(lateral+sign*R[1]); ylo,yhi=round(top+.15*H),round(top+.35*H)
        xs=end-sign*np.arange(round(.012*H),round(.073*H))
        ys=np.arange(ylo,yhi)
        xmin,xmax=max(0,end-round(.123*H)),min(1024,end+round(.123*H)+1)
        sl=np.s_[ylo:yhi,xmin:xmax];
        score=lambda mask: float((mask[sl]&rf[sl]).sum()/max(1,(mask[sl]|rf[sl]).sum()))
        initial=raster(current,0);before=score(initial);best=(before,current)
        B=hand_peak(rf,xs,ys);A=hand_peak(initial,xs,ys,use_soft_peak=B is not None);q0=current
        if A and B:
            for a in (1.,.78,.55,.32):
                uv=screen(q0,0); X,Y=uv.T; nx=(X-A[0])/(.033*H)
                band=np.exp(-2*nx*nx)*sm((Y-(A[1]-.035*H))/(.029*H))
                dx=np.clip(B[0]-A[0],-.032*H,.032*H)*band*a
                dy=np.clip(B[1]-A[1],-.022*H,.022*H)*band*a
                can=q0.copy();can[:,0]+=dx/scale;can[:,1]-=dy/scale
                if valid(can):
                    p=score(raster(can,0))
                    if p>best[0]:best=(p,can)
        q0=best[1]; m=raster(q0,0)
        xx=np.sort(end-sign*np.arange(3,round(.129*H),2)); obs=[]
        for x in xx:
            s,t=sect(m,x),sect(rf,x)
            if s and t:obs.append((x,s,t))
        if len(obs)>12:
            xx=np.array([r[0] for r in obs]); src=np.array([r[1] for r in obs],float); goal=np.array([r[2] for r in obs],float)
            d=np.clip(ndimage.gaussian_filter1d(goal-src,1.2,axis=0),-.025*H,.025*H)
            for a in (1.,.78,.55,.32):
                uv=screen(q0,0);X,Y=uv.T
                rel=(end-X)*sign/H
                wt=sm((rel+.009)/.012)*sm((.137-rel)/.029)*sm((Y-ylo)/(.028*H))*sm((yhi-Y)/(.025*H))
                frac=np.clip((Y-np.interp(X,xx,src[:,0]))/np.maximum(np.interp(X,xx,src[:,1]-src[:,0]),4),0,1)
                dy=(np.interp(X,xx,d[:,0])*(1-frac)+np.interp(X,xx,d[:,1])*frac)*wt*a
                can=q0.copy();can[:,1]-=dy/scale
                if valid(can):
                    p=score(raster(can,0))
                    if p>best[0]:best=(p,can)
        q0=best[1]; m=raster(q0,0)
        xx=[]; top_move=[]; mid=[]; height=[]
        for x in np.sort(end-sign*np.arange(2,round(.12*H),2)):
            s,t=sect(m,x),sect(rf,x)
            if s and t:
                xx.append(x);top_move.append(t[0]-s[0]);mid.append(s[0]);height.append(s[1]-s[0])
        if len(xx)>12:
            d=np.clip(ndimage.gaussian_filter1d(top_move,1.5),-.019*H,.019*H)
            X,Y=screen(q0,0).T; rel=(end-X)*sign/H
            Y0=np.interp(X,xx,mid); h=np.maximum(np.interp(X,xx,height),4)
            wt=sm((rel+.006)/.009)*sm((.123-rel)/.028)*sm((Y-ylo)/(.027*H))*(1-sm((Y-Y0)/(h*.76)))
            for a in (1.,.78,.55,.32):
                can=q0.copy();can[:,1]-=np.interp(X,xx,d)*wt*a/scale
                if valid(can):
                    p=score(raster(can,0))
                    if p>best[0]:best=(p,can)
        if best[0]>before+.008:
            current=best[1];notes['left distal contour' if sign<0 else 'right distal contour']={'front_overlap_before_after':[round(before,4),round(best[0],4)],'thumb_reference_px':B,'thumb_before_px':A}
    if np.array_equal(current,geo):return raw,{'status':'retained','regions':notes}
    delta=(current-geo)/F; away=np.linalg.norm(delta,axis=1)>1e-10
    pos=loc.copy();pos[away]+=delta[away].astype(pos.dtype)
    norm=glb_io.accessor(doc,blob,attrs['NORMAL']).copy()
    weld,idx=np.unique(np.round(pos,7),axis=0,return_inverse=True)
    mask=np.isin(idx,np.unique(idx[tri[away[tri].any(1)].ravel()]))
    fa=np.cross(pos[tri[:,1]]-pos[tri[:,0]],pos[tri[:,2]]-pos[tri[:,0]])
    k=idx[tri];acc=np.stack([np.bincount(k.ravel(),weights=np.repeat(fa[:,j],3),minlength=len(weld)) for j in range(3)],1)[idx]
    L=np.linalg.norm(acc,axis=1);mask &= L>1e-12
    u=acc[mask]/L[mask,None];norm[mask]=u*np.where((u*norm[mask]).sum(1)<0,-1,1)[:,None]
    b=bytearray(blob)
    for x,a in [('POSITION',pos),('NORMAL',norm)]:
        z=doc['accessors'][attrs[x]];v=doc['bufferViews'][z['bufferView']]
        if z['componentType']!=5126 or v.get('byteStride',12)!=12:return skip('Unsupported matrix layout.')
        i=v.get('byteOffset',0)+z.get('byteOffset',0);data=np.asarray(a,dtype='<f4').tobytes();b[i:i+len(data)]=data
        if x=='POSITION' and 'min' in z:z['min']=a.min(0).tolist();z['max']=a.max(0).tolist()
    return glb_io._write(doc,bytes(b),[]),{'status':'applied','regions':notes,'folded_triangles':0,'head_vertices_changed':0}


def mpfb_inner_gap_row(mask,y,mid,h):
    """A real internal gap can sit to either side of the fixed image center."""
    t=np.flatnonzero(mask[y])
    runs=[r for r in np.split(t,np.flatnonzero(np.diff(t)>1)+1) if len(r)>.025*h]
    pairs=[(int(l[-1])+1,int(r[0])-1) for l,r in zip(runs,runs[1:])
           if r[0]-l[-1]>1 and abs((r[0]+l[-1])*.5-mid)<=.06*h]
    return min(pairs,key=lambda q:abs(sum(q)*.5-mid)) if pairs else None


def mpfb_inner_gap_start(mask, top, bottom, mid):
    """First durable center opening between two substantial foreground runs."""
    if mask is None:return None
    h=bottom-top
    def span(y):return mpfb_inner_gap_row(mask,y,mid,h)
    lo=round(bottom-.56*h);hi=round(bottom-.37*h)
    rows={y:span(y) for y in range(lo,hi+1)}
    n=max(4,round(.008*h)); width=max(2,round(.003*h))
    for y,opening in rows.items():
        if opening and all(rows.get(q) and rows[q][1]-rows[q][0]+1>=width for q in range(y,y+n)):
            return (round(sum(opening)*.5),y)
    return None


def mpfb_limb_section_reference(mask):
    """Visible front T-pose sections in body-height units and their image markers."""
    y,x=np.where(mask)
    if not len(y):return [],[]
    top,bottom=int(y.min()),int(y.max())
    h=bottom-top; mid=(int(x.min())+int(x.max()))*.5
    if h<40:return [],[]
    records=[]; markers=[]
    def column(i):
        rr=np.flatnonzero(mask[:,i])
        rr=rr[(rr>=top+.10*h)&(rr<=top+.34*h)]
        if len(rr)<3:return None
        return int(rr[0]),int(rr[-1])
    for sign,tag,extent in ((-1,'left',int(x.min())),(1,'right',int(x.max()))):
        xs=[round(mid+sign*d) for d in range(round(.19*h),round(.05*h),-1)]
        arm_band=[column(x) for x in xs[:max(4,round(.028*h))]]
        arm_band=[r[1] for r in arm_band if r]
        root=None
        if arm_band:
            edge=float(np.median(arm_band))
            # From the free lower arm inward, mark the first sustained descent into the axilla.
            # This follows the bend where the arm joins the body, not the waist edge
            # revealed by an arbitrary vertical clipping line.
            n=max(3,round(.004*h)); descent=max(4,round(.014*h))
            for i in range(n,len(xs)-n):
                group=[column(x) for x in xs[i:i+n]]
                prev=[column(x) for x in xs[i-n:i]]
                if all(a and a[1]>=edge+descent for a in group) and any(
                    a and a[1]<=edge+descent-2 for a in prev):
                    root=xs[max(0,i-round(.015*h))];break
        if root is not None:
            for s,step in enumerate((0,.012,.025)):
                xx=root+sign*round(step*h); span=column(xx)
                if span and span[1]<top+.33*h:
                    key=f'armpit_{tag}_{s}'
                    records.append([key,'arm_low',(xx-mid)/h,(bottom-span[1])/h])
                    if s==0:markers.append([key,xx,span[1],tag+' armpit'])
        reach=abs(extent-mid)
        for name,f in (('upper arm',.35),('elbow region',.47),('forearm',.67)):
            xx=round(mid+sign*reach*f); span=column(xx)
            if not span or span[1]>=top+.325*h:continue
            for edge,row in zip(('arm_high','arm_low'),span):
                key=f'{name.replace(" ","_")}_{tag}_{edge}'
                records.append([key,edge,(xx-mid)/h,(bottom-row)/h])
                markers.append([key,xx,row,tag+' '+name])
    start=mpfb_inner_gap_start(mask,top,bottom,mid)
    if start:
        xx,yy=start
        records.append(['inner_leg_start','gap_start',(xx-mid)/h,(bottom-yy)/h])
    for i,f in enumerate((.498,.48,.44,.39)):
        yy=round(bottom-h*f)
        xs=np.flatnonzero(mask[yy])
        if not len(xs):continue
        runs=np.split(xs,np.flatnonzero(np.diff(xs)>1)+1)
        runs=[a for a in runs if len(a)>.035*h]
        if len(runs)!=2 or not (runs[0][-1]<mid<runs[1][0]):continue
        for tag,xx in (('left',int(runs[0][-1])),('right',int(runs[1][0]))):
            key=f'inner_leg_{tag}_{i}'
            records.append([key,'gap_'+tag,(bottom-yy)/h,(xx-mid)/h])
            if 0<i<3:markers.append([key,xx,yy,tag+' inner leg'])
    return records,markers


def mpfb_local_inner_opening(raw, reference, camera):
    """Bounded, separate Stage 4 correction; never alters an MPFB slider."""
    from PIL import Image,ImageDraw
    from scipy import ndimage
    doc,blob=glb_io.read_glb(raw)
    parts=glb_io.primitives(doc,blob)
    skipped=lambda reason:(raw,{'state':'unchanged','reason':reason,'applied_lift_px':0})
    if len(parts)!=1:return skipped('Requires the intact Stage 4 body.')
    g=parts[0]; w=np.asarray(g['world']); tris=g['indices'].reshape(-1,3)
    p=doc['meshes'][g['mesh']]['primitives'][g['primitive']]
    scale=float(camera['scale'])/4
    o=(np.array(camera['offset'],dtype=float)-1.5)/4
    if scale<=0:return skipped('Invalid registration.')
    xy=w[:,:2]*[scale,-scale]+o
    def raster(q):
        c=Image.new('1',(1024,1024)); dr=ImageDraw.Draw(c)
        for t in np.rint(q[tris]).astype(int):dr.polygon([tuple(k) for k in t],fill=1)
        return np.asarray(c,dtype=bool)
    def make_mask(im):
        a=np.asarray(Image.fromarray(np.uint8(np.clip(im,0,255))).resize((1024,1024),Image.Resampling.LANCZOS),dtype=np.int16)
        b=np.concatenate([a[0],a[-1],a[:,0],a[:,-1]])
        f=np.max(np.abs(a-np.median(b,axis=0)),axis=2)>7
        labs,_=ndimage.label(ndimage.binary_closing(f)); count=np.bincount(labs.ravel());count[0]=0
        if not count.max():return None
        return ndimage.binary_fill_holes(labs==count.argmax())
    ref=make_mask(reference)
    if ref is None:return skipped('No measurable reference figure.')
    yy,xx=np.nonzero(ref);top,bottom=int(yy.min()),int(yy.max())
    height=bottom-top;mid=(int(xx.min())+int(xx.max()))*.5
    initial=raster(xy)
    target,before=[mpfb_inner_gap_start(m,top,bottom,mid) for m in (ref,initial)]
    if not target or not before:return skipped('The reference or mesh has no measurable two-thigh opening.')
    err=before[1]-target[1]
    if not 3<=err<=.065*height or abs(target[0]-before[0])>.018*height:
        return skipped('Opening already close or outside the local safety bounds.')
    pj=w[:,[2,1]]*[scale,-scale]+[512.,o[1]]
    profile=raster(pj)
    def contour_change(a,b):
        rows=[]
        for r,s in zip(a,b):
            ai,bi=np.flatnonzero(r),np.flatnonzero(s)
            if len(ai) and len(bi):rows.extend([int(ai[0]-bi[0]),int(ai[-1]-bi[-1])])
            elif len(ai)!=len(bi):return None
        return {'rms_px':round(float(np.sqrt(np.mean(np.square(rows)))),3),'peak_px':max(map(abs,rows))}
    def width_at(im,y):
        gap=mpfb_inner_gap_row(im,y,mid,height)
        return gap[1]-gap[0]+1 if gap else 0
    check_rows=[target[1]+round(height*f) for f in (.008,.025,.045,.065)]
    widths=np.array([width_at(ref,y) for y in check_rows])
    old_widths=np.array([width_at(initial,y) for y in check_rows])
    norm0=np.cross(w[tris[:,1]]-w[tris[:,0]],w[tris[:,2]]-w[tris[:,0]])
    old_area=np.linalg.norm(norm0,axis=1)
    center=(float(target[0])+float(before[0]))*.5
    dx=np.abs(xy[:,0]-center)
    sm=lambda z:np.clip(z,0,1)**2*(3-2*np.clip(z,0,1))
    band=sm((xy[:,1]-(before[1]-.095*height))/(.085*height))*(1-sm((xy[:,1]-(before[1]+.006*height))/(.077*height)))
    for fraction in (1.,.95,.90,.85,.75,.67,.48):
        for radius in (.035,.031,.028,.024,.039):
            support=1-sm((dx-.006*height)/((radius-.006)*height))
            lift=float(min(.043*height,err)*fraction)
            q=w.copy(); delta=lift*support*band; q[:,1]+=delta/scale
            active=delta>1.e-6
            if not active.any():continue
            norm1=np.cross(q[tris[:,1]]-q[tris[:,0]],q[tris[:,2]]-q[tris[:,0]])
            new_area=np.linalg.norm(norm1,axis=1); eyes=np.sum(norm0*norm1,axis=1)
            surface=old_area>1.e-10
            if np.any(surface&((eyes<=0)|(new_area<.25*old_area)|(new_area>2.7*old_area))):continue
            newmask=raster(q[:,:2]*[scale,-scale]+o)
            new=mpfb_inner_gap_start(newmask,top,bottom,mid)
            if not new or abs(new[1]-target[1])>=err-2:continue
            cur_widths=np.array([width_at(newmask,y) for y in check_rows])
            if np.mean(np.abs(cur_widths-widths))>np.mean(np.abs(old_widths-widths))+.5:continue
            side=contour_change(profile,raster(q[:,[2,1]]*[scale,-scale]+[512.,o[1]]))
            if not side or side['rms_px']>.65 or side['peak_px']>3:continue
            attrs=p['attributes']
            matrix=np.linalg.lstsq(np.c_[glb_io.accessor(doc,blob,attrs['POSITION']),np.ones(len(w))],w,rcond=None)[0]
            M=matrix[:3]
            if np.max(np.abs(M-np.eye(3)*M[0,0]))>1.e-5 or M[0,0]<=0:continue
            pos=glb_io.accessor(doc,blob,attrs['POSITION']).copy();pos[active,1]+=delta[active]/(scale*M[0,0])
            normals=glb_io.accessor(doc,blob,attrs['NORMAL']).copy()
            welded,idx=np.unique(np.round(pos,7),axis=0,return_inverse=True)
            fa=np.cross(pos[tris[:,1]]-pos[tris[:,0]],pos[tris[:,2]]-pos[tris[:,0]])
            weld_tri=idx[tris]; accum=np.stack([np.bincount(weld_tri.ravel(),weights=np.repeat(fa[:,j],3),minlength=len(welded))
                                              for j in range(3)],axis=1)[idx]
            near=np.unique(idx[np.unique(tris[active[tris].any(axis=1)])])
            take=np.isin(idx,near); lengths=np.linalg.norm(accum,axis=1)
            take &= lengths>1.e-12
            new_norm=accum[take]/lengths[take,None]
            new_norm*=np.where((new_norm*normals[take]).sum(1)<0,-1.,1.)[:,None]
            normals[take]=new_norm
            buffer=bytearray(blob)
            for name,arr in (('POSITION',pos),('NORMAL',normals)):
                a=doc['accessors'][attrs[name]];bv=doc['bufferViews'][a['bufferView']]
                if a['componentType']!=5126 or a['type']!='VEC3' or bv.get('byteStride',12)!=12:
                    return skipped('Unsupported native vertex layout.')
                off=int(bv.get('byteOffset',0))+int(a.get('byteOffset',0))
                data=np.asarray(arr,dtype='<f4').tobytes();buffer[off:off+len(data)]=data
                if name=='POSITION' and 'min' in a:
                    a['min']=arr.min(0).tolist();a['max']=arr.max(0).tolist()
            return glb_io._write(doc,bytes(buffer),[]),{
                'state':'applied','method':'separate localized inner-leg surface correction, after native MPFB',
                'applied_lift_px':round(lift,2),'changed_vertices':int(active.sum()),'ruler_unit':'px at 1024 px',
                'reference_start_y':target[1],'native_start_y':before[1],'corrected_start_y':new[1],
                'side_edge_change':side,'folded_triangles':0,'width_reference_px':widths.tolist(),
                'width_native_px':old_widths.tolist(),'width_corrected_px':cur_widths.tolist()}
    return skipped('No local correction passed mesh, profile and front-width checks.')


def mpfb_marked_fit_analysis(front, left, right, left_mask, right_mask,
                             previous, current, camera, baseline_name=None, revision=0, limb_sections=False, local_opening=None):
    """Visualization and measurements only: never modify a source image, fit value or mesh."""
    from io import BytesIO
    from PIL import Image, ImageDraw, ImageFont
    from scipy import ndimage
    from scipy.signal import find_peaks
    import hashlib

    size=1024
    def rgb(im):
        return Image.fromarray(np.uint8(np.clip(im,0,255))).resize((size,size), Image.Resampling.LANCZOS)
    def silhouette(im, mask=None):
        if mask is None:
            a=np.asarray(im,dtype=np.int16)
            border=np.concatenate([a[0],a[-1],a[:,0],a[:,-1]])
            cut=np.max(np.abs(a-np.median(border,axis=0)),axis=2)>7
        else:
            cut=np.asarray(Image.fromarray(np.uint8(np.clip(mask[...,0],0,255))).resize((size,size),Image.Resampling.NEAREST))>127
        labels,_=ndimage.label(ndimage.binary_closing(cut,iterations=1))
        counts=np.bincount(labels.ravel());counts[0]=0
        if not counts.max(): raise ValueError("Cannot measure an empty reference silhouette")
        return ndimage.binary_fill_holes(labels==counts.argmax())
    def geom(raw):
        if raw is None:return None
        doc,bin=glb_io.read_glb(raw)
        return glb_io.primitives(doc,bin)
    before=geom(previous); after=geom(current)
    # White is absent when this is the first fit, not a misleading stock substitution.
    width=530; top=140
    out=Image.new('RGB',(3*width,920 if limb_sections else 850),'#151c24')
    d=ImageDraw.Draw(out)
    def font(z):
        try:return ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',z)
        except OSError:return ImageFont.load_default()
    def label(x,y,text,z=15,color='#e2eaf4'):
        d.text((x,y),text,font=font(z),fill=color)
    label(22,15,'Stage 4  |  Automatic fit measurements',28)
    label(22,55,'Cyan: current mesh · White: previous fit (when available) · Gold: reference points and guides')
    label(22,81,f'Rev {revision} · 1024 px, top-left origin · Right uses mirrored left · Same projection for both meshes')
    baseline=baseline_name or 'First fit; no previous geometry'
    label(22,104,'Baseline: '+baseline+' · White/cyan dashes mean the outlines overlap',13)
    record={'protocol':'marked_orthographic_v2' if limb_sections else 'marked_orthographic_v1','stage':26,'workflow_revision':revision,
            'unit':'px at 1024 x 1024','origin':'top-left','ruler_interval_px':128,
            'baseline':baseline_name,'previous_glb_sha256':hashlib.sha256(previous).hexdigest() if previous else None,
            'current_native_geometry_sha256':hashlib.sha256(current).hexdigest(),
            'views':{},'thumb_rule':'Only a distinct lower silhouette peak, not anatomy inferred through occlusion.',
            'display_tolerance_px':2.,'local_inner_opening':local_opening}
    def lower_hip_point(mask, posterior):
        rows=np.flatnonzero(mask.any(axis=1))
        if len(rows)<10:return None
        top,bottom=int(rows[0]),int(rows[-1])+1
        h=bottom-top
        ys=np.arange(round(bottom-h*.50),round(bottom-h*.407)+1)
        # Find the steepest inward turn of the rear contour below the hip crest.
        points=[np.flatnonzero(mask[y]) for y in ys]
        if any(not len(x) for x in points):return None
        xs=np.array([x[-1] if posterior>0 else x[0] for x in points],dtype=float)
        curve=ndimage.gaussian_filter1d(xs*posterior,sigma=max(2.,h*.006))
        slopes=np.gradient(curve)
        j=6+int(np.argmin(slopes[6:-6])) if len(ys)>12 else -1
        if j<0 or slopes[j]>-.10:return None
        return int(xs[j]),int(ys[j]),float((bottom-ys[j])/h)

    left_lower=lower_hip_point(silhouette(rgb(left),left_mask),1)
    v=np.concatenate([g['world'] for g in after])
    for idx,(name,ref,guide,axis,sign) in enumerate((('Front',front,None,0,1),('Left',left,left_mask,2,-1),('Right',right,right_mask,2,1))):
        img=rgb(ref); m=silhouette(img,guide)
        yy,xx=np.where(m);xl,yt,xr,yb=int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1); H=yb-yt
        if name=='Front':
            scale=float(camera['scale'])/4
            ox,oy=((float(a)-1.5)/4 for a in camera['offset'])
        else:
            scale=H/float(np.ptp(v[:,1])); xs=sign*v[:,axis]
            ox=(xl+xr)*.5-scale*(xs.min()+xs.max())*.5
            oy=yt+scale*v[:,1].max()
        def draw_mesh(g):
            if g is None:return None
            canvas=Image.new('1',(size,size)); draw=ImageDraw.Draw(canvas)
            for item in g:
                u=item['world']; p=np.rint(np.column_stack((sign*u[:,axis]*scale+ox,-u[:,1]*scale+oy))).astype(int)
                for tri in p[item['indices'].reshape(-1,3)]:draw.polygon([tuple(k) for k in tri],fill=1)
            return np.asarray(canvas,dtype=bool)
        old,new=draw_mesh(before),draw_mesh(after)
        pixels=np.asarray(img).copy()
        edge0=old&~ndimage.binary_erosion(old,iterations=3) if old is not None else np.zeros_like(new)
        edge1=new&~ndimage.binary_erosion(new,iterations=3)
        pixels[edge0]=(255,255,255);pixels[edge1]=(0,230,246)
        iy,ix=np.nonzero(edge0&edge1)
        dash=((ix+iy)//11)%2==0
        pixels[iy[dash],ix[dash]]=(255,255,255)
        w=490; x0=30+width*idx;y0=top+34
        out.paste(Image.fromarray(pixels).resize((w,w),Image.Resampling.LANCZOS),(x0,y0))
        label(x0,top-1,name+(' (mirrored left)' if name=='Right' else ''),19)
        def pxy(x,y):return (x0+round(x*w/size),y0+round(y*w/size))
        for j in range(0,1025,128):
            x,y=pxy(j,j)
            label(x-9,y0-14,str(j),9);label(x0-27,y-7,str(j),9)
            d.line((x,y0-3,x,y0+1),fill='white');d.line((x0-3,y,x0+1,y),fill='white')
        def guide_line(y):
            if 0<=y<size:
                py=pxy(0,y)[1]
                for k in range(1,w-6,13):d.line((x0+k,py,x0+k+5,py),fill='#e8bd71')
        for y in (yt+3,yb-3,round(yb-H*.725),round(yb-H*.635),round(yb-H*.52)):guide_line(y)
        vertical=pxy((xl+xr)*.5,0)[0]
        for j in range(0,w-6,13):d.line((vertical,y0+j,vertical,y0+j+5),fill='#e8bd71')
        def extrema(mask,y,side):
            hits=np.flatnonzero(mask[y]); return int(hits[0] if side<0 else hits[-1]) if len(hits) else None
        def peak(mask,lo,hi,side):
            ys=range(max(0,lo),min(size,hi+1))
            hs=[(extrema(mask,y,side),y) for y in ys]
            hs=[(a,b) for a,b in hs if a is not None]
            if not hs:return None
            ed=np.array([side*x for x,_ in hs])
            shape=ed-np.linspace(ed[0],ed[-1],len(ed))
            high=np.flatnonzero(shape>=shape.max()-1.5)
            q=hs[round(float(high.mean()))]; return (int(q[0]),int(q[1]))
        def centerrow(mask,y):
            xs=np.flatnonzero(mask[y]);return (round(float(np.median(xs))),int(y)) if len(xs) else None
        def front_hand(mask,side):
            if mask is None:return {}
            at=yt+round(H*.12);bottom=yt+round(H*.36)
            y,x=np.nonzero(mask[at:bottom])
            if not len(x):return {}
            ex=int(x.min() if side<0 else x.max())
            finger=(ex,round(float(np.median(y[np.abs(x-ex)<=7])))+at)
            samples=[]
            for step in range(18,110):
                xx=ex-side*step
                if 0<=xx<size:
                    ys=np.flatnonzero(mask[at:bottom,xx])+at
                    if len(ys)>3:samples.append((step,xx,int(ys[0]),int(ys[-1])))
            wrists=[(b-a,abs(k-82),x,round((a+b)*.5)) for k,x,a,b in samples if 60<=k<=105]
            lower=np.array([k[3] for k in samples],dtype=float)
            peaks,props=find_peaks(lower,prominence=5,width=2) if len(lower)>8 else ([],{})
            valid=[(props['prominences'][i],int(j)) for i,j in enumerate(peaks) if 22<=samples[j][0]<=76]
            thumb=None
            if valid:
                prominence, j=max(valid)
                if len(valid)==1 or prominence>=1.7*sorted(v[0] for v in valid)[-2]:
                    thumb=(samples[j][1],samples[j][3])
            return {'Fingertip':finger,'Wrist check':min(wrists)[2:] if wrists else None,'Thumb silhouette':thumb}
        points=[]
        lower_notes=[]
        for label0,point in (('Crown',centerrow(m,yt+3)),('Sole line',centerrow(m,yb-3))):
            if point: points.append((label0,point,None,None))
        report={'camera':{'scale_px_per_model_unit':scale,'offset_px':[float(ox),float(oy)]},'reference_sha256':hashlib.sha256(np.asarray(img).tobytes()).hexdigest(),
                'landmarks':{},'zones':{}}
        if name=='Front':
            for side,side_name in ((-1,'image left'),(1,'image right')):
                a=front_hand(m,side); b=front_hand(old,side); c=front_hand(new,side)
                for key in ('Fingertip','Wrist check','Thumb silhouette'):
                    ref0=a.get(key);q0=b.get(key);q1=c.get(key)
                    report['landmarks'][side_name+' '+key]={'reference':ref0,'previous':q0,'current':q1,
                        'previous_offset_px':[x-y for x,y in zip(q0,ref0)] if q0 and ref0 else None,
                        'current_offset_px':[x-y for x,y in zip(q1,ref0)] if q1 and ref0 else None,
                        'status':'measured' if ref0 and q1 else 'not measurable'}
                    if ref0:points.append((key,ref0,q0,q1))
        else:
            side=-1 if name=='Left' else 1
            chest=peak(m,round(yb-H*.752),round(yb-H*.687),side)
            hip=peak(m,round(yb-H*.594),round(yb-H*.47),-side)
            wy=min(range(round(yb-H*.66),round(yb-H*.60)),key=lambda y:int(m[y].sum()))
            for nm,pt in (('Chest crest',chest),('Waist', (extrema(m,wy,side),wy)),('Hip crest',hip)):
                if pt and pt[0] is not None:points.append((nm,pt,None,None))
        checks=[]
        if name=='Front' and left_lower:
            y=round(yb-H*left_lower[2])
            checks=[('Lower hip (image left)',y,-1),('Lower hip (image right)',y,1)]
        elif name!='Front':
            rear=1 if name=='Left' else -1
            pt=lower_hip_point(m,rear)
            if pt:checks=[('Lower hip',pt[1],rear)]
        if not checks:
            report['landmarks']['Lower hip']={'status':'not measurable'}
        for mark,y,direction in checks:
            rr=extrema(m,y,direction)
            before_x=extrema(old,y,direction) if old is not None else None
            fitted_x=extrema(new,y,direction)
            delta=lambda x:int((x-rr)*direction) if rr is not None and x is not None else None
            q0,q1=delta(before_x),delta(fitted_x)
            report['landmarks'][mark]={'method':'rear hip-to-thigh contour turn' if name!='Front' else 'outer edge at matched profile landmark height',
                'reference':[rr,y] if rr is not None else None,'previous':[before_x,y] if before_x is not None else None,
                'current':[fitted_x,y] if fitted_x is not None else None,'previous_edge_offset_px':q0,
                'current_edge_offset_px':q1,'status':'measured' if q1 is not None else 'not measurable'}
            if rr is not None:
                points.append(('Lower hip',(rr,y),(before_x,y) if before_x is not None else None,(fitted_x,y) if fitted_x is not None else None))
                guide_line(y)
            fmt=lambda q:'—' if q is None else f'{q:+d}'
            lower_notes.append(f'{fmt(q0)} → {fmt(q1)} px')
        zone_rows={'Chest':(.68,.735 if name=='Front' else .756),'Waist':(.60,.66),'Hips':(.47,.594)}
        for z,(lo,hi) in zone_rows.items():
            ys=range(round(yb-H*hi),round(yb-H*lo)+1,2)
            def sample(mask):
                if mask is None:return None
                diffs=[];depth=[]
                for y in ys:
                    hits=[np.flatnonzero(k[y]) for k in (m,mask)]
                    if name=='Front' and z=='Chest':
                        hits=[min(np.split(g,np.flatnonzero(np.diff(g)>1)+1),key=lambda v:abs(float(np.median(v))-(xl+xr)*.5))
                              if len(g) else g for g in hits]
                    if min(map(len,hits))<2:continue
                    a,b=hits
                    diffs.extend((int(b[0]-a[0]),int(b[-1]-a[-1])))
                    depth.append(int(b[-1]-b[0]))
                return {'edge_rms_px':round(float(np.sqrt(np.mean(np.square(diffs)))),2),
                        'max_edge_px':int(max(map(abs,diffs))),
                        'median_span_px':round(float(np.median(depth)),1)} if diffs else None
            report['zones'][z]={'reference':sample(m),'previous':sample(old),'current':sample(new)}
        for j,(name0,(x,y),_old,_new) in enumerate(points,1):
            px,py=pxy(x,y);d.ellipse((px-4,py-4,px+4,py+4),fill='#ffdc80',outline='#292b32')
            if name0=='Lower hip' and _new:
                tx,ty=pxy(*_new)
                d.line((px,py,tx,ty),fill='#ffdc80',width=2)
                d.ellipse((tx-2,ty-2,tx+2,ty+2),fill='#12e4f5')
            right_label=x<840
            tx=px+7 if right_label else px-20
            ty=max(y0+1,py-14 if name0!='Fingertip' else py+5)
            d.text((tx,ty),str(j),font=font(13),fill='#ffe193',stroke_width=2,stroke_fill='#181b23')
            report['landmarks'].setdefault(name0,{'reference':(x,y)})
        legend='   '.join(f'{j} {p[0]}' for j,p in enumerate(points,1))
        if len(legend)>77:legend=legend[:legend.rfind('   ',0,75)]+'\n'+legend[legend.rfind('   ',0,75)+3:]
        label(x0,y0+w+5,legend,13)
        for j,(z,a) in enumerate(report['zones'].items()):
            rr=a['current']; pp=a['previous']
            val=lambda v,k:'—' if v is None else str(v[k])
            label(x0,y0+w+38+20*j,f"{z}: edge RMS {val(pp,'edge_rms_px')} → {val(rr,'edge_rms_px')} px; span {val(pp,'median_span_px')} → {val(rr,'median_span_px')} px",13)
        if name=='Front':
            th=[report['landmarks'].get(v+' Thumb silhouette',{}) for v in ('image left','image right')]
            words=[]
            for n,tt in zip(('Left','Right'),th):
                ll=tt.get('current_offset_px')
                words.append(n+' thumb: '+(f'offset ({ll[0]}, {ll[1]}) px' if ll else 'not measurable'))
            label(x0,y0+w+103,' · '.join(words),13,'#ffda86')
        label(x0,y0+w+125,'Lower hip gap: '+(' / '.join(lower_notes) if lower_notes else 'not measurable')+'   (+ outward)',13,'#ffda86')
        if name=='Front' and limb_sections:
            _,limb_marks=mpfb_limb_section_reference(m)
            def armpit_marks(mask):
                if mask is None:return {}
                return {k:(x,y) for k,x,y,_ in mpfb_limb_section_reference(mask)[1] if k.startswith('armpit')}
            old_pit,new_pit=armpit_marks(old),armpit_marks(new)
            center=(xl+xr-1)*.5
            limb_metrics={}
            def limb_edge(mask,key,x,y):
                if mask is None:return None
                if key.startswith('inner_leg'):
                    if mask[y,round(center)]:return (round(center),y)
                    hs=np.flatnonzero(mask[y]);hs=hs[hs<center] if '_left_' in key else hs[hs>center]
                    return (int(hs[-1] if '_left_' in key else hs[0]),y) if len(hs) else None
                hs=np.flatnonzero(mask[:,x]);hs=hs[(hs>=yt+.10*H)&(hs<=yt+.34*H)]
                return (x,int(hs[0] if key.endswith('arm_high') else hs[-1])) if len(hs)>2 else None
            codes={'armpit':'A','upper_arm':'U','elbow_region':'E','forearm':'F','inner_leg':'G'}
            open_ref,open_old,open_new=[mpfb_inner_gap_start(k,yt,yb-1,center) for k in (m,old,new)]
            report['landmarks']['inner_leg_gap_start']={'reference':open_ref,'previous':open_old,'current':open_new,
                'method':'First opening at least 3 px wide for eight consecutive rows at 1024 px reference scale',
                'status':'measured' if open_ref and open_new else 'not measurable',
                'previous_vertical_offset_px':open_old[1]-open_ref[1] if open_old and open_ref else None,
                'current_vertical_offset_px':open_new[1]-open_ref[1] if open_new and open_ref else None}
            if open_ref:
                gp=pxy(*open_ref); guide_line(open_ref[1])
                if open_new:
                    cp=pxy(*open_new)
                    d.line((*gp,*cp),fill='#ffdc80',width=2)
                    d.ellipse((cp[0]-3,cp[1]-3,cp[0]+3,cp[1]+3),outline='#12e4f5',width=2)
                d.ellipse((gp[0]-4,gp[1]-4,gp[0]+4,gp[1]+4),outline='#ffe19c',width=2)
                label(gp[0]-16,gp[1]-17,'C',13,'#ffe19c')
            for key,x,y,caption in limb_marks:
                p0,p1=(old_pit.get(key),new_pit.get(key)) if key.startswith('armpit') else (
                    limb_edge(old,key,x,y),limb_edge(new,key,x,y))
                deltas=lambda p:[p[0]-x,p[1]-y] if p else None
                group=next((k for k in codes if key.startswith(k)),None)
                if group is None:continue
                report['landmarks'][key]={'label':caption,'reference':[x,y],'previous':p0,'current':p1,
                    'previous_offset_px':deltas(p0),'current_offset_px':deltas(p1),
                    'status':'measured' if p1 else 'not measurable'}
                if p0 and p1:
                    limb_metrics.setdefault(group,[]).append([max(map(abs,deltas(p0))), max(map(abs,deltas(p1)))])
                px,py=pxy(x,y)
                if p1:
                    tx,ty=pxy(*p1);d.line((px,py,tx,ty),fill='#ffdc80',width=2)
                    d.ellipse((tx-3,ty-3,tx+3,ty+3),fill='#12e4f5')
                d.ellipse((px-3,py-3,px+3,py+3),outline='#ffe19c',width=2)
                if group in ('armpit','upper_arm','elbow_region','forearm') and not key.endswith('arm_high'):
                    d.text((px-4,py+7),codes[group],font=font(13),fill='#ffe193',stroke_width=2,stroke_fill='#181b23')
                if group=='inner_leg' and '_right_' in key:
                    d.text((px+7,py-8),codes[group],font=font(13),fill='#ffe193',stroke_width=2,stroke_fill='#181b23')
            label(x0,y0+w+146,'A Armpit   U Upper arm   E Elbow   F Forearm   G Inner-leg edges',13)
            def summary(groups):
                return '   |   '.join(codes[g]+': '+(f'{max(v[0] for v in limb_metrics[g])} to {max(v[1] for v in limb_metrics[g])} px'
                    if g in limb_metrics else 'not measured') for g in groups)
            label(x0,y0+w+167,'Largest marker error: '+summary(('armpit','upper_arm')),13,'#ffda86')
            label(x0,y0+w+186,summary(('elbow_region','forearm','inner_leg')),13,'#ffda86')
            vals=report['landmarks']['inner_leg_gap_start']
            prior_y,current_y=[vals[k+'_vertical_offset_px'] for k in ('previous','current')]
            fmt=lambda v:'not measurable' if v is None else f'{v:+d} px'
            label(x0,y0+w+207,'C  Inner-leg opening starts: '+fmt(prior_y)+' to '+fmt(current_y)+' (+ lower)',13,'#ffda86')
            if local_opening:
                text=(f"Separate opening refinement: {local_opening['applied_lift_px']:.1f} px lift"
                       if local_opening.get('state')=='applied' else 'Separate opening refinement: '+local_opening.get('state','unchanged'))
                label(x0,y0+w+229,text,13,'#ffda86')
            report['limb_marker_max_error_px']={k:{'before':max(v[0] for v in values),'after':max(v[1] for v in values)}
                for k,values in limb_metrics.items()}
        record['views'][name.lower()]=report
    return out,record

def mpfb_front_fit_review(reference, original, fitted, adjusted, camera, stats, eye_windows):
    """Render the three mesh states at the same scale and position as the paint donor."""
    from PIL import ImageDraw, ImageFont
    from scipy import ndimage

    height, width = reference.shape[:2]
    scale = float(camera['scale'])
    offset = np.asarray(camera['offset'])

    def render(raw):
        model, binary = glb_io.read_glb(raw)
        primitive = glb_io.primitives(model, binary)[0]
        vertices = primitive['world']
        triangles = primitive['indices']
        if triangles.ndim == 1:
            triangles = triangles.reshape(-1, 3)
        xy = vertices[:, :2] * [scale, -scale] + offset
        ids, _, depth = core.rasterise(xy, -vertices[:, 2], triangles, width, height)
        mask = ids >= 0
        depth = np.where(mask, depth, 0.)
        dy, dx = np.gradient(depth)
        shading = np.clip((1. + scale * (.32 * dx - .46 * dy)) /
                          np.sqrt(1. + scale**2 * (dx**2 + dy**2)), .12, 1.)
        rgb = np.full((height, width, 3), 128, np.uint8)
        rgb[mask] = shading[mask, None] * [155, 195, 160]
        return Image.fromarray(rgb), mask

    reference_image = Image.fromarray(np.uint8(np.clip(reference, 0, 255)))
    source_image, _ = render(original)
    fitted_image, _ = render(fitted)
    adjusted_image, adjusted_mask = render(adjusted)
    overlay = np.array(reference_image)
    overlay[adjusted_mask & ~ndimage.binary_erosion(adjusted_mask, iterations=2)] = [255, 85, 84]
    panels = (reference_image, source_image, adjusted_image, Image.fromarray(overlay))
    if stats.get('native_shape_preserved'):
        fitted_label = 'Native MPFB shape fitted to reference'
    elif stats.get('native_head_preserved'):
        fitted_label = 'Fitted body with native MPFB head'
    else:
        fitted_label = 'Fitted and eye-adjusted MPFB' 
    labels = ('Front reference', 'Original MPFB', fitted_label, 'Fitted outline on reference')
    output_scale = 3
    panel_w = 384 * output_scale
    panel_h = round(panel_w * height / width)
    headers = 40 * output_scale
    footer = 30 * output_scale
    sheet = Image.new('RGB', (4 * panel_w, headers + panel_h + footer + (204 * output_scale if eye_windows else 0)), '#20242a')
    draw = ImageDraw.Draw(sheet)
    def font(size):
        try:
            return ImageFont.truetype('DejaVuSans.ttf', size * output_scale)
        except OSError:
            return ImageFont.load_default(size=size * output_scale)

    def ruler(panel_index, y, label=None):
        x = panel_index * panel_w
        for start in range(x + 11 * output_scale, x + panel_w - 12 * output_scale, 16 * output_scale):
            draw.line((start, y, start + 7 * output_scale, y), fill='#58daf3', width=output_scale)
        if label:
            draw.text((x + 7 * output_scale, y - 15 * output_scale), label, fill='white', stroke_width=output_scale, stroke_fill='#20242a', font=font(12))

    for i, (panel, label) in enumerate(zip(panels, labels)):
        x = i * panel_w
        sheet.paste(panel.resize((panel_w, panel_h), Image.Resampling.LANCZOS), (x, headers))
        draw.text((x + 10 * output_scale, 11 * output_scale), label, fill='white', font=font(15))
        for cm in range(0, 251, 25):
            py = offset[1] - scale * cm / 100
            if 30 <= py < height - 12:
                ruler(i, headers + round(py * panel_h / height), f'{cm} cm')
        draw.line((x, 0, x, headers+panel_h), fill='#20242a')

    y = headers + panel_h + 7 * output_scale
    if stats.get('width_fit_status')=='native_only':
        fit_label = f"Native MPFB values only; uniform placement for projection. Front overlap {stats['overlap_scaled']:.1%}"
    elif stats.get('width_fit_status')=='registration_only':
        fit_label = f"Scale aligned; automatic width not applied. Edit native MPFB values. Front overlap {stats['overlap_scaled']:.1%}"
    elif stats.get('native_shape_preserved'):
        fit_label = f"Front silhouette overlap {stats['overlap_scaled']:.1%}   Native MPFB shape kept"
    else:
        fit_label = (f"Front silhouette overlap   Scale only {stats['overlap_scaled']:.1%}   "
                     f"After auto width fit {stats['overlap_after_width']:.1%}")
    if stats.get('upper_contour',{}).get('score') is not None:
        fit_label += f"   Shoulders, arms and hands {stats['upper_contour']['score']:.2f}/10"
    if stats.get('manual_applied'):
        fit_label += '   Manual placement adjustments applied'
    draw.text((10 * output_scale, y), fit_label, fill='white', font=font(15))
    if eye_windows:
        targets = np.array([window['target'] for window in eye_windows])
        cx, cy = targets.mean(axis=0)
        half_w = max(43, np.ptp(targets[:, 0]) / 2 + 23)
        crop = (round(cx-half_w), round(cy-22), round(cx+half_w), round(cy+22))
        y += 24 * output_scale
        for i, (panel, label) in enumerate(zip(
                (reference_image, fitted_image, adjusted_image, Image.fromarray(overlay)),
                ('Reference eyes', 'Fitted mesh before eye adjustment', 'Mesh after eye adjustment', 'Reference with mesh outline'))):
            x = i * panel_w
            draw.text((x+10 * output_scale, y), label, fill='white', font=font(14))
            closeup = panel.crop(crop)
            closeup.thumbnail((panel_w-20 * output_scale, 165 * output_scale))
            eye_width = panel_w - 20 * output_scale
            closeup = closeup.resize((eye_width, round(eye_width*closeup.height/closeup.width)),
                                     Image.Resampling.LANCZOS)
            sheet.paste(closeup, (x+10 * output_scale, y+23 * output_scale))
    return sheet, Image.fromarray(overlay)


def _six_view_alignment_png(views, depth):
    from PIL import ImageDraw

    tile = 512
    header = 24
    sheet = Image.new('RGB', (tile * 3, (tile + header) * 2), '#20242a')
    draw = ImageDraw.Draw(sheet)
    for i, view in enumerate(views):
        _, mask = depth.get(view)
        mask = view.get('donor_region_silhouette',mask)
        canvas = np.uint8(np.clip(view['image'], 0, 255))
        canvas[mask & ~core.erode(mask, 2)] = (255, 70, 70)
        image = Image.fromarray(canvas)
        image.thumbnail((tile, tile), Image.Resampling.LANCZOS)
        x, y = (i % 3) * tile, (i // 3) * (tile + header)
        label = view['name'].title()
        if view.get('mirrored'):
            label += ' (mirrored during alignment)'
        if view.get('fit_strategy')=='paired_sole_donor_only':
            label += f" (sole zone only; overlap {view['iou']:.1%})"
        draw.text((x + 10, y + 5), label, fill='white')
        sheet.paste(image, (x + (tile-image.width)//2, y+header+(tile-image.height)//2))
    buffer = io.BytesIO()
    sheet.save(buffer, format='PNG')
    return buffer.getvalue()



def _mpfb_front_edge_donor(surface, view, depth, rgb, keep, max_distance):
    """Extend reference foreground onto small gaps on visible front-facing texels."""
    from scipy import ndimage
    foreground = view['mask']
    if not np.any(foreground):
        return rgb, keep, 0
    distances, nearest = ndimage.distance_transform_edt(~foreground, return_indices=True)
    direction = core.normalise(view['direction'])
    eligible = surface['covered'] & ~keep & ((surface['normals'] @ (-direction)) >= -.04)
    y,x = np.where(eligible)
    pts = core.view_coords(surface['positions'][y,x], direction, view.get('up'))
    pixels = np.floor(pts[:,:2]*view['scale']+view['offset']).astype(int)
    rows,cols = pixels[:,1],pixels[:,0]
    h,w = foreground.shape
    inside = (rows>=0)&(rows<h)&(cols>=0)&(cols<w)
    rows,cols,pts,y,x = rows[inside],cols[inside],pts[inside],y[inside],x[inside]
    zbuf, visible = depth.get(view)
    permitted = (visible[rows,cols] & (np.abs(pts[:,2]-zbuf[rows,cols])<=.009)
                 & (distances[rows,cols]<=max_distance))
    rows,cols,y,x = rows[permitted],cols[permitted],y[permitted],x[permitted]
    rgb[y,x] = view['image'][nearest[0,rows,cols],nearest[1,rows,cols]]
    keep[y,x] = True
    return rgb, keep, len(y)


def _views_png(views, depth):
    """The four separated views side by side (front, left, back, right), each with its fitted outline."""
    panels = []
    for v in views:
        canvas = np.array(v['image'], np.float32)
        _, mask = depth.get(v)
        outline = mask & ~core.erode(mask, 1)
        canvas[outline] = (255., 0., 0.)
        panels.append(canvas)
    return _png(np.clip(np.concatenate(panels, axis=1), 0, 255))


def _semantic_hair(p, native, surface, projector, region):
    """V1-style native hair/skin palettes, seeded ONLY by TRELLIS texture renders.

    The reference masks below route paint samples; they never select mesh hair.
    Face/neck/ear pixels are excluded from hair donors by two existing parsers.
    """
    import importlib.util
    from pathlib import Path
    studio = Path(__file__).resolve().parent.parent / 'ComfyUI-CharacterStudio-HeadBodySplit' / 'studio'
    parser_path = studio / 'comfy_nodes' / 'ComfyUI-Advisor-Face' / 'parsing.py'
    model_path = studio / 'runtime' / 'face-parser-v3'
    portrait_path = studio / 'runtime' / 'portrait-parser'
    if not parser_path.is_file() or not (model_path / 'model.safetensors').is_file():
        raise ValueError('Local face-parts parser is unavailable')
    key = 'character_studio_existing_parts_parser'
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, parser_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[key] = module
    parser = sys.modules[key]
    if native.get('head_region') is not None:
        region = region & native['head_region']
    hp = surface['positions'][region]
    if len(hp) < 20:
        raise ValueError('Too few native head surface samples for segmentation')

    def parse(image, native_render=False):
        image = Image.fromarray(np.uint8(np.clip(image, 0, 255)))
        probs, names = parser.probabilities(image, str(model_path))
        portrait, body_names = parser.probabilities(image, str(portrait_path))
        def channels(keys):
            ids = [names[n] for n in keys if n in names]
            return probs[ids].sum(0) if ids else np.zeros(probs.shape[1:], np.float32)
        hair = channels(['hair'])
        skin = channels(['skin', 'nose', 'eye_g', 'l_eye', 'r_eye', 'l_brow', 'r_brow',
                         'l_ear', 'r_ear', 'mouth', 'u_lip', 'l_lip', 'ear_r', 'neck'])
        hat = channels(['hat'])
        body_face = portrait[body_names['face']]
        # The face-parts model can call a stylized ear hair. The portrait model
        # supplies an independent skin veto, including shaded ears and neck.
        allowed_hair = hair * (1. - body_face)
        if native_render:
            # V1's semantic_face rule: the connected native face retains its
            # enclosed features. Small dark TRELLIS freckles/eyelids cannot
            # fragment that face into islands of scalp hair.
            from scipy import ndimage
            face = channels(['skin', 'nose', 'eye_g', 'l_eye', 'r_eye', 'l_brow',
                             'r_brow', 'mouth', 'u_lip', 'l_lip']) > .5
            labels, count = ndimage.label(face)
            if count:
                sizes = np.bincount(labels.ravel()); sizes[0] = 0
                face = labels == int(sizes.argmax())
                face = ndimage.binary_fill_holes(ndimage.binary_closing(face, iterations=max(1, image.width // 200)))
                skin = np.maximum(skin, face.astype(np.float32))
                allowed_hair[face] = 0.
        return np.stack([allowed_hair, np.maximum(skin, body_face), hat], -1)

    native_views = []
    verts, tris = projector.verts, projector.tris
    for i in range(8):
        angle = i * np.pi / 4
        direction = (np.sin(angle), np.cos(angle), 0.)
        scale, offset = core.frame_view(hp, direction, None, 512, margin=.08)
        image, _, hit = core.render_view(p['pos'], p['idx'], p['uv'], native['base'],
                                         direction, scale, offset, 512)
        parts = parse(image, native_render=True)
        native_views.append({'name': f'native-{i}', 'image': parts, 'mask': hit,
                             'direction': direction, 'scale': scale, 'offset': offset})
    votes, _, coverage = project_cpu(surface, verts, tris, native_views, 3., _Depth(verts, tris),
                                     depth_tolerance=.002, semantic_votes=True)
    covered = surface['covered']
    rgb = native['base'][covered] / 255.
    # Same relative colour space as v1 template_head/native_inputs.py. Palettes
    # are learned anew, so blonde/white/coloured hair has no dark-hair threshold.
    colours = np.c_[rgb.mean(1) * .7, (rgb[:, 0] - rgb[:, 1]) * 1.5,
                     (rgb[:, 1] - rgb[:, 2]) * 1.5]
    head = region[covered]
    hair_seed = head & (votes[..., 0][covered] >= .85) & (coverage[covered] >= .35)
    skin_seed = head & (votes[..., 1][covered] >= .8) & (coverage[covered] >= .35)
    hair = np.zeros(covered.shape, np.float32)
    info = {'method': 'v1 relative native palettes + native multi-view segmentation',
            'selection_source': 'TRELLIS texture only', 'reference_used_for_selection': False,
            'native_hair_seed_texels': int(hair_seed.sum()), 'native_skin_seed_texels': int(skin_seed.sum())}
    if hair_seed.sum() >= 20 and skin_seed.sum() >= 20:
        hair_refs = np.percentile(colours[hair_seed], [20, 50, 80], axis=0)
        skin_refs = np.percentile(colours[skin_seed], [20, 50, 80], axis=0)
        dh = np.min(np.linalg.norm(colours[:, None] - hair_refs, axis=2), axis=1)
        ds = np.min(np.linalg.norm(colours[:, None] - skin_refs, axis=2), axis=1)
        selected = head & ((dh < ds * .95) | hair_seed)
        # Preserve confident native skin features (eyes, lips, ears and neck).
        selected &= ~(votes[..., 1][covered] >= .65)
        hair[covered] = selected
        info['palette_separation'] = float(np.linalg.norm(np.median(hair_refs, 0) - np.median(skin_refs, 0)))
    else:
        info['unclassified'] = 'Native texture did not provide reliable hair and skin seeds; no forced hair region'
    info['mesh_hair_texels'] = int((hair >= .5).sum())
    info['mask_sha256'] = hashlib.sha256(hair.astype(np.uint8).tobytes()).hexdigest()
    return hair, info, parse, hp


def _reference_hair_masks(views, hp, parse):
    """Reference labels restrict donors; this function cannot access the mesh mask."""
    for view in views:
        xy = core.view_coords(hp, view['direction'])[:, :2] * view['scale'] + view['offset']
        lo, hi = xy.min(0), xy.max(0)
        pad = (hi - lo) * .15
        height, width = view['image'].shape[:2]
        x0, y0 = np.maximum(0, np.floor(lo - pad)).astype(int)
        x1, y1 = np.minimum((width, height), np.ceil(hi + pad)).astype(int)
        if x1 <= x0 or y1 <= y0:
            raise ValueError('Head is outside a reference view')
        parts = parse(view['image'][y0:y1, x0:x1])
        view['parts'] = np.zeros(view['image'].shape, np.float32)
        view['parts'][y0:y1, x0:x1] = parts


def apply_mpfb_head_targets(raw, data, weights):
    """Transfer native MakeHuman target deltas at exactly corresponding vertices.
    The cut-neck boundary, index buffer, and UV coordinates are never changed.
    """
    from scipy.spatial import cKDTree
    model, binary = glb_io.read_glb(raw)
    if len(model['meshes']) != 1 or len(model['meshes'][0]['primitives']) != 1:
        raise ValueError('MPFB target transfer expects one isolated primitive')
    glp=model['meshes'][0]['primitives'][0]
    attrs=glp['attributes']
    visible=glb_io.primitives(model,binary)
    v=glb_io.accessor(model,binary,attrs['POSITION'])
    if len(visible)!=1 or not np.allclose(visible[0]['world'],v,atol=1e-7,rtol=0):
        raise ValueError('MPFB target transfer expects native head coordinates')
    f=glb_io.accessor(model,binary,glp['indices']).reshape(-1,3)
    tree=cKDTree(data['landmark'])
    dist,idx=tree.query(v)
    select=(dist<1.e-6)&(v[:,1]>1.365)
    if select.mean()<.96:
        raise ValueError('Head does not match the evaluated MPFB rest mesh')
    delta=np.zeros(v.shape,dtype=np.float64)
    for key,val in weights.items():
        if not key.startswith(('mouth-','nose-','l-ear-','r-ear-')) or not 0.<=float(val)<=1.:
            raise ValueError('Unknown or unbounded MPFB trial slider: '+key)
        delta[select]+=data[key][idx[select]]*float(val)
    updated=v.astype(np.float64)+delta
    if not np.isfinite(updated).all() or np.linalg.norm(delta,axis=1).max()>.017:
        raise ValueError('Native head adjustment exceeds the allowed trial displacement')
    def face_normal(pts):
        q=pts[f];return np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
    a=face_normal(v);b=face_normal(updated)
    if np.any((np.linalg.norm(a,axis=1)>1e-12)&
              (((a*b).sum(1)<=0)|(np.linalg.norm(b,axis=1)<1e-12))):
        raise ValueError('Stock target combination folded or collapsed a triangle')
    buf=bytearray(binary)
    def write(i,values):
        acc=model['accessors'][i];view=model['bufferViews'][acc['bufferView']]
        if acc['componentType']!=5126 or acc['type']!='VEC3' or len(values)!=acc['count']:
            raise ValueError('Unsupported MPFB position/normal array')
        np.ndarray((len(values),3),dtype='<f4',buffer=buf,
                   offset=view.get('byteOffset',0)+acc.get('byteOffset',0),
                   strides=(view.get('byteStride',12),4))[:]=values
    write(attrs['POSITION'],updated)
    acc=model['accessors'][attrs['POSITION']]
    acc.update(min=updated.min(0).tolist(),max=updated.max(0).tolist())
    if 'NORMAL' in attrs:
        n=glb_io.accessor(model,binary,attrs['NORMAL'])
        moved=np.linalg.norm(delta,axis=1)>1e-8
        ring=np.zeros(len(v),bool);ring[f[moved[f].any(1)].ravel()]=True
        _,unified=np.unique(np.round(v,7),axis=0,return_inverse=True)
        keep=np.zeros(int(unified.max())+1,bool);keep[unified[ring]]=True
        summed=np.zeros((len(keep),3),np.float64)
        for j in range(3):np.add.at(summed,unified[f[:,j]],b)
        ring=keep[unified]
        n[ring]=core.normalise(summed[unified[ring]])
        write(attrs['NORMAL'],n)
    else:
        moved=np.linalg.norm(delta,axis=1)>1e-8
    return glb_io._write(model, memoryview(buf), {}), {
        'method':'stock MPFB evaluated targets at exact head vertices',
        'weights':weights,'vertices_moved':int(moved.sum()),
        'exact_mapped_fraction':round(float(select.mean()),6),
        'max_mm':round(float(np.linalg.norm(delta,axis=1).max()*1000),3),
        'triangles':int(len(f)), 'neck_boundary_preserved':True, 'uv_and_indices_preserved':True
    }


def _align_front_to_mesh(view, verts, tris):
    """Register the donor against facial features in a shaded raster of the exact target."""
    from scipy.interpolate import RBFInterpolator
    from scipy import ndimage
    from .front_voxel_core import detect_landmarks, landmark_rms
    h, w = view['mask'].shape
    ids, bary, _ = core.depth_buffer(verts, tris, view['direction'], view['scale'],
                                    view['offset'], w, h, view.get('up'))
    mask = ids >= 0
    if not mask.any():
        raise ValueError('Front mesh raster was empty')
    unique, inv = np.unique(np.round(verts, 6), axis=0, return_inverse=True)
    vn = core.vertex_normals(unique, inv[tris])[inv]
    normals = core.normalise((vn[tris[ids[mask]]] * bary[mask, :, None]).sum(axis=1))
    primary = core.normalise(np.asarray([-.35, -.8, .47]))
    fill = core.normalise(np.asarray([.43, -.82, .13]))
    lum = .24 + .53 * np.maximum(normals @ primary, 0.) + .18 * np.maximum(normals @ fill, 0.)
    clay = np.full((h, w, 3), .51, np.float32)
    clay[mask] = lum[:, None] * np.asarray([1., .89, .79])
    def landmarks(image, foreground, label):
        y, x = np.where(foreground)
        extent = max(int(np.ptp(x)), int(np.ptp(y))) + 1
        side = min(h, w, round(extent * 1.07))
        x0 = int(np.clip(round((x.min()+x.max()-side)/2), 0, w-side))
        y0 = int(np.clip(round((y.min()+y.max()-side)/2), 0, h-side))
        pts, reason = detect_landmarks(image, foreground, (x0,y0,side))
        if pts is None or len(pts) < 468:
            raise ValueError('Front texture registration failed on ' + label + ': ' + str(reason))
        return pts
    target = landmarks(clay, mask, 'untextured MPFB geometry')
    donor = landmarks(view['image'] / 255., view['mask'], 'reference portrait')
    idx = [33, 133, 362, 263, 159, 145, 386, 374, 1, 2, 98, 327, 61, 291, 13, 17, 152, 70, 300]
    src, dst = target[idx], donor[idx]
    centre = (src.min(0) + src.max(0)) * .5
    unit = float(np.linalg.norm(src[0] - src[3]))
    if unit < 24 or np.max(np.linalg.norm(dst-src, axis=1)) > .27*unit:
        raise ValueError('Front texture registration rejected: unreliable landmark displacement')
    a = np.linspace(0., 2*np.pi, 20, endpoint=False)
    frame = centre + np.column_stack([np.cos(a), np.sin(a)]) * unit * [.89,.97]
    controls = (np.concatenate([src, frame]) - centre) / unit
    delta = np.concatenate([dst-src, np.zeros_like(frame)]) / unit
    yy, xx = np.indices((h, w), dtype=np.float32)
    ox, oy = xx.copy(), yy.copy()
    roi = ((xx-centre[0])/(.89*unit))**2 + ((yy-centre[1])/(.97*unit))**2
    zone = roi < 1.
    grid = np.column_stack([xx[zone], yy[zone]])
    for smoothing in (.0005, .003, .012, .038):
        fit = RBFInterpolator(controls, delta, kernel='thin_plate_spline', smoothing=smoothing)
        d = unit * fit((grid-centre)/unit) * core.smoothstep(1-roi[zone], 0., .25)[:, None]
        ox[zone], oy[zone] = grid.T + d.T
        gx = np.gradient(ox); gy = np.gradient(oy)
        jac = gx[1]*gy[0] - gx[0]*gy[1]
        if float(jac[zone].min()) > .28:
            break
    else:
        raise ValueError('Front texture landmark warp folded; no unaligned paint exported')
    warped = np.stack([ndimage.map_coordinates(view['image'][..., c], (oy, ox), order=1,
                                              mode='constant', cval=255.) for c in range(3)], -1)
    accepted = ndimage.map_coordinates(view['mask'].astype(np.float32), (oy, ox), order=1,
                                       mode='constant', cval=0.) >= .999
    after = np.column_stack([ndimage.map_coordinates(v, (src[:,1],src[:,0]), order=1) for v in (ox,oy)])
    report = {'method': 'local landmark alignment against unpainted target raster',
              'before_rms_px': landmark_rms(src,dst), 'after_rms_px': landmark_rms(after,dst),
              'min_jacobian': round(float(jac[zone].min()),3), 'features': len(idx),
              'eyes_rms_px': [landmark_rms(src[:8],dst[:8]),landmark_rms(after[:8],dst[:8])],
              'nose_rms_px': [landmark_rms(src[8:12],dst[8:12]),landmark_rms(after[8:12],dst[8:12])],
              'mouth_rms_px': [landmark_rms(src[12:16],dst[12:16]),landmark_rms(after[12:16],dst[12:16])]}
    if report['after_rms_px'] >= report['before_rms_px'] or report['after_rms_px'] > .04 * unit:
        raise ValueError(f'Front landmark fit did not converge: {report}')
    view.update(image=warped, mask=accepted, fit_strategy='silhouette_then_face_landmarks',
                feature_registration=report)


def _audit_wardrobe_uv_seams(p, atlas):
    # Match geometric edges even when a UV cut has split both vertex indices.
    f=p['idx']; v=p['pos']; u=p['uv']; uv=u[f]
    _, q=np.unique(np.round(v.astype('float64'),6),axis=0,return_inverse=True)
    q=q.reshape(-1)[f]
    a=q.ravel(); b=np.roll(q,-1,axis=1).ravel()
    key=np.minimum(a,b).astype(np.int64)*(len(v)+1)+np.maximum(a,b)
    order=np.argsort(key,kind='stable'); k=key[order]
    runs=np.r_[0,np.flatnonzero(np.diff(k))+1,len(k)]
    pair=order[np.repeat(runs[:-1][np.diff(runs)==2],2)+np.tile([0,1],(np.diff(runs)==2).sum())].reshape(-1,2)
    if not len(pair):return {'smooth_seam_edges':0,'samples':0}
    pos=v[f]; nn=np.cross(pos[:,1]-pos[:,0],pos[:,2]-pos[:,0])
    nn=nn/np.maximum(np.linalg.norm(nn,axis=1)[:,None],1e-16)
    i,j=pair[:,0]//3,pair[:,1]//3
    ix,jx=pair[:,0]%3,pair[:,1]%3
    reverse=a[pair[:,0]]!=a[pair[:,1]]
    i0,i1=uv[i,ix],uv[i,(ix+1)%3]
    j0,j1=np.where(reverse[:,None],uv[j,(jx+1)%3],uv[j,jx]),np.where(reverse[:,None],uv[j,jx],uv[j,(jx+1)%3])
    seams=(np.max(np.abs(i0-j0),axis=1)>1e-5)|(np.max(np.abs(i1-j1),axis=1)>1e-5)
    ok=seams & ((nn[i]*nn[j]).sum(1)>.82)
    if not np.any(ok):return {'smooth_seam_edges':0,'samples':0}
    def inward(a,b,c,t):
        uv=a*t+b*(1.-t); span=np.maximum(np.linalg.norm(c-uv,axis=1),1e-12)
        frac=np.minimum(.28,1.6/(span*atlas.shape[0]))
        return uv+(c-uv)*frac[:,None]
    gaps=[]
    for t in (.25,.5,.75):
        x=inward(i0[ok],i1[ok],uv[i[ok],(ix[ok]+2)%3],t)
        y=inward(j0[ok],j1[ok],uv[j[ok],(jx[ok]+2)%3],t)
        samples=np.concatenate([x,y]); samples[:,1]=1.-samples[:,1]  # Blender UV to atlas rows.
        coords=np.clip(np.floor(samples*atlas.shape[0]).astype(int),0,atlas.shape[0]-1)
        rgb=atlas[coords[:,1],coords[:,0]].astype('float32')
        lab=rgb_to_lab(rgb.reshape(-1,1,3)).reshape(-1,3)
        gaps.extend(np.linalg.norm(lab[:len(x)]-lab[len(x):],axis=1).tolist())
    return {'smooth_seam_edges':int(ok.sum()),'samples':len(gaps),'delta_e_p50':round(float(np.median(gaps)),3),
            'delta_e_p95':round(float(np.percentile(gaps,95)),3),'delta_e_over_15_pct':round(float(np.mean(np.array(gaps)>15)*100),3)}


def _project_ordered_head(surface, views, projector, *, wardrobe=False, thin_shell=False):
    if thin_shell:
        # Preserve the distinction between the front-facing lining and the
        # reverse-facing outer cloth even when thinner than normal depth slack.
        visibility = projector
        def projector(s, v):
            return project_cpu(s, visibility.verts, visibility.tris, v, visibility.sharpness,
                               visibility.depth, depth_tolerance=.003, signed_facing=True)
    covered = surface['covered']
    rgb = np.zeros(covered.shape + (3,), dtype=np.float32)
    owner = np.zeros(covered.shape, np.uint8)
    details = {}
    axes={}
    if wardrobe:
        for view in views:
            axes[view['name']]=surface['normals'] @ (-core.normalise(view['direction']))
    rejected=0
    for code, names in enumerate((('front',), ('left','right'), ('back',), ('top','bottom')), 1):
        best_cov = np.zeros(covered.shape, dtype=np.float32)
        unpainted = covered & (owner == 0)
        # Each lateral view can win within the same tier, never across tiers.
        for view in (v for v in views if v['name'] in names):
            color, weight, cov = projector(surface, [view])
            win = unpainted & (weight > 0) & (cov >= .24) & (cov > best_cov)
            if wardrobe and code==2:
                # Never let a low-angle side projection claim the back panel.
                score=axes[view['name']]
                eligible=(score>=.46)&(score>=.86*axes.get('back',0.))&(score>=.75*axes.get('front',0.))
                rejected+=int((win&~eligible).sum())
                win &= eligible
            rgb[win] = color[win]
            best_cov[win] = cov[win]
        claimed = best_cov > 0
        owner[claimed] = code
        details['+'.join(names)] = int(claimed.sum())
        if code == 1:
            front_snapshot = rgb[claimed].copy()
    if wardrobe:
        # Keep source ownership and the front immovable. Where paint has already
        # been accepted from a secondary donor, soften the low-confidence
        # joins against the direction-weighted projection. This cannot fill
        # previously untouched texels or change any locked front pixels.
        secondary=owner>1
        rgb_weighted,_,cov_weighted=projector(surface,views)
        dif=np.linalg.norm(rgb-rgb_weighted,axis=-1)
        mix=.84*core.smoothstep(dif,6.,25.)
        use=secondary&(cov_weighted>=.24)&(mix>.005)
        rgb[use]=rgb[use]*(1.-mix[use,None])+rgb_weighted[use]*mix[use,None]
        details['secondary_transition_texels']=int(use.sum())
    assert np.array_equal(rgb[owner == 1], front_snapshot)
    details['unseen'] = int((covered & (owner == 0)).sum())
    details['front_overwritten'] = 0
    if wardrobe:details['oblique_side_claims_rejected'] = rejected
    valid = (owner > 0).astype(np.float32)
    return {'surface': surface, 'front_rgb': None, 'rgb': rgb, 'weight': valid, 'coverage': valid,
            'alpha': (owner == 1).astype(np.float32), 'painted': owner == 1, 'ordered_owners': details}


def _project_primitive(p, native, views, projector, front_priority, head=None, surface=None):
    """head = {'nose', 'height_world', 'neck', 'native_hair'} on the head: measures the skin colour from the front view,
    classifies hair texels and keeps skin-coloured samples from all views off them.

    neck None: the head is the whole primitive (several primitives). neck set: the head region is the covered texels
    above the neck height (single-primitive mesh). native_hair False (no native colour): no native hair classification.
    """
    if surface is None:
        surface = _surface(p, native['size'])
    covered = surface['covered']
    front = next(v for v in views if v['name'] == 'front')
    others = [v for v in views if v['name'] != 'front']
    front_rgb, _, front_cov = projector(surface, [front])
    raw_front_cov = front_cov
    painted = covered & (front_cov >= FRONT_PAINTED)
    extra = {}
    reject = None
    if head is not None:
        region = covered
        if head.get('neck') is not None:
            region = covered & (surface['positions'][..., 2] >= head['neck'])
            if native.get('head_region') is not None:
                region = covered & (region | native['head_region'])
        skin_lab, skin_info = _skin_colour(surface['positions'], painted & region, front_rgb, head['nose'],
                                           head['height_world'])
        if head.get('neck') is None:
            head_height = float(np.ptp(p['pos'][:, 2]))
        else:
            head_height = head.get('region_height', HEAD_REGION_FRACTION * head['height_world'])
        if head.get('native_hair', True):
            try:
                hair, semantic_info, parse, hp = _semantic_hair(p, native, surface, projector, region)
                _reference_hair_masks(views, hp, parse)
                extra['semantic_hair'] = semantic_info
            except (ImportError, OSError, ValueError, RuntimeError) as error:
                raise ValueError('TRELLIS hair segmentation failed; no unprotected paint was exported: ' + str(error)) from error
            reject = {'hair': hair, 'skin_lab': skin_lab, 'stats': {}}
            # The front can also miss the mesh silhouette. Measure skin first,
            # then apply the same mesh-space hair protection to its samples.
            front_rgb, _, front_cov = projector(surface, [front], reject)
            painted = covered & (front_cov >= FRONT_PAINTED)
        else:
            hair = np.zeros(covered.shape, np.float32)
        extra.update({'skin_lab': skin_lab, 'skin_info': skin_info, 'hair': hair, 'region': region,
                      'hair_skin_lab': skin_lab})
    if front_priority:
        other_rgb, other_w, other_cov = projector(surface, others, reject)
        front_visible = front_cov > 0
        alpha = np.where(front_visible, core.smoothstep(front_cov, FRONT_LO, FRONT_HI), 0.).astype(np.float32)
        alpha = np.where(front_visible & (other_w <= 0), 1., alpha).astype(np.float32)
        rgb = alpha[..., None] * front_rgb + (1 - alpha[..., None]) * other_rgb
        weight = (front_visible | (other_w > 0)).astype(np.float32)
        coverage = np.maximum(front_cov, other_cov).astype(np.float32)
        raw_other = other_cov
    else:
        if reject is not None:
            reject['stats'] = {}
        rgb, weight, coverage = projector(surface, views, reject)
        alpha = painted.astype(np.float32)
        raw_other = None
    if reject is not None:
        raw = reject['stats'].pop('raw_coverage')
        raw_total = np.maximum(raw_front_cov, raw) if front_priority else raw
        hair_on = extra['hair'] >= 0.5
        stats = reject['stats']
        stats['hair_texels'] = int(hair_on.sum())
        stats['policy'] = 'fixed TRELLIS hair region accepts reference hair only'
        stats['region_texels'] = int(extra['region'].sum())
        stats['region_source'] = 'texture_source head primitive' if native.get('head_region') is not None else 'target head region'
        stats['moved_to_fill'] = int((covered & (raw_total >= NATIVE_HI) & (coverage < NATIVE_HI) & hair_on).sum())
        stats['fully_to_fill'] = int((covered & (raw_total >= NATIVE_LO) & (coverage < NATIVE_LO) & hair_on).sum())
        extra['hair_stats'] = stats
        # Hair fill donors come only from views which explicitly see hair. This
        # keeps neck colour out of the fill even when another sample was rejected.
        from scipy import ndimage
        donor_views = []
        for view in views:
            if 'parts' not in view:
                continue
            donor = dict(view)
            donor['mask'] = view['mask'] & ndimage.binary_erosion(view['parts'][..., 0] >= .65, iterations=2)
            donor_views.append(donor)
        if donor_views:
            donor_rgb, _, donor_cov = projector(surface, donor_views)
            extra.update({'hair_rgb': donor_rgb, 'hair_coverage': donor_cov})
    return dict({'surface': surface, 'front_rgb': front_rgb, 'rgb': rgb.astype(np.float32),
                 'weight': weight, 'coverage': coverage, 'alpha': alpha, 'painted': painted}, **extra)


def _skin_colour(positions, painted, colour, nose, height_world):
    pts = positions[painted]
    cols = colour[painted]
    dist = np.linalg.norm(pts - nose, axis=1)
    radius = SKIN_RADIUS_FRACTION * height_world
    selected = dist <= radius
    for _ in range(3):
        if selected.sum() >= 50:
            break
        radius *= 1.5                                      # widen only when too few texels
        selected = dist <= radius
    if selected.sum() < 20:
        raise ValueError('Too few front-painted face texels near the nose to measure the skin colour')
    lab = rgb_to_lab(cols[selected])
    skin_lab = np.median(lab, axis=0)
    info = {'rgb': _hex(lab_to_rgb(skin_lab)), 'lab': [round(float(v), 2) for v in skin_lab],
            'samples': int(selected.sum()), 'radius_fraction': round(float(radius / height_world), 4)}
    return skin_lab, info


# ---------------------------------------------------------------- entry point



def _repair_belt_albedo(albedo, st, views, covered):
    """Keep the brass and leather tooling, remove camera contamination at seams."""
    from scipy.spatial import cKDTree
    if not covered.any():
        return albedo
    xyz=np.zeros(covered.shape+(3,),np.float32)
    xyz[covered]=st['pos_c']
    lo=st['pos_c'].min(axis=0); span=np.ptp(st['pos_c'],axis=0)
    front=(xyz[...,1]<=lo[1]+.25*span[1]) & (np.abs(xyz[...,0]-lo[0]-.5*span[0])<=.20*span[0])
    rear=next(v for v in views if v['name']=='back')
    rgb=rear['image'][rear['mask']]
    lum=rgb.mean(axis=1)
    pal=rgb[(rgb[:,0]-rgb[:,2]>8)&(lum>19)&(lum<116)]
    if len(pal)<100:raise ValueError('Belt has no reliable brown leather donor')
    base=np.median(pal,axis=0); center=float(base.mean())
    brightness=albedo.mean(axis=2); chroma=albedo[...,0]-albedo[...,2]
    stable=covered & ~front & (chroma>7)&(brightness>.65*center)&(brightness<1.60*center)
    replace=covered & ~front & ((chroma<6)|(brightness<.56*center)|(brightness>1.9*center))
    spl=albedo.copy()
    if stable.any() and replace.any():
        q=xyz[stable]; rgb_good=albedo[stable]
        if len(q)>80000:
            step=int(np.ceil(len(q)/80000));q=q[::step];rgb_good=rgb_good[::step]
        _,ii=cKDTree(q).query(xyz[replace],k=min(5,len(q)),workers=2)
        colors=rgb_good[ii];colors=colors.mean(axis=1) if colors.ndim==3 else colors
        spl[replace]=colors
    # Blend low-frequency exposure jumps across photo boundaries, preserving
    # scaled fine leather grain and protecting the front buckle and its keeper.
    lum2=spl.mean(axis=2)
    tone=np.clip(lum2,.72*center,1.36*center)
    corr=np.clip(tone-lum2,-35,35)
    edge=(xyz[...,2]<lo[2]+.13*span[2])|(xyz[...,2]>lo[2]+.86*span[2])
    mix=np.where(edge,.90,.67)
    area=covered & ~front
    spl[area]=(spl[area]+(mix[area]*corr[area])[:,None])*.89+base*.11
    spl=core.push_pull(spl,covered)
    print(f'Waist belt donor repair: {int(replace.sum())} outlier texels; buckle protected',flush=True)
    return np.clip(spl,0,255).astype(np.float32)


def paint(glb, images, *, sharpness=3.0, front_priority=True, normal_strength=1.0, texture_size=0,
          backend=None, texture_source=None, back_detail_image=None, part_mode="full_character",
          projection_policy="legacy", uniform_front_scale=1., uniform_front_anchor_y=233., mpfb_morph_report=None, front_eye_mask=None, spheres_own_eyes=False):
    """Paint a merged head + body GLB from the four views.

    images: dict with 'front_image', 'left_image', 'back_image', 'right_image' (H x W x 3, 0..255).
    texture_source: optional GLB bytes of the original textured mesh (same world space). Every target texel takes the
    base colour and metallic-roughness of the source surface nearest to it; the target's own atlas is then not used.
    Without it, a target with no base colour texture gets a grey native colour (warned in the report).
    Returns dict: glb (bytes), report (dict), previews (list of PNG bytes), views_png (bytes).
    """
    started = time.perf_counter()
    timings = {}
    warnings = []
    if mpfb_morph_report and mpfb_morph_report.get('six_voxel_fill'):
        return mpfb_ordered_six_view_voxel_fill(glb, images, mpfb_morph_report['six_voxel_fill'])
    if projection_policy in ('ordered_wardrobe_regions', 'ordered_thin_wardrobe') and part_mode not in ('wardrobe_piece','wardrobe_ring'):
        raise ValueError('Ordered wardrobe regions requires an isolated garment')
    green_diagnostic = projection_policy in ('flat_green_control', 'raw_front_on_green')
    flat_green = projection_policy == 'flat_green_control'
    raw_front = images['front_image'].copy() if green_diagnostic else None
    foreground_policy=(mpfb_morph_report or {}).get('front_mask_policy')
    figure_masks={}
    if part_mode not in ('full_character', 'bald_head', 'hair_only', 'headless_body', 'wardrobe_piece', 'wardrobe_ring', 'uncut_mpfb'):
        raise ValueError('Invalid isolated part mode')
    isolated = part_mode != 'full_character'
    if isolated and (texture_source is not None or back_detail_image is not None):
        raise ValueError('Isolated parts only accept their own four view donors')
    if isolated:
        # The v10 references use #808080. Legacy passes still use white.
        changed = {}
        for key, image in images.items():
            img = np.asarray(image, np.float32).copy()
            # On the gray portrait, convert the known neutral backdrop only
            # for silhouette/mask fitting; later restore the original RGB donor.
            neutral = np.all(np.abs(img[..., :3] - 128.0) <= (3.01 if green_diagnostic else .51), axis=-1)
            if part_mode == 'uncut_mpfb' and green_diagnostic and key=='front_image' and foreground_policy=='qwen_aligned_rgb':
                from scipy import ndimage
                rgb=img[...,:3]
                border=np.concatenate((rgb[0],rgb[-1],rgb[:,0],rgb[:,-1]))
                bg=np.median(border,axis=0)
                thr=max(7.,float(np.percentile(np.max(np.abs(border-bg),axis=-1),99))+4.)
                if np.ptp(bg)>4. or thr>16.:
                    raise ValueError('Qwen paint donor needs a clean neutral background')
                delta=np.max(np.abs(rgb-bg),axis=-1)
                fg=ndimage.binary_closing(delta>thr,iterations=1)
                labels,_=ndimage.label(fg)
                sizes=np.bincount(labels.ravel());sizes[0]=0
                if sizes.max()<.06*delta.size:
                    raise ValueError('Qwen paint donor has no complete figure')
                figure_masks[key]=ndimage.binary_fill_holes(labels==sizes.argmax())
                neutral=~figure_masks[key]
            elif part_mode == 'uncut_mpfb' and green_diagnostic and key == 'front_image':
                # This donor has a neutral gray backdrop with a vignette. Ignore its
                # luminance across the whole image, and retain the subject's true RGB.
                from scipy import ndimage
                chroma=np.ptp(img[..., :3],axis=-1)
                edge=np.concatenate((chroma[0],chroma[-1],chroma[:,0],chroma[:,-1]))
                fg=ndimage.binary_closing(chroma>max(7,np.percentile(edge,99)+4),iterations=2)
                labels,_=ndimage.label(fg)
                counts=np.bincount(labels.ravel()); counts[0]=0
                if counts.max() < .05 * chroma.size:
                    raise ValueError('Could not isolate the full-body reference from its neutral background')
                fg=ndimage.binary_fill_holes(labels==counts.argmax())
                neutral=~fg
            img[..., :3][neutral] = 255.0
            changed[key] = img
        images = changed
    model, binary = glb_io.read_glb(glb)
    raw = glb_io.primitives(model, binary)
    if not raw:
        raise ValueError('The GLB contains no triangle mesh')
    materials = [p['material'] for p in raw]
    if len(set(materials)) != len(materials):
        raise ValueError('Each primitive needs its own material to be painted')
    prims = [_prepare(p) for p in raw]
    del raw
    verts, tris = _combined(prims)
    missing = [key for key, *_ in VIEW_INPUTS if key not in images]
    if missing and not green_diagnostic:
        raise ValueError(f'Missing input(s): {", ".join(missing)}')
    timings['read'] = round(time.perf_counter() - started, 2)

    t = time.perf_counter()
    texture = None
    if texture_source is not None:
        if _source_has_textures(texture_source):
            texture = _TextureSource(texture_source)
        else:
            warnings.append('texture_source has no colour textures (untextured mesh): ignored')
    timings['texture_source'] = round(time.perf_counter() - t, 2)

    t = time.perf_counter()
    views = plan_views(images, verts, tris, part_mode=part_mode, figure_masks=figure_masks)
    if green_diagnostic:
        if part_mode not in ('bald_head', 'uncut_mpfb') or len(views) != 1:
            raise ValueError('Green diagnostic requires a head or intact MPFB and one front view')
        views[0]['image'] = raw_front
        if mpfb_morph_report is not None:
            fixed=mpfb_morph_report['frozen_camera']
            views[0]['scale']=float(fixed['scale'])
            views[0]['offset']=np.array(fixed['offset'],np.float64)
        views[0]['fit_strategy'] = 'orthographic_fit_no_image_warp'
        if not flat_green and float(uniform_front_scale) != 1.:
            f = float(uniform_front_scale)
            view = views[0]
            y = float(uniform_front_anchor_y)
            if not .75 <= f <= 1.25 or not 0. <= y < view['image'].shape[0]:
                raise ValueError('Uniform front placement is outside the diagnostic range')
            anchor = np.array([view['offset'][0],y],np.float64)
            view['offset'] = anchor + (view['offset']-anchor)/f
            view['scale'] /= f
            view['fit_strategy'] = 'uniform_scale_about_crown_no_stretch'
            view['uniform_placement'] = {'scale_x':f,'scale_y':f,
                                         'pivot_px':[float(v) for v in anchor]}
    if projection_policy == 'aligned_front_sides_back':
        if part_mode != 'bald_head':
            raise ValueError('Landmark-aligned ordered paint requires a separate bald head')
        _align_front_to_mesh(next(v for v in views if v['name'] == 'front'), verts, tris)
    timings['fit_views'] = round(time.perf_counter() - t, 2)

    head = _head_index(prims)
    height_world = float(np.ptp(verts[:, 2]))
    # One primitive (head and body fused): the head is the top 13 % of the mesh height, found inside the mesh.
    # Several primitives: the head is the primitive whose top is highest, as before.
    head_mode = 'neck' if len(prims) == 1 else 'primitive'
    neck = float(verts[:, 2].max()) - HEAD_REGION_FRACTION * height_world if head_mode == 'neck' else None
    region_height = HEAD_REGION_FRACTION * height_world
    if head_mode == 'neck' and texture is not None and texture.separate_head:
        # The generic top-13% crop can miss the nose on stylized proportions and
        # measure the fringe as skin. Use the actual source head, not body height.
        neck = texture.head_bottom
        region_height = texture.head_height
    nose = None if isolated else _nose(prims[head], None if neck is None else prims[head]['pos'][:, 2] >= neck)
    head_info = {'nose': nose, 'height_world': height_world, 'neck': neck, 'region_height': region_height}
    projector = _Projector(verts, tris, float(sharpness), backend or detect_backend())

    t = time.perf_counter()
    stages = {}
    skin_lab, skin_info = None, None
    order = [head] + [i for i in range(len(prims)) if i != head]
    for i in order:
        p = prims[i]
        size = _target_size(model, binary, p, texture_size)
        surface = _surface(p, size)
        if texture is not None:
            native = _native_from_source(surface, texture, size, height_world)
        else:
            native = _native(model, binary, p, size)
        if not isolated and i == head and native['mode'] == 'grey':
            raise ValueError('Hair-safe painting requires the original TRELLIS texture; connect the textured original mesh to texture_source')
        head_arg = dict(head_info, native_hair=native['mode'] != 'grey') if i == head and not isolated else None
        if green_diagnostic:
            covered = surface['covered']
            if flat_green:
                rgb = np.zeros(covered.shape+(3,),np.float32)
                keep = np.zeros_like(covered)
            else:
                rgb, weight, cov = projector(surface, views)
                direction = core.normalise(views[0]['direction'])
                front_facing = (surface['normals'] @ (-direction)) >= .12
                keep = covered & front_facing & (weight > 0) & (cov >= .12)
                if mpfb_morph_report and mpfb_morph_report.get('eye_windows'):
                    rgb,keep,eye_added = mpfb_trial_eye_front_projection(surface,views[0],verts,tris,rgb,keep,
                                                                          mpfb_morph_report['eye_windows'])
                    mpfb_morph_report['extra_eye_texels']=eye_added
                if mpfb_morph_report and mpfb_morph_report.get('front_edge_px'):
                    rgb, keep, edge_added = _mpfb_front_edge_donor(
                        surface, views[0], projector.depth, rgb, keep, mpfb_morph_report['front_edge_px'])
                    mpfb_morph_report['front_edge_texels'] = edge_added
                if front_eye_mask is not None and part_mode == 'uncut_mpfb':
                    rgb, keep, eye_fill = _mpfb_fill_native_eye_texture(
                        surface, views[0], verts, tris, rgb, keep, front_eye_mask, spheres_own_eyes)
                    if mpfb_morph_report is not None:
                        mpfb_morph_report['eye_texture_fill'] = eye_fill
                    if not eye_fill['texels_added'] and eye_fill['eyes_detected'] != 2:
                        warnings.append('Eye texture fill needs two detected eye regions')
                if mpfb_morph_report and mpfb_morph_report.get('voxel_color_trial'):
                    pitch=mpfb_morph_report['voxel_color_trial']['pitch_mm']
                    rgb,stats=mpfb_front_voxel_colours(surface,views[0],verts,tris,rgb,keep,pitch)
                    mpfb_morph_report['voxel_color_stats']=stats


            flags = keep.astype(np.float32)
            stage = {'surface':surface, 'front_rgb':None, 'painted':keep, 'alpha':flags,
                     'rgb':rgb,'weight':flags,'coverage':flags,
                     'ordered_owners':{'front':int(keep.sum()),'untouched_green':int((covered & ~keep).sum())}}
        else:
            stage = (_project_ordered_head(surface, views, projector, wardrobe=projection_policy in ('ordered_wardrobe_regions','ordered_thin_wardrobe'), thin_shell=projection_policy=='ordered_thin_wardrobe') if projection_policy in ('aligned_front_sides_back','ordered_uncut_mpfb','ordered_wardrobe_regions','ordered_thin_wardrobe')
                 else _project_primitive(p, native, views, projector, front_priority, head_arg, surface))
        stage.update({'native': native, 'prim': p, 'index': i})
        if i == head and not isolated:
            skin_lab, skin_info = stage.pop('skin_lab'), stage.pop('skin_info')
            if stage.get('semantic_hair', {}).get('method') == 'skipped':
                warnings.append('Hair correction skipped: ' + stage['semantic_hair']['reason'])
        stage['covered'] = surface['covered']
        stage['pos_c'] = surface['positions'][stage['covered']].astype(np.float32)
        stage.pop('front_rgb')
        stage.pop('surface')
        del surface
        stages[i] = stage
    timings['project'] = round(time.perf_counter() - t, 2)
    if any(st['native']['mode'] == 'grey' for st in stages.values()):
        warnings.append('no texture_source: armour metal and hidden colours are guessed')
    if not isolated and stages[head]['native']['mode'] == 'grey':
        warnings.append('no native colour on the head: native hair classification and the side-view skin '
                        'rejection on hair are off (hair is classified from the painted colour only)')

    t = time.perf_counter()
    t_fill = time.perf_counter()
    source = _PaintedSurface(stages, verts, height_world)
    hair_source = _PaintedSurface(stages, verts, height_world, only_hair=True)
    if isolated and source.tree is None and not green_diagnostic:
        raise ValueError('The isolated part had no reliable visible paint donors')
    if any(np.any(st.get('hair', 0) >= .5) for st in stages.values()) and hair_source.tree is None:
        raise ValueError('Hair was segmented but no confident reference hair samples were found; no skin fallback was exported')
    timings['spatial_sources'] = round(time.perf_counter() - t_fill, 2)
    results, prim_reports, hair_masks, segmentation_previews = {}, [], [], []
    skin_total = hair_total = covered_total = 0
    distances = []
    for i in range(len(prims)):
        st = stages[i]
        p, native = st['prim'], st['native']
        covered_mask = st['covered']
        region_hair = st.get('hair', np.zeros(covered_mask.shape, np.float32)) >= .5
        hair_masks.append(_png(region_hair.astype(np.uint8) * 255))
        native_preview = native['base'].copy()
        native_preview[region_hair] = native_preview[region_hair] * .4 + np.array([180., 60., 235.]) * .6
        segmentation_previews.append(_png(np.clip(native_preview, 0, 255)))
        if 'distance_pct' in native:
            distances.append(native.pop('distance_pct'))
        if native['mode'] == 'grey':
            matched, match_report = native['base'], {'samples': 0, 'clusters': 0, 'applied': False,
                                                     'changed_texels': 0, 'skipped': 'no native colour'}
        else:
            matched, match_report = match_native(native['base'], st['rgb'], st['coverage'], covered_mask)
        if green_diagnostic:
            albedo = core.push_pull(np.where(st['painted'][...,None], st['rgb'],
                                     np.array([21.,195.,78.],np.float32)), covered_mask)
            spatial_w = np.zeros(covered_mask.shape,np.float32)
            fill_info = {'untouched': 'flat green; no inpainting or other donor'}
        else:
            fallback, spatial_w, fill_info = hidden_fill(st, matched, source, height_world, hair_source)
            albedo = core.combine(st['rgb'], st['weight'], st['coverage'], covered_mask, None, fallback_colour=fallback)
            del fallback
        albedo = np.clip(albedo, 0, 255).astype(np.float32)
        if part_mode=="wardrobe_ring":
            albedo=_repair_belt_albedo(albedo,st,views,covered_mask)
        lab = rgb_to_lab(albedo)
        metal_ok = native['B'] < 128
        skin = np.zeros(albedo.shape[:2], np.float32)
        if part_mode == 'bald_head':
            skin[covered_mask] = 1.0
        if skin_lab is not None:
            dist = np.sqrt(((lab - skin_lab) ** 2).sum(-1))
            skin = ((1. - core.smoothstep(dist, SKIN_LAB_LO, SKIN_LAB_HI)) * (metal_ok & covered_mask)).astype(np.float32)
        hair = np.zeros(albedo.shape[:2], bool)
        if part_mode == 'hair_only':
            hair = covered_mask.copy()
        if i == head and skin_lab is not None:
            hair = covered_mask & (st['hair'] >= .5) & metal_ok
            skin[hair] = 0.
        hairf = hair.astype(np.float32)
        green = native['G'] * (1 - skin) + SKIN_ROUGHNESS * 255. * skin
        green = np.where(hair, HAIR_ROUGHNESS * 255., green)
        blue = native['B'] * (1 - skin) * (1 - hairf)
        mr = np.stack([native['R'], green, blue], axis=-1).astype(np.float32)
        mr = core.push_pull(mr, covered_mask)
        mr = np.clip(np.floor(mr + .5), 0, 255).astype(np.uint8)
        k = np.where(hair, K_HAIR, K_ARMOUR * (1 - skin) + K_SKIN * skin) * float(normal_strength)
        normal = normal_map(albedo, covered_mask, k.astype(np.float32))
        albedo_out = np.clip(np.floor(albedo + .5), 0, 255).astype(np.uint8)
        native_mask = covered_mask & (st['coverage'] < NATIVE_LO)
        front_mask = covered_mask & ~native_mask & (st['alpha'] >= 0.5)
        other_mask = covered_mask & ~native_mask & ~front_mask
        n_cov = max(int(covered_mask.sum()), 1)
        spatial_mask = native_mask & (spatial_w >= 0.5)
        native_only = native_mask & ~spatial_mask
        skin_total += int((skin > 0.5).sum())
        hair_total += int(hair.sum())
        covered_total += int(covered_mask.sum())
        preview = Image.fromarray(albedo_out).resize((min(1024, albedo_out.shape[1]),) * 2, Image.LANCZOS)
        buffer = io.BytesIO()
        preview.save(buffer, format='PNG')
        results[p['material']] = {'baseColor': _png(albedo_out), 'metallicRoughness': _png(mr),
                                  'normal': _png(normal)}
        if isolated:
            role = part_mode
        elif head_mode == 'neck':
            role = 'fused (head region and body)'
        else:
            role = 'head' if i == head else 'body'
        prim_reports.append({
            'primitive': i, 'role': role, 'mesh': p['mesh'], 'native_mode': native['mode'],
            'material': p['material'], 'texels': native['size'], 'atlas_size': native['atlas_size'],
            'texture_transfer': native.get('transfer'),
            'triangles': int(len(p['idx'])), 'covered_texels': int(covered_mask.sum()),
            'front_painted': round(float(front_mask.sum()) / n_cov, 4),
            'other_painted': round(float(other_mask.sum()) / n_cov, 4),
            'hidden_filled': round(float(native_mask.sum()) / n_cov, 4),
            'spatial_filled': round(float(spatial_mask.sum()) / n_cov, 4),
            'native_filled': round(float(native_only.sum()) / n_cov, 4),
            'spatial_fill': fill_info,
            'skin_fraction': round(float((skin > 0.5).sum()) / n_cov, 4),
            'hair_fraction': round(float(hair.sum()) / n_cov, 4),
            'native_match': match_report,
            'hair_skin_rejection': st.get('hair_stats'),
            'semantic_hair': st.get('semantic_hair'),
            'ordered_owners': st.get('ordered_owners'),
            'uv_seam_audit': _audit_wardrobe_uv_seams(p, albedo_out) if projection_policy in ('ordered_wardrobe_regions','ordered_thin_wardrobe') else None,
            'preview': buffer.getvalue()})
    timings['paint_maps'] = round(time.perf_counter() - t, 2)

    t = time.perf_counter()
    glb_out = glb_io.repaint(model, binary, results)
    back_detail_report = None
    if back_detail_image is not None:
        detail = paint_back_detail(glb_out, back_detail_image, backend=backend)
        glb_out = detail['glb']
        back_detail_report = detail['report']
    timings['write_glb'] = round(time.perf_counter() - t, 2)

    depth = projector.depth
    views_png = _views_png(views, depth)
    previews = [entry.pop('preview') for entry in prim_reports]
    if back_detail_report is not None:
        previews = detail['previews']
    gltf_nose = None if nose is None else [float(nose[0]), float(nose[2]), float(-nose[1])]
    texture_source_report = None
    if texture is not None:
        every = np.concatenate(distances) if distances else np.zeros(1, np.float32)
        texture_source_report = {
            'triangles': texture.triangles, 'vertices': texture.vertices,
            'texels': int(sum(entry['texture_transfer']['texels'] for entry in prim_reports if entry['texture_transfer'])),
            'median_pct': round(float(np.median(every)), 3), 'p95_pct': round(float(np.percentile(every, 95)), 3),
            'max_pct': round(float(every.max()), 3), 'limit_pct': round(100 * SOURCE_MAX_MEDIAN, 1)}
    report = {
        'method': 'Character Studio Reference Paint: v1 projection, front priority, spatial + native fallback',
        'back_detail': back_detail_report,
        'warnings': warnings,
        'texture_source': texture_source_report,
        'head_region': {'mode': head_mode, 'fraction': HEAD_REGION_FRACTION,
                        'neck_gltf_y': None if neck is None else round(neck, 5)},
        'spatial_sources': {'painted_texels': int(source.sources), 'voxels': int(getattr(source, 'voxels', 0)),
                            'hair_painted_texels': int(hair_source.sources),
                            'grid': int(source.res), 'near': SPATIAL_NEAR, 'far': SPATIAL_FAR},
        'sharpness': float(sharpness), 'front_priority': bool(front_priority),
        'normal_strength': float(normal_strength), 'texture_size': int(texture_size),
        'backend': projector.backend, 'notes': projector.notes,
        'views': [{'name': v['name'], 'input': v['input'], 'iou': round(v['iou'], 4),
                   'scale': round(v['scale'], 4), 'offset': [round(float(o), 2) for o in v['offset']],
                   'mirrored': v['mirrored'], 'pocket_pixels': v['pocket_pixels'],
                   'fit_strategy': v.get('fit_strategy', 'complete_mesh'),
                   'feature_registration': v.get('feature_registration'),
                   'uniform_placement': v.get('uniform_placement')} for v in views],
        'projection_policy': projection_policy,
        'mpfb_morph': mpfb_morph_report,
        'nose_gltf': None if gltf_nose is None else [round(x, 5) for x in gltf_nose],
        'part_mode': part_mode,
        'skin': skin_info,
        'masks': {'skin_fraction_of_covered': round(skin_total / max(covered_total, 1), 4),
                  'hair_fraction_of_covered': round(hair_total / max(covered_total, 1), 4)},
        'primitives': prim_reports,
        'timings_s': dict(timings, total=round(time.perf_counter() - started, 2)),
    }
    return {'glb': glb_out, 'report': report, 'previews': previews, 'views_png': views_png,
            'hair_masks': hair_masks, 'segmentation_previews': segmentation_previews}


def paint_back_detail(glb, image, *, backend=None):
    """Back reference overlay on the existing atlas; geometry and PBR maps are retained.

    Signed normals restrict this pass to the rear cone. Depth and foreground
    tests prevent through-painting. A narrow angular feather retains side paint.
    The source remains at its original resolution, independent of other views.
    """
    started = time.perf_counter()
    model, binary = glb_io.read_glb(glb)
    prims = [_prepare(p) for p in glb_io.primitives(model, binary)]
    verts, tris = _combined(prims)
    views = plan_views({'back_image': image}, verts, tris)
    projector = _Projector(verts, tris, 3., backend or detect_backend())
    paints, records, masks, previews = {}, [], [], []
    for p in prims:
        size = _target_size(model, binary, p, 0)
        native = _native(model, binary, p, size)
        if native['mode'] == 'grey':
            continue
        surface = _surface(p, size)
        rgb, weight, coverage = project_cpu(surface, verts, tris, views, 3., projector.depth,
                                            depth_tolerance=.002)
        facing = surface['normals'][..., 1]  # back is Blender +Y / glTF -Z
        alpha = core.smoothstep(facing, .65, .9) * (weight > 0) * surface['covered']
        # Do not blend unregistered reference background at silhouette edges.
        alpha *= core.smoothstep(coverage, .65, .9)
        base = np.clip(np.floor(native['base'] + .5), 0, 255).astype(np.uint8)
        # A different reference silhouette must not turn exposed skin into hair,
        # or paint bright metal over dark cloth. Compare local average colour,
        # leaving high-frequency reference detail out of this confidence test.
        reference_low = np.asarray(Image.fromarray(np.clip(image, 0, 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(max(2., np.asarray(image).shape[0] * .006))), np.float32)
        low_view = dict(views[0], image=reference_low)
        low_rgb, _, _ = project_cpu(surface, verts, tris, [low_view], 3., projector.depth,
                                    depth_tolerance=.002)
        distance = np.linalg.norm(rgb_to_lab(native['base']) - rgb_to_lab(low_rgb), axis=-1)
        alpha *= 1. - core.smoothstep(distance, 25., 45.)
        protected = surface['covered'] & (facing <= .65)
        alpha[core.dilate(protected, 2)] = 0.  # retain the bilinear footprint at protected UV edges
        out = base.copy()
        selected = alpha > 0
        out[selected] = np.clip(np.floor(base[selected] * (1 - alpha[selected, None]) +
                                         rgb[selected] * alpha[selected, None] + .5), 0, 255).astype(np.uint8)
        changed = np.any(out != base, axis=-1)
        protected = surface['covered'] & (facing <= .65)
        if np.any(changed & protected):
            raise RuntimeError('Back detail modified protected front/side texels')
        paints[p['material']] = {'baseColor': _png(out)}
        records.append({'material': p['material'], 'covered_texels': int(surface['covered'].sum()),
                        'changed_texels': int(changed.sum()), 'protected_texels': int(protected.sum()),
                        'protected_changed': int((changed & protected).sum()), 'atlas_size': size})
        masks.append(_png(np.clip(alpha * 255, 0, 255).astype(np.uint8)))
        previews.append(_png(out))
    report = {'method': 'occlusion-aware back-only reference overlay', 'source_size': list(np.asarray(image).shape[:2]),
              'facing_feather': [.65, .9], 'material_lab_feather': [25., 45.],
              'depth_tolerance': .002, 'iou': views[0]['iou'],
              'geometry_changed': False, 'pbr_maps_changed': False, 'primitives': records,
              'seconds': round(time.perf_counter() - started, 2)}
    return {'glb': glb_io.repaint(model, binary, paints), 'report': report,
            'previews': previews, 'masks': masks, 'views_png': _views_png(views, projector.depth)}
