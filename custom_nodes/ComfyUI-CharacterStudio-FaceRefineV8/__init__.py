"""Character Studio v8: face-view sampling and masked diffuse-only reprojection."""
import importlib
import importlib.util
import logging
from pathlib import Path
from functools import lru_cache
import numpy as np
import cv2
import torch
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
import comfy.utils
import comfy.model_management
import folder_paths

LOG=logging.getLogger(__name__)
TAG='CS_FACE_V8_PROJECTION'
OVAL=(10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109)
FEATURES=((33,133,159,145,70,105),(362,263,386,374,300,334),(61,291,13,14,17,0))

@lru_cache(maxsize=1)
def raster():
    p=Path(__file__).parent.parent/'ComfyUI-CharacterStudio-ReferencePaint'/'projection_raster.py'
    spec=importlib.util.spec_from_file_location('cs_v8_shared_raster',p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m.rasterise

@lru_cache(maxsize=1)
def detector():
    from comfy_extras.nodes_mediapipe import FaceLandmarkerModel
    path=folder_paths.get_full_path_or_raise('detection','mediapipe_face_fp32.safetensors')
    return FaceLandmarkerModel(comfy.utils.load_torch_file(path,safe_load=True))

def rgb8(img):
    return np.uint8(np.clip(np.asarray(img)[...,:3]*255+.5,0,255))

def ease(a,b,x):
    t=np.clip((x-a)/max(b-a,1e-8),0,1)
    return t*t*(3-2*t)

def material_protection(rgb, visible):
    # Reuse the same local semantic parser already used by facial geometry.
    # The render is an exact aligned square crop; do not redetect another box.
    import nodes
    cls=nodes.NODE_CLASS_MAPPINGS['CharacterStudioFrontVoxelPaint']
    package=cls.__module__.rsplit('.',1)[0]
    core=importlib.import_module('.front_voxel_core',package)
    size=rgb.shape[0]
    parts=core.raw_head_parts(rgb.astype(np.float32)/255.,visible,crop_box=(0,0,size))
    if parts is None:
        raise ValueError('Character Studio v8: local parser required to protect hair during face refinement')
    _,probs,names=parts
    keys=[names[k] for k in ('hair','hat','headwear','eye_g','cloth') if k in names]
    if not keys or 'hair' not in names:
        raise ValueError('Character Studio v8: parser did not include a hair class')
    labels=probs.argmax(0)
    hard=np.isin(labels,keys)|(np.max(probs[keys],axis=0)>.43)
    hard=cv2.dilate(hard.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
    hard=cv2.resize(hard.astype(np.uint8),(size,size),interpolation=cv2.INTER_NEAREST).astype(bool)
    return hard


def mask_for(rgb,depth,side,side_mask_expand_pct=0):
    d=detector(); det=[]
    for variant in ('full','short'):
        det=d.detect_batch([rgb],num_faces=1,score_thresh=.36,variant=variant)[0]
        if det: break
    if not det:
        return np.zeros(depth.shape,np.float32),None
    lm=np.asarray(det[0]['landmarks_xy'],np.float32)
    size=rgb.shape[0]
    if lm.shape[0] < 468 or lm.shape[1]!=2 or not np.isfinite(lm).all():
        return np.zeros(depth.shape,np.float32),None
    p=lm[list(OVAL)]; lo=p.min(0);hi=p.max(0)
    w,h=hi-lo
    if not (.14*size < w < .86*size and .20*size<h<.94*size and np.all(lo>=0) and np.all(hi<size)):
        return np.zeros(depth.shape,np.float32),None
    vis=np.isfinite(depth)
    m=Image.new('1',(size,size));draw=ImageDraw.Draw(m)
    draw.polygon([tuple(x) for x in p],fill=1)
    field=np.asarray(m).copy() & vis
    # For the cheeks use a broad skin-similarity guard based on pixels sampled from
    # that face, not a fixed skin-tone or a character-specific image mask.
    if side:
        lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB).astype(np.float32)
        seeds=np.clip(np.rint(lm[[50,101,118,123,187,205,280,330,347,352,411,425]]).astype(int),0,size-1)
        tones=lab[seeds[:,1],seeds[:,0]]
        yy,xx=np.ogrid[:size,:size]
        samples=np.sum((lab[:,:,None,1:]-tones[None,None,:,1:])**2,axis=-1)
        chroma=(samples.min(2)<23**2)
        # Widen the transfer region, not the entire painted texture. Only extend
        # into visible pixels near this character's skin color and below the eye line.
        if side_mask_expand_pct:
            reach=max(1.,min(.20,side_mask_expand_pct/100.)*w)
            lightness=np.min(np.abs(lab[:,:,None,0]-tones[None,None,:,0]),axis=-1)
            lower=(yy>min(lm[33,1],lm[263,1])+.035*h)&(yy<hi[1]+.065*h)
            close=(distance_transform_edt(~field)<=reach)
            field |= close & vis & lower & (samples.min(2)<17**2) & (lightness<29)
        for group in FEATURES:
            q=lm[list(group)]; cen=q.mean(0)
            rx,ry=np.maximum(np.ptp(q,axis=0)*[.72,.78],[.044*w,.040*h])
            field &= ((xx-cen[0])/rx)**2+((yy-cen[1])/ry)**2>1
        field &= chroma
    protected=material_protection(rgb,vis)
    LOG.warning('Character Studio v8 %s protected hair/accessory pixels %d',
                'side' if side else 'front',int(np.count_nonzero(field&protected)))
    field &= ~protected
    feather=max(7,(.068 if side and side_mask_expand_pct else .032)*h)
    value=ease(0,feather,distance_transform_edt(field)).astype(np.float32)
    return value,p

def camera(v, angle, center, span, size):
    a=np.deg2rad(angle); fw=np.array([np.sin(a),0,np.cos(a)],np.float32)
    rt=np.array([np.cos(a),0,-np.sin(a)],np.float32)
    p=v-center
    return np.column_stack((p@rt,-p[:,1]))*(size/span)+size*.5,-p@fw

def draw_view(v,f,uv,atlas,angle,center,span,size,side_mask_expand_pct=0):
    xy,z=camera(v,angle,center,span,size)
    ids,bc,depth=raster()(xy,z,f,size,size)
    valid=ids>=0
    clr=np.full((size,size,3),38,np.uint8)
    u=np.einsum('ijk,ij->ik',uv[f[ids[valid]]],bc[valid])
    h,w=atlas.shape[:2]
    coords=np.clip(np.floor(u*[w,h]).astype(np.int32),0,[w-1,h-1])
    clr[valid]=rgb8(atlas[coords[:,1],coords[:,0]])
    m,poly=mask_for(clr,depth,angle!=0,side_mask_expand_pct)
    return clr,{'xy':xy,'z':z,'depth':depth,'mask':m,'poly':poly}

def geom(mesh):
    from comfy_extras.nodes_mesh_postprocess import _normalize_uvs_to_unit
    assert mesh.uvs is not None, 'Character Studio v8 needs baked mesh UVs'
    assert mesh.vertices.shape[0]==1,'Character Studio v8 expects one mesh per stage'
    nv=int(mesh.vertex_counts[0]) if mesh.vertex_counts is not None else mesh.vertices.shape[1]
    nf=int(mesh.face_counts[0]) if mesh.face_counts is not None else mesh.faces.shape[1]
    v=mesh.vertices[0,:nv].detach().cpu().float().numpy()
    f=mesh.faces[0,:nf].detach().cpu().numpy().astype(np.int32)
    uv=_normalize_uvs_to_unit(mesh.uvs[0,:nv].detach().cpu().float().numpy())
    lo,hi=np.percentile(v,[.15,99.85],axis=0)
    height=float(hi[1]-lo[1])
    if not np.isfinite(height) or height<=1e-5: raise ValueError('Invalid character height')
    crop=np.any(v[f,1]>(hi[1]-.29*height),axis=1)
    f=f[crop]
    used=np.unique(f)
    lookup=np.full(len(v),-1,np.int32);lookup[used]=np.arange(len(used),dtype=np.int32)
    head=v[(v[:,1]>hi[1]-.18*height)&(v[:,1]<hi[1]+.03*height)]
    center=np.array([np.median(head[:,0]),hi[1]-.087*height,np.median(head[:,2])],np.float32)
    return v[used],lookup[f],uv[used],center,height

def values(im,x,y):
    h,w=im.shape[:2]
    x=np.clip(x-.5,0,w-1.0001);y=np.clip(y-.5,0,h-1.0001)
    a=x.astype(np.int32);b=y.astype(np.int32);fx=x-a;fy=y-b
    if im.ndim==3: fx=fx[:,None];fy=fy[:,None]
    return (im[b,a]*(1-fx)+im[b,a+1]*fx)*(1-fy)+(im[b+1,a]*(1-fx)+im[b+1,a+1]*fx)*fy

class CharacterStudioFaceViewsV8:
    CATEGORY='Character Studio/v8'
    FUNCTION='render'
    RETURN_TYPES=('IMAGE','IMAGE','IMAGE',TAG)
    RETURN_NAMES=('front','left_cheek','right_cheek','projection')
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'mesh':('MESH',),'base_color':('IMAGE',),'crop_size':('INT',{'default':640,'min':512,'max':1024,'step':64})},'optional':{'side_mask_expand_pct':('INT',{'default':0,'min':0,'max':20,'step':1,'tooltip':'Widen only the side cheek masks; 0 preserves original v8 behavior.'})}}
    def render(self,mesh,base_color,crop_size,side_mask_expand_pct=0):
        atlas=base_color[0].detach().cpu().float().numpy()
        v,f,uv,center,height=geom(mesh)
        results=[draw_view(v,f,uv,atlas,a,center,.218*height,crop_size,side_mask_expand_pct) for a in (0,-50,50)]
        # No reliable frontal detection: do not try independently editing a profile.
        if results[0][1]['poly'] is None:
            for _,view in results: view['mask'][:]=0
            LOG.warning('Character Studio v8: no reliable face; original atlas will pass through.')
        LOG.warning('Character Studio v8 render: mask pixels %s',[int(np.count_nonzero(x[1]['mask'])) for x in results])
        images=[torch.from_numpy(x[0].astype(np.float32)/255.)[None] for x in results]
        return (*images, (f,uv,height,[x[1] for x in results]))

class CharacterStudioApplyFaceV8:
    CATEGORY='Character Studio/v8'
    FUNCTION='apply'
    RETURN_TYPES=('IMAGE',)
    RETURN_NAMES=('base_color',)
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'base_color':('IMAGE',),'projection':(TAG,),'front':('IMAGE',),'left_cheek':('IMAGE',),'right_cheek':('IMAGE',)}}
    def apply(self,base_color,projection,front,left_cheek,right_cheek):
        f,uv,extent,views=projection
        if not views[0]['mask'].any(): return (base_color,)
        samples=[x[0].detach().cpu().float().numpy()[...,:3] for x in (front,left_cheek,right_cheek)]
        if any(s.shape[:2]!=d['mask'].shape for s,d in zip(samples,views)):
            raise ValueError('Character Studio v8: do not resize the sampled face crops')
        source=base_color[0].detach().cpu().float().numpy()
        dst=source.copy(); h,w=source.shape[:2]
        keep=np.zeros(len(f),bool)
        for view in views:
            ys,xs=np.nonzero(view['mask'])
            if not len(xs):continue
            corners=view['xy'][f]
            keep|=np.all(corners.max(1)>[xs.min(),ys.min()],axis=1)&np.all(corners.min(1)<[xs.max()+1,ys.max()+1],axis=1)
        f=f[keep]
        if not len(f):return (base_color,)
        pixels=uv*[w,h]; boxes=pixels[f]; mins=boxes.min(1); maxs=boxes.max(1)
        tiles=int(np.ceil(h/512))*int(np.ceil(w/512)); count=np.zeros(3,np.int64)
        pb=comfy.utils.ProgressBar(tiles)
        frontal=np.zeros_like(views[0]['mask'])
        q=views[0]['poly']
        # Make the sides yield strongly to frontal features; peripheral overlap can still blend.
        left,top=q.min(0); right,bot=q.max(0)
        yy,xx=np.ogrid[:frontal.shape[0],:frontal.shape[1]]
        frontal=(1.-ease(.47,.76,np.abs(xx-(left+right)/2)/max((right-left)/2,1))).astype(np.float32)
        frontal=np.broadcast_to(frontal,views[0]['mask'].shape).copy()*views[0]['mask']
        for y in range(0,h,512):
            for x in range(0,w,512):
                comfy.model_management.throw_exception_if_processing_interrupted()
                tw,th=min(w-x,512),min(h-y,512)
                sel=np.all(maxs>[x,y],axis=1)&np.all(mins<[x+tw,y+th],axis=1)
                if not np.any(sel):pb.update(1);continue
                ff=f[sel]
                ids,bary,_=raster()(pixels-[x,y],np.zeros(len(uv),np.float32),ff,tw,th)
                rows,cols=np.where(ids>=0)
                if len(rows):
                    tri=ff[ids[rows,cols]]
                    bc=bary[rows,cols]
                    original=source[rows+y,cols+x,:3]
                    mixed=original.copy()
                    front_guard=np.zeros(len(rows),np.float32)
                    for k,(s,d) in enumerate(zip(samples,views)):
                        if not d['mask'].any():continue
                        p=np.einsum('ijk,ij->ik',d['xy'][tri],bc)
                        z=(d['z'][tri]*bc).sum(1)
                        size=d['mask'].shape[0]
                        xx0,yy0=p.T
                        ix=np.clip(xx0.astype(int),0,size-1);iy=np.clip(yy0.astype(int),0,size-1)
                        visible=(xx0>=0)&(xx0<size)&(yy0>=0)&(yy0<size)&(np.abs(z-d['depth'][iy,ix])<.0017*extent)
                        opacity=values(d['mask'],xx0,yy0)*visible
                        if k==0: front_guard=values(frontal,xx0,yy0)*visible
                        else: opacity*=.94*(1-front_guard)
                        good=opacity>.003
                        if np.any(good):
                            ww=opacity[good,None]
                            target=values(s,xx0[good],yy0[good])
                            mixed[good]=mixed[good]*(1-ww)+target*ww
                            count[k]+=good.sum()
                    dst[rows+y,cols+x,:3]=mixed
                pb.update(1)
        LOG.warning('Character Studio v8 mapped front/cheek texels %s',count.tolist())
        return (torch.from_numpy(dst).unsqueeze(0),)

NODE_CLASS_MAPPINGS={c.__name__:c for c in (CharacterStudioFaceViewsV8,CharacterStudioApplyFaceV8)}
NODE_DISPLAY_NAME_MAPPINGS={'CharacterStudioFaceViewsV8':'Character Studio v8: Render Face Views','CharacterStudioApplyFaceV8':'Character Studio v8: Apply Face and Cheeks'}

