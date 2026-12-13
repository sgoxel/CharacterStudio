"""Character Studio transition tools. CPU, float32, sRGB inputs."""
import numpy as np
import torch
from scipy.ndimage import uniform_filter

def linear(a):
    return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)

def srgb(a):
    a=a.clip(0,1)
    return np.where(a<=.0031308,12.92*a,1.055*a**(1/2.4)-.055)

def array(t):
    a=t.detach().cpu().float().numpy()
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite input")
    return a.clip(0,1)

def images(t):
    if t.ndim!=4 or t.shape[-1]!=3:
        raise ValueError("Expected RGB image batch")
    return array(t)

def masks(t,shape,shared=False):
    a=array(t)
    if a.ndim==2:
        a=a[None]
    if shared and a.shape==(1,*shape[1:]):
        return np.broadcast_to(a,shape)
    if a.shape!=shape:
        raise ValueError(f"Expected masks {shape}, got {a.shape}")
    return a

def number(default,maximum=1.,minimum=0.):
    return ("FLOAT",dict(default=default,min=minimum,max=maximum,step=.05))

def integer(default,maximum,minimum=1):
    return ("INT",dict(default=default,min=minimum,max=maximum))

def logmedian(rgb,valid):
    if valid.sum()<32:
        raise ValueError("Need at least 32 selected skin pixels per view")
    return np.log2(np.maximum(np.median(linear(rgb[valid]),axis=0),.002))

def adjustment(delta,strength,cap):
    return np.exp2(strength*np.clip(delta,-cap,cap))

class Harmonizer:
    CATEGORY="Character Studio/Textures"
    FUNCTION="run"
    RETURN_TYPES=("IMAGE","IMAGE")
    RETURN_NAMES=("calibrated","comparison")
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":dict(image=("IMAGE",),skin=("MASK",),
            views_per_row=integer(6,16),front_index=integer(0,63,0),
            strength=number(.6),max_stops=number(.45,2.))}

    def run(self,image,skin,views_per_row=6,front_index=0,strength=.6,max_stops=.45):
        a=images(image)
        b,h,w,_=a.shape
        m=masks(skin,(b,h,w))
        n=views_per_row
        if w%n or front_index>=(n if n>1 else b):
            raise ValueError("Check strip width and zero-based front index")
        out=a.copy()
        for group in (range(b) if n>1 else [0]):
            slots=[(group,slice(j*w//n,(j+1)*w//n)) for j in range(n)] if n>1 else [(j,slice(None)) for j in range(b)]
            def stats(i,s):
                return logmedian(a[i,:,s],m[i,:,s]>.5)
            fi,fs=slots[front_index]
            if (m[fi,:,fs]>.5).sum()<32:
                continue
            ref=stats(fi,fs)
            for j,(i,s) in enumerate(slots):
                if j==front_index or not strength or (m[i,:,s]>.5).sum()<32:
                    continue
                gain=adjustment(ref-stats(i,s),strength,max_stops)
                src=a[i,:,s]
                out[i,:,s]=src+m[i,:,s,None]*(srgb(linear(src)*gain)-src)
        return torch.from_numpy(out),torch.from_numpy(np.concatenate([a,out],axis=2))


def blur(a,r):
    size=(2*r+1,2*r+1)+(1,)*(a.ndim-2)
    for _ in range(2):
        a=uniform_filter(a,size,mode="constant")
    return a

def low(rgb,mask,r):
    return blur(rgb*mask[...,None],r)/np.maximum(blur(mask,r)[...,None],1e-6)


class ProjectionBlender:
    CATEGORY=Harmonizer.CATEGORY
    FUNCTION="run"
    RETURN_TYPES=("IMAGE","MASK","MASK")
    RETURN_NAMES=("texture","uncovered_skin","overlap")
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":dict(projected=("IMAGE",),visibility=("MASK",),
            source_skin=("MASK",),target_skin=("MASK",),original=("IMAGE",),
            exponent=number(2.,8.,.25),radius=integer(24,128),
            match=number(.65)), "optional":{"facing":("MASK",)}}

    def run(self,projected,visibility,source_skin,target_skin,original,
            exponent=2.,radius=24,match=.65,facing=None):
        views=images(projected)
        n,h,w,_=views.shape
        shape=(n,h,w)
        base=images(original)
        if base.shape!=(1,h,w,3):
            raise ValueError("Original must be one aligned RGB texture")
        target=masks(target_skin,(1,h,w))[0]
        weights=masks(visibility,shape)*masks(source_skin,shape)
        weights*=target[None]>.01
        if facing is not None:
            weights*=masks(facing,shape)**exponent
        weights[weights<.001]=0
        count=(weights>0).sum(0)
        # Solve relative exposure and channel gains over the overlap graph.
        rows,values=[],[]
        if match:
            for i in range(n):
                for j in range(i):
                    common=(weights[i]>.15)&(weights[j]>.15)
                    if common.sum()<32:
                        continue
                    row=np.zeros(n)
                    row[i],row[j]=1,-1
                    rows.append(row[1:])
                    values.append(logmedian(views[j],common)-logmedian(views[i],common))
        offsets=np.zeros((n,3),np.float32)
        if rows:
            offsets[1:]=np.linalg.lstsq(rows,values,rcond=None)[0]
        sums=[np.zeros_like(base[0]) for _ in range(3)]
        den=[np.zeros((h,w),np.float32) for _ in sums]
        for view,weight,offset in zip(views,weights,offsets):
            valid=weight>0
            if not valid.any():
                continue
            rgb=linear(view)*adjustment(offset,match,.5)
            small=max(1,radius//5)
            mid=low(rgb,valid.astype(np.float32),small)
            broad=low(rgb,valid.astype(np.float32),radius)
            for k,(band,wt) in enumerate(((broad,blur(weight,radius)*valid),
                       (mid-broad,blur(weight,small)*valid),(rgb-mid,weight**2))):
                sums[k]+=band*wt[...,None]
                den[k]+=wt
        result=sum(s/np.maximum(d[...,None],1e-12) for s,d in zip(sums,den))
        mix=(target*(count>0))[...,None]
        out=base[0]+mix*(srgb(result)-base[0])
        return tuple(torch.from_numpy(x[None].astype(np.float32)) for x in
                     (out,target*(count==0),count>1))

NODE_CLASS_MAPPINGS={"CharacterStudio_ColorHarmonizer":Harmonizer,
                     "CharacterStudio_ProjectionBlender":ProjectionBlender}
NODE_DISPLAY_NAME_MAPPINGS={"CharacterStudio_ColorHarmonizer":"Character Studio • Color Harmonizer",
                            "CharacterStudio_ProjectionBlender":"Character Studio • Projection Blender"}

# Stage 9 adapter: pack original rasters without resampling, then crop back.
from scipy import ndimage

class Stage9SkinInputs:
    CATEGORY=Harmonizer.CATEGORY
    FUNCTION="run"
    RETURN_TYPES=("IMAGE","MASK")
    RETURN_NAMES=("image_batch","skin_batch")
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {k:("IMAGE",) for k in ("front","left","back")}}
    def run(self,front,left,back):
        items=[images(v) for v in (front,left,back)]
        if any(v.shape[0]!=1 for v in items):
            raise ValueError("Stage 9 expects a single image for each camera")
        h,w=(max(v.shape[i] for v in items) for i in (1,2))
        rgb=np.zeros((3,h,w,3),np.float32)
        skin=np.zeros((3,h,w),np.float32)
        for i,v in enumerate(items):
            a=v[0]; hh,ww=a.shape[:2]; rgb[i,:hh,:ww]=a
            r,g,b=a.transpose(2,0,1)
            keep=(r-g>.047)&(g-b>.018)&(r-b>.085)&(r<.92)&(g>.28)
            edge=max(2,round(min(hh,ww)*3/1024))
            keep=ndimage.binary_opening(keep,iterations=edge)
            keep=ndimage.binary_erosion(keep,iterations=edge)
            mask=ndimage.gaussian_filter(keep.astype(np.float32),max(1.,edge/3))*keep
            # Fail closed on content with insufficient reliable skin: skip that
            # camera in the consumer via a separate eligibility check there.
            skin[i,:hh,:ww]=mask
        return torch.from_numpy(rgb),torch.from_numpy(skin)

class Stage9UnpackDonors:
    CATEGORY=Harmonizer.CATEGORY
    FUNCTION="run"
    RETURN_TYPES=("IMAGE","IMAGE")
    RETURN_NAMES=("left","back")
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {k:("IMAGE",) for k in ("calibrated","left_original","back_original")}}
    def run(self,calibrated,left_original,back_original):
        return tuple(calibrated[i:i+1,:a.shape[1],:a.shape[2],:].contiguous()
                     for i,a in enumerate((left_original,back_original),1))

NODE_CLASS_MAPPINGS.update({"CharacterStudio_Stage9SkinInputs":Stage9SkinInputs,"CharacterStudio_Stage9UnpackDonors":Stage9UnpackDonors})
NODE_DISPLAY_NAME_MAPPINGS.update({"CharacterStudio_Stage9SkinInputs":"Character Studio - Skin-masked view batch","CharacterStudio_Stage9UnpackDonors":"Character Studio - Restore native donor sizes"})
