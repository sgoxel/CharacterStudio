"""Character Studio • approximate diffuse color recovery from sRGB views."""
import numpy as np
from scipy.ndimage import gaussian_filter, label


def foreground(rgb):
    corners = rgb[[0,0,-1,-1],[0,-1,0,-1]]
    bg = np.median(corners,axis=0)
    if np.max(abs(corners-bg)) > .035:
        return np.ones(rgb.shape[:2],np.float32)
    distance = np.max(abs(rgb-bg),axis=-1)
    regions,_ = label(distance < .035)
    border = np.unique(np.concatenate([regions[0],regions[-1],regions[:,0],regions[:,-1]]))
    exterior = np.isin(regions,border[border!=0])
    return np.where(exterior,np.clip((distance-.009)/.026,0,1),1).astype(np.float32)


def correct(rgb,mask=None,shadows=.75,highlights=.65,radius=5.,limit=1.6,
            mode="auto",background="auto"):
    rgb = np.asarray(rgb,dtype=np.float32)
    if mask is None:
        mask = foreground(rgb) if background=="auto" else np.ones(rgb.shape[:2],np.float32)
    w = np.clip(mask,0,1)
    lin = np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
    y = lin @ np.array([.2126,.7152,.0722],np.float32)
    logy = np.log2(np.maximum(y,.0001))
    # Separate warm skin tones from neutral garments on studio renders.
    warm = np.clip(((rgb[...,0]-rgb[...,2])/(rgb.sum(-1)+.01)-.028)/.067,0,1)
    groups = [warm,1-warm] if mode=="auto" else [np.ones_like(w)]
    gain = np.zeros_like(y)
    for group in groups:
        weight = group*w
        valid = (weight>.5)&(y>.002)
        if not valid.any():
            continue
        target = np.percentile(logy[valid],56).astype(np.float32)
        sigma = max(.6,radius*min(y.shape)/1024)
        def smooth(scale):
            support = gaussian_filter(weight,scale)
            return gaussian_filter(logy*weight,scale)/np.maximum(support,1e-6)
        base = .8*smooth(sigma)+.2*smooth(sigma*2.5)
        delta = np.clip(target-base,-limit,limit)
        gain += group*delta*np.where(delta>0,np.float32(shadows),np.float32(highlights))
    gain *= w
    # Limit amplification before any color channel saturates.
    gain = np.minimum(gain,-np.log2(np.maximum(lin.max(-1),1e-6)))
    out = lin*np.exp2(gain[...,None])
    out = np.where(out<=.0031308,12.92*out,1.055*out**(1/2.4)-.055)
    return np.where(gain[...,None]==0,rgb,out.clip(0,1)),gain


class CharacterStudio_AlbedoExtractor:
    CATEGORY = "Character Studio/Textures"
    FUNCTION = "extract"
    RETURN_TYPES = ("IMAGE","IMAGE","MASK")
    RETURN_NAMES = ("albedo","comparison","correction_amount")

    @classmethod
    def INPUT_TYPES(cls):
        strength = {"min":0.,"max":1.,"step":.05}
        return {"required":{
            "image":("IMAGE",),
            "shadows":("FLOAT",dict(strength,default=.75)),
            "highlights":("FLOAT",dict(strength,default=.65)),
            "radius":("FLOAT",{"default":5.,"min":1.,"max":24.,"step":.5}),
            "limit":("FLOAT",{"default":1.6,"min":.1,"max":4.,"step":.1}),
            "mode":(["auto","single_material"],),
            "background":(["auto","process_all"],),
            "views_per_row":("INT",{"default":1,"min":1,"max":16})},
            "optional":{"mask":("MASK",)}}

    def extract(self,image,shadows=.75,highlights=.65,radius=5.,limit=1.6,
                mode="auto",background="auto",views_per_row=1,mask=None):
        import torch
        if image.ndim!=4 or image.shape[-1]!=3:
            raise ValueError("Expected RGB IMAGE [batch,height,width,3].")
        b,h,width,_ = image.shape
        if width%views_per_row:
            raise ValueError("Image width must divide evenly into views.")
        if mask is not None:
            if mask.ndim==2:
                mask=mask.unsqueeze(0)
            if mask.ndim!=3 or mask.shape[0] not in (1,b) or mask.shape[1:]!=(h,width):
                raise ValueError("Provide a matching foreground mask or disconnect it for auto background.")
            mask=mask.detach().cpu().float().numpy()
        src=image.detach().cpu().float()
        out=torch.empty_like(src)
        amount=torch.empty((b,h,width),dtype=torch.float32,device="cpu")
        step=width//views_per_row
        for i in range(b):
            for x in range(0,width,step):
                sl=slice(x,x+step)
                m=None if mask is None else mask[i%len(mask),:,sl]
                result,gain=correct(src[i,:,sl].numpy(),m,shadows,highlights,radius,limit,mode,background)
                out[i,:,sl]=torch.from_numpy(result)
                amount[i,:,sl]=torch.from_numpy(abs(gain)/limit)
        return out,torch.cat((src,out),dim=2),amount


NODE_CLASS_MAPPINGS={"CharacterStudio_AlbedoExtractor":CharacterStudio_AlbedoExtractor}
NODE_DISPLAY_NAME_MAPPINGS={"CharacterStudio_AlbedoExtractor":"Character Studio • Albedo Extractor"}
