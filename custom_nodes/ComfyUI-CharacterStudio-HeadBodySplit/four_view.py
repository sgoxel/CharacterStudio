"""Four-view alternative to the original single-front Head / Body Split node."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from scipy.ndimage import binary_erosion, distance_transform_edt
import folder_paths

from .nodes import (STUDIO, ensure_runtime, model_scale, to_pil, to_tensor, input_background,
                    panel_mask, reference_measures, run_split, square, square_mask, on_background)

VIEWS = ('front', 'left', 'back', 'right')


def padded_bounds(mask, padding=8):
    ys, xs = np.where(mask)
    if not len(xs):
        raise ValueError('Four-view split found an empty part; see the segmentation log.')
    return (max(0,int(xs.min())-padding), max(0,int(ys.min())-padding),
            min(mask.shape[1],int(xs.max())+padding+1), min(mask.shape[0],int(ys.max())+padding+1))


def part_frame(source_box, pixel_size, padding_percent=2.):
    width, height = pixel_size
    inner = max(1,round(1024/(1.+float(padding_percent)/100.)))
    outer = (1024-inner)//2
    scale = inner/max(width,height)
    fitted = [max(1,round(width*scale)), max(1,round(height*scale))]
    return {'sourceBox':list(source_box), 'contentSize':fitted,
            'paddingXY':[outer+(inner-fitted[0])//2,outer+(inner-fitted[1])//2],
            'paddingPercent':float(padding_percent), 'padFactor':1.+float(padding_percent)/100.,
            'sourcePixelsPerOutputPixel':[(source_box[2]-source_box[0])/fitted[0],(source_box[3]-source_box[1])/fitted[1]]}


def clean_input_matte(rgba, background, semantic_background, edge_radius=2):
    if background != (255,255,255):
        return rgba
    array=np.asarray(rgba).astype(np.float32)
    rgb=array[...,:3]
    semantic=np.asarray(semantic_background)>127
    # Only parser-confirmed background is colour-keyed. White hats, clothing
    # and highlights classified as foreground keep their original opacity.
    coverage=np.where(semantic,np.clip((255.-rgb.min(2))/20.,0.,1.),1.)
    # Estimate edge coverage against the nearest opaque interior colour. This
    # removes the original white matte even where a binary mask includes it.
    # White foreground is protected when its interior is also close to white.
    core=binary_erosion((array[...,3]*coverage)>230,iterations=max(1,int(edge_radius)),border_value=0)
    if core.any():
        indices=distance_transform_edt(~core,return_distances=False,return_indices=True)
        interior=rgb[indices[0],indices[1]]
        direction=interior-255.
        energy=(direction*direction).sum(2)
        edge_coverage=np.clip(((rgb-255.)*direction).sum(2)/np.maximum(energy,1.),0.,1.)
        edge=(~core) & (rgb.min(2)>200.) & (energy>64.**2)
        coverage=np.where(edge,np.minimum(coverage,edge_coverage),coverage)
    straight=(rgb-255.*(1.-coverage[...,None]))/np.maximum(coverage[...,None],1./255.)
    return Image.fromarray(np.uint8(np.clip(np.round(np.dstack([straight,array[...,3]*coverage])),0,255)))


def pixal_part(rgba, models, padding_percent, preserve_lines=False):
    inner = max(1,round(1024/(1.+float(padding_percent)/100.)))
    image,factor = square(on_background(rgba,(0,0,0)),models,size=inner,preserve_lines=preserve_lines,background=(0,0,0))
    mask = square_mask(rgba.getchannel('A'),factor,size=inner)
    # Keep the already-composited antialiased edge; remove neural upscale colour
    # outside the mask without multiplying its alpha a second time.
    rgb = np.asarray(image).copy(); rgb[np.asarray(mask)==0] = 0
    canvas = Image.new('RGB',(1024,1024),(0,0,0)); alpha = Image.new('L',(1024,1024),0)
    offset = ((1024-inner)//2,(1024-inner)//2)
    canvas.paste(Image.fromarray(rgb),offset); alpha.paste(mask,offset)
    return canvas,alpha,factor


class CharacterStudioFourViewHeadBodySplit:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            **{view:('IMAGE', {'tooltip':f'Stage 3 {view} view. Full-frame registration is preserved; no independent recentering.'}) for view in VIEWS},
            'upscale_model_2x':('UPSCALE_MODEL',), 'upscale_model_4x':('UPSCALE_MODEL',), 'upscale_model_8x':('UPSCALE_MODEL',),
        }, 'optional': {
            'neck_offset_px':('FLOAT',{'default':0.,'step':1.,'tooltip':'Move the single front-derived cut down (+) or up (-), in source pixels, equally for all four views.'}),
            'padding_percent':('FLOAT',{'default':2.,'min':0.,'max':1000.,'step':.1,'tooltip':'Shared viewport expansion in percent: 2 means pad factor 1.02 (object spans about 98.04% at its widest). Connect the padding_percent output to Pixal3D Multi-View Conditioning.'}),
            'fov_degrees':('FLOAT',{'default':20.,'min':1.,'max':170.,'step':.01,'tooltip':'Shared horizontal camera FOV assumption. Connect the fov output to Pixal3D Multi-View Conditioning.'})}}


    RETURN_TYPES = ('IMAGE',)*8+('STRING',)+('MASK',)*8+('FLOAT','FLOAT')
    RETURN_NAMES = tuple('head_'+v for v in VIEWS)+tuple('body_'+v for v in VIEWS)+('split_info',)+tuple('head_mask_'+v for v in VIEWS)+tuple('body_mask_'+v for v in VIEWS)+('padding_percent','fov')
    FUNCTION = 'split'
    CATEGORY = 'Character Studio'
    OUTPUT_NODE = True
    DESCRIPTION = ('Four registered Stage 3 views split with a front-derived neck plane. All heads share one crop, scale and padding; '
                   'all bodies share another. Outputs are composited on black with configurable shared Pixal3D padding. Semantic/SAM2 masks exclude shoulder equipment from heads. Matching 1024-square masks included. '
                   'This preserves reference registration; it does not warp inconsistent source poses into agreement.')

    def split(self, front, left, back, right, upscale_model_2x, upscale_model_4x, upscale_model_8x, neck_offset_px=0., padding_percent=2., fov_degrees=20.):
        models = {2:upscale_model_2x,4:upscale_model_4x,8:upscale_model_8x}
        for factor, model in models.items():
            if model_scale(model) != factor:
                raise ValueError(f'upscale_model_{factor}x must be a {factor}x NMKD model')
        ensure_runtime()
        originals = [to_pil(tensor) for tensor in (front,left,back,right)]
        canvas_size = originals[0].size
        images, mappings, backgrounds = [], {}, []
        for view, original in zip(VIEWS, originals):
            background = input_background(original); backgrounds.append(background)
            fitted = ImageOps.contain(original,canvas_size,Image.Resampling.LANCZOS)
            offset = ((canvas_size[0]-fitted.width)//2,(canvas_size[1]-fitted.height)//2)
            image = Image.new('RGB',canvas_size,background); image.paste(fitted,offset); images.append(image)
            mappings[view] = {'originalSize':list(original.size),'scaleXY':[fitted.width/original.width,fitted.height/original.height],'offsetXY':list(offset)}
        worker = STUDIO/'four_view_split.py'
        digest = hashlib.sha256(b''.join(np.asarray(im).tobytes() for im in images)+worker.read_bytes()+repr((neck_offset_px,padding_percent,fov_degrees)).encode()).hexdigest()[:16]
        subfolder = 'character_studio_four_view/'+digest
        work = Path(folder_paths.get_temp_directory())/subfolder; work.mkdir(parents=True,exist_ok=True)
        foregrounds = []
        for view,image in zip(VIEWS,images):
            foreground = panel_mask(np.asarray(image)); foregrounds.append(foreground)
            analysis = np.asarray(image).copy(); analysis[~foreground] = 255
            Image.fromarray(analysis).save(work/(view+'-analysis.png'))
            Image.fromarray(np.uint8(foreground)*255).save(work/(view+'-foreground.png'))
        run_split(worker,['--work',str(work),'--neck-offset',str(neck_offset_px)],work/'split.log')
        info = json.loads((work/'four-view-masks.json').read_text())
        box = info['contextSourceBox']; x0,y0,x1,y1 = box; context_size = tuple(info['contextSize'])
        alphas = [Image.open(work/(view+'-context-alpha.png')).copy() for view in VIEWS]
        head_contexts,source_backgrounds=[],[]
        for i,(view,image,background,alpha) in enumerate(zip(VIEWS,images,backgrounds,alphas)):
            context_bg=Image.open(work/(view+'-context-background.png')).convert('L')
            rgba=image.crop(box).resize(context_size,Image.Resampling.LANCZOS).convert('RGBA'); rgba.putalpha(alpha)
            head_contexts.append(clean_input_matte(rgba,background,context_bg,edge_radius=max(1,round(2.*context_size[0]/(x1-x0)))))
            source_bg=np.asarray(Image.open(work/(view+'-background-source.png')).convert('L')).copy()>127
            local_bg=np.asarray(context_bg.resize((x1-x0,y1-y0),Image.Resampling.NEAREST))>127
            source_bg[y0:y1,x0:x1] |= local_bg & (np.arange(y0,y1)[:,None]<info['neckCutSourceY'])
            source_backgrounds.append(Image.fromarray(np.uint8(source_bg)*255))
            corrected=foregrounds[i] & ~(source_bg & (np.asarray(image).min(2)>=250)) if background==(255,255,255) else foregrounds[i]
            info['views'][view]['removedConfirmedBackgroundPixels']=int((foregrounds[i] & ~corrected).sum())
            foregrounds[i]=corrected
        head_bounds = padded_bounds(np.maximum.reduce([np.asarray(rgba.getchannel('A')) for rgba in head_contexts])>127,padding=0)
        full_heads, full_bodies = [], []
        for view,alpha,foreground,image in zip(VIEWS,alphas,foregrounds,images):
            full = Image.new('L',canvas_size,0)
            full.paste(alpha.resize((x1-x0,y1-y0),Image.Resampling.LANCZOS),(x0,y0))
            head_mask = foreground & (np.asarray(full)>127)
            body_mask = foreground & ~head_mask
            full_heads.append(head_mask); full_bodies.append(body_mask)
            Image.fromarray(np.uint8(head_mask)*255).save(work/(view+'-head-mask-source.png'))
            Image.fromarray(np.uint8(body_mask)*255).save(work/(view+'-body-mask-source.png'))
            info['views'][view]['partition'] = {'overlapPixels':int((head_mask & body_mask).sum()),
                'missingForegroundPixels':int((foreground & ~(head_mask | body_mask)).sum())}
        body_contexts=[]
        for image,body,background,source_bg in zip(images,full_bodies,backgrounds,source_backgrounds):
            rgba=image.convert('RGBA'); rgba.putalpha(Image.fromarray(np.uint8(body)*255))
            body_contexts.append(clean_input_matte(rgba,background,source_bg))
        body_bounds = padded_bounds(np.maximum.reduce([np.asarray(rgba.getchannel('A')) for rgba in body_contexts])>127,padding=0)
        heads, bodies, head_masks, body_masks = [], [], [], []
        previews = []
        for view,background,head_context,body_context in zip(VIEWS,backgrounds,head_contexts,body_contexts):
            head_rgba=head_context.crop(head_bounds)
            body_rgba=body_context.crop(body_bounds)
            head_image,hm,hf = pixal_part(head_rgba,models,padding_percent,preserve_lines=True)
            body_image,bm,bf = pixal_part(body_rgba,models,padding_percent)
            heads.append(to_tensor(head_image)); bodies.append(to_tensor(body_image))
            head_masks.append(torch.from_numpy(np.asarray(hm).astype(np.float32)/255.)[None])
            body_masks.append(torch.from_numpy(np.asarray(bm).astype(np.float32)/255.)[None])
            for part,picture in [('head',head_image),('body',body_image),('head-mask',hm),('body-mask',bm)]:
                picture.save(work/(view+'-'+part+'.png'))
            info['views'][view]['inputBackgroundRGB'] = list(background)
            info['views'][view]['backgroundRGB'] = [0,0,0]
            info['views'][view]['headUpscale'] = hf; info['views'][view]['bodyUpscale'] = bf
        for part in ['head','body']:
            for view in VIEWS: previews.append({'filename':view+'-'+part+'.png','subfolder':subfolder,'type':'temp'})
        sx, sy = (x1-x0)/context_size[0],(y1-y0)/context_size[1]
        source_head_box = [x0+head_bounds[0]*sx,y0+head_bounds[1]*sy,x0+head_bounds[2]*sx,y0+head_bounds[3]*sy]
        info['headFrame'] = part_frame(source_head_box,(head_bounds[2]-head_bounds[0],head_bounds[3]-head_bounds[1]),padding_percent)
        info['bodyFrame'] = part_frame(body_bounds,(body_bounds[2]-body_bounds[0],body_bounds[3]-body_bounds[1]),padding_percent)
        info['matting']='Known white-background decontamination only under semantic background labels; original foreground colours retained.'
        info['pixal3d'] = {'paddingPercent':float(padding_percent),'padFactor':1.+float(padding_percent)/100.,
            'horizontalFovDegrees':float(fov_degrees),'cameraDistance':(1.+float(padding_percent)/100.)*.5/math.tan(math.radians(float(fov_degrees))/2.),
            'azimuthDegrees':{'front':0.,'left':90.,'back':180.,'right':270.},'elevationDegrees':0.,'backgroundRGB':[0,0,0]}
        info['sourceToSharedFrame'] = mappings
        info['reference'] = reference_measures(images[0],info,Image.fromarray(np.uint8(full_heads[0])*255))
        info['reference']['neckCutRow'] = info['neckCutSourceY']
        info['framing'] = 'Same head box/scale/padding in all views; same body box/scale/padding in all views. No per-view translation.'
        text = json.dumps(info)
        (work/'split_info.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
        return {'ui':{'images':previews},'result':tuple(heads+bodies+[text]+head_masks+body_masks+[float(padding_percent),float(fov_degrees)])}


NODE_CLASS_MAPPINGS = {'CharacterStudioFourViewHeadBodySplit':CharacterStudioFourViewHeadBodySplit}
NODE_DISPLAY_NAME_MAPPINGS = {'CharacterStudioFourViewHeadBodySplit':'Character Studio Head / Body Split - Four Views'}
