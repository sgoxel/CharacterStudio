"""Graph-owned six-view repaint. Uses the original verified projection and atlas transfer."""
import copy
import importlib.util
import io
import json
import math
import struct
import tempfile
import functools
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import folder_paths
import comfy.model_management as mm
from .nodes import FILE_TYPES, file_bytes, find_blender, run_blender

POLAR_PROMPT = ('Use <image1> as an exact position and shape guide for a clean texture pass of the {view} view from <image2>. '
                'Repaint the patchy or grey fingers and palms to match the reference bare skin or original gloves. '
                'Do not add or remove gloves. Make sleeve fabric and soles consistent with the exact colors and materials visible in <image2>. '
                'Preserve every outline, cuff, finger, skin tone, front/back assignment, and styling. '
                'Keep the neutral opaque grey background; no directional shadows.')
POLAR_NEGATIVE = 'shape drift, pose change, extra fingers, edited outline, skin on gloves, changed accessories, ground, background gradients'

@functools.lru_cache(maxsize=1)
def _raster():
    file = Path(__file__).resolve().parent.parent / 'ComfyUI-CharacterStudio-ReferencePaint' / 'projection_raster.py'
    spec = importlib.util.spec_from_file_location('_cs_polar_raster', file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.rasterise

def _rgb(image):
    if image.ndim != 4 or len(image) != 1 or image.shape[-1] < 3:
        raise ValueError('Polar repaint expects one RGB image per view.')
    return np.asarray(image[0, :, :, :3].detach().to(device='cpu', dtype=torch.float32).numpy()).clip(0.,1.)

def _polar_read_glb(path):
    import io
    from PIL import Image
    import numpy as np
    raw = path.read_bytes()
    if raw[:8] != b'glTF\x02\x00\x00\x00':
        raise ValueError("Expected a glTF 2.0 binary export")
    size, tag = struct.unpack_from("<II", raw, 12)
    if tag != 0x4e4f534a:
        raise ValueError("Missing GLB JSON")
    doc = json.loads(raw[20:20+size])
    length, tag = struct.unpack_from("<II", raw, 20+size)
    if tag != 0x004e4942 or 28+size+length != len(raw) or len(doc.get('buffers', [])) != 1:
        raise ValueError("Expected one embedded GLB buffer")
    blob = raw[28+size:]
    spans = doc['bufferViews']
    views = [blob[v.get('byteOffset',0):v.get('byteOffset',0)+v['byteLength']] for v in spans]
    if any(v.get('buffer',0) != 0 or len(b) != v['byteLength'] for v,b in zip(spans,views)):
        raise ValueError("Invalid buffer layout")
    prim = [p for m in doc['meshes'] for p in m['primitives']]
    materials = {p.get('material') for p in prim}
    if len(prim) != 1 or len(materials) != 1 or None in materials:
        raise ValueError("Expected one textured character primitive")
    material = doc['materials'][next(iter(materials))]['pbrMetallicRoughness']
    tex = doc['textures'][material['baseColorTexture']['index']]
    image_no = tex.get('extensions',{}).get('EXT_texture_webp',{}).get('source',tex.get('source'))
    if image_no is None:
        raise ValueError("Missing base color texture")
    image = doc['images'][image_no]
    if image.get('mimeType') not in ('image/webp','image/png'):
        raise ValueError("Unsupported base color encoding")
    idx = image['bufferView']
    if sum(i.get('bufferView') == idx for i in doc['images']) != 1 or any(a.get('bufferView') == idx for a in doc.get('accessors',[])):
        raise ValueError("Base color does not have a dedicated buffer view")
    with Image.open(io.BytesIO(views[idx])) as im:
        if im.mode not in ('RGB','RGBA') or max(im.size)>4096:
            raise ValueError("Unexpected atlas layout")
        atlas = np.asarray(im).copy()
    return doc, views, idx, image['mimeType'], atlas

def _polar_sample(image,x,y):
    import numpy as np
    from scipy.ndimage import map_coordinates
    return np.stack([map_coordinates(image[...,ch],[y-.5,x-.5],order=1,mode='nearest',prefilter=False)
                     for ch in range(3)],axis=1)

def _polar_guides(raster, geometry, atlas, folder):
    import numpy as np
    from PIL import Image
    v,f,uv=geometry
    lo=v.min(0);hi=v.max(0);ctr=(lo+hi)*.5
    span=float((hi-lo).max())/.88
    if span<1e-7:
        raise ValueError("Degenerate polar projection")
    rel=v-ctr;size=896;views={}
    h,w=atlas.shape[:2]
    for name,sign in (('top',1),('bottom',-1)):
        xy=np.column_stack((rel[:,0],-sign*rel[:,1]))*(size/span)+size/2
        z=-sign*rel[:,2]
        ids,bary,depth=raster(xy,z,f,size,size)
        visible=ids>=0
        rr,cc=np.where(visible)
        if len(rr)<1000 or cc.max()-cc.min()<size*.45:
            raise ValueError("Polar silhouette too small for repaint")
        pix_uv=np.einsum('nki,nk->ni',uv[ids[visible]],bary[visible])
        guide=np.full((size,size,3),224,np.uint8)
        guide[visible]=np.uint8(np.clip(_polar_sample(atlas,pix_uv[:,0]*w,pix_uv[:,1]*h)*255+.5,0,255))
        height=max(256,int(math.ceil((rr.max()-rr.min()+51)/64))*64)
        if height>448:
            raise ValueError("Polar silhouette too tall; expected a standing T-pose")
        start_y=int(np.clip(round((rr.min()+rr.max()+1-height)/2),0,size-height))
        Image.fromarray(guide[start_y:start_y+height]).save(folder/f'{name}_guide.png')
        views[name]=dict(xy=xy,z=z,depth=depth,sign=sign,mask=visible[start_y:start_y+height],y0=start_y)
    return views,lo,hi


def _stitch_smooth_uv_edges(v, f, uv, normal, out, original, owner):
    """Feather texture jumps across genuine UV splits on the same smooth surface."""
    _, geom = np.unique(v, axis=0, return_inverse=True)
    side = np.asarray(((0,1),(1,2),(2,0)))
    indexed = geom[f[:,side]].reshape(-1,2)
    flipped = indexed[:,0]>indexed[:,1]
    key = np.sort(indexed,axis=1)
    _, group, counts = np.unique(key,axis=0,return_inverse=True,return_counts=True)
    order = np.argsort(group,kind='stable')
    offset = np.r_[0,np.cumsum(counts)[:-1]]
    starts = offset[counts==2]
    pairs = np.column_stack((order[starts],order[starts+1]))
    first, second = (pairs//3).T
    dot = np.einsum('ni,ni->n',normal[first],normal[second])
    pairs = pairs[(dot>.965)&(first!=second)]
    h,w=owner.shape
    px = uv*np.asarray([w,h],dtype=np.float32)
    scale = np.asarray([w-1,h-1])
    changes={}
    for n,(a,b) in enumerate(pairs):
        if n%512==0:
            mm.throw_exception_if_processing_interrupted()
        ia,la = divmod(int(a),3); ib,lb=divmod(int(b),3)
        ea=px[ia,side[la]].copy(); eb=px[ib,side[lb]].copy()
        if flipped[a]:ea=ea[::-1]
        if flipped[b]:eb=eb[::-1]
        if np.max(np.linalg.norm(ea-eb,axis=1))<2.5:
            continue
        da,db=ea[1]-ea[0],eb[1]-eb[0]
        al,bl=float(np.linalg.norm(da)),float(np.linalg.norm(db))
        if min(al,bl)<3:
            continue
        na=np.array((-da[1],da[0]))/al;nb=np.array((-db[1],db[0]))/bl
        ha=float((px[ia,(la+2)%3]-ea[0])@na);hb=float((px[ib,(lb+2)%3]-eb[0])@nb)
        if min(abs(ha),abs(hb))<2:
            continue
        if ha<0:na=-na
        if hb<0:nb=-nb
        ts=np.linspace(.10,.90,min(24,max(4,int(max(al,bl)/1.6))))[:,None]
        ca=ea[0]+ts*da;cb=eb[0]+ts*db
        aa=np.floor(ca+1.05*na).astype(int).clip([0,0],scale)
        bb=np.floor(cb+1.05*nb).astype(int).clip([0,0],scale)
        ax,ay=aa.T;bx,by=bb.T
        left=out[ay,ax,:3].astype(np.float32)/255.
        right=out[by,bx,:3].astype(np.float32)/255.
        before_a=original[ay,ax];before_b=original[by,bx]
        delta=np.max(np.abs(left-right),axis=1)
        olddelta=np.max(np.abs(before_a-before_b),axis=1)
        neutral=(owner[ay,ax]==ia)&(owner[by,bx]==ib)&(.024<delta)&(delta<.175)&(olddelta<.17)
        if neutral.sum()<max(2,len(ts)//3):
            continue
        aim=.5*(left[neutral]+right[neutral])
        for points,normal2,face in ((ca[neutral],na,ia),(cb[neutral],nb,ib)):
            for depth,weight in ((.75,.86),(1.55,.63),(2.4,.33)):
                pts=np.floor(points+depth*normal2).astype(int).clip([0,0],scale)
                for (x,y),color in zip(pts,aim):
                    if owner[y,x]!=face:
                        continue
                    key=int(y)*w+int(x)
                    if key in changes:
                        c,s,count=changes[key]
                        changes[key]=(c+weight*color,s+weight,count+1)
                    else:
                        changes[key]=(weight*color,weight,1)
    for key,(color,s,count) in changes.items():
        y,x=divmod(key,w)
        weight=min(.82,s/count)
        rgb=out[y,x,:3].astype(np.float32)/255.
        out[y,x,:3]=np.uint8(np.clip((rgb*(1-weight)+weight*color/s)*255+.5,0,255))
    return changes


def _polar_transfer(raster,geometry,atlas,viewdata,refs,aligned):
    import numpy as np
    from PIL import Image
    from scipy import ndimage
    v,f,uv=geometry
    views,lo,hi=viewdata
    center=(lo+hi)*.5
    extent=max(float((hi-lo).max()),1e-8)
    tri=v[f]
    normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    normal/=np.maximum(1e-10,np.linalg.norm(normal,axis=1,keepdims=True))
    def skin(im):
        r,g,b=np.moveaxis(im,-1,0)
        return (r-g>.034)&(g-b>.016)&(r-b>.10)&(r>.33)
    def unit(a,b,z):
        u=np.clip((z-a)/(b-a),0,1)
        return u*u*(3-2*u)
    for name,view in views.items():
        im=aligned[name]
        ref=refs[name]
        if im.shape[:2]!=view['mask'].shape:
            raise ValueError("Qwen changed the target frame")
        bg=np.median(np.concatenate((im[0],im[-1],im[:,0],im[:,-1])),axis=0)
        fg=np.max(np.abs(im-bg),axis=2)>.037
        agreement=float(np.count_nonzero(fg&view['mask'])/max(1,np.count_nonzero(fg|view['mask'])))
        view['agreement']=round(agreement,4)
        if agreement<.65:
            continue
        extreme=np.zeros(ref.shape[:2],bool)
        extreme[:,:int(ref.shape[1]*.19)]=True;extreme[:,int(ref.shape[1]*.81):]=True
        donor_skin=skin(ref)&extreme
        x=np.arange(im.shape[1])[None,:]/im.shape[1]
        matched=skin(im)&((x<.19)|(x>.81))
        bare=bool(donor_skin.sum()>max(100,int(ref.shape[0]*ref.shape[1]*.0005)) and matched.sum()>120)
        if bare:
            change=np.clip(np.median(ref[donor_skin],axis=0)-np.median(im[matched],axis=0),-.22,.22)
            im[matched]=np.clip(im[matched]+change,0,1)
        distances,closest=ndimage.distance_transform_edt(~fg,return_indices=True)
        view.update(image=im,distance=distances,closest=closest,bare=bare)
    if not all('image' in item for item in views.values()):
        raise ValueError("A generated view drifted from the mesh silhouette; original texture retained")
    # Establish bare-skin palettes and cuff positions from the original
    # references, not from generated views that can inherit purple palms.
    # Only proceed when both reference silhouettes agree for the same hand.
    profiles={}
    for side in (-1,1):
        donors=[]
        aligned_wrist=[]
        for name in ('top','bottom'):
            ref=refs[name]
            bg=np.median(np.concatenate((ref[0],ref[-1],ref[:,0],ref[:,-1])),axis=0)
            fg=np.max(np.abs(ref-bg),axis=2)>.10
            depths=np.broadcast_to(side*(np.arange(ref.shape[1])+.5-ref.shape[1]*.5),fg.shape)
            occupied=depths[fg&(depths>0)]
            if len(occupied)<200:
                break
            tip=float(np.percentile(occupied,99.98))
            near_tip=(depths>.72*tip)&fg
            skin_ref=skin(ref)&near_tip
            if skin_ref.sum()<max(120,ref.shape[0]*ref.shape[1]*.00055):
                break
            wrist=float(np.percentile(depths[skin_ref]/tip,2))
            distal_fg=fg&(depths>min(.96,wrist+.055)*tip)
            if (not .75<=wrist<=.94 or skin_ref[distal_fg].mean()<.66
                    or float(np.percentile(depths[skin_ref]/tip,94))<.93):
                break
            color=np.median(ref[skin_ref],axis=0)
            donors.append((wrist,color))
            view=views[name]
            img=view['image']
            mask=view['mask']
            d=np.broadcast_to(side*(np.arange(img.shape[1])+.5-img.shape[1]*.5),mask.shape)
            td=float(np.percentile(d[mask&(d>0)],99.98))
            candidate=skin(img)&mask&(d>.74*td)
            if candidate.sum()>=max(70,mask.size*.0003):
                aw=float(np.percentile(d[candidate]/td,7))
                if abs(aw-wrist)<.018:
                    aligned_wrist.append(aw)
        if len(donors)!=2 or abs(donors[0][0]-donors[1][0])>.055:
            continue
        top_color,bottom_color=(donor[1] for donor in donors)
        color_delta=top_color-bottom_color
        if np.max(np.abs(color_delta-color_delta.mean()))>.105:
            continue
        # A valid generated cuff can only make the boundary more conservative.
        # It must never prevent repair of a discolored generated underside.
        wrist=max([d[0] for d in donors]+aligned_wrist)
        profiles[side]=(wrist,top_color,bottom_color)

    h,w=atlas.shape[:2]
    out=atlas.copy();base=atlas[...,:3].astype(np.float32)/255.
    changed=np.zeros((h,w),bool); covered=changed.copy()
    owner=np.full((h,w),-1,dtype=np.int32)
    pix=(uv.reshape(-1,2)*[w,h]).astype(np.float32)
    uv_faces=np.arange(len(f)*3,dtype=np.int32).reshape(-1,3)
    mn=pix[uv_faces].min(1);mx=pix[uv_faces].max(1)
    z0=np.zeros(len(pix),np.float32)
    du,dv=uv[:,1]-uv[:,0],uv[:,2]-uv[:,0]
    uv_area=.5*np.abs(du[:,0]*dv[:,1]-du[:,1]*dv[:,0])
    # Skip invalid near-point geometry with giant UV triangles. Do not let
    # it win the zero-depth atlas raster over unrelated material islands.
    ext2=extent*extent
    safe_uv=(uv_area<=.001)|(uv_area<=160*np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/ext2)
    counts={k:dict(hands=0,sleeves=0,soles=0,alignment=v['agreement']) for k,v in views.items()}
    hand_palette_repaired=0
    for y in range(0,h,512):
        for x in range(0,w,512):
            mm.throw_exception_if_processing_interrupted()
            th,tw=min(512,h-y),min(512,w-x)
            cand=np.flatnonzero(safe_uv&np.all(mx>[x,y],axis=1)&np.all(mn<[x+tw,y+th],axis=1))
            ids,bc,_=raster(pix-[x,y],z0,uv_faces[cand],tw,th)
            r,c=np.where(ids>=0)
            if not len(r):
                continue
            rr,cc=r+y,c+x;covered[rr,cc]=True
            fi=cand[ids[r,c]];weights=bc[r,c];inds=f[fi]
            owner[rr,cc]=fi
            world=np.einsum('nki,nk->ni',v[inds],weights)
            xx=np.abs(world[:,0]-center[0])/max(extent*.1,(hi[0]-lo[0])*.5)
            low=(world[:,2]-lo[2])/max(hi[2]-lo[2],1e-8)
            original=base[rr,cc]
            for name,view in views.items():
                if 'image' not in view:
                    continue
                x0,y0=np.einsum('nki,nk->ni',view['xy'][inds],weights).T
                sz=view['depth'].shape[0]
                xi=x0.astype(int).clip(0,sz-1);yi=y0.astype(int).clip(0,sz-1)
                zz=(view['z'][inds]*weights).sum(1)
                ycrop=y0-view['y0']; yc=(yi-view['y0']).clip(0,view['mask'].shape[0]-1)
                direct=(np.abs(zz-view['depth'][yi,xi])<.00165*extent)&(ycrop>=0)&(ycrop<view['mask'].shape[0])
                model=view['image']
                dist=view['distance'][yc,xi]; near=(dist>0)&(dist<=3)
                donor=_polar_sample(model,x0,ycrop)
                nearxy=view['closest'][:,yc[near],xi[near]]
                donor[near]=model[nearxy[0],nearxy[1]]
                angle=np.maximum(0,view['sign']*normal[fi,2])
                a_skin=skin(donor)
                rgb_delta=np.max(np.abs(original-donor),axis=1)
                hand=(xx>.53)&view['bare']&(donor[:,0]>donor[:,1])&(donor[:,1]>donor[:,2])
                strength=unit(.53,.90,xx)*unit(.025,.12,donor[:,0]-donor[:,2])*unit(.20,.44,donor[:,0])
                correction=np.clip(donor-original,-.26,.26)
                donor=np.where(hand[:,None],original+correction,donor)
                cloth=(xx>.26)&(xx<.85)&~a_skin&(rgb_delta<.52)&(np.max(original,axis=1)-np.min(original,axis=1)<.28)
                sole=(name=='bottom')&(low<.035)&(xx<.30)&~a_skin&(donor.max(1)<.61)&(rgb_delta<.50)
                alpha=np.minimum(.84*hand*strength*unit(.13,.58,angle)+.82*cloth*unit(.34,.78,angle)+.78*sole*unit(.45,.83,angle),.94)
                alpha*=direct&(dist<=3)
                good=alpha>.012
                if not good.any():
                    continue
                out[rr[good],cc[good],:3]=np.uint8(np.clip((original[good]*(1-alpha[good,None])+donor[good]*alpha[good,None])*255+.5,0,255))
                changed[rr[good],cc[good]]=True
                for label,mask in (('hands',hand),('sleeves',cloth),('soles',sole)):
                    counts[name][label]+=int(np.count_nonzero(good&mask))
            # Side-facing fingers may be invisible from either polar camera.
            # Harmonize only distal skin past both detected wrist boundaries;
            # do not apply the color of one hand to the other or touch cuffs.
            for side,(wrist,top_color,bottom_color) in profiles.items():
                distal=side*(world[:,0]-center[0])/max(.5*(hi[0]-lo[0]),1e-8)
                allowed=(distal>wrist-.003)&(low>.63)&(low<.90)
                if not allowed.any():
                    continue
                ri,ci=rr[allowed],cc[allowed]
                before=out[ri,ci,:3].astype(np.float32)/255.
                mix=np.clip((normal[fi[allowed],2]+1.)*.5,0,1)
                target=mix[:,None]*top_color+(1-mix[:,None])*bottom_color
                delta=target-before
                luminance=delta@np.array([.2126,.7152,.0722],np.float32)
                chroma=delta-luminance[:,None]
                outlier=np.maximum(np.max(np.abs(chroma),axis=1),np.maximum(luminance,0)*.63)
                weight=unit(wrist-.003,min(.985,wrist+.024),distal[allowed])
                # Strong blue/green fabric near the last cuff pixels is not
                # bare skin. Beyond that boundary repair even blue paint specks.
                cool_cuff=(before[:,2]-before[:,0]>.055)&(before[:,1]-before[:,0]>.025)
                weight*=np.where(cool_cuff,unit(wrist+.016,wrist+.039,distal[allowed]),1.)
                weight*=unit(.025,.125,outlier)*.94
                # Accept minor shading/detail in the existing color. Correct
                # only implausible chroma or extreme dark fallback colors.
                corrected=before+weight[:,None]*(chroma+np.clip(luminance,-.09,.42)[:,None])
                out[ri,ci,:3]=np.uint8(np.clip(corrected*255+.5,0,255))
                use=weight>.012
                changed[ri[use],ci[use]]=True
                hand_palette_repaired+=int(use.sum())
    seams=_stitch_smooth_uv_edges(v,f,uv,normal,out,base,owner)
    if seams:
        changed.ravel()[np.fromiter(seams,dtype=np.int64,count=len(seams))]=True
    delta=np.any(out!=atlas,axis=2)&changed
    if delta.sum()<250:
        raise ValueError("No trustworthy top or underside pixels to transfer")
    distance,nearest=ndimage.distance_transform_edt(~covered,return_indices=True)
    edge=~covered&(distance<=2)&delta[nearest[0],nearest[1]]
    out[edge,:3]=out[nearest[0,edge],nearest[1,edge],:3]
    return out,dict(texels=int(delta.sum()),views=counts,handPaletteTexels=hand_palette_repaired,
                    uvSeamTexels=len(seams), rejectedUVFaces=int(np.count_nonzero(~safe_uv)), handPaletteProfiles={str(k):round(v[0],4) for k,v in profiles.items()})

def _polar_write_glb(target,doc,views,idx,mime,atlas,max_bytes,allow_repack=True):
    import io
    from PIL import Image
    img=Image.fromarray(atlas)
    packed=io.BytesIO()
    if mime=='image/png':
        img.save(packed,format='PNG',optimize=True)
    else:
        if allow_repack:
            img.save(packed,format='WEBP',lossless=True,quality=100,method=6,exact=True)
        else:
            img.save(packed,format='WEBP',lossless=False,quality=100,method=6,exact=True)
    chunks=bytearray()
    for i,(view,data) in enumerate(zip(doc['bufferViews'],views)):
        data=packed.getvalue() if i==idx else data
        chunks.extend(b'\0'*((-len(chunks))%4))
        view['byteOffset']=len(chunks)
        view['byteLength']=len(data)
        chunks.extend(data)
    assert all(bytes(chunks[v['byteOffset']:v['byteOffset']+v['byteLength']])==views[i]
               for i,v in enumerate(doc['bufferViews']) if i!=idx)
    doc['buffers'][0]['byteLength']=len(chunks)
    chunks.extend(b'\0'*((-len(chunks))%4))
    j=json.dumps(doc,ensure_ascii=False,separators=(',',':')).encode('utf8')
    j+=b' '*((-len(j))%4)
    total=28+len(j)+len(chunks)
    if total>max_bytes:
        # Only recompress an already-WebP source; preserve every non-color buffer exactly.
        if mime=='image/webp' and allow_repack and b'VP8 ' in views[idx][:64]:
            return _polar_write_glb(target,doc,views,idx,mime,atlas,max_bytes,False)
        raise ValueError('Six-view repaint exceeds the file-size limit; original export retained.')
    tmp=target.with_suffix('.tmp')
    with tmp.open('wb') as f:
        f.write(struct.pack('<IIIII',0x46546c67,2,total,len(j),0x4e4f534a))
        f.write(j)
        f.write(struct.pack('<II',len(chunks),0x004e4942))
        f.write(chunks)
    tmp.replace(target)
    return total


class CharacterStudioPolarGuides:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'model_3d': (FILE_TYPES,),
            'blender_path': ('STRING', {'default': ''}),
        }}

    RETURN_TYPES = ('IMAGE', 'IMAGE', 'CS_POLAR_PROJECTION')
    RETURN_NAMES = ('top_guide', 'underside_guide', 'projection')
    FUNCTION = 'build'
    CATEGORY = 'Character Studio/3D'

    def build(self, model_3d, blender_path):
        with tempfile.TemporaryDirectory(prefix='cs_polar_', dir=folder_paths.get_temp_directory()) as tmp:
            work = Path(tmp)
            source = work / 'source.glb'
            source.write_bytes(file_bytes(model_3d))
            data = _polar_read_glb(source)
            geometry_file = work / 'mesh.npz'
            config = work / 'geometry.json'
            config.write_text(json.dumps({'source': str(source), 'output_dir': str(work),
                                          'geometry_npz': str(geometry_file)}), encoding='utf-8')
            run_blender(find_blender(blender_path), config, work/'blender.log', timeout=180)
            with np.load(geometry_file) as arrays:
                geometry = tuple(arrays[k] for k in ('v', 'f', 'uv'))
            if not len(geometry[1]) or not all(np.isfinite(a).all() for a in geometry):
                raise ValueError('Invalid mesh data for six-view repaint.')
            view_data = _polar_guides(_raster(), geometry, data[-1][...,:3].astype('float32')/255., work)
            images = tuple(torch.from_numpy(np.array(Image.open(work/f'{k}_guide.png'))[None]).float()/255.
                           for k in ('top', 'bottom'))
        return (*images, (data, geometry, view_data))


class CharacterStudioPolarQwen:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            **{name: ('IMAGE', {'rawLink': True})
               for name in ('top_guide', 'underside_guide', 'top_reference', 'underside_reference')},
            'unet_name': (folder_paths.get_filename_list('diffusion_models'),),
            'clip_name': (folder_paths.get_filename_list('text_encoders'),),
            'vae_name': (folder_paths.get_filename_list('vae'),),
            'top_seed': ('INT', {'default': 7530098185, 'min': 0, 'max': 0xffffffffffffffff}),
            'underside_seed': ('INT', {'default': 7530098186, 'min': 0, 'max': 0xffffffffffffffff}),
            'steps': ('INT', {'default': 24, 'min': 1, 'max': 100}),
            'cfg': ('FLOAT', {'default': 4., 'min': 0., 'max': 20., 'step': .1}),
            'denoise': ('FLOAT', {'default': .94, 'min': 0., 'max': 1., 'step': .01}),
            'prompt': ('STRING', {'default': POLAR_PROMPT, 'multiline': True}),
            'negative_prompt': ('STRING', {'default': POLAR_NEGATIVE, 'multiline': True}),
        }}

    RETURN_TYPES = ('IMAGE', 'IMAGE')
    RETURN_NAMES = ('aligned_top', 'aligned_underside')
    FUNCTION = 'refine'
    CATEGORY = 'Character Studio/3D'

    def refine(self, top_guide, underside_guide, top_reference, underside_reference,
               unet_name, clip_name, vae_name, top_seed, underside_seed, steps, cfg,
               denoise, prompt, negative_prompt):
        from comfy_execution.graph_utils import GraphBuilder
        g = GraphBuilder()
        unet = g.node('UNETLoader', unet_name=unet_name, weight_dtype='default')
        encoder = g.node('CLIPLoader', clip_name=clip_name, type='qwen_image', device='default')
        vae = g.node('VAELoader', vae_name=vae_name)
        model = g.node('QwenImage21Cache', model=unet.out(0), device='auto', dtype='default')
        out = []
        for view, guide, ref, seed in (
            ('top', top_guide, top_reference, top_seed),
            ('bottom', underside_guide, underside_reference, underside_seed),
        ):
            cond = g.node('TextEncodeQwenImage21', clip=encoder.out(0), vae=vae.out(0), resolution=768,
                          prompt=prompt.replace('{view}', view), negative_prompt=negative_prompt,
                          **{'images.image_1': guide, 'images.image_2': ref})
            latent = g.node('VAEEncode', pixels=guide, vae=vae.out(0))
            sampler = g.node('KSampler', seed=seed, steps=steps, cfg=cfg, sampler_name='euler',
                             scheduler='simple', denoise=denoise, model=model.out(0),
                             positive=cond.out(0), negative=cond.out(1), latent_image=latent.out(0))
            out.append(g.node('VAEDecode', vae=vae.out(0), samples=sampler.out(0)).out(0))
        return {'result': tuple(out), 'expand': g.finalize()}


class CharacterStudioPolarTransfer:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'projection': ('CS_POLAR_PROJECTION',),
            **{name: ('IMAGE',) for name in
               ('top_reference', 'underside_reference', 'aligned_top', 'aligned_underside')},
            'max_bytes': ('INT', {'default': 5_000_000, 'min': 100_000, 'max': 100_000_000}),
        }}

    RETURN_TYPES = ('FILE_3D_GLB', 'STRING')
    RETURN_NAMES = ('model_3d', 'repaint_report')
    FUNCTION = 'repaint'
    CATEGORY = 'Character Studio/3D'

    def repaint(self, projection, top_reference, underside_reference, aligned_top,
                aligned_underside, max_bytes):
        from comfy_api.latest import Types
        data, geometry, view_data = projection
        # A ComfyUI result can be cached and used by another output; never mutate it.
        view_data = copy.deepcopy(view_data)
        doc, views, idx, mime, atlas = data
        ref = {'top': _rgb(top_reference), 'bottom': _rgb(underside_reference)}
        donor = {'top': _rgb(aligned_top), 'bottom': _rgb(aligned_underside)}
        patched, report = _polar_transfer(_raster(), geometry, atlas, view_data, ref, donor)
        with tempfile.TemporaryDirectory(prefix='cs_polar_', dir=folder_paths.get_temp_directory()) as tmp:
            target = Path(tmp)/'repaint.glb'
            report['fileBytes'] = _polar_write_glb(target, copy.deepcopy(doc), views, idx, mime,
                                                   patched, max_bytes)
            raw = target.read_bytes()
        report['geometryUnchanged'] = True
        print('[Character Studio Polar] '+json.dumps(report), flush=True)
        return (Types.File3D(io.BytesIO(raw), file_format='glb'), json.dumps(report))


POLAR_NODES = {
    'CharacterStudioPolarGuides': CharacterStudioPolarGuides,
    'CharacterStudioPolarQwen': CharacterStudioPolarQwen,
    'CharacterStudioPolarTransfer': CharacterStudioPolarTransfer,
}
POLAR_TITLES = {
    'CharacterStudioPolarGuides': 'Character Studio - Top and Underside Guides',
    'CharacterStudioPolarQwen': 'Character Studio - Qwen Polar Texture Refinement',
    'CharacterStudioPolarTransfer': 'Character Studio - Repaint and Validate Polar Textures',
}
