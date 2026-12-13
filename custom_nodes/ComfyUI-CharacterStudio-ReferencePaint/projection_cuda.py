"""Chunked CUDA view sampling, retaining the NumPy path's float64 arithmetic."""
import time
import numpy as np
from . import projection_core as core


def project_views(surface, verts, tris, views, sharpness=3., depth_tolerance=.012, up=None, depth_cache=None):
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable in the configured Python runtime')
    started=time.perf_counter()
    device=torch.device('cuda')
    covered=surface['covered'];positions=surface['positions'][covered];normals=surface['normals'][covered]
    extent=float(np.ptp(verts,axis=0).max())
    # Keep only a bounded chunk on CUDA. Models loaded by ComfyUI can coexist.
    free,_=torch.cuda.mem_get_info();chunk=min(262144,max(16384,int((free-128*1024**2)//1024)))
    if free<256*1024**2:raise RuntimeError('Less than 256 MiB CUDA memory available')
    prepared=[]
    for view in views:
        image=view['image'];height,width=image.shape[:2]
        key=(id(verts),id(tris),tuple(view['direction']),float(view['scale']),tuple(view['offset']),width,height,tuple(view.get('up',up)) if view.get('up',up) is not None else None)
        if depth_cache is not None and key in depth_cache:zbuf=depth_cache[key]
        else:
            _,_,zbuf=core.depth_buffer(verts,tris,view['direction'],view['scale'],view['offset'],width,height,view.get('up',up))
            if depth_cache is not None:depth_cache[key]=zbuf
        direction,right,vertical=core.basis(view['direction'],view.get('up',up))
        tensor=lambda value:torch.as_tensor(np.ascontiguousarray(value),device=device)
        prepared.append({'image':tensor(image[...,:3].astype(np.float32)), 'z':tensor(zbuf),
            'mask':None if view.get('mask') is None else tensor(view['mask']),
            'opacity':None if view.get('opacity') is None else tensor(view['opacity'].astype(np.float32)),
            'direction':tensor(direction),'right':tensor(right),'vertical':tensor(vertical),
            'scale':view['scale'],'offset':view['offset'],'height':height,'width':width})
    colour=np.zeros((len(positions),3),np.float32);weight=np.zeros(len(positions),np.float32);coverage=np.zeros(len(positions),np.float32)
    dot=lambda value,axis:(value*axis).sum(dim=-1)
    with torch.inference_mode():
        for start in range(0,len(positions),chunk):
            end=min(start+chunk,len(positions));p=torch.as_tensor(positions[start:end],dtype=torch.float64,device=device);n=torch.as_tensor(normals[start:end],dtype=torch.float64,device=device)
            rgb=torch.zeros((end-start,3),dtype=torch.float64,device=device);total=torch.zeros(end-start,dtype=torch.float64,device=device);best=torch.zeros_like(total)
            for view in prepared:
                width,height=view['width'],view['height'];x=dot(p,view['right'])*view['scale']+float(view['offset'][0]);y=-dot(p,view['vertical'])*view['scale']+float(view['offset'][1])
                xi=x.long().clamp(0,width-1);yi=y.long().clamp(0,height-1)
                nearest=torch.full_like(x,float('inf'))
                for dy in (-1,0,1):
                    for dx in (-1,0,1):nearest=torch.minimum(nearest,view['z'][(yi+dy).clamp(0,height-1),(xi+dx).clamp(0,width-1)])
                visible=(x>=0)&(x<width)&(y>=0)&(y<height)&(dot(p,view['direction'])<=nearest+depth_tolerance*extent)
                if view['mask'] is not None:visible &= view['mask'][yi,xi]
                facing=dot(n,view['direction']).abs();w=torch.where(visible,facing**sharpness,0.)
                sx=(x-.5).clamp(0,width-1.001);sy=(y-.5).clamp(0,height-1.001);x0=sx.floor().long();y0=sy.floor().long();fx=(sx-x0)[:,None];fy=(sy-y0)[:,None];image=view['image']
                top=image[y0,x0]*(1-fx)+image[y0,x0+1]*fx;bottom=image[y0+1,x0]*(1-fx)+image[y0+1,x0+1]*fx
                if view['opacity'] is not None:
                    opacity=view['opacity'];ox=fx[:,0];oy=fy[:,0]
                    w*=((opacity[y0,x0]*(1-ox)+opacity[y0,x0+1]*ox)*(1-oy)+(opacity[y0+1,x0]*(1-ox)+opacity[y0+1,x0+1]*ox)*oy)
                rgb += w[:,None]*(top*(1-fy)+bottom*fy);total += w;best=torch.maximum(best,torch.where(visible,facing,0.))
            colour[start:end]=torch.where(total[:,None]>0,rgb/total.clamp(min=1e-9)[:,None],0.).float().cpu().numpy()
            weight[start:end]=total.float().cpu().numpy();coverage[start:end]=best.float().cpu().numpy()
    torch.cuda.synchronize()
    project_views.last_report={'device':torch.cuda.get_device_name(),'arithmetic':'float64','chunkTexels':chunk,
        'seconds':time.perf_counter()-started,'peakAllocatedMiB':torch.cuda.max_memory_allocated()/1024**2}
    return tuple(core._scatter(covered,value,0.) for value in (colour,weight,coverage))
