"""Topology-preserving Character Studio charting, with Blender's Angle Based unwrap."""
from pathlib import Path
import os
import subprocess
import tempfile

import numpy as np
import torch
from comfy_api.latest import ComfyExtension, IO
from comfy_extras.nodes_mesh_postprocess import UnwrapMesh, _pack_uv_meshes
import comfy.model_management as mm
import comfy.utils

_WORKER = "import sys, math, json\nimport bpy, bmesh, numpy as np\nfrom collections import Counter\nfrom pathlib import Path\n\nsrc,dst,atlas,margin,template,mode=sys.argv[sys.argv.index('--')+1:]\nraw=np.load(src); v=raw['v']; f=raw['f']; atlas=max(int(atlas),256); margin=int(margin)\n# Solve once per exactly coincident triangle, including reverse-wound copies.\n# Compare exact positions only; never merge genuinely different surfaces.\nall_faces=f\n_,pos_ids=np.unique(v,axis=0,return_inverse=True)\npos_ids=np.asarray(pos_ids).reshape(-1)\nface_pos=pos_ids[all_faces]\nkeys=np.sort(face_pos,axis=1)\n_, first, lookup=np.unique(keys,axis=0,return_index=True,return_inverse=True)\norder=np.argsort(first)\nkeep=first[order]\noriginal_to_solver=np.empty(len(order),dtype=np.int64)\noriginal_to_solver[order]=np.arange(len(order))\nface_copy=original_to_solver[lookup]\nf=all_faces[keep]\nduplicates=len(all_faces)-len(keep)\nalias=np.flatnonzero(keep[face_copy]!=np.arange(len(all_faces)))\nif duplicates:\n    pair_pos=face_pos[keep[face_copy[alias]]]\n    alias_order=(face_pos[alias,:,None]==pair_pos[:,None,:]).argmax(axis=2)\nbpy.ops.wm.read_factory_settings(use_empty=True)\nm=bpy.data.meshes.new('Character Studio UV source')\nm.from_pydata(v.tolist(),[],f.tolist())\nm.update()\nif len(m.polygons)!=len(f) or len(m.vertices)!=len(v):\n    raise RuntimeError('Blender topology changed on import')\no=bpy.data.objects.new('Character Studio UV source',m)\nbpy.context.collection.objects.link(o)\no.select_set(True);bpy.context.view_layer.objects.active=o\np=v[f].astype('float64')\na=p[:,1]-p[:,0]; b=p[:,2]-p[:,0]; al=np.linalg.norm(a,axis=1); ar=np.linalg.norm(np.cross(a,b),axis=1)\nsafe=np.maximum(al,1e-30); ax=(a*b).sum(1)/safe; ay=ar/safe\ndeg=ar<=max(np.max(ar)*1e-13,1e-30)\n# Same winding and every valid face are preserved; weak chart layouts get new seam boundaries, never another unwrapping algorithm.\ndef stats(uv):\n    x=uv[:,1]-uv[:,0]; y=uv[:,2]-uv[:,0]\n    amounts=np.abs(x[:,0]*y[:,1]-x[:,1]*y[:,0])\n    valid=(~deg)&(amounts>1e-13)\n    if not np.isfinite(uv).all(): return (0.,1.,1e6,set(range(len(f))))\n    mapped=float(ar[valid].sum()/max(ar[~deg].sum(),1e-30))\n    good=np.flatnonzero(valid)\n    if not len(good):return (mapped,1.,1e6,set(range(len(f))))\n    A=x[good]/safe[good,None]\n    B=(y[good]-A*ax[good,None])/ay[good,None]\n    jac=np.stack((A,B),axis=-1)\n    sv=np.linalg.svd(jac,compute_uv=False)\n    ratio=sv[:,0]/np.maximum(sv[:,1],1e-30)\n    ix=np.argsort(ratio); ww=np.cumsum(ar[good][ix]); p95=float(ratio[ix[min(np.searchsorted(ww,.95*ww[-1]),len(ix)-1)]])\n    # Rasterize triangle interiors at 384 px to exclude shared edges. This is a bounded sampled check, not an exact proof of no overlap.\n    side=384; c=np.zeros((side,side),dtype='uint16'); hitlog=[]\n    for face_id,t in zip(good,uv[good]*side):\n        lo=np.maximum(np.ceil(t.min(0)-.5).astype(int),0); hi=np.minimum(np.floor(t.max(0)-.5).astype(int),side-1)\n        if np.any(hi<lo):continue\n        xx=np.arange(lo[0],hi[0]+1)[None,:]+.5; yy=np.arange(lo[1],hi[1]+1)[:,None]+.5\n        q=t[1]-t[0]; r=t[2]-t[0]; det=q[0]*r[1]-q[1]*r[0]\n        A=((xx-t[0,0])*r[1]-(yy-t[0,1])*r[0])/det; B=(q[0]*(yy-t[0,1])-q[1]*(xx-t[0,0]))/det\n        inside=(A>1e-4)&(B>1e-4)&(A+B<.9999)\n        if inside.any():\n            iy,ix=np.where(inside);hitlog.append((face_id,iy+lo[1],ix+lo[0]))\n            c[iy+lo[1],ix+lo[0]]+=1\n    conflict={int(k) for k,y,x in hitlog if np.any(c[y,x]>1)}\n    conflict.update(np.flatnonzero((~deg)&(~valid)).tolist())\n    return mapped,float(np.count_nonzero(c>1)/c.size),p95,conflict\n\nbpy.ops.object.mode_set(mode='EDIT')\nbm=bmesh.from_edit_mesh(m);bm.normal_update()\nbm.faces.ensure_lookup_table();bm.faces.index_update()\ncenters=p.mean(axis=1); center=(v.min(0)+v.max(0))/2; major=int(np.ptp(v,axis=0).argmax())\nnorms=np.asarray([tuple(poly.normal) for poly in m.polygons])\nlabels=np.argmax(np.abs(norms),axis=1)\nlabels=2*labels + (norms[np.arange(len(f)),labels]<0)\nedge_rows=[]\nbm.edges.index_update()\nfor edge in bm.edges:\n    fs=list(edge.link_faces)\n    ids=[a.index for a in fs]\n    c=fs[0].normal.dot(fs[1].normal) if len(fs)==2 else -1\n    edge_rows.append((edge,ids,c))\ndef endpoint(row): return tuple(np.rint(np.asarray(row,dtype=np.float64)*1e6).astype(np.int64))\nguide=None\nif Path(template).is_file():\n    with np.load(template,allow_pickle=False) as templ:\n        expected={tuple(x) for x in templ['edges']}\n        allowed={tuple(x) for x in templ['seams']}\n    observed={sum(tuple(sorted(endpoint(p.co) for p in e.verts)),()) for e,_,_ in edge_rows}\n    if observed==expected:\n        guide=allowed\n# Detect connected 3-D surface patches before looking at any UV edges.\n# Sharp boundaries and disconnected shells are not glued. Small patches\n# are reported as detail and do not force a paint seam.\nroots=np.arange(len(f),dtype=np.int32)\ndef find(i):\n    while roots[i]!=i:\n        roots[i]=roots[roots[i]]\n        i=int(roots[i])\n    return i\nif mode=='regions':\n    for _,ids,dot in edge_rows:\n        if len(ids)==2 and dot>=math.cos(math.radians(48)):\n            j,k=map(find,ids)\n            if j!=k:roots[max(j,k)]=min(j,k)\n    rid=np.array([find(i) for i in range(len(f))])\n    mass=np.bincount(rid,weights=ar,minlength=len(f))\n    significant=np.flatnonzero(mass>=.012*ar.sum())\n    stable=np.isin(rid,significant)\n    cut={e.index for e,x,dot in edge_rows if len(x)==2 and stable[x[0]] and stable[x[1]] and rid[x[0]]!=rid[x[1]]}\n    region_report=[{'faces':int((rid==j).sum()),'surface_pct':float(100*mass[j]/ar.sum()),\n                    'center':np.average(centers[rid==j],axis=0,weights=ar[rid==j]).tolist()}\n                   for j in sorted(significant,key=lambda k:-mass[k])]\n    # T-shaped loose garments have lateral extensions above a much\n    # narrower middle profile. Name these broad zones only when both sides\n    # have support; this avoids calling arbitrary disconnected pieces sleeves.\n    h=np.ptp(v,axis=0)\n    if h[0]>1e-12 and h[1]>1e-12:\n        z=(centers[:,1]-v[:,1].min())/h[1]\n        mid=(z>=.22)&(z<=.59)\n        if np.count_nonzero(mid)>100:\n            lo,hi=np.percentile(centers[mid,0],[1,99])\n            xlow,xhigh=np.percentile(centers[:,0],[1,99])\n            lx=(centers[:,0]<lo-.013*h[0]);rx=(centers[:,0]>hi+.013*h[0])\n            enough=(xhigh-hi>.15*h[0] and lo-xlow>.15*h[0]\n                    and min(ar[lx].sum(),ar[rx].sum())>.065*ar.sum())\n            if enough and min(np.average(z[lx],weights=ar[lx]),np.average(z[rx],weights=ar[rx]))>.64:\n                zone=np.where(lx,1,np.where(rx,2,0))\n                cut.update(e.index for e,x,dot in edge_rows if len(x)==2 and zone[x[0]]!=zone[x[1]])\n                region_report=[{'zone':label,'faces':int(sel.sum()),'surface_pct':float(100*ar[sel].sum()/ar.sum()),\n                    'center':np.average(centers[sel],axis=0,weights=ar[sel]).tolist(),'torso_x_limits':[float(lo-.013*h[0]),float(hi+.013*h[0])]}\n                    for j,label in enumerate(('torso','negative_x_sleeve','positive_x_sleeve')) for sel in [zone==j]]\nelse:\n    cut=set();region_report=[]\ntrials=[]; best=None; previous_conflicts=set()\nfor level,(angle,regions) in enumerate(((55,4 if guide is not None else 0),(64,1),(42,1),(42,3))):\n    cutoff=math.cos(math.radians(angle))\n    for edge,ids,dot in edge_rows:\n        seam=len(ids)!=2 or dot<cutoff\n        if len(ids)==2:\n            a,b=ids\n            if regions>=1 and labels[a]!=labels[b]:seam=True\n            if regions==3 and (a in previous_conflicts or b in previous_conflicts):seam=True\n        if regions==4:\n            seam=len(ids)!=2 or sum(tuple(sorted(endpoint(p.co) for p in edge.verts)),()) in guide\n        if level<=1 and edge.index in cut:seam=True\n        edge.seam=seam\n    for ff in bm.faces:ff.select_set(True)\n    bmesh.update_edit_mesh(m,loop_triangles=False,destructive=False)\n    bpy.ops.mesh.select_all(action='SELECT')\n    bpy.ops.uv.unwrap(method='ANGLE_BASED',fill_holes=True,correct_aspect=False,margin_method='FRACTION',margin=margin/atlas)\n    # Pack in a shared atlas, preserving texel scale across regions.\n    bpy.ops.uv.average_islands_scale()\n    uv_layer=bm.loops.layers.uv.active\n    if uv_layer is None:raise RuntimeError('ANGLE_BASED did not create UVs')\n    def read_corners():\n        corner=np.empty((len(f),3,2),dtype=np.float32)\n        for ff in bm.faces:\n            lookup={int(v):k for k,v in enumerate(f[ff.index])}\n            for lp in ff.loops:corner[ff.index,lookup[lp.vert.index]]=lp[uv_layer].uv\n        return corner\n    pre=read_corners()\n    du=pre[:,1]-pre[:,0]; dv=pre[:,2]-pre[:,0]\n    area_uv=np.abs(du[:,0]*dv[:,1]-du[:,1]*dv[:,0])\n    # A singleton has no UV-continuous edge to any other face.\n    connected=np.zeros(len(f),dtype=bool)\n    for edge,ids,_ in edge_rows:\n        if len(ids)!=2:continue\n        i,j=ids\n        ii=[int(np.flatnonzero(f[i]==v.index)[0]) for v in edge.verts]\n        jj=[int(np.flatnonzero(f[j]==v.index)[0]) for v in edge.verts]\n        if np.max(np.abs(pre[i,ii]-pre[j,jj]))<=1e-7:connected[i]=connected[j]=True\n    reference=connected&(~deg)&(area_uv>1e-13)\n    resized=0\n    if np.any(reference):\n        rat=area_uv[reference]/ar[reference]\n        k=np.argsort(rat)\n        weights=np.cumsum(ar[reference][k])\n        density=rat[k[min(np.searchsorted(weights,weights[-1]*.5),len(k)-1)]]\n        oversized=np.flatnonzero((~connected)&(~deg)&(area_uv>4*density*ar))\n        for i in oversized:\n            # Recreate the triangle at local mesh scale, not a shrunk distorted UV.\n            shape=np.array([[0.,0.],[al[i],0.],[ax[i],ay[i]]])*math.sqrt(density)\n            shape+=pre[i].mean(axis=0)-shape.mean(axis=0)\n            ff=bm.faces[int(i)]\n            index={int(v):k for k,v in enumerate(f[i])}\n            for lp in ff.loops:lp[uv_layer].uv=shape[index[lp.vert.index]]\n            resized+=1\n        if resized:bmesh.update_edit_mesh(m,loop_triangles=False,destructive=False)\n    bpy.ops.uv.pack_islands(rotate=True,margin_method='FRACTION',margin=margin/atlas)\n    corner=read_corners()\n    mapped,overlap,stretch,conflicts=stats(corner)\n    report={'attempt':level,'seam_angle_deg':angle,'region_split':regions,'mapped_pct':100*mapped,'sampled_overlap_pct':100*overlap,'area_weighted_stretch_p95':stretch,'conflicting_faces':len(conflicts),'duplicate_faces_shared':duplicates,'oversized_singletons_resized':resized,'region_patches':region_report,'candidate_region_edges':len(cut),'applied_region_edges':len(cut) if level<=1 else 0}\n    trials.append(report)\n    print('Character Studio UV trial '+json.dumps(report),flush=True)\n    previous_conflicts=conflicts\n    if mapped>=.997 and overlap<=.0025 and stretch<=3.5 and corner.min()>=-1e-5 and corner.max()<=1.00001:\n        best=corner;break\nif best is None:\n    raise RuntimeError('Seam Angle Based failed UV checks in initial attempt and three retries. No fallback: '+json.dumps(trials))\nout=best[face_copy].copy()\nif duplicates:out[alias]=best[face_copy[alias,None],alias_order]\nnp.savez(dst, uv=out, report=np.array(json.dumps(trials)))\n"

def _seam_angle_uv(v, f, resolution, padding, regions=False):
    configured=os.environ.get('CHARACTER_STUDIO_BLENDER')
    blender=configured or r'__BLENDER_EXE__'
    if not Path(blender).is_file():
        import shutil
        blender=shutil.which('blender')
    if not blender:
        raise RuntimeError('Seam Angle Based requires Blender; set CHARACTER_STUDIO_BLENDER')
    with tempfile.TemporaryDirectory(prefix='character-studio-uv-') as td:
        d=Path(td)
        src=d/'input.npz';dst=d/'output.npz';log=d/'blender.log';worker=d/'unwrap.py'
        np.savez(src,v=v,f=f)
        worker.write_text(_WORKER,encoding='utf8')
        cmd=[blender,'-b','--factory-startup','-t','4','--python-exit-code','2','--python',str(worker),'--',str(src),str(dst),str(resolution or 1024),str(padding),str(Path(__file__).with_name('Reviewed_Tunic_Seams.npz')), 'regions' if regions else 'standard']
        with log.open('wb') as stream, subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as proc:
            import time
            start=time.monotonic()
            try:
                while proc.poll() is None:
                    mm.throw_exception_if_processing_interrupted()
                    if time.monotonic()-start>240:
                        raise TimeoutError('Seam Angle Based exceeded four minutes')
                    time.sleep(.2)
            except BaseException:
                proc.kill();proc.wait()
                raise
        lines=log.read_text(encoding='utf8',errors='replace')
        if proc.returncode or not dst.is_file():
            raise RuntimeError('Seam Angle Based unwrap failed: '+lines[-4000:])
        with np.load(dst,allow_pickle=False) as d0:
            uv=d0['uv'];print('Character Studio Seam Angle Based checks: '+str(d0['report']),flush=True)
    if uv.shape!=(len(f),3,2) or not np.isfinite(uv).all():
        raise RuntimeError('Invalid per-corner UV output')
    uv=uv.reshape(-1,2).copy()
    uv[:,1]=1.-uv[:,1]  # Match the existing Comfy MESH convention.
    corners=f.ravel()
    # Split only where a per-vertex UV differs: no welding or geometry changes.
    keys=np.column_stack((corners,np.rint(uv*1e7).astype(np.int64)))
    _,first,inv=np.unique(keys,axis=0,return_index=True,return_inverse=True)
    return corners[first],inv.reshape(-1,3).astype(np.int32),uv[first]

class CharacterStudioUnwrapUVs(UnwrapMesh):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id='CharacterStudioUnwrapUVs',
            display_name='Character Studio - Unwrap UVs (Preserve Topology)',
            category='Character Studio/Texturing',
            description='Mark seams and unfold with Blender Angle Based. Duplicate UV seam vertices without moving or welding the mesh.',
            inputs=[
                IO.Mesh.Input('mesh'),
                IO.Combo.Input('segmenter',options=['seam_angle_based','seam_angle_regions','pec','adaptive'],default='seam_angle_based'),
                IO.Int.Input('resolution',default=4096,min=0,max=8192,step=256),
                IO.Int.Input('padding',default=4,min=0,max=16),
            ],
            outputs=[IO.Mesh.Output('mesh')],
            hidden=[IO.Hidden.unique_id],
        )

    @classmethod
    def execute(cls,mesh,segmenter,resolution,padding):
        if segmenter in ('pec','adaptive'):  # Archived workflow playback only, never a fallback.
            return super().execute(mesh,segmenter,resolution,padding,weld_distance=0.0,preserve_input_topology=True)
        if segmenter not in ('seam_angle_based','seam_angle_regions'):
            raise ValueError('Unknown unwrap method: '+str(segmenter))
        if mesh.texture is not None:
            raise ValueError('Unwrap before painting; rebake existing textures explicitly.')
        vs,fs,us,cs=[],[],[],[]
        batched=isinstance(mesh.vertices,list) or mesh.vertices.ndim==3
        size=len(mesh.vertices) if batched else 1; bar=comfy.utils.ProgressBar(size)
        for i in range(size):
            vi=mesh.vertices[i] if batched else mesh.vertices
            fi=mesh.faces[i] if batched else mesh.faces
            if batched and getattr(mesh,'vert_counts',None) is not None:
                vi=vi[:int(mesh.vert_counts[i])]
            if batched and getattr(mesh,'face_counts',None) is not None:
                fi=fi[:int(mesh.face_counts[i])]
            v=vi.detach().cpu().numpy().astype(np.float32,copy=False)
            f=fi.detach().cpu().numpy().astype(np.int64,copy=False)
            f=f[(f[:,0]!=f[:,1])&(f[:,1]!=f[:,2])&(f[:,2]!=f[:,0])]
            if not len(f) or f.min()<0 or f.max()>=len(v):
                raise ValueError('Seam Angle Based requires valid triangle geometry')
            mapping,out,uv=_seam_angle_uv(v,f,int(resolution),int(padding),segmenter=='seam_angle_regions')
            vs.append(torch.from_numpy(v[mapping]).to(vi.device))
            fs.append(torch.from_numpy(out).to(vi.device))
            us.append(torch.from_numpy(uv).to(vi.device))
            if mesh.vertex_colors is not None:
                vc=mesh.vertex_colors
                if isinstance(vc,list) or vc.ndim==3: vc=vc[i]
                cs.append(torch.from_numpy(vc.detach().cpu().numpy()[mapping]).to(vi.device))
            bar.update(1)
        return IO.NodeOutput(_pack_uv_meshes(vs,fs,us,cs if cs else None))

class CharacterStudioUVExtension(ComfyExtension):
    async def get_node_list(self):
        return [CharacterStudioUnwrapUVs]

async def comfy_entrypoint():
    return CharacterStudioUVExtension()
