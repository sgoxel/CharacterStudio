"""ComfyUI node: Character Studio Rig Humanoid."""
from io import BytesIO
from pathlib import Path
import json
import os
import subprocess
import tempfile
import time


FILE_TYPES = 'FILE_3D_GLB,FILE_3D'


def _file_bytes(model):
    if (getattr(model, 'format', None) or 'glb') != 'glb':
        raise ValueError(f"A GLB model is needed, got {getattr(model, 'format', None)!r}")
    return model.get_bytes()

def _doc(raw):
    if raw[:4] != b'glTF': raise ValueError('Expected a GLB file')
    n = int.from_bytes(raw[12:16], 'little')
    return json.loads(raw[20:20+n])


_BLENDER_PORTABLE = """
import bpy, sys
from pathlib import Path
src, dst, mode, height, rescale, modular = sys.argv[sys.argv.index('--')+1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
meshes = [o for o in bpy.context.scene.objects if o.type=='MESH' and (mode=='rigify' or o.vertex_groups)]
tri = sum(sum(len(q.vertices)-2 for q in o.data.polygons) for o in meshes)
if not tri: raise ValueError('Portable rig input contains no mesh')

def rigify_mesh(meshes, height, rescale, modular=False):
    import addon_utils
    from mathutils import Vector
    from statistics import median

    addon_utils.enable('rigify', default_set=True)
    if 'rigify' not in bpy.context.preferences.addons:
        raise RuntimeError('This Blender installation does not include Rigify')
    verts = [obj.matrix_world @ v.co for obj in meshes for v in obj.data.vertices]
    z0,z1 = min(v.z for v in verts),max(v.z for v in verts)
    h = z1-z0
    if h <= 1e-6:
        raise ValueError('Stage 9 mesh has no upright height')
    middle = [v for v in verts if z0+.40*h <= v.z <= z0+.64*h]
    if not middle:
        raise ValueError('Stage 9 mesh has no torso section')
    cx=(min(v.x for v in middle)+max(v.x for v in middle))/2
    cy=median(v.y for v in middle)
    scale=height/h if rescale else 1
    bpy.ops.object.select_all(action='DESELECT')
    for obj in meshes:
        if rescale:
            obj.location = (obj.location-Vector((cx,cy,z0)))*scale
            obj.scale *= scale
        obj.select_set(True)
    bpy.context.view_layer.objects.active=meshes[0]
    bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
    h*=scale
    if rescale:
        cx=cy=z0=0.
    verts=[obj.matrix_world @ v.co for obj in meshes for v in obj.data.vertices]
    def point(x,y,z): return Vector((cx+x*h,cy+y*h,z0+z*h))
    bpy.ops.object.armature_human_metarig_add()
    meta=bpy.context.object
    bpy.ops.object.mode_set(mode='EDIT')
    e=meta.data.edit_bones
    face=e.get('face')
    if face:
        for b in [*face.children_recursive,face]:
            e.remove(b)
    old={b.name:(b.head.copy(),b.tail.copy(),b.use_connect) for b in e}
    for b in e: b.use_connect=False
    for b in e:
        a,c,_=old[b.name]
        b.head=point(*(a/1.98)); b.tail=point(*(c/1.98))
    axial=[(.545,.020),(.590,.010),(.640,.004),(.705,.012),(.805,.006),(.850,-.017),(.882,-.019),(.97,-.02)]
    for i,((a,y),(b,ty)) in enumerate(zip(axial,axial[1:])):
        spine=e['spine' if not i else f'spine.{i:03}']
        spine.head=point(0,y,a); spine.tail=point(0,ty,b)
    for side,s in [('L',1),('R',-1)]:
        # Measure separate sides. The shoulder height follows the inner sleeve,
        # excluding the shoulder plate and never forcing all three pivots level.
        arm=[v for v in verts if .64 <= (v.z-z0)/h <= .92 and s*(v.x-cx)>.18*h]
        if not arm: raise ValueError('Rigify needs a front-facing humanoid with extended arms')
        span=max(s*(v.x-cx)/h for v in arm)
        if not .32<=span<=.68: raise ValueError('Rigify could not fit the arm span; use an upright T/A pose')
        def sample(x,fallback,b=0.02):
            sect=[v for v in arm if abs(s*(v.x-cx)/h-x)<b]
            if len(sect)<8: return 0,fallback
            return (median(v.y for v in sect)-cy)/h,(median(v.z for v in sect)-z0)/h
        sh=min(.110,max(.085,span*.22)); el=span*.49; wr=span*.79
        iy,iz=sample(span*.37,.775)
        ey,ez=sample(el,.765)
        wy,wz=sample(span*.84,.745)
        sz=min(.85,max(.76,iz+(iz-ez)*.70))
        def p(x,y,z): return point(s*x,y,z)
        shoulder=p(sh,iy,sz); elbow=p(el,ey,ez); wrist=p(wr,wy,wz)
        hand=p(span*.90,wy,wz)
        for n,a,b in [('shoulder',p(.021,-.032,.81),shoulder),('upper_arm',shoulder,elbow),
                      ('forearm',elbow,wrist),('hand',wrist,hand)]:
            e[n+'.'+side].head=a; e[n+'.'+side].tail=b
        th=p(.054,.012,.545); kn=p(.061,-.012,.311); an=p(.069,.012,.085)
        ball=p(.074,-.050,.030); toe=p(.079,-.083,.026)
        for n,a,b in [('thigh',th,kn),('shin',kn,an),('foot',an,ball),('toe',ball,toe),
                      ('heel.02',p(.052,.038,.018),p(.080,.038,.018))]:
            e[n+'.'+side].head=a; e[n+'.'+side].tail=b
        # Map Rigify's own palm/finger template to the observed hand span.
        # The authored template drives the fingers; no custom bones are made.
        handnames=[k for k in old if k.endswith('.'+side) and k.startswith(('palm.','f_','thumb.'))]
        tw,tt,_=old['hand.'+side]
        axis=(tt-tw).normalized()
        palm_points=[old[k][0] for k in handnames if k.startswith('palm.')]
        across=palm_points[-1]-palm_points[0]; across=(across-across.dot(axis)*axis).normalized()
        normal=axis.cross(across).normalized()
        tip=max((a-tw).dot(axis) for k in handnames for a in old[k][:2])
        def finger(a):
            v=a-tw
            return wrist+Vector((s*v.dot(axis)/tip*(span-wr)*h,v.dot(across)*h*.5,v.dot(normal)*h*.36))
        for name in handnames:
            b=e[name]
            b.head=finger(old[name][0]); b.tail=finger(old[name][1])
    for b in e:
        if old[b.name][2]: b.use_connect=True
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.pose.rigify_generate()
    rig=bpy.context.object
    if rig==meta: raise RuntimeError('Rigify did not generate a rig')
    rig.name='Character Studio Rigify'

    def bind(objects):
        bpy.ops.object.select_all(action='DESELECT')
        for obj in objects: obj.select_set(True)
        rig.select_set(True); bpy.context.view_layer.objects.active=rig
        bpy.ops.object.parent_set(type='ARMATURE_AUTO')
    def coverage(obj):
        return sum(any(g.weight>1e-8 for g in v.groups) for v in obj.data.vertices)
    proxy_used=False
    intact=bool(modular and len(meshes)==2)
    stitched=bool(modular and not intact)
    if intact:
        def zb(obj):
            z=[(obj.matrix_world @ v.co).z for v in obj.data.vertices]
            return min(z),max(z)
        bounds=[zb(o) for o in meshes]
        ordinal=sorted(range(2),key=lambda i:bounds[i][1]-bounds[i][0],reverse=True)
        a,b=ordinal; low,top=bounds[a]; hlo,hhi=bounds[b]; full=top-low
        if not (full>.9*h and hlo>top-.24*full and hhi<top+.10*full):
            raise RuntimeError('Two-piece binding requires one intact body and one independent upper-head hair mesh')
        parts={'body':meshes[a],'hair':meshes[b]}
        parts['body'].name='MPFB Intact Body'
        parts['hair'].name='MPFB Hair Cap'
    if stitched:
        parts={label:next((o for o in meshes if o.name==source),None) for label,source in
               [('body','MPFB Headless T-Pose with Native UV'),('face','body'),('hair','head'),('stitch','Neck Stitch')]}
        if len(meshes)!=4 or any(o is None for o in parts.values()):
            raise RuntimeError('Modular binding needs the named v10 body, head, hair and neck strip')
        stitch=parts['stitch']
        rim=[stitch.matrix_world @ v.co for v in stitch.data.vertices]
        lo,hi=min(v.z for v in rim),max(v.z for v in rim)
        central_x=(min(v.x for v in rim)+max(v.x for v in rim))/2
        half_width=(max(v.x for v in rim)-min(v.x for v in rim))/2
        if not .005 < hi-lo < .025:
            raise RuntimeError('Unexpected modular neck strip height')
    # The validated warrior needed a remeshed binding proxy. Bind the
    # proxy, not the final mesh: preserve UVs, materials and topology.
    for obj in ([parts['body']] if modular else meshes):
        # Retry a slightly coarser binding shell if thin internal contacts make
        # bone heat fail. The real painted mesh is never remeshed or simplified.
        for voxel_fraction in (.0053, .0065):
            proxy=obj.copy(); proxy.data=obj.data.copy()
            bpy.context.scene.collection.objects.link(proxy)
            bpy.ops.object.select_all(action='DESELECT')
            proxy.select_set(True); bpy.context.view_layer.objects.active=proxy
            proxy.data.remesh_voxel_size=h*voxel_fraction
            bpy.ops.object.voxel_remesh()
            bind([proxy])
            count=coverage(proxy)
            print(f'Rigify proxy binding ({voxel_fraction}): {count}/{len(proxy.data.vertices)} vertices',flush=True)
            if len(proxy.data.vertices) and count >= .95*len(proxy.data.vertices):
                break
            rejected=proxy.data
            bpy.data.objects.remove(proxy,do_unlink=True)
            if not rejected.users: bpy.data.meshes.remove(rejected)
        else:
            raise RuntimeError('Blender automatic weights did not bind enough of the Rigify proxy')
        if count!=len(proxy.data.vertices):
            # Fill only isolated unbound proxy points from the nearest point
            # whose weights were computed by Blender's heat solver.
            from mathutils.kdtree import KDTree
            valid=[v for v in proxy.data.vertices if any(g.weight>1e-8 for g in v.groups)]
            index=KDTree(len(valid))
            for v in valid: index.insert(v.co,v.index)
            index.balance()
            for v in proxy.data.vertices:
                if any(g.weight>1e-8 for g in v.groups): continue
                _, j, gap=index.find(v.co)
                if gap>h*.035: raise RuntimeError('Unbound Rigify proxy island is too far from weighted geometry')
                for g in proxy.data.vertices[j].groups:
                    if g.weight>1e-8: proxy.vertex_groups[g.group].add([v.index],g.weight,'REPLACE')
        bpy.context.view_layer.objects.active=obj
        mod=obj.modifiers.new('Rigify weight transfer','DATA_TRANSFER')
        mod.object=proxy; mod.use_vert_data=True; mod.data_types_verts={'VGROUP_WEIGHTS'}
        mod.vert_mapping='POLYINTERP_NEAREST'
        mod.layers_vgroup_select_src='ALL';mod.layers_vgroup_select_dst='NAME'
        bpy.ops.object.datalayout_transfer(modifier=mod.name)
        bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.data.objects.remove(proxy,do_unlink=True)
        proxy_used=True
        if coverage(obj)!=len(obj.data.vertices):
            raise RuntimeError('Blender weight transfer left unweighted vertices')
        mod=obj.modifiers.new('Rigify armature','ARMATURE');mod.object=rig
        world=obj.matrix_world.copy()
        obj.parent=rig;obj.matrix_world=world

    if modular:
        def ease(u):
            u=max(0.,min(1.,u))
            return u*u*(3.-2.*u)
        def vg(obj,name):
            return obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
        neckname='DEF-spine.004';headname='DEF-spine.006'
        if neckname not in rig.data.bones or headname not in rig.data.bones:
            raise RuntimeError('Rigify does not expose expected head/neck deform bones')
        for role,obj in parts.items():
            if role!='body':
                mod=obj.modifiers.new('Modular Rigify armature','ARMATURE');mod.object=rig
                world=obj.matrix_world.copy()
                obj.parent=rig;obj.matrix_world=world
            ng=vg(obj,neckname);hg=vg(obj,headname)
            for v in obj.data.vertices:
                pos=obj.matrix_world @ v.co
                if role=='body':
                    if intact:
                        continue
                    blend=ease((pos.z-(lo-.055))/.055)*(1-ease((abs(pos.x-central_x)-half_width-.003)/.019))
                    if blend<=0.:continue
                    prior=[(g.group,g.weight*(1-blend)) for g in v.groups if g.group!=ng.index]
                    left=next((g.weight*(1-blend) for g in v.groups if g.group==ng.index),0.)
                    for g in list(v.groups):obj.vertex_groups[g.group].remove([v.index])
                    for j,w in prior:
                        if w>1e-8:obj.vertex_groups[j].add([v.index],w,'REPLACE')
                    ng.add([v.index],blend+left,'REPLACE')
                else:
                    amount=1. if role=='hair' else 0. if role=='stitch' else ease((pos.z-hi)/.073)
                    if amount<1.:ng.add([v.index],1.-amount,'REPLACE')
                    if amount>0.:hg.add([v.index],amount,'REPLACE')
        print('Modular head, hair and stitch weight roles assigned',flush=True)

    # Use the generated deform skeleton, stripping Rigify's Blender-only
    # controls. Preserve deform bones and their bind matrices.
    roles={'spine':'Hips','spine.001':'Spine','spine.002':'Spine1','spine.003':'Spine2',
           'spine.004':'Neck','spine.006':'Head'}
    parents={'Hips':None,'Spine':'Hips','Spine1':'Spine','Spine2':'Spine1','Neck':'Spine2','Head':'Neck'}
    for short,side in [('L','Left'),('R','Right')]:
        for base,role,parent in [('shoulder','Shoulder','Spine2'),('upper_arm','Arm','Shoulder'),
             ('forearm','ForeArm','Arm'),('hand','Hand','ForeArm'),('thigh','UpLeg','Hips'),
             ('shin','Leg','UpLeg'),('foot','Foot','Leg'),('toe','ToeBase','Foot')]:
            roles[base+'.'+short]=side+role
            parents[side+role]=parent if parent in {'Spine2','Hips'} else side+parent
        for part,role in [('thumb','Thumb'),('f_index','Index'),('f_middle','Middle'),('f_ring','Ring'),('f_pinky','Pinky')]:
            for j in range(1,4):
                roles[f'{part}.{j:02}.{short}']=side+'Hand'+role+str(j)
                parents[side+'Hand'+role+str(j)]=side+'Hand'+(role+str(j-1) if j>1 else '')
    canonical={'DEF-'+k:'mixamorig:'+v for k,v in roles.items()}
    source={v:k for k,v in canonical.items()}
    if not set(source.values()) <= set(rig.data.bones.keys()):
        raise RuntimeError('The Rigify template did not generate the expected humanoid and finger joints')
    keep={b.name for b in rig.data.bones if b.use_deform}
    groups={b.name: next((p.name for p in [b,*b.parent_recursive] if p.name in canonical), 'DEF-spine')
            for b in rig.data.bones if b.name in keep}
    rig.animation_data_clear()
    rig.data.animation_data_clear()
    for pb in rig.pose.bones:
        for c in list(pb.constraints): pb.constraints.remove(c)
        pb.matrix_basis.identity()
    bpy.context.view_layer.objects.active=rig
    bpy.ops.object.mode_set(mode='EDIT')
    e=rig.data.edit_bones
    for bone in e: bone.use_connect=False
    for name in keep:
        b=e[name]
        if name in canonical:
            parent=parents[canonical[name].split(':')[1]]
            b.parent=e[source['mixamorig:'+parent]] if parent else None
        else:
            b.parent=e[groups[name]]
    for name in list(e.keys()):
        if name not in keep: e.remove(e[name])
    for old,new in canonical.items():
        e[old].name=new
    bpy.ops.object.mode_set(mode='OBJECT')
    for obj in meshes:
        for old,new in canonical.items():
            # Blender commonly renames the groups automatically with the bones.
            vg=obj.vertex_groups.get(old)
            if vg: vg.name=new
        group_names={g.index:g.name for g in obj.vertex_groups}
        for v in obj.data.vertices:
            weights=sorted(((g.weight,g.group) for g in v.groups
                            if g.weight>1e-8 and group_names[g.group] in rig.data.bones),
                           reverse=True)[:4]
            if not weights: raise RuntimeError('No usable Rigify weights on a vertex')
            all_ids=[g.group for g in v.groups]
            for g in all_ids: obj.vertex_groups[g].remove([v.index])
            norm=sum(w for w,_ in weights)
            for w,g in weights: obj.vertex_groups[g].add([v.index],w/norm,'REPLACE')
    if intact:
        hair=parts['hair']; group=hair.vertex_groups.get('mixamorig:Head')
        if group is None or any(len(v.groups)!=1 or v.groups[0].group!=group.index or abs(v.groups[0].weight-1)>1e-6 for v in hair.data.vertices):
            raise RuntimeError('Intact workflow hair is not fully bound to the head bone')
        if coverage(parts['body'])!=len(parts['body'].data.vertices):
            raise RuntimeError('Intact body skin binding is incomplete')
        print(f'Modular seam pose test: intact neck shares one body mesh; {len(hair.data.vertices)} hair vertices pinned to the Head bone',flush=True)
    if stitched:
        from mathutils.kdtree import KDTree
        links=[]
        for label,plane in [('body',lo),('face',hi)]:
            obj=parts[label]
            tree=KDTree(len(obj.data.vertices))
            for v in obj.data.vertices:tree.insert(obj.matrix_world @ v.co,v.index)
            tree.balance()
            for v in parts['stitch'].data.vertices:
                p=parts['stitch'].matrix_world @ v.co
                if abs(p.z-plane)>3e-6:continue
                _,v_id,gap=tree.find(p)
                if gap>3e-6:raise RuntimeError('A modular boundary point did not coincide in the bind pose')
                links.append((label,v.index,v_id))
        if len(links)<100:raise RuntimeError('Too few modular boundary points for seam test')
        for name,rot in [('mixamorig:Neck',(0.,.12,-.11)),('mixamorig:Head',(.09,.19,.08))]:
            bone=rig.pose.bones[name];bone.rotation_mode='XYZ';bone.rotation_euler=rot
        bpy.context.view_layer.update()
        deps=bpy.context.evaluated_depsgraph_get()
        ev={k:o.evaluated_get(deps) for k,o in parts.items()}
        def world(o,i):return o.matrix_world @ o.data.vertices[i].co
        seam_gap=max((world(ev['stitch'],j)-world(ev[k],i)).length for k,j,i in links)
        if seam_gap>1e-5:raise RuntimeError('Neck seam opened during test pose')
        print(f'Modular seam pose test: {len(links)} corresponding vertices, max gap {seam_gap*1000:.6f} mm',flush=True)
        for name in ('mixamorig:Neck','mixamorig:Head'):rig.pose.bones[name].matrix_basis.identity()
        bpy.context.view_layer.update()
    bpy.ops.object.select_all(action='DESELECT')
    for obj in [rig,*meshes]: obj.select_set(True)
    bpy.context.view_layer.objects.active=rig
    bpy.context.view_layer.update()
    return rig


if mode=='rigify':
    if [o for o in bpy.context.scene.objects if o.type=='ARMATURE']:
        raise ValueError('Use the unrigged Stage 9 source')
    rigify_mesh(meshes,float(height),rescale=='1',modular=='1')
    bpy.ops.export_scene.gltf(filepath=dst, export_format='GLB', use_selection=True,
        export_draco_mesh_compression_enable=False, export_animations=False,
        export_yup=True, export_cameras=False, export_lights=False)
else:
    rig = [o for o in bpy.context.scene.objects if o.type=='ARMATURE']
    assert rig and any(o.vertex_groups for o in meshes), 'GLB reimport has no skinned mesh'
    rig_bone_count = len(rig[0].data.bones)
    bpy.ops.object.select_all(action='DESELECT')
    for o in rig+meshes: o.select_set(True)
    bpy.context.view_layer.objects.active=rig[0]
    # glTF import multiplies the base image by vertex colors in a Mix node.
    # FBX requires a directly linked image; the vertex colors are exported separately.
    embedded_base = set()
    for obj in meshes:
        for material in obj.data.materials:
            if not material or not material.use_nodes:
                continue
            tree = material.node_tree
            for shader in (node for node in tree.nodes if node.type == 'BSDF_PRINCIPLED'):
                base = shader.inputs['Base Color']
                if base.is_linked:
                    link = base.links[0]
                    source = link.from_node
                    if source.type in {'MIX', 'MIX_RGB'}:
                        inputs = [edge for socket in source.inputs if socket.enabled for edge in socket.links]
                        images = [edge for edge in inputs if edge.from_node.type == 'TEX_IMAGE']
                        if len(images) == 1 and any(edge.from_node.type == 'VERTEX_COLOR' for edge in inputs):
                            link = images[0]
                            tree.links.new(link.from_socket, base)
                            source = link.from_node
                    if source.type == 'TEX_IMAGE' and source.image:
                        embedded_base.add(material.name)
    bpy.ops.export_scene.fbx(filepath=dst,use_selection=True,object_types={'ARMATURE','MESH'},
        add_leaf_bones=False,bake_anim=False,axis_forward='-Z',axis_up='Y',
        apply_unit_scale=True,path_mode='COPY',embed_textures=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=dst)
    arm = [o for o in bpy.context.scene.objects if o.type=='ARMATURE']
    skinned = [o for o in bpy.context.scene.objects if o.type=='MESH' and o.vertex_groups]
    assert arm and skinned and len(arm[0].data.bones) >= rig_bone_count
    assert sum(sum(len(q.vertices)-2 for q in o.data.polygons) for o in skinned)==tri, 'FBX skinned triangle count changed'
    reimported_base = {material.name for obj in skinned for material in obj.data.materials
        if material and material.node_tree and any(node.type == 'TEX_IMAGE' and node.image
        and node.image.packed_file for node in material.node_tree.nodes)}
    assert embedded_base <= reimported_base, 'FBX did not embed one or more base-color textures' 
"""


def _blender(blender, source, destination, mode, log, height=1.7, rescale=True, modular=False):
    import comfy.model_management as mm
    worker=Path(log).with_name('portable_rig_worker.py')
    worker.write_text(_BLENDER_PORTABLE,encoding='utf-8')
    cmd=[str(blender),'--background','--factory-startup','--threads','6','--python-exit-code','1',
         '--python',str(worker),'--',str(source),str(destination),mode,str(height),'1' if rescale else '0','1' if modular else '0']
    with log.open('wb') as stream, subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as proc:
        start=time.monotonic()
        try:
            while proc.poll() is None:
                mm.throw_exception_if_processing_interrupted()
                if time.monotonic()-start>240: raise TimeoutError('Blender portable rig export exceeded four minutes')
                time.sleep(.25)
        except BaseException:
            proc.kill()
            raise
    if proc.returncode or not destination.is_file():
        details=log.read_text(encoding='utf8',errors='replace')
        failure=details if len(details)<=4300 else details[:1150]+'\\n...\\n'+details[-3100:]
        raise RuntimeError(f'Blender portable {mode} failed (exit {proc.returncode}): '+failure)


def _triangles(doc):
    return sum(doc['accessors'][q['indices']]['count']//3 for m in doc.get('meshes',[]) for q in m['primitives'])


def _portable(raw, blender, height, rescale, modular=False):
    import comfy.model_management as mm
    blender=Path(blender)
    if not blender.is_file(): raise ValueError('Choose the installed Blender executable for GLB/FBX export')
    initial=_doc(raw); n=_triangles(initial)
    if initial.get('skins') or initial.get('animations'): raise ValueError('Use the unrigged Stage 9 source')
    mm.unload_all_models(); mm.soft_empty_cache()
    with tempfile.TemporaryDirectory(prefix='character-studio-portable-rig-') as d:
        p=Path(d); source=p/'source.glb'; glb=p/'character.glb'; fbx=p/'character.fbx'
        source.write_bytes(raw)
        _blender(blender,source,glb,'rigify',p/'rigify.log',height,rescale,modular)
        final=glb.read_bytes()
        doc=_doc(final)
        out_count=_triangles(doc)
        if not doc.get('skins') or doc.get('animations'):
            raise RuntimeError('Rigify output missing validated non-animated skin')
        if out_count!=n:
            # Blender's glTF importer removes repeated exact face indices
            # before binding. Permit that only on the verified hair asset
            # of an intact two-piece character, not on its body.
            import numpy as np
            prim_sets=[mesh.get('primitives',[]) for mesh in initial.get('meshes',[])]
            if not modular or len(prim_sets)!=2 or any(len(pp)!=1 for pp in prim_sets):
                raise RuntimeError(f'Unexpected Rigify triangle delta: {n} -> {out_count}')
            chunks=int.from_bytes(raw[12:16],'little')
            data=memoryview(raw)[28+chunks:]
            source_counts=[];unique_counts=[]
            for pp in prim_sets:
                a=initial['accessors'][pp[0]['indices']]
                v=initial['bufferViews'][a['bufferView']]
                if a['type']!='SCALAR' or v.get('byteStride') or a.get('sparse'):
                    raise RuntimeError('Cannot verify source non-unique triangle indices')
                dt={5121:'<u1',5123:'<u2',5125:'<u4'}[a['componentType']]
                faces=np.frombuffer(data,dt,a['count'],int(v.get('byteOffset',0)+a.get('byteOffset',0))).reshape(-1,3)
                source_counts.append(len(faces));unique_counts.append(len(np.unique(np.sort(faces,axis=1),axis=0)))
            final_counts=sorted(sum(doc['accessors'][q['indices']]['count']//3 for q in part['primitives']) for part in doc.get('meshes',[]))
            body=source_counts.index(max(source_counts))
            if source_counts[body]!=unique_counts[body] or final_counts!=sorted(unique_counts) or n-out_count>30:
                raise RuntimeError(f'Rigify unexpected mesh change: {source_counts}, unique {unique_counts}, ran {final_counts}')
            print(f'Blender removed {n-out_count} exact duplicate hair faces; the intact body count is unchanged.',flush=True)
            n=out_count
        joints={doc['nodes'][i]['name'] for skin in doc['skins'] for i in skin['joints']}
        if any(f'mixamorig:{side}Hand{finger}{i}' not in joints
               for side in ('Left','Right') for finger in ('Thumb','Index','Middle','Ring','Pinky') for i in (1,2,3)):
            raise RuntimeError('Rigify GLB is missing exported finger bones')
        _blender(blender,glb,fbx,'fbx',p/'export.log')
        pose_test = next((x.strip() for x in (p/'rigify.log').read_text(encoding='utf-8',errors='replace').splitlines()
                          if x.startswith('Modular seam pose test:')), None)
        if modular and pose_test is None: raise RuntimeError('Missing modular pose seam verification')
        if pose_test: print(pose_test, flush=True)
        report={'modularPoseTest': pose_test, 'summary': f'Rigify: {len(joints)} joints, {n} triangles, GLB + FBX',
                'warnings': ['Finger bones do not separate fused finger geometry.'],
                'rigger': 'Blender Rigify', 'portableFormats':['GLB','FBX'],
                'fbxReimportChecked':True}
        return {'glb': final,'report': report},fbx.read_bytes()



_BLENDER_WARDROBE = r"""
import sys, json, math, bpy, addon_utils, bmesh
import numpy as np
from pathlib import Path
from mathutils import Vector, Euler
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform
src,dst,mode,extra,config = sys.argv[sys.argv.index('--')+1:]
cfg=json.loads(config)
bpy.ops.wm.read_factory_settings(use_empty=True)
def mesh_objects():
    return [o for o in bpy.context.scene.objects if o.type=='MESH' and o.data.materials]
def export(objects, path, animated=False, draco=False):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objects: o.hide_set(False); o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=path,export_format='GLB',use_selection=True,
        export_draco_mesh_compression_enable=draco, export_draco_position_quantization=16,
        export_draco_normal_quantization=12, export_draco_texcoord_quantization=14,
        export_animations=animated, export_animation_mode='NLA_TRACKS', export_yup=True,
        export_cameras=False,export_lights=False)
def bake_obj(obj,name):
    ev=obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    out=bpy.data.objects.new(name,bpy.data.meshes.new_from_object(ev,preserve_all_data_layers=True,
                                  depsgraph=bpy.context.evaluated_depsgraph_get()))
    bpy.context.collection.objects.link(out); out.matrix_world=ev.matrix_world.copy()
    return out
def base_tex(obj, tex, name, base):
    # Keep the fabric's folds from the original UV texture while setting an opaque, shared palette.
    i=bpy.data.images.load(str(tex),check_existing=False)
    i.scale(512,512); px=np.empty(512*512*4,dtype=np.float32); i.pixels.foreach_get(px)
    a=px.reshape((512,512,4))
    luma=a[:,:,:3].mean(axis=2)
    yy,xx=np.indices((512,512))
    weave=1+.027*np.sin(xx*math.pi/2)*np.cos(yy*math.pi/2)
    shade=np.clip(.70+.56*luma,.70,1.26)*weave
    a[:,:,:3]=np.clip(shade[:,:,None]*np.array(base)[None,None,:],0,1); a[:,:,3]=1
    i.pixels.foreach_set(px); i.update(); i.name=name+' Base Color'
    i.filepath_raw=str(Path(dst).parent/(name+'_base.png')); i.file_format='PNG'; i.save(); i.pack()
    material=bpy.data.materials.new(name); material.use_nodes=True
    b=material.node_tree.nodes.get('Principled BSDF'); b.inputs['Roughness'].default_value=.87
    t=material.node_tree.nodes.new('ShaderNodeTexImage'); t.image=i
    material.node_tree.links.new(t.outputs['Color'],b.inputs['Base Color'])
    obj.data.materials.clear(); obj.data.materials.append(material)
def tree(obj):
    e=obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    e.data.calc_loop_triangles()
    coords=[e.matrix_world @ v.co for v in e.data.vertices]
    faces=[tuple(t.vertices) for t in e.data.loop_triangles]
    return coords,faces,BVHTree.FromPolygons(coords,faces,all_triangles=True)
def check(objs):
    for o in objs:
        if not o.data.uv_layers or not o.data.polygons: raise RuntimeError('Missing garment geometry or UVs')
        print('Wardrobe '+o.name+': '+str(sum(len(p.vertices)-2 for p in o.data.polygons))+' triangles',flush=True)
def read_mixamo(spec):
    mixamo=[]
    for item in spec:
        path=Path(item['file'])
        clip=json.loads(path.read_text(encoding='utf-8'))
        frames=int(clip['frameCount'])
        names=list(clip['bones'])
        rotations=np.asarray(clip['rotations'],dtype=float).reshape(frames,len(names),4)
        if not 2<=frames<=1800 or not np.isfinite(rotations).all():raise RuntimeError('Invalid Mixamo frames')
        named={name:i for i,name in enumerate(names)}
        if not all(b in named for b in ('Hips','LeftArm','RightArm','LeftUpLeg','RightUpLeg')):
            raise RuntimeError('Mixamo clip is missing core bones')
        if 'mixamo' not in clip.get('source','').lower() and not clip.get('sourceSha256'):
            raise RuntimeError('Mixamo source provenance missing')
        frame=max(0,min(frames-1,round(float(item.get('sample',.45))*(frames-1))))
        mixamo.append((clip,named,rotations,frame))
    return mixamo
def apply_mixamo(arm, record, frame):
    from mathutils import Quaternion
    clip,named,rotations,_=record
    arms=arm.matrix_world.to_quaternion()
    rest={pb.name:pb.bone.matrix_local.to_quaternion() for pb in arm.pose.bones}
    desired={}
    def delta(pb):
        idx=named.get(pb.name.split(':')[-1])
        if idx is None:return rest[pb.name]
        x,y,z,w=rotations[frame,idx]
        return arms.inverted() @ Quaternion((w,x,-z,y)).normalized() @ arms @ rest[pb.name]
    for pb in arm.pose.bones:
        pb.rotation_mode='QUATERNION';pb.matrix_basis.identity()
        desired[pb.name]=delta(pb)
    for pb in arm.pose.bones:
        if pb.name.split(':')[-1] not in named:continue
        q=desired[pb.name];r=rest[pb.name]
        if pb.parent:
            q=desired[pb.parent.name].inverted() @ q
            r=rest[pb.parent.name].inverted() @ r
        pb.rotation_quaternion=(r.inverted() @ q).normalized()
    hips=arm.pose.bones.get('mixamorig:Hips')
    if hips and clip.get('hip') and clip.get('sourceHipHeight',0)>0:
        world_rest=arm.matrix_world@hips.bone.head_local
        dy=float(clip['hip'][frame*3+1])*world_rest.z/clip['sourceHipHeight']
        hips.location=(arm.matrix_world@hips.bone.matrix_local).to_3x3().inverted() @ Vector((0,0,dy))
    bpy.context.view_layer.update()

def support_chest(rig):
    # Some Rigify conversions attach chest deform helpers to the root.
    # Keep bind positions, weights and names intact on already fitted outfits.
    if not cfg.get('support_chest',False):return
    bones=rig.data.bones
    parent='mixamorig:Spine2'
    targets=[n for n in ('DEF-breast.L','DEF-breast.R') if n in bones and
             bones[n].parent and bones[n].parent.name=='mixamorig:Hips']
    if not targets or parent not in bones:return
    bpy.context.view_layer.objects.active=rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        ed=rig.data.edit_bones
        for name in targets:
            ed[name].use_connect=False
            ed[name].parent=ed[parent]
    finally:bpy.ops.object.mode_set(mode='OBJECT')
    bpy.context.view_layer.update()
    print('Wardrobe chest helpers bound to upper spine:',targets,flush=True)

def balance_motion(arm,objs,records):
    from mathutils import Quaternion
    limit=float(cfg.get('hand_clearance_degrees',0))
    share=float(cfg.get('neck_share',0))
    if not 0<=limit<=15 or not 0<=share<=1:raise ValueError('Invalid motion clearance controls')
    if not records or not (limit or share):return
    garments=[o for o in objs if o.name.startswith(('Cloth Top','Cloth Trousers'))]
    bodies=[o for o in objs if not o.name.startswith(('Cloth ','Leather Shoes')) and
            o.vertex_groups.get('mixamorig:LeftHand')]
    if not garments or not bodies:return
    # Use actual weighted hand triangles. Exclude the wearer's own sleeve
    # from clearance tests to keep a close cuff from lifting the entire arm.
    hands={}
    for side,sign in [('Left',1),('Right',-1)]:
        for obj in bodies:
            ids={g.index for g in obj.vertex_groups if g.name.startswith('mixamorig:'+side+'Hand')
                 or (g.name.startswith('DEF-palm.') and g.name.endswith('.'+side[0]))}
            verts={v.index for v in obj.data.vertices if sum(g.weight for g in v.groups if g.group in ids)>.45}
            if not verts:continue
            obj.data.calc_loop_triangles()
            tris=[tuple(t.vertices) for t in obj.data.loop_triangles if all(i in verts for i in t.vertices)]
            if not tris:continue
            unique,faces=np.unique(np.asarray(tris),return_inverse=True)
            if side not in hands or len(tris)>len(hands[side][2]):
                hands[side]=(obj,unique.tolist(),faces.reshape(-1,3).tolist(),sign)
    surfaces=[]
    for o in garments:
        arm_ids={g.index for g in o.vertex_groups if 'arm' in g.name.lower() or 'Hand' in g.name}
        sleeve={v.index for v in o.data.vertices if sum(g.weight for g in v.groups if g.group in arm_ids)>.55}
        o.data.calc_loop_triangles()
        faces=[tuple(t.vertices) for t in o.data.loop_triangles if not any(i in sleeve for i in t.vertices)]
        if faces:surfaces.append((o,faces))
    def quat(xyzw):
        x,y,z,w=xyzw
        return Quaternion((w,x,y,z)).normalized()
    def store(arr,q):
        arr[:]=(q.x,q.y,q.z,q.w)
    for record in records:
        clip,named,rot,_=record
        if share and 'Neck' in named and 'Head' in named:
            for row in rot:
                neck=row[named['Neck']]
                store(neck,quat(neck).slerp(quat(row[named['Head']]),share))
        if not limit or not hands or not surfaces or 'Spine2' not in named:continue
        for side,(body,idx,faces,sign) in hands.items():
            if not all(side+k in named for k in ('Arm','ForeArm','Hand')):continue
            requests=[]; axes=[]
            for frame,row in enumerate(rot):
                apply_mixamo(arm,record,frame)
                dep=bpy.context.evaluated_depsgraph_get()
                def world(name):return arm.matrix_world@arm.pose.bones['mixamorig:'+side+name].head
                pivot=world('Arm')
                direction=quat(row[named['Spine2']])@Vector((sign,0,0))
                axis=(world('Hand')-pivot).cross(Vector((direction.x,-direction.z,direction.y)))
                axes.append(Vector((axis.x,axis.z,-axis.y)))
                requests.append(0.)
                if axis.length<1e-6:continue
                b=body.evaluated_get(dep)
                pts=[b.matrix_world@b.data.vertices[i].co for i in idx]
                trees=[]
                for o,tri in surfaces:
                    e=o.evaluated_get(dep)
                    trees.append(BVHTree.FromPolygons([e.matrix_world@v.co for v in e.data.vertices],tri,all_triangles=True))
                def contacts(points):
                    hand=BVHTree.FromPolygons(points,faces,all_triangles=True)
                    return sum(len(hand.overlap(tree)) for tree in trees)
                best=contacts(pts)
                if best<=4:continue
                for deg in range(1,math.ceil(limit)+1):
                    turn=Quaternion(axis,math.radians(min(limit,deg)))
                    count=contacts([pivot+turn@(v-pivot) for v in pts])
                    if count<best:best=count;requests[-1]=min(limit,deg)
                    if best<=4:break
            # A smooth temporal envelope anticipates a crossing and eases out.
            # Wrap only clips with matching start and end arm directions.
            loop=abs(quat(rot[0,named[side+'Arm']]).dot(quat(rot[-1,named[side+'Arm']])))>.995
            radius=max(2,round(float(clip['fps'])*.17))
            peaks=[]
            for frame,row in enumerate(rot):
                amount=max((requests[(frame+d)%len(rot)]*(.5+.5*math.cos(math.pi*d/radius))
                            for d in range(-radius,radius+1) if loop or 0<=frame+d<len(rot)),default=0.)
                peaks.append(amount)
                if amount<=0 or axes[frame].length<1e-6:continue
                turn=Quaternion(axes[frame],math.radians(amount))
                for name,i in named.items():
                    if name.startswith((side+'Arm',side+'ForeArm',side+'Hand')):
                        store(row[i],turn@quat(row[i]))
            print('MIXAMO clearance',clip['name'],side,'peak degrees',max(peaks),flush=True)

if mode=='fit':
    bpy.ops.wm.open_mainfile(filepath=cfg['editable'],load_ui=False)
    if not addon_utils.check('bl_ext.blender_org.mpfb')[1]: addon_utils.enable('bl_ext.blender_org.mpfb',default_set=True)
    from bl_ext.blender_org.mpfb.services.humanservice import HumanService
    candidates=[o for o in bpy.context.scene.objects if o.type=='MESH' and len(o.data.vertices)==19158]
    if len(candidates)!=1: raise RuntimeError('Expected one editable MPFB hm08 body with helpers')
    base=candidates[0]
    fits=[]
    palette=[('shoes',(.27,.118,.049))] if cfg.get('shoes') else [('top',(.51,.205,.095)),('bottom',(.135,.174,.157))]
    for key,col in palette:
        mhclo=Path(cfg[key])
        name={'top':'Cloth Top','bottom':'Cloth Trousers','shoes':'Leather Shoes'}[key]
        g=HumanService.add_mhclo_asset(str(mhclo),base,asset_type='Shoes' if key=='shoes' else 'Clothes',subdiv_levels=0,material_type='NONE',set_up_rigging=True,
            interpolate_weights=True,import_subrig=False,import_weights=False)
        bpy.context.view_layer.update()
        if key=='bottom' and cfg.get('bottom_subdiv'):
            m=g.modifiers.new('Fabric surface refinement','SUBSURF')
            m.levels=m.render_levels=int(cfg['bottom_subdiv'])
        bpy.context.view_layer.update()
        picked=bake_obj(g,name)
        if key=='shoes':
            # MPFB's legacy shoe has a shallow pointed toe and a low shaft.
            # Apply a localized footwear fit; keep the sole and heel shape.
            m=picked.matrix_world
            inv=m.inverted()
            def ramp(t):
                t=max(0,min(1,t)); return t*t*(3-2*t)
            for v in picked.data.vertices:
                u=m@v.co
                toe=ramp((-u.y-.105)/.073)
                upper=ramp((u.z+.003)/.027)
                collar=ramp((u.z-.076)/.055)
                center=.073 if u.x>0 else -.073
                u.x=center+(u.x-center)*(1+.22*toe+.31*ramp((.095-u.z)/.059))
                u.y-=float(cfg.get('toe_extension_m',0))*toe
                u.z+=float(cfg.get('toe_box_height_m',0))*toe*upper+float(cfg.get('cuff_extension_m',0))*collar
                v.co=inv@u

        if key=='top' and 'top_hem_m' in cfg:
            height=float(cfg['top_hem_m'])
            bm=bmesh.new(); bm.from_mesh(picked.data)
            local=picked.matrix_world.inverted() @ Vector((0,0,height))
            axis=picked.matrix_world.to_3x3().transposed() @ Vector((0,0,1))
            bmesh.ops.bisect_plane(bm,geom=[*bm.verts,*bm.edges,*bm.faces],dist=1e-6,
                                 plane_co=local,plane_no=axis,clear_inner=True)
            bm.to_mesh(picked.data); bm.free(); picked.data.update()
            # Add room over the trousers at the deliberately overlapping waistband.
            for v in picked.data.vertices:
                m=picked.matrix_world
                w=m@v.co
                k=max(0.,min(1.,(height+.105-w.z)/.105))
                w.x*=1+.075*k
                w.y=-.02+(w.y+.02)*(1+.11*k)
                v.co=m.inverted()@w

        texname=next(l.strip().split(None,1)[1] for l in next(mhclo.parent.glob('*.mhmat')).read_text().splitlines() if l.startswith('diffuseTexture'))
        base_tex(picked,mhclo.parent/texname,{'top':'Rust Linen','bottom':'Slate Wool','shoes':'Brown Leather'}[key],col)
        fits.append(picked)
    check(fits); export(fits,dst)
elif mode in ('dress','dress_generated','poses'):
    bpy.ops.import_scene.gltf(filepath=src)
    rigs=[o for o in bpy.context.scene.objects if o.type=='ARMATURE']
    if len(rigs)==1:support_chest(rigs[0])
    if mode in ('dress','dress_generated'):
        original=mesh_objects()
        arms=[o for o in bpy.context.scene.objects if o.type=='ARMATURE']
        if len(arms)!=1 or len(arms[0].data.bones)<20: raise RuntimeError('Input must be a rigged character')
        arm=arms[0]
        body=min(original,key=lambda o:min((o.matrix_world@v.co).z for v in o.data.vertices))
        if not body.vertex_groups: raise RuntimeError('No weighted body for wardrobe')
        coords,faces,bvh=tree(body); names={g.index:g.name for g in body.vertex_groups}
        tailors=set()
        if mode=='dress_generated':
            from mathutils import Matrix
            cloud=np.array([tuple(v) for v in coords],dtype=float)
            lo=cloud.min(axis=0);hi=cloud.max(axis=0)
            ht=float(hi[2]-lo[2]);mid=float((hi[0]+lo[0])*.5)
            if not .6<ht<2.2:raise RuntimeError('Expected the verified MPFB rest frame in metres')
            def joint(name):
                b=arm.data.bones.get('mixamorig:'+name)
                if b is None:raise RuntimeError('Missing wardrobe fit landmark '+name)
                return arm.matrix_world@b.head_local
            hips=joint('Hips');neck=joint('Neck')
            lhand=joint('LeftHand');rhand=joint('RightHand')
            ankle={side:joint(side+'Foot') for side in ('Right','Left')}
            center=(hi+lo)*.5
            def pick(zmin,zmax,xcap=None):
                select=(cloud[:,2]>=zmin)&(cloud[:,2]<=zmax)
                if xcap is not None: select &= abs(cloud[:,0]-mid)<xcap
                a=cloud[select]
                if len(a)<12:raise RuntimeError('Not enough body landmarks for garment fit')
                return a
            def import_generated(k,new_name):
                before=set(bpy.context.scene.objects)
                bpy.ops.import_scene.gltf(filepath=cfg['_generated_inputs'][k])
                objects=[o for o in bpy.context.scene.objects if o not in before and o.type=='MESH']
                if not objects or any(o.data.uv_layers.active is None for o in objects):raise RuntimeError('Expected painted UV mesh: '+k)
                for o in objects:
                    if not any(mat and mat.node_tree and any(n.type=='TEX_IMAGE' and n.image for n in mat.node_tree.nodes)
                               for mat in o.data.materials):
                        raise RuntimeError('Expected image-painted garment, not an untextured proxy: '+k)
                bpy.ops.object.select_all(action='DESELECT')
                for o in objects:o.select_set(True)
                bpy.context.view_layer.objects.active=objects[0]
                if len(objects)>1:bpy.ops.object.join()
                obj=objects[0];obj.name=new_name
                obj.data.transform(obj.matrix_world);obj.parent=None;obj.matrix_world=Matrix.Identity(4)
                return obj
            def fit_box(obj, target_lo, target_hi, mirror=False):
                data=np.array([tuple(v.co) for v in obj.data.vertices],dtype=float)
                mn=data.min(axis=0);mx=data.max(axis=0)
                if not np.all(mx-mn>1e-5):raise RuntimeError('Degenerate three-dimensional garment: '+obj.name)
                a=(data-mn)/(mx-mn)
                if mirror:a[:,0]=1-a[:,0]
                target_lo=np.asarray(target_lo,float);target_hi=np.asarray(target_hi,float)
                xyz=target_lo+a*(target_hi-target_lo)
                if not np.isfinite(xyz).all() or not np.all(target_hi>target_lo):raise RuntimeError('Invalid garment fit target: '+obj.name)
                obj.data.vertices.foreach_set('co',xyz.ravel())
                if mirror: obj.data.flip_normals()
                obj.data.update()
                print('Wardrobe generated '+obj.name+' fitted bounds: '+str((np.round(target_lo,4).tolist(),np.round(target_hi,4).tolist())),flush=True)
            torso=pick(float(hips.z-.02*ht),float(neck.z-.025*ht),.17*ht)
            arms_x=sorted((float(lhand.x),float(rhand.x)))
            y0,y1=np.quantile(torso[:,1],[.01,.99])
            top=import_generated('top','Cloth Top')
            top_bottom=float(hips.z-cfg.get('tunic_drop',.105)*ht)
            fit_box(top,(arms_x[0]-.012*ht,y0-.025*ht,top_bottom),
                        (arms_x[1]+.012*ht,y1+.024*ht,float(neck.z+.034*ht)))
            pelvis=pick(float(hips.z-.08*ht),float(hips.z+.038*ht),.23*ht)
            pl,ph=np.quantile(pelvis,[.015,.985],axis=0)
            trou=import_generated('trousers','Cloth Trousers')
            fit_box(trou,(pl[0]-.018*ht,pl[1]-.021*ht,min(q.z for q in ankle.values())+.025*ht),
                         (ph[0]+.018*ht,ph[1]+.018*ht,float(hips.z+.052*ht)))
            right=import_generated('boot','Leather Shoes R')
            left=right.copy();left.data=right.data.copy();left.name='Leather Shoes L';bpy.context.collection.objects.link(left)
            for side,obj in [('Right',right),('Left',left)]:
                sign=1 if ankle[side].x>mid else -1
                xyz=cloud[((cloud[:,0]-mid)*sign>0)&(cloud[:,2]<ankle[side].z+.006*ht)]
                if len(xyz)<15:raise RuntimeError('Could not isolate the intended foot: '+side)
                a,b=np.quantile(xyz,[.005,.995],axis=0)
                fit_box(obj,(a[0]-.010*ht,a[1]-.009*ht,lo[2]-.013*ht),
                            (b[0]+.010*ht,b[1]+.010*ht,ankle[side].z+.089*ht),mirror=(side=='Left'))
            if cfg.get('section_fit',False):
                def smooth(t):
                    a=max(0.,min(1.,float(t)));return a*a*(3.-2.*a)
                def slice_center(data,axis,k,width,axes,fallback):
                    rows=data[abs(data[:,axis]-k)<width]
                    if len(rows)<4:return fallback
                    mn,mx=np.quantile(rows[:,axes],[.025,.975],axis=0)
                    return (mn+mx)*.5
                def outer_radius(field,p,center,axes,leg_sign=0):
                    q=Vector(center);delta=Vector((0.,0.,0.))
                    for a in axes:delta[a]=p[a]-q[a]
                    radius=delta.length
                    if radius<1e-7:return None
                    direction=delta/radius
                    limits=[]
                    reach=.60
                    if leg_sign and direction.x*leg_sign<-.0001:
                        reach=min(reach,max(.002,((q.x-mid)*leg_sign-.004)/abs(direction.x)))
                    for surf in field:
                        hit,n,index,dist=surf.ray_cast(q+reach*direction,-direction,reach)
                        if hit is not None:limits.append((hit-q).dot(direction))
                    return (radius,max(limits),direction) if limits else None
                # Tuck the final section of each trouser leg toward the actual
                # corresponding calf instead of the global pants bounding box.
                pc=np.array([tuple(v.co) for v in trou.data.vertices])
                for sign,side in ((-1,'Right'),(1,'Left')):
                    leg=cloud[(cloud[:,0]-mid)*sign>0]
                    q=pc[(pc[:,0]-mid)*sign>0]
                    collar=ankle[side].z+.089*ht
                    for v in trou.data.vertices:
                        p=v.co.copy()
                        if (p.x-mid)*sign<=0 or p.z>collar+.080:continue
                        f=smooth((collar+.080-p.z)/.070)
                        target=slice_center(leg,2,p.z,.025,[0,1],np.array([ankle[side].x,ankle[side].y]))
                        origin=slice_center(q,2,p.z,.025,[0,1],target)
                        xy=(1.-f)*np.array([p.x,p.y])+f*(target+float(cfg.get('cuff_fit_scale',.66))*(np.array([p.x,p.y])-origin))
                        p.x,p.y=map(float,xy)
                        probe=outer_radius((bvh,),p,(float(target[0]),float(target[1]),p.z),(0,1),sign)
                        if probe:
                            radius,bound,direction=probe
                            p+=direction*min(.025,max(0.,bound+.004-radius))*f
                        p.x=mid+sign*max(.008,(p.x-mid)*sign)
                        v.co=p
                trou.data.update()
                _,_,trou_bvh=tree(trou)
                if cfg.get('sleeve_sections',False):
                    tc=np.array([tuple(v.co) for v in top.data.vertices],dtype=float)
                    piv=np.linspace(-.625,.625,35)+mid
                    start=float(neck.z)-.11*ht
                    arm_clear=float(cfg.get('sleeve_section_clearance_m',.010))
                    field=[]
                    for x in piv:
                        ca=cloud[(abs(cloud[:,0]-x)<.038)&(cloud[:,2]>start),1:]
                        cb=tc[(abs(tc[:,0]-x)<.038)&(tc[:,2]>start-.045),1:]
                        if len(ca)<8 or len(cb)<8:
                            field.append([0.,0.,0.,0.]);continue
                        al,ah=np.quantile(ca,[.01,.99],axis=0)
                        bl,bh=np.quantile(cb,[.01,.99],axis=0)
                        # Shift back/up enough to cover the actual limb. Keep
                        # the original sleeves' fullness rather than shrinking.
                        c=(al+ah)*.5-(bl+bh)*.5
                        pad=np.maximum(0.,(ah-al+2*arm_clear)-(bh-bl))*.5
                        field.append([*np.clip(c,-.07,.07),*np.minimum(pad,.025)])
                    field=np.asarray(field)
                    for v in top.data.vertices:
                        p=v.co.copy()
                        w=smooth((abs(p.x-mid)-float(cfg.get('sleeve_inner_m',.085)))/.14)*smooth((p.z-start+.035)/.065)
                        if not w:continue
                        dy,dz,ay,az=(float(np.interp(p.x,piv,field[:,i])) for i in range(4))
                        near=tc[(abs(tc[:,0]-p.x)<.045)&(tc[:,2]>start-.045),1:]
                        if len(near)<8:continue
                        cent=np.median(near,axis=0)
                        p.y+=w*(dy+ay*max(-1.,min(1.,(p.y-cent[0])/.030)))
                        p.z+=w*(dz+az*max(-1.,min(1.,(p.z-cent[1])/.027)))
                        v.co=p
                    top.data.update()
                for v in top.data.vertices:
                    p=v.co.copy();off=abs(p.x-mid)
                    sleeve=smooth((off-.15*ht)/(.065*ht))
                    section=slice_center(cloud,0,p.x,.030,[1,2],np.array([p.y,p.z]))
                    q=(p.x,float(section[0]),float(section[1]))
                    sleeve_probe=outer_radius((bvh,),p,q,(1,2)) if sleeve else None
                    if sleeve_probe:
                        radius,bound,direction=sleeve_probe
                        p+=direction*min(.10,max(0.,bound+float(cfg.get('arm_clearance_m',.013))-radius))*sleeve
                    body_mid=slice_center(torso,2,p.z,.040,[0,1],np.array([mid,(y0+y1)*.5]))
                    q=(float(body_mid[0]),float(body_mid[1]),p.z)
                    layers=(bvh,trou_bvh) if p.z<float(hips.z+.065*ht) else (bvh,)
                    body_probe=outer_radius(layers,p,q,(0,1)) if sleeve<1. else None
                    if body_probe:
                        radius,bound,direction=body_probe
                        p+=direction*min(.10,max(0.,bound+float(cfg.get('layer_clearance_m',.014))-radius))*(1.-sleeve)
                    v.co=p
                if cfg.get('rear_shoulder_clearance',False):
                    tc=np.array([tuple(v.co) for v in top.data.vertices],dtype=float)
                    neck_y=float(neck.y); shoulder_height=float(neck.z)
                    for v in top.data.vertices:
                        p=v.co.copy(); off=abs(p.x-mid)
                        if p.z<shoulder_height-.145 or off>.31:continue
                        rows=tc[(abs(tc[:,0]-p.x)<.028)&(abs(tc[:,2]-p.z)<.036)]
                        if len(rows)<6:continue
                        dc=float(np.quantile(rows[:,1],.48))
                        trailing=smooth((p.y-dc+.014)/.040)
                        band=smooth((p.z-shoulder_height+.145)/.065)*(1.-smooth((off-.22)/.080))
                        if band>0 and trailing>0:
                            hit,n,i,d=bvh.ray_cast(Vector((p.x,.65,p.z)),Vector((0,-1,0)),1.25)
                            if hit is not None:
                                p.y+=band*trailing*min(.095,max(0.,hit.y+.016-p.y))
                        # Soften vertical spikes at the blend to the sleeve,
                        # but don't lower the original center collar.
                        if .145<off<.345:
                            scan=cloud[(abs(cloud[:,0]-p.x)<.030)&(cloud[:,2]>shoulder_height-.135)]
                            if len(scan):
                                ceiling=float(np.quantile(scan[:,2],.99))+.025
                                w=smooth((off-.145)/.04)*(1.-smooth((off-.29)/.055))
                                p.z-=w*max(0.,p.z-ceiling)
                        v.co=p
                top.data.update()
                _,_,trou_bvh=tree(trou)
                for side,obj in [('Right',right),('Left',left)]:
                    sign=1 if ankle[side].x>mid else -1
                    leg=cloud[(cloud[:,0]-mid)*sign>0]
                    for v in obj.data.vertices:
                        p=v.co.copy()
                        amt=smooth((p.z-ankle[side].z+.005)/.075)
                        if not amt:continue
                        q=slice_center(leg,2,p.z,.025,[0,1],np.array([ankle[side].x,ankle[side].y]))
                        probe=outer_radius((bvh,trou_bvh),p,(float(q[0]),float(q[1]),p.z),(0,1),sign)
                        if probe:
                            radius,bound,direction=probe
                            p+=direction*min(.022,max(0.,bound+.006-radius))*amt
                            p.x=mid+sign*max(.010,(p.x-mid)*sign)
                            v.co=p
                    obj.data.update()
                if cfg.get('mpfb_collision_clearance',False):
                    # Correct entire garment sections against the actual rest-body silhouette.
                    # Rays approach from outside and do not depend on the import's face winding.
                    pants_cuff={}
                    for side,sign in [('Right',-1),('Left',1)]:
                        limb=cloud[(cloud[:,0]-mid)*sign>0]
                        foot=ankle[side]
                        collar=foot.z+.089*ht
                        garment=right if sign<0 else left
                        bc=np.array([tuple(v.co) for v in garment.data.vertices])
                        boot_top=bc.max(axis=0)[2]
                        pants_cuff[sign]=(limb,foot,collar,boot_top)
                    _,_,top_bvh=tree(top)
                    for v in trou.data.vertices:
                        p=v.co.copy()
                        sign=1 if p.x>mid else -1
                        limb,foot,collar,boot_top=pants_cuff[sign]
                        anchor=(float(foot.x),float(foot.y))
                        cen=slice_center(limb,2,p.z,.027,[0,1],np.array(anchor))
                        # The hem ends inside the boot rather than cutting through its shaft.
                        tuck=smooth((boot_top+.040-p.z)/.061)
                        if tuck and p.z>foot.z-.010:
                            p.x=float(cen[0]+(p.x-cen[0])*(1.-.20*tuck))
                            p.y=float(cen[1]+(p.y-cen[1])*(1.-.20*tuck))
                        high=smooth((p.z-(hips.z-.085*ht))/.075)
                        center2=cen*(1.-high)+high*np.array([mid,(y0+y1)*.5])
                        hit=outer_radius((bvh,),p,(float(center2[0]),float(center2[1]),p.z),(0,1),sign if high<.5 else 0)
                        if hit:
                            radius,bound,d=hit
                            p+=d*min(.12,max(0.,bound+.020-.012*tuck-radius))
                        v.co=p
                    trou.data.update()
                    _,_,trou_bvh=tree(trou)
                    for v in top.data.vertices:
                        p=v.co.copy()
                        off=abs(p.x-mid)
                        shoulder=smooth((p.z-(neck.z-.180))/.075)*(1.-smooth((off-.39)/.13))
                        # Projection on rear shoulder eliminates through-cloth
                        # cutouts while retaining the existing open neckline.
                        if shoulder>0 and off>.085 and p.y>(y0+y1)*.5:
                            hit,n,i,d=bvh.ray_cast(Vector((p.x,.65,p.z)),Vector((0,-1,0)),1.25)
                            if hit is not None:
                                p.y+=shoulder*min(.13,max(0.,hit.y+.028-p.y))
                        if p.z<float(hips.z+.050*ht):
                            tm=slice_center(torso,2,p.z,.045,[0,1],np.array([mid,(y0+y1)*.5]))
                            hit=outer_radius((trou_bvh,),p,(float(tm[0]),float(tm[1]),p.z),(0,1))
                            if hit:
                                radius,bound,d=hit
                                p+=d*min(.10,max(0.,bound+.025-radius))
                        v.co=p
                    top.data.update()
                    for sign,obj in [(-1,right),(1,left)]:
                        limb,foot,collar,boot_top=pants_cuff[sign]
                        for v in obj.data.vertices:
                            p=v.co.copy()
                            if p.z<foot.z-.025:continue  # preserve hard sole
                            cen=slice_center(limb,2,p.z,.025,[0,1],np.array([foot.x,foot.y]))
                            fields=(bvh,trou_bvh) if p.z>foot.z+.014 else (bvh,)
                            hit=outer_radius(fields,p,(float(cen[0]),float(cen[1]),p.z),(0,1),sign)
                            if hit:
                                radius,bound,d=hit
                                p+=d*min(.054,max(0.,bound+.014-radius))
                                v.co=p
                        obj.data.update()
                    if cfg.get('mpfb_collar_shape',False):
                        def depth(surf,p,sgn):
                            hit,_,_,_=surf.ray_cast(Vector((p.x,sgn*.7,p.z)),Vector((0,-sgn,0)),1.4)
                            return hit.y if hit is not None else None
                        def depth_ease(p,surf,margin,blend=1.):
                            for direction in (-1,1):
                                back=depth(surf,p,1);front=depth(surf,p,-1)
                                if back is None or front is None:break
                                center=.5*(back+front)
                                if (p.y-center)*direction<=0:continue
                                target=back if direction==1 else front
                                p.y+=direction*blend*min(.13,max(0.,direction*(target-p.y)+margin))
                        for v in trou.data.vertices:
                            p=v.co.copy()
                            baseline=min(q.z for q in ankle.values())+.121*ht
                            clearance=.009+.023*smooth((p.z-baseline)/.10)
                            depth_ease(p,bvh,clearance)
                            v.co=p
                        trou.data.update()
                        _,_,trou_bvh=tree(trou)
                        for v in top.data.vertices:
                            p=v.co.copy();x=abs(p.x-mid)
                            if x<.25 and p.z>neck.z-.185 and p.y>-.006:
                                # Lift the back of the existing scoop toward the shoulders,
                                # yet leave a shallow natural neck opening in the middle.
                                w=(1.-smooth((x-.157)/.095))*smooth((p.z-neck.z+.190)/.08)*smooth((p.y+.008)/.060)
                                lift=.049+.049*smooth((x-.045)/.09)
                                p.z+=w*min(lift,max(0.,float(neck.z)+.021-p.z))
                            if p.z>neck.z-.170:
                                w=smooth((p.z-neck.z+.170)/.055)*(1.-smooth((x-.45)/.125))
                                depth_ease(p,bvh,.034,w)
                            if p.z<hips.z+.036*ht:
                                width=smooth((p.z-top_bottom)/.055)
                                depth_ease(p,trou_bvh,.032,.70+.30*width)
                            v.co=p
                        top.data.update()
                        print('Wardrobe: corrected rear scoop and widened front/back clearance on actual garment geometry',flush=True)
                    if cfg.get('mpfb_micro_coverage',False) and not cfg.get('tailored_shell',False):
                        # Target only small, fully enclosed geometric leaks; major neck/hem
                        # or cuff openings are purposely left alone. Keep original cloth
                        # and inherit adjacent material, UV projection and later rig weights.
                        def leak_cover(obj,box):
                            ocoords,ofaces,obvh=tree(obj)
                            x0,x1,z0,z1=box; pitch=.003
                            xs=np.arange(x0,x1,pitch);zs=np.arange(z0,z1,pitch)
                            bm=bmesh.new();bm.from_mesh(obj.data)
                            buv=bm.loops.layers.uv.active
                            obj.data.calc_loop_triangles()
                            lu=obj.data.uv_layers.active.data
                            tri_uv=[tuple(lu[i].uv.copy() for i in t.loops) for t in obj.data.loop_triangles]
                            def hit(t,x,z,d):
                                return t.ray_cast(Vector((x,d*.7,z)),Vector((0,-d,0)),1.4)
                            def uv(hit_pt, idx):
                                aa,bb,cc=ofaces[idx]
                                w=barycentric_transform(hit_pt,ocoords[aa],ocoords[bb],ocoords[cc],
                                    Vector((1,0,0)),Vector((0,1,0)),Vector((0,0,1)))
                                u=tri_uv[idx];return u[0]*w.x+u[1]*w.y+u[2]*w.z
                            n=0
                            for d in (-1,1):
                                visible=set(); ok={}
                                for i,x in enumerate(xs):
                                    for j,z in enumerate(zs):
                                        h,_,k,dy=hit(obvh,x,z,d)
                                        bh,_,_,by=hit(bvh,x,z,d)
                                        if h is not None and (bh is None or dy+.001<by):ok[i,j]=(h,k)
                                        elif bh is not None:visible.add((i,j))
                                while visible:
                                    q=visible.pop();group=[q]; work=[q]
                                    while work:
                                        i,j=work.pop()
                                        for y,x in ((i+1,j),(i-1,j),(i,j+1),(i,j-1)):
                                            if (y,x) in visible:visible.remove((y,x));group.append((y,x));work.append((y,x))
                                    if len(group)>160:continue
                                    il,jl=np.min(group,axis=0);ih,jh=np.max(group,axis=0)
                                    if il<2 or jl<2 or ih>=len(xs)-2 or jh>=len(zs)-2 or max(ih-il,jh-jl)>12:continue
                                    ring={(i,j) for i in range(il-2,ih+3) for j in range(jl-2,jh+3) if i in (il-2,ih+2) or j in (jl-2,jh+2)}
                                    if len(ring&ok.keys())<.87*len(ring):continue
                                    center=np.array([float(xs[il]+xs[ih])*.5,float(zs[jl]+zs[jh])*.5])
                                    rx=max(.006,((ih-il)+2.6)*pitch*.67);rz=max(.006,((jh-jl)+2.6)*pitch*.67)
                                    nearest=min(ring&ok.keys(),key=lambda c:(xs[c[0]]-center[0])**2+(zs[c[1]]-center[1])**2)
                                    hp,ki=ok[nearest]
                                    baseuv=uv(hp,ki)
                                    miny=max((ok[c][0].y*d for c in ring if c in ok),default=0)-.015
                                    def point(x,z):
                                        x=float(x);z=float(z);h,_,k,dy=hit(obvh,x,z,d);bh,_,_,by=hit(bvh,x,z,d)
                                        ideal=(bh.y*d+.014) if bh is not None else miny
                                        if h is not None and (bh is None or dy<by-.002):
                                            y=max(ideal,h.y*d-.0025)
                                        else:y=max(miny,ideal)
                                        return bm.verts.new((x,y*d,z))
                                    middle=point(*center)
                                    outer=[point(center[0]+rx*math.cos(i*math.pi/6),center[1]+rz*math.sin(i*math.pi/6)) for i in range(12)]
                                    for i in range(12):
                                        verts=[middle,outer[i],outer[(i+1)%12]]
                                        if d>0:verts.reverse()
                                        f=bm.faces.new(verts);f.material_index=0;f.smooth=True
                                        for loop in f.loops:
                                            v=loop.vert.co
                                            loop[buv].uv=baseuv+Vector(((v.x-center[0])*.20,(v.z-center[1])*.20))
                                    n+=1
                            if n:bm.to_mesh(obj.data);obj.data.update()
                            bm.free()
                            print(f'Wardrobe bounded coverage on {obj.name}: {n} small closed defects',flush=True)
                        leak_cover(top,(mid-.31,mid+.31,float(neck.z)-.135,float(neck.z)+.040))
                        leak_cover(trou,(mid-.235,mid+.235,min(q.z for q in ankle.values())+.108*ht,float(hips.z)+.042*ht))
                    print('Wardrobe: MPFB section clearances applied to shoulders, trousers, hem and cuffs',flush=True)
                print('Wardrobe: applied per-section sleeve, layer and cuff clearances',flush=True)
            if cfg.get('mpfb_articulated_hem',False):
                # Shape a small front rise on the fitted tunic, giving the
                # thighs usable bend clearance without making the whole
                # garment shorter or inflating the shoulder outline.
                for v in top.data.vertices:
                    p=v.co.copy(); x=abs(p.x-mid)
                    below=smooth((float(hips.z)-.014-p.z)/.177)
                    front=1.-smooth((p.y+.107)/.126)
                    radial=1.-.35*smooth((x-.11)/.11)
                    p.z+=below*(.023+.052*front)*radial
                    if p.z>neck.z-.102 and .13<x<.31 and p.y>-.005:
                        # Measured rear shoulder clearance without extra
                        # volume on the neck's opening or on the upper sleeve.
                        edge=smooth((x-.13)/.043)*(1.-smooth((x-.24)/.070))
                        kernel=smooth((p.z-(neck.z-.102))/.045)
                        p.y+=.013*edge*kernel*smooth((p.y+.005)/.027)
                    v.co=p
                top.data.update()
                print('Wardrobe: offset front hem and isolated rear shoulder for motion',flush=True)

            if cfg.get('tailored_shell',False):
                # Use the current painted garments as palette donors.  Topology
                # follows the fitted MPFB surface, not the noisy generated shells.
                # Cuts are made in scalar fields so neck, cuffs and hem have
                # continuous intentional rims; the body itself is never modified.
                squat_extra=float(cfg.get('tailored_joint_ease_m',.003))
                def cloth_material(source, pants):
                    color_nodes=[]
                    for mat in source.data.materials:
                        if not mat or not mat.node_tree:continue
                        pp=next((n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED'),None)
                        if pp and pp.inputs['Base Color'].is_linked:
                            nn=pp.inputs['Base Color'].links[0].from_node
                            if nn.type=='TEX_IMAGE' and nn.image:color_nodes.append(nn.image)
                    fallback=[.14,.035,.016] if not pants else [.026,.040,.050]
                    palette=np.asarray(fallback,dtype=float)
                    if color_nodes:
                        im=color_nodes[0]
                        px=np.empty(len(im.pixels),np.float32);im.pixels.foreach_get(px)
                        rgb=px.reshape(-1,4)[::9,:3]
                        if pants:
                            sel=(rgb[:,2]>.025)&(rgb[:,2]<.40)&(rgb[:,1]>rgb[:,0]*1.08)&(rgb[:,2]>rgb[:,0]*1.10)&(rgb[:,0]>.015)
                        else:
                            sel=(rgb[:,0]>.12)&(rgb[:,0]<.72)&(rgb[:,0]>rgb[:,1]*1.48)&(rgb[:,1]>rgb[:,2]*1.05)
                        if np.count_nonzero(sel)>300:
                            palette=np.median(rgb[sel],axis=0).astype(float)
                            # Packed image pixel values from Blender's glTF importer are encoded.
                            if im.colorspace_settings.name.lower() in ('srgb','s-rgb'):
                                palette=np.where(palette<=.04045,palette/12.92,((palette+.055)/1.055)**2.4)
                    palette=np.maximum(palette,np.asarray(fallback)*.64)
                    m=bpy.data.materials.new('Slate wool | fitted' if pants else 'Rust linen | fitted')
                    m.diffuse_color=(1.,1.,1.,1.);m.use_nodes=True
                    p=m.node_tree.nodes.get('Principled BSDF')
                    p.inputs['Base Color'].default_value=(1.,1.,1.,1.)
                    p.inputs['Roughness'].default_value=.92
                    # Use a low contrast repeating weave and the source palette,
                    # not the original captured wrinkles or repair shadows.
                    n=256;xx,yy=np.meshgrid(np.arange(n),np.arange(n))
                    parity=(-1.)**((xx//4+yy//4)%2)
                    warp=np.cos(xx*math.pi/2)*np.sin(yy*math.pi/4)
                    weft=np.cos(yy*math.pi/2)*np.sin(xx*math.pi/4)
                    grain=np.random.default_rng(101+int(pants)).normal(0,.010,(n,n))
                    f=1.+.026*parity+.042*(warp+weft)+grain+.011*np.sin(xx*math.pi/16.+yy*math.pi/32.)
                    rgba=np.ones((n,n,4),np.float32)
                    c=np.clip(palette[None,None,:]*f[:,:,None],0,1)
                    rgba[:,:,:3]=np.where(c<=.0031308,12.92*c,1.055*c**(1./2.4)-.055)
                    weave=bpy.data.images.new(m.name+' base color',width=n,height=n,alpha=False)
                    weave.pixels.foreach_set(rgba.ravel());weave.update()
                    weave.filepath_raw=str(Path(dst).parent/('dress_wool.png' if pants else 'dress_linen.png'))
                    weave.file_format='PNG';weave.save();weave.pack()
                    tex=m.node_tree.nodes.new('ShaderNodeTexImage');tex.image=weave;tex.extension='REPEAT'
                    tint=m.node_tree.nodes.new('ShaderNodeVertexColor');tint.layer_name='Fabric Tone'
                    multiply=m.node_tree.nodes.new('ShaderNodeMix');multiply.data_type='RGBA';multiply.blend_type='MULTIPLY';multiply.inputs[0].default_value=1.
                    m.node_tree.links.new(tex.outputs['Color'],multiply.inputs[6])
                    m.node_tree.links.new(tint.outputs['Color'],multiply.inputs[7])
                    m.node_tree.links.new(multiply.outputs[2],p.inputs['Base Color'])
                    return m,palette
                waist=float(hips.z)+.087
                boot_rim=min(max((obj.matrix_world@v.co).z for v in obj.data.vertices) for obj in (right,left))
                # Match the actual boot shaft on both the modular and intact
                # bodies. Preserve overlap through boot and ankle motion.
                cuff=min(max(q.z for q in ankle.values())+.115,boot_rim-.035)
                sleeve=min(abs(lhand.x-mid),abs(rhand.x-mid))-.037
                hem=float(hips.z)-float(cfg.get('tailored_hem_drop_m',.041))
                def neckline(p):
                    x=abs(p.x-mid)
                    return float(neck.z)-.010-.037*(1-smooth((p.y-neck.y+.080)/.131)) + min(.33,13.5*x*x)
                def hemline(p):
                    return hem+.024*(1-smooth((p.y+.14)/.22))+.007*smooth((abs(p.x-mid)-.12)/.075)
                def make_shell(source,pants):
                    source_label=source.name
                    mat,palette=cloth_material(source,pants)
                    bm=bmesh.new();bm.from_mesh(body.data)
                    bmesh.ops.transform(bm,matrix=body.matrix_world,verts=list(bm.verts))
                    body_weight_idx=bm.verts.layers.deform.active
                    bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=.00005)
                    def cut(axis, level, less):
                        normal=Vector((0,0,0));normal[axis]=(-1 if less else 1)
                        base=Vector((0,0,0));base[axis]=level
                        bmesh.ops.bisect_plane(bm,geom=[*bm.verts,*bm.edges,*bm.faces],dist=.000001,
                            plane_co=base,plane_no=normal,clear_inner=True)
                    def curved(fn,less):
                        for v in bm.verts:v.co.z-=fn(v.co)
                        cut(2,0,less)
                        for v in bm.verts:v.co.z+=fn(v.co)
                    if pants:
                        cut(2,cuff,False);cut(2,waist,True)
                    else:
                        curved(hemline,False);curved(neckline,True)
                        cut(0,mid-sleeve,False);cut(0,mid+sleeve,True)
                    # The usable coat/pants must be one connected cloth shell.
                    pool=set(bm.verts);comps=[]
                    while pool:
                        queue=[pool.pop()]; comp=[]
                        while queue:
                            v=queue.pop();comp.append(v)
                            for e in v.link_edges:
                                q=e.other_vert(v)
                                if q in pool:pool.remove(q);queue.append(q)
                        comps.append(comp)
                    if not comps:raise RuntimeError('Tailored wardrobe had no body surface')
                    keep=set(max(comps,key=len))
                    bmesh.ops.delete(bm,geom=[v for v in bm.verts if v not in keep],context='VERTS')
                    bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
                    bm.normal_update()
                    # Compare vertex outward direction to the unchanged body;
                    # open shells do not have a volume from which to infer winding.
                    tests=[]
                    for f in list(bm.faces)[::11]:
                        p=f.calc_center_median()
                        h,n,_,_=bvh.find_nearest(p)
                        if n is not None:tests.append(f.normal.dot(n))
                    if tests and np.median(tests)<0:
                        bmesh.ops.reverse_faces(bm,faces=list(bm.faces));bm.normal_update()
                    vlist=list(bm.verts)
                    base={v:v.co.copy() for v in vlist}
                    border={v for v in vlist if v.is_boundary}
                    heights={v:base[v].z for v in vlist}
                    # Body-conforming offsets preserve room at articulation
                    # and guarantee the tunic overlaps but does not hit the waist.
                    for v in vlist:
                        p=base[v];off=abs(p.x-mid);n=v.normal.copy()
                        if pants:
                            ease=.009+.003*smooth((p.z-hips.z+.10)/.18)
                            ease+=squat_extra*(1-smooth(abs(p.z-(ankle['Left'].z+.43))/.115))
                            ease+=.004*(1-smooth(abs(p.z-(hips.z-.105))/.12))
                            ease-=.002*(1-smooth((p.z-cuff)/.060))
                        else:
                            ease=.013+.007*(1-smooth((p.z-waist+.016)/.086))
                            ease+=squat_extra*(1-smooth(abs(off-.25)/.13))*smooth((p.z-neck.z+.185)/.12)
                            ease+=.0045*(1-smooth(abs(p.z-(neck.z-.135))/.147))*(1-smooth(off/.32))
                            ease+=.005*(1-smooth(abs(off-.24)/.16))*(1-smooth(abs(p.z-(neck.z-.095))/.108))
                        v.co=p+n*ease
                    # Mild tangential relaxation preserves spacing and sleeve length,
                    # with no normal shrink or smoothing across a neckline edge.
                    for _ in range(3):
                        bm.normal_update()
                        upd={}
                        for v in vlist:
                            nb=[e.other_vert(v).co for e in v.link_edges]
                            if len(nb)<2 or v in border:continue
                            p=v.co.copy()
                            d=sum(nb,Vector((0,0,0)))/len(nb)-p
                            d-=v.normal*d.dot(v.normal)
                            if d.length>.005:d*=.005/d.length
                            upd[v]=p+d*.32
                        for v,p in upd.items():v.co=p
                    # Quantify remaining boundaries: exactly neck, waist/hem,
                    # and the two sleeve/leg rims. Unexpected loops fail.
                    es=set(e for e in bm.edges if e.is_boundary); rims=[]
                    while es:
                        e=es.pop();work=[e]; vv=set()
                        while work:
                            edge=work.pop();vv.update(edge.verts)
                            for v in edge.verts:
                                for a in v.link_edges:
                                    if a in es:es.remove(a);work.append(a)
                        rims.append(vv)
                    wanted=3 if pants else 4
                    if len(rims)!=wanted or any(sum(e.is_boundary for e in v.link_edges)!=2 for g in rims for v in g):
                        raise RuntimeError(f'{source_label}: expected {wanted} intact cut rims, got {[len(r) for r in rims]}')
                    if any(len(e.link_faces)>2 for e in bm.edges):
                        raise RuntimeError(f'{source_label}: non-manifold cloth')
                    layer=bm.loops.layers.color.new('Fabric Tone')
                    uv=bm.loops.layers.uv.active
                    for f in bm.faces:
                        f.material_index=0;f.smooth=True
                        for l in f.loops:
                            p=base[l.vert]; off=abs(p.x-mid)
                            if uv:
                                # Repeat the color texture along the two cloth
                                # tangent axes closest to each triangle's plane.
                                a=abs(f.normal.x);b=abs(f.normal.y);c=abs(f.normal.z)
                                if a>=b and a>=c:u,w=p.y,p.z
                                elif b>=c:u,w=p.x,p.z
                                else:u,w=p.x,p.y
                                l[uv].uv=(u/.27,w/.27)
                            if pants:
                                rim=min(abs(p.z-waist),abs(p.z-cuff))
                                pressure=.08*(1-smooth(rim/.028))
                                accent=0.003*math.sin(p.x*573)*math.cos(p.z*379)
                            else:
                                rim=min(abs(p.z-neckline(p)),abs(p.z-hemline(p)),abs(off-sleeve))
                                pressure=.22*(1-smooth((rim-.003)/.019))
                                accent=.008*math.sin(p.x*339+p.y*197)*math.cos(p.z*369)
                            shade=(1-.14*pressure)+accent
                            if not pants: shade-=pressure*.66
                            shade=max(0.,min(1.,shade))
                            l[layer]=(shade,shade,shade,1.)
                    new=bpy.data.meshes.new(source_label+' Fitted Topology')
                    bm.to_mesh(new);bm.free();new.materials.append(mat);new.update()
                    attr=new.color_attributes.get('Fabric Tone')
                    new.color_attributes.active_color=attr
                    new.color_attributes.render_color_index=list(new.color_attributes).index(attr)
                    source.data=new
                    for _,name in sorted(names.items()):source.vertex_groups.new(name=name)
                    # Only soften short tunic hems. Transfer existing thigh influence
                    # to an already weighted pelvis joint without adding influences.
                    blend=float(cfg.get('tailored_hem_pelvis_blend',0.0))
                    if not 0.0<=blend<=1.0:
                        raise ValueError('tailored_hem_pelvis_blend must be in [0,1]')
                    if not pants and blend:
                        span=abs(joint('LeftUpLeg').x-joint('RightUpLeg').x)
                        if span<1e-5:raise RuntimeError('Cannot measure upper-leg joint separation')
                        floor_z=min((source.matrix_world@v.co).z for v in new.vertices)
                        strength=blend*smooth(1+(floor_z-hips.z)/(.20*span))
                        count=0
                        for v in new.vertices:
                            p=source.matrix_world@v.co
                            a=strength*smooth(1-(p.z-floor_z)/(.48*span))*smooth((.95-abs(p.x-hips.x)/span)/.32)
                            # Blender +Y is rear. Leave the front free for a walking stride.
                            a*=smooth(.5+3*(p.y-hips.y)/span)
                            if a<=0:continue
                            groups={source.vertex_groups[g.group].name:g for g in v.groups if g.weight>0}
                            pelvic=[groups[k] for k in ('mixamorig:Hips','DEF-pelvis.L','DEF-pelvis.R') if k in groups]
                            legs=[groups[k] for k in ('mixamorig:LeftUpLeg','mixamorig:RightUpLeg') if k in groups]
                            if not pelvic or not legs:continue
                            dst=max(pelvic,key=lambda g:g.weight)
                            moved=a*sum(g.weight for g in legs)
                            for g in legs:g.weight*=1-a
                            dst.weight+=moved
                            count+=1
                        print(f'Wardrobe tailored hem pelvis blend {blend}, effective {strength:.4f}, adjusted {count} vertices',flush=True)
                    tailors.add(source)
                    print(f'Wardrobe tailored {source_label}: {len(new.polygons)} faces, {len(rims)} closed cut rims, palette {list(palette.round(4))}',flush=True)
                make_shell(trou,True)
                make_shell(top,False)
            garments=[top,trou,right,left]
        else:
            old={o.name for o in original}
            bpy.ops.import_scene.gltf(filepath=extra)
            garments=[o for o in mesh_objects() if o.name not in old]
        expected=4 if mode=='dress_generated' else (1 if cfg.get('shoes_only') else 2)
        if len(garments)!=expected: raise RuntimeError(f'Expected {expected} additional garment mesh(es)')
        weights=[{names[g.group]:g.weight for g in v.groups if g.weight>1e-7 and names[g.group] in arm.data.bones}
                 for v in body.data.vertices]
        def nearest(p):
            hit,n,idx,d=bvh.find_nearest(p)
            a,b,c=faces[idx]
            w=barycentric_transform(hit,coords[a],coords[b],coords[c],
                Vector((1,0,0)),Vector((0,1,0)),Vector((0,0,1)))
            return hit,n,d,[(k,max(0,float(f))) for k,f in zip((a,b,c),w)]
        margins={}
        refine=bool(cfg.get('refine_weights'))
        def side_of(name):
            if ':Left' in name or '.L' in name: return 1
            if ':Right' in name or '.R' in name: return -1
            return 0
        def leg(name): return any(k in name.lower() for k in ('thigh','shin','foot','toe','upleg','leftleg','rightleg'))
        def smoother(x):
            a=max(0.,min(1.,x)); return a*a*(3-2*a)
        for obj in garments:
            mat=obj.matrix_world.copy(); inv=mat.inverted()
            if obj in tailors:
                obj.parent=arm;obj.matrix_world=mat
                mod=obj.modifiers.new('Same body bind', 'ARMATURE');mod.object=arm
                print(f'Wardrobe {obj.name}: copied/interpolated exact body weights, {sum(bool(v.groups) for v in obj.data.vertices)} weighted of {len(obj.data.vertices)}',flush=True)
                if any(not v.groups for v in obj.data.vertices):raise RuntimeError('Unweighted tailored vertex')
                continue
            obj.parent=arm; obj.matrix_world=mat
            for group in list(obj.vertex_groups): obj.vertex_groups.remove(group)
            groups={}
            inside=0; far=0.; corrected=0
            field=[]
            top=obj.name.startswith('Cloth Top')
            pants=obj.name.startswith('Cloth Trousers')
            shoe=obj.name.startswith('Leather Shoes')
            scaled=(max(v.z for v in coords)-min(v.z for v in coords))/1.36
            for v in obj.data.vertices:
                p=mat@v.co
                hit,n,d,mapping=nearest(p)
                signed=(p-hit).dot(n)
                if signed<0: inside+=1
                far=max(far,d)
                clearance=.0035 if shoe else (.010 if pants and refine else .005)
                if refine and top and abs(p.x)>.16*scaled and abs(p.x)<.53*scaled: clearance=float(cfg.get('arm_clearance_m',.0115))
                if signed<clearance and d<.045:
                    v.co=inv@(p+n*(clearance-signed)); corrected+=1
                w={}
                for k,f in mapping:
                    for name,value in weights[k].items():
                        w[name]=w.get(name,0)+f*value
                if refine and top:
                    if cfg.get('mpfb_follow_hem',False):
                        # Attach the lower quadrants to the matching upper leg. The
                        # waistband remains on hips; the center of the hem follows
                        # both thighs together so it doesn't split during a squat.
                        hips_w=arm.matrix_world@arm.data.bones['mixamorig:Hips'].head_local
                        fade=smoother((hips_w.z+.035-p.z)/.155)*smoother((.34*scaled-abs(p.x))/.12)
                        alpha=(.97 if cfg.get('mpfb_articulated_hem',False) else .93)*fade
                        if alpha>0:
                            lr=smoother((p.x+.065)/.130)
                            w={k:(1.-alpha)*a for k,a in w.items()}
                            w['mixamorig:LeftUpLeg']=w.get('mixamorig:LeftUpLeg',0)+alpha*lr
                            w['mixamorig:RightUpLeg']=w.get('mixamorig:RightUpLeg',0)+alpha*(1.-lr)
                            loosen=smoother((hips_w.z+.02-p.z)/.15)
                            q=mat@v.co
                            q.y+=(-1. if q.y<-.045 else 1.)*float(cfg.get('hem_motion_ease',.022))*loosen
                            v.co=inv@q
                    else:
                        # The loose hem must not follow the two thighs in opposite directions.
                        for key in list(w):
                            if leg(key): w['mixamorig:Hips']=w.get('mixamorig:Hips',0)+w.pop(key)
                    if abs(p.x)>.36*scaled:
                        for key in list(w):
                            if any(t in key.lower() for t in ('thumb','index','middle','ring','pinky','def-palm')):
                                hand='mixamorig:'+('LeftHand' if p.x>0 else 'RightHand')
                                w[hand]=w.get(hand,0)+w.pop(key)
                if refine and shoe:
                    # Keep each leg/shoe on its own limb. Blend the low crotch into the pelvis
                    # rather than letting two nearest triangles disagree across textile seams.
                    side=1 if p.x>=0 else -1
                    for key in list(w):
                        if leg(key) and side_of(key)==-side and (shoe or p.z<.83*scaled): w.pop(key)
                    if not w:
                        w['mixamorig:'+('Left' if side>0 else 'Right')+('Foot' if shoe else 'Leg')]=1.
                    norm=sum(w.values()); w={k:v/norm for k,v in w.items()}
                if top and cfg.get('rear_hem_ease_m'):
                    q=mat@v.co
                    lower=smoother((.985-q.z/scaled)/.100)
                    rear=smoother((q.y+.008)/.055)
                    q.y+=float(cfg['rear_hem_ease_m'])*lower*rear
                    v.co=inv@q
                field.append(w)
            if refine:
                # Smooth across welded UV splits without moving posing vertices.
                key=lambda v: tuple(round(c,5) for c in v.co)
                ids={}
                byv=[]
                for v in obj.data.vertices:
                    k=key(v)
                    if k not in ids: ids[k]=len(ids)
                    byv.append(ids[k])
                nearby=[set() for _ in ids]; sums=[{} for _ in ids]; counts=[0]*len(ids)
                for i,w in enumerate(field):
                    k=byv[i]; counts[k]+=1
                    for b,a in w.items(): sums[k][b]=sums[k].get(b,0)+a
                for i,ws in enumerate(sums): sums[i]={k:v/counts[i] for k,v in ws.items()}
                for e in obj.data.edges:
                    a,b=(byv[i] for i in e.vertices)
                    if a!=b: nearby[a].add(b);nearby[b].add(a)
                for _ in range(1 if pants else 2):
                    blend=[]
                    for i,ws in enumerate(sums):
                        ns=nearby[i]
                        if not ns: blend.append(ws); continue
                        t=.13 if pants else (.17 if top and cfg.get('mpfb_follow_hem',False) else .32)
                        mix={k:v*(1-t) for k,v in ws.items()}
                        for j in ns:
                            for b,v in sums[j].items(): mix[b]=mix.get(b,0)+v*t/len(ns)
                        blend.append(mix)
                    sums=blend
                field=[sums[k] for k in byv]
            for v,w in zip(obj.data.vertices,field):
                best=sorted([(v,k) for k,v in w.items() if v>1e-5],reverse=True)[:4]; total=sum(a for a,_ in best)
                if total<=0: raise RuntimeError('Garment weight interpolation failed')
                for value,name in best:
                    if name not in groups: groups[name]=obj.vertex_groups.new(name=name)
                    groups[name].add([v.index],value/total,'REPLACE')
            mod=obj.modifiers.new('Shared Character Rig', 'ARMATURE'); mod.object=arm
            # Local solidification is intentionally omitted; the two fabrics stay independent.
            margins[obj.name]=[inside,corrected,round(far,4)]
        if max(x[2] for x in margins.values())>.30: raise RuntimeError('Garment and selected body do not share a rest frame')
        print('Wardrobe fit projections (initial inside, adjusted, max body distance m): '+str(margins),flush=True)
        if cfg.get('outfit_coverage_trim'):
            # Only in this closed-boot outfit derivative. Keep the untrimmed rig master untouched.
            bm=bmesh.new();bm.from_mesh(body.data)
            world=body.matrix_world
            covered=[]
            for f in bm.faces:
                ps=[world @ v.co for v in f.verts]
                foot=all(p.z<.179*scaled for p in ps)
                rear=all(.735*scaled < p.z < .923*scaled and p.y > -.012*scaled for p in ps)
                if foot or rear: covered.append(f)
            if not covered or len(covered)>.20*len(bm.faces):
                raise RuntimeError('Outfit coverage trim exceeded its permitted area')
            print('Wardrobe concealed body faces: '+str(len(covered)),flush=True)
            bmesh.ops.delete(bm,geom=covered,context='FACES')
            bm.to_mesh(body.data);bm.free();body.data.update()
        if mode=='dress_generated' and cfg.get('mpfb_pose_collision_ease',False) and not tailors:
            top=next(o for o in garments if o.name.startswith('Cloth Top'))
            poses=[
              ('Stride',{'LeftUpLeg':(-30,0,0),'RightUpLeg':(21,0,0),'LeftLeg':(17,0,0),'RightLeg':(32,0,0),'LeftFoot':(-9,0,0),'RightFoot':(13,0,0),'RightToeBase':(-10,0,0),
                         'LeftArm':(0,62,-14),'RightArm':(0,-62,-24),'LeftForeArm':(0,-15,-19),'RightForeArm':(0,15,19)}),
              ('Reach',{'RightArm':(0,-65,0),'LeftArm':(0,-66,-14),'LeftForeArm':(0,3,-12)}),
              ('Knee Bend',{'LeftUpLeg':(-42,0,10),'RightUpLeg':(-42,0,-10),'LeftLeg':(72,0,0),'RightLeg':(72,0,0),
                            'LeftArm':(0,28,-28),'RightArm':(0,-28,28)})]
            reverse_stride={('Right'+k[4:] if k.startswith('Left') else 'Left'+k[5:] if k.startswith('Right') else k):(v[0],-v[1],-v[2])
                            for k,v in poses[0][1].items()}
            poses.append(('Reverse stride',reverse_stride))
            def apply_fit_pose(angles):
                for pb in arm.pose.bones:
                    pb.rotation_mode='QUATERNION';pb.rotation_quaternion=(1,0,0,0);pb.location=(0,0,0);pb.scale=(1,1,1)
                for k,xyz in angles.items():
                    pb=arm.pose.bones['mixamorig:'+k]
                    rest=pb.bone.matrix_local.to_quaternion()
                    q=Euler(tuple(math.radians(x) for x in xyz),'XYZ').to_quaternion()
                    pb.rotation_quaternion=rest.inverted() @ q @ rest
                bpy.context.view_layer.update()
            bpy.context.view_layer.update()
            native=top.matrix_world.copy(); inv=native.to_3x3().inverted(); pose_space=arm.matrix_world.copy()
            base=np.array([tuple(v.co) for v in top.data.vertices],dtype=float)
            bs=[tuple(round(c,5) for c in v.co) for v in top.data.vertices]
            ids={k:i for i,k in enumerate(sorted(set(bs)))}; weld=np.array([ids[k] for k in bs])
            index_groups=[[] for _ in ids]
            for i,g in enumerate(weld):index_groups[g].append(i)
            edges=[set() for _ in ids]
            for e in top.data.edges:
                a,b=(weld[i] for i in e.vertices)
                if a!=b:edges[a].add(b);edges[b].add(a)
            names_top={v.index:v.name for v in top.vertex_groups}
            pairs=[[ (names_top[g.group],g.weight) for g in v.groups if g.weight>1e-6] for v in top.data.vertices]
            for iteration in range(2):
                delta=[[] for _ in index_groups]
                pose_results={}
                for label,ang in poses:
                    apply_fit_pose(ang)
                    dep=bpy.context.evaluated_depsgraph_get()
                    tt=top.evaluated_get(dep)
                    points=[tt.matrix_world@v.co for v in tt.data.vertices]
                    if len(points)!=len(base):raise RuntimeError('Pose evaluation changed the top vertex order')
                    _,_,body_fit=tree(body); _,_,pants_fit=tree(trou)
                    transforms={pb.name:pose_space.to_3x3()@(pb.matrix@pb.bone.matrix_local.inverted()).to_3x3()@pose_space.to_3x3().inverted() for pb in arm.pose.bones}
                    hits=0
                    for i,p in enumerate(points):
                        local=native@Vector(base[i])
                        lower=local.z<float(hips.z+.036*ht) and abs(local.x-mid)<.30
                        shoulder=local.z>float(neck.z)-.19 and .088<abs(local.x-mid)<.42
                        if not lower and not shoulder:continue
                        surface=pants_fit if lower else body_fit
                        h,n,_,dist=surface.find_nearest(p)
                        if h is None or dist>.054:continue
                        signed=(p-h).dot(n); margin=.008 if lower else .011
                        if signed>=margin:continue
                        if lower and abs(n.z)>.88 and signed>-.006:continue
                        if shoulder and abs(local.x-mid)<.123 and local.y>.015:continue
                        step=min(.027,max(0.,margin-signed))*(.95 if signed<0 else .5)
                        if step<.0018:continue
                        q=None
                        for nm,w in pairs[i]:
                            t=transforms.get(nm)
                            if t is not None:q=t*w if q is None else q+t*w
                        if q is None:continue
                        disp=inv@q.inverted_safe()@(n*step)
                        delta[weld[i]].append(np.array(tuple(disp)))
                        hits+=1
                    pose_results[label]=hits
                apply_fit_pose({})
                update=np.zeros((len(ids),3),dtype=float)
                for j,ds in enumerate(delta):
                    if not ds:continue
                    sample=max(ds,key=lambda x:float(np.linalg.norm(x)))
                    congruent=[d for d in ds if np.dot(d,sample)>0]
                    update[j]=.72*sample+.28*np.mean(congruent,axis=0)
                u=update.copy()
                for j,ns in enumerate(edges):
                    if ns:u[j]=.76*update[j]+.24*np.mean(update[list(ns)],axis=0)
                candidate=np.array([tuple(v.co) for v in top.data.vertices])+u[weld]
                offset=candidate-base
                cap=np.maximum(1.,np.linalg.norm(offset,axis=1)/.044)
                # Applying pose corrections in rest space must never move the
                # tunic inward or pull the neckline upward into a pointed fold.
                # The measured sampled pose can only request outward ease.
                adjusted=offset/cap[:,None]
                for ii,dd in enumerate(adjusted):
                    p0=native@Vector(base[ii]); world_delta=native.to_3x3()@Vector(dd)
                    slope=.10 if p0.z>neck.z-.19 else .16
                    zlim=.008 if p0.z>neck.z-.19 else .010
                    direction=-1. if p0.y<-.035 else 1.
                    outward=max(0.,world_delta.y*direction)
                    max_out=.017 if p0.z>neck.z-.19 else .041
                    xx=max(-.005,min(.005,world_delta.x))*min(1.,outward/.01)
                    zz=max(-zlim,min(zlim,world_delta.z))*min(1.,outward/.01)*slope
                    adjusted[ii]=tuple(inv@Vector((xx,direction*min(max_out,outward),zz)))
                final=base+adjusted
                top.data.vertices.foreach_set('co',final.ravel());top.data.update()
                print('Wardrobe motion-aware shoulder/hem samples '+str(iteration+1)+': '+str(pose_results),flush=True)

        if tailors and cfg.get('tailored_covered_skin',False):
            # Keep every original skin vertex, face, UV and weight.  Only faces
            # entirely inside an opaque garment are routed to a reversible
            # outfit-only transparent material; collar and cuffs stay visible.
            m=bpy.data.materials.new('Body under clothes | hidden in this outfit')
            m.use_nodes=True
            p=m.node_tree.nodes.get('Principled BSDF')
            p.inputs['Base Color'].default_value=(.3,.17,.12,1.)
            p.inputs['Alpha'].default_value=0.
            m.surface_render_method='DITHERED'
            body.data.materials.append(m); mi=len(body.data.materials)-1
            positions=[body.matrix_world@v.co for v in body.data.vertices]
            pad=float(cfg.get('tailored_coverage_edge_m',.013))
            head=lambda q: q.z > neckline(q)-pad
            wrists=lambda q: abs(q.x-mid) > sleeve-pad
            def covered(q):
                top=(not head(q) and not wrists(q) and q.z>hemline(q)+pad)
                pants=(cuff+pad<q.z<waist-pad)
                boot_safe=(q.z>cuff+pad or q.z>min(a.z for a in ankle.values())+.067)
                # Do not change skin assigned to original boots or hands.
                return (top or pants) and boot_safe
            hidden=0
            for f in body.data.polygons:
                pts=[positions[i] for i in f.vertices]
                center=sum(pts,Vector((0.,0.,0.)))/len(pts)
                exact_neck=all(v.z<neckline(v)+.006 and not wrists(v) for v in pts)
                if all(covered(v) for v in pts) or (exact_neck and covered(center)
                        and center.z>hemline(center)+.032 and center.z>float(neck.z)-.20
                        and sum(covered(v) for v in pts)>=len(pts)-1):
                    f.material_index=mi
                    hidden+=1
            if not .10*len(body.data.polygons)<hidden<.65*len(body.data.polygons):
                raise RuntimeError('Dressed-only coverage outside permitted body faces')
            print(f'Wardrobe: outfit-only coverage material for {hidden} original faces; original body topology retained',flush=True)
        check(garments); bpy.context.view_layer.update(); export([arm,*original,*garments],dst)
    else:
        objs=mesh_objects(); arm=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
        poses=[
          ('Stride',{'LeftUpLeg':(-30,0,0),'RightUpLeg':(21,0,0),'LeftLeg':(17,0,0),'RightLeg':(32,0,0),'LeftFoot':(-9,0,0),'RightFoot':(13,0,0),'RightToeBase':(-10,0,0),
                     'LeftArm':(0,62,-14),'RightArm':(0,-62,-24),'LeftForeArm':(0,-15,-19),'RightForeArm':(0,15,19)}),
          ('Reach',{'RightArm':(0,-65,0),'LeftArm':(0,-66,-14),'LeftForeArm':(0,3,-12)}),
          ('Knee Bend',{'LeftUpLeg':(-42,0,10),'RightUpLeg':(-42,0,-10),'LeftLeg':(72,0,0),'RightLeg':(72,0,0),
                        'LeftArm':(0,28,-28),'RightArm':(0,-28,28)})]
        def apply_pose(angles):
            for pb in arm.pose.bones:
                pb.rotation_mode='QUATERNION'; pb.matrix_basis.identity()
            for k,xyz in angles.items():
                pb=arm.pose.bones['mixamorig:'+k]
                q=Euler(tuple(math.radians(x) for x in xyz),'XYZ').to_quaternion(); rest=pb.bone.matrix_local.to_quaternion()
                pb.rotation_quaternion=rest.inverted() @ q @ rest
            bpy.context.view_layer.update()
        shoes=[o for o in objs if o.name.startswith('Leather Shoes')]
        def boot_floor():
            dep=bpy.context.evaluated_depsgraph_get()
            posed=[o.evaluated_get(dep) for o in shoes]
            return min((o.matrix_world@v.co).z for o in posed for v in o.data.vertices) if posed else 0.

        mixamo=read_mixamo(cfg.get('mixamo_review',[]))
        balance_motion(arm,objs,mixamo)
        apply_pose({})
        floor=boot_floor()
        def ground_humanoid():
            if not shoes:return
            hips=arm.pose.bones.get('mixamorig:Hips')
            if hips is None:return
            dz=floor-boot_floor()
            if abs(dz)<1e-5:return
            hips.location+=(arm.matrix_world@hips.bone.matrix_local).to_3x3().inverted()@Vector((0,0,dz))
            bpy.context.view_layer.update()
        if cfg.get('animated_export',False):
            arm.animation_data_clear()
            apply_pose({})
            if cfg.get('ground_soles',True):
                z=min((o.matrix_world@v.co).z for o in objs for v in o.data.vertices)
                for o in [arm,*objs]:
                    if o.parent not in [arm,*objs]:
                        m=o.matrix_world.copy();m.translation.z-=z;o.matrix_world=m
            if cfg.get('web_target'):
                budgets={'Cloth Top':4900,'Cloth Trousers':6150,'Leather Shoes L':2500,'Leather Shoes R':2500,'MPFB Hair Cap':6500}
                if cfg.get('preserve_base_mesh'):
                    # Reserve the full stitched character before budgeting the clothing.
                    budgets.pop('MPFB Hair Cap',None)
                    fixed=0
                    for obj in objs:
                        obj.data.calc_loop_triangles()
                        if obj.name not in budgets:fixed+=len(obj.data.loop_triangles)
                    remaining=50000-fixed-100
                    if remaining<3200:
                        raise RuntimeError('Insufficient space for clothing under 50K with the base mesh protected')
                    weights={'Cloth Top':.36,'Cloth Trousers':.26,'Leather Shoes L':.19,'Leather Shoes R':.19}
                    budgets={k:min(v,int(remaining*weights[k])) for k,v in budgets.items()}
                limits={}
                for o in objs:
                    o.data.calc_loop_triangles(); current=len(o.data.loop_triangles)
                    budget=budgets.get(o.name)
                    if budget and current>budget:
                        bpy.ops.object.select_all(action='DESELECT');o.select_set(True);bpy.context.view_layer.objects.active=o
                        unmerged_count=len(o.data.vertices)
                        # Imported glTF represents different UV islands as distinct
                        # vertices, even where a garment has no physical seam.
                        # Weld exact/near-identical positions first; Blender keeps
                        # the separate per-loop UV coordinates (and the map).
                        w=o.modifiers.new('Weld split UV vertices before web reduction','WELD')
                        w.mode='ALL';w.merge_threshold=.00008
                        bpy.ops.object.modifier_move_to_index(modifier=w.name,index=0)
                        bpy.ops.object.modifier_apply(modifier=w.name)
                        welded=len(o.data.vertices)
                        o.data.calc_loop_triangles(); after_weld=len(o.data.loop_triangles)
                        if after_weld>budget:
                            m=o.modifiers.new('Web budget - preserve body','DECIMATE')
                            m.ratio=min(1.,.998*budget/after_weld)
                            bpy.ops.object.modifier_move_to_index(modifier=m.name,index=0)
                            bpy.ops.object.modifier_apply(modifier=m.name)
                        o.data.calc_loop_triangles()
                        print(f'Wardrobe web {o.name}: {unmerged_count} -> {welded} welded vertices; {current} -> {len(o.data.loop_triangles)} triangles',flush=True)
                    for mat in o.data.materials:
                        if not mat or not mat.node_tree:continue
                        skin='Intact Body' in o.name or (cfg.get('preserve_base_mesh') and o.name not in budgets)
                        for n in mat.node_tree.nodes:
                            if n.type!='TEX_IMAGE' or not n.image:continue
                            color=n.image.colorspace_settings.name.lower() in ('srgb','s-rgb')
                            lim=(2048 if skin else 1024) if color else (640 if skin else 512)
                            limits[n.image]=max(limits.get(n.image,0),lim)
                for im,lim in limits.items():
                    w,h=im.size
                    if max(w,h)>lim:
                        scale=lim/max(w,h);im.scale(max(1,round(w*scale)),max(1,round(h*scale)));im.pack()
            bpy.context.view_layer.update()
            floor=boot_floor()
            stride=poses[0][1];reach=poses[1][1];bend=poses[2][1]
            natural={'LeftArm':(0,62,-6),'RightArm':(0,-62,-6),'LeftForeArm':(0,-7,-8),'RightForeArm':(0,7,8)}
            mirrored={('Right'+k[4:] if k.startswith('Left') else 'Left'+k[5:] if k.startswith('Right') else k):(v[0],-v[1],-v[2]) for k,v in stride.items()}
            walk_mid={**natural,'RightLeg':(24,0,0),'LeftFoot':(-5,0,0)}
            walk_mid_b={**natural,'LeftLeg':(24,0,0),'RightFoot':(-5,0,0)}
            clips=[
                ('Walk Fit Test',[(1,stride),(9,walk_mid),(17,mirrored),(25,walk_mid_b),(33,stride)]),
                ('Overhead Reach',[(1,natural),(14,reach),(24,reach),(37,natural)]),
                ('Knee Bend',[(1,natural),(15,bend),(25,bend),(40,natural)]),
            ]
            scene=bpy.context.scene;scene.render.fps=30
            ad=arm.animation_data_create()
            if mixamo:
                # This is the original clip data in a retargeted Blender NLA
                # track, not the hand-authored pose checks below.
                needed=[pb for pb in arm.pose.bones if any(pb.name.split(':')[-1] in r[1] for r in mixamo)]
                for record in mixamo:
                    clip=record[0]; title='Mixamo - '+clip['name']
                    action=bpy.data.actions.new(title);ad.action=action
                    stride=30./float(clip['fps']);prev={}
                    for i in range(int(clip['frameCount'])):
                        frame=1+i*stride;apply_mixamo(arm,record,i)
                        arm.pose.bones['mixamorig:Hips'].keyframe_insert('location',frame=frame,group='Hips')
                        for pb in needed:
                            q=pb.rotation_quaternion.copy()
                            if pb.name in prev and q.dot(prev[pb.name])<0:
                                q.negate();pb.rotation_quaternion=q
                            prev[pb.name]=q
                            pb.keyframe_insert('rotation_quaternion',frame=frame,group=pb.name)
                    slot=ad.action_slot;ad.action=None
                    track=ad.nla_tracks.new();track.name=title
                    strip=track.strips.new(title,1,action)
                    if slot:strip.action_slot=slot
                    strip.blend_type='REPLACE';strip.extrapolation='NOTHING'
                    # Do not let tracks already made influence the next fit.
                    track.mute=True
                    print(f"MIXAMO {title}: {clip['frameCount']} source frames at {clip['fps']} fps",flush=True)
                for track in ad.nla_tracks:track.mute=False
            else:
                needed=set(k for _,samples in clips for _,aa in samples for k in aa)
                for title,samples in clips:
                    action=bpy.data.actions.new(title);ad.action=action
                    for frame,aa in samples:
                        apply_pose(aa)
                        ground_humanoid()
                        arm.pose.bones['mixamorig:Hips'].keyframe_insert('location',frame=frame,group='Hips')
                        for k in sorted(needed):
                            pb=arm.pose.bones['mixamorig:'+k]
                            pb.keyframe_insert('rotation_quaternion',frame=frame,group=k)
                    slot=ad.action_slot
                    ad.action=None
                    track=ad.nla_tracks.new();track.name=title
                    strip=track.strips.new(title,1,action)
                    if slot:strip.action_slot=slot
                    strip.blend_type='REPLACE';strip.extrapolation='NOTHING'
            scene.frame_set(0);apply_pose({})
            export([arm,*objs],dst,animated=True,draco=cfg.get('web_target',False) and cfg.get('draco',True))
        else:
            baked=[]
            if mixamo:
                garment_meshes=[o for o in objs if o.vertex_groups and not o.name.startswith(('Cloth ','Leather Shoes'))]
                if not garment_meshes:raise RuntimeError('Mixamo review requires a skinned body')
                body=next((o for o in garment_meshes if o.name=='MPFB Intact Body'),
                          min(garment_meshes,key=lambda o:min((o.matrix_world@v.co).z for v in o.data.vertices)))
                garments=[o for o in objs if o.name.startswith('Cloth ')]
                for index,record in enumerate(mixamo):
                    clip,_,_,snapshot=record
                    frames=int(clip['frameCount'])
                    failures={}
                    for frame in sorted({*range(0,frames,max(1,frames//12)),frames-1,snapshot}):
                        apply_mixamo(arm,record,frame)
                        _,_,surface=tree(body)
                        dep=bpy.context.evaluated_depsgraph_get()
                        for garment in garments:
                            g=garment.evaluated_get(dep)
                            candidates=[g.matrix_world@v.co for v in g.data.vertices]
                            margins=[]
                            for p in candidates:
                                h,n,_,d=surface.find_nearest(p)
                                if d is not None and d<.05:margins.append((p-h).dot(n))
                            low=sum(x<-.003 for x in margins)
                            item=failures.setdefault(garment.name,[0,0,0])
                            if low>item[0]:item[:]=[low,frame,round(min(margins)*1000,2)]
                    print(f"MIXAMO {clip['name']} / {frames} source frames / snapshot {snapshot} / worst interior vertex counts, frame, mm: {failures}",flush=True)
                    apply_mixamo(arm,record,snapshot);ground_humanoid()
                    for o in objs:
                        baked_one=bake_obj(o,clip['name']+' - '+o.name)
                        mat=baked_one.matrix_world.copy()
                        mat.translation.x+=(index-.5*(len(mixamo)-1))*float(cfg.get('pose_spacing_m',1.24))
                        baked_one.matrix_world=mat;baked.append(baked_one)
            else:
                for index,(label,angles) in enumerate(poses):
                    apply_pose(angles)
                    ground_humanoid()
                    for o in objs:
                        b=bake_obj(o,label+' - '+o.name); b.location.x+=(index-1)*float(cfg.get('pose_spacing_m',1.6)); baked.append(b)
            export(baked,dst)
elif mode=='armor_trial':
    bpy.ops.import_scene.gltf(filepath=src)
    rig=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
    rig.animation_data_clear()
    for pb in rig.pose.bones: pb.matrix_basis.identity()
    bpy.context.view_layer.update()
    def joint(n):
        return rig.matrix_world@rig.data.bones['mixamorig:'+n].head_local
    sp=joint('Spine'); neck=joint('Neck')
    sx=float((joint('LeftArm')-joint('RightArm')).length/.3899)
    sz=float((neck.z-sp.z)/.4082)
    if not .65<sx<1.5 or not .65<sz<1.5:raise RuntimeError('Armor trial requires a measured humanoid')
    center_x=sp.x; center_y=sp.y-.002
    objects=[]
    profile=cfg.get('armor_profile','blued_steel')
    if profile not in ('blued_steel','ranger_compact','ranger_articulated','ranger_vest','guard_brigandine','paladin_plate','armored_gloves','armored_boots'):
        raise ValueError('Unknown procedural armor profile '+str(profile))
    guard=profile=='guard_brigandine'
    paladin=profile=='paladin_plate'
    extremity=profile in ('armored_gloves','armored_boots')
    vest=profile=='ranger_vest' or guard
    trim_pads=bool(cfg.get('hinged_pads'))
    refine=bool(cfg.get('regional_seating'))
    simple_vest=vest and bool(cfg.get('simple_vest',False))
    clavicle=vest and bool(cfg.get('clavicle_pads',False))
    articulated=profile=='ranger_articulated'
    relief=articulated and bool(cfg.get('articulated_relief',False))
    open_hem=relief and bool(cfg.get('open_hem',False))
    ranger=vest or paladin or profile in ('ranger_compact','ranger_articulated')
    def material(name,color,metal,rough):
        m=bpy.data.materials.new(name);m.use_nodes=True;m.diffuse_color=(*color,1)
        bs=m.node_tree.nodes.get('Principled BSDF')
        bs.inputs['Base Color'].default_value=(*color,1.)
        bs.inputs['Metallic'].default_value=metal
        bs.inputs['Roughness'].default_value=rough
        return m
    steel=material('Guard iron' if guard else 'Paladin silver' if paladin else 'Blued steel',(.20,.24,.30) if guard else (.38,.46,.56) if paladin else (.085,.124,.104) if ranger else (.106,.151,.208),.72,(.57 if ranger and not paladin else .48))
    burnished=material('Bright steel edge',((.23,.30,.24) if ranger else (.30,.376,.467)),.81,.32)
    bronze=material('Aged brass trim',((.38,.245,.11) if ranger else (.49,.282,.099)),.68,.34)
    shadow=material('Recessed steel',(.047,.067,.096),.60,.52)
    leather=material('Dark saddle leather',(.074,.029,.014),.0,.77)
    brass_dark=material('Antique brass base',(.22,.105,.038),.62,.49)
    def obj_mesh(name,bone,verts,faces,mat,flat=False):
        me=bpy.data.meshes.new(name);me.from_pydata(verts,[],faces);me.update()
        o=bpy.data.objects.new(name+' @'+bone,me);bpy.context.collection.objects.link(o);me.materials.append(mat)
        for f in me.polygons:f.use_smooth=not flat
        objects.append(o);return o
    def shell(name,bone,rows,mat,thickness,closed=False,out_y=0,inlays=None):
        cols=len(rows[0]);r=len(rows);faces=[]
        for a in range(r-1):
            for b in range(cols if closed else cols-1):
                c=(b+1)%cols
                faces.append((a*cols+b,a*cols+c,(a+1)*cols+c,(a+1)*cols+b))
        o=obj_mesh(name,bone,[p for row in rows for p in row],faces,mat)
        bm=bmesh.new();bm.from_mesh(o.data)
        # The generated faces follow consistent strip orientation; point normals outward.
        bm.normal_update()
        if closed:
            check=max(bm.faces,key=lambda f:f.calc_center_median().x)
            if check.normal.x<0:bmesh.ops.reverse_faces(bm,faces=list(bm.faces))
        else:
            if (out_y*sum(f.normal.y for f in bm.faces) if out_y else sum(f.normal.z for f in bm.faces))<0:bmesh.ops.reverse_faces(bm,faces=list(bm.faces))
        bm.to_mesh(o.data);bm.free()
        if inlays is not None:
            palette,face_color=inlays
            for material_slot in palette:o.data.materials.append(material_slot)
            for f in o.data.polygons:f.material_index=face_color(f.index//cols,f.index%cols)
        if not thickness:return o
        bpy.context.view_layer.objects.active=o
        mod=o.modifiers.new('Visible return edge','SOLIDIFY');mod.thickness=thickness;mod.offset=-1
        bpy.ops.object.modifier_apply(modifier=mod.name)
        return o
    def trim(name,bone,ps,rad,mat,loop=False):
        if len(ps)<3:return
        ps=[Vector(p) for p in ps];vertices=[];faces=[];N=4 if vest else 5
        for i,p in enumerate(ps):
            u=(ps[(i+1)%len(ps)]-ps[(i-1)%len(ps)] if loop else ps[min(i+1,len(ps)-1)]-ps[max(0,i-1)]).normalized()
            side=(Vector((0,0,1)) if abs(u.z)<.89 else Vector((0,1,0))).cross(u).normalized()
            v=u.cross(side)
            vertices.extend(p+(side*math.cos(j*math.tau/N)+v*math.sin(j*math.tau/N))*rad for j in range(N))
        for i in range(len(ps) if loop else len(ps)-1):
            ii=(i+1)%len(ps)
            for j in range(N):
                k=(j+1)%N;faces.append((i*N+j,i*N+k,ii*N+k,ii*N+j))
        if not loop:faces.extend([tuple(reversed(range(N))),tuple(range(len(vertices)-N,len(vertices)))])
        obj_mesh(name,bone,vertices,faces,mat)
    def rivets(name,bone,positions,size,mat):
        vs=[];fs=[];N=6 if vest else 8
        for p,normal in positions:
            p=Vector(p);n=Vector(normal).normalized()
            u=n.cross(Vector((0,0,1)) if abs(n.z)<.9 else Vector((0,1,0))).normalized();v=n.cross(u)
            a=len(vs)
            for t,z in ((1.,0.),(.77,.51),(.37,.72)):
                vs += [p+size*(t*(u*math.cos(j*math.tau/N)+v*math.sin(j*math.tau/N))+n*z) for j in range(N)]
            for row in range(2):
                for j in range(N):
                    x=(j+1)%N;fs.append((a+row*N+j,a+row*N+x,a+(row+1)*N+x,a+(row+1)*N+j))
            fs.append(tuple(range(a+2*N,a+3*N)))
        if vs:obj_mesh(name,bone,vs,fs,mat)
    def norm(t):return Vector((math.sin(t),-math.cos(t),0.))
    def sample_profile(z):
        zs=np.array([-.041,.010,.065,.13,.196,.254,.309,.374,.415])
        a=float(np.interp(z,zs,[.171,.169,.155,.154,.158,.174,.192,.197,.190]))
        f=float(np.interp(z,zs,[.205,.210,.201,.201,.214,.229,.211,.190,.168]))
        b=float(np.interp(z,zs,[.116,.100,.075,.074,.080,.092,.111,.122,.113]))
        return a,f,b
    def silhouette(t,z,offset=0):
        # A formed single dome: the center ridge increases depth and is never
        # projected onto the underlying cloth. Fit is whole-piece scaling.
        a,f,b=sample_profile(z);n=norm(t)
        xy=abs(n.x)**.92; yy=abs(n.y)**.84
        ventral=1. if n.y<0 else 0.
        ridge=ventral*.012*math.exp(-abs(n.x)/.22)*math.sin(math.pi*max(0.,min(1.,(z-.012)/.40)))**2
        return Vector((center_x+1.105*sx*math.copysign(xy*(a+offset),n.x),
                       center_y+sx*math.copysign(yy*((1.123*f if ventral else (1.40 if ranger else 1.49)*b)+ridge+offset),n.y),
                       float(sp.z+z*sz)))
    def edge_height(t):
        n=norm(t); xr=abs(n.x)
        # Low sides leave the underarm open. High quarter sections are tabs;
        # the middle dips to define the opening rather than projecting on skin.
        side_drop=.140*xr**7
        tabs=.069*math.exp(-((xr-.46)/.24)**2)
        dip=.025*math.exp(-(xr/.24)**2)*(1 if n.y<0 else .65)
        return .361+tabs-side_drop-dip-(.021*xr**5+.006 if ranger else 0.)
    bone='Spine2';N=22 if paladin and refine else 28 if ranger else 44
    ts=[j*math.tau/N for j in range(N)]
    def bottom(t):
        shape=(.139 if ranger else .078)-(.037 if ranger else .016)*(max(0.,math.cos(t))**5)+.008*(math.sin(t)**4)
        jump_relief=.036 if open_hem and math.cos(t)>0 else 0.
        return shape+(.060+.010*max(0.,-math.cos(t)) if articulated else .026 if paladin and refine else 0.)+jump_relief

    def upper(t,u,offset=0):
        z=bottom(t)*(1-u)+edge_height(t)*u
        return silhouette(t,z,offset)
    rows=[[upper(t,u) for t in ts] for u in ((0,.06,.26,.5,.74,.94,1) if ranger else (0,.025,.095,.19,.30,.43,.57,.71,.83,.92,.972,1))]
    if vest:
        # Continuous garment. Metal-colored reinforcement shares exterior faces with
        # the leather shell (not intersecting sheets or a second rigid waist band).
        leather_vest=material('Guard oxblood fabric' if guard else 'Forest leather',(.21,.040,.026) if guard else (.070,.112,.066),.0,.78)
        seam_leather=material('Oiled leather binding',(.115,.058,.026),.0,.66)
        rib=material('Blackened iron lamellae',(.112,.147,.142),.69,.47)
        count=24 if simple_vest else 32
        ts=[j*math.tau/count for j in range(count)]
        us=(0,.045,.22,.25,.46,.50,.73,.77,.95,1.) if simple_vest else (0,.035,.14,.18,.32,.35,.50,.53,.73,.76,.94,1.)
        def foot(t):
            return ((.064 if guard else .101) if refine else (.103 if guard else .169))-.018*abs(math.sin(t))**5+.012*max(0.,math.cos(t))**3
        def collar(t):
            return max(foot(t)+.062,edge_height(t)+.023*(1-abs(math.sin(t))**4)-.040*abs(math.sin(t))**6-.012*math.exp(-((abs(math.sin(t))-.76)/.15)**2)-.022*max(0.,math.cos(t))**10)
        def vp(t,u,offset=0.):
            z=foot(t)*(1-u)+collar(t)*u
            angular=abs(math.cos(t))
            formed=((.004+.003*math.sin(math.pi*u))*min(1.,max(0.,(angular-.48)/.19)))
            p= silhouette(t,z,formed+offset)
            p.x=center_x+(p.x-center_x)*(1-.105*abs(math.sin(t))**4)
            if clavicle:
                p.y-= (p.y-center_y)*(.092 if math.cos(t)>0 else .062)*abs(math.cos(t))**.50
            return p
        def inlay(row,col):
            a=abs(math.cos((col+.5)*math.tau/count))
            if row==0 or row==len(us)-2:return 1
            if guard:return 1 if row in (3,6) or col%4==0 else 0
            if row in (1,3,5,7,9) and a>.63:return 0 if trim_pads else 2 if row in (3,7,9) else 3
            if a<.32 and row>=8:return 1
            return 0
        shell('Continuous fitted Ranger brigandine',bone,[[vp(t,u) for t in ts] for u in us],leather_vest,0. if simple_vest else .006,True,inlays=([seam_leather,rib,steel],inlay))
        if not simple_vest:
            trim('Bound neck and arm-hole edge',bone,[vp(t,1,.003) for t in ts],.0045,seam_leather,True)
            trim('Rolled fitted hem',bone,[vp(t,0,.003) for t in ts],.0047,seam_leather,True)
        for sign in (-1,1):
            # Raised leather seams route around the side and end in opposed brass closures.
            for front in (() if simple_vest else (True,False)):
                t=sign*1.03 if front else math.pi-sign*1.03
                trim('Side reinforcement seam',bone,[vp(t,u,.005) for u in (0,.22,.46,.73,1)],.0038,seam_leather)
            for u in ((.42,) if simple_vest else (.28,.59)):
                side=[vp(sign*t,u,.006) for t in (1.14,1.32,1.56,1.79,1.99)]
                trim('Dual side fastening strap',bone,side,.0075,seam_leather)
                t=sign*1.29
                if not simple_vest:rivets('Antique brass clasp studs',bone,[(vp(t,u+.04,.014),norm(t)),(vp(t,u-.04,.014),norm(t))],.0044,bronze)
        for front in (() if simple_vest else (True,False)):
            for u in (.35,.73):
                theta=(-.64,-.25,.25,.64) if front else (-.65,.65)
                rivets('Flush reinforcement rivets',bone,[(vp((0 if front else math.pi)+t,u,.005),norm((0 if front else math.pi)+t)) for t in theta],.0034,bronze)
        # Climb over each shoulder with a broad leather yoke strap; the cap
        # anchors stay independent so arm motion does not bend the cap itself.
        for side,sign in (('Left',1),('Right',-1)):
            p=joint(side+'Arm')
            pa=vp(sign*.46,.94,.012); pb=vp(math.pi-sign*.50,.94,.012)
            yc=float((pa.y+pb.y)*.5)
            crest=Vector((float(p.x-sign*.069*sx),yc,float(p.z+.082*sz)))
            bridge=[]
            for u in ((0.,.25,.50,.75,1.) if simple_vest else (0.,.16,.33,.50,.67,.84,1.)):
                c=pa.lerp(pb,u)
                c+=(crest-pa.lerp(pb,.5))*math.sin(math.pi*u)**1.05
                if clavicle:c.z-=.024*sz*math.sin(math.pi*u)**1.45
                bridge.append([c+Vector((v*.016*sx,0,.003*(1-abs(v)))) for v in ((-1.,1.) if simple_vest else (-1.,0.,1.))])
            shell('Leather shoulder yoke '+side,bone,bridge,seam_leather,0. if simple_vest else .005)
            for j in (() if simple_vest else (0,2)):trim('Rolled yoke stitching',bone,[row[j] for row in bridge],.0022,leather_vest)
    elif relief:
        arcs=[list(np.linspace(-1.12,1.12,11)),list(np.linspace(math.pi-1.17,math.pi+1.17,11))]
        for i,aa in enumerate(arcs):
            shell('Formed chest panel' if i==0 else 'Formed back panel',bone,
                  [[upper(t,u) for t in aa] for u in (0,.06,.27,.52,.78,.94,1)],steel,.006,False,-1 if i==0 else 1)
            trim('Rolled neckline',bone,[upper(t,1,.004) for t in aa],.0051,bronze)
            trim('Rolled shell edge',bone,[upper(t,.035,.004) for t in aa],.0038,burnished)
        ts=[t for aa in arcs for t in aa]
    else:
        shell('01 Formed front and back cuirass',bone,rows,steel,.006,True)
        trim('02 Rolled collar rim',bone,[upper(t,1,.004) for t in ts],.0051,bronze,True)
    if not ranger:
        trim('03 Collar inset line',bone,[upper(t,.96,.005) for t in ts],.0024,burnished,True)
        for sgn in (-1,1):
            t0=math.pi*.5*sgn
            for t in (t0-.15,t0+.15):
                trim('05 Vertical side construction seam',bone,[upper(t,j/13.,.003) for j in range(1,13)],.003,shadow)
    if not relief and not vest:trim('04 Breastplate rolled lower rim',bone,[upper(t,.025,.004) for t in ts],.0040,burnished,True)
    position=[]
    for j,t in enumerate(ts):
        if not vest and j%(7 if ranger else 4)==2:position.append((upper(t,.92,.004),norm(t)))
        if not ranger and j%6==0:position.append((upper(t,.08,.004),norm(t)))
    rivets('06 Paired solid studs',bone,position,.0045,bronze)
    if articulated and not open_hem:
        # A shorter rigid chest is overlapped from the inside by a second
        # rigid band mounted on the lower torso. It is not a skinned plate.
        band_angles=list(np.linspace(1.14,math.tau-1.14,19)) if relief else [j*math.tau/24 for j in range(24)]
        def band(t,u,offset=0):
            lower=bottom(t)-(.032 if relief else .055)
            upper=bottom(t)+(.032 if relief else .048)
            z=lower+(upper-lower)*u
            return silhouette(t,z,(-.009 if u>.7 else -.002)+offset)
        shell('Articulated overlapping lower side and back band','Spine1',
              [[band(t,u) for t in band_angles] for u in (0,.1,.43,.72,1)],shadow,.0045,not relief,1 if relief else 0)
        trim('Lower plate rolled edge','Spine1',[band(t,.055,.004) for t in band_angles],.0032,bronze,not relief)
    # The waist has two overlapping independent metal lames.  They use
    # progressively lower bones; there is no continuously deforming hard plate.
    for idx,k in enumerate(('Spine1',) if paladin and refine else ('Spine1','Spine') if paladin or not ranger else ()): 
        z_high=.128 if paladin and refine else (.161-idx*.035) if ranger else (.112-idx*.050)
        def lame(t,u,offset=0):
            drop=.023*max(0.,math.cos(t))**4
            sweep=.005*math.cos(t*2)
            section=.027 if paladin and refine else .042 if ranger else .061
            return silhouette(t,z_high-((section+drop-sweep)*(1-u)),.012+idx*.005+offset)
        shell(f'1{idx} Segmented waist lame',k,[[lame(t,u) for t in ts] for u in ((0,.5,1) if ranger else (0,.13,.40,.75,1))],shadow if idx else steel,.005,True)
        trim(f'1{idx} Folded waist edge',k,[lame(t,.10,.003) for t in ts],.0034,bronze,True)
        if not ranger: rivets(f'1{idx} Waist rivets',k,[(lame(t,.27,.003),norm(t)) for j,t in enumerate(ts) if j%6==2],.004,brass_dark)
    # Curved single-shell pauldrons: the crown and two separate lames keep
    # their depth and roll. The under-arm remains open.
    probes={}
    if refine:
        for o in mesh_objects():
            if o.name in ('Cloth Trousers','Leather Shoes L','Leather Shoes R','MPFB Intact Body'):
                probes[o.name]=tree(o)[2]
    def limb_strip(name,label,p0,p1,w0,w1,h0,h1,normal,material_,thick=.004,arc=1.15,probe=None,margin=.006):
        vec=(p1-p0).normalized()
        n=(normal-vec*normal.dot(vec)).normalized()
        side=vec.cross(n).normalized()
        us=(0,.17,.48,.81,1.); angles=np.linspace(-arc,arc,9)
        def pt(u,t):
            center=p0.lerp(p1,u)
            radial=side*((w0*(1-u)+w1*u)*math.sin(t))+n*((h0*(1-u)+h1*u)*math.cos(t))
            if probe in probes:
                direction=radial.normalized()
                q,_,_,_=probes[probe].ray_cast(center+direction*(radial.length+.057),-direction,radial.length+.052)
                if q is not None:
                    radius=max(.62*radial.length,min(1.55*radial.length,(q-center).dot(direction)+margin))
                    radial=direction*radius
            return center+radial
        out=shell(name,label,[[pt(u,t) for t in angles] for u in us],material_,thick)
        # Reorient strip normals toward the outside for shin, hand and boot.
        return out
    if paladin:
        for side in ('Left','Right'):
            thigh,shin,foot=(joint(side+k) for k in ('UpLeg','Leg','Foot'))
            limb_strip(side+' articulated thigh tasset',side+'UpLeg',thigh.lerp(shin,.17 if refine else .08),thigh.lerp(shin,.55 if refine else .44),.083,.071,.100,.091,Vector((0,-1,0)),steel,probe='Cloth Trousers')
            limb_strip(side+' rigid greave',side+'Leg',shin.lerp(foot,.10),shin.lerp(foot,.76),.067,.047,.070,.052,Vector((0,-1,0)),steel,probe='Cloth Trousers')
    if guard:
        for side,sgn in (('Left',1),('Right',-1)):
            for i,z in enumerate((.159,.197,.235)):
                a=sgn*.48
                arc=np.linspace(a-.29,a+.29,7)
                shell(side+' brigandine panel '+str(i+1),'Spine1',
                      [[silhouette(t,z+d,.029 if refine else .020) for t in arc] for d in (-.015,0,.015)],steel,.0045,False,-1)
        for side in ('Left','Right'):
            p=joint(side+'Arm'); s=1 if side=='Left' else -1
            limb_strip(side+' iron shoulder bridge',side+'Shoulder',p+Vector((-s*.086,0,.023)),p+Vector((-s*.011,0,.017)),.057,.068,.057,.049,Vector((0,0,1)),steel)
    if extremity:
        # Fit the shells over existing flexible gloves/boot layer; keep joints open.
        for o in list(objects): bpy.data.objects.remove(o,do_unlink=True)
        objects.clear()
        for side in ('Left','Right'):
            if profile=='armored_gloves':
                hand=joint(side+'Hand')
                tips=[joint(side+'Hand'+name+'1') for name in ('Index','Middle','Ring','Pinky')]
                knuckle=sum(tips,Vector((0,0,0)))/len(tips)
                limb_strip(side+' hand dorsal plate',side+'Hand',hand.lerp(knuckle,.24),hand.lerp(knuckle,.82),.027,.033,.023,.020,Vector((0,0,1)),steel,probe='MPFB Intact Body',margin=.004)
                for finger in ('Index','Middle','Ring','Pinky'):
                    label=side+'Hand'+finger+'1'
                    start=joint(label);end=joint(side+'Hand'+finger+'2')
                    limb_strip(side+' '+finger+' knuckle scale',label,start.lerp(end,.19),start.lerp(end,.68),.008,.007,.012,.010,Vector((0,0,1)),shadow,.0025,.85,probe='MPFB Intact Body',margin=.0035)
            else:
                shin,heel,toe=(joint(side+k) for k in ('Leg','Foot','ToeBase'))
                donor='Leather Shoes '+side[0]
                limb_strip(side+' boot cuff plate',side+'Leg',shin.lerp(heel,.62 if refine else .77),shin.lerp(heel,.77 if refine else .90),.060,.056,.080,.074,Vector((0,-1,0)),steel,probe=donor,margin=.008)
                limb_strip(side+' armored toe cap',side+'Foot',heel.lerp(toe,.79 if refine else .54),toe.lerp(heel,-.30 if refine else -.21),.053,.048,.043,.036,Vector((0,0,1)),steel,.004,1.12,probe=donor,margin=.007)
    for side,sign in (() if extremity or guard else (('Left',1),('Right',-1))):
        p=joint(side+'Arm')
        pieces=(((.009,.105,.079,.067,side+'Arm'),) if (relief or vest) and side=='Left' else (((.015 if vest else -.022),.104,.085,.071,side+'Arm'),)) if ranger else ((-.020,.102,.092,.080,side+'Shoulder'),(.064,.154,.080,.077,side+'Arm'),(.133,.198,.071,.065,side+'Arm'))
        if clavicle or paladin:
            pieces=((-0.099,-.037,.041,.050,side+'Shoulder'),) if trim_pads and refine else ((-0.101,-.029,.049,.046,side+'Shoulder'),) if trim_pads else ((-0.11,-.033,.068,.052,side+'Shoulder'),)
        for idx,(start,end,width,rise,anchor) in enumerate(pieces):
            uvals=np.linspace(0,1,4 if simple_vest else 5 if ranger else 7);avals=np.linspace(-1.20 if clavicle else -1.63 if ranger else -1.76,1.20 if clavicle else 1.63 if ranger else 1.76,7 if simple_vest else 9 if ranger else 15)
            def scale_piece(u,a,off=0):
                curved=math.cos(a);arch=math.sin(math.pi*(.12+.80*u))
                rn=width*(.88+.17*arch)+off
                dz=(.047 if refine and paladin else .049 if clavicle else .027)+(rise+off)*curved+.009*arch-.013*u
                # Lift the medial end clear of the deltoid without pulling
                # the tip inward or changing the plate's asymmetric crown.
                length=start+(end-start)*u+(.014 if idx==0 else .007)*(1.-curved)
                return p+Vector((sign*sx*length, sx*rn*math.sin(a), sz*dz))
            shell(f'{side} pauldron {idx+1}',anchor,[[scale_piece(u,a) for a in avals] for u in uvals],steel if idx!=1 else shadow,.005)
            trim(f'{side} rolled pauldron rim {idx+1}',anchor,[scale_piece(.97,a,.003) for a in avals],.0036,bronze if idx==0 else burnished)
            if idx==0 and not simple_vest:
                trim(f'{side} pauldron crown crest',anchor,[scale_piece(u,0,.004) for u in uvals],.003,burnished)
            rivets(f'{side} shoulder bosses {idx+1}',anchor,
                   [(scale_piece(.73,a,.004),Vector((0,math.sin(a),math.cos(a)))) for a in ((-.92,.92) if ranger else (-1.22,0,1.22))],.0044,bronze)
    # Low-profile heraldry on the front dome. The small badge and thin
    # polishing lines read at game distance but do not add bulky geometry.
    def insignia(t,z,off=.009):return silhouette(t,z,off+(.012 if vest else 0.))
    if simple_vest or extremity:
        pass
    elif ranger and not paladin:
        for sign in (-1,1):
            path=[insignia(sign*.23*math.sin(math.pi*u),.217+.095*u,.006) for u in np.linspace(0,1,10)]
            trim('Raised leaf emblem',bone,path,.0019,bronze)
        trim('Leaf central ridge',bone,[insignia(0.,.224+.078*u,.008) for u in np.linspace(0,1,8)],.0014,burnished)
    else:
        for sign in (-1,1):
            pts=[insignia(sign*.31*u,.202+.045*u+.026*u*u) for u in np.linspace(0,1,9)]
            trim('Chased gilt chevron',bone,pts,.0022,bronze)
            pts=[insignia(sign*(.30+.25*u),.273+.037*u+.012*math.sin(math.pi*u)) for u in np.linspace(0,1,11)]
            trim('Chased steel line',bone,pts,.0015,burnished)
        p=insignia(0.,.233,.014)
        rivets('Heraldic central stud',bone,[(p,(0,-1,0))],.012,brass_dark)
        crown=[(x,z) for x,z in ((0,.022),(.012,0),(0,-.022),(-.012,0),(0,.022))]
        trim('Gilt lozenge border',bone,[p+Vector((x,-.003,z)) for x,z in crown[:-1]],.0020,bronze,True)
    # Combine by rigid bone, not by vertex deformation, preserving materials.
    groups={}
    for o in objects:
        label=o.name.rsplit(' @',1)[1].split('.')[0]
        groups.setdefault(label,[]).append(o)
    baked=[]
    for anchor,parts in groups.items():
        bpy.ops.object.select_all(action='DESELECT')
        for o in parts:o.select_set(True)
        o=parts[0];bpy.context.view_layer.objects.active=o
        if len(parts)>1:bpy.ops.object.join()
        o.name='Plate Armor | '+anchor
        o.data.name=o.name
        baked.append(o)
    expected={'guard_brigandine':4,'paladin_plate':(8 if refine else 9),'armored_gloves':10,'armored_boots':4}.get(profile,4 if articulated and not open_hem else 3 if ranger else 7)
    if len(baked)!=expected or any(not o.data.polygons for o in baked):raise RuntimeError('Incomplete armor profile '+profile)
    export(baked,dst)
elif mode=='upper_plate_contour':
    bpy.ops.import_scene.gltf(filepath=src)
    obj=next((o for o in mesh_objects() if o.name.split('.')[0]==cfg['cloth_name']),None)
    if obj is None:raise RuntimeError('Outer clothing surface not found')
    _,_,surf=tree(obj)
    payload=json.loads(Path(extra).read_text(encoding='utf-8'))
    result=[]
    for points in payload:
        deltas=[]; gaps=[]
        for x,y,z in points:
            def ramp(v):
                v=max(0.,min(1.,v)); return v*v*(3.-2.*v)
            h=ramp((y-1.418)/.07)*ramp((1.581-y)/.045)
            w=ramp((.172-abs(x))/.057)
            if h*w<.0001 or z<.095:
                deltas.append(0.); gaps.append(None); continue
            hits=[]
            for dx,dy in ((0.,0.),(.003,0.),(-.003,0.),(0.,.003),(0.,-.003)):
                q,_,_,_=surf.ray_cast(Vector((x+dx,-.65,y+dy)),Vector((0,1,0)),1.0)
                if q is not None:hits.append(-float(q.y))
            if not hits:
                deltas.append(0.);gaps.append(None);continue
            available=z-max(hits)
            decrease=float(min(cfg['inset_mm']/1000*h*w*ramp((z-.095)/.085),max(0.,available-.009)))
            deltas.append(decrease);gaps.append(available)
        result.append([deltas,gaps])
    Path(dst).write_text(json.dumps(result),encoding='utf8')
elif mode=='equipped_web':
    bpy.ops.import_scene.gltf(filepath=src)
    budgets=cfg.get('part_budgets',{})
    if not budgets or not all(type(v) is int and 400<=v<=12000 for v in budgets.values()):
        raise RuntimeError('Use explicit named equipment triangle caps')
    targets={o.name:o for o in bpy.context.scene.objects if o.type=='MESH' and o.name in budgets}
    if set(targets)!=set(budgets):raise RuntimeError('Required equipment not found')
    bpy.context.scene.frame_set(0)
    for name,obj in targets.items():
        arm=next(m.object for m in obj.modifiers if m.type=='ARMATURE')
        arm.animation_data_clear()
        for pb in arm.pose.bones:pb.matrix_basis.identity()
        bpy.context.view_layer.objects.active=obj
        bpy.ops.object.select_all(action='DESELECT');obj.select_set(True)
        weld=obj.modifiers.new('Join duplicate seam vertices without baking UVs','WELD')
        weld.mode='ALL';weld.merge_threshold=.00006
        bpy.ops.object.modifier_move_to_index(modifier=weld.name,index=0)
        bpy.ops.object.modifier_apply(modifier=weld.name)
        obj.data.calc_loop_triangles()
        for _ in range(4):
            count=len(obj.data.loop_triangles)
            if count<=budgets[name]:break
            f=obj.modifiers.new('Equipment web triangle cap','DECIMATE')
            f.ratio=.998*budgets[name]/count
            bpy.ops.object.modifier_move_to_index(modifier=f.name,index=0)
            bpy.ops.object.modifier_apply(modifier=f.name)
            obj.data.calc_loop_triangles()
        if len(obj.data.loop_triangles)>budgets[name]:raise RuntimeError('Could not reach equipment cap: '+name)
    bpy.ops.object.select_all(action='DESELECT')
    for obj in targets.values():
        obj.select_set(True)
        for m in obj.modifiers:
            if m.type=='ARMATURE':m.object.select_set(True)
    bpy.ops.export_scene.gltf(filepath=dst,export_format='GLB',use_selection=True,export_animations=False,
                              export_image_format='AUTO',export_normals=True,export_tangents=False,
                              export_draco_mesh_compression_enable=True,export_draco_mesh_compression_level=6,
                              export_draco_position_quantization=16,export_draco_normal_quantization=12,
                              export_draco_texcoord_quantization=14)
    # The pinned PlayCanvas renderer skips the jacket's multi-colour Draco format.
    # Export only this mesh uncompressed and graft it back without changing its vertex channels.
    jacket=targets.get('Ranger Leather Jacket')
    if jacket is not None:
        bpy.ops.object.select_all(action='DESELECT')
        jacket.select_set(True)
        next(m.object for m in jacket.modifiers if m.type=='ARMATURE').select_set(True)
        bpy.ops.export_scene.gltf(filepath=dst+'.jacket.glb',export_format='GLB',use_selection=True,
                                  export_animations=False,export_image_format='AUTO',export_normals=True,
                                  export_tangents=False,export_draco_mesh_compression_enable=False)
elif mode=='armor_autofit':
    from mathutils import Matrix
    bpy.ops.import_scene.gltf(filepath=src)
    targets=[o for o in mesh_objects() if o.name.split('.')[0] in cfg['fit_layers']]
    if not targets: raise RuntimeError('No matching outer clothing layer for armor fit')
    rig=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
    checks=[]
    donor_observed=[]
    seek_actions=bool(cfg.get('seek_actions'))
    hinge_frames={}
    hinge_binds={}
    refine=bool(cfg.get('regional_seating'))
    pose_times={}
    pose_spans={}
    scene=bpy.context.scene
    def record_pose(name):
        bpy.context.view_layer.update()
        motion={b.name:rig.matrix_world@b.matrix@b.bone.matrix_local.inverted()@rig.matrix_world.inverted() for b in rig.pose.bones}
        payload=[tree(o) for o in targets]
        checks.append((name,[t[2] for t in payload],motion))
        if cfg.get('tunic_overlay_vest'):donor_observed.append(np.asarray(payload[0][0]))
        return motion
    ad=rig.animation_data
    if ad:
        tracks=list(ad.nla_tracks)
        ad.action=None
        for track in tracks:
            if not track.strips:continue
            strip=track.strips[0]
            if seek_actions:
                ad.use_nla=False
                ad.action=strip.action
                ad.action_slot=strip.action_slot
            else:
                for other in tracks:other.mute=other!=track
            pairs=set()
            fractions=(.025,.10,.20,.30,.40,.48,.56,.64,.72,.80,.90,.975) if (cfg.get('adaptive_armor') or cfg.get('rigid_headwear_web')) else (.20,.48,.72)
            for fraction in fractions:
                lo,hi=(strip.action_frame_start,strip.action_frame_end) if seek_actions else (strip.frame_start,strip.frame_end)
                frm=lo+(hi-lo)*fraction
                scene.frame_set(math.floor(frm),subframe=frm-math.floor(frm))
                key=str(track.name)+' '+str(fraction)
                motion=record_pose(key)
                pose_times[key]=(str(track.name),fraction)
                pose_spans[str(track.name)]=(lo,hi)
                pairs.add(tuple(round(v,5) for row in motion['mixamorig:LeftArm'] for v in row))
            if seek_actions and len(pairs)<min(5,len(fractions)):
                raise RuntimeError('Mixamo action did not advance: '+str(track.name))
    rig.animation_data_clear()
    for pb in rig.pose.bones:pb.matrix_basis.identity()
    reach=cfg.get('overhead_reach',[])
    if reach:
        from mathutils import Quaternion
        arm_world=rig.matrix_world.to_quaternion()
        up_y=arm_world.inverted()@Vector((0,1,0))
        for degree in reach:
            for side,direction in (('Left',-1.),('Right',1.)):
                pb=rig.pose.bones['mixamorig:'+side+'Arm']
                rotation=pb.bone.matrix_local.to_quaternion()
                pb.matrix_basis=(rotation.inverted()@Quaternion(up_y,math.radians(degree*direction))@rotation).to_matrix().to_4x4()
            motion=record_pose('Overhead reach '+str(degree)+' deg')
            for side in ('Left','Right'):
                pb=rig.pose.bones['mixamorig:'+side+'Arm']
                h=rig.matrix_world@pb.head;t=rig.matrix_world@pb.tail
                if t.z<=h.z:raise RuntimeError('Overhead-reach probe did not raise '+side+' arm')
        for pb in rig.pose.bones:pb.matrix_basis.identity()
    fixture=cfg.get('fit_fixture')
    if fixture in ('finger_curl','ankle_flex'):
        from mathutils import Quaternion
        for degree in ((25,45,65) if fixture=='finger_curl' else (-24,18,31)):
            for side in ('Left','Right'):
                if fixture=='finger_curl':
                    for digit in ('Index','Middle','Ring','Pinky'):
                        for i in (1,2,3):
                            pb=rig.pose.bones['mixamorig:'+side+'Hand'+digit+str(i)]
                            dr=1 if side=='Left' else -1
                            axis=rig.matrix_world.to_quaternion().inverted()@Vector((0,dr,0))
                            axis=pb.bone.matrix_local.to_quaternion().inverted()@axis
                            pb.matrix_basis=Quaternion(axis,math.radians(degree*(1 if i==1 else .67))).to_matrix().to_4x4()
                else:
                    pb=rig.pose.bones['mixamorig:'+side+'Foot']
                    axis=rig.matrix_world.to_quaternion().inverted()@Vector((1,0,0))
                    axis=pb.bone.matrix_local.to_quaternion().inverted()@axis
                    pb.matrix_basis=Quaternion(axis,math.radians(degree)).to_matrix().to_4x4()
            record_pose(fixture+' '+str(degree)+' deg')
        for pb in rig.pose.bones:pb.matrix_basis.identity()
    bpy.context.view_layer.update()
    trees=[tree(o)[2] for o in targets]
    target_surfaces=dict(zip((o.name.split('.')[0] for o in targets),trees))
    old=set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=extra)
    pieces=[o for o in mesh_objects() if o not in old]
    if not pieces: raise RuntimeError('No armor pieces found')
    seed=cfg.get('rigid_headwear_seed')
    if seed is not None:
        if not cfg.get('rigid_headwear_web') or len(pieces)!=1:
            raise RuntimeError('Headwear seed requires one rigid mesh')
        piece=pieces[0]
        transform=Matrix.Translation(Vector(seed['position_m'])) @ Matrix.Scale(seed['uniform_scale'],4)
        piece.matrix_world=transform @ piece.matrix_world
        piece.name='Plate Armor | Head'
        bpy.context.view_layer.update()
    desired=float(cfg.get('clearance_mm',5))/1000
    if not .002<=desired<=.03: raise RuntimeError('Clearance must be 2 to 30 mm')
    summary={}
    fitted_meshes={}
    closefit=bool(cfg.get('cloth_follow_vest'))
    soft_skins={}
    if closefit:
        if len(targets)!=1 or cfg.get('clip_budget_pct') is None:
            raise RuntimeError('Close-fit vest needs one rigged donor outer cloth and a clipping budget')
        donor=targets[0]
        dpos,dfaces,full=tree(donor)
        dn={g.index:g.name for g in donor.vertex_groups if g.name in rig.data.bones}
        if not dn:raise RuntimeError('Outer cloth has no compatible skin weights')
        dbind=[{dn[g.group]:g.weight for g in v.groups if g.group in dn and g.weight>1e-6} for v in donor.data.vertices]
        anchor=rig.matrix_world@rig.data.bones['mixamorig:Neck'].head_local
        arms=[rig.matrix_world@rig.data.bones['mixamorig:'+side+'Arm'].head_local for side in ('Left','Right')]
        half=(arms[0]-arms[1]).length*.5
        core_ids=[i for i,f in enumerate(dfaces) if max(abs(dpos[j].x-anchor.x) for j in f)<half*1.13]
        core=BVHTree.FromPolygons(dpos,[dfaces[i] for i in core_ids],all_triangles=True)
        if not core_ids:raise RuntimeError('Could not isolate the fitted tunic torso')
        def pose_coords(points,index,w,motion):
            if not motion:return [Vector(p) for p in points]
            transforms=np.asarray([np.asarray(motion[j],dtype=float) for j in close_joint_names])
            h=np.column_stack((points,np.ones(len(points))))
            return [Vector(p) for p in np.einsum('nk,nkij,nj->ni',w,transforms[index,:,:],h)[:,:3]]
        close_joint_names=sorted(set(dn.values()))
        joint_idx={n:i for i,n in enumerate(close_joint_names)}
        if donor_observed:
            dx=[];dw=[]
            for wts in dbind:
                row=sorted(wts.items(),key=lambda x:-x[1])[:4]
                if not row:row=[(close_joint_names[0],1.)]
                z=sum(y for x,y in row)
                dx.append([joint_idx[x] for x,y in row]+[0]*(4-len(row)))
                dw.append([y/z for x,y in row]+[0.]*(4-len(row)))
            aa=np.asarray(dpos)
            dx=np.asarray(dx);dw=np.asarray(dw)
            for i,(name,_,tf) in enumerate(checks):
                if i%12 not in (3,7):continue
                pred=np.asarray(pose_coords(aa,dx,dw,tf))
                err=np.linalg.norm(pred-donor_observed[i],axis=1)*1000
                print('Wardrobe donor-check '+name+' '+str(np.quantile(err,[.5,.95,1.])),flush=True)
        def signed_sample(points):
            z=[]
            for p in points:
                p=Vector(p);q,n,_,d=full.find_nearest(p)
                z.append(d if (p-q).dot(n)>=0 else -d)
            return np.asarray(z)
    for o in pieces:
        label=o.name.removeprefix('Plate Armor | ')
        if label==o.name or 'mixamorig:'+label not in rig.data.bones:
            raise RuntimeError('Armor piece has no matching named attachment: '+o.name)
        world=o.matrix_world.copy()
        allpts=[world@v.co for v in o.data.vertices]
        o.data.calc_loop_triangles()
        if closefit and label=='Spine2':
            # Soft vest only. Fit and transfer skin from the same cloth surface;
            # the shoulder guards still use their separate rigid bind.
            if cfg.get('tunic_overlay_vest'):
                authored=np.asarray(allpts)
                mats=list(o.data.materials)
                inv=world.inverted()
                hem=float(np.quantile(authored[:,2],.09))+.008
                midz=(arms[0].z+arms[1].z)*.5
                left=float(anchor.x)
                # Clip the existing cloth triangles to a sleeveless pattern.
                # Every retained point stays on its original cloth triangle.
                def width(z):
                    u=max(0.,min(1.,(z-(midz-.19))/.18))
                    return half*(.96-.37*u)
                def lower(x):
                    return hem+.009*min(1.,(abs(x-left)/half)**2)
                def collar_v(x,y):
                    # Keep the donor's actual neckline; only cut a small V in
                    # front where it would otherwise bridge the original gap.
                    fr=(y<anchor.y-.055)
                    center=max(0.,1.-abs(x-left)/(.38*half))
                    return midz+.125-(.145*center if fr else .0)
                planes=(lambda p:p.z-lower(p.x),
                        lambda p:width(p.z)-(p.x-left),
                        lambda p:width(p.z)+(p.x-left),
                        lambda p:collar_v(p.x,p.y)-p.z)
                def clip(poly,fn):
                    out=[]
                    for a,b in zip(poly,poly[1:]+poly[:1]):
                        pa,wa=a;pb,wb=b
                        da,db=fn(pa),fn(pb)
                        if da>=0:out.append(a)
                        if (da>=0)!=(db>=0):
                            t=da/(da-db)
                            out.append((pa.lerp(pb,t),(1-t)*wa+t*wb))
                    return out
                nmat=donor.matrix_world.to_3x3().inverted().transposed()
                raw_norm=[(nmat@v.normal).normalized() for v in donor.data.vertices]
                sm={}
                for q,n in zip(dpos,raw_norm):
                    k=tuple(round(float(v),5) for v in q)
                    sm[k]=sm.get(k,Vector((0,0,0)))+n
                norm=[sm[tuple(round(float(v),5) for v in q)].normalized() for q in dpos]
                bases=[]; directions=[]; splits={}; mixes=[]; faces=[]; fmats=[]
                identity=np.eye(3)
                def index_for(q,bary,ids):
                    key=tuple(round(float(v),6) for v in q)
                    if key in splits:return splits[key]
                    n=sum((norm[k]*float(w) for k,w in zip(ids,bary)),Vector((0,0,0))).normalized()
                    radial=Vector((q.x-left,q.y-anchor.y,0))
                    if n.length<.1:
                        n=radial.normalized() if radial.length>.001 else Vector((0,0,1))
                    elif radial.length>.001:
                        # Blend into an outward shoulder direction across the yoke.
                        u=max(0.,min(1.,(q.z-(midz-.09))/.12))
                        guide=(radial.normalized()*(1-u)+Vector((0,0,1))*u).normalized()
                        n=(n*.25+guide*.75).normalized()
                    acc={}
                    for k,dw in zip(ids,bary):
                        for name,v in dbind[k].items():acc[name]=acc.get(name,0.)+float(dw)*v
                    best=sorted(acc.items(),key=lambda t:-t[1])[:4];scale=sum(w for _,w in best)
                    if scale<1e-6:raise RuntimeError('Tunic pattern point has no original skin weights')
                    best=[(joint_idx[k],w/scale) for k,w in best]
                    mixes.append(best+[(best[0][0],0.)]*(4-len(best)))
                    splits[key]=len(bases);bases.append(tuple(q));directions.append(tuple(n))
                    return splits[key]
                for ids in core_ids:
                    f=dfaces[ids];pp=[dpos[k] for k in f]
                    poly=list(zip(pp,identity))
                    for plane in planes:
                        if not poly:break
                        poly=clip(poly,plane)
                    if len(poly)<3:continue
                    marks=[index_for(q,w,f) for q,w in poly]
                    for j in range(1,len(marks)-1):
                        ix=(marks[0],marks[j],marks[j+1])
                        if len(set(ix))!=3:continue
                        ta,tb,tc=[Vector(bases[k]) for k in ix]
                        if (tb-ta).cross(tc-ta).length<1e-7:continue
                        faces.append(ix)
                        center=(ta+tb+tc)/3
                        h=(center.z-lower(center.x))/(midz+.04-hem)
                        edge=min(plane(center) for plane in planes)
                        material_name=('Oiled leather binding' if edge<.009 else ('Guard oxblood fabric' if 'Guard' in ' '.join(m.name for m in mats if m) else 'Forest leather')) if refine else 'Forest leather'
                        fmats.append(next((i for i,m in enumerate(mats) if m and m.name==material_name),0))
                if not 100<=len(faces)<=(2400 if refine else 1900):raise RuntimeError('Close-fit pattern produced an unexpected vest mesh size: '+str(len(faces)))
                mesh=bpy.data.meshes.new('Tunic-follow low-poly vest')
                mesh.from_pydata([tuple(inv@Vector(p)) for p in bases],[],faces)
                for m in mats:mesh.materials.append(m)
                for f,mi in zip(mesh.polygons,fmats):f.material_index=mi;f.use_smooth=True
                mesh.update()
                o.data=mesh
                p0=np.asarray(bases);directions=np.asarray(directions)
                index=np.asarray([[i for i,_ in row] for row in mixes],dtype=int)
                weight=np.asarray([[w for _,w in row] for row in mixes])
                rest=p0.copy()
                tri=np.asarray(faces,dtype=int)
                crest=np.zeros(len(p0))
            else:
                faces=[tuple(t.vertices) for t in o.data.loop_triangles]
                tri=np.asarray(faces,dtype=int)
                rest=np.asarray(allpts)
                bases=[]; normals=[]; mixes=[]; local_border=[]
                blend_frame=(arms[0].z+arms[1].z)*.5
                axes=[Vector((p.x-anchor.x,p.y-anchor.y,0)) for p in allpts]
                for p,ax in zip(allpts,axes):
                    radial=ax.normalized() if ax.length>.0001 else Vector((0,-1,0))
                    z=p.z
                    above=z>blend_frame-.023 and abs(p.x-anchor.x)<half*.91
                    if above:
                        ray=Vector((0,0,1))
                        q,n,i,d=core.ray_cast(p+ray*.28,-ray,.44)
                        if (q is None or abs(p.z-q.z)>.11):
                            q,n,i,d=core.find_nearest(p)
                        normal=(n*.45+ray*.55).normalized()
                    else:
                        ray=radial
                        q,n,i,d=core.ray_cast(p+ray*.23,-ray,.43)
                        if q is None or (p-q).length>.145:
                            q,n,i,d=core.find_nearest(p)
                        normal=(n*.43+radial*.57).normalized()
                    if (p-q).length>.18:raise RuntimeError('Vest and fitted tunic rest shapes are too far apart')
                    ids=dfaces[core_ids[i]]
                    uv=barycentric_transform(q,*(dpos[k] for k in ids),Vector((1,0,0)),Vector((0,1,0)),Vector((0,0,1)))
                    accum={}
                    for k,dw in zip(ids,uv):
                        for bn,v in dbind[k].items():accum[bn]=accum.get(bn,0)+max(0.,float(dw))*v
                    best=sorted(accum.items(),key=lambda t:-t[1])[:4]
                    scale=sum(w for _,w in best)
                    if scale<1e-6:raise RuntimeError('Could not interpolate a donor weight')
                    best=[(joint_idx[k],w/scale) for k,w in best]
                    mixes.append(best+[(best[0][0],0.)]*(4-len(best)))
                    bases.append(tuple(q));normals.append(tuple(normal));local_border.append(above)
                p0=np.asarray(bases); directions=np.asarray(normals)
                index=np.asarray([[i for i,_ in row] for row in mixes],dtype=int)
                weight=np.asarray([[w for _,w in row] for row in mixes])
                crest=np.asarray(local_border,dtype=float)
            def assess_soft(coords):
                a,b,c=(coords[tri[:,i]] for i in range(3))
                areas=np.linalg.norm(np.cross(b-a,c-a),axis=1)*.5
                if np.any(areas<1e-9):return None
                total=sum(areas)
                results=[]
                for name,layers,motion in [('Rest',trees,{})]+checks:
                    bvh=BVHTree.FromPolygons(pose_coords(coords,index,weight,motion),faces,all_triangles=True)
                    ids={i for layer in layers for i,_ in bvh.overlap(layer)}
                    results.append((name,float(100*sum(areas[i] for i in ids)/total),ids))
                return results,areas
            budget=float(cfg['clip_budget_pct'])
            candidates=[]
            def try_fit(coords):
                result=assess_soft(coords)
                if not result:return
                hits,areas=result
                mid=(coords[tri[:,0]]+coords[tri[:,1]]+coords[tri[:,2]])/3
                gap=signed_sample(np.concatenate((coords,mid),axis=0))
                max_pct=max(x[1] for x in hits)
                key=(max_pct>=budget,max_pct if max_pct>=budget else 0.,max(0.,float(np.median(gap)))+max(0.,float(-np.min(gap)))*.35,max_pct)
                candidates.append((key,coords,hits,gap,areas))
            # Directional clearance remains local; do not inflate the entire rig.
            for clear in ((.003,.004,.005,.006,.008,.010,.013,.016,.019) if cfg.get('tunic_overlay_vest') else (.004,.007,.010,.013,.016,.019,.022,.027)):
                for add in ((0,) if cfg.get('tunic_overlay_vest') else (0,.004)):
                    try_fit(p0+directions*(clear+crest*add)[:,None])
            if not candidates:raise RuntimeError('Close-fit mapping collapsed vest triangles')
            initial=min(candidates,key=lambda v:v[0])
            for _ in range(3 if cfg.get('tunic_overlay_vest') else 2):
                choice=min(candidates,key=lambda v:v[0])
                if not choice[0][0]:break
                heat=np.zeros(len(p0))
                for name,pct,ids in choice[2]:
                    if pct<2.:continue
                    for k in ids:
                        for j in faces[k]:heat[j]+=1.
                if not heat.max():break
                heat=np.sqrt(heat/heat.max())
                # UV/material duplicates at the same authored point move in lockstep.
                groups={}
                for j,p in enumerate(rest):groups.setdefault(tuple(np.round(p,5)),[]).append(j)
                for ids in groups.values():heat[ids]=max(heat[ids])
                for lift in (.003,.006,.009):
                    try_fit(choice[1]+directions*(lift*heat)[:,None])
            key,coords,hits,gap,areas=min(candidates,key=lambda v:v[0])
            inv=world.inverted()
            for v,p in zip(o.data.vertices,coords):v.co=inv@Vector(p)
            o.data.update()
            for ni in sorted(set(index[weight>0])):
                vg=o.vertex_groups.new(name=close_joint_names[ni])
                for j,(idx,weights) in enumerate(zip(index,weight)):
                    val=float(sum(w for k,w in zip(idx,weights) if k==ni))
                    if val>1e-6:vg.add([j],val,'REPLACE')
            o.parent=rig
            o.matrix_world=world
            mod=o.modifiers.new('Fit follows tunic motion','ARMATURE');mod.object=rig
            soft_skins[label]=(index,weight)
            fitted_meshes[label]=(coords,faces,areas,float(sum(areas)))
            old=signed_sample(rest)
            summary[label]={'binding':('sleeveless tunic surface pattern with inherited original skin weights' if cfg.get('tunic_overlay_vest') else 'nearest/radial tunic surface with interpolated original skin weights'),'before':{'median_mm':float(np.median(old)*1000)},'after':{'median_mm':float(np.median(gap)*1000),'p90_mm':float(np.quantile(gap,.9)*1000)},'pose_gate':'pass_sampled_poses' if not any(h[1] for h in hits) else 'needs_clearance_review','rest_gate':'pass_rest_samples' if hits[0][1]==0 else 'needs_clearance_review'}
            continue
        ctrs=[sum((allpts[i] for i in face.vertices),Vector((0,0,0)))/3 for face in o.data.loop_triangles]
        packed=sorted(set(tuple(round(float(x),5) for x in p) for p in allpts+ctrs))
        center=Vector(tuple((min(p[i] for p in allpts)+max(p[i] for p in allpts))/2 for i in range(3)))
        bone=rig.matrix_world@rig.data.bones['mixamorig:'+label].matrix_local
        coords=[]
        for p in packed: coords.append(Vector(p)-center)
        search=coords[::max(1,len(coords)//220)]
        shoulder=label.endswith(('Arm','Shoulder'))
        # Use the garment local to a piece for seating. A remote open hem has
        # no meaningful sign for a plate on the opposite side of the character.
        seat_trees=trees
        if refine:
            if label.startswith('Left') and 'Leather Shoes L' in target_surfaces:seat_trees=[target_surfaces['Leather Shoes L']]
            elif label.startswith('Right') and 'Leather Shoes R' in target_surfaces:seat_trees=[target_surfaces['Leather Shoes R']]
            elif label.endswith(('UpLeg','Leg')) and 'Cloth Trousers' in target_surfaces:seat_trees=[target_surfaces['Cloth Trousers']]
            elif label in ('Spine','Spine1','Spine2','LeftShoulder','RightShoulder') and 'Cloth Top' in target_surfaces:seat_trees=[target_surfaces['Cloth Top']]
        def gaps(parameters,points):
            scales=parameters[:3]; off=parameters[3:]; signed=[]
            for point in points:
                p=Vector(tuple(center[i]+point[i]*scales[i]+off[i] for i in range(3)))
                s=[]
                for bvh in seat_trees:
                    q,n,_,d=bvh.find_nearest(p)
                    if q is not None: s.append(d if (p-q).dot(n)>=0 else -d)
                if s: signed.append(min(s,key=abs) if refine else min(s))
            if not signed: raise RuntimeError('No surface distance samples')
            return np.asarray(signed)
        def metrics(g):
            return {'median_mm':round(float(np.median(g))*1000,2),'p90_mm':round(float(np.quantile(g,.9))*1000,2),
                    'deepest_sample_mm':round(float(np.min(g))*1000,2),'samples_under_minus_2mm':int(np.count_nonzero(g<-.002)),'samples':int(g.size)}
        bounds=[(.90,1.06),(.86,1.08),(.91,1.05),
                (-.029,.029) if shoulder else (-.009,.009),(-.037,.037),(-.030,.023) if shoulder else (-.014,.016)]
        if label.endswith('Shoulder') and cfg.get('overhead_reach'):bounds[3]=(-.009,.009)
        if refine and ('Hand' in label or label.endswith(('Foot','Leg'))):
            f=.018 if ('Hand' in label and not label.endswith('Hand')) else .042
            bounds=[(.80,1.11),(.80,1.11),(.82,1.10),(-f,f),(-f,f),(-f,f)]
        def score(par, pts):
            g=gaps(par,pts)
            neg=np.maximum(0., .001-g)
            loose=np.maximum(0.,g-desired)
            return float(np.mean(2.5*loose**2+65*neg**2)+10*np.max(neg)**2+.000022*sum((v-1)**2 for v in par[:3]))
        before=(1.,1.,1.,0.,0.,0.)
        best=before; value=score(best,search)
        for step in (1.,.5,.25):
            for attempt in range(3):
                improved=False
                for i,base_step in enumerate((.045,.055,.040,.012,.013,.013)):
                    for sign in (-1.,1.):
                        cand=list(best); cand[i]=max(bounds[i][0],min(bounds[i][1],cand[i]+base_step*step*sign))
                        cand=tuple(cand); val=score(cand,search)
                        if val<value-1e-10: best,value,improved=cand,val,True
                if not improved:break
        # Compare on every deduplicated vertex and triangle-centre sample, not only the search subset.
        old_g=gaps(before,coords)
        seed=best
        options=[tuple(w*x+(1-w)*y for x,y in zip(seed,before)) for w in (1.,.94,.86,.75,.64,.52,.38,.20,0.)]
        # Rigid geometry must move as a whole. Try small separate f/b and width
        # allowances before falling back to a less aggressive overall resize.
        for base in (seed,options[2],options[4]):
            for enlarge in (0.,.013,.026):
                for fwd in (-.009,-.004,0.,.004):
                    q=list(base);q[1]+=enlarge;q[4]+=fwd;options.append(tuple(q))
        faces=[tuple(t.vertices) for t in o.data.loop_triangles]
        for base in (seed,options[3],options[5],before):
            for z in (-.009,.007,.016):
                for depth in (-.016,0.,.019):
                    q=list(base);q[5]+=z;q[4]+=depth;options.append(tuple(q))
        def crossings(par, layers=trees, motion=None):
            c=[Vector(tuple(center[i]+(p[i]-center[i])*par[i]+par[i+3] for i in range(3))) for p in allpts]
            if motion is not None:c=[motion@x for x in c]
            bvh=BVHTree.FromPolygons(c,faces,all_triangles=True)
            return sum(len(bvh.overlap(layer)) for layer in layers)
        def moving(par):
            return {name:crossings(par,layers,transforms['mixamorig:'+label]) for name,layers,transforms in checks}
        ranked=[]
        for candidate in set(options):
            g=gaps(candidate,coords); cross=crossings(candidate)
            ranked.append((cross,int(np.count_nonzero(g<-.0004)),score(candidate,coords),candidate,g))
        no_cross=[x for x in ranked if x[0]==0 and x[1]==0]
        viable=sorted(no_cross or ranked,key=lambda x:(x[0],x[1],x[2]))[:18]
        base_entry=next(x for x in ranked if x[3]==before)
        if not any(x[3]==before for x in viable):viable.append(base_entry)
        moving_rank=[(moving(x[3]),x) for x in viable]
        old_motion=moving(before)
        def key(entry):
            counts,x=entry; return (x[0]!=0,max(counts.values(),default=0),sum(counts.values()),x[0],x[1],x[2])
        new_motion,chosen=min(moving_rank,key=key)
        chosen_motion=new_motion.copy()
        cross,below,_,best,new_g=chosen
        branch='pass_sampled_poses' if cross==0 and below==0 and new_motion and not any(new_motion.values()) else 'needs_clearance_review'
        old_cross=crossings(before)

        after_center=center+Vector(best[3:])
        fitted_points=[Vector(tuple(after_center[i]+(p[i]-center[i])*best[i] for i in range(3))) for p in allpts]
        adaptive=bool(cfg.get('adaptive_armor',False))
        selected=0.; hot={}; moving_hit={}; original_local=fitted_points
        if adaptive:
            # One smooth displacement field per rigid part. Both wall surfaces,
            # ribs and decorative duplicates share a field in section coordinates.
            # No face is moved or skinned independently at runtime.
            axis=0 if shoulder else 2
            uv=tuple(i for i in range(3) if i!=axis)
            hub=after_center.copy()
            if shoulder:
                head=rig.matrix_world@rig.data.bones['mixamorig:'+label].head_local
                for i in uv: hub[i]=head[i]
            fp=np.array([tuple(p) for p in fitted_points],dtype=float)
            span=max(.025,float(np.ptp(fp[:,axis])))
            hnorm=(fp[:,axis]-fp[:,axis].min())/span
            ar=fp[:,uv]-np.array([hub[i] for i in uv])
            rot=np.mod(np.arctan2(ar[:,1],ar[:,0]),math.tau)
            radius=np.linalg.norm(ar,axis=1)
            samples=[('Rest',trees,None,None)]+[(name,layers,tf['mixamorig:'+label],tf['mixamorig:'+label].inverted()) for name,layers,tf in checks]
            na,nh=(24,9)
            cap=max(.015,min(.035,float(cfg.get('contour_limit_mm',28))/1000))
            vals=np.full((nh,na),np.nan)
            for iz in range(nh):
                u=iz/(nh-1)
                for ia in range(na):
                    angle=ia*math.tau/na
                    dist=np.abs(np.angle(np.exp(1j*(rot-angle))))
                    near=(dist<.31)&(abs(hnorm-u)<.20)&(radius>.012)
                    if np.count_nonzero(near)<4:continue
                    ref=float(np.quantile(radius[near],.18))
                    vector=Vector((0,0,0)); vector[uv[0]]=math.cos(angle); vector[uv[1]]=math.sin(angle)
                    origin=hub.copy(); origin[axis]=float(fp[:,axis].min()+u*span)
                    start=origin+vector*(ref+.11)
                    peak=-1.
                    for name,layers,m,inv in samples:
                        point=m@start if m is not None else start
                        inward=(m.to_3x3()@(-vector)).normalized() if m is not None else -vector
                        for layer in layers:
                            hit,_,_,_=layer.ray_cast(point,inward,float(ref+.11))
                            if hit is None:continue
                            r=float((((inv@hit) if inv is not None else hit)-origin).dot(vector))
                            if 0.005<r<ref+.105:
                                if r>peak:peak=r
                    if peak>=0.:vals[iz,ia]=np.clip(peak+desired-ref,-cap,cap)
            # Smooth broad section changes; leave unsupported/open areas alone.
            support=np.isfinite(vals)
            sm=np.where(support,vals,0.)
            for _ in range(2):
                vp=np.pad(sm,((1,1),(0,0)),mode='edge')
                sm=(5*sm+np.roll(sm,1,axis=1)+np.roll(sm,-1,axis=1)+vp[:-2]+vp[2:])/9
                sm=np.where(support,sm,0.)
            hv=np.clip(hnorm,0,1)*(nh-1); av=rot*na/math.tau
            i0=np.minimum(np.floor(hv).astype(int),nh-2);j0=np.floor(av).astype(int)%na
            ju=(j0+1)%na;az=av-np.floor(av);hz=hv-i0
            offset=(1-hz)*((1-az)*sm[i0,j0]+az*sm[i0,ju])+hz*((1-az)*sm[i0+1,j0]+az*sm[i0+1,ju])
            offset=np.where(radius>.018,offset,0.)
            dirs=ar/np.maximum(radius[:,None],1e-6)
            motion_area_fit=bool(cfg.get('motion_area_fit')) and not shoulder and cfg.get('clip_budget_pct') is not None
            if motion_area_fit:
                tris=np.asarray(faces,dtype=int)
                frontal=np.clip(-dirs[:,1],0.,1.)
                lower=np.clip((.42-hnorm)/.42,0.,1.)**.85*(.39+.61*frontal)
                crest=np.clip((hnorm-.76)/.24,0.,1.)**1.20
            def coords_for(k,pad,lift=0.,arch=0.):
                q=fp.copy()
                sc=np.where(offset>0,offset*k+pad*np.minimum(1.,offset/.008),offset*k)
                q[:,uv]+=sc[:,None]*dirs
                if motion_area_fit:q[:,axis]+=lift*lower+arch*crest
                return [Vector(tuple(v)) for v in q]
            def assess(q):
                def at(layers,m=None):
                    c=[m@p for p in q] if m is not None else q
                    b=BVHTree.FromPolygons(c,faces,all_triangles=True)
                    return sum(len(b.overlap(layer)) for layer in layers)
                return {name:at(layers,m) for name,layers,m,_ in samples}
            def diagnostics(q,name):
                record=next(((layers,m) for title,layers,m,_ in samples if title==name),None)
                if not record:return []
                layers,m=record
                c=[m@p for p in q] if m is not None else q
                b=BVHTree.FromPolygons(c,faces,all_triangles=True)
                ii=sorted({i for layer in layers for i,j in b.overlap(layer)})
                return [[round(sum(float(q[k][j]) for k in faces[i])/3,4) for j in range(3)] for i in ii[::max(1,len(ii)//12)][:12]]
            trials=[]
            for k,pad in ((0.,0.),(.35,0.),(.62,0.),(.85,0.),(1.,0.),(.62,.006),(.85,.006),(1.,.006)):
                q=coords_for(k,pad);counts=assess(q)
                risk=(counts['Rest']!=0,max(counts.values()),sum(counts.values()),-k)
                trials.append((risk,k,pad,q,counts))
            _,selected,padding,fitted_points,moving_hit=min(trials,key=lambda row:row[0])
            if motion_area_fit:
                def areas_risk(q):
                    qq=np.array([tuple(p) for p in q])
                    p0,p1,p2=(qq[tris[:,k]] for k in range(3))
                    ww=np.linalg.norm(np.cross(p1-p0,p2-p0),axis=1)
                    whole=float(np.sum(ww))
                    samples_pct=[]
                    for name,layers,m,_ in samples:
                        pp=[m@p for p in q] if m is not None else q
                        bvh=BVHTree.FromPolygons(pp,faces,all_triangles=True)
                        hit={i for layer in layers for i,_ in bvh.overlap(layer)}
                        samples_pct.append(float(sum(ww[i] for i in hit)/whole*100))
                    return max(samples_pct),samples_pct[0]
                incumbent=areas_risk(fitted_points)
                budget=float(cfg['clip_budget_pct'])
                if incumbent[0]>=budget:
                    solutions=[]
                    for k,pad in ((selected,padding),(.62,0.),(.85,.006),(1.,.006)):
                        for lift,arch in ((0.,0.),(.008,.006),(.015,.010),(.023,.018),(.031,.021),(.031,.029),(.036,.025),(.036,.032),(.024,.033)):
                            q=coords_for(k,pad,lift,arch)
                            worst,rest=areas_risk(q)
                            score=(worst>=budget,worst if worst>=budget else 0.,lift+arch,rest,worst)
                            solutions.append((score,k,pad,q))
                    best_risk,new_k,new_pad,new_points=min(solutions,key=lambda x:x[0])
                    if areas_risk(new_points)[0]<incumbent[0]:
                        selected,padding,fitted_points=new_k,new_pad,new_points
                        moving_hit=assess(fitted_points)
            if moving_hit:
                worst=max(moving_hit,key=moving_hit.get)
                hot={'worst_pose':worst,'intersection_pairs':moving_hit[worst],
                     'rest_coordinates_blender_m':diagnostics(fitted_points,worst)}
            inv_world=world.inverted()
            for v,p in zip(o.data.vertices,fitted_points):v.co=inv_world@p
            o.data.update()
            delta=np.linalg.norm(np.array([tuple(v) for v in fitted_points])-fp,axis=1)
            cross=moving_hit.get('Rest',cross); new_motion={k:v for k,v in moving_hit.items() if k!='Rest'}
            branch='pass_sampled_poses' if checks and not any(moving_hit.values()) else 'needs_clearance_review'
            region={'grid_cells':int(np.count_nonzero(support)),'strength':selected,'max_local_change_mm':round(float(np.max(delta))*1000,2),'changed_vertices':int(np.count_nonzero(delta>.0002)),
                    'whole_piece_pose_worst_pairs':max(chosen_motion.values(),default=0),'worst_contact':hot}
            # Keep the same base matrix in the export: local geometry above
            # already incorporates the whole-piece fit and contour.
            fitted=world
            def signed(vtx):
                return np.array([min((d if (p-q).dot(n)>=0 else -d) for layer in trees for q,n,_,d in [layer.find_nearest(p)] if q is not None) for p in vtx])
            old_g=signed(allpts); new_g=signed(fitted_points)
            below=int(np.count_nonzero(new_g<-.0004))
        else:
            shift=Vector(best[3:]); fitted=Matrix.Translation(center+shift)@Matrix.Diagonal((*best[:3],1))@Matrix.Translation(-center)@world
            region=None
        if adaptive and label.endswith('Shoulder') and cfg.get('seat_clavicle'):
            from mathutils import Euler
            # Search the mounting angle/seat only; one rigid transform is
            # shared by every pad vertex, in every future frame.
            # Start from the authored shoulder position, not from a pad
            # that the general clearance search has already lifted off the body.
            pts=allpts
            fitted=world
            inv=world.inverted()
            for v,point in zip(o.data.vertices,pts):v.co=inv@point
            o.data.update()
            hub=sum(pts,Vector((0,0,0)))/len(pts)
            ar=[(pts[b]-pts[a]).cross(pts[c]-pts[a]).length*.5 for a,b,c in faces]
            total=sum(ar)
            poses=[('Rest',trees,None)]+[(name,l,tf['mixamorig:'+label]) for name,l,tf in checks]
            budget=float(cfg['clip_budget_pct'])
            def ranked_pose(ps):
                values=[]
                for name,l,tf in poses:
                    bvh=BVHTree.FromPolygons(ps if tf is None else [tf@p for p in ps],faces,all_triangles=True)
                    hit={i for layer in l for i,_ in bvh.overlap(layer)}
                    values.append(float(100*sum(ar[i] for i in hit)/total))
                return values
            def option(rot,shift):
                mat=Euler(tuple(math.radians(x) for x in rot),'XYZ').to_matrix().to_4x4()
                delta=Matrix.Translation(hub+Vector(shift))@mat@Matrix.Translation(-hub)
                q=[delta@v for v in pts]
                val=ranked_pose(q)
                g=signed(q)
                peak=max(val)
                gap=max(0.,float(np.median(g))-.022)
                # A buried pad may yield few surface crossings. Reject that as well as floating.
                if refine:
                    med=float(np.median(g)); buried=float(np.mean(g<-.002))
                    seating=max(0.,med-.016)+max(0.,.003-med)
                    key=(buried>.13,seating>.008,float(val[0])+120*buried+240*seating+.045*peak,peak)
                else:key=(val[0]>=budget,gap>0,gap,val[0],peak>=budget,peak)
                return key,delta,q,rot,shift,g,peak
            base=option((0,0,0),(0,0,0))
            keep=base
            for step in (1.,.5):
                center_rot,shift=keep[3:5];choices=[keep]
                for axis in range(3):
                    for sign in (-1.,1.):
                        cr=list(center_rot);cr[axis]=max(-25.,min(25.,cr[axis]+sign*15*step))
                        choices.append(option(cr,shift))
                for dx in ((-.014,-.007,0.,.007,.014) if refine else (-.006,0.,.006)):
                    for dy,dz in (((-.016,.009),(.016,.009),(0.,-.012),(0.,-.006),(0.,.004),(0.,.011),(0.,.017),(0.,.028)) if refine else ((-.016,.009),(.016,.009),(0.,-.012),(0.,.017),(0.,.028))):
                        sh=(max(-.010,min(.010,shift[0]+dx)),max(-.025,min(.025,shift[1]+dy)),max(-.012,min(.018,shift[2]+dz)))
                        choices.append(option(center_rot,sh))
                keep=min(choices,key=lambda row:row[0])
            if keep is not None:
                fitted=keep[1]@fitted
                new_g=keep[5]
                # Recompute the older pair-count diagnostics for the selected
                # rigid mount as well as the percentage gate below.
                def final_count(l,tf=None):
                    b=BVHTree.FromPolygons(keep[2] if tf is None else [tf@p for p in keep[2]],faces,all_triangles=True)
                    return sum(len(b.overlap(layer)) for layer in l)
                cross=final_count(trees)
                below=int(np.count_nonzero(new_g<-.0004))
                new_motion={name:final_count(l,tf) for name,l,tf in poses[1:]}
                branch='pass_sampled_poses' if not any([cross,*new_motion.values()]) else 'needs_clearance_review'
                region['clavicle_mount_refine']={'rotation_deg':list(keep[3]),'translation_mm':[round(v*1000,1) for v in keep[4]],'cloth_peak_area_before':base[6],'cloth_peak_area_after':keep[6]}
        o.matrix_world=fitted
        local=bone.inverted()@fitted
        summary[label]={'before':dict(metrics(old_g),intersection_pairs=old_cross),'after':dict(metrics(new_g),intersection_pairs=cross),'rest_gate':('pass_rest_samples' if cross==0 and below==0 else 'needs_clearance_review'),'pose_gate':branch,
                        'pose_intersection_pairs_before':old_motion,'pose_intersection_pairs_after':new_motion,'local_contour':region,'scale':list(best[:3]),'offset_mm':[round(v*1000,2) for v in best[3:]],
                        'joint_local_matrix':[list(row) for row in local]}
        if cfg.get('clip_budget_pct') is not None:
            pts=[fitted@v.co for v in o.data.vertices]
            triangles=[tuple(t.vertices) for t in o.data.loop_triangles]
            areas=[(pts[b]-pts[a]).cross(pts[c]-pts[a]).length*.5 for a,b,c in triangles]
            total=sum(areas)
            if total<=1e-10:raise RuntimeError('Armor piece has no measurable surface: '+label)
            fitted_meshes[label]=(pts,triangles,areas,total)
    bpy.context.view_layer.update()
    budget=cfg.get('clip_budget_pct')
    if budget is not None:
        poses=[('Rest',trees,{})]+checks
        measure={k:{} for k in fitted_meshes}
        if cfg.get('hinged_pads'):
            from mathutils import Quaternion
            for label in ('LeftShoulder','RightShoulder'):
                if label not in fitted_meshes:continue
                points,triangles,areas,total=fitted_meshes[label]
                bind=rig.matrix_world@rig.data.bones['mixamorig:'+label].matrix_local
                s=1 if label.startswith('Left') else -1
                # Central strap pin, near the medial edge, stays fixed to the clavicle.
                center=sum(points,Vector((0,0,0)))/len(points)
                center.x=float(np.quantile([p.x for p in points],.27 if s>0 else .73))
                hinge_binds[label]={'center':list(center),'tracks':{}}
                axis=Vector((0,1,0))
                hinge_binds[label]['axis']=list(axis)
                possibilities=list(range(-36,37,6))
                def warp(pts,angle):
                    q=Quaternion(axis,math.radians(angle*s))
                    return [center+q@(p-center) for p in pts]
                choices={}
                for name,layers,motion in poses:
                    if not motion:continue
                    others=[]
                    for k,(pts,ts,_,__) in fitted_meshes.items():
                        if k==label or k.endswith('Shoulder'):continue
                        m=motion.get('mixamorig:'+k)
                        pts=pose_coords(pts,*soft_skins[k],motion) if k in soft_skins else ([m@p for p in pts] if m is not None else pts)
                        others.append(BVHTree.FromPolygons(pts,ts,all_triangles=True))
                    tf=motion['mixamorig:'+label]; vals=[]
                    for ang in possibilities:
                        b=BVHTree.FromPolygons([tf@p for p in warp(points,ang)],triangles,all_triangles=True)
                        hit={i for layer in (*layers,*others) for i,_ in b.overlap(layer)}
                        vals.append(100*sum(areas[i] for i in hit)/total+.025*abs(ang))
                    choices[name]=vals
                selected={name:min(range(len(row)),key=row.__getitem__) for name,row in choices.items()}
                # Minimize clipping with a jump penalty; a rigid hinge must not chatter.
                for track in pose_spans:
                    names=[name for name,(clip,_) in pose_times.items() if clip==track]
                    if not names:continue
                    prior=choices[names[0]]; prev=[]
                    for name in names[1:]:
                        mapping=[min(range(len(prior)),key=lambda j:prior[j]+.018*(possibilities[i]-possibilities[j])**2) for i in range(len(prior))]
                        prior=[choices[name][i]+prior[j]+.018*(possibilities[i]-possibilities[j])**2 for i,j in enumerate(mapping)]
                        prev.append(mapping)
                    q=min(range(len(prior)),key=prior.__getitem__)
                    selected[names[-1]]=q
                    for name,mapping in zip(reversed(names[:-1]),reversed(prev)):
                        q=mapping[q];selected[name]=q
                    hinge_binds[label]['tracks'][track]=[[pose_times[name][1],s*possibilities[selected[name]]] for name in names]
                for name,i in selected.items():hinge_frames[(label,name)]=warp(points,possibilities[i]);
                summary[label]['hinge']={'max_abs_degrees':max(abs(possibilities[i]) for i in selected.values()),'tracks':hinge_binds[label]['tracks'],'rigid':True}
        for name,layers,motion in poses:
            surfaces={}
            for label,(points,triangles,areas,total) in fitted_meshes.items():
                mat=motion.get('mixamorig:'+label)
                points=hinge_frames.get((label,name),points)
                moved=pose_coords(points,*soft_skins[label],motion) if label in soft_skins else ([mat@p for p in points] if mat is not None else points)
                surfaces[label]=BVHTree.FromPolygons(moved,triangles,all_triangles=True)
            for label,bvh in surfaces.items():
                _,_,areas,total=fitted_meshes[label]
                cloth={i for layer in layers for i,_ in bvh.overlap(layer)}
                # Symmetric tests charge each triangle only once on its own piece.
                plates={other:{i for i,_ in bvh.overlap(ob)} for other,ob in surfaces.items() if other!=label}
                union=cloth.union(*plates.values())
                def pct(ids):
                    return float(100.*sum(areas[i] for i in ids)/total)
                measure[label][name]={'any_pct':pct(union),'clothing_pct':pct(cloth),
                    'armor_pct':pct(set().union(*plates.values())),
                    'against_armor_pct':{other:pct(ids) for other,ids in plates.items()}}
        for label,m in measure.items():
            worst=max(m,key=lambda name:m[name]['any_pct'])
            value=m[worst]['any_pct']
            summary[label]['clip_area']={'budget_pct':budget,'worst_sample':worst,
                'worst_pct':value,'passes_strict_budget':value<budget,'samples':m}
    print('Wardrobe armor_autofit '+json.dumps(summary,separators=(',',':')),flush=True)
    Path(dst).with_suffix('.fit.json').write_text(json.dumps(summary),encoding='utf-8')
    export(pieces+[rig] if soft_skins else pieces,dst)
    if hinge_binds:
        Path(dst).with_suffix('.hinges.json').write_text(json.dumps(hinge_binds),encoding='utf-8')
elif mode=='armor_from_reference' and cfg.get('accessory_slots'):
    from mathutils import Matrix
    bpy.ops.import_scene.gltf(filepath=src)
    rig=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
    dynamic_pouch=bool(cfg.get('fit_waist_belt') and cfg.get('waist_belt_tunic_weights') and cfg.get('pouch_follow_rail'))
    if dynamic_pouch:
        ad=rig.animation_data
        if ad is None:raise RuntimeError('Pouch rail binding requires imported base animations')
        ad.action=None
        for tr in ad.nla_tracks:tr.mute=True
        bpy.context.scene.frame_set(0)
    else:rig.animation_data_clear()
    for bone in rig.pose.bones:bone.matrix_basis.identity()
    bpy.context.view_layer.update()
    def joint(name):
        b=rig.data.bones.get('mixamorig:'+name)
        if b is None:raise RuntimeError('Missing accessory anchor '+name)
        return rig.matrix_world@b.head_local
    def cloud(obj):
        return np.asarray([tuple(obj.matrix_world@v.co) for v in obj.data.vertices],dtype=float)
    initial=mesh_objects()
    h=joint('Head'); hip=joint('Hips')
    hair=next((o for o in initial if o.name=='MPFB Hair Cap'),None)
    top=next((o for o in initial if o.name=='Cloth Top'),None)
    if hair is None or top is None:raise RuntimeError('Expected intact MPFB hair and fitted tunic')
    def import_piece(key,name):
        before=set(bpy.context.scene.objects)
        bpy.ops.import_scene.gltf(filepath=cfg['_generated_inputs'][key])
        objs=[o for o in mesh_objects() if o not in before]
        if not objs or any(not o.data.uv_layers.active for o in objs):raise RuntimeError('Expected a UV-mapped accessory')
        if not any(m and m.node_tree and any(n.type=='TEX_IMAGE' and n.image for n in m.node_tree.nodes) for o in objs for m in o.data.materials):
            raise RuntimeError('Expected a reference-painted accessory')
        bpy.ops.object.select_all(action='DESELECT')
        for o in objs:o.select_set(True)
        o=objs[0];bpy.context.view_layer.objects.active=o
        if len(objs)>1:bpy.ops.object.join()
        o.data.transform(o.matrix_world);o.parent=None;o.matrix_world=Matrix.Identity(4);o.name=name
        v=cloud(o);a,b=v.min(axis=0),v.max(axis=0)
        if np.min(b-a)<.0001:raise RuntimeError('Degenerate accessory size')
        return o,(v-a)/(b-a),b-a
    expected={'top':'cloth_cap','trousers':'belt_pouch'}
    if cfg['accessory_slots']!=expected:raise RuntimeError('Expected the two declared starter accessory inputs')
    pieces=[];report={};loop_anchors=[]
    cap,v,span=import_piece('top','Wearable | Head | Townsfolk Cloth Cap')
    nh=cloud(hair); apex=float(nh[:,2].max())
    rim=apex-float(cfg.get('cap_rim_drop_m',.091))
    crown=nh[nh[:,2]>rim-.025]
    if len(crown)<25 or not h.z-.02<rim<apex:raise RuntimeError('Cannot locate crown perimeter')
    lo,hi=np.quantile(crown,[.01,.99],axis=0)
    ease=float(cfg.get('cap_clearance_m',.009))
    if not .003<=ease<=.025:raise ValueError('Cap ease outside the supported range')
    c=(lo+hi)*.5
    width=(hi-lo)[:2]+2*ease
    height=max(apex-rim+ease,min(.15,span[2]/span[0]*width[0]))
    v[:,:2]=c[:2]+(v[:,:2]-.5)*width
    v[:,2]=rim+v[:,2]*height
    cap.data.vertices.foreach_set('co',v.ravel());cap.data.update();pieces.append(cap)
    report['cap']={'anchor':'Head','rim_m':rim,'target_xyz_m':[*map(float,width),height],'hair_mesh_preserved':True}
    pouch,v,span=import_piece('trousers','Wearable | Hips | Townsfolk Belt Pouch')
    if span[2]/span[0]<.45:raise RuntimeError('Unexpected pouch orientation; inspect source cameras')
    layers=cloud(top)
    belt_h=hip.z+float(cfg.get('pouch_belt_offset_m',.075))
    start=np.array([hip.x-float(cfg.get('pouch_side_offset_m',.132)),hip.y,belt_h])
    cloth=layers[(np.abs(layers[:,0]-start[0])<.051)&(abs(layers[:,2]-belt_h)<.070)]
    if len(cloth)<12:raise RuntimeError('No tunic at belt attachment height')
    dep=float(cfg.get('pouch_depth_m',.065));wid=float(cfg.get('pouch_width_m',.123));hei=float(cfg.get('pouch_height_m',.163))
    if not (.035<=dep<=.09 and .075<=wid<=.19 and .09<=hei<=.23):raise ValueError('Pouch dimensions outside supported range')
    # Mount the short pouch close to the front-side waistband.
    # Its rear loops overlap the attachment plane, but its bulk stays outside.
    origin=np.array([start[0],float(np.quantile(cloth[:,1],.04))-.011,belt_h])
    local=np.column_stack(((v[:,0]-.5)*wid,(v[:,1]-1)*dep,(v[:,2]-1)*hei))
    rotation=np.asarray(Matrix.Rotation(math.radians(-26),3,'Z'))
    if cfg.get('pouch_open_loop_repair'):
        # The reference shows two stitched loops, but the reconstructed rear
        # tabs have no through-channels. Bridge matching rear leather with two
        # narrow gasket-shaped straps, each retaining an open belt passage.
        from mathutils.bvhtree import BVHTree
        m=pouch.data; m.calc_loop_triangles()
        ts=[tuple(t.vertices) for t in m.loop_triangles]
        uv=m.uv_layers.active
        pu=[tuple(uv.data[k].uv.copy() for k in t.loops) for t in m.loop_triangles]
        vv=[Vector(q) for q in local];tree0=BVHTree.FromPolygons(vv,ts,all_triangles=True)
        points=[]; faces=[]; swatches=[]
        for x0 in (-.29*wid,.29*wid):
            z0=-.045
            hit,_,_,_=tree0.ray_cast(Vector((x0,.15,z0)),Vector((0,-1,0)),.3)
            if hit is None:raise RuntimeError('Cannot seat the leather loop on its rear panel')
            center_y=hit.y+.0045
            loop_anchors.append(rotation@np.array([x0,center_y,z0])+origin)
            # The stiff leather ring has a clear rectangular-oval opening
            # around 8 mm deep x 31 mm high for a flat waist belt.
            half_width=.010
            radii=((.0076,.0194),(.0043,.0158))
            start=len(points)
            for side in (-1,1):
                for ry,rz in radii:
                    for j in range(12):
                        a=2.*math.pi*j/12
                        pt=Vector((x0+side*half_width,center_y+ry*math.cos(a),z0+rz*math.sin(a)))
                        points.append(tuple(rotation@np.asarray(pt)+origin))
                        h,_,i,_=tree0.find_nearest(Vector((pt.x,hit.y,pt.z)))
                        abc=barycentric_transform(h,*(vv[k] for k in ts[i]),Vector((1,0,0)),Vector((0,1,0)),Vector((0,0,1)))
                        swatches.append(sum((pu[i][k]*abc[k] for k in range(3)),Vector((0,0))))
            for j in range(12):
                k=(j+1)%12; a=start
                faces.extend(((a+j,a+k,a+24+k,a+24+j),(a+12+k,a+12+j,a+36+j,a+36+k),
                              (a+k,a+j,a+12+j,a+12+k),(a+24+j,a+24+k,a+36+k,a+36+j)))
        mesh=bpy.data.meshes.new('Reference rear loop channels')
        mesh.from_pydata(points,[],faces);mesh.update()
        layer=mesh.uv_layers.new(name=uv.name)
        for loop in mesh.loops:layer.data[loop.index].uv=swatches[loop.vertex_index]
        mesh.materials.append(m.materials[0])
        ob=bpy.data.objects.new('Twin open belt loops',mesh);bpy.context.collection.objects.link(ob)
        if cfg.get('fit_waist_belt'):
            for j in range(2):
                group=ob.vertex_groups.new(name='Townsfolk loop bore '+str(j))
                group.add(list(range(j*48,(j+1)*48)),1.0,'REPLACE')
        # Move the equipped object outward only enough for the loop depth,
        # not a global increase in size or a change to its painted front.
        nudge=np.array([-.004,-.010,0.])
        origin+=nudge
        for vert in mesh.vertices:vert.co+=Vector(nudge)
        v=local@rotation.T+origin;pouch.data.vertices.foreach_set('co',v.ravel());pouch.data.update()
        bpy.ops.object.select_all(action='DESELECT');pouch.select_set(True);ob.select_set(True)
        bpy.context.view_layer.objects.active=pouch;bpy.ops.object.join()
        report['pouch_loop_repair']={'rear_channels':2,'nominal_clearance_mm':[8.6,31.6]}
    else:
        v=local@rotation.T+origin;pouch.data.vertices.foreach_set('co',v.ravel());pouch.data.update()
    pieces.append(pouch)
    if cfg.get('fit_waist_belt'):
        if len(loop_anchors)!=2:raise RuntimeError('Belt fit requires two measurable open pouch loops')
        belt,_,_=import_piece('boot','Wearable | Hips | Townsfolk Waist Belt')
        src_v=cloud(belt)
        def section_tree(ob, verts):
            ob.data.calc_loop_triangles()
            return BVHTree.FromPolygons([Vector(x) for x in verts],
                                       [tuple(t.vertices) for t in ob.data.loop_triangles],all_triangles=True)
        anchors=np.asarray(loop_anchors)+nudge
        bore_z=float(anchors[:,2].mean())
        waist_band=layers[abs(layers[:,2]-bore_z)<.05]
        if len(waist_band)<30:raise RuntimeError('Waist band section missing')
        waist_c=(waist_band[:,:2].max(0)+waist_band[:,:2].min(0))*.5
        tunic_tree=section_tree(top,layers)
        belt_tree=section_tree(belt,src_v)
        belt_c=(src_v.min(0)+src_v.max(0))*.5
        theta=np.linspace(-np.pi,np.pi,240,endpoint=False)
        def rays(direction):
            unit=np.array([math.cos(direction),math.sin(direction)])
            dp=Vector((*unit,0.))
            waist_hit=tunic_tree.ray_cast(Vector((*(waist_c+.6*unit),bore_z)),-dp,.65)[0]
            if waist_hit is None:raise RuntimeError('Open tunic contour at the belt plane')
            inner=belt_tree.ray_cast(Vector(belt_c),dp,2.)[0]
            outer=belt_tree.ray_cast(Vector(belt_c)+dp*2.,-dp,2.)[0]
            if inner is None or outer is None:raise RuntimeError('Waist belt does not have a complete open mid-section')
            return np.linalg.norm(np.asarray(waist_hit)[:2]-waist_c), (inner-Vector(belt_c)).dot(dp), (outer-Vector(belt_c)).dot(dp)
        table=np.asarray([rays(t) for t in theta])
        def smooth(vals):
            return (.10*np.roll(vals,-2)+.20*np.roll(vals,-1)+.4*vals+.20*np.roll(vals,1)+.10*np.roll(vals,2))
        def lookup(t,vals):
            return np.interp(t,theta,vals,period=2*np.pi)
        waist_r=smooth(table[:,0])
        target_inner=np.maximum(waist_r,table[:,0])+.0045
        bxy=src_v[:,:2]-belt_c[:2]
        tr=np.arctan2(bxy[:,1],bxy[:,0]); radius=np.linalg.norm(bxy,axis=1)
        si=lookup(tr,table[:,1]);so=lookup(tr,table[:,2])
        fill=(radius-si)/np.maximum(so-si,.007)
        # Resize the source ring around the tunic while preserving its UVs,
        # top/bottom surfaces and extra front buckle relief.
        band=np.clip(fill,-.12,1.20)*.0032
        buckle_gate=np.maximum(0.,1-np.abs(tr+np.pi/2)/.35)
        relief=.005*buckle_gate*np.clip(fill-1.,0.,1.)
        rr=lookup(tr,target_inner)+band+relief
        belt_height=float(cfg.get('waist_belt_height_m',.026))
        if not .020<=belt_height<=.028:raise ValueError('Belt height cannot fit the pouch channels')
        zz=(src_v[:,2]-belt_c[2])*belt_height/np.ptp(src_v[:,2])
        out=np.column_stack((waist_c[0]+rr*np.cos(tr),waist_c[1]+rr*np.sin(tr),bore_z+zz))
        belt.data.vertices.foreach_set('co',out.ravel());belt.data.update()
        pieces.append(belt)
        def rail(a):
            rad=lookup(a,target_inner)+.0016
            return waist_c+rad*np.array([np.cos(a),np.sin(a)])
        old_mid=anchors[:,:2].mean(0); old_ax=anchors[1,:2]-anchors[0,:2]
        old_len=np.linalg.norm(old_ax); base_angle=math.atan2(*(old_mid-waist_c)[::-1])
        aim=base_angle+math.radians(float(cfg.get('pouch_belt_slide_deg',0.)))
        best=None
        for d_ang in np.linspace(.075,.30,100):
            # The belt ends should traverse the two bores in their original order.
            a1=rail(aim-d_ang);a2=rail(aim+d_ang)
            if np.dot(a2-a1,old_ax)<0:a1,a2=a2,a1
            value=abs(np.linalg.norm(a2-a1)-old_len)
            if best is None or value<best[0]:best=(value,a1,a2,d_ang)
        mis,left,right,d_ang=best
        if mis>.003:raise RuntimeError('Cannot match loop spacing to the waist belt')
        goal=(left+right)*.5
        now=right-left
        turn=math.atan2(now[1],now[0])-math.atan2(old_ax[1],old_ax[0])
        c,s=math.cos(turn),math.sin(turn)
        r2=np.array([[c,-s],[s,c]])
        owned=cloud(pouch)
        owned[:,:2]=(owned[:,:2]-old_mid)@r2.T+goal
        # The pouch stays rigid. Only the two stitched leather loops follow
        # their local belt tangents instead of sharing the straight bore axis.
        angles=[aim-d_ang,aim+d_ang]
        if np.linalg.norm(rail(angles[0])-left)>np.linalg.norm(rail(angles[1])-left):
            angles.reverse()
        current=math.atan2((r2@rotation[:2,0])[1],(r2@rotation[:2,0])[0])
        loop_turns=[]
        for j,angle in enumerate(angles):
            group=pouch.vertex_groups['Townsfolk loop bore '+str(j)]
            ids=[v.index for v in pouch.data.vertices if any(g.group==group.index for g in v.groups)]
            if len(ids)!=48:raise RuntimeError('Cannot independently align the leather pouch loop')
            tangent=rail(angle+.025)-rail(angle-.025)
            d=(math.atan2(tangent[1],tangent[0])-current+math.pi/2.)%math.pi-math.pi/2.
            ca,sa=math.cos(d),math.sin(d)
            xy=owned[ids,:2]
            center=xy.mean(0)
            owned[ids,:2]=(xy-center)@np.array([[ca,sa],[-sa,ca]])+center
            loop_turns.append(round(math.degrees(d),2))
        report['pouch_loop_repair']['local_bore_turns_deg']=loop_turns
        # Pouch remains rigid and uses independent slot metadata.
        pouch.data.vertices.foreach_set('co',owned.ravel());pouch.data.update()
        report['waist_belt']={'anchor':'Hips','width_m':float(np.ptp(out[:,0])),
                              'depth_m':float(np.ptp(out[:,1])),
                              'height_m':belt_height,'center_z_m':bore_z,
                              'pouch_tangent_yaw_deg':math.degrees(turn),
                              'channel_spacing_error_mm':1000.*mis}
    follow=bool(cfg.get('fit_waist_belt') and cfg.get('waist_belt_tunic_weights'))
    if follow:
        # Keep transfer local to the strap. Match the tunic's deformation,
        # adding 5 mm off the cloth away from the rigid pouch contact zone.
        vv=cloud(belt); mid=(vv.min(0)+vv.max(0))*.5
        rr=vv-mid; rr[:,2]=0.
        rr/=np.maximum(np.linalg.norm(rr,axis=1)[:,None],1.e-9)
        gate=np.clip((vv[:,0]-waist_c[0]+.13)/.09,0.,1.)
        vv+=rr*(.005*gate)[:,None]
        belt.data.vertices.foreach_set('co',vv.ravel());belt.data.update()
        for group in top.vertex_groups:
            if rig.pose.bones.get(group.name) and not belt.vertex_groups.get(group.name):
                belt.vertex_groups.new(name=group.name)
        bpy.ops.object.select_all(action='DESELECT')
        belt.select_set(True);bpy.context.view_layer.objects.active=belt
        dt=belt.modifiers.new('Follow fitted tunic weights','DATA_TRANSFER')
        dt.object=top;dt.use_vert_data=True;dt.data_types_verts={'VGROUP_WEIGHTS'}
        dt.vert_mapping='POLYINTERP_NEAREST';dt.layers_vgroup_select_src='ALL';dt.layers_vgroup_select_dst='NAME'
        bpy.ops.object.modifier_apply(modifier=dt.name)
        if not all(any(q.weight>1.e-5 for q in v.groups) for v in belt.data.vertices):
            raise RuntimeError('Tunic weight transfer did not cover every leather strap vertex')
        belt.parent=rig; belt.matrix_world=Matrix.Identity(4)
        arm=belt.modifiers.new('Follow fitted tunic rig','ARMATURE');arm.object=rig
        report['waist_belt']['binding']='Cloth Top weights'
    if dynamic_pouch:
        # independent pouch loops are already aligned to the curved belt rail
        from mathutils import Matrix
        topward=[ob for ob in initial if ob.name in ('Cloth Top','Cloth Trousers','MPFB Intact Body')]
        if len(topward)!=3:raise RuntimeError('Pouch motion needs the verified fitted clothes and intact body')
        pm=topward
        ad=rig.animation_data
        scene=bpy.context.scene
        tracks=list(ad.nla_tracks)
        an=[(t,st,st.action.name) for t in tracks for st in t.strips if st.action]
        if len({q[2] for q in an})!=len(an) or not an:raise RuntimeError('Pouch motion needs uniquely named base clips')
        def mesh(o):
         e=o.evaluated_get(bpy.context.evaluated_depsgraph_get()); m=e.to_mesh()
         m.calc_loop_triangles()
         v=np.asarray([tuple(e.matrix_world@q.co) for q in m.vertices])
         t=np.asarray([tuple(q.vertices) for q in m.loop_triangles])
         e.to_mesh_clear()
         return v,t
        def tree(o):
         v,t=mesh(o);return bvh(v,t)
        def profile(o):
         v,t=mesh(o);f=v[t];area=.5*np.linalg.norm(np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0]),axis=1)
         return bvh(v,t),area
        centers=[]; keep=set()
        for i in range(2):
         group=pouch.vertex_groups['Townsfolk loop bore '+str(i)]
         loc=[v.index for v in pouch.data.vertices if any(g.group==group.index for g in v.groups)]
         if len(loc)!=48:raise RuntimeError('Pouch threading metadata lost')
         keep.update(loc);centers.append(cloud(pouch)[loc].mean(0))
        centers=np.array(centers);mid=centers.mean(0)
        vv=cloud(pouch)
        idx=[v.index for v in pouch.data.vertices if v.index not in keep and vv[v.index,2]<mid[2]-.015]
        z=mid[2]-.015
        hang=np.clip((z-vv[idx,2])/.06,0.,1.)
        vv[idx,:2]+=hang[:,None]*.007*mid[:2]/max(np.linalg.norm(mid[:2]),1.e-9)
        vv[idx,2]=z+.62*(vv[idx,2]-z)
        pouch.data.vertices.foreach_set('co',vv.ravel());pouch.data.update()
        bpy.context.view_layer.update()
        vb,tb=mesh(belt);vp,tp=mesh(pouch);pt=vp[tp]
        is_loop=np.array([all(int(z) in keep for z in row) for row in tp])
        area=.5*np.linalg.norm(np.cross(pt[:,1]-pt[:,0],pt[:,2]-pt[:,0]),axis=1)
        side=np.array([mid[0],mid[1],0.]);side/=np.linalg.norm(side)
        def support(q):
         indices=np.argsort(np.linalg.norm(vb-q,axis=1))
         seen={}; out=[]
         for i in indices:
          key=tuple(np.round(vb[i],5))
          if key in seen:continue
          seen[key]=1;out.append(i)
          if len(out)>=20:break
         return np.array(out)
        ids=[support(q) for q in centers]
        def rigid(a,b,w=None):
         if w is None:w=np.ones(len(a))
         w=w/w.sum()
         ac=w@a;bc=w@b
         H=((a-ac)*w[:,None]).T@(b-bc)
         U,_,Vt=np.linalg.svd(H);S=np.eye(3);S[-1,-1]=np.sign(np.linalg.det(U@Vt))
         R=Vt.T@S@U.T
         return R,bc-R@ac
        def bvh(v,t):return BVHTree.FromPolygons([Vector(x) for x in v],t.tolist(),all_triangles=True)
        def unit(v):return v/max(np.linalg.norm(v),1.e-9)
        def mtx(x,z):
         x=unit(x); z=unit(z-x*np.dot(x,z));return np.array([x,np.cross(z,x),z]).T
        oldax=centers[1]-centers[0]
        up=np.array([0.,0.,1.])
        old=mtx(oldax,up)
        rows=[];clips={}
        for tr,st,name in an:
         ad.action=None
         for track in tracks:track.mute=track!=tr
         if not tr:
          for pb in rig.pose.bones:pb.matrix_basis.identity()
         frames=np.linspace(st.frame_start,st.frame_end,26)
         prev=0.; series=[]
         for f in frames:
          if st and f==st.frame_end:
           f=np.nextafter(float(f),float(st.frame_start))
          scene.frame_set(math.floor(f),subframe=float(f%1));bpy.context.view_layer.update()
          pos,mtris=mesh(belt);br,bmass=profile(belt)
          a=[];z=[]
          for index,q in zip(ids,centers):
           ww=1./(.008+np.linalg.norm(vb[index]-q,axis=1))**2
           rot,loc=rigid(vb[index],pos[index],ww)
           a.append(rot@q+loc);z.append(rot@up)
          a=np.array(a);aim=a.mean(0)
          mat=mtx(a[1]-a[0],np.mean(z,0)); motion=mat@old.T
          axis=mat[:,0]
          outward=motion@side
          if np.dot(np.cross(axis,motion@(-up)),outward)<0:axis=-axis
          bodies=[tree(o) for o in pm]
          candidates=[]
          for pitch in (-8.,0.,12.,24.,36.,48.,60.,72.):
           for shift in (0.,.002):
            mod=np.array(Matrix.Rotation(math.radians(pitch),3,Vector(axis)))
            R=mod@motion
            ptgt=aim+outward*shift
            loc=ptgt-R@mid
            V=vp@R.T+loc
            P=bvh(V,tp)
            hit={int(i) for target in bodies for i,j in P.overlap(target)}
            bh={int(j) for i,j in P.overlap(br)}
            clean=100.*float(area[list(hit)].sum()/area.sum())
            loops_overlap=100.*float(area[[int(i) for i in hit if is_loop[i]]].sum()/area.sum())
            bel=100.*float(bmass[list(bh)].sum()/bmass.sum())
            score=clean+1.15*bel+.06*pitch+.12*abs(pitch-prev)+shift*1200
            candidates.append((score,pitch,shift,clean,bel,R,loc,loops_overlap))
          _,pitch,shift,pct,band,R,loc,loop_pct=min(candidates,key=lambda z:z[0]);prev=pitch
          row={'clip':name,'frame':float(f),'pouch_pct':pct,'loop_pct':loop_pct,'belt_pouch_pct':band,'pitch':pitch,'offset_mm':shift*1000,'spacing_drift_mm':1000.*abs(np.linalg.norm(a[1]-a[0])-np.linalg.norm(oldax))}
          rows.append(row);series.append({'phase':0. if not st else float((f-st.frame_start)/(st.frame_end-st.frame_start)),'R':R.tolist(),'loc':loc.tolist(),**row})
         clips[name]=series
         print('Pouch rail fit',name,'pouch',max(v['pouch_pct'] for v in series),'belt',max(v['belt_pouch_pct'] for v in series),'spacing',max(v['spacing_drift_mm'] for v in series),flush=True)
        Path(dst).with_suffix('.pouch_tracks.json').write_text(json.dumps(clips,separators=(',',':')),encoding='utf-8')
        rig.animation_data_clear()
        for pb in rig.pose.bones:pb.matrix_basis.identity()
        bpy.context.view_layer.update()

    report['pouch']={'anchor':'belt rail' if dynamic_pouch else 'Hips','target_xyz_m':[wid,dep,hei], 'belt_height_m':belt_h}
    export(pieces+[rig] if follow else pieces,dst)
    print('Wardrobe removable accessories '+json.dumps(report,separators=(',',':')),flush=True)
    sys.exit(0)
elif mode=='armor_from_reference':
    from mathutils import Matrix
    bpy.ops.import_scene.gltf(filepath=src)
    rig=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
    jacket=bool(cfg.get('flexible_jacket'))
    ad=rig.animation_data
    tracks=[(t.name,t.strips[0].action,t.strips[0].action_slot,t.strips[0].action_frame_start,t.strips[0].action_frame_end) for t in ad.nla_tracks if t.strips] if jacket and ad else []
    if jacket:
        if len(tracks)<4:raise RuntimeError('Use the existing four-clip Mixamo character for jacket QA')
        ad.action=None; ad.use_nla=False
    else:rig.animation_data_clear()
    for pb in rig.pose.bones:pb.matrix_basis.identity()
    bpy.context.view_layer.update()
    def joint(n):
        return rig.matrix_world@rig.data.bones['mixamorig:'+n].head_local
    sp,neck=joint('Spine'),joint('Neck')
    top=next(o for o in mesh_objects() if o.name=='Cloth Top')
    clothed=np.array([tuple(top.matrix_world@v.co) for v in top.data.vertices],dtype=float)
    y1=float(neck.z-sp.z);mid=sp.x
    if y1<.20:raise RuntimeError('Recognizable torso landmarks required for the fit')
    keep=clothed[(abs(clothed[:,0]-mid)<.46*(joint('LeftArm')-joint('RightArm')).length)&
                 (clothed[:,2]>sp.z+.070*y1)&(clothed[:,2]<neck.z-.14*y1)]
    if len(keep)<65:raise RuntimeError('Could not measure the existing tunic')
    before=set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=cfg['_generated_inputs']['top'])
    pieces=[o for o in mesh_objects() if o not in before]
    if not pieces:raise RuntimeError('Connect the six-view painted armor GLB')
    if not any(m and m.node_tree and any(n.type=='TEX_IMAGE' and n.image for n in m.node_tree.nodes)
               for o in pieces for m in o.data.materials):
       raise RuntimeError('The armor must carry the actual six-reference paint')
    bpy.ops.object.select_all(action='DESELECT')
    for o in pieces:o.select_set(True)
    o=pieces[0];bpy.context.view_layer.objects.active=o
    if len(pieces)>1:bpy.ops.object.join()
    o.data.transform(o.matrix_world);o.parent=None;o.matrix_world=Matrix.Identity(4)
    coords=np.array([tuple(v.co) for v in o.data.vertices],dtype=float)
    # Use the actual shape: no new surfaces, shrink-wrap, or vertex edits other
    # than a single affine size and placement transform for the whole cuirass.
    mn=coords.min(axis=0);mx=coords.max(axis=0); span=mx-mn
    if len(o.data.vertices)<100 or not np.all(span>.03*np.max(span)):raise RuntimeError('Generated armor is not a usable 3D shell')
    margin=float(cfg.get('fit_clearance_m',.010))
    al,ah=np.quantile(keep,[.012,.988],axis=0)
    ax=max(mid-al[0],ah[0]-mid)+margin
    ax*=float(cfg.get('fit_width_factor',1.00))
    if jacket:
        def clamp01(x):return max(0.,min(1.,x))
        def smooth(x): x=clamp01(x);return x*x*(3.-2.*x)
        trousers=next(o for o in mesh_objects() if o.name=='Cloth Trousers')
        hip=joint('Hips')
        knee=(joint('LeftLeg').z+joint('RightLeg').z)*.5
        waist=sp.z+.04*y1
        z0=knee+.075
        z1=neck.z+float(cfg.get('jacket_neck_offset_m',.013))
        # Locate the narrow belt section from two sided contour ranges.
        vz=(coords[:,2]-mn[2])/span[2]
        band=[]
        for u in np.linspace(.35,.60,24):
            v=coords[abs(vz-u)<.036,0]
            if len(v)>16:band.append((np.quantile(v,.97)-np.quantile(v,.03),u))
        belt=min(band)[1] if band else .47
        zs=np.interp(vz,[0,belt,1],[z0,waist,z1])
        y0=(float(al[1])+float(ah[1]))*.5
        xyz=np.column_stack((mid+(coords[:,0]-(mn[0]+mx[0])*.5)/span[0]*2*ax,
                y0+(coords[:,1]-(mn[1]+mx[1])*.5)/span[1]*(ah[1]-al[1]+2.20*margin),zs))
        if cfg.get('jacket_regional_clearance'):
            # Keep the belt fixed, add width towards the shoulder seam and hip
            # separately rather than making the whole garment baggy.
            high=np.clip((vz-.73)/.23,0,1)
            low=np.clip((belt-vz)/.19,0,1)
            high=high*high*(3-2*high);low=low*low*(3-2*low)
            xyz[:,0]=mid+(xyz[:,0]-mid)*(1.+.30*high+.20*low)
            xyz[:,1]=y0+(xyz[:,1]-y0)*(1.+.12*high+.22*low)
        pxyz=[Vector(v) for v in xyz]
        dpos,dfaces,surface=tree(top)
        _,_,lower=tree(trousers)
        # Keep the generated shell and projected paint. Add clearance only
        # where a garment ray shows the surface sits inside existing clothing.
        neutral=[]
        for p in pxyz:
            v=Vector((p.x-mid,p.y-y0,0))
            if v.length<1e-5:
                neutral.append(p);continue
            out=v.normalized()
            regional=bool(cfg.get('jacket_regional_clearance'))
            if regional:
                sources=(surface,lower) if waist-.30<p.z<waist+.03 else (surface,) if p.z>=waist+.03 else (lower,)
                contacts=[m.ray_cast(p+out*.31,-out,.57)[0] for m in sources]
                # Ignore rays into the long lateral sleeve when fitting the
                # vest torso; in the hip and tails we need the outermost contact.
                ds=[(p-q).dot(out) for q in contacts if q is not None and -.115<(p-q).dot(out)<.11]
                if ds and min(ds)<margin and p.z<z1-.008:
                    p=p+out*min(.085,margin-min(ds))
            else:
                donor_surf=surface if p.z>=waist-.08 else lower
                q,_,_,_=donor_surf.ray_cast(p+out*.27,-out,.49)
                if q is not None:
                    gap=(p-q).dot(out)
                    if -.110<gap<margin and p.z<z1-.018:
                        p=p+out*min(.051,margin-gap)
            neutral.append(p)
        if cfg.get('jacket_smooth_clearance'):
            # Diffuse clearance in welded position space, so a sleeve's
            # nearest ray cannot pull an individual UV triangle into a spike.
            positions=np.asarray(pxyz); shifts=np.asarray(neutral)-positions
            unique, inverse=np.unique(np.round(positions,6),axis=0,return_inverse=True)
            first=np.zeros((len(unique),3)); counts=np.bincount(inverse)
            np.add.at(first,inverse,shifts); first/=counts[:,None]
            adj=[set() for _ in unique]
            for face in o.data.polygons:
                ids=[int(inverse[v]) for v in face.vertices]
                for u,v in zip(ids,ids[1:]+ids[:1]):
                    if u!=v: adj[u].add(v);adj[v].add(u)
            buf=first.copy()
            for _ in range(6):
                buf=np.asarray([(first[i]*.14+buf[i]*.16+np.mean(buf[sorted(nb)],axis=0)*.70) if nb else first[i] for i,nb in enumerate(adj)])
            # Smooth only the displacement, not the reconstructed folds or slit.
            neutral=[Vector(p) for p in positions+buf[inverse]]
        if cfg.get('jacket_tunic_sections',False):
            # The tailored tunic follows the body's sleeve cross-sections.
            # Here the fitted tunic is the donor and leather stays a separate
            # shell with its original UVs, split, materials and topology.
            arm_span=abs(joint('LeftArm').x-joint('RightArm').x)*.5
            if arm_span<.08:raise RuntimeError('Cannot find the shoulder landmarks')
            jacket_clear=float(cfg.get('jacket_tunic_clearance_m',.014))
            if not .005<=jacket_clear<=.035:raise ValueError('Jacket tunic clearance must be 0.005 to 0.035 m')
            pp=np.asarray(neutral,dtype=float)
            field={}
            for sign in (-1,1):
                refs=[]
                for x in mid+sign*arm_span*np.linspace(.53,1.75,32):
                    a=clothed[(np.abs(clothed[:,0]-x)<.031)&(clothed[:,2]>neck.z-.155),1:]
                    b=pp[(np.abs(pp[:,0]-x)<.033)&(pp[:,2]>neck.z-.225),1:]
                    if min(len(a),len(b))<7:continue
                    al,ah=np.quantile(a,[.03,.97],axis=0)
                    bl,bh=np.quantile(b,[.06,.94],axis=0)
                    refs.append((x,*((al+ah)*.5),*((bl+bh)*.5)))
                field[sign]=np.array(sorted(refs))
                if len(refs)<4:raise RuntimeError('Not enough matched tunic and jacket sleeve sections')
            guided=[]
            for p in neutral:
                u=abs(p.x-mid)/arm_span
                mix=smooth((u-.55)/.62)*smooth((p.z-neck.z+.228)/.11)
                if mix<1e-6:
                    guided.append(p);continue
                rows=field[1 if p.x>mid else -1]
                ay,az,by,bz=(float(np.interp(p.x,rows[:,0],rows[:,d])) for d in range(1,5))
                q=Vector((p.x,ay,az))
                ray=Vector((0.,p.y-by,p.z-bz))
                if ray.length<.006:
                    guided.append(p);continue
                direction=ray.normalized()
                h,_,_,_=surface.ray_cast(q+direction*.28,-direction,.28)
                if h is None or (h-q).length>.15:
                    guided.append(p);continue
                radius=(h-q).length
                # Follow the tuned cloth radius. Keep a little shape from the
                # painted shell so the cap does not turn into shrink-wrapped skin.
                relief=max(0.,min(.009,(ray.length-radius)*.22))
                candidate=q+direction*(radius+jacket_clear+relief)
                dv=candidate-p
                if dv.length>.095:dv.normalize();dv*=.095
                guided.append(p+dv*mix)
            neutral=guided
        weight_points=neutral
        lift=float(cfg.get('jacket_shoulder_lift_m',0.))
        if not 0.<=lift<=.12:
            raise ValueError('The jacket shoulder lift must be between 0 and 0.12 m')
        if lift:
            # Ease both leather caps up over the shoulder, leaving the
            # neckline, chest centre, belt and skirt at the previous fit.
            arm_span=abs(joint('LeftArm').x-joint('RightArm').x)*.5
            if arm_span<.08:raise RuntimeError('Shoulder width is too small for jacket fitting')
            adjusted=[]
            for p in neutral:
                lateral=smooth((abs(p.x-mid)/arm_span-.49)/.45)
                vertical=smooth((p.z-(neck.z-.235))/.135)
                adjusted.append(p+Vector((0,0,lift*lateral*vertical)))
            neutral=adjusted
        names={g.index:g.name for g in top.vertex_groups if g.name in rig.data.bones}
        if not names:raise RuntimeError('Missing tunic weights for jacket')
        w0=[{names[g.group]:g.weight for g in v.groups if g.group in names and g.weight>1e-6} for v in top.data.vertices]
        groups={}
        for i,p in enumerate(neutral):
            q,_,j,_=surface.find_nearest(weight_points[i])
            ids=dfaces[j]
            abc=barycentric_transform(q,*(dpos[k] for k in ids),Vector((1,0,0)),Vector((0,1,0)),Vector((0,0,1)))
            acc={}
            coat=smooth((waist+.048-p.z)/max(.10,waist-z0-.070))*.94 if cfg.get('jacket_smooth_clearance') else smooth((waist+.03-p.z)/max(.10,waist-z0-.025))*.86
            for k,u in zip(ids,abc):
                for name,w in w0[k].items():acc[name]=acc.get(name,0.)+max(0.,u)*w*(1.-coat)
            # Each lower panel follows its nearest thigh with a continuous
            # center transition. The waist remains attached to the tunic.
            left=smooth(.5+(p.x-mid)/.045)
            acc['mixamorig:LeftUpLeg']=acc.get('mixamorig:LeftUpLeg',0.)+coat*left
            acc['mixamorig:RightUpLeg']=acc.get('mixamorig:RightUpLeg',0.)+coat*(1.-left)
            top4=sorted(acc.items(),key=lambda item:-item[1])[:4]
            norm=sum(w for _,w in top4)
            if norm<=1e-8:raise RuntimeError('Incomplete cloth weights')
            for name,w in top4:
                if w<=0:continue
                if name not in groups:groups[name]=o.vertex_groups.new(name=name)
                groups[name].add([i],float(w/norm),'REPLACE')
        o.data.vertices.foreach_set('co',np.asarray(neutral).ravel());o.data.update()
        o.parent=rig;o.matrix_world=Matrix.Identity(4)
        modifier=o.modifiers.new('Flexible jacket skin','ARMATURE');modifier.object=rig
        o.name='Ranger Leather Jacket'
        o.data.name='Pixal3D flexible leather jacket'
        bpy.context.view_layer.update()
        local_ease=float(cfg.get('jacket_collision_ease_m',0.))
        if not 0.<=local_ease<=.045:raise ValueError('Jacket collision ease must be 0 to 0.045 m')
        if local_ease:
            # Back-project measured garment intersections to rest coordinates.
            # Limit movement to hit patches and let their edges fade smoothly.
            rest=np.asarray(neutral,dtype=float)
            unique,inv=np.unique(np.round(rest,6),axis=0,return_inverse=True)
            _,tri,_=tree(o)
            adj=[set() for _ in unique]
            for face in tri:
                a,b,c=(int(inv[k]) for k in face)
                for i,j in ((a,b),(b,c),(c,a)):
                    if i!=j:adj[i].add(j);adj[j].add(i)
            donor_names={g.index:g.name for g in o.vertex_groups}
            weights=[[(donor_names[g.group],g.weight) for g in v.groups] for v in o.data.vertices]
            detail=[None]
            for name,action,slot,lo,hi in tracks:
                fractions=(.72,.90,.975) if 'jump' in name.lower() else (.20,.56,.80) if 'crouch' in name.lower() else (.30,.72)
                detail.extend((action,slot,lo+(hi-lo)*f) for f in fractions)
            patch_radius=float(cfg.get('jacket_collision_blend_m',0.))
            if not 0.<=patch_radius<=.065:raise ValueError('Jacket patch blend radius exceeds 0.065 m')
            if patch_radius:
                from mathutils.kdtree import KDTree
                kd=KDTree(len(unique))
                for i,p in enumerate(unique):kd.insert(Vector(p),i)
                kd.balance()
                around=[]
                for i,p in enumerate(unique):
                    near=[(j,d) for _,j,d in kd.find_range(Vector(p),patch_radius)
                          if j==i or ((unique[j,0]-mid)*(p[0]-mid)>0 or p[2]>waist)]
                    ids=np.array([j for j,d in near],dtype=int)
                    ww=np.array([(1-(d/patch_radius)**2)**3 for j,d in near])
                    around.append((ids,ww/ww.sum()))
            accum=np.zeros((len(unique),3))
            W=rig.matrix_world
            def set_pose(item):
                if item is None:
                    ad.action=None
                    for pb in rig.pose.bones:pb.matrix_basis.identity()
                else:
                    action,slot,frame=item
                    ad.action=action;ad.action_slot=slot
                    bpy.context.scene.frame_set(math.floor(frame),subframe=frame-math.floor(frame))
                bpy.context.view_layer.update()
            for iteration in range(2):
                constraints={}
                for item in detail:
                    set_pose(item)
                    world,tris,coat_tree=tree(o)
                    if tris!=tri:raise RuntimeError('Local jacket topology changed unexpectedly')
                    jac={b.name:np.asarray((W@b.matrix@b.bone.matrix_local.inverted()@W.inverted()).to_3x3())
                         for b in rig.pose.bones}
                    for target in (top,trousers):
                        donor=tree(target)[2]
                        touched={k for i,_ in coat_tree.overlap(donor) for k in tri[i]}
                        for k in sorted(touched):
                            p=world[k];q,n,_,distance=donor.find_nearest(p,.065)
                            if q is None or n is None:continue
                            gap=(p-q).dot(n)
                            # Positive gap: already clear on this side.
                            need=min(local_ease,max(0.,.006-gap))
                            if need<.001:continue
                            J=sum(w*jac[name] for name,w in weights[k])
                            u=J.T@np.asarray(n)
                            scale=np.linalg.norm(u)
                            if scale<.35:continue
                            j=int(inv[k])
                            constraints.setdefault(j,[]).append((u/scale,need/scale))
                corr=np.zeros_like(accum)
                for i,rows in constraints.items():
                    v=np.zeros(3)
                    for _ in range(2):
                        for normal,needed in rows:
                            v+=normal*max(0.,needed-v@normal)*.65
                            mag=np.linalg.norm(v)
                            if mag>local_ease:v*=local_ease/mag
                    corr[i]=v
                active=set(constraints)
                for _ in range(2):active|={j for i in active for j in adj[i]}
                smooth_corr=corr.copy()
                for _ in range(3):
                    next_corr=smooth_corr.copy()
                    for i in active:
                        if adj[i]:
                            next_corr[i]=.58*corr[i]+.42*np.mean(smooth_corr[sorted(adj[i])],axis=0)
                    smooth_corr=next_corr
                if patch_radius:
                    # A position-space blend keeps duplicated UV edges
                    # coherent and avoids sharp dents from individual hits.
                    for _ in range(2):
                        smooth_corr=np.asarray([ww@smooth_corr[ii] for ii,ww in around])
                accum+=smooth_corr
                mag=np.maximum(np.linalg.norm(accum,axis=1),local_ease)
                accum*=local_ease/mag[:,None]
                set_pose(None)
                o.data.vertices.foreach_set('co',(rest+accum[inv]).ravel());o.data.update()
                bpy.context.view_layer.update()
            print('Wardrobe local collision ease: '+json.dumps({
                'moved_welded_vertices':int(np.count_nonzero(np.linalg.norm(accum,axis=1)>.001)),
                'welded_vertices':len(unique),'max_displacement_m':float(np.max(np.linalg.norm(accum,axis=1))) }),flush=True)
        if cfg.get('jacket_underarm_panels',False):
            # The marked orange areas are openings, not merely intersections.
            # Add two small tunic-following leather panels into the jacket
            # object; do not close the arm exits or modify the base tunic.
            panel_clear=float(cfg.get('jacket_underarm_clearance_m',.014))
            if not .006<=panel_clear<=.026:raise ValueError('Underarm panel clearance outside limits')
            rests,faces,leather=tree(o)
            tmesh=o.data;tmesh.calc_loop_triangles()
            src_uv=tmesh.uv_layers.active
            if not src_uv or not tmesh.materials:raise RuntimeError('Painted jacket UVs required for panel repair')
            uvs=[tuple(src_uv.data[k].uv.copy() for k in t.loops) for t in tmesh.loop_triangles]
            weights_by_group={g.index:g.name for g in top.vertex_groups}
            patches=[]
            for sign in (-1,1):
                arm=abs(joint('LeftArm' if sign>0 else 'RightArm').x-mid)
                neck_z=neck.z
                bm=bmesh.new();bm.from_mesh(top.data)
                bmesh.ops.transform(bm,matrix=top.matrix_world,verts=list(bm.verts))
                bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=.00004)
                def clip(co,n):
                    bmesh.ops.bisect_plane(bm,geom=[*bm.verts,*bm.edges,*bm.faces],
                        dist=.000001,plane_co=co,plane_no=n,clear_inner=True)
                clip((mid+sign*.61*arm,0,0),(sign,0,0))
                clip((mid+sign*1.20*arm,0,0),(-sign,0,0))
                clip((0,y0-.111,0),(0,1,0))
                clip((0,y0+.102,0),(0,-1,0))
                clip((0,0,neck_z-.168),(0,0,1))
                clip((0,0,neck_z-.040),(0,0,-1))
                orphan=[v for v in bm.verts if not v.link_faces]
                if orphan:bmesh.ops.delete(bm,geom=orphan,context='VERTS')
                if len(bm.faces)<15:raise RuntimeError('No usable tunic underarm surface')
                bm.normal_update()
                for v in bm.verts:
                    v.co+=v.normal*panel_clear+Vector((sign*.002,0,0))
                bmesh.ops.triangulate(bm,faces=list(bm.faces))
                layer=bm.loops.layers.uv.get(src_uv.name) or bm.loops.layers.uv.new(src_uv.name)
                for f in bm.faces:
                    f.material_index=0;f.smooth=True
                    for loop in f.loops:
                        p=loop.vert.co
                        # Borrow the adjacent side leather rather than tunic
                        # orange or the chest strap. Keep a common UV per seam.
                        query=Vector((p.x,p.y,p.z-.048))
                        h,_,i,_=leather.find_nearest(query)
                        abc=barycentric_transform(h,*(rests[k] for k in faces[i]),Vector((1,0,0)),Vector((0,1,0)),Vector((0,0,1)))
                        loop[layer].uv=sum((uvs[i][k]*abc[k] for k in range(3)),Vector((0,0)))
                mesh=bpy.data.meshes.new('Leather underarm repair')
                bm.to_mesh(mesh);bm.free();mesh.materials.clear();mesh.materials.append(tmesh.materials[0])
                mesh.uv_layers.active=mesh.uv_layers.get(src_uv.name)
                ob=bpy.data.objects.new('Fitted leather underarm panel',mesh)
                bpy.context.collection.objects.link(ob)
                for g in top.vertex_groups:ob.vertex_groups.new(name=weights_by_group[g.index])
                patches.append(ob)
            bpy.ops.object.select_all(action='DESELECT')
            for ob in [o,*patches]:ob.select_set(True)
            bpy.context.view_layer.objects.active=o
            bpy.ops.object.join()
            bpy.context.view_layer.update()
            print('Wardrobe fitted leather underarm mesh patches',flush=True)
        x,tri,_=tree(o)
        areas=[(x[b]-x[a]).cross(x[c]-x[a]).length*.5 for a,b,c in tri]
        total=sum(areas);samples=[]
        def measure(name):
            bpy.context.view_layer.update()
            coords,tris,cur=tree(o)
            if tris!=tri or total<1e-8:raise RuntimeError('Unstable jacket topology')
            hits=set()
            for layer in (top,trousers):
                other=tree(layer)[2]
                hits.update(i for i,_ in cur.overlap(other))
            taillist=[i for i,t in enumerate(tri) if max(x[k].z for k in t)<waist]
            tailarea=sum(areas[j] for j in taillist)
            samples.append({'pose':name,'contact_pct':100.*sum(areas[k] for k in hits)/total,
                            'tail_contact_pct':100.*sum(areas[k] for k in taillist if k in hits)/max(tailarea,1e-12)})
        measure('Rest')
        for name,action,slot,lo,hi in tracks:
            ad.action=action;ad.action_slot=slot
            for f in (.025,.10,.20,.30,.40,.48,.56,.64,.72,.80,.90,.975):
                frame=lo+(hi-lo)*f
                bpy.context.scene.frame_set(math.floor(frame),subframe=frame-math.floor(frame))
                measure(name+' '+str(f))
        rig.animation_data_clear()
        for pb in rig.pose.bones:pb.matrix_basis.identity()
        bpy.context.view_layer.update()
        report={'jacket_faces':len(tri),'fitted_height_m':z1-z0,'belt_reference_fraction':float(belt),
                'metric':'rest triangle area intersecting the original tunic or trousers, not penetration depth',
                'samples':samples,'worst':max(samples,key=lambda x:x['contact_pct']),
                'worst_tails':max(samples,key=lambda x:x['tail_contact_pct'])}
        print('Wardrobe Jacket Fit Report '+json.dumps(report,separators=(',',':')),flush=True)
        Path(dst).with_suffix('.jacket.json').write_text(json.dumps(report),encoding='utf-8')
        export([o,rig],dst)
        sys.exit(0)
    z0=sp.z+.10*y1
    z1=neck.z+.020*y1
    tl=np.array([mid-ax,float(al[1])-1.05*margin,z0])
    th=np.array([mid+ax,float(ah[1])+1.15*margin,z1])
    xyz=tl+(coords-mn)/span*(th-tl)
    o.data.vertices.foreach_set('co',xyz.ravel())
    o.data.update()
    o.name='Plate Armor | Spine2'
    o.data.name='Reference reconstructed and painted cuirass'
    print('Wardrobe image-derived armor whole-piece fit: '+str({'source_faces':len(o.data.polygons),'bounds_m':(np.round(tl,4).tolist(),np.round(th,4).tolist()),'fit_clearance_m':margin}),flush=True)
    export([o],dst)
else:
    raise RuntimeError('Unknown wardrobe mode')
"""
def _compact_opaque_web_colors(raw, *, belt_web_normal=False):
    # Keep current UVs and resolution. Only encode opaque base color; normals,
    # roughness maps, animation and Draco mesh bytes remain exactly as exported.
    import struct
    from PIL import Image
    doc=_doc(raw)
    n=struct.unpack_from('<I',raw,12)[0]; start=20+n
    ln,kind=struct.unpack_from('<I4s',raw,start)
    if kind!=b'BIN\x00' or start+8+ln!=len(raw) or len(doc.get('buffers',[]))!=1:
        raise ValueError('Unexpected Blender GLB buffer layout')
    original=memoryview(raw)[start+8:start+8+ln]
    texture=doc.get('textures',[])
    imgs=doc.get('images',[])
    views=doc.get('bufferViews',[])
    retain=set(); allowed=set()
    def source(entry):
        i=entry.get('index')
        if not isinstance(i,int) or i<0 or i>=len(texture):return None
        return texture[i].get('source')
    def examine(tree):
        if isinstance(tree,dict):
            for key,v in tree.items():
                if isinstance(v,dict) and key.lower().endswith('texture'):
                    q=source(v)
                    if q is not None:retain.add(q)
                examine(v)
        elif isinstance(tree,list):
            for x in tree:examine(x)
    for mat in doc.get('materials',[]):
        pbr=mat.get('pbrMetallicRoughness',{})
        for key,v in mat.items():
            if key!='pbrMetallicRoughness':examine({key:v})
        for key,v in pbr.items():
            if key=='baseColorTexture' and mat.get('alphaMode','OPAQUE')=='OPAQUE':
                q=source(v)
                if q is not None:allowed.add(q)
            else:examine({key:v})
    replacements={}
    for i in sorted(allowed-retain):
        im=imgs[i]
        if im.get('mimeType')!='image/png' or not isinstance(im.get('bufferView'),int):continue
        pos=im['bufferView']
        if sum(1 for x in imgs if x.get('bufferView')==pos)!=1:continue
        v=views[pos]; o=v.get('byteOffset',0); length=v['byteLength']
        with Image.open(BytesIO(original[o:o+length])) as image:
            out=BytesIO()
            quality=95 if max(image.size)>=2048 else 93
            image.convert('RGB').save(out,format='JPEG',quality=quality,subsampling=0,optimize=True)
            payload=out.getvalue()
        if len(payload)+4<length:
            im['mimeType']='image/jpeg';replacements[pos]=payload
    if belt_web_normal:
        material_ids=set()
        for node in doc.get('nodes',[]):
            if node.get('name')=='Wearable | Hips | Townsfolk Waist Belt' and 'mesh' in node:
                for prim in doc['meshes'][node['mesh']]['primitives']:
                    if 'material' in prim:material_ids.add(prim['material'])
        mats=doc.get('materials',[])
        for m in material_ids:
            i=source(mats[m].get('normalTexture',{}))
            if i is None:continue
            if any(source(other.get('normalTexture',{}))==i for j,other in enumerate(mats) if j!=m):continue
            im=imgs[i]; pos=im.get('bufferView')
            if im.get('mimeType')!='image/png' or not isinstance(pos,int):continue
            if sum(1 for x in imgs if x.get('bufferView')==pos)!=1:continue
            v=views[pos]; o=v.get('byteOffset',0); length=v['byteLength']
            with Image.open(BytesIO(original[o:o+length])) as image:
                if max(image.size)<=512:continue
                import numpy as np
                rgb=np.asarray(image.convert('RGB').resize((512,512),Image.Resampling.BOX),np.float32)/127.5-1.
                rgb/=np.maximum(np.linalg.norm(rgb,axis=-1,keepdims=True),1.e-5)
                out=BytesIO()
                Image.fromarray(np.clip(np.rint((rgb+1.)*127.5),0,255).astype(np.uint8)).save(out,format='PNG',optimize=True)
                payload=out.getvalue()
            if len(payload)+4<length:
                replacements[pos]=payload
                print('Waist belt web-only normal: 512px; saved '+str(length-len(payload))+' bytes',flush=True)
    if not replacements:return raw
    binary=bytearray()
    for i,v in enumerate(views):
        if v.get('buffer',0)!=0:raise ValueError('Unexpected additional buffer')
        o=v.get('byteOffset',0);length=v['byteLength']
        if o<0 or o+length>len(original):raise ValueError('Invalid Blender buffer view')
        binary.extend(b'\x00'*((-len(binary))%4))
        data=replacements.get(i)
        if data is None:data=original[o:o+length]
        v['byteOffset']=len(binary);v['byteLength']=len(data);binary.extend(data)
    binary.extend(b'\x00'*((-len(binary))%4));doc['buffers'][0]['byteLength']=len(binary)
    payload=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode('utf8');payload+=b' '*((-len(payload))%4)
    result=struct.pack('<4sII',b'glTF',2,28+len(payload)+len(binary))+struct.pack('<I4s',len(payload),b'JSON')+payload+struct.pack('<I4s',len(binary),b'BIN\x00')+binary
    print(f'Wardrobe web opaque base color encodes: {len(replacements)}, saved {len(raw)-len(result)} bytes',flush=True)
    return result



def _parent_skinned_layer_to_donor(doc, layer_id, donor_id):
    nodes=doc['nodes']
    layer,donor=nodes[layer_id],nodes[donor_id]
    if 'skin' not in layer or layer['skin']!=donor.get('skin'):
        raise RuntimeError('Skinned layer and outer garment must share the same verified skin')
    parents={j:i for i,n in enumerate(nodes) for j in n.get('children',[])}
    donor_parent=parents.get(donor_id)
    old_parent=parents.get(layer_id)
    if old_parent is not None and old_parent!=donor_parent:
        nodes[old_parent]['children'].remove(layer_id)
    for scene in doc['scenes']:
        roots=scene.get('nodes',[])
        if donor_parent is not None and layer_id in roots:roots.remove(layer_id)
        if donor_parent is None and donor_id in roots and layer_id not in roots:roots.append(layer_id)
    if donor_parent is not None:
        children=nodes[donor_parent].setdefault('children',[])
        if layer_id not in children:children.append(layer_id)
    # Use the donor's local node transform. Both geometry streams are
    # already in the common mesh bind space; do not translate vertices.
    for key in ('matrix','translation','rotation','scale'):
        layer.pop(key,None)
        if key in donor:layer[key]=donor[key]
    return donor_parent


def _correct_saved_soft_armor_attachment(base, fitted, donor_name):
    import struct
    original=_doc(base); doc=_doc(fitted)
    def binary(glb):
        end=20+int.from_bytes(glb[12:16],'little')
        if glb[end+4:end+8]!=b'BIN\0':raise RuntimeError('Expected embedded GLB')
        return glb[end:]
    saved=binary(fitted)
    if (not saved[8:].startswith(binary(base)[8:]) or any(doc.get(k)!=original.get(k) for k in ('skins','animations','images','textures'))):
        raise RuntimeError('Saved close-fit GLB does not match the selected rigged character')
    layers=[i for i,n in enumerate(doc['nodes']) if n.get('name')=='Plate Armor | Spine2' and n.get('extras',{}).get('armor') and 'skin' in n]
    donors=[i for i,n in enumerate(doc['nodes']) if n.get('name')==donor_name and 'skin' in n]
    if len(layers)!=1 or len(donors)!=1:raise RuntimeError('Select the saved skinned vest and its matching donor')
    parent=_parent_skinned_layer_to_donor(doc,layers[0],donors[0])
    payload=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode()
    payload+=b' '*((-len(payload))%4)
    return (struct.pack('<4sII',b'glTF',2,20+len(payload)+len(saved))+struct.pack('<I4s',len(payload),b'JSON')+payload+saved,
            doc['nodes'][parent]['name'] if parent is not None else 'scene root')


def _attach_rigid_upper_armor(raw, armor_glb, generated=False, compact=False, catalog=False, cloth_follow=False, hinges=None, jacket=False, accessories=False, pouch_tracks=None, rigid_headwear_web=False):
    """Append only new armor mesh buffers and bone-child nodes to the verified GLB."""
    import math, struct
    import numpy as np

    def chunks(g):
        d=_doc(g)
        off=20+int.from_bytes(g[12:16],'little')
        if g[off+4:off+8]!=b'BIN\x00':
            raise RuntimeError('Expected the single embedded GLB buffer')
        n=int.from_bytes(g[off:off+4],'little')
        return d,g[off+8:off+8+n]

    def transform(n):
        if 'matrix' in n:
            return np.asarray(n['matrix'],dtype=float).reshape((4,4),order='F')
        x,y,z,w=n.get('rotation',[0,0,0,1])
        t=np.eye(4)
        t[:3,:3]=((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)),
                  (2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)),
                  (2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)))
        t[:3,:3]=t[:3,:3]@np.diag(n.get('scale',[1,1,1]))
        t[:3,3]=n.get('translation',[0,0,0])
        return t

    d,base=chunks(raw); m,add=chunks(armor_glb)
    if (len(d.get('buffers',[]))!=1 or len(m.get('buffers',[]))!=1 or
            m.get('animations') or (m.get('skins') and not cloth_follow) or m.get('extensionsUsed') or (not generated and not catalog and m.get('textures'))):
        raise RuntimeError('Unexpected armor patch format')
    if not d.get('skins') or (not catalog and len(d.get('animations',[]))!=4):
        raise RuntimeError('Use the verified four-clip character as armor trial input')
    main=d['nodes']
    parents={child:i for i,n in enumerate(main) for child in n.get('children',[])}
    def bind(i):
        n=transform(main[i])
        return bind(parents[i])@n if i in parents else n
    bones={n.get('name','')[10:]:i for i,n in enumerate(main) if n.get('name','').startswith('mixamorig:')}
    bias={k:len(d.setdefault(k,[])) for k in ('bufferViews','accessors','materials','meshes','images','textures','samplers')}
    if cloth_follow:
        donor=next((n for n in main if 'skin' in n and n.get('name')=='Cloth Top'),None)
        if donor is None:raise RuntimeError('Verified rig has no matching tunic skin')
        skin_id=donor['skin']; uskin=d['skins'][skin_id]
        mapping={main[j]['name']:i for i,j in enumerate(uskin['joints'])}
        add=bytearray(add)
        seen=set()
        for n in m['nodes']:
            if 'mesh' not in n or 'skin' not in n:continue
            expected_soft=('Wearable | Hips | Townsfolk Waist Belt' if accessories else ('Ranger Leather Jacket' if jacket else 'Plate Armor | Spine2'))
            if n.get('name')!=expected_soft or not np.allclose(transform(n),np.eye(4),atol=1e-4):
                raise RuntimeError('Unexpected skinned armor bind transform')
            srcskin=m['skins'][n['skin']]
            lookup=[mapping.get(m['nodes'][j]['name'],-1) for j in srcskin['joints']]
            for p in m['meshes'][n['mesh']]['primitives']:
                a_id=p['attributes']['JOINTS_0']
                if a_id in seen:continue
                seen.add(a_id)
                a=m['accessors'][a_id];v=m['bufferViews'][a['bufferView']]
                dtype={5121:'u1',5123:'<u2'}[a['componentType']]
                size=np.dtype(dtype).itemsize
                ary=np.ndarray((a['count'],4),dtype=dtype,buffer=add,
                    offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',4*size),size))
                assert ary.max()<len(lookup)
                remap=np.asarray(lookup)[ary]
                if np.any(remap<0):raise RuntimeError('Cloth weight references a foreign rig joint')
                ary[:]=remap
        if not seen:raise RuntimeError('No skinned vest weights in export')
        add=bytes(add)
    cursor=len(base)
    for v in m['bufferViews']:
        if v.get('buffer',0)!=0 or 'extensions' in v:
            raise RuntimeError('The rigid mesh uses an unsupported buffer extension')
        v['byteOffset']=cursor+v.get('byteOffset',0)
    for a in m['accessors']:
        if 'sparse' in a or 'bufferView' not in a:
            raise RuntimeError('The rigid mesh has a sparse accessor')
        a['bufferView']+=bias['bufferViews']
    for me in m['meshes']:
        for p in me['primitives']:
            if 'extensions' in p or 'targets' in p:
                raise RuntimeError('Unsupported rigid mesh primitive')
            p['attributes']={name:id_+bias['accessors'] for name,id_ in p['attributes'].items()}
            p['indices']+=bias['accessors']
            p['material']+=bias['materials']
    for i in m.get('images',[]):
        if 'bufferView' not in i:raise RuntimeError('Generated armor must embed its painted texture')
        i['bufferView']+=bias['bufferViews']
    for t in m.get('textures',[]):
        t['source']+=bias['images']
        if 'sampler' in t:t['sampler']+=bias['samplers']
    def map_textures(node):
        if not isinstance(node,dict):return
        for k,val in node.items():
            if k.endswith('Texture') and isinstance(val,dict) and 'index' in val:
                val['index']+=bias['textures']
            else:map_textures(val)
    for mat in m['materials']:map_textures(mat)
    for k in bias:d[k].extend(m.get(k,[]))
    added={}
    driven={}
    pouch_node=None
    for node in m['nodes']:
        if 'mesh' not in node:continue
        name=node['name']; label=name.removeprefix('Plate Armor | ')
        if rigid_headwear_web and label!='Head':raise RuntimeError('Headwear export accepts a single rigid Head attachment')
        if jacket and name=='Ranger Leather Jacket' and 'skin' in node:label='Spine2'
        if accessories:
            parts=name.split(' | ',2)
            if len(parts)!=3 or parts[0]!='Wearable' or parts[1] not in ('Head','Hips'):
                raise RuntimeError('Unexpected removable item '+name)
            label=parts[1];name=parts[2]
            slot={'Townsfolk Cloth Cap':('Head','headwear'),'Townsfolk Belt Pouch':('Hips','belt_pouch'),'Townsfolk Waist Belt':('Hips','waist_belt')}.get(name)
            if slot is None or slot[0]!=label or slot[1] in added:raise RuntimeError('Unexpected or duplicated wearable slot '+name)
        if label==name or label not in bones or node.get('children'):
            raise RuntimeError('Missing rigid armor joint for '+name)
        if cloth_follow and 'skin' in node:
            idx=len(main)
            info={'slot':slot[1],'removable':True,'fit':'Flexible leather belt follows tunic weights'} if accessories else {'fit':'Flexible generated jacket' if jacket else 'Tunic-follow fitted vest','armor':not jacket}
            main.append({'name':name,'mesh':bias['meshes']+node['mesh'],'skin':skin_id,'extras':info})
            _parent_skinned_layer_to_donor(d,idx,main.index(donor))
        elif pouch_tracks and accessories and name=='Townsfolk Belt Pouch':
            if not np.allclose(transform(node),np.eye(4),atol=1.e-5) or len(d['scenes'])!=1:
                raise RuntimeError('Rigid pouch animation needs a baked mesh in the character scene frame')
            pouch_node=len(main)
            d['scenes'][0]['nodes'].append(pouch_node)
            main.append({'name':name,'mesh':bias['meshes']+node['mesh'],'translation':[0.,0.,0.],
                         'rotation':[0.,0.,0.,1.],'extras':{'slot':'belt_pouch','removable':True,'fit':'Rigid two-loop belt anchor'}})
        else:
            b=bones[label]
            local=np.linalg.inv(bind(b))@transform(node)
            main[b].setdefault('children',[]).append(len(main))
            if hinges and label in hinges:
                h=hinges[label]; x,y,z=h['center']; hidx=len(main)
                # Blender local Z-up to GLTF local Y-up.
                c=(np.linalg.inv(bind(b))@np.asarray([x,z,-y,1.]))[:3]; local[:3,3]-=c
                main.append({'name':'Plate Hinge | '+label,'translation':c.tolist(),'children':[hidx+1]})
                driven[label]=hidx
            main.append({'name':name,'mesh':bias['meshes']+node['mesh'],
                         'matrix':local.flatten(order='F').tolist(),
                         'extras':({'slot':slot[1],'removable':True}
                                   if accessories else {'slot':'headwear','removable':True,'fit':'Rigid Head attachment'}
                                   if rigid_headwear_web else {'fit':'Whole piece scale, no shrink-wrap','armor':True})})
        added[slot[1] if accessories else label]=sum(m['accessors'][p['indices']-bias['accessors']]['count']//3 for p in m['meshes'][node['mesh']]['primitives'])
    if (catalog and (not added or len(added)!=sum('mesh' in n for n in m['nodes']))) or (not catalog and set(added)!=({'Spine2'} if generated else {'Spine2','LeftArm','RightArm'} if compact else {'Spine','Spine1','Spine2','LeftArm','RightArm','LeftShoulder','RightShoulder'})):
        raise RuntimeError('Unexpected rigid armor attachment set')
    if accessories and set(added) not in ({'headwear','belt_pouch'},{'headwear','belt_pouch','waist_belt'}):raise RuntimeError('Incomplete fitted wearable set')
    out=base+add; out+=b'\x00'*((-len(out))%4)
    if pouch_tracks and pouch_node is None:raise RuntimeError('Pouch motion has no rigid accessory target')
    if driven or pouch_tracks:
        out=bytearray(out)
        def accessor(data,kind):
            ary=np.asarray(data,dtype='<f4'); i=len(d['bufferViews'])
            d['bufferViews'].append({'buffer':0,'byteOffset':len(out),'byteLength':ary.nbytes})
            out.extend(ary.tobytes()); a={'bufferView':i,'componentType':5126,'count':len(ary),'type':kind}
            if kind=='SCALAR':a.update(min=[float(ary[0])],max=[float(ary[-1])])
            d['accessors'].append(a);return len(d['accessors'])-1
        for animation in d.get('animations',[]):
            clip=animation['name']; seqs=[d['accessors'][s['input']] for s in animation['samplers']]
            lo=min(v['min'][0] for v in seqs); hi=max(v['max'][0] for v in seqs)
            for label,node in driven.items():
                h=hinges[label]; samples=h['tracks'].get(clip)
                if not samples:raise RuntimeError('Could not map exact hinge clip '+clip)
                x,y,z=h['axis']; k=bones[label]
                axis=np.linalg.solve(bind(k)[:3,:3],np.asarray([x,z,-y])); axis=axis/np.linalg.norm(axis)
                seq=[[0.,samples[0][1]],*samples,[1.,samples[-1][1]]]
                ts=[lo+u*(hi-lo) for u,_ in seq]; qs=[]
                for _,angle in seq:
                    rad=math.radians(angle)*.5; sn=math.sin(rad)
                    qs.append([*(v*sn for v in axis),math.cos(rad)])
                i=len(animation['samplers']); animation['samplers'].append({'input':accessor(ts,'SCALAR'),'output':accessor(qs,'VEC4'),'interpolation':'LINEAR'})
                animation['channels'].append({'sampler':i,'target':{'node':node,'path':'rotation'}})
            if pouch_tracks:
                from scipy.spatial.transform import Rotation
                series=pouch_tracks.get(clip)
                if not series:raise RuntimeError('Could not map exact pouch animation '+clip+' from '+str(sorted(pouch_tracks)))
                phases=np.asarray([v['phase'] for v in series],dtype=np.float64)
                phases[0]=0.;phases[-1]=1.
                ts=(lo+(hi-lo)*phases).astype(np.float32)
                if not np.all(np.diff(ts)>0):raise RuntimeError('Duplicate pouch keyframe time')
                a=np.array([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]])
                qs=Rotation.from_matrix([a@np.asarray(v['R'])@a.T for v in series]).as_quat()
                for j in range(1,len(qs)):
                    if np.dot(qs[j-1],qs[j])<0:qs[j]*=-1.
                trans=[a@np.asarray(v['loc']) for v in series]
                time_accessor=accessor(ts,'SCALAR')
                for path,arr,typ in (('rotation',qs,'VEC4'),('translation',trans,'VEC3')):
                    i=len(animation['samplers'])
                    animation['samplers'].append({'input':time_accessor,'output':accessor(arr,typ),'interpolation':'LINEAR'})
                    animation['channels'].append({'sampler':i,'target':{'node':pouch_node,'path':path}})
        out=bytes(out)
    d['buffers'][0]['byteLength']=len(out)
    payload=json.dumps(d,separators=(',',':'),ensure_ascii=False).encode()
    payload+=b' '*((-len(payload))%4)
    print('Wardrobe armor appended (original assets and motion byte-preserved): '+str(added),flush=True)
    return struct.pack('<4sII',b'glTF',2,28+len(payload)+len(out))+struct.pack('<I4s',len(payload),b'JSON')+payload+struct.pack('<I4s',len(out),b'BIN\x00')+out

def _pack_equipped_web(raw, donor_raw, cfg, raw_jacket=None):
    """Transplant only the requested mesh primitives; preserve original skeleton and clips."""
    import copy, struct
    import numpy as np
    from PIL import Image
    def unpack(payload):
        n=struct.unpack_from('<I',payload,12)[0]
        d=_doc(payload)
        if len(d.get('buffers',[]))!=1 or d['buffers'][0].get('uri'): raise ValueError('Expected embedded GLB')
        return d,payload[28+n:]
    d,source=unpack(raw); donor,other=unpack(donor_raw)
    budgets=cfg['part_budgets']
    bv=d['bufferViews']; access=d['accessors']
    blobs=[source[v.get('byteOffset',0):v.get('byteOffset',0)+v['byteLength']] for v in bv]
    va={};aa={}; donor_kind='draco'
    raw_doc,raw_bin=unpack(raw_jacket) if raw_jacket is not None else (None,None)
    def add_view(data, template=None):
        new=dict(template or {},buffer=0,byteLength=len(data));new.pop('byteOffset',None)
        if new.get('extensions'):raise ValueError('Unsupported buffer extension')
        bv.append(new);blobs.append(data);return len(bv)-1
    def import_view(i):
        key=(donor_kind,i)
        if key not in va:
            v=donor['bufferViews'][i];o=v.get('byteOffset',0)
            va[key]=add_view(other[o:o+v['byteLength']],v)
        return va[key]
    def import_acc(i):
        key=(donor_kind,i)
        if key not in aa:
            a=dict(donor['accessors'][i])
            if 'sparse' in a:raise ValueError('Unsupported sparse donor accessor')
            if 'bufferView' in a:a['bufferView']=import_view(a['bufferView'])
            access.append(a);aa[key]=len(access)-1
        return aa[key]
    original_nodes={n.get('name'):n for n in d['nodes'] if 'mesh' in n}
    donor_nodes={n.get('name'):n for n in donor['nodes'] if 'mesh' in n}
    assert set(donor_nodes)==set(budgets)
    skin_cache={}
    def mapped_skin(old_id,new_id):
        key=(donor_kind,old_id,new_id)
        if key in skin_cache:return skin_cache[key]
        old=d['skins'][old_id];new=donor['skins'][new_id]
        name_index={d['nodes'][node]['name']:row for row,node in enumerate(old['joints'])}
        order=[name_index[donor['nodes'][node]['name']] for node in new['joints']]
        if len(set(order))!=len(order):raise ValueError('Ambiguous joint remap')
        if order==list(range(len(old['joints']))):return old_id
        a=dict(access[old['inverseBindMatrices']]); v=bv[a['bufferView']]
        if a['componentType']!=5126 or a['type']!='MAT4' or v.get('byteStride',64)!=64:raise ValueError('Unexpected inverse bind layout')
        pos=a.pop('byteOffset',0)
        matrices=blobs[a['bufferView']][pos:pos+a['count']*64]
        a['bufferView']=add_view(b''.join(matrices[i*64:(i+1)*64] for i in order))
        a['count']=len(order);a.pop('min',None);a.pop('max',None)
        access.append(a)
        skin=dict(old,joints=[old['joints'][i] for i in order],inverseBindMatrices=len(access)-1)
        d['skins'].append(skin);skin_cache[key]=len(d['skins'])-1
        return skin_cache[key]
    orig_material_ids=set(); result_counts={}
    standard_doc,standard_bin=donor,other
    for name,budget in budgets.items():
        n=original_nodes[name]
        if raw_doc is not None and name=='Ranger Leather Jacket':
            donor,other=raw_doc,raw_bin; donor_kind='raw_jacket'
            q=next(n for n in donor['nodes'] if n.get('name')==name and 'mesh' in n)
        else:
            donor,other=standard_doc,standard_bin; donor_kind='draco'
            q=donor_nodes[name]
        for k in ('translation','rotation','scale','matrix'):
            blank={'translation':[0,0,0],'rotation':[0,0,0,1],'scale':[1,1,1],'matrix':list(np.eye(4).ravel())}[k]
            if not np.allclose(n.get(k,blank),q.get(k,blank),atol=2e-4):raise ValueError('Local node transform changed: '+name)
        left=d['meshes'][n['mesh']]['primitives']; right=donor['meshes'][q['mesh']]['primitives']
        if len(left)!=len(right):raise ValueError('Material grouping changed: '+name)
        total=0
        for i,(old,piece) in enumerate(zip(left,right)):
            expected=set(old['attributes'])
            proposed=set(piece['attributes'])
            if not expected<=proposed or proposed-expected not in (set(),{'TANGENT'}):
                raise ValueError('Vertex attributes changed: '+name+str((expected,proposed)))
            if d['materials'][old['material']].get('name')!=donor['materials'][piece['material']].get('name'):
                raise ValueError('Equipment material order changed: '+name)
            a,b=access[old['attributes']['POSITION']],donor['accessors'][piece['attributes']['POSITION']]
            if max(np.max(np.abs(np.array(a[k])-b[k])) for k in ('min','max'))>.025:raise ValueError('Rest bounds shifted: '+name)
            orig_material_ids.add(old['material'])
            z=copy.deepcopy(piece);z['material']=old['material']
            z['attributes']={k:import_acc(v) for k,v in z['attributes'].items() if k in expected}
            z['indices']=import_acc(z['indices'])
            for k,v in z.get('extensions',{}).items():
                if k!='KHR_draco_mesh_compression':raise ValueError('Unexpected geometry extension')
                v['bufferView']=import_view(v['bufferView'])
                v['attributes']={k:i for k,i in v['attributes'].items() if k in expected}
            left[i]=z
            total+=access[z['indices']]['count']//3
        if total>budget:raise ValueError('Part exceeds triangle cap: '+name)
        result_counts[name]=total
        n['skin']=mapped_skin(n['skin'],q['skin'])
    donor=standard_doc
    for key in ('extensionsUsed','extensionsRequired'):
        values=sorted(set(d.get(key,[]))|set(donor.get(key,[])))
        if values:d[key]=values
    # Encode only independently owned equipment maps. Keep all resolutions and face bytes.
    hood={p['material'] for n in original_nodes.values() if n.get('extras',{}).get('slot')=='headwear' for p in d['meshes'][n['mesh']]['primitives']}
    allowed=orig_material_ids|hood
    use={}
    def roles(val,mid):
        if not isinstance(val,dict):return
        for k,v in val.items():
            if not isinstance(v,dict):continue
            if k.endswith('Texture') and isinstance(v.get('index'),int):
                img=d['textures'][v['index']].get('source')
                if img is not None:use.setdefault(img,[]).append((mid,k))
            else:roles(v,mid)
    for mid,mat in enumerate(d['materials']):roles(mat,mid)
    enc=[]
    for i,rs in use.items():
        if not all(mid in allowed for mid,_ in rs):continue
        im=d['images'][i]; view=im.get('bufferView')
        if im.get('mimeType')!='image/png' or view is None or sum(j.get('bufferView')==view for j in d['images'])!=1:continue
        with Image.open(BytesIO(blobs[view])) as original:
            if original.convert('RGBA').getchannel('A').getextrema()!=(255,255):continue
            normal=all(k=='normalTexture' for _,k in rs)
            color=all(k=='baseColorTexture' and d['materials'][mid].get('alphaMode','OPAQUE')=='OPAQUE' for mid,k in rs)
            if not (normal or color):continue
            quality=int(cfg.get('normal_jpeg',92)) if normal else 94
            out=BytesIO();rgb=original.convert('RGB');rgb.save(out,format='JPEG',quality=quality,subsampling=0,optimize=True)
            if out.tell()>=len(blobs[view]):continue
            if normal:
                ref=np.asarray(rgb,np.float32)/127.5-1
                jpg=np.asarray(Image.open(BytesIO(out.getvalue())),np.float32)/127.5-1
                dot=(ref*jpg).sum(-1)/np.maximum(np.linalg.norm(ref,axis=-1)*np.linalg.norm(jpg,axis=-1),1e-7)
                p95=float(np.percentile(np.degrees(np.arccos(np.clip(dot,-1,1))),95))
                if p95>float(cfg.get('normal_max_p95_deg',7.)):continue
            else:p95=None
            enc.append((i,len(blobs[view])-out.tell(),p95))
            blobs[view]=out.getvalue();im['mimeType']='image/jpeg'
    # Drop superseded mesh accessors and storage; every live original animation accessor keeps its payload.
    acc_refs=[]
    for m in d['meshes']:
        for z in m['primitives']:
            acc_refs.extend((z['attributes'],k) for k in z['attributes'])
            acc_refs.append((z,'indices'))
            for t in z.get('targets',[]):acc_refs.extend((t,k) for k in t)
    for s in d['skins']:
        if 'inverseBindMatrices' in s:acc_refs.append((s,'inverseBindMatrices'))
    for a in d.get('animations',[]):
        for sampler in a['samplers']:acc_refs.extend(((sampler,'input'),(sampler,'output')))
    kept=sorted({obj[k] for obj,k in acc_refs}); index={v:i for i,v in enumerate(kept)}
    for obj,k in acc_refs:obj[k]=index[obj[k]]
    d['accessors']=[access[i] for i in kept]
    vr=[(a,'bufferView') for a in d['accessors'] if 'bufferView'in a]
    if any('sparse' in a for a in d['accessors']):raise ValueError('Unsupported sparse accessor')
    vr.extend((im,'bufferView') for im in d['images'] if 'bufferView'in im)
    for m in d['meshes']:
        for z in m['primitives']:
            x=z.get('extensions',{}).get('KHR_draco_mesh_compression')
            if x is not None:vr.append((x,'bufferView'))
    kept=sorted({obj[k] for obj,k in vr}); index={v:i for i,v in enumerate(kept)}
    for obj,k in vr:obj[k]=index[obj[k]]
    d['bufferViews']=[];out=bytearray()
    for i in kept:
        data=blobs[i];d['bufferViews'].append(dict(bv[i],byteOffset=len(out),byteLength=len(data)))
        out.extend(data);out.extend(b'\0'*((-len(out))%4))
    d['buffers'][0]['byteLength']=len(out)
    tris=sum(d['accessors'][z['indices']]['count']//3 for m in d['meshes'] for z in m['primitives'])
    if tris>50000:raise ValueError('Equipped web export exceeds 50,000 triangles')
    j=json.dumps(d,ensure_ascii=False,separators=(',',':')).encode()
    j+=b' '*((-len(j))%4)
    data=struct.pack('<4sII',b'glTF',2,28+len(j)+len(out))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(out),b'BIN\x00')+out
    print('Equipped web export:',tris,len(data),result_counts,'texture encodings (image, bytes saved, normal p95 degrees)',enc,flush=True)
    return data

def _wardrobe(raw, blender, mode, config, garment=None, generated=None):
    import comfy.model_management as mm
    p=Path(blender)
    if not p.is_file(): raise ValueError('Choose the installed Blender executable')
    initial=_doc(raw)
    if not initial.get('skins'): raise ValueError('Load the previously rigged character GLB')
    if mode=='fit':
        keys=[('editable','.blend')]+[(k,'.mhclo') for k in (['shoes'] if config.get('shoes') else ['top','bottom'])]
        for key,suffix in keys:
            path=Path(config.get(key,''))
            if path.suffix.lower()!=suffix or not path.is_file(): raise ValueError('Missing wardrobe '+key+' input')
    if mode=='dress' and garment is None: raise ValueError('Load the fitted garments GLB')
    with tempfile.TemporaryDirectory(prefix='character-studio-wardrobe-') as d:
        t=Path(d); src=t/'input.glb'; dst=t/'result.glb'; gs=t/'garments.glb'; log=t/'wardrobe.log'
        src.write_bytes(raw)
        if garment is not None: gs.write_bytes(garment)
        config=dict(config)
        if mode=='dress_generated':
            if generated is None or any(x is None for x in generated):raise ValueError('Connect painted tunic, trousers and boot')
            config['_generated_inputs']={}
            for key,payload in zip(('top','trousers','boot'),generated):
                dest=t/(key+'.glb');dest.write_bytes(payload)
                config['_generated_inputs'][key]=str(dest)
        if mode=='armor_from_reference':
            if generated is None or generated[0] is None:
                raise ValueError('Connect the painted prompt-generated cuirass')
            dest=t/'generated_cuirass.glb';dest.write_bytes(generated[0])
            config['_generated_inputs']={'top':str(dest)}
            if config.get('accessory_slots'):
                if len(generated)<2 or generated[1] is None:raise ValueError('Connect the painted belt pouch')
                second=t/'generated_pouch.glb';second.write_bytes(generated[1]);config['_generated_inputs']['trousers']=str(second)
                if config.get('fit_waist_belt'):
                    if len(generated)<3 or generated[2] is None:raise ValueError('Connect the painted waist belt')
                    third=t/'generated_belt.glb';third.write_bytes(generated[2]);config['_generated_inputs']['boot']=str(third)
        worker=t/'wardrobe_worker.py';worker.write_text(_BLENDER_WARDROBE,'utf8')
        cmd=[str(p),'--background',*(['--factory-startup'] if mode!='fit' else []),'--threads','6','--python-exit-code','1','--python',
             str(worker),'--',str(src),str(dst),mode,str(gs),json.dumps(config)]
        with log.open('wb') as stream, subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as proc:
            start=time.monotonic()
            try:
                while proc.poll() is None:
                    mm.throw_exception_if_processing_interrupted()
                    if time.monotonic()-start>240: raise TimeoutError('Wardrobe exceeded four minutes')
                    time.sleep(.25)
            except BaseException:
                proc.kill()
                raise
        lines=log.read_text(encoding='utf-8',errors='replace')
        if proc.returncode or not dst.is_file(): raise RuntimeError('Wardrobe failed: '+lines[-4800:])
        for line in lines.splitlines():
            if line.startswith(('Wardrobe ','MIXAMO ')): print(line,flush=True)
        data=dst.read_bytes()
        if mode=='equipped_web':
            jacket=Path(str(dst)+'.jacket.glb')
            return _pack_equipped_web(raw,data,config,jacket.read_bytes() if jacket.is_file() else None),None
        if mode=='upper_plate_contour':
            return data,None
        if mode=='armor_autofit':
            h=dst.with_suffix('.hinges.json')
            headwear=bool(config.get('rigid_headwear_web'))
            if headwear:
                data=_compact_opaque_web_colors(data)  # Compress only the attachment; never re-encode the base GLB.
            return _attach_rigid_upper_armor(raw,data,catalog=True,cloth_follow=bool(config.get('cloth_follow_vest')),hinges=json.loads(h.read_text(encoding='utf-8')) if h.is_file() else None,rigid_headwear_web=headwear),dst.with_suffix('.fit.json').read_text(encoding='utf-8')
        if mode=='armor_from_reference' and config.get('accessory_slots'):
            if config.get('accessory_web_base_color'):
                data=_compact_opaque_web_colors(data,belt_web_normal=bool(config.get('fit_waist_belt')))
            q=dst.with_suffix('.pouch_tracks.json')
            return _attach_rigid_upper_armor(raw,data,generated=True,catalog=True,accessories=True,
                cloth_follow=bool(config.get('fit_waist_belt') and config.get('waist_belt_tunic_weights')),
                pouch_tracks=json.loads(q.read_text(encoding='utf-8')) if q.is_file() else None),None
        if mode=='armor_from_reference' and config.get('flexible_jacket'):
            return _attach_rigid_upper_armor(raw,data,generated=True,cloth_follow=True,jacket=True),None
        if mode in ('armor_trial','armor_from_reference'):
            fitted=_attach_rigid_upper_armor(raw,data,generated=(mode=='armor_from_reference'),compact=(mode=='armor_trial' and config.get('armor_profile') in ('ranger_compact','ranger_vest')),catalog=(mode=='armor_trial' and (config.get('armor_profile')=='ranger_articulated' or config.get('clavicle_pads') or config.get('armor_profile') in ('guard_brigandine','paladin_plate','armored_gloves','armored_boots'))))
            return fitted,data if mode=='armor_trial' and config.get('standalone_armor') else None
        if mode=='poses' and config.get('web_target') and config.get('compact_base_colors'):
            data=_compact_opaque_web_colors(data)
        doc=_doc(data); fbx=None
        if mode=='fit' and len(doc.get('meshes',[]))!=(1 if config.get('shoes') else 2): raise RuntimeError('Wrong number of independent garments')
        if mode in ('dress','dress_generated'):
            if len(doc.get('meshes',[]))!=len(initial.get('meshes',[]))+(4 if mode=='dress_generated' else (1 if config.get('shoes_only') else 2)):
                raise RuntimeError('Wrong number of additional skinned meshes')
            j0={initial['nodes'][j]['name'] for skin in initial['skins'] for j in skin['joints']}
            j1={doc['nodes'][j]['name'] for skin in doc.get('skins',[]) for j in skin['joints']}
            if j0!=j1: raise RuntimeError('Dressed export changed skeleton joint names')
            dest=t/'result.fbx'; _blender(p,dst,dest,'fbx',t/'fbx.log'); fbx=dest.read_bytes()
        if mode=='poses' and config.get('animated_export'):
            if not doc.get('skins') or len(doc.get('meshes',[]))!=len(initial.get('meshes',[])):
                raise RuntimeError('Animated export lost skin or separate parts')
            clips={a.get('name') for a in doc.get('animations',[]) if len(a.get('channels',[]))>=5}
            expected=({'Mixamo - '+json.loads(Path(r['file']).read_text(encoding='utf-8'))['name'] for r in config['mixamo_review']}
                      if config.get('mixamo_review') else {'Walk Fit Test','Overhead Reach','Knee Bend'})
            if clips!=expected:
                raise RuntimeError('Missing expected animation clips, got '+str(sorted(clips)))
            tri=sum(doc['accessors'][p['indices']]['count']//3 for m in doc['meshes'] for p in m['primitives'])
            if config.get('web_target') and tri>50000:
                raise RuntimeError('Web triangle budget exceeded: '+str(tri))
            print(f'Wardrobe animated export: {tri} triangles, {len(data)} bytes, clips {sorted(clips)}',flush=True)
        return data,fbx


class CharacterStudioRigHumanoid:
    DESCRIPTION = ('Uses Blender Rigify to fit and skin an upright T/A-pose humanoid, including finger bones. '
                   'Exports a neutral Mixamo-named deformation skeleton in GLB and FBX.')
    CATEGORY = 'Character Studio'
    RETURN_TYPES = ('FILE_3D_GLB','FILE_3D_FBX','FILE_3D_GLB')
    RETURN_NAMES = ('model_3d','portable_fbx','standalone_armor')
    FUNCTION = 'rig'
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'model_3d': (FILE_TYPES, {'tooltip': 'Painted character GLB (Character Studio Reference Paint '
                                                 'or the Stage 8 output).'}),
            'height_m': ('FLOAT', {'default': 1.70, 'min': 0.3, 'max': 5.0, 'step': 0.01,
                                   'tooltip': 'The character\'s real height in metres (same value the Stage 7 '
                                              'align node uses).'}),
        }, 'optional': {
            'rescale_meters': ('BOOLEAN', {'default': True,
                                           'tooltip': 'Put the feet at y=0, centre the body and scale it to '
                                                      'height_m metres. Off: only the skin is added, the mesh '
                                                      'keeps its own size and position.'}),
            'portable_blender_path': ('STRING', {'default': '', 'tooltip': 'Blender executable with the Rigify add-on for GLB and embedded-texture FBX export.'}),
            'modular_binding': ('BOOLEAN', {'default': False, 'tooltip': 'Keep hair rigid and match stitched neck weights during movement.'}),
            'wardrobe_mode': (['off','fit','dress','poses','dress_generated','armor_trial','armor_from_reference','equipped_web'], {'default':'off'}),
            'wardrobe_config': ('STRING', {'default':'{}','multiline':True}),
            'wardrobe_garments': (FILE_TYPES, {'tooltip':'Previously fitted garments (archived fit route only).'}),
            'generated_top': (FILE_TYPES, {'tooltip':'Only use the six-view painted tunic.'}),
            'generated_trousers': (FILE_TYPES, {'tooltip':'Only use the six-view painted trousers.'}),
            'generated_boot': (FILE_TYPES, {'tooltip':'Six-view painted right boot; left mirrored in fit.'}),

        }}

    def rig(self, model_3d, height_m, rescale_meters=True, portable_blender_path='', modular_binding=False, wardrobe_mode='off', wardrobe_config='{}', wardrobe_garments=None,
            generated_top=None, generated_trousers=None, generated_boot=None):
        from comfy_api.latest import Types

        raw=_file_bytes(model_3d)
        if not portable_blender_path.strip():
            raise ValueError('Set the Blender executable with Rigify on the Stage 10 rig node.')
        if wardrobe_mode!='off':
            config=json.loads(wardrobe_config)
            data,fbx=_wardrobe(raw,portable_blender_path.strip(),wardrobe_mode,config,
                               _file_bytes(wardrobe_garments) if wardrobe_garments is not None else None,
                               tuple(_file_bytes(part) if part is not None else None
                                     for part in (generated_top,generated_trousers,generated_boot)))
            separate=wardrobe_mode=='armor_trial' and config.get('standalone_armor')
            return (Types.File3D(BytesIO(data),file_format='glb'),
                    Types.File3D(BytesIO(fbx),file_format='fbx') if fbx and not separate else None,
                    Types.File3D(BytesIO(fbx),file_format='glb') if fbx and separate else None)
        result,fbx=_portable(raw,portable_blender_path.strip(),height_m,rescale_meters,modular_binding)
        report = result['report']
        print(report['summary'], flush=True)
        for text in report['warnings']:
            print(f'[Character Studio Rig Humanoid] WARNING: {text}', flush=True)
        return {'ui': {'cs_rig': [report]},
                'result': (Types.File3D(BytesIO(result['glb']), file_format='glb'),
                           Types.File3D(BytesIO(fbx), file_format='fbx') if fbx else None, None)}


class CharacterStudioWearFit:
    CATEGORY = 'Character Studio'
    DESCRIPTION = 'Fits reusable armor by whole-piece dimensions and placement over the selected outfit, or uses the existing generated-cloth fitter for compatible tunic, trousers and boots. Armor reports sampled clearance in rest pose; neither method implies animation QA passed.'
    RETURN_TYPES = ('FILE_3D_GLB','STRING')
    RETURN_NAMES = ('fitted_character','fit_report')
    FUNCTION = 'fit'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'character':(FILE_TYPES,),
            'mode':(['rigid_armor','fitted_clothes','adaptive_armor'],),
            'blender_path':('STRING',{'default':''}),
            'fit_layers':('STRING',{'default':'Cloth Top'}),
            'clearance_mm':('FLOAT',{'default':5.0,'min':2.0,'max':30.0,'step':.5}),
            'cloth_config':('STRING',{'default':'{}','multiline':True}),
        },'optional':{'armor':(FILE_TYPES,),'top':(FILE_TYPES,),'trousers':(FILE_TYPES,),'boot':(FILE_TYPES,)}}

    def fit(self,character,mode,blender_path,fit_layers,clearance_mm,cloth_config,armor=None,top=None,trousers=None,boot=None):
        import hashlib
        from comfy_api.latest import Types
        raw=_file_bytes(character)
        if mode in ('rigid_armor','adaptive_armor'):
            if armor is None: raise ValueError('Connect the original standalone armor')
            source=_file_bytes(armor)
            layers=[x.strip() for x in fit_layers.split(',') if x.strip()]
            if not layers: raise ValueError('Name at least one outer clothing mesh')
            config=json.loads(cloth_config) if mode=='adaptive_armor' else {}
            if mode=='rigid_armor':
                try: rigid_config=json.loads(cloth_config)
                except (ValueError,TypeError): rigid_config={}
                if isinstance(rigid_config,dict) and rigid_config.get('rigid_headwear_web') is True:
                    config={'rigid_headwear_web':True,'seek_actions':True,'clip_budget_pct':rigid_config.get('clip_budget_pct',5)}
                    seed=rigid_config.get('rigid_headwear_seed')
                    if seed is not None:
                        scale=seed.get('uniform_scale') if isinstance(seed,dict) else None
                        pos=seed.get('position_m') if isinstance(seed,dict) else None
                        if type(scale) not in (int,float) or not 0.05 <= scale <= 5 or not isinstance(pos,list) or len(pos)!=3 or any(type(v) not in (int,float) or not -10 <= v <= 10 for v in pos):
                            raise ValueError('Headwear seed needs uniform_scale 0.05 to 5 and three finite Blender world position_m values')
                        config['rigid_headwear_seed']={'uniform_scale':scale,'position_m':pos}
            budget=config.get('clip_budget_pct')
            if config.get('export_attachment_only'):
                if len(layers)!=1:raise RuntimeError('Name the one skinned donor garment')
                data,parent=_correct_saved_soft_armor_attachment(raw,source,layers[0])
                report=json.dumps({'mode':'export_attachment_only','status':'review_only',
                    'source_sha256':hashlib.sha256(source).hexdigest(),
                    'target_sha256':hashlib.sha256(raw).hexdigest(),
                    'donor':layers[0],'parent':parent,'scope':'attachment only; geometry, rig and animations unchanged; evaluate motion separately'})
                return {'ui':{'text':[report]},'result':(Types.File3D(BytesIO(data),file_format='glb'),report)}
            if budget is not None and (type(budget) not in (int,float) or not 0<budget<=5):
                raise ValueError('Clipping budget must be greater than 0 and at most 5 percent')
            data,result=_wardrobe(raw,blender_path,'armor_autofit',{'fit_layers':layers,'clearance_mm':clearance_mm,'adaptive_armor':mode=='adaptive_armor','rigid_headwear_web':bool(config.get('rigid_headwear_web')),'rigid_headwear_seed':config.get('rigid_headwear_seed'),'clip_budget_pct':budget,'fit_fixture':config.get('fit_fixture'),'regional_seating':bool(config.get('regional_seating')),'motion_area_fit':bool(config.get('motion_area_fit',False)),'cloth_follow_vest':bool(config.get('cloth_follow_vest',False)),'tunic_overlay_vest':bool(config.get('tunic_overlay_vest',False)),'seek_actions':bool(config.get('seek_actions',False)),'overhead_reach':config.get('overhead_reach',[]),'seat_clavicle':bool(config.get('seat_clavicle',False)),'hinged_pads':bool(config.get('hinged_pads',False))},garment=source)
            parts=json.loads(result)
            gate='pass_sampled_poses' if parts and all(p['pose_gate']=='pass_sampled_poses' for p in parts.values()) else 'review_only'
            if budget is not None:
                gate='pass_clip_budget' if parts and all(len(p['clip_area']['samples'])>1 and p['clip_area']['passes_strict_budget'] for p in parts.values()) else 'review_only'
            report=json.dumps({'mode':mode,'status':gate,'source_sha256':hashlib.sha256(source).hexdigest(),
             'target_sha256':hashlib.sha256(raw).hexdigest(),'layers':layers,
             'clip_budget_pct':budget,
             'scope':'sampled rest, Mixamo action and configured reach clearance; review-only results must not be promoted; no automatic panel splitting',
             'clip_metric':'Rest-surface area of full triangles touching clothing or other armor, divided by piece area; upper estimate of surface crossings, not penetration depth or unsampled frames' if budget is not None else None,
             'parts':parts})
            if mode=='adaptive_armor':print('Wardrobe adaptive_armor '+report,flush=True)
        else:
            if any(x is None for x in (top,trousers,boot)): raise ValueError('Connect painted tunic, trousers and a right boot')
            data,_=_wardrobe(raw,blender_path,'dress_generated',json.loads(cloth_config),generated=tuple(_file_bytes(x) for x in (top,trousers,boot)))
            report=json.dumps({'scope':'existing generated fitted-clothes solver; verify fit and motion separately'})
        return {'ui':{'text':[report]},'result':(Types.File3D(BytesIO(data),file_format='glb'),report)}


class CharacterStudioUpperPlateContour:
    CATEGORY='Character Studio'
    DESCRIPTION='Review-only local contour on the already fitted ranger chest. Preserves torso plate thickness allowance, the shoulder geometry, clothing and original animations.'
    RETURN_TYPES=('FILE_3D_GLB','STRING')
    RETURN_NAMES=('fitted_trial','measurement')
    FUNCTION='contour'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'character':(FILE_TYPES,), 'blender_path':('STRING',{'default':''}),
            'cloth_name':('STRING',{'default':'Cloth Top'}),'inset_mm':('FLOAT',{'default':24.,'min':0.,'max':35.,'step':1.})}}

    def contour(self,character,blender_path,cloth_name,inset_mm):
        from comfy_api.latest import Types
        import numpy as np
        import struct
        raw=_file_bytes(character); d=_doc(raw)
        chunk=20+int.from_bytes(raw[12:16],'little')
        if raw[chunk+4:chunk+8]!=b'BIN\x00':raise ValueError('Expected a single embedded GLB buffer')
        blob=bytearray(raw[chunk+8:]); nodes=d['nodes']
        parents={j:i for i,n in enumerate(nodes) for j in n.get('children',[])}
        def transform(n):
            if 'matrix'in n:return np.array(n['matrix'],dtype=float).reshape((4,4),order='F')
            x,y,z,w=n.get('rotation',[0,0,0,1]); t=np.eye(4)
            t[:3,:3]=((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)),(2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)),(2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)))
            t[:3,:3]=t[:3,:3]@np.diag(n.get('scale',[1,1,1]));t[:3,3]=n.get('translation',[0,0,0])
            return t
        def world(i):
            a=transform(nodes[i]);return world(parents[i])@a if i in parents else a
        k=next(i for i,n in enumerate(nodes) if n.get('name')=='Plate Armor | Spine2' and n.get('extras',{}).get('armor'))
        basis=world(k)
        def accessor(i,width):
            a=d['accessors'][i]; v=d['bufferViews'][a['bufferView']]
            dtype={5126:'<f4',5125:'<u4',5123:'<u2',5121:'u1'}[a['componentType']]
            size=np.dtype(dtype).itemsize
            return np.ndarray((a['count'],width),dtype=dtype,buffer=blob,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',width*size),size))
        plist=d['meshes'][nodes[k]['mesh']]['primitives']
        buffers=[];points=[]
        for p in plist:
            assert 'extensions' not in p and set(p['attributes'])=={'POSITION','NORMAL'}
            pid=p['attributes']['POSITION']; pos=accessor(pid,3); normals=accessor(p['attributes']['NORMAL'],3)
            idx=accessor(p['indices'],1).reshape((-1,3))
            buffers.append((pid,pos,normals,idx))
            points.append((pos@basis[:3,:3].T+basis[:3,3]).tolist())
        answers,_=_wardrobe(raw,blender_path,'upper_plate_contour',{'cloth_name':cloth_name,'inset_mm':inset_mm},garment=json.dumps(points).encode())
        moved=[];clear_before=[];clear_after=[]
        for (pid,pos,normals,idx),(pull,gap) in zip(buffers,json.loads(answers)):
            pull=np.asarray(pull); used=pull>.0005
            if not np.any(used):continue
            before=np.array(pos,dtype=float)
            axis=np.linalg.inv(basis[:3,:3])[:,2]
            after=before-pull[:,None]*axis[None,:]
            def face_norm(v):
                result=np.cross(v[idx[:,1]]-v[idx[:,0]],v[idx[:,2]]-v[idx[:,0]])
                return result/np.maximum(1.e-12,np.linalg.norm(result,axis=1,keepdims=True))
            delta=face_norm(after)-face_norm(before); sums=np.zeros_like(after); counts=np.zeros(len(after))
            for col in range(3):
                np.add.at(sums,idx[:,col],delta);np.add.at(counts,idx[:,col],1)
            corrected=np.asarray(normals,dtype=float)+sums/np.maximum(counts[:,None],1)
            nmask=np.any(abs(sums)>1.e-8,axis=1); normals[nmask]=(corrected/np.maximum(1.e-12,np.linalg.norm(corrected,axis=1,keepdims=True)))[nmask]
            pos[:]=after
            d['accessors'][pid]['min']=pos.min(axis=0).astype(float).tolist()
            d['accessors'][pid]['max']=pos.max(axis=0).astype(float).tolist()
            moved.extend(pull[used]); clear_before.extend(float(gap[i]) for i in np.flatnonzero(used));clear_after.extend(float(gap[i])-pull[i] for i in np.flatnonzero(used))
        if not moved:raise RuntimeError('No valid upper-front samples were changed')
        report=json.dumps({'scope':'moved upper-front plate samples only; rest ray clearance, not an animation guarantee','moved_vertices':len(moved),'max_inset_mm':round(1000*max(moved),2),'median_inset_mm':round(1000*float(np.median(moved)),2),'before_median_mm':round(1000*float(np.median(clear_before)),2),'after_median_mm':round(1000*float(np.median(clear_after)),2),'after_min_mm':round(1000*min(clear_after),2)})
        a=json.dumps(d,separators=(',',':'),ensure_ascii=False).encode();a+=b' '*((-len(a))%4)
        glb=struct.pack('<4sII',b'glTF',2,28+len(a)+len(blob))+struct.pack('<I4s',len(a),b'JSON')+a+struct.pack('<I4s',len(blob),b'BIN\x00')+blob
        print('Wardrobe upper_plate_contour '+report,flush=True)
        return {'ui':{'text':[report]},'result':(Types.File3D(BytesIO(glb),file_format='glb'),report)}

NODE_CLASS_MAPPINGS = {'CharacterStudioRigHumanoid': CharacterStudioRigHumanoid,'CharacterStudioWearFit':CharacterStudioWearFit,'CharacterStudioUpperPlateContour':CharacterStudioUpperPlateContour}
NODE_DISPLAY_NAME_MAPPINGS = {'CharacterStudioRigHumanoid': 'Character Studio Rig Humanoid','CharacterStudioWearFit':'Character Studio Wear Fit','CharacterStudioUpperPlateContour':'Character Studio Upper Plate Contour'}
