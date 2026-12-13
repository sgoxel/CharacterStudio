"""The Blender review procedure used by the Viewer GLB node."""
import json
import struct
import sys

from pathlib import Path
from collections import Counter, defaultdict

_HAND_PLAN = len(sys.argv) > 1 and sys.argv[1] == "--hand-plan"
if not _HAND_PLAN:
    import bmesh
    import bpy
import numpy as np


def contour_audit(v,f,levels,min_area):
    v, idx = np.unique(v, axis=0, return_inverse=True)
    f=idx[f]
    a=v[f,0]; amin=a.min(1);amax=a.max(1)
    results=[]
    for x in levels:
        while np.any(np.abs(v[:,0]-x)<1e-9): x+=2e-9
        crossed=f[(amin<x)&(amax>x)]
        adj=defaultdict(set); points={}; bad=0
        for t in crossed:
            cut=[]
            for i,j in zip(t,np.roll(t,-1)):
                va,vb=v[i],v[j]
                if (va[0]>x)==(vb[0]>x):continue
                k=tuple(sorted((int(i),int(j))))
                cut.append(k)
                if k not in points:
                    frac=(x-va[0])/(vb[0]-va[0]);points[k]=va[1:]+frac*(vb[1:]-va[1:])
            if len(cut)!=2: bad+=1;continue
            u,w=cut;adj[u].add(w);adj[w].add(u)
        rings=[];seen=set()
        for u in adj:
            if u in seen:continue
            stack=[u];seen.add(u);comp=[]
            while stack:
                w=stack.pop();comp.append(w)
                for n in adj[w]:
                    if n not in seen:seen.add(n);stack.append(n)
            if len(comp)<3 or any(len(adj[w])!=2 for w in comp):
                bad+=1;continue
            poly=[];prev=None;cur=u
            while True:
                poly.append(points[cur])
                nxt=next(q for q in adj[cur] if q!=prev)
                if nxt==u:break
                prev,cur=cur,nxt
            p=np.asarray(poly);q=np.roll(p,-1,axis=0)
            area=abs(float(np.sum(p[:,0]*q[:,1]-p[:,1]*q[:,0]))*.5)
            if area>=min_area:
                rings.append((round(area,9),np.mean(p,axis=0).round(4).tolist()))
        results.append((float(x),bad,sorted(rings,reverse=True)))
    return results
import numpy as np
n = np

def hand_silhouette(v,f):
 import cv2
 cv2.setNumThreads(1)
 lo=v.min(0); hi=v.max(0)
 sc=1520/max(hi-lo)
 p=(v[:,:2]-(lo[:2]+hi[:2])*.5) * (sc,-sc)+800
 m=n.zeros((6400,6400),'uint8')
 q=n.rint(p*64).astype('int32')
 local=f[n.any(n.abs(p[f,0]-800)>610,axis=1)]
 for face in q[local]:cv2.fillConvexPoly(m,face,255,shift=4)
 return p,(cv2.resize(m,(1600,1600),interpolation=cv2.INTER_AREA)>127).astype('uint8')
def hand_spurs(m):
 import cv2
 ops=[cv2.morphologyEx(m,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(r*2+1,r*2+1))) for r in (3,)]
 d=m-ops[0];_,lab,st,cent=cv2.connectedComponentsWithStats(d)
 a=[]
 for i,(x,y,w,h,npx) in enumerate(st[1:],1):
  if not ((35<=npx<=85 and max(w,h)>=9 and max(w,h)<=22 and min(w,h)<=9) or (27<=npx<35 and max(w,h)>=9 and min(w,h)<=7)):continue
  if 605 < abs(cent[i,0]-800) < 704 and 690<cent[i,1]<910 and max(w,h)<=3*min(w,h):
   lob=(lab==i).astype('uint8')
   core=(cv2.dilate(lob,n.ones((3,3),'uint8')) & ops[0]).nonzero()
   rows,cols=lob.nonzero()
   if not len(core[0]):continue
   direction=n.array([cols.mean()-core[1].mean(),rows.mean()-core[0].mean()])
   reach=n.sqrt((direction**2).sum())
   if reach<2.5: continue
   a.append((i,(x,y,w,h,npx),cent[i],(core[1].mean(),core[0].mean()),reach,tuple(direction), (rows, cols)))
 return a


from collections import defaultdict, Counter
from itertools import combinations
def hand_cuts(v,f,a):
 import cv2
 cuts=[]
 v,inv=n.unique(v,axis=0,return_inverse=True);f=inv[f]
 # geometry uses a fixed-size local chart, not an absolute mesh scale
 p,_=hand_silhouette(v,f)
 ve=defaultdict(set); vf=defaultdict(set)
 for fi,t in enumerate(f):
  if not (n.abs(p[t,0]-800)>610).any():continue
  t=list(map(int,t))
  for u in t: vf[u].add(fi)
  for u,w in combinations(t,2):ve[u].add(w);ve[w].add(u)
 for i,box,c,anchor,r,di,(rows,cols) in a:
  dr=n.array(di)/r;x,y,w,h,_=box
  field=n.zeros((1600,1600),'uint8')
  field[rows,cols]=1
  expanded=cv2.dilate(field,n.ones((3,3),'uint8'))
  quant=p.round().astype(int).clip(0,1599)
  weights=field[quant[:,1],quant[:,0]]
  candidates=n.where(expanded[quant[:,1],quant[:,0]]>0)[0]
  seed=min(candidates,key=lambda j:float(((p[j]-c)**2).sum()))
  target=set(n.where(weights>0)[0])
  results=[]
  seen=set()
  for deg in range(-75,76,15):
   theta=n.radians(deg); d=n.array([[n.cos(theta),-n.sin(theta)],[n.sin(theta),n.cos(theta)]])@dr
   for normal_offset in n.arange(-3.0,4.0,.5):
    for pad in (2,4,6):
     nearby=(p[:,0]>=x-pad)&(p[:,0]<=x+w+pad)&(p[:,1]>=y-pad)&(p[:,1]<=y+h+pad)
     local=set(n.where(nearby & (((p-anchor)*d).sum(1)>normal_offset))[0])
     if seed not in local: continue
     pending=[seed]; comp={seed}
     while pending:
      for u in ve[pending.pop()]&local-comp:
       pending.append(u);comp.add(u)
     key=frozenset(comp)
     if not 5<=len(comp)<=90 or key in seen:continue
     seen.add(key)
     recall=len(comp&target)/len(target)
     if recall<.82:continue
     dead={fi for u in comp for fi in vf[u]}
     counts=Counter(tuple(sorted((int(u),int(w)))) for fi in dead for u,w in combinations(f[fi],2) if u not in comp and w not in comp)
     boundary={k for k,count in counts.items() if count==1}
     degs=Counter(u for edge in boundary for u in edge)
     if not 4<=len(boundary)<=35 or {2}!=set(degs.values()):continue
     main={u for u in comp if not expanded[quant[u,1],quant[u,0]]}
     if len(main)>max(4,len(comp)//5):continue
     brad=n.linalg.norm(p[list(degs)]-anchor,axis=1).max()
     score=recall - .0075*len(main) - .0125*brad
     results.append((round(score,4),len(comp),round(recall,4),len(main),round(brad,4),int(deg),float(normal_offset),pad,sorted(comp)))
  if not results: raise ValueError('Hand review: no bounded watertight repair for a detected spur.')
  best=max(results,key=lambda r:(r[0],-r[1]))
  if best[0]<.88 or best[2]<.95 or best[3]>2:
   raise ValueError('Hand review: the candidate spur could not be isolated from nearby fingers.')
  cuts.append(v[best[-1]].tolist())
 return cuts

def hand_finger_profiles(v, f):
    """Persistent distal cross-sections. A weak count requires review, not a blind cut."""
    mid = (v.max(0)+v.min(0))*.5
    span = np.ptp(v[:,0])*.5
    if not .74 <= 2*span / max(np.ptp(v[:,2]), 1e-9) <= 1.22:
        raise ValueError('Hand review: expected a horizontal humanoid T-pose.')
    levels = np.arange(.882,.972,.006)
    profiles = []
    for side in (-1,1):
        sections = contour_audit(v, f, mid[0]+side*span*levels, span**2*.00014)
        active = longest = 0
        for _, bad, rings in sections:
            active = active + 1 if not bad and len(rings)==4 else 0
            longest = max(active, longest)
        profiles.append((longest,[len(rings) for _,_,rings in sections]))
    return profiles

def plan_hand_repair(source, target, audit_only=False):
    arrays = np.load(source)
    v, f = arrays['v'], arrays['f']
    profiles = hand_finger_profiles(v, f)
    if min(p[0] for p in profiles) < 3:
        raise ValueError(f'Hand review: four separate fingers were not confirmed on both hands. '
                         f'Check for merged fingers or occlusion before rigging: {profiles}')
    _, silhouette = hand_silhouette(v, f)
    suspects = hand_spurs(silhouette)
    if len(suspects)>2 or (len(suspects)==2 and (suspects[0][2][0]<800)==(suspects[1][2][0]<800)):
        raise ValueError('Hand review: ambiguous spur pattern.')
    if audit_only and suspects:
        raise ValueError('Hand review: a spur remained after the repair.')
    cuts = hand_cuts(v, f, suspects) if suspects else []
    with open(target,'w',encoding='utf-8') as stream:
        json.dump(cuts,stream)
    print(f'HAND_QA separate finger tracks {[p[0] for p in profiles]} / spur cuts {len(cuts)}',flush=True)



def welded_bmesh(mesh):
    bm = bmesh.new()
    bm.from_mesh(mesh)
    positions = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get('co', positions)
    _, first, groups = np.unique(positions.reshape(-1, 3), axis=0,
                                 return_index=True, return_inverse=True)
    duplicate = np.flatnonzero(first[groups] != np.arange(len(groups)))
    if len(duplicate):
        bm.verts.ensure_lookup_table()
        bmesh.ops.weld_verts(bm, targetmap={
            bm.verts[index]: bm.verts[first[groups[index]]] for index in duplicate
        })
        if len(bm.faces) != len(mesh.polygons):
            bm.free()
            raise ValueError('Matching seam vertices would remove coincident faces.')
    return bm, len(duplicate)


def closed_topology(bm, small_shell_vertices=None):
    if not bm.faces:
        raise ValueError('Mesh has no faces.')
    open_edges = non_manifold = inconsistent = 0
    for edge in bm.edges:
        if edge.is_boundary:
            open_edges += 1
        elif not edge.is_manifold:
            non_manifold += 1
        elif not edge.is_contiguous:
            inconsistent += 1
    if open_edges or non_manifold or inconsistent:
        raise ValueError(f'{open_edges} open edges, {non_manifold} non-manifold edges, '
                         f'{inconsistent} inconsistently wound edges.')
    if any(not v.is_manifold for v in bm.verts):
        raise ValueError('Mesh has a non-manifold vertex.')
    # The Euler characteristic and shell count detect changes not caught by edge incidence.
    for v in bm.verts:
        v.tag = False
    shells = 0
    if small_shell_vertices is not None:
        bm.verts.index_update()
    for v in bm.verts:
        if v.tag:
            continue
        v.tag = True
        shells += 1
        pending = [v]
        if small_shell_vertices is not None:
            shell_size = 0
            members = []
        while pending:
            current = pending.pop()
            if small_shell_vertices is not None:
                shell_size += 1
                if shell_size <= 64:
                    members.append(current.index)
            for edge in current.link_edges:
                other = edge.other_vert(current)
                if not other.tag:
                    other.tag = True
                    pending.append(other)
        if small_shell_vertices is not None and shell_size <= 64:
            small_shell_vertices.extend(members)
    return len(bm.verts) - len(bm.edges) + len(bm.faces), shells


def topology_of(mesh):
    bm, _ = welded_bmesh(mesh)
    try:
        return closed_topology(bm)
    finally:
        bm.free()


def separate_point_contacts(bm, diagonal):
    """Split a few closed face fans that touch only at a single vertex."""
    contacts = [v for v in bm.verts if not v.is_manifold]
    if not contacts:
        return 0
    if len(contacts) > 8 or any(
        not v.link_faces or any(not e.is_manifold or not e.is_contiguous for e in v.link_edges)
        for v in contacts
    ):
        raise ValueError('Mesh has non-manifold vertices beyond isolated point contacts.')
    faces = len(bm.faces)
    for vert in contacts:
        before = vert.co.copy()
        parts = bmesh.utils.vert_separate(vert, [])
        if len(parts) != 2 or any(not v.is_manifold for v in parts):
            raise ValueError('A point contact must separate into two closed face fans.')
        part = min(parts, key=lambda v: len(v.link_faces))
        neighbors = [edge.other_vert(part).co for edge in part.link_edges]
        inward = sum((co - before for co in neighbors), before * 0)
        if not inward.length:
            raise ValueError('Cannot separate coincident fans without distorting the surface.')
        distance = min(diagonal * 0.000002, min((co - before).length for co in neighbors) * 0.01)
        part.co = before + inward.normalized() * distance
        if part.co == before:
            raise ValueError('Point contact displacement is below coordinate precision.')
    if len(bm.faces) != faces:
        raise ValueError('Point-contact repair changed the face count.')
    print('PROTECTED separated closed point contacts', len(contacts), flush=True)
    return len(contacts)


def prepare_protected_mesh(obj, repair_point_contacts=False):
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    mesh = obj.data
    bm, duplicates = welded_bmesh(mesh)
    try:
        if mesh.shape_keys or any(m.type == 'ARMATURE' for m in obj.modifiers):
            raise ValueError('Protected simplification currently expects an unrigged mesh without morph targets.')
        defects = [edge for edge in bm.edges if not edge.is_manifold]
        if defects and len(defects) <= 8:
            # Only repair isolated, sub-resolution four-face contacts in an otherwise closed mesh.
            diagonal = (np.ptp(np.asarray([tuple(corner) for corner in obj.bound_box]), axis=0)**2).sum()**0.5
            endpoints = {v for edge in defects for v in edge.verts}
            if len(endpoints) == 2 * len(defects) and all(
                len(edge.link_faces) == 4 and edge.calc_length() <= diagonal * 0.002
                for edge in defects
            ):
                bmesh.ops.collapse(bm, edges=defects, uvs=False)
        repaired = 0
        if repair_point_contacts and not defects:
            diagonal = (np.ptp(np.asarray([tuple(corner) for corner in obj.bound_box]), axis=0)**2).sum()**0.5
            repaired = separate_point_contacts(bm, diagonal)
        small_shell_vertices = []
        signature = closed_topology(bm, small_shell_vertices)
        if duplicates or defects or repaired:
            bm.to_mesh(mesh)
            mesh.update()
    except ValueError as error:
        raise ValueError(f'Protected mode needs a closed input. {obj.name}: {error}') from error
    finally:
        bm.free()
    return signature, small_shell_vertices


def protect_features(obj, shell_vertices, weighted_face, balanced=False):
    mesh = obj.data
    coords = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get('co', coords)
    coords = coords.reshape(-1, 3)
    low, high = coords.min(axis=0), coords.max(axis=0)
    width, depth, height = high - low
    locked = np.zeros(len(coords), dtype=bool)
    locked[shell_vertices] = True
    face = np.zeros_like(locked) if weighted_face else locked
    face_slots = {i for i, material in enumerate(mesh.materials)
                  if material and (material.name.startswith('Unlit face') or
                                   material.name.startswith('Face lighting transition '))}
    if face_slots:
        for poly in mesh.polygons:
            if poly.material_index in face_slots:
                face[list(poly.vertices)] = True
    # These broad proportions apply only to upright full-body meshes. Local curvature
    # continues to drive the collapse cost on other assets.
    head = np.zeros(len(coords), dtype=bool)
    hands = head.copy()
    if height > max(depth * 2.2, width * 0.65):
        head = coords[:, 2] >= high[2] - height * 0.17
        if width >= height * 0.72:
            x = (coords[:, 0] - low[0]) / width
            y = (coords[:, 2] - low[2]) / height
            hands = ((x < 0.105) | (x > 0.895)) & (y > 0.52) & (y < 0.9)
    group = obj.vertex_groups.new(name='Viewer simplification weights')
    # Let curvature drive the fixed-budget NPC LODs. Region weighting
    # starves clothing and leads to visible UV stretching at both budgets.
    if balanced and weighted_face:
        regions = [(~locked, 1.0)]
    else:
        regions = [(~(locked | face | head | hands), 1.0),
                   (head & ~(locked | face), 0.42),
                   (hands & ~(head | face | locked), 0.25)]
        if weighted_face:
            regions.append((face & ~locked, 0.08))
    for region, weight in regions:
        indices = np.flatnonzero(region).tolist()
        if indices:
            group.add(indices, weight, 'REPLACE')
    print('PROTECTED', obj.name, 'locked vertices', int(locked.sum()),
          'small-shell vertices', len(shell_vertices),
          'weighted head', int(head.sum()), 'weighted hands', int(hands.sum()), flush=True)
    return group.name


def apply_decimate(obj, ratio, settings, group=None):
    bpy.context.view_layer.objects.active = obj
    modifier = obj.modifiers.new('Viewer topology', 'DECIMATE')
    modifier.ratio = ratio
    modifier.use_collapse_triangulate = settings['decimate_triangulate']
    if group:
        modifier.vertex_group = group
        modifier.vertex_group_factor = 1.0
    axis = settings['decimate_symmetry']
    if axis != 'NONE':
        modifier.use_symmetry = True
        modifier.symmetry_axis = axis
    bpy.ops.object.modifier_apply(modifier=modifier.name)


def stepped_decimate(meshes, settings, prepared, total, target):
    # The 100K workflow makes each reduction from the last verified mesh.
    # Preserve the fixed original topology signature and refresh feature weights
    # at each checkpoint; verify Blender's actual exported input, not its ratio.
    milestones = [n for n in (1_000_000, 250_000, target) if target <= n < total]
    for obj in meshes:
        signature, small = prepared[obj.name]
        original_count = len(obj.data.polygons)
        if original_count <= settings['min_mesh_faces']:
            continue
        for checkpoint in milestones:
            budget = max(4, round(original_count * checkpoint / total))
            old = obj.data
            if len(old.polygons) <= budget:
                continue
            group = protect_features(obj, small, weighted_face=True, balanced=True)
            obj.data = old.copy()
            try:
                apply_decimate(obj, budget / len(old.polygons), settings, group)
                obj.data.validate(verbose=False)
                current, next_small = prepare_protected_mesh(obj)
                if current != signature:
                    raise ValueError('Shell count or Euler characteristic changed.')
                obj.data.calc_loop_triangles()
                actual = len(obj.data.loop_triangles)
                if actual > budget + max(2, round(budget * .01)):
                    raise ValueError(f'Reduction stalled at {actual:,} triangles for budget {budget:,}.')
                if len(obj.data.uv_layers) != len(old.uv_layers):
                    raise ValueError('UV layers changed during reduction.')
            except Exception as error:
                rejected = obj.data
                obj.data = old
                bpy.data.meshes.remove(rejected)
                raise ValueError(f'Protected Stage 8 checkpoint {checkpoint:,} failed on {obj.name}: {error}') from error
            else:
                small = next_small
                bpy.data.meshes.remove(old)
                print('PROTECTED stepped verified', checkpoint, obj.name, actual, current, flush=True)
            finally:
                if weights := obj.vertex_groups.get(group):
                    obj.vertex_groups.remove(weights)


def protected_decimate(meshes, settings):
    initial_100k = settings['target_triangles'] == 100_000
    prepared = {obj.name: prepare_protected_mesh(obj, repair_point_contacts=initial_100k) for obj in meshes}
    signatures = {name: signature for name, (signature, _) in prepared.items()}
    total = sum(len(obj.data.polygons) for obj in meshes)
    target = settings['target_triangles']
    if not target or target >= total:
        return sorted(signatures.values())
    if target == 100_000 and settings['simplification_mode'] == 'PROTECTED_WEIGHTED':
        stepped_decimate(meshes, settings, prepared, total, target)
        return sorted(signatures.values())
    for obj in meshes:
        original = obj.data
        if len(original.polygons) <= settings['min_mesh_faces']:
            continue
        group = protect_features(
            obj, prepared[obj.name][1], settings['simplification_mode'] == 'PROTECTED_WEIGHTED',
            balanced=target in (30_000, 50_000),
        )
        ratio = target / total
        for _ in range(4):
            obj.data = original.copy()
            apply_decimate(obj, ratio, settings, group)
            try:
                # glTF export also validates Blender's mesh arrays. Audit the
                # resulting topology here so dropped polygons trigger a retry.
                obj.data.validate(verbose=True)
                if topology_of(obj.data) != signatures[obj.name]:
                    raise ValueError('Shell count or Euler characteristic changed.')
            except ValueError as error:
                print('PROTECTED retry', obj.name, 'ratio', ratio, error, flush=True)
                rejected = obj.data
                obj.data = original
                bpy.data.meshes.remove(rejected)
                ratio = min(1.0, ratio * 1.6)
            else:
                print('PROTECTED accepted', obj.name, len(obj.data.polygons), flush=True)
                bpy.data.meshes.remove(original)
                break
        else:
            print('PROTECTED kept original geometry', obj.name, flush=True)
        if current_group := obj.vertex_groups.get(group):
            obj.vertex_groups.remove(current_group)
    return sorted(signatures.values())


def rebake_color(meshes, source, preserve_material_colors=False):
    """Project the Stage 7 base color onto the final LOD; keep UVs, topology and PBR data maps."""
    if len(meshes) != 1:
        raise ValueError('Stage 10 needs one final low-poly mesh.')
    low = meshes[0]
    if len(low.data.uv_layers) != 1 or len(low.data.materials) != 1:
        raise ValueError('Stage 10 expects a single UV atlas and material on the final mesh.')
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=source)
    imported = set(bpy.context.scene.objects) - before
    high = [o for o in imported if o.type == 'MESH']
    if not high:
        raise ValueError('Stage 7 has no textured mesh to reproject.')
    source_materials = {m for o in high for m in o.data.materials if m and m.node_tree}
    if not source_materials or any(m in set(low.data.materials) for m in source_materials):
        raise ValueError('Stage 7 and Stage 10 materials must be independent.')
    for m in source_materials:
        nodes, links = m.node_tree.nodes, m.node_tree.links
        bs = next((n for n in nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if bs is None:
            raise ValueError('Stage 7 source needs a PBR base color texture.')
        out = next(n for n in nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output)
        emit = nodes.new('ShaderNodeEmission')
        color = bs.inputs['Base Color']
        if color.is_linked:
            links.new(color.links[0].from_socket, emit.inputs[0])
        else:
            emit.inputs[0].default_value = color.default_value
        links.new(emit.outputs[0], out.inputs['Surface'])
    material = low.data.materials[0]
    nodes, links = material.node_tree.nodes, material.node_tree.links
    bs = next(n for n in nodes if n.type == 'BSDF_PRINCIPLED')
    color = bs.inputs['Base Color']
    # Blender can put a vertex-color multiply between the atlas and Base Color.
    pending = [link.from_node for link in color.links]
    seen = set()
    previous_images = set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.type == 'TEX_IMAGE' and node.image is not None:
            previous_images.add(node.image)
        else:
            pending.extend(link.from_node for socket in node.inputs for link in socket.links)
    prior = next(iter(previous_images)) if len(previous_images) == 1 else None
    image = bpy.data.images.new('Stage 10 Reprojected Base Color', width=2048, height=2048, alpha=True)
    dst = nodes.new('ShaderNodeTexImage')
    dst.image = image
    nodes.active = dst
    bpy.ops.object.select_all(action='DESELECT')
    for obj in high:
        obj.select_set(True)
    low.select_set(True)
    bpy.context.view_layer.objects.active = low
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 1
    scale = max(low.dimensions)
    if scale <= 0:
        raise ValueError('The final web model has zero size.')
    bpy.ops.object.bake(type='EMIT', use_selected_to_active=True,
                        cage_extrusion=.004*scale, max_ray_distance=.014*scale,
                        margin=8, margin_type='EXTEND')
    import numpy as np
    px = np.empty(2048 * 2048 * 4, np.float32)
    image.pixels.foreach_get(px)
    rgba = px.reshape(-1,4)
    coverage = rgba[:,3] > .01
    if not coverage.any() or not np.isfinite(rgba).all():
        raise ValueError('No valid Stage 7 colors were projected.')
    if preserve_material_colors:
        if prior is None:
            raise ValueError('Color-protected rebake needs the incoming mesh base color atlas.')
        # A bake ray can hit the opposite fold, the other leg, or underlying skin.
        # Compare with the same UV in the incoming atlas; keep that known color
        # rather than introducing an unrelated material. Only small corrections
        # are blended, which also softens boundaries at rejected rays.
        old = prior
        if tuple(prior.size) != (2048,2048):
            old = prior.copy()
            old.scale(2048,2048)
        reference = np.empty_like(px)
        old.pixels.foreach_get(reference)
        if old is not prior:
            bpy.data.images.remove(old)
        rgb = reference.reshape(-1,4)[:,:3]
        if not np.isfinite(rgb).all():
            raise ValueError('Invalid incoming base color atlas.')
        diff = rgba[:,:3] - rgb
        max_delta = np.max(np.abs(diff),axis=1)
        chroma = diff - np.mean(diff,axis=1,keepdims=True)
        chroma_delta = np.max(np.abs(chroma),axis=1)
        confidence = np.clip((.19-max_delta)/.13,0,1)
        confidence *= np.clip((.095-chroma_delta)/.06,0,1)
        confidence *= coverage
        confidence = confidence**2*(3-2*confidence)
        rejected = int(np.count_nonzero(coverage & (confidence < .01)))
        rgba[:,:3] = np.clip(rgb + diff*confidence[:,None],0,1)
        rgba[:,3] = 1.
        image.pixels.foreach_set(px)
        image.update()
        print('REBAKE material guard protected pixels',rejected,flush=True)
    elif prior is not None and tuple(prior.size) == (2048,2048):
        fallback = np.empty_like(px)
        prior.pixels.foreach_get(fallback)
        rgba[~coverage,:3] = fallback.reshape(-1,4)[~coverage,:3]
        rgba[:,3] = 1.
        image.pixels.foreach_set(px)
        image.update()
    print('REBAKE color pixels', int(coverage.sum()), 'faces',len(low.data.polygons), flush=True)
    image.pack()
    links.new(dst.outputs[0], color)
    for obj in imported:
        bpy.data.objects.remove(obj, do_unlink=True)



def audit_and_repair_hands(obj, work, interpreter):
    """Modify the Blender mesh only if the local repair and a second audit pass."""
    import subprocess
    bm, _ = welded_bmesh(obj.data)
    try:
        baseline = closed_topology(bm)
        source = work / 'hand_geometry.npz'
        target = work / 'hand_plan.json'

        def require(condition, detail):
            if not condition:
                raise ValueError(f'Hand review: {detail}')

        def plan(verify=False):
            bm.verts.index_update()
            v = np.asarray([tuple(obj.matrix_world @ u.co) for u in bm.verts])
            f = np.asarray([[loop.vert.index for loop in t] for t in bm.calc_loop_triangles()])
            np.savez(source, v=v, f=f)
            cmd = [interpreter, str(Path(__file__).resolve()), '--hand-plan',
                   str(source), str(target), str(int(verify))]
            result = subprocess.run(cmd, encoding='utf-8', errors='replace',
                                    capture_output=True, timeout=90,
                                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if result.returncode:
                detail = (result.stderr or result.stdout).strip().splitlines()
                raise ValueError(detail[-1] if detail else 'Hand review: geometry planner failed.')
            print(result.stdout.strip(), flush=True)
            return {tuple(point): u for point, u in zip(v, bm.verts)}, json.loads(
                target.read_text(encoding='utf-8'))

        positions, cuts = plan()
        if not cuts:
            return
        uv = bm.loops.layers.uv.active
        require(uv is not None, 'no existing UVs at the repair.')
        for cut in cuts:
            remove={positions[tuple(point)] for point in cut}
            bmesh.ops.delete(bm,geom=list(remove),context='VERTS')
            rim=[e for e in bm.edges if e.is_boundary]
            require(4<=len(rim)<=35 and all(n==2 for n in Counter(v for e in rim for v in e.verts).values()), 'the local repair could not preserve the existing UVs and closed mesh.')
            rim_verts={v for e in rim for v in e.verts}
            # A rim often straddles UV islands. Choosing one old loop per
            # vertex can make a tiny cap span the entire texture. Sample a
            # single adjacent donor triangle instead.
            mat=[f.material_index for e in rim for f in e.link_faces]
            material_index=Counter(mat).most_common(1)[0][0]
            adjacent={f for v in rim_verts for f in v.link_faces if f.material_index==material_index}
            candidates=[]
            for donor in adjacent:
                if len(donor.loops)!=3:
                    continue
                tri=np.array([list(l[uv].uv) for l in donor.loops],dtype=float)
                du,dv=tri[1:]-tri[0]
                area=abs(du[0]*dv[1]-du[1]*dv[0])*.5
                if not (1e-12<area<.00020 and np.isfinite(tri).all()):
                    continue
                candidates.append((area,tuple(tri.ravel()),tri))
            require(bool(candidates), 'no safe local color donor for the finger cap.')
            candidates.sort(key=lambda x:(x[0],x[1]))
            donor=candidates[len(candidates)//2][2]
            rim_list=sorted(rim_verts,key=lambda v:tuple(v.co))
            coords=np.array([list(v.co) for v in rim_list],dtype=float)
            coords-=coords.mean(axis=0)
            _,_,basis=np.linalg.svd(coords,full_matrices=False)
            plane=coords@basis[:2].T
            radius=np.max(np.sum(np.abs(plane),axis=1))
            require(radius>1e-12, 'degenerate finger cap projection.')
            plane*=.23/radius
            cap=donor.mean(axis=0)+plane[:,0,None]*(donor[1]-donor[0])+plane[:,1,None]*(donor[2]-donor[0])
            uvmap={v:tuple(p) for v,p in zip(rim_list,cap)}
            faces=bmesh.ops.holes_fill(bm,edges=rim,sides=len(rim))['faces']
            require(len(faces)==1 and set(faces[0].verts)==rim_verts, 'the local repair could not preserve the existing UVs and closed mesh.')
            face=faces[0]; face.material_index=material_index; face.smooth=True
            for l in face.loops: l[uv].uv=uvmap[l.vert]
            new=bmesh.ops.triangulate(bm,faces=faces,quad_method='BEAUTY',ngon_method='BEAUTY')['faces']
            require(new and all(f.calc_area()>1e-12 for f in new), 'the local repair could not preserve the existing UVs and closed mesh.')
            bm.normal_update()
            require(closed_topology(bm)==baseline, 'the local repair could not preserve the existing UVs and closed mesh.')
            print('HAND_QA applied',len(remove),'rim',len(rim),flush=True)
        plan(verify=True)
        bm.to_mesh(obj.data)
        obj.data.update()
    finally:
        bm.free()



def convert(source, target, settings):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    protected = settings.get('simplification_mode') in {'PROTECTED', 'PROTECTED_WEIGHTED'}
    bpy.ops.import_scene.gltf(filepath=source, merge_vertices=protected)
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
    if not meshes or not any(obj.data.uv_layers for obj in meshes):
        raise ValueError('The input GLB needs a mesh with UVs.')

    if settings['merge_face_transitions']:
        transition = None
        for obj in meshes:
            for index, material in enumerate(obj.data.materials):
                if material is None or not material.name.startswith('Face lighting transition '):
                    continue
                if transition is None:
                    transition = material
                obj.data.materials[index] = transition

    max_size = settings['max_texture_size']
    for image in bpy.data.images:
        width, height = image.size
        longest = max(width, height)
        if max_size and longest > max_size:
            image.scale(max(1, round(width * max_size / longest)),
                        max(1, round(height * max_size / longest)))
            image.pack()

    original_faces = sum(len(obj.data.polygons) for obj in meshes)
    triangle_target = settings['target_triangles']
    topology = None
    if protected:
        topology = protected_decimate(meshes, settings)
    elif triangle_target and original_faces:
        ratio = min(1., triangle_target / original_faces)
        for obj in meshes:
            if len(obj.data.polygons) > settings['min_mesh_faces']:
                apply_decimate(obj, ratio, settings)
    if protected and triangle_target == 100_000 and settings.get('hand_validation_python'):
        if len(meshes) != 1:
            raise ValueError('Hand review: expected a single unrigged humanoid mesh.')
        audit_and_repair_hands(meshes[0], Path(target).parent, settings['hand_validation_python'])
    if settings.get('rebake_source_path'):
        rebake_color(meshes, settings['rebake_source_path'], settings.get('preserve_material_colors',False))
    print('TRIANGLES', original_faces, sum(len(obj.data.polygons) for obj in meshes), flush=True)

    export = {
        'export_image_format': settings['image_format'],
        'export_image_quality': settings['image_quality'],
        'export_normals': settings['export_normals'],
        'export_tangents': settings['export_tangents'],
        'export_vertex_color': settings['export_vertex_colors'],
    }
    if settings['image_format'] == 'WEBP' and settings['webp_fallback']:
        # Blender's WEBP mode always omits the fallback. AUTO with WebP
        # enabled exports both a core glTF image and its WebP equivalent.
        export.update(export_image_format='AUTO', export_image_add_webp=True,
                      export_image_webp_fallback=True)

    compression = settings['geometry_compression']
    required_extension = None
    if compression == 'DRACO':
        export.update(
            export_draco_mesh_compression_enable=True,
            export_draco_mesh_compression_level=settings['draco_level'],
            export_draco_position_quantization=settings['draco_position_bits'],
            export_draco_normal_quantization=settings['draco_normal_bits'],
            export_draco_texcoord_quantization=settings['draco_uv_bits'],
            export_draco_color_quantization=settings['draco_color_bits'],
            export_draco_generic_quantization=settings['draco_generic_bits'],
        )
        required_extension = 'KHR_draco_mesh_compression'
    elif compression == 'MESHOPT':
        export.update(export_meshopt_compression_enable=True,
                      export_meshopt_extension='EXT_meshopt_compression')
        required_extension = 'EXT_meshopt_compression'

    bpy.ops.export_scene.gltf(filepath=target, export_format='GLB', **export)
    if required_extension:
        with open(target, 'rb') as glb:
            glb.seek(12)
            json_length, = struct.unpack('<I', glb.read(4))
            glb.seek(20)
            document = json.loads(glb.read(json_length))
        if required_extension not in document.get('extensionsUsed', []):
            raise ValueError(f'Blender did not apply {compression} compression.')
    if not settings['verify_reimport'] and not protected:
        return

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=target)
    exported = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
    if not exported or not any(obj.data.uv_layers for obj in exported):
        raise ValueError('The exported GLB did not re-import with its UVs.')
    if protected:
        final = sorted(topology_of(obj.data) for obj in exported)
        if final != topology:
            raise ValueError('Export changed shell count or Euler characteristic.')
        print('PROTECTED verified exported GLB', final, flush=True)


if __name__ == '__main__':
    if _HAND_PLAN:
        plan_hand_repair(sys.argv[2], sys.argv[3], bool(int(sys.argv[4])))
    else:
        source, target, options = sys.argv[sys.argv.index('--') + 1:]
        convert(source, target, json.loads(options))
