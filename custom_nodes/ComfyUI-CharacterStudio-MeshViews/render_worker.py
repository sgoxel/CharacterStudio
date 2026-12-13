"""Blender worker owned by the ComfyUI Mesh Views node; invoked with a request JSON."""
import json
import math
from pathlib import Path
import sys
import time

import bpy
from mathutils import Vector


def unlit_material(material):
    """Match the existing preview: base-colour texture wins over vertex colours."""
    material.use_nodes = True
    material.use_backface_culling = False
    tree = material.node_tree
    shader = next((n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if (material.name.startswith('Body under clothes | hidden in this outfit') and shader is not None
            and not shader.inputs['Alpha'].is_linked and shader.inputs['Alpha'].default_value <= .001):
        return  # Preserve the dressed export's reversible skin-coverage material.
    output = next((n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None)
    if output is None:
        output = tree.nodes.new('ShaderNodeOutputMaterial')
    emission = tree.nodes.new('ShaderNodeEmission')
    emission.inputs['Strength'].default_value = 1.
    if shader is not None:
        colour = shader.inputs['Base Color']
        if colour.is_linked:
            source = colour.links[0].from_socket
            # The viewer uses map + white when a map exists, and applies vertex
            # colours only without a map. glTF import may multiply BOTH together.
            def texture_socket(socket, seen):
                node = socket.node
                if node.as_pointer() in seen:
                    return None
                seen.add(node.as_pointer())
                if node.type == 'TEX_IMAGE' and node.image is not None:
                    return node.outputs.get('Color')
                for input_socket in node.inputs:
                    for link in input_socket.links:
                        found = texture_socket(link.from_socket, seen)
                        if found is not None:
                            return found
                return None
            texture = texture_socket(source, set())
            tree.links.new(texture if texture is not None else source, emission.inputs['Color'])
        else:
            emission.inputs['Color'].default_value = colour.default_value
    else:
        emission.inputs['Color'].default_value = material.diffuse_color
    tree.links.new(emission.outputs[0], output.inputs['Surface'])


def run(request_path):
    started = time.monotonic()
    job = json.loads(Path(request_path).read_text(encoding='utf-8'))
    out = Path(job['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(job['source']))
    scene = bpy.context.scene
    if job.get('material_preview'):
        for rig in (o for o in scene.objects if o.type=='ARMATURE'):
            rig.animation_data_clear()
            for bone in rig.pose.bones:bone.matrix_basis.identity()
    scene.frame_set(0)
    bpy.context.view_layer.update()
    meshes = [o for o in scene.objects if o.type == 'MESH' and len(o.data.polygons) and not o.hide_render]
    if job.get('ruler_overlay'):
        # The glTF armature helper may have invisible custom shapes, e.g.
        # an icosphere. Never use them to set the floor of a wardrobe ruler.
        meshes=[o for o in meshes if o.data.materials and not o.hide_get()]
    if not meshes:
        raise ValueError('The GLB contains no renderable mesh.')
    if job.get('geometry_npz'):
        # The app repaints the existing UV atlas without re-exporting geometry.
        import numpy as np
        if len(meshes) != 1:
            raise ValueError('Expected one mesh for UV reprojection.')
        obj = meshes[0]
        mesh = obj.data
        mesh.calc_loop_triangles()
        if not mesh.uv_layers.active or len(mesh.materials) != 1:
            raise ValueError('Expected one textured mesh with an active UV map.')
        uv_data = mesh.uv_layers.active.data
        v = np.array([tuple(obj.matrix_world @ x.co) for x in mesh.vertices], dtype=np.float32)
        f = np.array([x.vertices[:] for x in mesh.loop_triangles], dtype=np.int32)
        uv = np.array([[tuple(uv_data[i].uv) for i in x.loops] for x in mesh.loop_triangles],dtype=np.float32)
        uv[...,1] = 1.-uv[...,1]  # Blender's V is opposite to glTF texture rows.
        np.savez_compressed(job['geometry_npz'],v=v,f=f,uv=uv)
        return
    # Imported file cameras/lights must not affect a texture capture.
    for obj in list(scene.objects):
        if obj.type in {'CAMERA', 'LIGHT'}:
            bpy.data.objects.remove(obj, do_unlink=True)
    bounds = [obj.matrix_world @ Vector(corner) for obj in meshes for corner in obj.bound_box]
    lo = Vector(tuple(min(v[k] for v in bounds) for k in range(3)))
    hi = Vector(tuple(max(v[k] for v in bounds) for k in range(3)))
    center = (lo + hi) * .5
    extent = hi - lo
    if not all(math.isfinite(x) for x in (*lo, *hi)) or max(extent) <= 1e-9:
        raise ValueError('Mesh bounds are empty, degenerate or non-finite.')
    span = max(extent) / (1. - 2. * float(job['padding']))
    distance = span * 3.
    for obj in meshes:
        if not obj.data.materials:
            material = bpy.data.materials.new('Unlit mesh colour')
            material.diffuse_color = (.8, .8, .8, 1.)
            obj.data.materials.append(material)
        for i, material in enumerate(obj.data.materials):
            if material is None:
                material = bpy.data.materials.new('Unlit mesh colour')
                material.diffuse_color = (.8, .8, .8, 1.)
                obj.data.materials[i] = material
    if job.get('material_preview'):
        world=bpy.data.worlds.new('Armor preview environment');scene.world=world
        world.use_nodes=True
        world.node_tree.nodes.get('Background').inputs[0].default_value=(.35,.39,.46,1.)
        world.node_tree.nodes.get('Background').inputs[1].default_value=.35
        def softbox(name,offset,power,width,tint):
            l=bpy.data.lights.new(name,'AREA');l.energy=power;l.shape='DISK';l.size=width;l.color=tint
            ob=bpy.data.objects.new(name,l);scene.collection.objects.link(ob)
            ob.location=center+Vector(offset)
            ob.rotation_euler=(center-ob.location).to_track_quat('-Z','Y').to_euler()
        softbox('Large forward softbox',(2.1,-4,3.2),820,4.3,(.90,.94,1.))
        softbox('Warm edge softbox',(-3.1,-1.3,1.9),720,3.1,(1.,.84,.69))
        softbox('Rear rim',(.6,3.0,2.7),980,3.8,(.77,.86,1.))
    else:
        for material in {m for obj in meshes for m in obj.data.materials if m is not None}:
            unlit_material(material)
    engines = scene.render.bl_rna.properties['engine'].enum_items.keys()
    scene.render.engine = 'BLENDER_EEVEE' if 'BLENDER_EEVEE' in engines else 'BLENDER_EEVEE_NEXT'
    scene.render.resolution_x = scene.render.resolution_y = int(job['resolution']) * int(job['supersample'])
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '8'
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.view_settings.view_transform = 'AgX' if job.get('material_preview') else 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = -.42 if job.get('material_preview') else 0.
    scene.view_settings.gamma = 1.
    scene.render.dither_intensity = 0.
    if hasattr(scene, 'eevee') and hasattr(scene.eevee, 'taa_render_samples'):
        scene.eevee.taa_render_samples = 64
    camera_data = bpy.data.cameras.new('Character Studio orthographic views')
    camera_data.type = 'ORTHO'
    camera_data.ortho_scale = span
    camera_data.clip_start = max(span * .0001, 1e-6)
    camera_data.clip_end = distance * 3.
    camera = bpy.data.objects.new(camera_data.name, camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    views = [('front', (0., -1., 0.), (0, 0, 1), (1, 0, 0)),
             ('left', (1., 0., 0.), (1, 0, 0), (0, 0, -1)),
             ('back', (0., 1., 0.), (0, 0, -1), (-1, 0, 0)),
             ('right', (-1., 0., 0.), (-1, 0, 0), (0, 0, 1))]
    yaw = float(job.get('side_yaw', 90.0))
    if yaw != 90.0:
        for idx, signed in [(1, yaw), (3, -yaw)]:
            rad = math.radians(signed)
            si, co = math.sin(rad), math.cos(rad)
            views[idx] = (views[idx][0], (si, -co, 0.), (si, 0., co), (co, 0., -si))
    records = []
    for name, offset, gltf_direction, screen_right in views:
        camera.location = center + Vector(offset) * distance
        camera.rotation_euler = (center - camera.location).to_track_quat('-Z', 'Y').to_euler()
        bpy.context.view_layer.update()
        scene.render.filepath = str(out / f'{name}.raw.png')
        print(f'[Character Studio Mesh Views] Rendering {name}', flush=True)
        bpy.ops.render.render(write_still=True)
        records.append({'name': name, 'camera_direction_gltf': list(gltf_direction),
                        'screen_right_gltf': list(screen_right), 'screen_up_gltf': [0, 1, 0],
                        'camera_matrix_blender': [list(row) for row in camera.matrix_world]})
    report = {'blender_version': bpy.app.version_string, 'engine': scene.render.engine,
              'mesh_objects': len(meshes), 'vertices': sum(len(o.data.vertices) for o in meshes),
              'polygons': sum(len(o.data.polygons) for o in meshes),
              'bounds_blender': [list(lo), list(hi)], 'center_gltf': [center.x, center.z, -center.y],
              'orthographic_span': span, 'pixels_per_world_unit': int(job['resolution']) / span,
              'projection': 'orthographic', 'lighting': 'unlit base colour; no shadows or grid',
              'views': records, 'worker_seconds': round(time.monotonic() - started, 3)}
    (out / 'cameras.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('[Character Studio Mesh Views] Four views complete', flush=True)


if __name__ == '__main__':
    args = sys.argv[sys.argv.index('--') + 1:]
    if len(args) != 1:
        raise ValueError('Expected one request JSON after --')
    run(args[0])
