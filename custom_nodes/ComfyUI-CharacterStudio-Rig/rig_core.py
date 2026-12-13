"""Neutral humanoid rigging for Character Studio: skeleton, anatomical weights, glTF skin.

The skeleton and the weighting rules are the ones proven in Character Studio v1 (rig_profile, skin_weights
copied unchanged): a neutral Mixamo-style humanoid in a T-pose, position-based anatomical region weights,
at most four influences per vertex, conservative hands when the fingers are fused, and no embedded
animation clips (the game retargets its shared clips onto this rest pose).

All measurement and weighting happen in metres with the feet at the origin; the mesh is written back either
rescaled to the character's real height (rescale_meters) or in its own size. Texture, material and mesh
bytes are otherwise untouched.
"""
import copy

import numpy as np

from . import glb_io, rig_profile, skin_weights

MAX_INFLUENCES = 4
# skin_weights' own head-region candidate set: used for geometry that hangs from the skull.
HEAD_REGION_BONES = ('Spine2', 'Neck', 'Head')


def _z_up(points):
    """glTF y-up (x, y, z) to the v1 Blender-style space (x, y, z) -> (x, -z, y): z up, face toward -y."""
    return np.c_[points[:, 0], -points[:, 2], points[:, 1]]


def _y_up(points):
    """The inverse mapping, used for the skeleton nodes written back into the glTF."""
    return np.c_[points[:, 0], points[:, 2], -points[:, 1]]


def _global_edges(prims):
    """Unique undirected vertex pairs over one global vertex numbering (per-primitive blocks, like v1)."""
    pairs, offset = [], 0
    for entry in prims:
        triangles = entry['indices'] + offset
        offset += len(entry['world'])
        edges = np.unique(np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]],
                                                  triangles[:, [2, 0]]]), axis=1), axis=0)
        pairs.append(edges)
    return np.concatenate(pairs) if pairs else np.zeros((0, 2), np.int64)


def _welded_components(points, edges):
    """Connected component id per vertex, coincident (UV-seam) positions welded like v1's helpers."""
    first, canonical = {}, np.empty(len(points), np.int64)
    for row, point in enumerate(points):
        key = (round(float(point[0]), 5), round(float(point[1]), 5), round(float(point[2]), 5))
        canonical[row] = first.setdefault(key, row)
    parent = np.arange(len(points))

    def find(vertex):
        while parent[vertex] != vertex:
            parent[vertex] = parent[parent[vertex]]
            vertex = parent[vertex]
        return vertex

    for a, b in edges:
        left, right = find(canonical[a]), find(canonical[b])
        if left != right:
            parent[right] = left
    return np.array([find(canonical[row]) for row in range(len(points))], np.int64)


def _head_shells(points, edges, height, arm_z):
    """Marks the vertices of loose shells that hang from the skull: hair, headwear, horns, ponytails.

    Generated characters export hair as shells that are not welded to the body. Their position in the
    band around the shoulder line makes skin_weights hand them to the arm bones (that filter exists so a
    shoulder cap keeps following the humerus), and a strand beside the cheek is then torn sideways the
    moment the arms move. A shell is head-mounted when it never reaches out as far as the arm, so it is
    neither the limb nor the torso it would be welded to, yet rises above the shoulder line and stays
    inside the head column.
    """
    labels = _welded_components(points, edges)
    shells, member = np.unique(labels, return_inverse=True)
    reach, top = np.zeros(len(shells)), np.zeros(len(shells))
    np.maximum.at(reach, member, np.abs(points[:, 0]))
    np.maximum.at(top, member, points[:, 2])
    inside = (reach <= .28 * height) & (top > arm_z + .03 * height) & (reach < .20 * height)
    return inside[member], int(inside.sum())


def _region_weights(point, bones, height):
    """v1's inverse-cube blend over a fixed candidate set (at most MAX_INFLUENCES influences)."""
    nearest = sorted(((bone['name'], skin_weights.distance(point, bone['head'], bone['tail']))
                      for bone in bones), key=lambda pair: pair[1])[:MAX_INFLUENCES]
    weights = {name: 1 / max(value, height * .012) ** 3 for name, value in nearest}
    total = sum(weights.values())
    return {name: value / total for name, value in weights.items()}


def rig_glb(raw, height_m=1.70, rescale_meters=True):
    if not 0.3 <= float(height_m) <= 5.0:
        raise ValueError('height_m must be between 0.3 and 5.0 metres')
    height_m = float(height_m)
    model, binary = glb_io.read_glb(raw)
    if model.get('skins'):
        raise ValueError('The mesh is already rigged; rig the painted mesh once')
    if model.get('animations'):
        raise ValueError('The mesh carries animation clips; the neutral rig exports none')
    m = copy.deepcopy(model)
    prims = glb_io.primitives(m, binary)
    if not prims:
        raise ValueError('The character contains no mesh')

    world = np.concatenate([entry['world'] for entry in prims])
    low, high = world.min(0), world.max(0)
    height_units = high[1] - low[1]
    if height_units < 1e-5:
        raise ValueError('The character has no usable height')
    centre = np.array([(low[0] + high[0]) * .5, low[1], (low[2] + high[2]) * .5])
    scale = height_m / height_units
    metres = (world - centre) * scale  # y-up, feet at the origin, metres
    span = float(np.abs(metres[:, 0]).max())
    outer = metres[np.abs(metres[:, 0]) > span * .7]
    if span < height_m * .3 or not len(outer):
        raise ValueError('A humanoid T-pose with separated arms is required for this rig')
    points = _z_up(metres)
    arm_z = float(np.median(points[:, 2][np.abs(points[:, 0]) > span * .7]))
    band = (np.abs(points[:, 0]) > span * .35) & (np.abs(points[:, 0]) < span * .75) \
        & (np.abs(points[:, 2] - arm_z) < height_m * .08)
    arm_depth = float(np.median(points[:, 1][band])) if band.any() else 0.0

    specs = rig_profile.bone_specs(height_m, span, arm_z, arm_depth)
    edges = _global_edges(prims)
    positions = [tuple(p) for p in points]
    branches = skin_weights.finger_branches(positions, edges, span * .80, span * .89)
    articulate_fingers = all(count >= 4 for count in branches)
    raw_weights = [dict(skin_weights.weights_for_point(point, specs, height_m, articulate_fingers))
                   for point in positions]
    # Geometry that hangs from the skull has to keep following the spine, neck and head. skin_weights
    # hands the band around the shoulder line to the arm bones so a shoulder cap moves with the humerus;
    # for loose hair and headwear that same band is the tear, and above the shoulder line its own
    # head-region rule is the authority. Rebound before smoothing so the seam stays soft and UV copies agree.
    head_bones = [spec for spec in specs if spec['deform'] and spec['name'].split(':')[-1] in HEAD_REGION_BONES]
    hanging, hanging_shells = _head_shells(points, edges, height_m, arm_z)
    column = (points[:, 2] > arm_z + .055 * height_m) & (np.abs(points[:, 0]) < .18 * height_m)
    for row in np.flatnonzero(hanging | column):
        raw_weights[row] = _region_weights(points[row], head_bones, height_m)
    skin = skin_weights.smooth_shoulders(positions, edges, raw_weights, height_m, arm_z)

    # The smoothing pass spreads the shoulder cap's arm weights into its neighbours, which is what a
    # shoulder needs and what a strand of hair beside the cheek must not keep. Fade the pure head-side
    # weights back in above the shoulder line: nothing changes at the line itself, so the neck and
    # shoulder skin keeps its soft transition, and geometry at skull height ends up arm-free.
    fade = (points[:, 2] - (arm_z + .055 * height_m)) / (.035 * height_m)
    force = np.where(hanging, 1.0, np.array([skin_weights.smooth(value) for value in fade]) * column)
    for row in np.flatnonzero(force > 0):
        share = float(force[row])
        merged = {name: value * (1 - share) for name, value in skin[row].items()}
        for name, value in _region_weights(points[row], head_bones, height_m).items():
            merged[name] = merged.get(name, 0) + value * share
        total = sum(merged.values())
        skin[row] = {name: value / total for name, value in merged.items() if value > 1e-8}

    # Output space: metres with feet at the origin when rescaled; otherwise the mesh keeps its own size.
    factor = scale if rescale_meters else 1.0
    offset = -centre * scale if rescale_meters else np.zeros(3)
    joint_offset = centre if not rescale_meters else np.zeros(3)
    joint_scale = (1.0 / scale) if not rescale_meters else 1.0

    nodes = m.setdefault('nodes', [])
    blobs = []
    joints_index = {spec['name']: index for index, spec in enumerate(specs)}
    deform_bones = [spec for spec in specs if spec['deform']]
    warnings, skipped = [], []

    cursor = 0
    for entry in prims:
        count = len(entry['world'])
        prim_json = m['meshes'][entry['mesh']]['primitives'][entry['primitive']]
        attributes = prim_json.setdefault('attributes', {})
        positions_out = entry['world'] * factor + offset
        # A POSITION accessor can legally be shared by several primitives: always append a new accessor.
        attributes['POSITION'] = glb_io.add_accessor(m, blobs, np.ascontiguousarray(positions_out, np.float32),
                                                     'VEC3', minmax=True)
        vertex_weights = skin[cursor:cursor + count]
        cursor += count
        if count == 0:
            skipped.append(f'mesh {entry["mesh"]} primitive {entry["primitive"]} (no vertices)')
            continue
        joints = np.zeros((count, MAX_INFLUENCES), np.uint16)
        weights = np.zeros((count, MAX_INFLUENCES), np.float32)
        for row, row_weights in enumerate(vertex_weights):
            items = sorted(((joints_index[name], value) for name, value in row_weights.items()),
                           key=lambda pair: pair[1], reverse=True)[:MAX_INFLUENCES]
            total = sum(value for _, value in items)
            for slot, (joint, value) in enumerate(items):
                joints[row, slot] = joint
                weights[row, slot] = value / total
        attributes['JOINTS_0'] = glb_io.add_accessor(m, blobs, joints, 'VEC4')
        attributes['WEIGHTS_0'] = glb_io.add_accessor(m, blobs, weights, 'VEC4', minmax=True)

    # Skeleton: translation-only joint chain (the rest pose is exact; the game retargets rotation onto it).
    bone_nodes, global_position, child_map, root_bones = {}, {}, {}, []
    for spec in specs:
        position = _y_up((np.array(spec['head'], np.float64) * joint_scale).reshape(1, 3))[0] + joint_offset
        parent = spec['parent']
        if parent is None:
            translation, global_position[spec['name']] = position, position
            root_bones.append(spec['name'])
        else:
            translation = position - global_position[parent]
            global_position[spec['name']] = position
            child_map.setdefault(parent, []).append(spec['name'])
        node = {'name': spec['name'], 'translation': [float(v) for v in translation], 'children': []}
        nodes.append(node)
        bone_nodes[spec['name']] = len(nodes) - 1
    armature = {'name': 'Armature', 'children': [bone_nodes[name] for name in root_bones]}
    nodes.append(armature)
    armature_index = len(nodes) - 1
    for name, children in child_map.items():
        nodes[bone_nodes[name]]['children'] = [bone_nodes[child] for child in children]

    inverse_bind = np.tile(np.eye(4), (len(specs), 1, 1))
    for index, spec in enumerate(specs):
        inverse_bind[index, :3, 3] = -global_position[spec['name']]
    inverse_accessors = glb_io.add_accessor(m, blobs,
                                            np.ascontiguousarray(np.transpose(inverse_bind, (0, 2, 1))
                                                                 .reshape(len(specs), 16), np.float32), 'MAT4')
    joints_nodes = [bone_nodes[spec['name']] for spec in specs]
    m['skins'] = [{'name': 'Humanoid skin', 'joints': joints_nodes, 'skeleton': armature_index,
                   'inverseBindMatrices': inverse_accessors}]
    for entry in prims:
        node = nodes[entry['node']]
        for key in ('matrix', 'translation', 'rotation', 'scale'):
            node.pop(key, None)
        node['skin'] = 0
    if m.get('scenes'):
        scene = m['scenes'][m.get('scene', 0)]
        scene.setdefault('nodes', []).append(armature_index)
        if len(m['scenes']) > 1:
            warnings.append('The input has several scenes; the armature was added to the default scene only.')
    else:
        children = {child for node in nodes for child in node.get('children', [])}
        roots = [index for index in range(len(nodes)) if index not in children]
        m['scenes'] = [{'nodes': roots}]
        m['scene'] = 0

    glb = glb_io.write_glb(m, binary, blobs)
    checked = glb_io.validate(glb,
                              expected_triangles=sum(len(entry['indices']) for entry in prims),
                              expected_images=len(model.get('images', [])))
    if not articulate_fingers:
        warnings.append('Fewer than four separated distal finger branches per hand: hands use conservative '
                        'wrist/hand weights; individual finger gestures need mesh repair.')
    if skipped:
        warnings.append('Primitives without vertices skipped: ' + ', '.join(skipped))
    report = {'profile': rig_profile.PROFILE, 'bones': checked['bones'], 'deformBones': len(deform_bones),
              'bindPose': 'T-pose', 'units': 'metres' if rescale_meters else 'source units',
              'heightM': round(height_m if rescale_meters else height_m / scale, 4),
              'rescaledToMetres': bool(rescale_meters), 'weighting': 'anatomical_regions_v2',
              'maxInfluences': checked['maxInfluences'], 'normalizedWeights': True,
              'vertices': checked['vertices'], 'triangles': checked['triangles'],
              'animations': [], 'fingerArticulation': bool(articulate_fingers),
              'distalFingerBranches': list(branches), 'armDepth': round(arm_depth, 4),
              'textures': checked['textures'], 'headMountedShells': hanging_shells,
              'skullBoundVertices': int((hanging | column).sum()), 'boneNames': [spec['name'] for spec in specs],
              'humanoidMap': rig_profile.mapping(), 'notes':
                  ['Neutral rig, no embedded clips; retarget the shared locomotion/action clips onto this '
                   'rest pose before use.', 'No facial rig; fused fingers may not articulate separately.',
                   'Loose shells that hang from the skull (hair, headwear) are bound to chest/neck/head only, '
                   'never to an arm.'],
              'warnings': warnings, 'summary':
                  f'[Character Studio Rig Humanoid] {checked["triangles"]:,} triangles · {checked["bones"]} bones '
                  f'({len(deform_bones)} deform) · max {checked["maxInfluences"]} influences · '
                  f'{"hands articulate" if articulate_fingers else "conservative hands"}'}
    return {'glb': glb, 'report': report}
