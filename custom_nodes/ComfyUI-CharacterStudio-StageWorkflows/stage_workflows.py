"""Character Studio Stage Workflows: one isolated sub workflow per stage of a master ComfyUI workflow.

The master is only read. A stage is a group whose title starts with "Stage <n>" or "Step <n>"; a node belongs to the
innermost stage group that contains it. Each sub workflow <master>_Stage<nnn>.json holds exactly that stage's nodes,
links, inner groups and subgraph definitions, copied unchanged. A link that comes from another stage becomes an
"INPUT : ..." loader node (the stages share no links):
  IMAGE   -> Load Image (from Outputs), set to the newest file the source Save node wrote;
  FILE_3D -> Load 3D (Advanced), set to the newest matching GLB in input/3d (copy the source stage's output there);
  STRING  -> Text (Multiline), or the filename of an explicitly connected native cache loader;
  MESH -> Save and Load Native Mesh when crossing into a later stage;
  VOXEL from a native cache saver -> Load Voxel Colors.
Links that go to later stages are dropped. Subs are written next to the master and regenerated whenever the master
is saved; never edit them.
"""
import copy
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path

STAGE = re.compile(r'^\s*(?:stage|step|aşama)\s*0*(\d+)\b', re.I)
AUTO_STAGE = re.compile(r'^\s*(?:stage|step|aşama)\s*(?::|$)', re.I)
OUTPUT_LABEL = re.compile(r'\boutput\b\s*:?', re.I)  # the source's OUTPUT label is not part of the INPUT name
IMAGE_SAVERS = {'SaveImage', 'SaveImageAdvanced'}
MESH_SAVERS = {'Save3D', 'Save3DAdvanced'}
GEOMETRY_CHECKPOINT = 'CHARACTER_GEOMETRY_CHECKPOINT'
GEOMETRY_SAVER = 'CharacterStudioSaveGeometryCheckpoint'
GEOMETRY_LOADER = 'CharacterStudioGeometryCheckpointFile'
NATIVE_CACHES = {
    'MESH': ('CharacterStudioSaveNativeMesh', 'CharacterStudioLoadNativeMesh', 'mesh', r'csmesh\.pt'),
    'VOXEL': ('CharacterStudioSaveVoxelColors', 'CharacterStudioLoadVoxelColors', 'voxel_colors', r'csvox\.pt'),
}
HANDED_OVER = {'CharacterStudioHeadBodySplit'}  # its results are handed over by Character Studio v2 (no Save node needed)
TEXT_NODES = {'PrimitiveString', 'PrimitiveStringMultiline'}
LOG = '[Character Studio Stage Workflows]'


def inside(node, box):
    """A node belongs to a group when its centre (title bar included, 30 px above pos) lies inside the group,
    so a node sticking out of its frame a little still belongs to it."""
    x, y = node['pos'][0], node['pos'][1]; w, h = (node.get('size') or [0, 0])[:2]
    cx, cy = x + w / 2, y - 30 + (h + 30) / 2
    gx, gy, gw, gh = box
    return gx <= cx <= gx + gw and gy <= cy <= gy + gh


def contains(outer, inner):
    return (inner[0] >= outer[0] and inner[1] >= outer[1] and inner[0]+inner[2] <= outer[0]+outer[2]
            and inner[1]+inner[3] <= outer[1]+outer[3])


def stages_of(master, registry=None):
    """Use explicit legacy IDs or stable auto IDs keyed by the ComfyUI group ID."""
    registry = {} if registry is None else registry
    assigned = registry.setdefault('assigned', {})
    reserved = set(registry.get('reserved', []))
    live_keys = {str(g['id']) for g in master.get('groups', []) if 'id' in g}
    for key in list(assigned):
        if key not in live_keys:
            reserved.add(assigned.pop(key))
    stages, pending = {}, []
    for group in master.get('groups', []):
        title = group.get('title', '')
        match = STAGE.match(title)
        if match:
            number = int(match.group(1))
            if number in stages:
                raise ValueError(f'two groups use stage ID {number}')
            stages[number] = group
        elif AUTO_STAGE.match(title):
            if 'id' not in group:
                raise ValueError('Create the Stage group in ComfyUI first so it has a stable group ID')
            pending.append(group)
    explicit = set(stages)
    by_explicit = {number:str(group.get('id')) for number,group in stages.items()}
    for key,number in assigned.items():
        if number in explicit and by_explicit[number] != key:
            raise ValueError(f'stage ID {number} already belongs to an automatically assigned group')
    used = set(assigned.values()) | reserved | explicit
    next_id = max(used, default=0)+1
    for group in pending:
        key = str(group['id'])
        if key not in assigned:
            assigned[key] = next_id
            next_id += 1
        number = assigned[key]
        if number in stages:
            raise ValueError(f'duplicate ComfyUI group ID for stage {number}')
        stages[number] = group
    # Never recycle an ID: older characters may still have results filed under it.
    registry['reserved'] = sorted(used | set(assigned.values()))
    registry['automatic'] = [assigned[str(g['id'])] for g in pending]
    owner, loose = {}, []
    for node in master['nodes']:
        found = [(g['bounding'][2]*g['bounding'][3], n) for n, g in stages.items() if inside(node, g['bounding'])]
        if found: owner[node['id']] = min(found)[1]
        else: loose.append(node['id'])
    return stages, owner, loose


def widget(node, name):
    named = node.get('widgets_values_named') or {}
    if name in named: return named[name]
    values = node.get('widgets_values') or []
    if isinstance(values, dict): return values.get(name)
    return values[0] if values and isinstance(values[0], str) else None


def newest(folder, prefix, extensions):
    """Newest file under folder whose name is prefix + _<counter>[_].<ext> (prefix may include subfolders)."""
    if not prefix: return None
    base = Path(folder)/prefix
    pattern = re.compile(re.escape(base.name)+r'_\d+_?\.('+'|'.join(extensions)+r')$', re.I)
    if not base.parent.is_dir(): return None
    files = [p for p in base.parent.iterdir() if p.is_file() and pattern.match(p.name)]
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def input_default(kind, source, dirs):
    if kind == 'STRING' and source.get('type') in TEXT_NODES and source.get('mode') not in (2, 4):
        connected = any(i.get('name') == 'value' and i.get('link') is not None for i in source.get('inputs') or [])
        value = widget(source, 'value')
        if not connected and isinstance(value, str):
            return value
    if kind == 'IMAGE' and source['type'] in IMAGE_SAVERS:
        found = newest(dirs['output'], widget(source, 'filename_prefix'), ['png', 'webp', 'jpg', 'jpeg'])
        if found: return Path(os.path.relpath(found, dirs['output'])).as_posix()+' [output]'
    if kind in NATIVE_CACHES and source['type'] == NATIVE_CACHES[kind][0]:
        folder = Path(dirs['output']) / 'CharacterStudioCache'
        prefix = widget(source, 'filename_prefix')
        if prefix and (folder / prefix).resolve().is_relative_to(folder.resolve()):
            found = newest(folder, prefix, [NATIVE_CACHES[kind][3]])
            if found is not None and found.resolve().is_relative_to(folder.resolve()):
                return str(found.resolve())
        return ''
    if kind == GEOMETRY_CHECKPOINT and source['type'] == GEOMETRY_SAVER:
        found = newest(dirs['output'], widget(source, 'filename_prefix'), [r'csgeo\.pt'])
        return found.relative_to(dirs['output']).as_posix() if found else ''
    if kind == 'FILE_3D' and source['type'] in MESH_SAVERS:
        prefix = widget(source, 'filename_prefix') or ''
        found = None
        for path in sorted((Path(dirs['input'])/'3d').rglob('*.glb'), key=lambda p: -p.stat().st_mtime) \
                if (Path(dirs['input'])/'3d').is_dir() else []:
            if re.match(re.escape(Path(prefix).name)+r'_\d+_?\.glb$', path.name, re.I): found = path; break
        if found: return Path(os.path.relpath(found, dirs['input'])).as_posix()
        return 'none'
    return ''


def loader(node_id, kind, title, value, pos):
    """Built-in loader node, serialized as the ComfyUI front end stores it."""
    base = {'id': node_id, 'pos': pos, 'flags': {}, 'order': 0, 'mode': 0, 'title': title}
    if kind == 'IMAGE':
        return {**base, 'type': 'LoadImageOutput', 'size': [340, 380],
                'inputs': [{'localized_name': 'image', 'name': 'image', 'type': 'COMBO', 'widget': {'name': 'image'}, 'link': None},
                           {'localized_name': 'choose file to upload', 'name': 'upload', 'type': 'IMAGEUPLOAD',
                            'widget': {'name': 'upload'}, 'link': None}],
                'outputs': [{'localized_name': 'IMAGE', 'name': 'IMAGE', 'type': 'IMAGE', 'links': []},
                            {'localized_name': 'MASK', 'name': 'MASK', 'type': 'MASK', 'links': []}],
                'properties': {'cnr_id': 'comfy-core', 'Node name for S&R': 'LoadImageOutput'},
                'widgets_values': [value, 'image']}
    if kind == 'FILE_3D':
        return {**base, 'type': 'Load3DAdvanced', 'size': [400, 450], 'inputs': [],
                'outputs': [{'name': 'model_3d', 'type': 'FILE_3D', 'links': []},
                            {'name': 'model_3d_info', 'type': 'LOAD3D_MODEL_INFO', 'links': []},
                            {'name': 'camera_info', 'type': 'LOAD3D_CAMERA', 'links': []},
                            {'name': 'width', 'type': 'INT', 'links': []}, {'name': 'height', 'type': 'INT', 'links': []}],
                'properties': {'cnr_id': 'comfy-core', 'Node name for S&R': 'Load3DAdvanced'},
                'widgets_values': [value, {}, 1024, 1024]}
    if kind == GEOMETRY_CHECKPOINT or kind in NATIVE_CACHES:
        node_type, output = NATIVE_CACHES[kind][1:3] if kind in NATIVE_CACHES else (GEOMETRY_LOADER, 'checkpoint')
        return {**base, 'type': node_type, 'size': [350, 80],
                'inputs': [{'name': 'filename', 'type': 'STRING', 'widget': {'name': 'filename'}, 'link': None}],
                'outputs': [{'name': output, 'type': kind, 'links': []}],
                'properties': {'Node name for S&R': node_type}, 'widgets_values': [value]}
    if kind == 'STRING':
        return {**base, 'type': 'PrimitiveStringMultiline', 'size': [400, 200],
                'inputs': [{'localized_name': 'value', 'name': 'value', 'type': 'STRING', 'widget': {'name': 'value'}, 'link': None}],
                'outputs': [{'localized_name': 'STRING', 'name': 'STRING', 'type': 'STRING', 'links': []}],
                'properties': {'cnr_id': 'comfy-core', 'Node name for S&R': 'PrimitiveStringMultiline'},
                'widgets_values': [value]}
    return None


def kind_of(link_type):
    t = str(link_type)
    if 'FILE_3D' in t: return 'FILE_3D'
    return t if t in ('IMAGE', 'STRING', GEOMETRY_CHECKPOINT) else None


def subgraph_ids(nodes, definitions):
    known = {d['id']: d for d in definitions}
    found, todo = set(), [n['type'] for n in nodes]
    while todo:
        t = todo.pop()
        if t in known and t not in found:
            found.add(t); todo.extend(n['type'] for n in known[t].get('nodes', []))
    return found


def mesh_handoffs(master, owner, nodes, first_id, master_name):
    saver, _, socket, _ = NATIVE_CACHES['MESH']
    sources = set()
    for _, origin, slot, target, _, link_type, *_ in master.get('links', []):
        source_stage, target_stage = owner.get(origin), owner.get(target)
        if (link_type == 'MESH' and source_stage is not None and target_stage is not None
                and source_stage < target_stage and nodes[origin]['type'] != saver
                and nodes[origin].get('mode') not in (2, 4) and nodes[target].get('mode') not in (2, 4)):
            sources.add((origin, slot))
    handoffs = {}
    saved = (master.get('extra', {}).get('character_studio_tab', {}).get('meshHandoffs') or {})
    used = set(nodes)
    reserved = {v['node'] for v in saved.values()}
    available = (i for i in range(first_id, first_id + len(sources) + len(reserved) + 1) if i not in reserved)
    for origin, slot in sorted(sources):
        identity = saved.get(f'{origin}:{slot}', {})
        node_id = identity.get('node')
        if node_id is None:
            node_id = next(available)
        if node_id in used:
            raise ValueError(f'Native mesh handoff ID {node_id} is already used')
        used.add(node_id)
        source = nodes[origin]
        label = source.get('title') or source['type']
        x, y = source['pos']
        prefix = identity.get('prefix') or f"StageHandoffs/{Path(master_name).stem}/Stage{owner[origin]:03d}/mesh_{origin}_{slot}"
        handoffs[origin, slot] = {
            'id': node_id, 'type': saver, 'pos': [x, y + source['size'][1] + 50],
            'size': [310, 100], 'flags': {}, 'order': 0, 'mode': 0,
            'title': f'OUTPUT : {label} mesh', 'inputs': [{'name': socket, 'type': 'MESH', 'link': None}],
            'outputs': [{'name': socket, 'type': 'MESH', 'links': None},
                        {'name': 'cache_path', 'type': 'STRING', 'links': None}],
            'properties': {'Node name for S&R': saver}, 'widgets_values': [prefix, True],
        }
    return handoffs


def build(master, number, stages, owner, dirs, master_name):
    group = stages[number]
    ids = {i for i, s in owner.items() if s == number}
    by_id = {n['id']: n for n in master['nodes']}
    nodes = {i: copy.deepcopy(by_id[i]) for i in ids}
    links, incoming, dropped = [], {}, set()
    for link in master.get('links', []):
        lid, origin, slot, target, tslot, ltype = link[:6]
        if origin in ids and target in ids: links.append(copy.deepcopy(link))
        elif target in ids: incoming.setdefault((origin, slot, json.dumps(ltype)), []).append(link)
        elif origin in ids: dropped.add(lid)
    for node in nodes.values():
        for out in node.get('outputs') or []:
            if out.get('links'): out['links'] = [l for l in out['links'] if l not in dropped] or None
    next_node = max([master.get('last_node_id', 0)]+list(by_id))+1
    next_link = max([master.get('last_link_id', 0)]+[l[0] for l in master.get('links', [])])+1
    handoffs = mesh_handoffs(master, owner, by_id, next_node, master_name)
    next_node = max([next_node-1] + [s['id'] for s in handoffs.values()]) + 1
    for (origin, slot), saver in handoffs.items():
        if origin not in ids:
            continue
        saver['inputs'][0]['link'] = next_link
        links.append([next_link, origin, slot, saver['id'], 0, 'MESH'])
        out = nodes[origin]['outputs'][slot]
        out['links'] = [*(out.get('links') or []), next_link]
        nodes[saver['id']] = saver
        next_link += 1
    inputs, problems, stacked = [], [], {}
    for (origin, slot, ltype), group_links in sorted(incoming.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        ltype = json.loads(ltype); kind = kind_of(ltype); source = by_id[origin]
        name = re.sub(r'\s{2,}', ' ', OUTPUT_LABEL.sub('', source.get('title') or source['type'])).strip(' :·-') or source['type']
        outs = source.get('outputs') or []
        if sum(1 for o in outs if o.get('links')) > 1 and slot < len(outs): name += f" · {outs[slot].get('name')}"
        title = f'INPUT : {name}'
        source_location = {'stage': owner.get(origin), 'node': origin, 'slot': slot}
        handoff = handoffs.get((origin, slot)) if ltype == 'MESH' else None
        if handoff is not None:
            source = handoff
            source_location.update(node=handoff['id'], slot=0)
        cache_kind = next((key for key, cache in NATIVE_CACHES.items() if cache[0] == source['type']), None)
        if cache_kind is not None:
            if ltype == cache_kind:
                kind = cache_kind
            elif ltype == 'STRING':
                for link in group_links[:]:
                    target = nodes[link[3]]
                    put = target['inputs'][link[4]]
                    if target['type'] != NATIVE_CACHES[cache_kind][1] or put['name'] != 'filename':
                        continue
                    put['link'] = None
                    value = input_default(cache_kind, source, dirs)
                    prior_title = target.get('title') or ''
                    target['title'] = prior_title if re.match(r'^INPUT\b', prior_title, re.I) else title
                    target['widgets_values'] = [value]
                    if 'widgets_values_named' in target:
                        target['widgets_values_named']['filename'] = value
                    inputs.append({'title': target['title'], 'node': target['id'],
                                   'from': {'stage': owner.get(origin), 'node': origin, 'slot': slot},
                                   'type': ltype, 'value': value})
                    group_links.remove(link)
                if not group_links:
                    continue
        first = nodes[group_links[0][3]]
        x, y = first['pos'][0]-480, first['pos'][1]+stacked.get(group_links[0][3], 0)
        stacked[group_links[0][3]] = stacked.get(group_links[0][3], 0)+480
        node = loader(next_node, kind, title, input_default(kind, source, dirs), [x, y]) if kind else None
        if node is None:
            problems.append(f'{title}: no built-in loader for type {ltype}; input left unconnected')
            for link in group_links:
                for put in nodes[link[3]].get('inputs') or []:
                    if put.get('link') == link[0]: put['link'] = None
            continue
        next_node += 1
        if kind == 'IMAGE' and source['type'] not in IMAGE_SAVERS and source['type'] not in HANDED_OVER:
            problems.append(f'{title}: stage {owner.get(origin)} does not save this image (no Save node), so there is no file to load')
        if kind == GEOMETRY_CHECKPOINT and source['type'] != GEOMETRY_SAVER:
            problems.append(f'{title}: stage {owner.get(origin)} does not save a geometry checkpoint')
        direct_text = (source['type'] in TEXT_NODES and source.get('mode') not in (2, 4)
                       and isinstance(widget(source, 'value'), str)
                       and not any(i.get('name') == 'value' and i.get('link') is not None for i in source.get('inputs') or []))
        if kind == 'STRING' and source['type'] not in HANDED_OVER and not direct_text:
            problems.append(f'{title}: text from stage {owner.get(origin)}; fill it in before running')
        for link in group_links:
            new = [next_link, node['id'], 0, link[3], link[4], link[5]]; next_link += 1
            links.append(new); node['outputs'][0]['links'].append(new[0])
            for put in nodes[link[3]].get('inputs') or []:
                if put.get('link') == link[0]: put['link'] = new[0]
        nodes[node['id']] = node
        inputs.append({'title': title, 'from': source_location,
                       'type': ltype, 'value': node['widgets_values'][0]})
    external = (master.get('extra', {}).get('character_studio_tab', {}).get('externalInputs') or {})
    for node_id, entry in external.items():
        node = nodes.get(int(node_id))
        if node is not None:
            title = node.get('title') or entry['title']
            nodes[int(node_id)]['title'] = title
            inputs.append({**entry, 'title':title, 'node':int(node_id)})
    box = group['bounding']
    groups = [copy.deepcopy(g) for g in master.get('groups', []) if contains(box, g['bounding'])]
    if inputs:  # widen the stage group over the INPUT nodes placed on its left
        left = min(n['pos'][0] for n in nodes.values())-40
        for g in groups:
            if g['id'] == group['id'] and left < g['bounding'][0]:
                g['bounding'] = [left, box[1], box[2]+box[0]-left, box[3]]
    definitions = copy.deepcopy(master.get('definitions') or {})
    if 'subgraphs' in definitions:
        keep = subgraph_ids(nodes.values(), definitions['subgraphs'])
        definitions['subgraphs'] = [d for d in definitions['subgraphs'] if d['id'] in keep]
    extra = {k: copy.deepcopy(v) for k, v in (master.get('extra') or {}).items() if k not in ('ue_links', 'links_added_by_ue', 'ds', 'character_studio_tab')}
    g = next(g for g in groups if g['id'] == group['id'])['bounding']
    extra['ds'] = {'scale': 0.5, 'offset': [-g[0]+60, -g[1]+80]}
    extra['character_studio'] = {'generatedFrom': master_name, 'stage': number, 'stageTitle': group['title'],
                                 'inputs': inputs, 'problems': problems,
                                 'note': 'Generated from the master workflow; regenerated whenever the master is saved. Do not edit.'}
    sub = {k: copy.deepcopy(v) for k, v in master.items() if k not in ('nodes', 'links', 'groups', 'definitions', 'extra')}
    sub.update({'id': str(uuid.uuid5(uuid.NAMESPACE_URL, f"{master.get('id')}/stage/{number}")),
                'last_node_id': max(nodes, default=0), 'last_link_id': max([l[0] for l in links], default=0),
                'nodes': [nodes[i] for i in sorted(nodes)], 'links': sorted(links, key=lambda l: l[0]),
                'groups': groups, 'definitions': definitions, 'extra': extra})
    return sub


def generate(master_path, dirs):
    """Write <master>_Stage<nnn>.json for every stage; remove subs of stages that no longer exist."""
    master_path = Path(master_path)
    master = json.loads(master_path.read_text(encoding='utf-8-sig'))
    state_path = master_path.parent.parent / 'settings' / f'{master_path.stem}.stage-ids.json'
    # Keep metadata out of the active workflow folder; never change the ComfyUI master.
    registry = json.loads(state_path.read_text(encoding='utf-8')) if state_path.is_file() else {}
    tab = master.get('extra', {}).get('character_studio_tab', {}).get('tab')
    registry_base = {'creation':20000,'clothes':30000,'armor':40000,'headwear':50000,
                     'accessories':60000,'tryon':70000,'export':80000}.get(tab)
    if registry_base is not None and not registry.get('reserved'):
        registry['reserved'] = [registry_base]
    stages, owner, loose = stages_of(master, registry)
    automatic=set(registry['automatic'])
    dependencies={n:set() for n in automatic}
    consumers={n:set() for n in automatic}
    for link in master.get('links', []):
        source,target=owner.get(link[1]),owner.get(link[3])
        if source is None or target is None or source==target:
            continue
        if target in automatic:dependencies[target].add(source)
        if source in automatic:consumers[source].add(target)
    registry['dependencies']={str(n):sorted(v) for n,v in dependencies.items()}
    registry['consumers']={str(n):sorted(v) for n,v in consumers.items()}
    if loose: print(f'{LOG} {master_path.name}: nodes outside every stage group are left out: {loose}', flush=True)
    written, wanted = [], set()
    for number in sorted(stages):
        target = master_path.with_name(f'{master_path.stem}_Stage{number:03d}.json'); wanted.add(target.name)
        sub=build(master, number, stages, owner, dirs, master_path.name)
        if number in automatic:
            sub['extra']['character_studio']['automaticStageId']=True
        text = json.dumps(sub, indent=1, ensure_ascii=False)
        if not target.is_file() or target.read_text(encoding='utf-8') != text:
            temp = target.with_suffix('.json.tmp'); temp.write_text(text, encoding='utf-8'); os.replace(temp, target)
            written.append(target.name)
    track=json.dumps(registry,indent=2,ensure_ascii=False)
    if not state_path.is_file() or state_path.read_text(encoding='utf-8') != track:
        state_path.parent.mkdir(parents=True,exist_ok=True)
        temp=state_path.with_suffix('.tmp')
        temp.write_text(track,encoding='utf-8')
        os.replace(temp,state_path)
    for old in master_path.parent.glob(f'{master_path.stem}_Stage[0-9]*.json'):
        if not re.fullmatch(rf'{re.escape(master_path.stem)}_Stage[0-9]+[.]json',old.name):
            continue
        if old.name in wanted: continue
        try: generated = json.loads(old.read_text(encoding='utf-8'))['extra']['character_studio']['generatedFrom'] == master_path.name
        except Exception: generated = False
        if generated: old.unlink(); written.append(f'{old.name} (removed)')
    return written, sorted(stages)


def watch(masters, dirs, every=2.0):
    """Regenerate the subs at start-up and whenever a master file changes (checked every few seconds)."""
    seen = {}

    def loop():
        while True:
            for path in masters:
                key = None
                try:
                    stat = Path(path).stat(); key = (stat.st_mtime_ns, stat.st_size)
                    if seen.get(path) == key: continue
                    time.sleep(.5)
                    if (Path(path).stat().st_mtime_ns, Path(path).stat().st_size) != key: continue  # still being written
                    seen[path] = key
                    written, numbers = generate(path, dirs)
                    if written: print(f'{LOG} {Path(path).name}: stages {numbers}; updated {written}', flush=True)
                except FileNotFoundError:
                    seen.pop(path, None)
                except Exception as error:
                    seen[path] = key  # retry after the next save
                    print(f'{LOG} {Path(path).name}: {error}', flush=True)
            time.sleep(every)
    threading.Thread(target=loop, name='character-studio-stage-workflows', daemon=True).start()


def move_masters(moves):
    """One-time move of a master to its new folder (only if the target does not exist yet); the subs generated next to
    the old location are removed (only files this tool generated from that master)."""
    import shutil
    for source, target in moves:
        source, target = Path(source), Path(target)
        if not source.is_file(): continue
        if target.exists():
            print(f'{LOG} not moving {source}: {target} already exists', flush=True); continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(target))
        removed = []
        for old in source.parent.glob(f'{source.stem}_Stage[0-9][0-9][0-9].json'):
            try: mine = json.loads(old.read_text(encoding='utf-8'))['extra']['character_studio']['generatedFrom'] == source.name
            except Exception: mine = False
            if mine: old.unlink(); removed.append(old.name)
        print(f'{LOG} moved {source} -> {target}; removed old subs {removed}', flush=True)
