"""Convert a saved ComfyUI workflow (the UI format the editor saves) into the API prompt that POST /prompt runs.

Same result as the ComfyUI editor's "Queue": every real node becomes {class_type, inputs}; widget values come from
the node's saved values, connected inputs from its links. Subgraph nodes are expanded into their inner nodes with ids
"<outer id>:<inner id>". Front-end-only nodes (notes, reroutes) are left out. object_info (GET /object_info) tells
which saved values are real inputs.
"""
import json

FRONTEND_ONLY = {'Note', 'MarkdownNote', 'Reroute', 'PrimitiveNode'}
UI_ONLY_VALUES = {'control_after_generate', 'control_before_generate', 'upload', 'refresh'}
MUTED, BYPASSED = 2, 4
WIDGET_TYPES = ('INT', 'FLOAT', 'STRING', 'BOOLEAN', 'COMBO', 'LOAD_3D')
# The 3D viewer widget's state is built by the editor when it queues; a saved workflow stores "" (or nothing).
CAMERA = {'position': {'x': 10, 'y': 10, 'z': 10}, 'target': {'x': 0, 'y': 0, 'z': 0}, 'zoom': 1,
          'cameraType': 'perspective', 'quaternion': {'x': -0.2798481423331213, 'y': 0.3647051996310008,
                                                      'z': 0.11591689595929511, 'w': 0.8804762392171493},
          'fov': 35, 'aspect': 1, 'near': 0.01, 'far': 10000, 'frustum': {'left': -5, 'right': 5, 'top': 5, 'bottom': -5}}


def input_names(spec):
    """Names of every input a node class takes (required, optional)."""
    found = []
    for group in ('required', 'optional'):
        found.extend((spec.get('input') or {}).get(group, {}).keys())
    return found


def widget_order(spec):
    """Widget input names in the order the editor stores them in widgets_values (with UI-only extras)."""
    order = []
    for group in ('required', 'optional'):
        for name, definition in (spec.get('input') or {}).get(group, {}).items():
            kind = definition[0] if isinstance(definition, (list, tuple)) and definition else definition
            options = definition[1] if isinstance(definition, (list, tuple)) and len(definition) > 1 and isinstance(definition[1], dict) else {}
            if options.get('forceInput'): continue
            if isinstance(kind, list) or kind in WIDGET_TYPES or options.get('image_upload') \
                    or str(kind).startswith('COMFY_DYNAMICCOMBO'):
                order.append(name)
                if options.get('control_after_generate'): order.append('control_after_generate')
                if options.get('image_upload'): order.append('upload')
    return order


def widget_values(node, spec):
    """{input name: saved value} for the node's widgets."""
    named = node.get('widgets_values_named')
    if isinstance(named, dict):
        values = dict(named)
    else:
        raw = node.get('widgets_values') or []
        values = dict(zip(widget_order(spec), raw)) if isinstance(raw, list) else dict(raw)
    known = set(input_names(spec))
    values = {k: v for k, v in values.items()
              if k not in UI_ONLY_VALUES and (k in known or k.split('.', 1)[0] in known)}
    for group in ('required', 'optional'):  # 3D viewer state: what the editor sends for an untouched viewer
        for name, definition in (spec.get('input') or {}).get(group, {}).items():
            if isinstance(definition, (list, tuple)) and definition and definition[0] == 'LOAD_3D' \
                    and not (isinstance(values.get(name), dict) and 'camera_info' in values[name]):
                outputs = {'image': '', 'mask': '', 'normal': '', 'recording': ''} if spec.get('output_node') else {}
                values[name] = {**outputs, 'camera_info': dict(CAMERA), 'model_3d_info': []}
    return values


class Scope:
    """One graph level (the workflow, or a subgraph definition inside an expanded node)."""

    def __init__(self, nodes, links, prefix='', parent=None, outer=None):
        self.nodes = {n['id']: n for n in nodes}
        self.links = {}
        for link in links or []:
            if isinstance(link, dict):
                self.links[link['id']] = (link['origin_id'], link['origin_slot'], link['target_id'], link['target_slot'])
            else:
                self.links[link[0]] = (link[1], link[2], link[3], link[4])
        self.prefix, self.parent, self.outer = prefix, parent, outer


class Converter:
    def __init__(self, workflow, object_info):
        self.info = object_info
        self.subgraphs = {d['id']: d for d in (workflow.get('definitions') or {}).get('subgraphs', [])}
        self.prompt = {}
        self.root = Scope(workflow['nodes'], workflow.get('links'))
        self.problems = []

    # --- where a value for an input comes from -------------------------------------------------------------------
    def source(self, scope, link_id):
        """Resolve a link to [api node id, output slot] or ('value', constant) or None."""
        if link_id is None or link_id not in scope.links: return None
        origin, slot, _, _ = scope.links[link_id]
        if origin == -10:  # a subgraph input: take what feeds the outer node's matching input
            outer_node, outer_scope = scope.outer
            definition = self.subgraphs[outer_node['type']]
            name = definition['inputs'][slot]['name']
            put = next((i for i in outer_node.get('inputs') or [] if i['name'] == name), None)
            if put is not None and put.get('link') is not None:
                return self.source(outer_scope, put['link'])
            named = outer_node.get('widgets_values_named') or {}
            if name in named: return ('value', named[name])
            return None
        node = scope.nodes.get(origin)
        if node is None: return None
        if node['type'] == 'Reroute':
            return self.source(scope, (node.get('inputs') or [{}])[0].get('link'))
        if node.get('mode') == BYPASSED:
            kind = (node.get('outputs') or [])[slot].get('type') if slot < len(node.get('outputs') or []) else None
            for put in node.get('inputs') or []:
                if put.get('link') is not None and put.get('type') == kind:
                    return self.source(scope, put['link'])
            return None
        if node['type'] in self.subgraphs:  # an output of an expanded subgraph: the inner node feeding it
            definition = self.subgraphs[node['type']]
            inner = Scope(definition['nodes'], definition.get('links'), f"{scope.prefix}{node['id']}:", scope, (node, scope))
            for link_id2 in definition['outputs'][slot].get('linkIds') or []:
                found = self.source(inner, link_id2)
                if found is not None: return found
            return None
        return [f"{scope.prefix}{origin}", slot]

    # --- nodes ---------------------------------------------------------------------------------------------------
    def add(self, scope, node):
        if node['type'] in FRONTEND_ONLY or node.get('mode') in (MUTED, BYPASSED): return
        if node['type'] in self.subgraphs:
            definition = self.subgraphs[node['type']]
            inner = Scope(definition['nodes'], definition.get('links'), f"{scope.prefix}{node['id']}:", scope, (node, scope))
            for child in definition['nodes']: self.add(inner, child)
            return
        spec = self.info.get(node['type'])
        if spec is None:
            self.problems.append(f"node {scope.prefix}{node['id']}: ComfyUI has no node type {node['type']!r}")
            spec = {}
        inputs = widget_values(node, spec) if spec else {}
        for put in node.get('inputs') or []:
            if put.get('link') is None: continue
            found = self.source(scope, put['link'])
            if found is None: inputs.pop(put['name'], None); continue
            inputs[put['name']] = found[1] if isinstance(found, tuple) else found
        self.prompt[f"{scope.prefix}{node['id']}"] = {'class_type': node['type'], 'inputs': inputs,
                                                      '_meta': {'title': node.get('title') or node['type']}}

    def run(self):
        for node in self.root.nodes.values(): self.add(self.root, node)
        return self.prompt


def to_prompt(workflow, object_info):
    """(api prompt, problems)."""
    converter = Converter(workflow, object_info)
    return converter.run(), converter.problems


if __name__ == '__main__':  # python workflow_api.py <workflow.json> <object_info.json>
    import sys
    prompt, problems = to_prompt(json.load(open(sys.argv[1], encoding='utf-8')), json.load(open(sys.argv[2], encoding='utf-8')))
    print(json.dumps({'prompt': prompt, 'problems': problems}, indent=1))
