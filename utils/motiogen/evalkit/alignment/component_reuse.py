"""Reuse measured conversion results only when their numerical inputs agree.

This proves equivalence of one observation calculation, not of the scheduler,
new optical sites, anatomical accuracy, a complete A object, or downstream K.
Old reports are immutable. Rebinding never pretends to execute their motions.
"""
from __future__ import annotations
import ast
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from .artifacts import asset, identity, verify_asset, write_new


# These nodes do not execute in the selected observation calculation. All
# other AST nodes (including imports, globals and function defaults) must agree.
NONNUMERICAL = {
    'python/scripts/osim_functional_frame_alignment.py': {'register', 'run'},
    'utils/motiogen/evalkit/alignment/source_observations.py': {'bind_mapping_evidence'},
    'utils/motiogen/evalkit/alignment/quantized_frames.py': {'summarize'},
    'utils/motiogen/evalkit/alignment/mvnx_anatomical.py': {'summarize'},
}


def numerical_ast(payload, relative):
    module = ast.parse(payload)
    selected = []
    for node in module.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in NONNUMERICAL.get(relative, set()):
            if (not isinstance(node, ast.FunctionDef) or node.decorator_list or node.args.defaults
                    or any(v is not None for v in node.args.kw_defaults) or node.returns is not None
                    or any(a.annotation is not None for a in node.args.posonlyargs+node.args.args+node.args.kwonlyargs)):
                raise ValueError('Excluded reporting definition has unverified definition-time effects')
            continue
        if (relative == 'python/scripts/osim_functional_frame_alignment.py' and isinstance(node, ast.If)
                and ast.dump(node.test) == ast.dump(ast.parse("__name__ == '__main__'", mode='eval').body)):
            continue
        selected.append(node)
    return ast.dump(ast.Module(body=selected, type_ignores=[]), include_attributes=False)


def native_model_tree(payload):
    """Every XML property except explicitly optical marker objects must agree."""
    root = ET.fromstring(payload)
    markers = root.find('.//MarkerSet/objects')
    if markers is None:
        raise ValueError('Complete model marker set required for equivalence')
    for marker in list(markers):
        if marker.tag == 'Marker' and '__optical_' in marker.get('name', ''):
            markers.remove(marker)
    def tree(e):
        return e.tag, sorted(e.attrib.items()), (e.text or '').strip(), tuple(tree(c) for c in e)
    return tree(root)


def references(value):
    if isinstance(value, dict):
        if set(value) == {'path', 'sha256'}:
            yield value
        else:
            for child in value.values():
                yield from references(child)
    elif isinstance(value, list):
        for child in value:
            yield from references(child)


def audit(config, output, root):
    import shutil
    from osim_alignment import environment
    from .source_observations import native_observation_map
    producer = [asset(config), asset(Path(__file__)), asset(root/'python/scripts/osim_component_reuse.py')]
    snapshot = output.with_name(output.stem+'_implementation')
    snapshot.mkdir(parents=True, exist_ok=False)
    for ref in producer:
        source = Path(ref['path'])
        target = snapshot/source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    registration = write_new(output.with_name(output.stem+'_registration.json'),
                             {'identity': producer, 'environment': environment(), 'motion_reexecution': False})
    cfg = json.loads(config.read_text())
    verified = {}
    def check(ref):
        if ref['path'] in verified and verified[ref['path']] != ref['sha256']:
            raise ValueError('Conflicting content identities')
        if ref['path'] not in verified:
            verify_asset(ref)
            verified[ref['path']] = ref['sha256']
    def read(ref):
        check(ref)
        return json.loads(Path(ref['path']).read_text())
    tasks = []
    for spec in cfg['tasks']:
        new_path, index_path = root/spec['new_registration'], root/spec['old_index']
        new = read(asset(new_path))
        index = read(asset(index_path))
        old_path = Path(index['registration']['path'])
        old = read(index['registration'])
        if old['environment'] != new['environment'] or new['environment'] != environment():
            raise ValueError('Numerical environment changed; rerun required')
        strip = lambda c: {k: v for k, v in c.items() if k not in ('candidate_index', 'revision')}
        if strip(old['config']) != strip(new['config']):
            raise ValueError('Observation algorithm, numerical bound or source configuration changed')
        if (old['original_records'], old['original_frames']) != (new['original_records'], new['original_frames']):
            raise ValueError('Original denominator changed')
        code = []
        old_refs = {r['path']: r for r in old['identity']}
        new_refs = {r['path']: r for r in new['identity']}
        def code_paths(refs):
            return {p for p in refs if Path(p).is_relative_to(root)
                    and Path(p).relative_to(root).parts[0] in ('utils', 'python')}
        if code_paths(old_refs) != code_paths(new_refs):
            raise ValueError('Dependency set changed; equivalence not proven')
        for p in sorted(code_paths(old_refs)):
            relative = str(Path(p).relative_to(root))
            snapshots = []
            for reg, refs in ((old_path, old_refs), (new_path, new_refs)):
                path = reg.with_name(reg.stem+'_implementation')/relative
                ref = asset(path)
                if ref['sha256'] != refs[p]['sha256']:
                    raise ValueError('Frozen implementation snapshot changed')
                check(ref)
                snapshots.append(path)
            check(new_refs[p])
            if numerical_ast(snapshots[0].read_text(), relative) != numerical_ast(snapshots[1].read_text(), relative):
                raise ValueError('Numerical implementation changed: '+relative)
            code.append({'path': relative, 'old': asset(snapshots[0]), 'new': asset(snapshots[1]),
                         'excluded_nonnumerical_nodes': sorted(NONNUMERICAL.get(relative, set())),
                         'selected_AST_identical': True})
        prior = {a['actor_id']: a for a in old['actors']}
        current = {a['actor_id']: a for a in new['actors']}
        results = {a['actor_id']: a['result'] for a in index['actors']}
        if set(prior) != set(current) or set(prior) != set(results):
            raise ValueError('Complete original actor roster must agree')
        actors = []
        for aid, before in prior.items():
            after = current[aid]
            projection = lambda a: {k: v for k, v in a.items() if k != 'candidate'}
            if projection(before) != projection(after):
                raise ValueError('Source values, ordering, clocks, admission or calibration roles changed')
            for ref in references(projection(before)):
                check(ref)
            old_candidate, new_candidate = read(before['candidate']), read(after['candidate'])
            if old_candidate['actor_id'] != aid or new_candidate['actor_id'] != aid:
                raise ValueError('Candidate belongs to another actor')
            if old_candidate.get('mapping') != new_candidate.get('mapping'):
                raise ValueError('Native local transform changed')
            if bool(old_candidate.get('model')) != bool(new_candidate.get('model')):
                raise ValueError('Missing model cannot acquire equivalence or qualification')
            model_proof = None
            if old_candidate.get('model'):
                for candidate in (old_candidate, new_candidate):
                    for key in ('model', 'mapping', 'observation_bundle','model_observation_bundle'):
                        if candidate.get(key):
                            check(candidate[key])
                    source = read(before['records'][0]['result'])
                    native_observation_map(candidate, source['definition'])
                    bundle=candidate.get('observation_bundle') or candidate.get('model_observation_bundle')
                    if bundle: check(read(bundle)['optical_mapping'])
                lhs = native_model_tree(Path(old_candidate['model']['path']).read_bytes())
                rhs = native_model_tree(Path(new_candidate['model']['path']).read_bytes())
                if lhs != rhs:
                    raise ValueError('Actor mechanics or native local sites changed')
                model_proof = {'old_model': old_candidate['model'], 'new_model': new_candidate['model'],
                               'non_optical_XML_identical': True, 'native_mapping': new_candidate['mapping'],
                               'old_and_new_observation_bundles_validated': True}
            result = read(results[aid])
            for record in result.get('records', []):
                if 'result' in record:
                    value = read(record['result'])
                    for key in ('complete_masks', 'failure_masks', 'original_joint_fields'):
                        if value.get(key):
                            check(value[key])
            actors.append({'actor_id': aid, 'old_candidate': before['candidate'], 'new_candidate': after['candidate'],
                           'model_equivalence': model_proof, 'source_inputs_and_roles_identical': True,
                           'previous_result': results[aid], 'previous_status': result['status'],
                           'records_previously_evaluated': len(result.get('records', [])),
                           'frames_previously_evaluated': sum(r.get('frames', 0) for r in result.get('records', [])),
                           'new_motion_evaluation': False, 'A_qualified': False})
        tasks.append({'task': spec['task'], 'old_index': asset(index_path), 'new_registration': asset(new_path),
                      'numerical_implementation': code, 'actors': actors,
                      'original_records': old['original_records'], 'original_frames': old['original_frames'],
                      'motion_reexecution': False, 'observation_computation_equivalent': True})
    for path, digest in verified.items():
        verify_asset({'path': path, 'sha256': digest})
    for ref in producer:
        verify_asset(ref)
    return write_new(output, {'registration': registration, 'config': producer[0], 'implementation': producer[1], 'tasks': tasks,
        'source_dependencies_verified': len(verified), 'new_motion_evaluation': False,
        'scope': 'Identical numerical observation computation only. Excludes changed optical attachments, scheduler behavior, anatomical measurement, ROM, complete A and downstream K.',
        'A_qualified': False, 'K_allowed': False})


def bind(proof_path, candidate_index, output):
    """Rebind definitions to the equivalent model; old numerical reports stay old."""
    proof_ref = asset(proof_path)
    proof = json.loads(proof_path.read_text())
    verify_asset(proof['implementation'])
    if (proof.get('A_qualified') is not False or proof.get('new_motion_evaluation') is not False
            or not all(t['observation_computation_equivalent'] for t in proof['tasks'])):
        raise ValueError('Explicit unqualified component equivalence proof required')
    tasks = {t['task']: {a['actor_id']: a for a in t['actors']} for t in proof['tasks']}
    if set(tasks) != {'native_points', 'c3d_points', 'native_angles'}:
        raise ValueError('Every affected source component needs its own reuse proof')
    current = json.loads(candidate_index.read_text())
    ids = {a['actor_id'] for a in current['actors']}
    if any(set(rows) != ids for rows in tasks.values()):
        raise ValueError('Complete original actor denominator must be preserved')
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for actor in current['actors']:
        aid = actor['actor_id']
        verify_asset(actor['result'])
        if any(group[aid]['new_candidate'] != actor['result'] for group in tasks.values()):
            raise ValueError('Reuse proof belongs to another actor-model version')
        value = json.loads(Path(actor['result']['path']).read_text())
        value.update(parent_candidate=actor['result'], component_reuse={}, A_qualified=False, K_allowed=False)
        for task, group in tasks.items():
            row = group[aid]
            verify_asset(row['previous_result'])
            old = json.loads(Path(row['previous_result']['path']).read_text())
            component = {'actor_id': aid, 'task': task, 'model': value.get('model'),
                         'input_equivalence': proof_ref, 'previous_result': row['previous_result'],
                         'previous_status': row['previous_status'], 'new_motion_evaluation': False,
                         'A_qualified': False, 'K_allowed': False}
            if task == 'c3d_points' and old.get('mapping'):
                verify_asset(old['mapping'])
                mapping = json.loads(Path(old['mapping']['path']).read_text())
                if mapping['actor_id'] != aid or mapping['native_mapping'] != value['mapping']:
                    raise ValueError('Native C3D map differs from the verified equivalence')
                mapping.update(model=value['model'], candidate=actor['result'], input_equivalence=proof_ref,
                               reused_mapping_definition_from=old['mapping'], new_motion_evaluation=False,
                               A_qualified=False, K_allowed=False)
                ref = write_new(output/(aid.replace('/', '_')+'_C3D_mapping.json'), mapping)
                value['source_mappings'] = {**value.get('source_mappings', {}), 'andy_xsens:C3D': ref}
                component['mapping'] = ref
            value['component_reuse'][task] = write_new(output/(aid.replace('/', '_')+'_'+task+'.json'), component)
        rows.append({'actor_id': aid, 'result': write_new(output/(aid.replace('/', '_')+'.json'), value)})
    return write_new(output/'index.json', {'candidate_index': asset(candidate_index), 'input_equivalence': proof_ref,
        'implementation': asset(Path(__file__)), 'actors': rows, 'new_motion_evaluation': False,
        'A_qualified': False, 'K_allowed': False})
