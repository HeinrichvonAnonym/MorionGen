"""Deduce fixed declared point owners from frozen serialization constraints.

A contradicted rigid pair means its two points cannot both belong to that body.
Only singleton propagation is used: unresolved choices are never ranked. The
conclusion is conditional on one listed owner per exported point, not physical
anatomy or the existence of one pose satisfying all interval observations.
"""
from __future__ import annotations
import json
from pathlib import Path
import shutil

from .artifacts import asset, verify_asset, write_new
from .quantized_geometry import frozen_pairs


def deduce(owners, contradictions):
    domains = {n: set(v) for n, v in owners.items()}
    if any(not v for v in domains.values()):
        raise ValueError('Every exported point needs a nonempty declared owner set')
    trace = []
    changed = True
    while changed:
        changed = False
        for constraint in contradictions:
            a, b = constraint['points']
            body = constraint['body']
            if a == b or a not in domains or b not in domains:
                raise ValueError('Invalid pair identity')
            if domains[a] == {body} and domains[b] == {body}:
                return {'status': 'declared_owner_model_inconsistent', 'domains': {n: sorted(v) for n, v in domains.items()},
                        'contradiction': constraint, 'deductions': trace}
            for fixed, other in ((a, b), (b, a)):
                if domains[fixed] == {body} and body in domains[other]:
                    domains[other].remove(body)
                    trace.append({'point': other, 'removed_owner': body, 'fixed_point': fixed,
                                  'witness': constraint, 'remaining': sorted(domains[other])})
                    changed = True
    complete = all(len(v) == 1 for v in domains.values())
    return {'status': 'unique_declared_owner_solution' if complete else 'unresolved_declared_owner_domains',
            'domains': {n: sorted(v) for n, v in domains.items()}, 'deductions': trace,
            'assignment': {n: next(iter(v)) for n, v in domains.items() if len(v) == 1}}


def contradiction_rows(record, record_ref):
    return [{'body': p['body'], 'points': p['points'], 'contradicted_frames': p['contradicted_frames'],
             'first_contradicted_frames': p['first_contradicted_frames'], 'evidence': record_ref}
            for p in record['pairs'] if p['contradicted_frames'] > 0]


def validate_assignment(assignment, records):
    violated = []
    for value, ref in records:
        for row in contradiction_rows(value, ref):
            if all(assignment.get(p) == row['body'] for p in row['points']):
                violated.append(row)
    return {'contradicted_pair_hypotheses': len(violated), 'violations': violated,
            'frozen_assignment_unchanged': True,
            'status': 'refuted' if violated else 'not_refuted_by_pair_intervals',
            'sufficient_for_rigid_pose_or_anatomy': False}


def run(config, output, root):
    from osim_alignment import environment
    cfg = json.loads(config.read_text())
    registration_path = root/cfg['current_point_registration']
    prior_path = root/cfg['pair_result_index']
    registration = json.loads(registration_path.read_text())
    if environment() != registration['environment']:
        raise ValueError('Use the registered OpenSim environment')
    implementation = [asset(config), asset(Path(__file__)), asset(root/'python/scripts/osim_mvnx_c3d_geometry.py'),
                      asset(root/'utils/motiogen/evalkit/alignment/quantized_geometry.py'),
                      asset(root/'utils/motiogen/evalkit/alignment/artifacts.py')]
    refs = [asset(registration_path), asset(prior_path)]
    index = json.loads(prior_path.read_text())
    actors = {a['actor_id']: a['result'] for a in index['actors']}
    if set(actors) != {a['actor_id'] for a in registration['actors']}:
        raise ValueError('Original actor roster changed')
    prepared = []
    for actor in registration['actors']:
        aid = actor['actor_id']
        refs.append(actors[aid])
        verify_asset(actors[aid])
        prior = json.loads(Path(actors[aid]['path']).read_text())
        spec = {'actor': actor, 'prior': actors[aid], 'records': []}
        if actor['point_admission']['decision'] == 'exclude':
            prepared.append(spec)
            continue
        by_member = {r['member']: r for r in prior['records']}
        point_sources = {r['member']: r for r in actor['point_sources']}
        if set(by_member) != set(point_sources):
            raise ValueError('All original actor records must be accounted')
        definition = None
        for native in actor['records']:
            verify_asset(native['result'])
            refs.append(native['result'])
            source = json.loads(Path(native['result']['path']).read_text())
            current = frozen_pairs(source['definition'], actor['point_sources'][0]['names'])
            if definition is None:
                definition = current
            elif definition != current:
                raise ValueError('One common declared geometry is required')
            member = source['original_c3d_correspondence']['member']
            ref = by_member[member]['result']
            verify_asset(ref)
            refs.append(ref)
            value = json.loads(Path(ref['path']).read_text())
            contract = value['pair_contract']
            verify_asset(contract)
            refs.append(contract)
            if (value['actor_id'] != aid or value['source_sha256'] != point_sources[member]['sha256']
                    or value['frames'] != point_sources[member]['frames']
                    or json.loads(Path(contract['path']).read_text())['pairs'] != definition):
                raise ValueError('Cached pair evidence belongs to different input or geometry')
            if (len(value['pairs']) != len(definition)
                    or [{k: row[k] for k in expected} for row, expected in zip(value['pairs'], definition)] != definition):
                raise ValueError('Cached pair identities differ')
            if any(p['total_frames'] != value['frames'] or not 0 <= p['contradicted_frames'] <= p['valid_frames'] <= p['total_frames']
                   for p in value['pairs']):
                raise ValueError('Cached complete-frame denominator is inconsistent')
            spec['records'].append({'member': member, 'evidence': ref,
                'role': 'calibration' if native['member'] in actor['calibration'] else 'development_validation'})
        owners = {n: [s['name'] for s in source['definition']['segments'] if n in s['points']]
                  for n in actor['point_sources'][0]['names']}
        spec.update(owners=owners)
        prepared.append(spec)
    output.mkdir(parents=True, exist_ok=False)
    snap = output/'implementation'
    for ref in implementation:
        source = Path(ref['path']); target = snap/source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, target)
    receipt = write_new(output/'registration.json', {'config': cfg, 'identity': implementation+refs,
        'actors': prepared, 'environment': environment(), 'numerical_motion_reexecution': False,
        'all_original_record_roles_from_current_native_registration': True, 'A_qualified': False})
    results = []
    for spec in prepared:
        actor = spec['actor']; aid = actor['actor_id']; folder = output/aid.replace('/', '_')
        base = {'actor_id': aid, 'source_admission': actor['point_admission'], 'A_qualified': False, 'K_allowed': False,
                'original_records': len(actor['records']), 'new_motion_evaluation': False, 'K_used': False}
        if actor['point_admission']['decision'] == 'exclude':
            result = write_new(folder/'result.json', {**base, 'status': 'source_excluded_no_mapping_grant'})
            results.append({'actor_id': aid, 'result': result})
            continue
        calibrations = [r for r in spec['records'] if r['role'] == 'calibration']
        if len(calibrations) != 2:
            raise ValueError('Exactly the original two calibration actions required')
        constraints = []
        for row in calibrations:
            constraints.extend(contradiction_rows(json.loads(Path(row['evidence']['path']).read_text()), row['evidence']))
        inferred = deduce(spec['owners'], constraints)
        frozen = write_new(folder/'ownership.json', {**base, 'declared_owners': spec['owners'],
            'calibration_records': calibrations, 'inference': inferred,
            'assumption': cfg['assumption'], 'validation_used_for_deduction': False,
            'not_a_measurement_or_rigid_pose_certificate': True})
        rows = []
        for row in spec['records']:
            value = json.loads(Path(row['evidence']['path']).read_text())
            check = validate_assignment(inferred.get('assignment', {}), [(value, row['evidence'])])
            rows.append({**row, 'frames': value['frames'], 'check': check})
        failures = sum(r['check']['contradicted_pair_hypotheses'] for r in rows)
        result = write_new(folder/'result.json', {**base, 'mapping': frozen, 'status': inferred['status'],
            'original_ambiguous_points': sum(len(v)>1 for v in spec['owners'].values()),
            'remaining_ambiguous_points': sum(len(v)>1 for v in inferred['domains'].values()),
            'contradicted_assigned_pair_hypotheses': failures, 'records': rows,
            'complete_fixed_assignment_not_refuted': inferred['status']=='unique_declared_owner_solution' and failures==0,
            'frames': sum(r['frames'] for r in rows)})
        results.append({'actor_id': aid, 'result': result})
    for ref in implementation+refs:
        verify_asset(ref)
    return write_new(output/'index.json', {'registration': receipt, 'actors': results,
        'original_records': registration['original_records'], 'original_frames': registration['original_frames'],
        'new_motion_evaluation': False, 'A_qualified': False, 'K_allowed': False})
