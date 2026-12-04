"""Audit exported point geometry against independent literal native definitions.

Body poses come only from three uniquely owned points. A fourth point is never
used to place the body that predicts it. Ambiguous owners remain separate
hypotheses; no candidate is selected by residual, and no K fitting is involved.
"""
from __future__ import annotations
from itertools import combinations
import numpy as np
from .marker_clusters import direct_frames


def source_bindings(definition, exported_names, fixed_owners=None):
    names = list(exported_names)
    if len(names) != len(set(names)):
        raise ValueError('Ambiguous source point columns')
    owners = {name: [] for name in names}
    for segment in definition['segments']:
        for name in segment['points']:
            if name in owners:
                owners[name].append(segment['name'])
    if any(not row for row in owners.values()):
        raise ValueError('Exported point absent from original native definition')
    declared_owners = {n: list(v) for n, v in owners.items()}
    if fixed_owners is not None:
        if set(fixed_owners) != set(names) or any(fixed_owners[n] not in owners[n] for n in names):
            raise ValueError('Fixed owners must cover every exported point using its literal declared domain')
        owners = {n: [fixed_owners[n]] for n in names}
    groups = {}
    for segment in definition['segments']:
        selected = [n for n in segment['points'] if n in owners
                    and (fixed_owners is None or fixed_owners[n] == segment['name'])]
        local = np.array([segment['points'][n]['pos_b_m'] for n in selected], float)
        if not len(local):
            continue
        unique = [i for i, n in enumerate(selected) if len(owners[n]) == 1]
        candidates = list(combinations(unique, 3))
        support = None
        area = 0.
        if candidates:
            areas = [np.linalg.norm(np.cross(local[b]-local[a], local[c]-local[a]))
                     for a, b, c in candidates]
            index = int(np.argmax(areas))
            area = float(areas[index])
            if area > 0:
                trial = list(candidates[index])
                _, valid = direct_frames(local[None], trial)
                if valid[0]:
                    support = trial
        groups[segment['name']] = {
            'names': selected, 'local_m': local.tolist(), 'support': support,
            'unique_points': [selected[i] for i in unique],
            'ambiguous_points': {n: owners[n] for n in selected if len(owners[n]) > 1},
            'support_double_triangle_area_m2': area,
            'support_selection': 'maximum area among unique source-definition points; no observed motion used',
            'full_frame_observable_from_unique_points': support is not None}
    result = {'groups': groups, 'owners': owners,
            'scope': 'Literal geometry and representational observability only; no sensor/anatomical accuracy or A grant',
            'K_used': False}
    if fixed_owners is not None:
        result.update(declared_owners=declared_owners, ownership_status='frozen_conditional_assignment',
                      unobserved_bodies=[s['name'] for s in definition['segments'] if s['name'] not in groups])
    return result


def bind_frozen_ownership(actors, index_path):
    """Bind conditional ownership to exact source identities, without changing admission."""
    import json
    from pathlib import Path
    from .artifacts import asset, verify_asset

    index = json.loads(index_path.read_text())
    refs = [asset(index_path), index['registration']]
    verify_asset(index['registration'])
    registration = json.loads(Path(index['registration']['path']).read_text())
    prior = {s['actor']['actor_id']: s['actor'] for s in registration['actors']}
    results = {a['actor_id']: a['result'] for a in index['actors']}
    if len(results) != len(index['actors']) or set(results) != {a['actor_id'] for a in actors} or set(prior) != set(results):
        raise ValueError('Ownership evidence actor roster differs')
    for ref in registration['identity']:
        verify_asset(ref)
    refs.extend(registration['identity'])
    for actor in actors:
        aid = actor['actor_id']; ref = results[aid]
        verify_asset(ref); refs.append(ref)
        value = json.loads(Path(ref['path']).read_text())
        if value['actor_id'] != aid or value['source_admission'] != actor['point_admission']:
            raise ValueError('Ownership evidence actor or source admission differs')
        for field in ('calibration', 'records', 'point_sources', 'point_archive', 'point_admission'):
            if actor[field] != prior[aid][field]:
                raise ValueError('Ownership evidence source or calibration identity differs: '+field)
        if actor['point_admission']['decision'] == 'exclude':
            if value['status'] != 'source_excluded_no_mapping_grant' or value.get('mapping'):
                raise ValueError('Excluded source cannot inherit an ownership mapping')
            continue
        if (value['status'] != 'unique_declared_owner_solution'
                or not value['complete_fixed_assignment_not_refuted']
                or value['contradicted_assigned_pair_hypotheses'] != 0):
            raise ValueError('Only frozen complete unrefuted ownership can be used')
        verify_asset(value['mapping']); refs.append(value['mapping'])
        mapping = json.loads(Path(value['mapping']['path']).read_text())
        if mapping['actor_id'] != aid or mapping['validation_used_for_deduction'] is not False:
            raise ValueError('Ownership mapping identity or calibration isolation differs')
        inferred = mapping['inference']; assignment = inferred['assignment']
        if (inferred['status'] != 'unique_declared_owner_solution'
                or inferred['domains'] != {n: [b] for n, b in assignment.items()}):
            raise ValueError('Ownership assignment is not a complete singleton solution')
        definition_ref = next(r['result'] for r in actor['records'] if r['member'] == actor['calibration'][0])
        definition = json.loads(Path(definition_ref['path']).read_text())['definition']
        binding = source_bindings(definition, actor['point_sources'][0]['names'], assignment)
        if binding['declared_owners'] != mapping['declared_owners']:
            raise ValueError('Ownership declaration differs from current original geometry')
        actor['fixed_point_ownership'] = value['mapping']
        actor['point_ownership_evidence'] = ref
    return refs


def scalar_summary(value, valid=None):
    value = np.asarray(value, float)
    finite = np.isfinite(value)
    if valid is not None:
        finite &= np.asarray(valid, bool)
    ids = np.flatnonzero(finite)
    if not len(ids):
        return {'valid_frames': 0, 'total_frames': len(value)}
    x = value[finite]
    return {'valid_frames': len(ids), 'total_frames': len(value),
            'quantile_probabilities': [0., .5, .95, .99, 1.],
            'quantiles': np.quantile(x, [0., .5, .95, .99, 1.]).tolist(),
            'maximum_absolute_value': float(abs(x).max()),
            'maximum_absolute_frame': int(ids[np.argmax(abs(x))])}


def inspect_group(points, group):
    p = np.asarray(points, float)
    local = np.asarray(group['local_m'], float)
    if p.ndim != 3 or p.shape[1:] != local.shape or not len(p):
        raise ValueError('All original frames with registered point correspondence required')
    pair_rows = []
    for i, j in combinations(range(len(local)), 2):
        length = float(np.linalg.norm(local[j]-local[i]))
        distance = np.linalg.norm(p[:, j]-p[:, i], axis=-1)
        pair_rows.append({'points': [group['names'][i], group['names'][j]],
                          'both_uniquely_owned': all(n not in group['ambiguous_points']
                                                    for n in (group['names'][i], group['names'][j])),
                          'declared_length_m': length,
                          'signed_distance_error_m': scalar_summary(distance-length),
                          'absolute_distance_error_m': scalar_summary(abs(distance-length))})
    result = {'pair_invariants': pair_rows, 'support': group['support'],
              'ambiguous_points': group['ambiguous_points'], 'geometry_fitted': False,
              'frame_qualification': 'unqualified', 'A_qualified': False, 'K_used': False}
    support = group['support']
    if support is None:
        result['frame_status'] = 'insufficient_noncollinear_uniquely_owned_points'
        return result, None
    observed, valid = direct_frames(p, support)
    frozen, local_valid = direct_frames(local[None], support)
    if not local_valid[0]:
        raise ValueError('Frozen support geometry became unidentifiable')
    frame = observed @ np.linalg.inv(frozen[0])
    prediction = np.einsum('tij,mj->tmi', frame[:, :3, :3], local) + frame[:, None, :3, 3]
    error = np.linalg.norm(prediction-p, axis=-1)
    result.update(frame_status='direct_unique_point_triad', placed_frames=int(valid.sum()),
                  withheld_points_used_for_placement=False,
                  point_errors=[{'point': name, 'used_for_placement': i in support,
                                 'ambiguous_owner': name in group['ambiguous_points'],
                                 'distance_error_m': scalar_summary(error[:, i], valid)}
                                for i, name in enumerate(group['names'])])
    return result, frame


def transform_difference(left, right):
    """Compare two declared transforms; never fit a world alignment."""
    a, b = np.asarray(left), np.asarray(right)
    if a.shape != b.shape or a.ndim != 3 or a.shape[1:] != (4, 4):
        raise ValueError('Paired transforms on the same clock required')
    position = np.linalg.norm(a[:, :3, 3]-b[:, :3, 3], axis=-1)
    relative = a[:, :3, :3].swapaxes(-1, -2) @ b[:, :3, :3]
    skew = np.stack([relative[:, 2, 1]-relative[:, 1, 2],
                     relative[:, 0, 2]-relative[:, 2, 0],
                     relative[:, 1, 0]-relative[:, 0, 1]], -1)
    angle = np.arctan2(np.linalg.norm(skew, axis=-1)/2,
                       np.clip((np.trace(relative, axis1=-2, axis2=-1)-1)/2, -1, 1))
    return {'position_error_m': scalar_summary(position), 'rotation_error_rad': scalar_summary(angle)}
