"""Necessary fixed-frame conditions, without fitting either frame convention.

If B(t) = L A(t) C with fixed proper rotations L,C, the angle of
A(s)^T A(t) equals that of B(s)^T B(t). The angle discrepancy divided by two
is a lower bound on the larger observed-frame fitting error at the two
endpoints, for *any* L,C. It is not a measurement uncertainty bound and does
not identify whether clock, surface motion or native estimation caused it.
"""
from __future__ import annotations

import numpy as np

from .transforms import numerical_precision, validate_transforms


def rotation_angle(matrix):
    skew = np.stack([matrix[..., 2, 1]-matrix[..., 1, 2],
                     matrix[..., 0, 2]-matrix[..., 2, 0],
                     matrix[..., 1, 0]-matrix[..., 0, 1]], -1)
    return np.arctan2(np.linalg.norm(skew, axis=-1)/2,
                     np.clip((np.trace(matrix, axis1=-2, axis2=-1)-1)/2, -1, 1))


def relative_rotation_frames(parent, child):
    """Cancel a shared world/root orientation; never equate their origins."""
    parent, child = np.asarray(parent), np.asarray(child)
    if parent.shape != child.shape or parent.ndim != 3 or parent.shape[1:] != (4, 4):
        raise ValueError('Paired parent and child frames required')
    result = np.tile(np.eye(4), (len(parent), 1, 1))
    result[:, :3, :3] = parent[:, :3, :3].swapaxes(-1, -2) @ child[:, :3, :3]
    return result


def paired_rotation_invariants(left, right, valid, frame_indices, times, strides, precision):
    """Use original-index pairs, never compress away missing observations."""
    left, right = np.asarray(left, float), np.asarray(right, float)
    valid = np.asarray(valid, bool); indices = np.asarray(frame_indices)
    times = np.asarray(times, float); n = len(times)
    if (left.shape != (n, 4, 4) or right.shape != left.shape or valid.shape != (n,)
            or indices.shape != (n,) or indices.dtype.kind not in 'iu'
            or np.any(np.diff(indices) <= 0) or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError('Paired original frame identities, clocks and rigid frames required')
    if not strides or len(set(strides)) != len(strides) or any(type(s) is not int or s <= 0 for s in strides):
        raise ValueError('Distinct positive original-index strides required')
    if valid.any():
        validate_transforms(left[valid], precision); validate_transforms(right[valid], precision)
    probabilities = [0., .5, .95, .99, 1.]
    pairs = {}
    for stride in strides:
        # searchsorted preserves gaps in the original clock/index. Missing
        # endpoint observations do not create new adjacent frame pairs.
        end = np.arange(n); start = np.searchsorted(indices, indices-stride)
        exists = (start < n)
        exists[exists] &= indices[start[exists]] == indices[exists]-stride
        pairs['index_stride_'+str(stride)] = (start[exists], end[exists])
    observed = np.flatnonzero(valid)
    pairs['first_valid_anchor'] = (np.full(max(0, len(observed)-1), observed[0] if len(observed) else 0, int), observed[1:])
    reports = {}; arrays = {}
    for name, (start, end) in pairs.items():
        keep = valid[start] & valid[end]; a, b = start[keep], end[keep]
        angles = [rotation_angle(value[a, :3, :3].swapaxes(-1, -2) @ value[b, :3, :3])
                  for value in (left, right)]
        gap = abs(angles[0]-angles[1]); bound = gap/2
        report = {'available_index_pairs': len(start), 'valid_pairs': len(a),
                  'missing_endpoint_pairs': int((~keep).sum()), 'quantile_probabilities': probabilities,
                  'angle_discrepancy_rad': np.quantile(gap, probabilities).tolist() if len(a) else None,
                  'endpoint_fit_lower_bound_rad': np.quantile(bound, probabilities).tolist() if len(a) else None,
                  'actual_pair_duration_s': np.quantile(times[b]-times[a], probabilities).tolist() if len(a) else None,
                  'maximum_pair': None}
        if len(a):
            i = int(np.argmax(gap))
            report['maximum_pair'] = {'original_frame_indices': [int(indices[a[i]]), int(indices[b[i]])],
                'original_times_s': [float(times[a[i]]), float(times[b[i]])],
                'left_angle_rad': float(angles[0][i]), 'right_angle_rad': float(angles[1][i]),
                'endpoint_fit_lower_bound_rad': float(bound[i])}
        reports[name] = report
        arrays[name+'__original_pairs'] = np.stack([indices[a], indices[b]], -1)
        arrays[name+'__angle_discrepancy_rad'] = gap
    return {'original_overlap_frames': n, 'valid_frame_count': int(valid.sum()), 'pairs': reports,
            'fitted_parameters': 0, 'physical_uncertainty_bound': None,
            'criterion': 'Necessary condition on observed frame sequences; not sufficient to prove a fixed map',
            'A_qualified': False, 'K_used': False}, arrays


def actor_run(spec, cfg, archive_ref, directory):
    import json
    import zipfile
    from pathlib import Path
    from .artifacts import asset, verify_asset, write_new
    from .cross_source_observations import _read_record
    from .marker_clusters import direct_frames
    from .source_observations import native_observation_map

    output = Path(directory)/spec['actor_id'].replace('/', '_'); output.mkdir(exist_ok=False)
    base = {'actor_id': spec['actor_id'], 'original_retained_records': len(spec['records']),
            'A_qualified': False, 'K_allowed': False, 'K_used': False}
    if not spec['native_source_retained']:
        return write_new(output/'result.json', dict(base, status='retained_optical_without_retained_native_pair',
            reason='No comparison or common model is inferred from the excluded native source.', records=spec['records']))
    try:
        candidate = json.loads(Path(spec['candidate']['path']).read_text())
        clock = json.loads(Path(spec['records'][0]['clock']['path']).read_text())
        source = json.loads(Path(clock['source']['path']).read_text())
        adapter = native_observation_map(candidate, source['definition'])
        precision = numerical_precision(**cfg['numerical_budget']); results = []
        with zipfile.ZipFile(archive_ref['path']) as archive:
            for row in spec['records']:
                data = _read_record(row, archive, adapter, cfg)
                reports = {}; arrays = {}; raw_frames = {}; native_frames = {}; raw_valid = {}
                for body, support_names in cfg['supports'].items():
                    support = [data['names'].index(n) for n in support_names]
                    if any(cfg['attachments'][n]['body'] != body for n in support_names):
                        raise ValueError('Support ownership differs from preregistered body hypothesis')
                    optical, valid = direct_frames(data['surface_points'], support)
                    valid &= data['valid'][:, support].all(-1)
                    native = np.tile(np.eye(4), (len(optical), 1, 1))
                    native[:, :3, :3] = data['site_rotations'][:, support[0]]
                    if cfg.get('relative_pairs'):
                        raw_frames[body], raw_valid[body] = direct_frames(data['paired_raw_optical_points'], support)
                        native_frames[body] = native
                    report, values = paired_rotation_invariants(optical, native, valid,
                        data['paired_optical_frame_indices'], data['paired_times_s'], cfg['index_strides'], precision)
                    reports[body] = dict(report, support_names=support_names,
                        root_used_for_placement=body == 'Pelvis')
                    arrays.update({body+'__'+k: v for k, v in values.items()})
                for parent, child in cfg.get('relative_pairs', []):
                    name = child+'_relative_'+parent
                    if parent == child or name in reports:
                        raise ValueError('Distinct preregistered part relations required')
                    optical = relative_rotation_frames(raw_frames[parent], raw_frames[child])
                    native = relative_rotation_frames(native_frames[parent], native_frames[child])
                    report, values = paired_rotation_invariants(optical, native,
                        raw_valid[parent] & raw_valid[child], data['paired_optical_frame_indices'],
                        data['paired_times_s'], cfg['index_strides'], precision)
                    reports[name] = dict(report, parent=parent, child=child,
                        support_names=cfg['supports'][parent]+cfg['supports'][child],
                        optical_pelvis_required=False, represents_full_joint_chain=False,
                        interpretation='Only the two supported endpoint frame relations; no missing intermediate shoulder/neck rotation is invented')
                    arrays.update({name+'__'+k: v for k, v in values.items()})
                mask_path = output/(Path(row['source']['member']).stem+'.npz')
                np.savez_compressed(mask_path, **arrays)
                result = dict(base, member=row['source']['member'], role=row['role'], source=row['source'],
                    clock=row['clock'], native=data['native'], model=candidate['model'], mapping=candidate['mapping'],
                    original_frames=data['original_frames'], outside_native_clock_frames=data['outside_native_clock_frames'],
                    original_column_order=data['original_names'], mapped_column_order=data['names'],
                    groups=reports, original_pair_evidence=asset(mask_path),
                    frame_convention='Optical surface frames relative to optical pelvis surface; native body frames relative to native pelvis. Unknown fixed left/right bases cancel from increment angles.',
                    physical_cause_identified=False, exposure='Previously exposed development records; no parameters fitted')
                path = output/(Path(row['source']['member']).stem+'.json'); write_new(path, result)
                results.append({'member': row['source']['member'], 'role': row['role'], 'result': asset(path)})
        for ref in (candidate['model'], candidate['mapping']): verify_asset(ref)
        return write_new(output/'result.json', dict(base, status='rotation_invariant_diagnostic_complete', records=results))
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        return write_new(output/'result.json', dict(base, status='failed', error=str(exc), records=spec['records']))


def summarize(index, output):
    import json
    from pathlib import Path
    from .artifacts import asset, verify_asset, write_new
    document = json.loads(index.read_text()); actors = []
    for entry in sorted(document['actors'], key=lambda a: a['actor_id']):
        verify_asset(entry['result']); value = json.loads(Path(entry['result']['path']).read_text())
        row = {k: value[k] for k in ('actor_id', 'status', 'original_retained_records')}
        row.update(evidence=entry['result'], A_qualified=False, frames=0, records=0, groups={})
        if value['status'] != 'rotation_invariant_diagnostic_complete':
            row['reason'] = value.get('error', value.get('reason')); actors.append(row); continue
        for item in value['records']:
            verify_asset(item['result']); record = json.loads(Path(item['result']['path']).read_text())
            row['records'] += 1; row['frames'] += record['original_frames']
            if record['role'] == 'calibration': continue
            for body, group in record['groups'].items():
                for pairing, result in group['pairs'].items():
                    target = row['groups'].setdefault(body, {}).setdefault(pairing,
                        {'validation_records': 0, 'valid_pairs': 0, 'maximum_record_median_bound_rad': 0.,
                         'maximum_record_p95_bound_rad': 0., 'maximum_endpoint_bound_rad': 0., 'maximum_evidence': None})
                    target['validation_records'] += 1; target['valid_pairs'] += result['valid_pairs']
                    q = result['endpoint_fit_lower_bound_rad']
                    if q is None: continue
                    for key, i in [('maximum_record_median_bound_rad', 1), ('maximum_record_p95_bound_rad', 2)]:
                        target[key] = max(target[key], q[i])
                    if q[-1] > target['maximum_endpoint_bound_rad']:
                        target['maximum_endpoint_bound_rad'] = q[-1]
                        target['maximum_evidence'] = {'record': item['result'], 'pair': result['maximum_pair']}
        actors.append(row)
    return write_new(output, {'index': asset(index), 'actors': actors, 'elapsed_s': document['elapsed_s'],
        'original_records': document['original_records'], 'retained_records': document['retained_records'],
        'evaluated_records': sum(a['records'] for a in actors), 'frames': sum(a['frames'] for a in actors),
        'interpretation': 'Per-pair bound on at least one observed endpoint; quantiles are over pairs, not independent per-frame accuracy. No measurement or clock uncertainty inferred. Pelvis self-placement is not independent validation.',
        'A_qualified': False, 'K_allowed': False})
