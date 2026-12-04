"""Raw bilateral-label invariants, independent of fitted pose and world up.

The two declared left-to-right vectors on one rigid segment should retain their
relative direction. Interval arithmetic establishes signs for the stored
binary coordinates only; it is not a sensor-accuracy or anatomy certificate.
"""
from __future__ import annotations
import numpy as np


def sign_intervals(points):
    p = np.asarray(points, float)
    if p.ndim != 3 or p.shape[1:] != (4, 3):
        raise ValueError('Two ordered left/right 3D point pairs required')
    valid = np.isfinite(p).all((1, 2))
    u = p[:, 1] - p[:, 0]; v = p[:, 3] - p[:, 2]
    ul = np.nextafter(u, -np.inf); uh = np.nextafter(u, np.inf)
    vl = np.nextafter(v, -np.inf); vh = np.nextafter(v, np.inf)
    products = np.stack((ul*vl, ul*vh, uh*vl, uh*vh))
    low = np.nextafter(np.min(products, axis=0), -np.inf)
    high = np.nextafter(np.max(products, axis=0), np.inf)
    for axis in (1, 2):
        low[:, 0] = np.nextafter(low[:, 0]+low[:, axis], -np.inf)
        high[:, 0] = np.nextafter(high[:, 0]+high[:, axis], np.inf)
    length = np.linalg.norm(u, axis=-1)*np.linalg.norm(v, axis=-1)
    valid &= np.isfinite(length) & (length > 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        cosine = np.einsum('ti,ti->t', u, v)/length
    return valid, low[:, 0], high[:, 0], cosine


def bilateral_direction(points):
    valid, low, high, cosine = sign_intervals(points)
    positive = valid & (low > 0); negative = valid & (high < 0)
    def ranges(mask):
        ids = np.flatnonzero(mask)
        if not len(ids): return []
        return [[int(g[0]), int(g[-1])] for g in np.split(ids, np.flatnonzero(np.diff(ids) != 1)+1)]
    return {'frames': len(valid), 'complete_nonzero_frames': int(valid.sum()),
            'same_direction_frames': int(positive.sum()), 'opposed_direction_frames': int(negative.sum()),
            'roundoff_ambiguous_frames': int((valid & ~positive & ~negative).sum()),
            'missing_or_degenerate_frames': int((~valid).sum()), 'opposed_frame_ranges': ranges(negative),
            'cosine_median': float(np.median(cosine[valid])) if valid.any() else None,
            'cosine_minimum': float(np.min(cosine[valid])) if valid.any() else None,
            'cosine_maximum': float(np.max(cosine[valid])) if valid.any() else None,
            'every_complete_frame_opposed': bool(valid.any() and np.all(negative[valid])),
            'world_up_dependent': False, 'pose_fit_used': False, 'measurement_bound_established': False}


def spherical_marker_consistency(points, names, declared_diameter_m):
    """Conditional geometry of distinct declared spheres, not a noise cutoff.

    Two noninterpenetrating equal spheres have centre distance >= diameter.
    For observed distance d, any compatible true centres must move at least
    one endpoint by >= (diameter-d)/2. The bound below rounds downward and
    conditions on the declared diameter; no manufacturing/sensor uncertainty
    is inferred. It deliberately does not decide source admission.
    """
    from .quantized_geometry import squared_norm_bounds
    p = np.asarray(points, float); diameter = float(declared_diameter_m)
    if (p.ndim != 3 or p.shape[1:] != (len(names), 3) or len(set(names)) != len(names)
            or not np.isfinite(diameter) or diameter <= 0 or np.isinf(p).any()):
        raise ValueError('Named finite-or-missing points and declared positive diameter required')
    diameter_low = np.nextafter(diameter, -np.inf)
    faults = []; affected = np.zeros(len(p), bool); total_pairs = 0
    for i, left in enumerate(names[:-1]):
        delta = p[:, i+1:]-p[:, i:i+1]
        lo = np.nextafter(delta, -np.inf); hi = np.nextafter(delta, np.inf)
        # Broad phase includes every box that could contain an overlap. The
        # strict decision uses an outward norm bound, not this axis test.
        nearest = np.maximum(0., np.maximum(lo, -hi))
        eligible = np.isfinite(delta).all(-1)
        candidate = eligible & (nearest < diameter).all(-1)
        for j in np.flatnonzero(candidate.any(0)):
            ids = np.flatnonzero(candidate[:, j]); total_pairs += 1
            _, high2 = squared_norm_bounds(lo[ids, j], hi[ids, j])
            high = np.nextafter(np.sqrt(high2), np.inf)
            certain = high < diameter_low; selected = ids[certain]
            if not len(selected): continue
            bound = np.maximum(0., np.nextafter(np.nextafter(diameter_low-high[certain], -np.inf)/2, -np.inf))
            worst = int(np.argmax(bound)); affected[selected] = True
            faults.append({'markers': [left, names[i+1+j]], 'frames': len(selected),
                'frame_ranges': [[int(g[0]), int(g[-1])] for g in np.split(selected, np.flatnonzero(np.diff(selected) != 1)+1)],
                'maximum_endpoint_correction_lower_bound_m': float(bound[worst]),
                'maximum_bound_frame': int(selected[worst]),
                'observed_distance_upper_bound_m_at_maximum': float(high[certain][worst]),
                'observed_points_m_at_maximum': p[selected[worst], [i, i+1+j]].tolist()})
    return {'original_frames': len(p), 'point_names': list(names), 'all_distinct_pair_count': len(names)*(len(names)-1)//2,
        'declared_diameter_m': diameter, 'nominal_overlap_frames': int(affected.sum()), 'pairs': faults,
        'maximum_endpoint_correction_lower_bound_m': max((r['maximum_endpoint_correction_lower_bound_m'] for r in faults), default=0.),
        'assumption': 'Reported points are centres of distinct noninterpenetrating spheres with the publisher-declared nominal diameter. No independently guaranteed manufactured diameter or physical position uncertainty is available.',
        'source_admission_decision': None, 'measurement_bound_established': False, 'A_qualified': False}


def register_raw(config, output, root):
    """Freeze a source-only diagnostic; this registration cannot change admission."""
    import json
    import shutil
    from pathlib import Path
    from .artifacts import asset, verify_asset, write_new
    from osim_alignment import environment
    cfg = json.loads(config.read_text())
    prior_path = root/cfg['admission']; prior = json.loads(prior_path.read_text())
    cal_path = root/cfg['calibration_registration']; calibration = json.loads(cal_path.read_text())
    members = {a['actor_id']: set(a['calibration_members']) for a in calibration['actors']}
    rows = [dict(r, role='calibration' if r['member'] in members[r['actor_id']] else 'development_validation')
            for r in prior['records'] if r['decision'] == 'admit']
    if (len({r['member'] for r in rows}) != len(rows)
            or {r['actor_id'] for r in rows} != set(members)):
        raise ValueError('Complete current retained optical roster required')
    for actor, expected in members.items():
        if {r['member'] for r in rows if r['actor_id'] == actor and r['role'] == 'calibration'} != expected:
            raise ValueError('Original retained calibration records missing')
    paths = {config, prior_path, cal_path, Path(__file__), root/'python/scripts/osim_optical_semantic_admission.py',
             root/'python/scripts/osim_alignment.py'}
    paths.update(root/'utils/motiogen/evalkit/alignment'/name for name in ('artifacts.py', 'optical_sources.py'))
    if cfg.get('spherical_marker_diameter_m'):
        paths.add(root/'utils/motiogen/evalkit/alignment/quantized_geometry.py')
    refs = [asset(p) for p in sorted(paths)]
    for value in cfg['semantic_evidence']:
        ref = asset(root/value); refs.append(ref)
        document = json.loads(Path(ref['path']).read_text())
        for row in document.get('sources', []):
            if row.get('asset'): verify_asset(row['asset']); refs.append(row['asset'])
    verify_asset(prior['archive'])
    snapshot = output.with_name(output.stem+'_implementation'); snapshot.mkdir(parents=True, exist_ok=False)
    for ref in refs:
        p = Path(ref['path'])
        if p.is_relative_to(root) and p.relative_to(root).parts[0] in ('config', 'utils', 'python'):
            target = snapshot/p.relative_to(root); target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, target)
    return write_new(output, {'config': cfg, 'identity': refs, 'environment': environment(),
        'archive': prior['archive'], 'records': rows, 'previous_admission': asset(prior_path),
        'original_record_count': len(prior['records']), 'retained_record_count': len(rows),
        'admission_changed': False, 'A_qualified': False, 'K_allowed': False})


def run_raw(registration, output):
    import hashlib
    import json
    import time
    import zipfile
    from pathlib import Path
    from .artifacts import asset, verify_asset, write_new
    from .optical_sources import andy_csv, coincident_named_markers
    from osim_alignment import environment
    r = json.loads(registration.read_text())
    if environment() != r['environment']: raise ValueError('Registered environment changed')
    for ref in r['identity']+[r['archive']]: verify_asset(ref)
    output.mkdir(parents=True, exist_ok=False); started = time.monotonic(); rows = []
    with zipfile.ZipFile(r['archive']['path']) as archive:
        for row in r['records']:
            raw = archive.read(row['member'])
            if hashlib.sha256(raw).hexdigest() != row['sha256']: raise ValueError('Original source CSV changed')
            source = andy_csv(raw)
            if len(source['points']) != row['frames']: raise ValueError('Original frame extent changed')
            evidence = {name: bilateral_direction(source['points'][:, [source['names'].index(n) for n in names]])
                        for name, names in r['config']['groups'].items()}
            result = {'actor_id': row['actor_id'], 'member': row['member'], 'role': row['role'],
                'source': row, 'original_column_order': source['names'], 'frames': row['frames'],
                'groups': evidence, 'A_qualified': False, 'K_used': False}
            if r['config'].get('spherical_marker_diameter_m'):
                result['declared_sphere_consistency'] = spherical_marker_consistency(
                    source['points'], source['names'], r['config']['spherical_marker_diameter_m'])
            if r['config'].get('distinct_marker_scope') == 'all_original_fields':
                result['exact_correspondence'] = coincident_named_markers(source['points'], source['names'],
                    {'all_original_fields': source['names']})
            path = output/(Path(row['member']).stem+'.json'); write_new(path, result)
            rows.append({'actor_id': row['actor_id'], 'member': row['member'], 'result': asset(path)})
            if len(rows) % 10 == 0: print(json.dumps({'complete': len(rows), 'total': len(r['records'])}), flush=True)
    for ref in r['identity']+[r['archive']]: verify_asset(ref)
    return write_new(output/'index.json', {'registration': asset(registration), 'records': rows,
        'original_record_count': r['original_record_count'], 'retained_record_count': r['retained_record_count'],
        'frames': sum(row['frames'] for row in r['records']), 'elapsed_s': time.monotonic()-started,
        'admission_changed': False, 'A_qualified': False, 'K_allowed': False})


def summarize_raw(index, output):
    import json
    from pathlib import Path
    from .artifacts import asset, verify_asset, write_new
    value = json.loads(index.read_text()); verify_asset(value['registration'])
    registration = json.loads(Path(value['registration']['path']).read_text())
    expected = {r['member']: r for r in registration['records']}
    if (len(value['records']) != len(expected) or len(expected) != value['retained_record_count']
            or {r['member'] for r in value['records']} != set(expected)):
        raise ValueError('Raw diagnostic summary requires the complete retained source denominator')
    actors = {}
    for row in value['records']:
        verify_asset(row['result']); result = json.loads(Path(row['result']['path']).read_text())
        if result['source'] != expected[row['member']] or result['actor_id'] != expected[row['member']]['actor_id']:
            raise ValueError('Raw diagnostic source identity differs')
        actor = actors.setdefault(result['actor_id'], {'actor_id': result['actor_id'], 'records': 0, 'frames': 0,
            'direction_checks': {}, 'records_with_nominal_sphere_overlap': 0, 'nominal_overlap_frames': 0,
            'maximum_endpoint_correction_lower_bound_m': 0., 'maximum_bound_evidence': None,
            'source_admission_decision': None, 'A_qualified': False})
        actor['records'] += 1; actor['frames'] += result['frames']
        for key, group in result['groups'].items():
            counts = actor['direction_checks'].setdefault(key, {'opposed_frames': 0, 'complete_frames': 0,
                'missing_or_degenerate_frames': 0})
            counts['opposed_frames'] += group['opposed_direction_frames']
            counts['complete_frames'] += group['complete_nonzero_frames']
            counts['missing_or_degenerate_frames'] += group['missing_or_degenerate_frames']
        if result.get('declared_sphere_consistency'):
            sphere = result['declared_sphere_consistency']
            actor['records_with_nominal_sphere_overlap'] += bool(sphere['nominal_overlap_frames'])
            actor['nominal_overlap_frames'] += sphere['nominal_overlap_frames']
            if sphere['maximum_endpoint_correction_lower_bound_m'] > actor['maximum_endpoint_correction_lower_bound_m']:
                actor['maximum_endpoint_correction_lower_bound_m'] = sphere['maximum_endpoint_correction_lower_bound_m']
                actor['maximum_bound_evidence'] = row['result']
    return write_new(output, {'index': asset(index), 'registration': value['registration'],
        'original_records': value['original_record_count'], 'retained_records': value['retained_record_count'],
        'frames': value['frames'], 'elapsed_s': value['elapsed_s'],
        'actors': [actors[a] for a in sorted(actors)], 'admission_changed': False, 'A_qualified': False,
        'K_allowed': False, 'qualification': 'Source diagnostics only; nominal geometry is not a manufactured size bound, sensor uncertainty or automatic source exclusion.'})
