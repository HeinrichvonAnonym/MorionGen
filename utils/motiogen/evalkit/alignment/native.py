"""Independent checks on provided OSIM geometry, with no fitted motion oracle.

Transfer checks qualify only a model-copy operation at declared known states.
They do not qualify a natural actor, anatomical calibration, or measured motion.
"""
from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .artifacts import asset, verify_asset
from .transforms import errors, inverse, numerical_precision


def offset_frames(model_path):
    model = ET.parse(model_path).getroot().find('Model')
    frames = {}
    for joint in model.find('JointSet/objects'):
        for frame in joint.iter('PhysicalOffsetFrame'):
            frames[joint.get('name') + '/' + frame.get('name')] = {
                'parent': frame.findtext('socket_parent').strip(),
                'translation': [float(v) for v in frame.findtext('translation').split()],
                'orientation': [float(v) for v in frame.findtext('orientation').split()]}
    return frames


def natural_actor_consistency(audit_path):
    """Recheck all already-exposed Han model extractions, grouped by natural subject."""
    audit = json.loads(Path(audit_path).read_text())
    groups = {}
    for row in audit['records']:
        model = row['models']['kinematics']
        ref = {k: model[k] for k in ('path', 'sha256')}
        verify_asset(ref)
        groups.setdefault(row['subject'], []).append((row['source_file'], ref, offset_frames(ref['path'])))
    results = []
    for subject, models in sorted(groups.items()):
        pairs = []
        for a, b in combinations(models, 2):
            if a[2].keys() != b[2].keys():
                pairs.append({'left': a[0], 'right': b[0], 'status': 'frame_layout_differs'})
                continue
            rows = []
            for name, frame in a[2].items():
                other = b[2][name]
                rows.append({'frame': name, 'parent_equal': frame['parent'] == other['parent'],
                             'translation_difference_m': float(np.linalg.norm(np.subtract(frame['translation'], other['translation']))),
                             'orientation_parameters_equal': frame['orientation'] == other['orientation']})
            rows.sort(key=lambda x: x['translation_difference_m'], reverse=True)
            pairs.append({'left': a[0], 'right': b[0], 'status': 'same' if a[2] == b[2] else 'different_geometry',
                          'max_translation_difference_m': rows[0]['translation_difference_m'],
                          'largest_differences': rows[:6]})
        results.append({'natural_actor_id': 'han/' + subject, 'models': [m[1] for m in models],
                        'pairs': pairs, 'status': 'inconsistent_source_models' if any(p['status'] != 'same' for p in pairs) else 'not_refuted',
                        'qualification': 'not_qualified',
                        'scope': 'A source model fit is not anatomy truth; this checks consistency of supplied declarations, not which model is correct'})
    return {'prior_inventory': asset(audit_path), 'subjects': results,
            'data_use': 'Previously exposed development model extractions; no new holdout motion read'}


def _frames(model):
    result = {}
    bodies, joints = model.getBodySet(), model.getJointSet()
    for i in range(bodies.getSize()):
        body = bodies.get(i); result['body/' + body.getName()] = body
    for i in range(joints.getSize()):
        joint = joints.get(i)
        result['joint/' + joint.getName() + '/parent'] = joint.getParentFrame()
        result['joint/' + joint.getName() + '/child'] = joint.getChildFrame()
    return dict(sorted(result.items()))


def _transforms(frames, state):
    result = np.tile(np.eye(4), (len(frames), 1, 1))
    for i, frame in enumerate(frames.values()):
        t = frame.getTransformInGround(state)
        result[i, :3, :3] = [[t.R().get(j, k) for k in range(3)] for j in range(3)]
        result[i, :3, 3] = [t.p().get(j) for j in range(3)]
    return result


def model_transfer(source_path, target_path, protocol):
    import opensim as osim
    from ..k.constraints import couplers, synchronize
    osim.Logger.setLevelString('error')
    models = [osim.Model(str(p)) for p in (source_path, target_path)]
    states = [m.initSystem() for m in models]
    bindings = [couplers(m, s) for m, s in zip(models, states)]
    coordinates = [{m.getCoordinateSet().get(i).getName(): m.getCoordinateSet().get(i)
                    for i in range(m.getCoordinateSet().getSize())} for m in models]
    frames = [_frames(m) for m in models]
    if coordinates[0].keys() != coordinates[1].keys() or frames[0].keys() != frames[1].keys():
        raise ValueError('Native transfer coordinate/frame identities differ')
    base, steps, unverified_extensions = {}, {}, []
    for name, left in coordinates[0].items():
        right = coordinates[1][name]
        left_status = (left.getDefaultLocked(), left.isDependent(states[0]), int(left.getMotionType()))
        right_status = (right.getDefaultLocked(), right.isDependent(states[1]), int(right.getMotionType()))
        if left_status[1:] != right_status[1:]:
            raise ValueError(f'Native transfer coordinate policy changed: {name}')
        if left_status[0] != right_status[0]:
            if not (left_status[0] and not right_status[0] and name in protocol['approved_unlocks']):
                raise ValueError(f'Unregistered lock policy change: {name}')
            value = left.getDefaultValue()
            if not right.getRangeMin() <= value <= right.getRangeMax():
                raise ValueError(f'No shared native locked value: {name}')
            base[name] = value
            unverified_extensions.append({'coordinate': name, 'common_value': value,
                                          'source_locked': True, 'target_locked': False,
                                          'qualification': 'new motion outside native locked subdomain not validated'})
            continue
        if left_status[0]:
            if left.getDefaultValue() != right.getDefaultValue():
                raise ValueError(f'Locked coordinate differs: {name}')
            continue
        if left_status[1]:
            continue
        lo, hi = max(left.getRangeMin(), right.getRangeMin()), min(left.getRangeMax(), right.getRangeMax())
        if not np.isfinite([lo, hi]).all() or hi <= lo:
            raise ValueError(f'No finite shared coordinate interval: {name}')
        step = protocol['rotation_step_rad'] if left_status[2] == 1 else protocol['translation_step_m']
        step = min(step, (hi - lo) / 4)
        base[name] = float(np.clip(left.getDefaultValue(), lo + step, hi - step))
        steps[name] = step
    if not base:
        raise ValueError('No free coordinate probes')
    probes = [('common_default', base)]
    for name in steps:
        for sign in (-1, 1):
            q = dict(base); q[name] += sign * steps[name]
            probes.append((f'{name}:{sign:+}', q))
    precision = numerical_precision(**protocol['numerical_budget'])
    results, transforms = [], []
    for label, q in probes:
        pair = []
        for model, state, cs, coupling, fs in zip(models, states, coordinates, bindings, frames):
            for name, value in q.items(): cs[name].setValue(state, value, False)
            synchronize(state, coupling); model.realizePosition(state)
            pair.append(_transforms(fs, state))
        p, r = errors(*pair, precision)
        transforms.append(pair)
        results.append({'probe': label, 'coordinates': q, 'translation_max_m': float(p.max()),
                        'rotation_max_rad': float(r.max()),
                        'failed_frames': [n for n, bad in zip(frames[0], (p > precision.translation_m) | (r > precision.rotation_rad)) if bad]})
    response_rows = []
    for (label, _), pair in zip(probes[1:], transforms[1:]):
        p, r = errors(inverse(transforms[0][0]) @ pair[0], inverse(transforms[0][1]) @ pair[1], precision)
        response_rows.append({'probe': label, 'translation_max_m': float(p.max()), 'rotation_max_rad': float(r.max()),
                              'passed': bool(np.all(p <= precision.translation_m) and np.all(r <= precision.rotation_rad))})
    passed = all(not r['failed_frames'] for r in results) and all(r['passed'] for r in response_rows)
    return {'status': 'passed' if passed else 'failed', 'source': asset(source_path), 'target': asset(target_path),
            'frames': list(frames[0]), 'probes': results, 'responses': response_rows, 'precision': vars(precision),
            'unverified_domain_extensions': unverified_extensions,
            'scope': 'Known-state preservation on the common native coordinate domain only; not actor or A qualification',
            'qualified_actor': False, 'rom_set_admission': 'not_claimed; probes test kinematic implementation',
            'k_fit_used': False}


def han_transfers(root, program):
    rows = []
    for name in program['actor_indexes']:
        index = json.loads((Path(root) / name).read_text())
        for actor_id, entry in index['actors'].items():
            if not actor_id.startswith('han/'):
                continue
            receipt = json.loads(Path(entry['receipt']).read_text())
            build = receipt['build']; source = build['source_model']
            verify_asset({'path': source, 'sha256': build['source_sha256']})
            try:
                result = model_transfer(source, receipt['model']['path'], program['native_transfer_diagnostic'])
                rows.append({'legacy_actor_id': actor_id, **result})
            except (ValueError, RuntimeError, OSError) as exc:
                rows.append({'legacy_actor_id': actor_id, 'status': 'diagnostic_error', 'error': str(exc), 'qualified_actor': False})
    return rows
