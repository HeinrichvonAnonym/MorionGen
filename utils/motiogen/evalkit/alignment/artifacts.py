"""Content-bound A objects, experiments and qualification prerequisites."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def asset(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha256(path)}


def verify_asset(ref):
    if set(ref) != {'path', 'sha256'} or sha256(ref['path']) != ref['sha256']:
        raise ValueError('Frozen asset identity changed')


def write_new(path, value):
    """Never overwrite an experiment, calibration or qualification receipt."""
    path = Path(path)
    payload = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as handle:
        handle.write(payload)
    return asset(path)


def validate_registration(registration):
    if registration.get('schema') != 'osim-alignment-experiment-v1':
        raise ValueError('Unknown alignment experiment')
    if registration.get('reference_origin') not in {'known_state', 'raw_source', 'independent_measurement', 'native_provided'}:
        raise ValueError('An independent reference origin is required; K fits are not references')
    if registration.get('k_fit_used') is not False:
        raise ValueError('Reference independence must be explicit')
    for name in ('actor_id', 'source_representation_id', 'model_version'):
        if not registration.get(name):
            raise ValueError(f'Missing identity: {name}')
    for name in ('model', 'source_definition', 'precision_basis'):
        verify_asset(registration[name])
    calibration = registration['calibration_recordings']
    validation = registration['validation_recordings']
    if len(set(calibration)) < 2 or len(set(validation)) < 2:
        raise ValueError('At least two distinct recordings in each split are required')
    if set(calibration) & set(validation):
        raise ValueError('Calibration and validation recording families overlap')
    if len(set(registration['required_pose_groups'])) < 2:
        raise ValueError('A single pose does not establish cross-pose alignment')
    return identity(registration)


def qualification_gate(required, receipts):
    """Every pre-registered object must have matching, successful A evidence.

    ``required`` maps object IDs to their frozen binding (actor/model/source/experiment).
    Missing and unqualified objects cannot be removed from the denominator.
    """
    if not required:
        raise ValueError('An empty mandatory set cannot qualify K')
    from .certificates import certificate_issues
    rows = {}; reasons = {}
    for object_id, binding in required.items():
        row = receipts.get(object_id)
        if row is None:
            rows[object_id] = 'missing'
        elif row.get('binding') != binding:
            rows[object_id] = 'identity_mismatch'
        elif row.get('status') != 'passed' or row.get('independent_validation') is not True:
            rows[object_id] = 'unqualified'
        else:
            issues = certificate_issues(binding, row)
            rows[object_id] = 'unqualified' if issues else 'passed'
            if issues: reasons[object_id] = issues
    return {'schema': 'osim-alignment-gate-v2', 'required_count': len(required), 'rows': rows,
            'qualification_failures': reasons,
            'passed': all(v == 'passed' for v in rows.values()),
            'extra_receipts': sorted(set(receipts) - set(required)),
            'k2_0_allowed': all(v == 'passed' for v in rows.values())}

