"""Independent known-state checks for source-declared articulated OSIM models."""
from __future__ import annotations
import numpy as np
from scipy.spatial.transform import Rotation
from .transforms import errors, inverse


def known_states(nodes, seed, random_count, step_rad, step_m):
    rng = np.random.default_rng(seed)
    q = rng.uniform(-.7, .7, (random_count, nodes, 3))
    root = rng.uniform(-1., 1., (random_count, 3))
    # One independently prescribed change for every rotational and scene DOF.
    perturb = np.repeat(q[:1], nodes * 3 + 3, axis=0)
    placement = np.repeat(root[:1], len(perturb), axis=0)
    for i in range(nodes * 3): perturb[i, i//3, i%3] += step_rad
    for i in range(3): placement[nodes*3+i, i] += step_m
    return np.concatenate([q, perturb]), np.concatenate([root, placement])


def source_fk(names, parents, orders, offsets, q, root):
    """NumPy/SciPy source recurrence, independent of the OpenSim compiler/SDK.

    Offsets must be raw source values, not recovered from the compiled OSIM.
    This is an exact representation correspondence, not an anatomical model.
    """
    result = np.tile(np.eye(4), (len(q), len(names), 1, 1))
    for i, order in enumerate(orders):
        local = Rotation.from_euler(order, q[:, i]).as_matrix()
        p = parents[i]
        if p < 0:
            result[:, i, :3, :3] = local
            result[:, i, :3, 3] = root
        else:
            result[:, i, :3, :3] = result[:, p, :3, :3] @ local
            result[:, i, :3, 3] = result[:, p, :3, 3] + np.einsum('tij,j->ti', result[:, p, :3, :3], offsets[i])
    return result


def compare_frames(prediction, reference, parents, precision):
    p, r = errors(prediction, reference, precision)
    parent = np.asarray(parents[1:])
    pp, rr = errors(inverse(prediction[:, parent]) @ prediction[:, 1:],
                    inverse(reference[:, parent]) @ reference[:, 1:], precision)
    return {'status': 'passed' if (np.all(p <= precision.translation_m) and np.all(r <= precision.rotation_rad)
                                  and np.all(pp <= precision.translation_m) and np.all(rr <= precision.rotation_rad)) else 'failed',
            'frames': len(p), 'translation_max_m': float(p.max()), 'rotation_max_rad': float(r.max()),
            'relative_translation_max_m': float(pp.max()), 'relative_rotation_max_rad': float(rr.max()),
            'per_part_translation_max_m': p.max(0).tolist(), 'per_part_rotation_max_rad': r.max(0).tolist()}


def source_split(rows, action_key):
    rows = sorted(rows, key=lambda r:r['member'])
    actions = sorted({action_key(r) for r in rows})
    calibration = [next(r for r in rows if action_key(r)==a) for a in actions[:2]]
    if len(calibration) < 2:
        selected = {r['member'] for r in calibration}
        calibration += [r for r in rows if r['member'] not in selected][:2-len(calibration)]
    if len(calibration) < 2:
        raise ValueError('At least two calibration recordings required')
    selected = {r['member'] for r in calibration}
    validation = [r for r in rows if r['member'] not in selected]
    if len(validation) < 2:
        raise ValueError('At least two noncalibration recordings required')
    return calibration, validation
