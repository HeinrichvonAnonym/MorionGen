"""Independent algebra on MVNX definitions and stored body states, without K.

Global positions are never replaced with the fixed-joint prediction. The latter
is a separately named hypothesis whose disagreement remains explicit evidence.
"""
from __future__ import annotations
import numpy as np


def rotations_wxyz(quaternions):
    """Homogeneous quaternion action q v q* / ||q||²; preserve stored input.

    This explicit orientation convention is scale invariant. It does not claim
    that rounded exported quaternions had exactly unit norm before decoding.
    """
    q = np.asarray(quaternions, dtype=np.float64)
    if q.shape[-1:] != (4,) or not np.isfinite(q).all():
        raise ValueError('Finite original wxyz quaternions required')
    w, x, y, z = np.moveaxis(q, -1, 0)
    n = w*w + x*x + y*y + z*z
    if np.any(n <= 0):
        raise ValueError('Zero quaternion is not an orientation')
    return np.stack((w*w+x*x-y*y-z*z, 2*(x*y-w*z), 2*(x*z+w*y),
                     2*(x*y+w*z), w*w-x*x+y*y-z*z, 2*(y*z-w*x),
                     2*(x*z-w*y), 2*(y*z+w*x), w*w-x*x-y*y+z*z), -1).reshape(q.shape[:-1]+(3,3)) / n[...,None,None]


def vector_summary(delta):
    value = np.asarray(delta, dtype=np.float64)
    if value.ndim != 2 or value.shape[1] != 3 or not len(value) or not np.isfinite(value).all():
        raise ValueError('Complete finite original vector clock required')
    distance = np.linalg.norm(value, axis=-1)
    return {'frames': len(value), 'quantile_probabilities': [0., .5, .95, .99, 1.],
            'distance_quantiles_m': np.quantile(distance, [0., .5, .95, .99, 1.]).tolist(),
            'maximum_frame_index': int(np.argmax(distance)),
            'maximum_component_m': float(np.max(abs(value)))}


def fixed_joint_prediction(definition, rotations, source_positions):
    r, p = np.asarray(rotations), np.asarray(source_positions)
    tree = definition['tree']
    n = len(tree['names'])
    if r.shape != (len(p), n, 3, 3) or p.shape[1:] != (n, 3) or not np.isfinite(p).all():
        raise ValueError('Original complete body clocks and fixed definition required')
    result = np.empty_like(p)
    root = tree['root']
    result[:, root] = p[:, root]
    closures = {}
    for child in tree['topological_order'][1:]:
        parent = tree['parents'][child]
        pp = np.asarray(tree['parent_connector_m'][child])
        cp = np.asarray(tree['child_connector_m'][child])
        delta = np.einsum('tij,j->ti', r[:, parent], pp) - np.einsum('tij,j->ti', r[:, child], cp)
        result[:, child] = result[:, parent] + delta
        closures[tree['joint_names'][child]] = vector_summary(p[:, parent] + delta - p[:, child])
    return result, closures


def point_candidates(definition, rotations, source_positions, requested):
    """Retain every original owner of each name; do not select by best residual."""
    r, p = np.asarray(rotations), np.asarray(source_positions)
    rows = {}
    for name in requested:
        candidates = {}
        for i, segment in enumerate(definition['segments']):
            if name in segment['points']:
                local = np.asarray(segment['points'][name]['pos_b_m'])
                candidates[segment['name']] = p[:, i] + np.einsum('tij,j->ti', r[:, i], local)
        if not candidates:
            raise ValueError('C3D field has no matching original MVNX landmark: ' + name)
        rows[name] = candidates
    return rows


def source_skeleton(definition):
    """Use native fixed connector geometry for the existing OpenSim compiler."""
    from .articulated import FixedSkeleton
    tree = definition['tree']
    if tree['root'] != 0 or np.any(np.asarray(tree['child_connector_m']) != 0):
        raise ValueError('This compiler requires source origins at proximal connectors; do not shift them silently')
    if any(parent >= i for i, parent in enumerate(tree['parents'])):
        raise ValueError('Native body ordering is not compatible with the registered compiler')
    return FixedSkeleton(tuple(tree['names']), tuple(tree['parents']),
                         np.asarray(tree['parent_connector_m']), ('XYZ',)*len(tree['names']))


def source_coordinates(definition, rotations, source_positions):
    """Re-express directly observed rotations as XYZ; no IK or optimization."""
    from scipy.spatial.transform import Rotation
    tree = definition['tree']
    relative = np.array(rotations, copy=True)
    for child, parent in enumerate(tree['parents']):
        if parent >= 0:
            relative[:, child] = rotations[:, parent].swapaxes(-1, -2) @ rotations[:, child]
    q = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_euler('XYZ').reshape(relative.shape[:2]+(3,))
    return q, np.asarray(source_positions)[:, tree['root']].copy()
