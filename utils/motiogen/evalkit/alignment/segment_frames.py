"""Fixed declared segment bases with independent point-derived validation.

These are semantic rig frames, not measured anatomical axes. All three anchors
must be direct children of the body, so their origins move rigidly with it even
when the children's rotations change. A direction crossing a moving lumbar
joint cannot define a fixed thorax frame.
"""
from __future__ import annotations
import numpy as np

from .artifacts import identity
from .transforms import Precision, errors
from ..rom.geometry import frame_from_axes


def _basis(up, right):
    up, right = np.asarray(up, float), np.asarray(right, float)
    if up.shape != right.shape or up.shape[-1:] != (3,) or not np.isfinite([up, right]).all():
        raise ValueError('Paired finite segment directions required')
    length = np.linalg.norm(up, axis=-1)
    if np.any(length == 0):
        raise ValueError('Zero superior axis')
    y = up / length[..., None]
    perpendicular = right - np.sum(right*y, axis=-1, keepdims=True)*y
    if np.any(np.linalg.norm(perpendicular, axis=-1) <= 32*np.finfo(float).eps*np.linalg.norm(right, axis=-1)):
        raise ValueError('Segment axes are unidentifiable from collinear anchors')
    return frame_from_axes(up, right).swapaxes(-1, -2)


def freeze(skeleton, specification):
    """Derive one basis from frozen geometry, without using validation poses."""
    keys = ('body', 'superior', 'left', 'right')
    if set(specification) != set(keys) or len(set(specification.values())) != 4:
        raise ValueError('One body and three distinct rigid anchors required')
    indices = {key: skeleton.names.index(specification[key]) for key in keys}
    if any(skeleton.parents[indices[key]] != indices['body'] for key in keys[1:]):
        raise ValueError('Every anchor must be attached directly to the same rigid body')
    up = skeleton.offsets_m[indices['superior']]
    right = skeleton.offsets_m[indices['right']] - skeleton.offsets_m[indices['left']]
    basis = _basis(up, right)
    return {'schema': 'declared-segment-frame-v1', 'geometry_identity': identity(skeleton.as_dict()),
            'anchors': dict(specification), 'body_to_segment': basis.tolist(),
            'superior_length_m': float(np.linalg.norm(up)),
            'right_length_m': float(np.linalg.norm(right)),
            'right_perpendicular_length_m': float(np.linalg.norm(right - basis[:, 1]*(basis[:, 1]@right))),
            'axes': ['anterior = superior cross right', 'superior', 'right'],
            'provenance': 'frozen declared rig geometry; anatomical accuracy not established',
            'pose_dependent_parameters': False, 'k_fit_used': False}


def point_reference(positions, names, mapping):
    """Independent source points only; no fitted states or OSIM rotations."""
    p = np.asarray(positions, float)
    if p.ndim != 3 or p.shape[1:] != (len(names), 3) or not len(p) or not np.isfinite(p).all():
        raise ValueError('Finite raw point clocks required; missing frames are not filled')
    idx = {key: names.index(name) for key, name in mapping['anchors'].items()}
    origin = p[:, idx['body']]
    result = np.tile(np.eye(4), (len(p), 1, 1))
    result[:, :3, :3] = _basis(p[:, idx['superior']]-origin, p[:, idx['right']]-p[:, idx['left']])
    result[:, :3, 3] = origin
    return result


def mapped_frame(body_transform, mapping):
    result = np.array(body_transform, float, copy=True)
    result[..., :3, :3] = result[..., :3, :3] @ np.asarray(mapping['body_to_segment'])
    return result


def propagated_precision(mapping, position_precision):
    """Bound normalization conditioning from frozen geometry, not residuals.

    For ||dv|| <= e < ||v||, normalization changes by at most 2e/(||v||-e).
    The projection operator yy' changes by at most twice the unit-axis change.
    The Frobenius rotation bound follows from the three column bounds.
    Input precision is a two-path error bound and includes the declared FK
    arithmetic budget. Its provenance is retained, never upgraded by this step.
    """
    e = 2*position_precision.translation_m
    a, b, c = (mapping[k] for k in ('superior_length_m', 'right_length_m', 'right_perpendicular_length_m'))
    if e >= a:
        raise ValueError('Input uncertainty cannot identify the superior direction')
    dy = 2*e/(a-e)
    projected_error = e + 2*b*dy
    if projected_error >= c:
        raise ValueError('Input uncertainty cannot identify the rightward direction')
    dz = 2*projected_error/(c-projected_error)
    frobenius = np.sqrt((dy+dz)**2 + dy**2 + dz**2)
    if frobenius >= 2*np.sqrt(2):
        raise ValueError('Frame orientation has no useful bounded qualification')
    angular = 2*np.arcsin(frobenius/(2*np.sqrt(2))) + position_precision.rotation_rad
    return Precision(position_precision.translation_m, float(angular), position_precision.matrix_element,
                     position_precision.kind, position_precision.basis + '; rigid-anchor normalization bound from frozen geometry')


def assess(predicted, reference, precision):
    p, r = errors(predicted, reference, precision)
    failed = (p > precision.translation_m) | (r > precision.rotation_rad)
    return {'status': 'failed' if np.any(failed) else 'passed', 'frames': len(p),
            'translation_max_m': float(p.max()), 'rotation_max_rad': float(r.max()),
            'failed_frame_indices': np.flatnonzero(failed).tolist(), 'precision': vars(precision)}
