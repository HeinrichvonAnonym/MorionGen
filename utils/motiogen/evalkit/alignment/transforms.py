"""Calibrate fixed frame mappings and validate them without a motion fit.

Both arguments describe the same physical frame in explicitly canonicalized world
coordinates. The local mapping B satisfies T_target = T_source B. Target states
must come from the independent sources declared in the experiment registration.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Precision:
    translation_m: float
    rotation_rad: float
    matrix_element: float
    kind: str
    basis: str

    def __post_init__(self):
        if self.kind not in ('deterministic', 'measurement') or not self.basis:
            raise ValueError('Precision needs its reference class and independent basis')
        if not all(np.isfinite(v) and v > 0 for v in (self.translation_m, self.rotation_rad, self.matrix_element)):
            raise ValueError('Positive finite error bounds are required')


def numerical_precision(*, dtype, operations, coordinate_scale_m,
                        serialization_position_step_m=0., serialization_rotation_step_rad=0.):
    """Forward-roundoff budget gamma_n, plus explicitly declared serialization steps.

    The operation and coordinate bounds belong to the source calculation, never
    to measured alignment residuals. They must be registered before evaluation.
    No biological/model-approximation tolerance is introduced here.
    """
    if operations < 1 or coordinate_scale_m <= 0:
        raise ValueError('Declare the operation count and coordinate bound')
    if serialization_position_step_m < 0 or serialization_rotation_step_rad < 0:
        raise ValueError('Quantization steps must be nonnegative')
    u = np.finfo(dtype).eps / 2
    if operations * u >= .01:
        raise ValueError('Roundoff bound too loose for a precision alignment claim')
    gamma = operations * u / (1 - operations * u)
    # Two independently evaluated paths; ||R-S||_F = 2 sqrt(2) sin(angle/2).
    matrix = 2 * gamma
    angular = 2 * np.arcsin(min(1., 3 * matrix / (2 * np.sqrt(2))))
    return Precision(float(np.sqrt(3) * (matrix * coordinate_scale_m + serialization_position_step_m)),
                     float(angular + serialization_rotation_step_rad), float(8 * matrix), 'deterministic',
                     f'gamma_n: dtype={np.dtype(dtype)}, operations={operations}, scale_m={coordinate_scale_m}; '
                     f'declared quantization steps={serialization_position_step_m}m/{serialization_rotation_step_rad}rad')


def validate_transforms(value, precision):
    value = np.asarray(value, float)
    if value.ndim < 2 or value.shape[-2:] != (4, 4) or not np.isfinite(value).all():
        raise ValueError('Finite SE(3) matrices are required; missing observations cannot be filled')
    rotation = value[..., :3, :3]
    error = np.max(abs(rotation.swapaxes(-1, -2) @ rotation - np.eye(3)))
    if (error > precision.matrix_element or
            np.max(abs(np.linalg.det(rotation) - 1)) > precision.matrix_element or
            np.max(abs(value[..., 3, :] - [0, 0, 0, 1])) > precision.matrix_element):
        raise ValueError('Not a proper rigid transform; do not silently orthogonalize the reference')
    return value


def inverse(value):
    value = np.asarray(value, float)
    result = np.zeros_like(value)
    result[..., :3, :3] = value[..., :3, :3].swapaxes(-1, -2)
    result[..., :3, 3] = -np.einsum('...ij,...j->...i', result[..., :3, :3], value[..., :3, 3])
    result[..., 3, 3] = 1
    return result


def errors(predicted, reference, precision):
    predicted = validate_transforms(predicted, precision)
    reference = validate_transforms(reference, precision)
    if predicted.shape != reference.shape:
        raise ValueError('Transform clocks and part shapes must match exactly')
    delta = inverse(predicted) @ reference
    r = delta[..., :3, :3]
    skew = np.stack([r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0], r[..., 1, 0] - r[..., 0, 1]], -1)
    angle = np.arctan2(np.linalg.norm(skew, axis=-1) / 2,
                       np.clip((np.trace(r, axis1=-2, axis2=-1) - 1) / 2, -1, 1))
    return np.linalg.norm(delta[..., :3, 3], axis=-1), angle


def calibrate_local(source, target, precision, recording_ids=None):
    source = validate_transforms(source, precision)
    target = validate_transforms(target, precision)
    if source.ndim != 3 or source.shape != target.shape or len(source) < 2:
        raise ValueError('Paired calibration frames are required')
    weights = np.ones(len(source)) / len(source)
    if recording_ids is not None:
        recording_ids = np.asarray(recording_ids, str)
        if recording_ids.shape != (len(source),) or np.any(recording_ids == ''):
            raise ValueError('Every calibration frame needs its recording identity')
        recordings, counts = np.unique(recording_ids, return_counts=True)
        weights = np.array([1 / (len(recordings) * counts[np.where(recordings == r)[0][0]])
                            for r in recording_ids])
    relative = inverse(source) @ target
    u, _, vh = np.linalg.svd(np.einsum('t,tij->ij', weights, relative[:, :3, :3]))
    sign = np.eye(3); sign[2, 2] = np.linalg.det(u @ vh)
    mapping = np.eye(4)
    mapping[:3, :3] = u @ sign @ vh
    mapping[:3, 3] = np.einsum('t,ti->i', weights, relative[:, :3, 3])
    validate_transforms(mapping, precision)
    return mapping


def assess_local(source, target, mapping, pose_groups, precision, required_pose_groups):
    mapping = validate_transforms(mapping, precision)
    source = validate_transforms(source, precision)
    if source.ndim != 3 or mapping.shape != (4, 4):
        raise ValueError('One fixed local mapping per physical frame is required')
    groups = np.asarray(pose_groups, str)
    if groups.shape != (len(source),):
        raise ValueError('Pose groups must match the source clock')
    missing = sorted(set(required_pose_groups) - set(groups))
    if missing:
        return {'status': 'insufficient_coverage', 'missing_pose_groups': missing}
    translation, rotation = errors(source @ mapping, target, precision)
    rows = {}
    for group in sorted(set(groups)):
        keep = groups == group
        p, r = translation[keep], rotation[keep]
        failed = (p > precision.translation_m) | (r > precision.rotation_rad)
        rows[group] = {'frames': int(keep.sum()), 'translation_max_m': float(p.max()),
                       'rotation_max_rad': float(r.max()),
                       'failed_frame_indices': np.flatnonzero(keep)[failed].tolist(),
                       'passed': not bool(failed.any())}
    return {'status': 'passed' if all(r['passed'] for r in rows.values()) else 'failed',
            'groups': rows, 'translation_max_m': float(translation.max()), 'rotation_max_rad': float(rotation.max()),
            'precision': vars(precision), 'scope': 'Fixed frame mapping over the registered pose domain; no K fit used'}


def assess_joint_relative(source_parent, source_child, target_parent, target_child,
                          parent_mapping, child_mapping, pose_groups, precision, required_pose_groups):
    """Check the inter-frame relationship without allowing scene placement to hide it."""
    sp, sc, tp, tc, bp, bc = [validate_transforms(v, precision) for v in
                            (source_parent, source_child, target_parent, target_child,
                             parent_mapping, child_mapping)]
    if not (sp.shape == sc.shape == tp.shape == tc.shape) or bp.shape != (4, 4) or bc.shape != (4, 4):
        raise ValueError('Paired parent/child clocks and fixed local mappings are required')
    predicted = inverse(sp @ bp) @ (sc @ bc)
    reference = inverse(tp) @ tc
    return assess_local(predicted, reference, np.eye(4), pose_groups, precision, required_pose_groups)


def assess_response(source_before, source_after, target_before, target_after, mapping, precision):
    """Compare the response to a registered perturbation; never estimate a new mapping."""
    sb, sa, tb, ta, b = [validate_transforms(v, precision) for v in
                        (source_before, source_after, target_before, target_after, mapping)]
    if not (sb.shape == sa.shape == tb.shape == ta.shape) or b.shape != (4, 4):
        raise ValueError('Paired before/after frames and one frozen mapping are required')
    p, r = errors(inverse(sb @ b) @ (sa @ b), inverse(tb) @ ta, precision)
    return {'status': 'passed' if np.all(p <= precision.translation_m) and np.all(r <= precision.rotation_rad) else 'failed',
            'translation_max_m': float(np.max(p)), 'rotation_max_rad': float(np.max(r))}

