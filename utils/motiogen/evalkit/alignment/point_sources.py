"""Position-only representation maps; no fabricated segment orientations."""
from __future__ import annotations
import numpy as np


def decode_humanml_ric(features, joints=22):
    """Independent analytic RIC decoder in native Y-up metres.

    This uses planar rotation matrices and cumulative translations, independent
    of either baseline's quaternion implementation. Other HumanML channels do
    not participate in the native RIC output route and gain no qualification.
    """
    f = np.asarray(features, dtype=float)
    if f.ndim != 2 or f.shape[1] != 263 or joints != 22 or not len(f):
        raise ValueError('Registered HumanML263 body22 clock required')
    observed = f[:, :67]
    if not np.isfinite(observed).all(): raise ValueError('Missing RIC observations cannot be filled')
    angle = np.r_[0., np.cumsum(f[:-1, 0])] * 2.
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.zeros((len(f), 3, 3)); rotation[:, 1, 1] = 1.
    rotation[:, 0, 0] = rotation[:, 2, 2] = c
    rotation[:, 0, 2] = -s; rotation[:, 2, 0] = s
    velocity = np.zeros((len(f), 3)); velocity[1:, 0] = f[:-1, 1]; velocity[1:, 2] = f[:-1, 2]
    root = np.cumsum(np.einsum('tij,tj->ti', rotation, velocity), axis=0); root[:, 1] = f[:, 3]
    points = np.einsum('tij,tkj->tki', rotation, f[:, 4:67].reshape(-1, 21, 3))
    points[:, :, (0, 2)] += root[:, None, (0, 2)]
    return np.concatenate([root[:, None], points], axis=1)


def ric_roundoff_bound(features):
    """Conservative float32 arithmetic bound from inputs, independent of errors.

    Native code accumulates half-yaw, evaluates sin/cos into float32 and rotates
    vectors with two quaternion cross products. gamma_(T+64) covers sequential
    summation and local arithmetic. Angle error is propagated via the planar
    rotation's Lipschitz bound, including all travelled distance. Assumes sin/cos
    within four ulps in their [-1,1] range; this assumption is explicit evidence,
    not an empirical calibration to the observed alignment residual.
    """
    f = np.asarray(features, float); n = len(f); u = np.finfo('float32').eps / 2
    if (n + 64) * u >= .01: raise ValueError('Clock outside audited numerical domain')
    gamma = (n + 64) * u / (1 - (n + 64) * u)
    angle_sum = np.r_[0., np.cumsum(abs(f[:-1, 0]))]
    travel = np.r_[0., np.cumsum(np.linalg.norm(f[:-1, 1:3], axis=1))]
    extent = np.max(np.linalg.norm(f[:, 4:67].reshape(n, 21, 3), axis=-1), axis=1)
    bound = 2 * gamma * angle_sum * (travel + extent) + 32 * gamma * (1 + travel + extent + abs(f[:, 3]))
    return bound


def capabilities(*, points, rotations=(), image_plane=False):
    if image_plane and rotations: raise ValueError('2D points do not identify segment SE(3)')
    return {'points': list(points), 'position_dimension': 2 if image_plane else 3,
            'independently_observed_rotations': list(rotations),
            'full_SE3': bool(rotations) and not image_plane and set(points) <= set(rotations),
            'missing_rotation_is_not_zero_rotation': True}
