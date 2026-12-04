"""Anatomical features from points and segment frames (numpy only).

Frames follow the OpenSim body convention shared by all reference models used here: x anterior,
y superior, z to the right.  Left-side quantities are mirrored (z -> -z) so that both sides share
one set.

Ball joints (shoulder: humerus in thorax; hip: femur in pelvis) use a swing-twist split about the
neutral long axis (-y, the hanging segment):

* swing: elevation ``theta`` = angle between the segment and -y (0 hanging, 180 straight up) and
  azimuth ``phi`` = atan2(z, x) of the segment direction (0 anterior, 90 lateral);
* twist ``psi``: angle about the segment of the distal segment direction (forearm, shank) taken
  with the distal hinge flexed, measured from the swung neutral reference (anterior for the
  forearm, posterior for the shank) so that the neutral pose has psi = 0.

The split is singular only at theta = 180, unlike ISB Y-X-Y which is singular at the hanging pose.
"""
from __future__ import annotations

import numpy as np

DOWN = np.array([0., -1., 0.])
TWIST_REFERENCE = {"shoulder": np.array([1., 0., 0.]), "hip": np.array([-1., 0., 0.])}
MIRROR = np.diag([1., 1., -1.])


def unit(v, axis=-1):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=axis, keepdims=True)


def mirror(v, side):
    return np.asarray(v) @ MIRROR if side in ("l", "left") else np.asarray(v)


def swing_matrix(d):
    """Minimal rotation(s) taking DOWN to unit direction(s) d; shape (..., 3, 3)."""
    d = unit(d)
    axis = np.cross(DOWN, d)
    s = np.linalg.norm(axis, axis=-1)
    c = np.clip(np.sum(d * DOWN, axis=-1), -1., 1.)
    k = np.where(s[..., None] > 1e-12, axis / np.maximum(s, 1e-12)[..., None], np.array([0., 0., 1.]))
    K = np.zeros(d.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    eye = np.broadcast_to(np.eye(3), K.shape)
    return eye + s[..., None, None] * K + (1 - c)[..., None, None] * (K @ K)


def ball_features(segment, distal, joint):
    """theta, phi, psi in degrees from segment and distal-segment directions in the proximal frame.

    psi is NaN where the distal direction is (anti)parallel to the segment (hinge near extension)."""
    d, f = unit(segment), unit(distal)
    theta = np.degrees(np.arccos(np.clip(np.sum(d * DOWN, axis=-1), -1., 1.)))
    phi = np.degrees(np.arctan2(d[..., 2], d[..., 0]))
    reference = np.einsum("...ij,j->...i", swing_matrix(d), TWIST_REFERENCE[joint])
    perpendicular = f - np.sum(f * d, axis=-1, keepdims=True) * d
    size = np.linalg.norm(perpendicular, axis=-1)
    perpendicular = perpendicular / np.maximum(size, 1e-12)[..., None]
    psi = np.degrees(np.arctan2(np.sum(np.cross(reference, perpendicular) * d, axis=-1),
                                np.sum(reference * perpendicular, axis=-1)))
    return theta, phi, np.where(size > np.sin(np.radians(20.)), psi, np.nan)


def hinge_flexion(a, b, c):
    """180 minus the angle at b between b->a and b->c (0 straight), degrees."""
    u, v = np.asarray(a) - b, np.asarray(c) - b
    return 180 - np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=-1), np.sum(u * v, axis=-1)))


def frame_from_axes(up, right):
    """Rows (x anterior, y superior, z right) from a superior and a rightward vector of one rigid segment;
    z is orthogonalised against y and x = y x z."""
    y = unit(up)
    z = np.asarray(right, float)
    z = unit(z - np.sum(z * y, axis=-1, keepdims=True) * y)
    return np.stack([np.cross(y, z), y, z], axis=-2)


def articulated_ball_features(origins, rotations, names, bindings):
    """Public centre-chain features with explicitly named proximal body frames.

    Rotations have body axes in columns. A shoulder binding must name thorax,
    even when its kinematic parent is a clavicle. No Euler-coordinate aliases.
    """
    out = {}
    for label, spec in bindings.items():
        ids = [list(names).index(n) for n in spec['centres']]
        F = np.swapaxes(rotations[:, list(names).index(spec['proximal_frame'])], -1, -2)
        a, b, c = (origins[:, i] for i in ids)
        seg = mirror(np.einsum('tij,tj->ti', F, b-a), spec['side'])
        distal = mirror(np.einsum('tij,tj->ti', F, c-b), spec['side'])
        out[label] = np.stack(ball_features(seg, distal, spec['feature']), -1)
    return out
