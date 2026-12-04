"""Independent arithmetic checks for the 2026-11-25 conclusion audit.

This is an audit oracle, not a new runtime decoder. BVH parsing is shared and
explicitly excluded from the independence claim; rotation products and FK do
not call the reference FK, its Euler conversion, or the OpenSim compiler.
"""
from __future__ import annotations
import numpy as np


def axis_product(values, order):
    values = np.asarray(values, float)
    if values.ndim != 2 or values.shape[1] != len(order):
        raise ValueError('Paired axis order and angles required')
    out = np.broadcast_to(np.eye(3), (len(values), 3, 3)).copy()
    for k, axis in enumerate(order):
        c, s = np.cos(values[:, k]), np.sin(values[:, k])
        r = np.broadcast_to(np.eye(3), out.shape).copy()
        i, j = {'X': (1, 2), 'Y': (2, 0), 'Z': (0, 1)}[axis]
        r[:, i, i] = r[:, j, j] = c
        r[:, i, j], r[:, j, i] = -s, s
        out = out @ r
    return out


def bvh_oracle(parsed):
    """Audit the registered CoLLaboratE replacement-translation convention.

    It does not certify that convention as a universal BVH specification.
    Also report the evidence-bearing header/channel differences explicitly.
    """
    n, count = len(parsed.joints), parsed.frame_count
    frames = np.broadcast_to(np.eye(4), (count, n, 4, 4)).copy()
    local = np.empty((count, n, 3))
    rotations = np.empty((count, n, 3, 3))
    channel_geometry = []
    for i, joint in enumerate(parsed.joints):
        local[:, i] = joint.offset * .01
        columns, order = [], ''
        for k, name in enumerate(joint.channels):
            column = parsed.frames[:, joint.channel_start + k]
            if name.lower().endswith('position'):
                axis = 'XYZ'.index(name[0].upper())
                local[:, i, axis] = column * .01
                if i:
                    channel_geometry.append(float(np.max(abs(column - joint.offset[axis]))) * .01)
            elif name.lower().endswith('rotation'):
                columns.append(joint.channel_start + k)
                order += name[0].upper()
        rotations[:, i] = axis_product(np.deg2rad(parsed.frames[:, columns]), order)
        parent = joint.parent
        if parent < 0:
            frames[:, i, :3, :3] = rotations[:, i]
            frames[:, i, :3, 3] = local[:, i]
        else:
            frames[:, i, :3, :3] = frames[:, parent, :3, :3] @ rotations[:, i]
            frames[:, i, :3, 3] = (frames[:, parent, :3, 3]
                + np.einsum('tij,tj->ti', frames[:, parent, :3, :3], local[:, i]))
    return frames, local, rotations, max(channel_geometry, default=0.)


def frame_errors(left, right):
    a, b = np.asarray(left), np.asarray(right)
    if a.shape != b.shape or a.shape[-2:] != (4, 4):
        raise ValueError('Identical frame layouts required')
    p = np.linalg.norm(a[..., :3, 3] - b[..., :3, 3], axis=-1)
    r = np.swapaxes(a[..., :3, :3], -1, -2) @ b[..., :3, :3]
    v = np.stack((r[..., 2, 1]-r[..., 1, 2], r[..., 0, 2]-r[..., 2, 0],
                  r[..., 1, 0]-r[..., 0, 1]), -1)
    angle = np.arctan2(np.linalg.norm(v, axis=-1),
                      np.trace(r, axis1=-2, axis2=-1)-1)
    return p, angle


def origin_gauge_counterexample():
    """Different body-origin distances do not refute arbitrary local mappings.

    Two frames describe one rigid object, with two possible local origins.
    This refutes only an unconditional inference about *origins*, not the
    distance invariant of two independently established identical landmarks.
    """
    angles = np.array([[0., 0., 0.], [.3, -.7, 1.2], [-1., .4, -.6]])
    r = axis_product(angles, 'XYZ')
    source = np.broadcast_to(np.eye(4), (3, 2, 4, 4)).copy()
    source[:, :, :3, :3] = r[:, None]
    source[:, 1, :3, 3] = r @ np.array([0., .4, 0.])
    b = np.broadcast_to(np.eye(4), (2, 4, 4)).copy()
    b[1, :3, 3] = [0., .1, 0.]
    target = source @ b
    source_distance = np.linalg.norm(source[:, 1, :3, 3]-source[:, 0, :3, 3], axis=-1)
    target_distance = np.linalg.norm(target[:, 1, :3, 3]-target[:, 0, :3, 3], axis=-1)
    p, angle = frame_errors(source @ b, target)
    return {'source_origin_distances_m': source_distance.tolist(),
            'target_origin_distances_m': target_distance.tolist(),
            'fixed_local_mappings': b.tolist(),
            'mapping_position_max_m': float(p.max()), 'mapping_rotation_max_rad': float(angle.max()),
            'conclusion': 'An origin-distance mismatch alone does not refute fixed local frame transforms. Same physical landmark correspondence must first be independently established.'}
