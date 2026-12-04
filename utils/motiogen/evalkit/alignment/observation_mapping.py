"""Fixed observation attachments; body origins are not assumed to be joints.

The convention is T_world_target = T_world_source @ T_source_target.
Point coordinates therefore transform by the inverse local mapping. These
operations do not infer anatomical identity, measurement precision or ROM.
"""
from __future__ import annotations

import numpy as np

from .articulated import FixedSkeleton
from .transforms import inverse


def local_points_in_target(source_points, source_to_target):
    points = np.asarray(source_points, float)
    mapping = np.asarray(source_to_target, float)
    if (points.shape[-1:] != (3,) or mapping.shape != (4, 4)
            or not np.isfinite(points).all() or not np.isfinite(mapping).all()
            or not np.allclose(mapping[3], [0, 0, 0, 1], rtol=0, atol=1e-14)
            or not np.allclose(mapping[:3, :3].T @ mapping[:3, :3], np.eye(3), rtol=0, atol=1e-12)
            or np.linalg.det(mapping[:3, :3]) <= 0):
        raise ValueError('Finite local points and one proper fixed rigid mapping required')
    return np.einsum('ij,...j->...i', mapping[:3, :3].T, points-mapping[:3, 3])


def observe_points(body_frames, local_points):
    frames, points = np.asarray(body_frames, float), np.asarray(local_points, float)
    if frames.shape[-2:] != (4, 4) or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('Body transforms and named local point rows required')
    return np.einsum('...ij,mj->...mi', frames[..., :3, :3], points)+frames[..., None, :3, 3]


def rebase_joint_tree(definition, parent_centres, child_centres):
    """Use proximal joint frames inside OSIM, keeping source marker geometry.

    The two centres of each connection may both be nonzero in the original
    source body coordinates. This changes body frame coordinates consistently;
    it does not identify the centres anatomically or fit a pose.
    """
    tree = definition['tree']
    names, parents = tree['names'], tree['parents']
    a, b = np.asarray(parent_centres, float), np.asarray(child_centres, float)
    if (tree['root'] != 0 or a.shape != (len(names), 3) or b.shape != a.shape
            or not np.isfinite([a, b]).all() or np.any(b[0] != 0) or np.any(a[0] != 0)):
        raise ValueError('One complete fixed connection set with an unchanged root required')
    offsets = np.zeros_like(a)
    mappings = np.tile(np.eye(4), (len(names), 1, 1))
    mappings[:, :3, 3] = b
    for child, parent in enumerate(parents):
        if child:
            offsets[child] = a[child]-b[parent]
    skeleton = FixedSkeleton(tuple(names), tuple(parents), offsets, ('XYZ',)*len(names))
    landmarks = {}
    for index, segment in enumerate(definition['segments']):
        if segment['name'] != names[index]:
            raise ValueError('Source body ordering changed')
        landmarks[segment['name']] = {
            name: local_points_in_target(point['pos_b_m'], mappings[index]).tolist()
            for name, point in segment['points'].items()}
    return skeleton, mappings, landmarks


def source_frames_from_target(target_frames, source_to_target):
    frames, mappings = np.asarray(target_frames, float), np.asarray(source_to_target, float)
    if frames.ndim != 4 or mappings.shape != frames.shape[1:]:
        raise ValueError('All target bodies and one fixed mapping per body required')
    return frames @ inverse(mappings)
