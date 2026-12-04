"""Calibrate optical shape separately from its fixed OSIM attachment frame.

Optical-only triads determine local shape with equal action weights. Auxiliary
native poses place one rigid transform per observable cluster, but cannot
shrink or deform that shape. Neither step grants measured anatomical accuracy.
"""
from __future__ import annotations
import numpy as np

from .marker_clusters import calibrate, direct_frames
from .transforms import calibrate_local, inverse, numerical_precision
from .native_point_mapping import transform_difference


def paired_frames(record, columns, support, gauge):
    """Return original-clock optical surface and auxiliary OSIM body poses."""
    points = record['surface_points'][:, columns] @ gauge[:3, :3].T + gauge[:3, 3]
    surface, valid = direct_frames(points, support)
    valid &= record['valid'][:, np.asarray(columns)[support]].all(-1)
    body = np.tile(np.eye(4), (len(points), 1, 1))
    body[:, :3, :3] = record['site_rotations'][:, columns[0]]
    body[:, :3, 3] = record['site_origins'][:, columns[0]]
    valid &= np.isfinite(body).all((1, 2))
    return body, surface, valid


def calibrate_clusters(records, names, attachments, supports, gauge, initial_local, numerical_budget):
    if len(records) != 2 or len({r['recording_id'] for r in records}) != 2:
        raise ValueError('Exactly the original two distinct calibration actions required')
    if any(r['names'] != names for r in records) or set(names) != set(attachments):
        raise ValueError('All original named optical columns must retain fixed attachments')
    groups = {}
    for i, name in enumerate(names):
        groups.setdefault(attachments[name]['body'], []).append(i)
    if set(supports) != {b for b, ids in groups.items() if len(ids) >= 3}:
        raise ValueError('Every potentially oriented cluster needs exactly one preregistered support')
    precision = numerical_precision(**numerical_budget)
    local = np.asarray(initial_local, float).copy()
    if local.shape != (len(names), 3) or not np.isfinite(local).all():
        raise ValueError('Complete initial local sites required for partial observations')
    evidence = {}
    for body_name, support_names in supports.items():
        columns = groups[body_name]; group_names = [names[i] for i in columns]
        if len(support_names) != 3 or len(set(support_names)) != 3:
            raise ValueError('One fixed triple of distinct source names required')
        support = [group_names.index(n) for n in support_names]
        # Shape sees every raw calibration optical frame, including frames
        # outside native time overlap. No auxiliary pose enters this function.
        shape = calibrate([{'recording_id': r['recording_id'], 'points': r['raw_optical_points'][:, columns]}
                           for r in records], support)
        bodies, surfaces, identities, counts = [], [], [], []
        for record in records:
            body, surface, valid = paired_frames(record, columns, support, gauge)
            if not valid.any():
                raise ValueError('A registered action cannot identify the fixed cluster attachment: '+body_name)
            bodies.append(body[valid]); surfaces.append(surface[valid])
            identities.extend([record['recording_id']] * int(valid.sum())); counts.append(int(valid.sum()))
        transform = calibrate_local(np.concatenate(bodies), np.concatenate(surfaces), precision, identities)
        # For the proper chordal rotation mean, the three local curvature
        # eigenvalues are the pairwise sums of signed singular values. A zero
        # eigenvalue leaves an arbitrary rotation; an SVD choice is not proof
        # of an identified attachment. The bound is arithmetic only.
        relative_mean = sum((b[:, :3, :3].swapaxes(-1, -2) @ s[:, :3, :3]).mean(0)
                            for b, s in zip(bodies, surfaces)) / len(bodies)
        u, singular, vh = np.linalg.svd(relative_mean)
        sign = -1 if np.linalg.det(u @ vh) < 0 else 1
        curvature = np.array([singular[1]+sign*singular[2], singular[0]+sign*singular[2],
                              singular[0]+singular[1]])
        arithmetic_bound = 12*(sum(counts)+16)*np.finfo(float).eps
        if curvature.min() <= arithmetic_bound:
            raise ValueError('Fixed cluster attachment rotation is numerically unidentifiable: '+body_name)
        template = np.asarray(shape['template_m'])
        local[columns] = template @ transform[:3, :3].T + transform[:3, 3]
        evidence[body_name] = {'names': group_names, 'columns': columns, 'support': support,
            'shape': shape, 'T_OSIM_body_surface': transform.tolist(),
            'attachment_valid_frames_per_calibration': counts,
            'rotation_mean_curvature': curvature.tolist(), 'rotation_mean_arithmetic_bound': arithmetic_bound,
            'shape_uses_native_pose': False, 'attachment_uses_validation': False,
            'shape_changed_by_attachment': False, 'measurement_acceptance_bound': None,
            'numerical_transform_construction_checks_only': vars(precision), 'A_qualified': False}
    return local, {'clusters': evidence,
        'partial_body_sites': {b: [names[i] for i in ids] for b, ids in groups.items() if b not in supports},
        'partial_sites_origin': 'Unchanged equal-action auxiliary-body local-site calibration; no invented full frame',
        'A_qualified': False, 'K_used': False}


def evaluate_cluster_frames(record, mapping, gauge):
    """Check fixed attachment drift, independently of optical shape prediction."""
    rows = {}
    for name, group in mapping['clusters'].items():
        body, surface, valid = paired_frames(record, group['columns'], group['support'], gauge)
        predicted = surface[valid] @ inverse(np.asarray(group['T_OSIM_body_surface']))
        rows[name] = {'valid_frames': int(valid.sum()), 'overlapping_frames': len(valid),
            'difference': transform_difference(predicted, body[valid]) if valid.any() else None,
            'reference': 'Original native body observations on registered clocks; not K, not independent measured anatomy',
            'mapping_changed': False, 'A_qualified': False}
    return rows
