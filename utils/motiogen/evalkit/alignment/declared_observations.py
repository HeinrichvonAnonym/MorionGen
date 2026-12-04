"""Explicit source marker attachments, without joint-centre substitutions."""
from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from .observation_mapping import observe_points


def marker_attachments(payload):
    root = ET.fromstring(payload)
    bodies = {node.attrib['name'] for node in root.findall('.//BodySet/objects/Body')}
    result = {}
    for marker in root.findall('.//MarkerSet/objects/Marker'):
        name = marker.attrib['name']
        parent = marker.findtext('socket_parent_frame')
        legacy = marker.findtext('body')
        if parent is not None:
            path = parent.strip().split('/')
            if len(path) != 3 or path[:2] != ['', 'bodyset'] or legacy is not None:
                raise ValueError('Only explicit direct-body attachments are supported: '+name)
            body = path[2]
        elif legacy is not None:
            body = legacy.strip()
        else:
            raise ValueError('Missing source marker frame: '+name)
        point = np.fromstring(marker.findtext('location', ''), sep=' ')
        if body not in bodies or point.shape != (3,) or not np.isfinite(point).all() or name in result:
            raise ValueError('Invalid or ambiguous source marker attachment: '+name)
        result[name] = {'body': body, 'local_m': point.tolist()}
    if not result:
        raise ValueError('No explicit source marker attachments')
    return result


def observe_attached_points(frames, body_names, attachments):
    frames = np.asarray(frames)
    if frames.shape[-3:] != (len(body_names), 4, 4) or len(set(body_names)) != len(body_names):
        raise ValueError('Unique named body transforms required')
    points = []
    for attachment in attachments.values():
        index = body_names.index(attachment['body'])
        points.append(observe_points(frames[..., index, :, :], [attachment['local_m']])[..., 0, :])
    return np.stack(points, axis=-2)


def point_arithmetic_bound(frames, body_names, attachments):
    """Two evaluations of R p + t, including rounding of the difference.

    Each component uses three products, two additions and one translation
    addition. gamma_7 covers those six operations plus the final subtraction.
    This bound conditions on identical stored R, p and t; it is not an FK,
    source serialization, measurement or model-approximation error bound.
    """
    frames = np.asarray(frames, dtype=np.float64)
    u = np.finfo(np.float64).eps/2
    gamma = 7*u/(1-7*u)
    bounds = []
    for attachment in attachments.values():
        f = frames[..., body_names.index(attachment['body']), :, :]
        scale = np.einsum('...ij,j->...i', abs(f[..., :3, :3]), abs(np.asarray(attachment['local_m'])))
        scale += abs(f[..., :3, 3])
        bounds.append(2*gamma*scale + 16*np.nextafter(0., 1.))
    return np.stack(bounds, axis=-2)


def observation_coverage(attachments, observed_names):
    if len(observed_names) != len(set(observed_names)):
        raise ValueError('Ambiguous repeated observation name')
    actual, modeled = set(observed_names), set(attachments)
    return {'shared': sorted(actual & modeled), 'observed_without_attachment': sorted(actual-modeled),
            'model_without_observation': sorted(modeled-actual),
            'matching_policy': 'Exact source identifiers only; no origin or nearest-point fallback'}
