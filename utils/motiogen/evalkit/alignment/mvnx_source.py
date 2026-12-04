"""Read declared MVNX v4 bodies and original kinematic states without a fit.

The source body origins, connectors and local landmarks are retained verbatim.
They describe the Xsens model, not independently measured anatomical truth.
No quaternion normalization, clock resampling or gap filling happens here.
"""
from __future__ import annotations

from dataclasses import dataclass
import xml.etree.ElementTree as ET
import numpy as np


NAMESPACE = 'http://www.xsens.com/mvn/mvnx'


def _tag(element):
    if not element.tag.startswith('{' + NAMESPACE + '}'):
        raise ValueError('Unregistered MVNX namespace')
    return element.tag.rsplit('}', 1)[-1]


def _child(element, name):
    children = element.findall('{' + NAMESPACE + '}' + name)
    if len(children) != 1:
        raise ValueError('Exactly one original ' + name + ' field required')
    return children[0]


def _numbers(element, shape):
    tokens = (element.text or '').split()
    if len(tokens) != int(np.prod(shape)):
        raise ValueError('Incomplete original ' + _tag(element) + ' field')
    values = np.asarray([float(t) for t in tokens], dtype=np.float64).reshape(shape)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite source values cannot be silently replaced')
    return values, tokens


def _segments(element):
    rows = []
    for segment in element:
        if _tag(segment) != 'segment':
            raise ValueError('Unexpected segment declaration')
        points = {}
        for point in _child(segment, 'points'):
            if _tag(point) != 'point' or point.attrib['label'] in points:
                raise ValueError('Duplicate or invalid declared landmark')
            values, tokens = _numbers(_child(point, 'pos_b'), (3,))
            points[point.attrib['label']] = {'pos_b_m': values.tolist(), 'source_tokens': tokens}
        rows.append({'name': segment.attrib['label'], 'id': int(segment.attrib['id']), 'points': points})
    if (not rows or len({r['name'] for r in rows}) != len(rows)
            or [r['id'] for r in rows] != list(range(1, len(rows) + 1))):
        raise ValueError('Original ordered segment identities are not contiguous and unique')
    return rows


def _joints(element):
    rows = []
    for joint in element:
        if _tag(joint) != 'joint':
            raise ValueError('Unexpected joint declaration')
        rows.append({'name': joint.attrib['label'],
                     'parent': (_child(joint, 'connector1').text or '').strip(),
                     'child': (_child(joint, 'connector2').text or '').strip()})
    if len({r['name'] for r in rows}) != len(rows):
        raise ValueError('Duplicate joint identities')
    return rows


def joint_tree(segments, joints):
    """Resolve both original connector offsets; never invent a joint centre."""
    names = [s['name'] for s in segments]
    if len(joints) != len(segments) - 1:
        raise ValueError('A connected source tree requires N-1 joints')
    by_name = {s['name']: s for s in segments}
    parents = [-1] * len(names)
    parent_points, child_points = np.zeros((len(names), 3)), np.zeros((len(names), 3))
    joint_names = [None] * len(names)
    for joint in joints:
        connectors = []
        for side in ('parent', 'child'):
            pair = joint[side].split('/')
            if len(pair) != 2 or pair[0] not in by_name or pair[1] not in by_name[pair[0]]['points']:
                raise ValueError('Unresolved native joint connector')
            connectors.append((names.index(pair[0]), by_name[pair[0]]['points'][pair[1]]['pos_b_m']))
        (p, pp), (c, cp) = connectors
        if c == p or joint_names[c] is not None:
            raise ValueError('Self-joint or multiply parented source body')
        parents[c], parent_points[c], child_points[c], joint_names[c] = p, pp, cp, joint['name']
    roots = [i for i, p in enumerate(parents) if p == -1]
    if len(roots) != 1:
        raise ValueError('Source joint graph does not have one root')
    order = [roots[0]]
    for i in order:
        order.extend(j for j, p in enumerate(parents) if p == i)
    if len(order) != len(names) or len(set(order)) != len(names):
        raise ValueError('Disconnected or cyclic source joint graph')
    return {'names': names, 'root': roots[0], 'parents': parents, 'topological_order': order,
            'parent_connector_m': parent_points.tolist(), 'child_connector_m': child_points.tolist(),
            'joint_names': joint_names}


def _frame(element, count):
    orientation, qt = _numbers(_child(element, 'orientation'), (count, 4))
    position, pt = _numbers(_child(element, 'position'), (count, 3))
    if np.any(np.linalg.norm(orientation, axis=-1) == 0):
        raise ValueError('Zero quaternion has no source orientation')
    return {'attributes': dict(element.attrib), 'orientation_wxyz': orientation,
            'position_m': position, 'orientation_tokens': qt, 'position_tokens': pt,
            'available_fields': sorted(_tag(c) for c in element)}


@dataclass
class MVNXMotion:
    definition: dict
    orientations_wxyz: np.ndarray
    positions_m: np.ndarray
    indices: np.ndarray
    times_ms: np.ndarray
    timecodes: list
    frame_attributes: list
    available_fields: list


def read(stream, *, header_only=False):
    """Stream a file, retaining every normal frame and all source identities.

    Header-only inspection stops before the first normal frame. It deliberately
    carries no claim of full payload validation or ZIP member CRC verification.
    """
    definition = {'namespace': NAMESPACE, 'position_units': 'metres, per MVNX v4 specification',
                  'quaternion_order': 'wxyz', 'orientation_frame': 'body to original global',
                  'source_definition_is_anatomical_truth': False, 'poses': {}}
    positions, orientations, indices, times, timecodes, attributes, fields = [], [], [], [], [], [], set()
    count = None
    root_seen = False
    for event, element in ET.iterparse(stream, events=('start', 'end')):
        name = _tag(element)
        if event == 'start':
            if not root_seen:
                root_seen = True
                if name != 'mvnx' or element.attrib.get('version') != '4':
                    raise ValueError('Only declared MVNX v4 is supported by this mapping')
                definition['version'] = element.attrib['version']
            if name == 'subject':
                if 'subject' in definition:
                    raise ValueError('Multiple original subjects require explicit separate routing')
                definition['subject'] = dict(element.attrib)
                count = int(element.attrib['segmentCount'])
                rate = float(element.attrib['frameRate'])
                if count < 1 or not np.isfinite(rate) or rate <= 0:
                    raise ValueError('Invalid declared source clock/body count')
            elif name == 'frames':
                definition['frames_attributes'] = dict(element.attrib)
                if int(element.attrib['segmentCount']) != count:
                    raise ValueError('Body count changes within the original file')
            continue
        if name == 'mvn':
            definition['exporter'] = dict(element.attrib)
        elif name == 'segments':
            definition['segments'] = _segments(element)
            if len(definition['segments']) != count:
                raise ValueError('Source body declaration/count differs')
            element.clear()
        elif name == 'joints':
            definition['joints'] = _joints(element)
            element.clear()
        elif name == 'frame':
            if 'tree' not in definition:
                definition['tree'] = joint_tree(definition['segments'], definition['joints'])
            if element.attrib['type'] == 'normal' and header_only:
                definition['inspection_scope'] = 'declarations and original reference poses; payload not fully consumed'
                return definition
            frame = _frame(element, count)
            if element.attrib['type'] != 'normal':
                pose = element.attrib['type']
                if pose not in ('identity', 'tpose', 'tpose-isb') or pose in definition['poses']:
                    raise ValueError('Unknown or duplicate original reference-pose type')
                definition['poses'][pose] = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in frame.items()}
            else:
                positions.append(frame['position_m'])
                orientations.append(frame['orientation_wxyz'])
                indices.append(int(element.attrib['index']))
                times.append(float(element.attrib['time']))
                timecodes.append(element.attrib.get('tc'))
                attributes.append(dict(element.attrib))
                fields.update(frame['available_fields'])
            element.clear()
    if header_only:
        raise ValueError('Original file has no normal frames')
    if not positions or 'tree' not in definition:
        raise ValueError('Original motion is empty or missing its source definition')
    indices, times = np.asarray(indices, dtype=np.int64), np.asarray(times, dtype=np.float64)
    if not np.isfinite(times).all() or np.any(np.diff(indices) != 1) or np.any(np.diff(times) <= 0):
        raise ValueError('Original clock is not contiguous and increasing; no resampling is allowed')
    definition['inspection_scope'] = 'complete original XML payload'
    return MVNXMotion(definition, np.stack(orientations), np.stack(positions), indices, times,
                      timecodes, attributes, sorted(fields))
