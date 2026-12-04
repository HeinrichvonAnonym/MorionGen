import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from motiogen.evalkit.alignment.artifacts import asset, identity, write_new
from motiogen.evalkit.alignment.optical_observations import OpticalObservationMap


def fixture(tmp_path, change=None):
    aid = 'andy/123'
    groups = {
        'Head': {'a': [0, 0, 0], 'b': [.2, 0, 0], 'c': [0, .3, 0], 'd': [.1, .1, .2]},
        'Arm': {'e': [0, 0, 0], 'f': [0, .4, 0]},
        'Shoulder': {'g': [.1, .1, .1]},
    }
    model = ET.Element('OpenSimDocument')
    m = ET.SubElement(model, 'Model', name='declared_actor_' + identity(aid)[:12])
    bodies = ET.SubElement(ET.SubElement(m, 'BodySet'), 'objects')
    markers = ET.SubElement(ET.SubElement(m, 'MarkerSet'), 'objects')
    local, attachments = {}, {}
    for body, points in groups.items():
        ET.SubElement(bodies, 'Body', name=body)
        for name, point in points.items():
            marker = ET.SubElement(markers, 'Marker', name=body + '__optical_' + name)
            ET.SubElement(marker, 'socket_parent_frame').text = '/bodyset/' + body
            ET.SubElement(marker, 'location').text = ' '.join(map(str, point))
            local[name] = point
            attachments[name] = {'body': body}
    ET.SubElement(bodies, 'Body', name='Neck')
    mapping = {'actor_id': aid, 'attachments': attachments, 'local_sites_m': local}
    if change:
        change(model, mapping)
    mp = tmp_path / 'model.osim'
    ET.ElementTree(model).write(mp)
    ref = write_new(tmp_path / 'mapping.json', mapping)
    bundle = write_new(tmp_path / 'bundle.json', {'actor_id': aid, 'model': asset(mp), 'optical_mapping': ref})
    return OpticalObservationMap(aid, asset(mp), ref, {'Head': ['a', 'b', 'c']}, bundle)


def motion(adapter):
    # Independent known rigid motion of every declared point. No K/IK used.
    rotations = Rotation.from_euler('XYZ', [[0, 0, 0], [25, -35, 70], [-80, 10, 90]], degrees=True).as_matrix()
    origins = np.array([[1, 2, 3], [2, -1, .1], [.1, .5, -.2]])
    local = json.load(open(adapter.mapping['path']))['local_sites_m']
    p = np.array([local[n] for n in adapter.names])
    points = np.einsum('tij,mj->tmi', rotations, p) + origins[:, None]
    return points, np.array([1., 1.01, 1.02]), rotations, origins


def test_known_pose_and_no_invented_partial_rotation(tmp_path):
    adapter = fixture(tmp_path)
    points, times, rotation, origin = motion(adapter)
    mapped = adapter.transport(points, adapter.names, times)
    np.testing.assert_allclose(mapped['body_frames']['Head'][:, :3, :3], rotation, atol=1e-14)
    np.testing.assert_allclose(mapped['body_frames']['Head'][:, :3, 3], origin, atol=1e-14)
    np.testing.assert_allclose(mapped['directions']['Arm']['world_direction'], rotation[:, :, 1], atol=1e-14)
    assert set(mapped['body_frames']) == {'Head'}
    assert mapped['unobserved_bodies'] == ['Neck']
    assert not mapped['native_motion_used'] and not mapped['K_used'] and not mapped['A_qualified']
    assert np.array_equal(mapped['times_s'], times)


def test_withheld_perturbation_does_not_move_pose(tmp_path):
    adapter = fixture(tmp_path)
    points, times, _, _ = motion(adapter)
    before = adapter.transport(points, adapter.names, times)
    points[:, adapter.names.index('d'), 2] += .05
    after = adapter.transport(points, adapter.names, times)
    assert np.array_equal(before['body_frames']['Head'], after['body_frames']['Head'])
    report = adapter.evaluate(after)['Head']
    withheld = next(c for c in report['checks'] if c['marker'] == 'd')
    assert not withheld['used_for_placement']
    np.testing.assert_allclose(withheld['distance_quantiles_m'], .05, atol=1e-14)
    assert report['measurement_acceptance_bound'] is None and not report['A_qualified']


def test_missing_support_and_missing_target_have_different_coverage(tmp_path):
    adapter = fixture(tmp_path)
    points, times, _, _ = motion(adapter)
    points[0, adapter.names.index('d')] = np.nan
    points[1, adapter.names.index('b')] = np.nan
    points[2, adapter.names.index('f')] = np.nan
    mapped = adapter.transport(points, adapter.names, times)
    assert mapped['frame_masks']['Head'].tolist() == [True, False, True]
    assert mapped['directions']['Arm']['valid'].tolist() == [True, True, False]
    assert np.isnan(mapped['body_frames']['Head'][1]).all()
    checks = adapter.evaluate(mapped)['Head']['checks']
    assert next(c for c in checks if c['marker'] == 'd')['valid_frames'] == 1


def test_input_identity_units_and_clock_failures(tmp_path):
    adapter = fixture(tmp_path)
    points, times, _, _ = motion(adapter)
    with pytest.raises(ValueError, match='clock'):
        adapter.transport(points, adapter.names, times[::-1])
    with pytest.raises(ValueError, match='columns'):
        adapter.transport(points, adapter.names[:-1] + [adapter.names[0]], times)
    with pytest.raises(ValueError, match='mask'):
        bad = points.copy()
        bad[0, 0, 0] = np.nan
        adapter.transport(bad, adapter.names, times)
    # Wrong scale is not silently absorbed by fitting a new local template.
    scaled = adapter.evaluate(adapter.transport(points * 1000, adapter.names, times))
    target = next(c for c in scaled['Head']['checks'] if c['marker'] == 'd')
    assert target['distance_quantiles_m'][1] > 100
    reversed_names = list(reversed(adapter.names))
    reordered = adapter.transport(points[:, ::-1], reversed_names, times)
    assert np.array_equal(reordered['points_m'], points)


def test_wrong_actor_local_zero_and_omitted_support_rejected(tmp_path):
    wrong = tmp_path / 'actor'
    wrong.mkdir()
    with pytest.raises(ValueError, match='actor'):
        fixture(wrong, lambda model, m: m.update(actor_id='andy/other'))
    changed = tmp_path / 'local'
    changed.mkdir()
    with pytest.raises(ValueError, match='attachment'):
        fixture(changed, lambda model, m: m['local_sites_m'].update(d=[0, 0, .5]))
    adapter = fixture(tmp_path)
    with pytest.raises(ValueError, match='triad'):
        OpticalObservationMap(adapter.actor_id, adapter.model, adapter.mapping, {}, adapter.observation_bundle)
    with pytest.raises(ValueError, match='distinct'):
        OpticalObservationMap(adapter.actor_id, adapter.model, adapter.mapping, {'Head': ['a', 'a', 'c']}, adapter.observation_bundle)
    new_model = tmp_path / 'other_model.osim'
    new_model.write_bytes(Path(adapter.model['path']).read_bytes() + b'\n')
    with pytest.raises(ValueError, match='exact'):
        OpticalObservationMap(adapter.actor_id, asset(new_model), adapter.mapping, {'Head': ['a', 'b', 'c']}, adapter.observation_bundle)


def test_body_frame_change_requires_all_local_points_to_follow(tmp_path):
    adapter = fixture(tmp_path)
    points, times, _, _ = motion(adapter)
    before = adapter.transport(points, adapter.names, times)
    # A proper rebase of every local site changes only body coordinates.
    c = Rotation.from_euler('XYZ', [.3, -.4, .2]).as_matrix()
    shift = np.array([.03, -.02, .05])
    parent = tmp_path / 'rebased'
    parent.mkdir()
    def rebase(xml, mapping):
        for n, p in mapping['local_sites_m'].items():
            if mapping['attachments'][n]['body'] != 'Head':
                continue
            value = c.T @ (np.asarray(p) - shift)
            mapping['local_sites_m'][n] = value.tolist()
            xml.find('.//Marker[@name="Head__optical_' + n + '"]/location').text = ' '.join(map(str, value))
    rebased = fixture(parent, rebase)
    after = rebased.transport(points, rebased.names, times)
    transform = np.eye(4)
    transform[:3, :3] = c
    transform[:3, 3] = shift
    np.testing.assert_allclose(after['body_frames']['Head'], before['body_frames']['Head'] @ transform, atol=1e-14)
    target = next(c for c in rebased.evaluate(after)['Head']['checks'] if c['marker'] == 'd')
    assert max(target['distance_quantiles_m']) < 1e-14
