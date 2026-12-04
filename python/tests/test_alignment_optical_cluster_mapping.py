import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from motiogen.evalkit.alignment.optical_cluster_mapping import calibrate_clusters, evaluate_cluster_frames
from motiogen.evalkit.alignment.marker_clusters import direct_frames
from motiogen.evalkit.alignment.transforms import inverse


NAMES = ['a', 'b', 'c', 'd']
SUPPORTS = {'body': ['a', 'b', 'c']}
ATTACHMENTS = {n: {'body': 'body'} for n in NAMES}
BUDGET = {'dtype': 'float64', 'operations': 4096, 'coordinate_scale_m': 10.}
SHAPE = np.array([[0., 0., 0.], [.2, 0., 0.], [0., .15, 0.], [.06, .08, .04]])


def records(bias=False):
    rng = np.random.default_rng(1723); rows = []; local_means = []
    attachment = np.eye(4); attachment[:3, :3] = Rotation.from_rotvec([.2, -.1, .3]).as_matrix()
    attachment[:3, 3] = [.04, .02, -.06]
    for name, n in [('cal-a', 31), ('cal-b', 257)]:
        surface = np.tile(np.eye(4), (n, 1, 1))
        surface[:, :3, :3] = Rotation.random(n, random_state=rng).as_matrix()
        surface[:, :3, 3] = rng.uniform(-.3, .3, (n, 3))
        points = (surface[:, :3, :3] @ SHAPE.T).swapaxes(-1, -2) + surface[:, None, :3, 3]
        body = surface @ inverse(attachment)
        if bias:
            body[:, :3, :3] = body[:, :3, :3] @ Rotation.from_euler('z', (.6*np.sin(np.arange(n)))[:, None]).as_matrix()
        local_means.append(np.einsum('tji,tmj->tmi', body[:, :3, :3], points-body[:, None, :3, 3]).mean(0))
        rows.append({'recording_id': name, 'names': NAMES, 'raw_optical_points': points,
            'surface_points': points, 'valid': np.ones((n, 4), bool),
            'site_rotations': np.repeat(body[:, None, :3, :3], 4, axis=1),
            'site_origins': np.repeat(body[:, None, :3, 3], 4, axis=1)})
    return rows, np.mean(local_means, axis=0), attachment


def fit(rows, initial):
    return calibrate_clusters(rows, NAMES, ATTACHMENTS, SUPPORTS, np.eye(4), initial, BUDGET)


def test_known_fixed_attachment_and_optical_only_shape_are_recovered():
    rows, initial, expected = records()
    local, mapping = fit(rows, initial)
    g = mapping['clusters']['body']
    np.testing.assert_allclose(g['T_OSIM_body_surface'], expected, atol=2e-15)
    np.testing.assert_allclose(local, SHAPE@expected[:3, :3].T+expected[:3, 3], atol=2e-15)
    assert g['shape']['calibration_recordings'] == ['cal-a', 'cal-b']
    assert not g['shape_uses_native_pose'] and not mapping['A_qualified']


def test_auxiliary_pose_error_cannot_deform_shape_and_drift_is_still_reported():
    rows, initial, _ = records(True)
    local, mapping = fit(rows, initial)
    expected = np.linalg.norm(SHAPE[:, None]-SHAPE[None], axis=-1)
    assert np.max(abs(np.linalg.norm(initial[:, None]-initial[None], axis=-1)-expected)) > .005
    np.testing.assert_allclose(np.linalg.norm(local[:, None]-local[None], axis=-1), expected, atol=2e-15)
    drift = evaluate_cluster_frames(rows[0], mapping, np.eye(4))['body']['difference']
    assert drift['rotation_error_rad']['maximum_absolute_value'] > .4
    points = rows[0]['raw_optical_points'].copy()
    surface, _ = direct_frames(points, [0, 1, 2])
    placed = surface @ inverse(np.asarray(mapping['clusters']['body']['T_OSIM_body_surface']))
    prediction = (placed[:, :3, :3]@local.T).swapaxes(-1, -2)+placed[:, None, :3, 3]
    np.testing.assert_allclose(prediction, points, atol=2e-15)
    points[:, 3, 0] += .02
    changed, _ = direct_frames(points, [0, 1, 2])
    np.testing.assert_array_equal(changed, surface)
    np.testing.assert_allclose(np.linalg.norm(prediction[:, 3]-points[:, 3], axis=-1), .02, atol=2e-15)


def test_missing_calibration_support_or_omitted_body_is_not_repaired():
    rows, initial, _ = records()
    rows[0]['raw_optical_points'][:, 0] = np.nan
    with pytest.raises(ValueError, match='unobserved'):
        fit(rows, initial)
    rows, initial, _ = records()
    with pytest.raises(ValueError, match='preregistered support'):
        calibrate_clusters(rows, NAMES, ATTACHMENTS, {}, np.eye(4), initial, BUDGET)
    with pytest.raises(ValueError, match='distinct'):
        fit([rows[0], rows[0]], initial)


def test_rotationally_ambiguous_two_action_calibration_is_rejected():
    rows, initial, _ = records()
    rows[1]['site_rotations'] = rows[1]['site_rotations'] @ np.diag([-1., -1., 1.])
    with pytest.raises(ValueError, match='numerically unidentifiable'):
        fit(rows, initial)
