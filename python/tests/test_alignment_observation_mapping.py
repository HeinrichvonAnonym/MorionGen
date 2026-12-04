import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from motiogen.evalkit.alignment.observation_mapping import (
    local_points_in_target, observe_points, rebase_joint_tree, source_frames_from_target)
from motiogen.evalkit.alignment.joint_calibration import joint_centres
from motiogen.evalkit.alignment.transforms import numerical_precision


def test_noncoincident_rotated_body_frames_preserve_observed_points():
    rng = np.random.default_rng(46)
    frames = np.tile(np.eye(4), (37, 1, 1))
    frames[:, :3, :3] = Rotation.random(37, random_state=rng).as_matrix()
    frames[:, :3, 3] = rng.normal(size=(37, 3))
    mapping = np.eye(4)
    mapping[:3, :3] = Rotation.from_euler('XYZ', [.7, -.2, .3]).as_matrix()
    mapping[:3, 3] = [.12, -.04, .08]
    points = rng.normal(size=(5, 3))
    original = observe_points(frames, points)
    changed = observe_points(frames @ mapping, local_points_in_target(points, mapping))
    np.testing.assert_allclose(changed, original, atol=2e-15)
    assert np.max(np.linalg.norm(observe_points(frames @ mapping, points)-original, axis=-1)) > .1


def test_functional_centres_and_osim_rebasing_keep_nonzero_source_offsets(tmp_path):
    from motiogen.evalkit.alignment.articulated import compile_osim, NativeOSIM
    rng = np.random.default_rng(47)
    rotations = Rotation.random(120, random_state=rng).as_matrix().reshape(40, 3, 3, 3)
    a = np.array([[0, 0, 0], [.1, .2, .3], [-.2, .3, -.1]])
    b = np.array([[0, 0, 0], [-.03, .06, .08], [.04, -.05, .07]])
    p = np.zeros((40, 3, 3)); p[:, 0] = rng.normal(size=(40, 3))
    for i in (1, 2):
        p[:, i] = p[:, i-1]+rotations[:, i-1] @ a[i]-rotations[:, i] @ b[i]
    frames = np.tile(np.eye(4), (40, 3, 1, 1))
    frames[:, :, :3, :3] = rotations; frames[:, :, :3, 3] = p
    precision = numerical_precision(dtype='float64', operations=4096, coordinate_scale_m=10.)
    fitted_a, fitted_b = np.zeros_like(a), np.zeros_like(b)
    for i in (1, 2):
        fit = joint_centres(frames[:20, i-1], frames[:20, i], precision, ['cal_a']*10+['cal_b']*10)
        assert fit['rank'] == 6
        fitted_a[i], fitted_b[i] = fit['parent_centre_m'], fit['child_centre_m']
    names = ['root', 'neck', 'head']
    definition = {'tree': {'names': names, 'parents': [-1, 0, 1], 'root': 0},
                  'segments': [{'name': name, 'points': {'marker': {'pos_b_m': [.2, .1, -.1]}}} for name in names]}
    skeleton, mappings, landmarks = rebase_joint_tree(definition, fitted_a, fitted_b)
    model = compile_osim(skeleton, tmp_path/'actor.osim', actor_id='test/actor',
                         geometry_evidence={'status': 'diagnostic'}, diagnostic_candidate=True,
                         world_up='Z', landmarks=landmarks)
    relative = rotations.copy()
    for i in (1, 2): relative[:, i] = rotations[:, i-1].swapaxes(-1, -2) @ rotations[:, i]
    q = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_euler('XYZ').reshape(40, 3, 3)
    result = NativeOSIM(model).evaluate(q, p[:, 0])
    np.testing.assert_allclose(source_frames_from_target(result, mappings), frames, atol=4e-15)
    for i, name in enumerate(names):
        np.testing.assert_allclose(observe_points(result[:, i], [landmarks[name]['marker']]),
                                   observe_points(frames[:, i], [[.2, .1, -.1]]), atol=3e-15)
    assert np.linalg.norm(fitted_b[1]) > .05


def test_improper_frame_is_not_accepted_as_a_body_rotation():
    mapping = np.eye(4); mapping[0, 0] = -1
    with pytest.raises(ValueError): local_points_in_target([[0, 0, 0]], mapping)
