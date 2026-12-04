import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from motiogen.evalkit.alignment.rotation_invariants import paired_rotation_invariants, rotation_angle, relative_rotation_frames
from motiogen.evalkit.alignment.transforms import numerical_precision

PRECISION = numerical_precision(dtype='float64', operations=4096, coordinate_scale_m=10.)


def frames(angles):
    result = np.tile(np.eye(4), (len(angles), 1, 1))
    result[:, :3, :3] = Rotation.from_rotvec(angles).as_matrix()
    return result


def evaluate(a, b, valid=None, indices=None):
    n = len(a)
    return paired_rotation_invariants(a, b, np.ones(n, bool) if valid is None else valid,
        np.arange(n) if indices is None else indices, np.arange(n)/120., [1, 30, 120], PRECISION)


def test_any_fixed_left_right_frames_and_origins_preserve_increment_angles():
    rng = np.random.default_rng(931); a = frames(rng.normal(size=(241, 3)))
    left, right = frames(rng.normal(size=(2, 3)))
    b = left@a@right
    # Translation/origin changes cannot affect this necessary rotation test.
    b[:, :3, 3] = rng.normal(size=(241, 3))*50
    result, _ = evaluate(a, b)
    assert max(v['angle_discrepancy_rad'][-1] for v in result['pairs'].values()) < 2e-15
    assert not result['A_qualified'] and result['fitted_parameters'] == 0


def test_endpoint_bound_is_tight_for_a_moving_frame_error():
    a = frames([[0., 0, 0], [0., 0, 0]])
    b = frames([[0., 0, -.2], [0., 0, .2]])
    report, _ = evaluate(a, b)
    assert report['pairs']['index_stride_1']['endpoint_fit_lower_bound_rad'][-1] == pytest.approx(.2)


def test_missing_frames_are_not_compacted_into_different_pairs():
    a = frames(np.zeros((4, 3))); valid = np.array([True, False, True, True])
    a[1] = np.nan
    report, arrays = evaluate(a, a, valid, np.array([0, 1, 30, 31]))
    np.testing.assert_array_equal(arrays['index_stride_1__original_pairs'], [[30, 31]])
    np.testing.assert_array_equal(arrays['index_stride_30__original_pairs'], [[0, 30]])
    assert report['pairs']['index_stride_1']['missing_endpoint_pairs'] == 1


def test_wrong_clock_alignment_and_reflection_are_detected():
    t = np.arange(241)/120
    a = frames(np.stack([np.zeros_like(t), np.zeros_like(t), t*t/4], -1))
    b = frames(np.stack([np.zeros_like(t), np.zeros_like(t), (t+.2)**2/4], -1))
    report, _ = evaluate(a, b)
    assert report['pairs']['index_stride_120']['angle_discrepancy_rad'][-1] > .09
    b[:, :3, 0] *= -1
    with pytest.raises(ValueError, match='proper rigid'):
        evaluate(a, b)


def test_zero_pi_and_absent_observation_do_not_generate_qualification():
    np.testing.assert_allclose(rotation_angle(Rotation.from_rotvec([[0, 0, 0], [np.pi, 0, 0]]).as_matrix()), [0, np.pi])
    a = np.full((4, 4, 4), np.nan)
    report, _ = evaluate(a, a, np.zeros(4, bool))
    assert all(r['angle_discrepancy_rad'] is None for r in report['pairs'].values())
    assert not report['A_qualified']
    with pytest.raises(ValueError, match='identities'):
        evaluate(a, a, np.zeros(4, bool), np.array([0, 2, 2, 3]))


def test_endpoint_relation_cancels_dynamic_root_error_but_not_child_drift():
    rng = np.random.default_rng(24)
    parent = frames(rng.normal(size=(241, 3))); child = frames(rng.normal(size=(241, 3)))
    root_error = frames(rng.normal(size=(241, 3)))
    a = relative_rotation_frames(parent, child)
    b = relative_rotation_frames(root_error@parent, root_error@child)
    report, _ = evaluate(a, b)
    assert report['pairs']['index_stride_1']['angle_discrepancy_rad'][-1] < 3e-15
    changed = root_error@child@frames(rng.normal(size=(241, 3)))
    report, _ = evaluate(a, relative_rotation_frames(root_error@parent, changed))
    assert report['pairs']['index_stride_1']['angle_discrepancy_rad'][-1] > .1
