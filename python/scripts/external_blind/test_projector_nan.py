"""Regression tests for the observation boundary in the Protocol D projector."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from motiogen.evalkit.alignment.core.actor_projection import IDS, Projector
from motiogen.evalkit.alignment.protocol_d_v2.calibration import AnatomicalProjector


def setup_projection():
    names = ["pelvis_" + n for n in ("tilt", "list", "rotation", "tx", "ty", "tz")]
    names.extend(["lumbar_extension", "lumbar_bending", "lumbar_rotation"])
    for side in ("l", "r"):
        for prefix, suffixes in [("hip", ("flexion", "adduction", "rotation")),
                                 ("arm", ("flex", "add", "rot"))]:
            names.extend(f"{prefix}_{n}_{side}" for n in suffixes)
        names.extend([f"knee_angle_{side}", f"elbow_flex_{side}"])
    index = {name: i for i, name in enumerate(names)}
    proj = AnatomicalProjector.__new__(AnatomicalProjector)
    proj.fk = SimpleNamespace(free=names, fi=index, index=index,
                              defaults=np.full(len(names), .123), lo=-10., hi=10.)
    offset = np.eye(4)
    offset[:3, 3] = [.01, -.02, .03]
    proj.segments = {"Thorax": {"local_frame": offset}}
    frames = np.tile(np.eye(4), (3, len(IDS), 1, 1))
    frames[:, IDS["Thorax"], :3, :3] = Rotation.from_euler("ZXY", [.24, .1, -.17]).as_matrix()
    frames[..., :3, 3] = np.random.default_rng(7).normal(size=frames.shape[:2] + (3,))
    valid = np.ones(frames.shape[:2], bool)
    return proj, dict(frames=frames, position_valid=valid.copy(), rotation_valid=valid.copy())


def test_masked_position_preserves_rotation_and_neighboring_seeds():
    proj, r = setup_projection()
    original = proj.initialize(r)
    r["frames"][0, IDS["Thorax"], :3, 3] = np.nan
    r["position_valid"][0, IDS["Thorax"]] = False
    r["frames"][1, IDS["RShank"], :3, 3] = np.nan
    r["position_valid"][1, IDS["RShank"]] = False
    actual = proj.initialize(r)
    expected = original.copy()
    j = proj.fk.fi["knee_angle_r"]
    expected[1, j] = proj.fk.defaults[j]
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


def test_masked_rotation_only_resets_dependent_seeds():
    proj, r = setup_projection()
    expected = proj.initialize(r)
    r["rotation_valid"][0, IDS["Thorax"]] = False
    r["frames"][0, IDS["Thorax"], :3, :3] = np.nan
    for name, j in proj.fk.fi.items():
        if name.startswith(("lumbar_", "arm_")):
            expected[0, j] = proj.fk.defaults[j]
    np.testing.assert_array_equal(proj.initialize(r).view(np.uint64), expected.view(np.uint64))


def test_finite_frame_uses_original_transform_accumulation():
    proj, r = setup_projection()
    frames = r["frames"].copy()
    frames[:, IDS["Thorax"]] = frames[:, IDS["Thorax"]] @ np.linalg.inv(proj.segments["Thorax"]["local_frame"])
    expected = Projector.initialize(proj, dict(r, frames=frames))
    np.testing.assert_array_equal(proj.initialize(r).view(np.uint64), expected.view(np.uint64))


def test_finite_identity_placeholder_keeps_legacy_arm_seed():
    proj, r = setup_projection()
    expected = proj.initialize(r)
    j = proj.fk.fi["arm_flex_r"]
    assert expected[0, j] != proj.fk.defaults[j]
    r["rotation_valid"][:, IDS["RUpperArm"]] = False
    np.testing.assert_array_equal(proj.initialize(r).view(np.uint64), expected.view(np.uint64))


@pytest.mark.parametrize("jacobian", [False, True])
def test_masked_residual_and_derivative_rows_are_zero(jacobian):
    proj, r = setup_projection()
    n, b = r["frames"].shape[:2]
    d = 2
    r["position_valid"][:, 1] = False
    r["rotation_valid"][:, 1] = False
    r["frames"][:, 1, :3] = np.nan
    rot = np.tile(np.eye(3), (n, b, 1, 1))
    pos = np.zeros((n, b, 3))
    w = np.ones((n, b, d, 3))
    j = w.copy()
    w[:, 1] = np.nan
    j[:, 1] = np.nan
    proj.canonical = lambda x, head, jac: (rot, pos, w, j) if jac else (rot, pos)
    proj.reg = {"solver": {"orientation_lever_m": .1}}
    output = proj.residual(np.zeros((n, d)), r, jacobian)
    residual = output[0] if jacobian else output
    assert np.isfinite(residual).all()
    assert not residual[:, 3:6].any()
    assert not residual[:, 3*b+9:3*b+18].any()
    if jacobian:
        assert np.isfinite(output[1]).all()
        assert not output[1][:, 3:6].any()
        assert not output[1][:, 3*b+9:3*b+18].any()
