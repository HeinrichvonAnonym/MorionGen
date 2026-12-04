import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from kineload.backends.pelvis import (
    PELVIS_ANGLES,
    runtime_pelvis_model,
    m1_runtime_solver,
    m1_pelvis_model,
    unwrap_pelvis_coordinates,
)
from kineload.io import asset, verify


@pytest.mark.parametrize("axis", PELVIS_ANGLES)
@pytest.mark.parametrize("direction", [-1, 1])
def test_cut_crossing_removes_filtered_derivative_spike(axis, direction):
    t = np.arange(201) / 100.0
    truth = direction * np.deg2rad(179 + 2 * (np.arange(len(t)) - 70))
    wrapped = (truth + np.pi) % (2 * np.pi) - np.pi
    np.testing.assert_allclose(np.rad2deg(wrapped[70:72]), direction * np.array([179, -179]))
    names = ["hip_flexion_r", *reversed(PELVIS_ANGLES), "pelvis_tx"]
    q = np.zeros((len(t), len(names)))
    col = names.index(axis)
    q[:, col] = wrapped
    q[:, 0] = wrapped  # Non-root coordinates must not be changed.
    original = q.tobytes()
    result, receipt = unwrap_pelvis_coordinates(q, names, np.zeros(len(t), bool))

    def derivatives(values):
        filtered = sosfiltfilt(butter(4, 10, fs=100, output="sos"), values)
        speed = np.gradient(filtered, t, edge_order=2)
        return speed, np.gradient(speed, t, edge_order=2)

    speed, accel = derivatives(result[:, col])
    true_speed, true_accel = derivatives(truth)
    _, broken_accel = derivatives(wrapped)
    assert np.max(np.abs(broken_accel - true_accel)) > 3000
    assert np.max(np.abs(speed - true_speed)) < 1e-10
    assert np.max(np.abs(accel - true_accel)) < 1e-10
    assert receipt["pelvis_euler_unwrap_applied"] is True
    assert receipt["pelvis_unwrap_jump_count"][axis] >= 1
    assert all(receipt["pelvis_unwrap_jump_count"][n] == 0 for n in PELVIS_ANGLES if n != axis)
    assert q.tobytes() == original
    np.testing.assert_array_equal(result[:, 0], q[:, 0])


def test_source_breaks_reset_angle_branch_and_exclude_boundary_jumps():
    q = np.tile(np.deg2rad([-179, 179, 177, -179, 179])[:, None], (1, 3))
    result, receipt = unwrap_pelvis_coordinates(q, PELVIS_ANGLES, [True, False, False, True, False])
    np.testing.assert_allclose(np.rad2deg(result[:, 0]), [-179, -181, -183, -179, -181])
    assert receipt["pelvis_unwrap_jump_count"] == dict.fromkeys(PELVIS_ANGLES, 2)
    only_boundary = q[:2]
    result, receipt = unwrap_pelvis_coordinates(only_boundary, PELVIS_ANGLES, [False, True])
    assert result.tobytes() == only_boundary.tobytes()
    assert receipt["pelvis_unwrap_jump_count_total"] == 0


@pytest.mark.parametrize("missing", [np.nan, 0.0])
def test_missing_or_unobserved_frames_do_not_bridge_branches(missing):
    q = np.tile(np.deg2rad([-179, 179, missing, 179, -179])[:, None], (1, 3))
    result, receipt = unwrap_pelvis_coordinates(q, PELVIS_ANGLES, np.zeros(5, bool), [True, True, False, True, True])
    np.testing.assert_allclose(np.rad2deg(result[[0, 1, 3, 4], 0]), [-179, -181, 179, 181])
    assert result[2].tobytes() == q[2].tobytes()
    assert receipt["pelvis_unwrap_jump_count"] == dict.fromkeys(PELVIS_ANGLES, 2)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_no_crossing_is_bit_identical_including_negative_zero(dtype):
    q = np.linspace(-1, 1, 301, dtype=dtype)[:, None] * np.array([[1, -1, 0.5, 2]], dtype=dtype)
    q[150, :3] = -0.0
    result, receipt = unwrap_pelvis_coordinates(q, [*PELVIS_ANGLES, "pelvis_ty"], np.zeros(len(q), bool))
    assert np.max(np.abs(result - q)) == 0.0
    assert result.tobytes() == q.tobytes()
    assert not np.shares_memory(result, q)
    assert receipt["pelvis_unwrap_jump_count"] == dict.fromkeys(PELVIS_ANGLES, 0)


def test_runtime_xml_changes_only_named_root_properties(tmp_path):
    coords = "".join(
        f'<Coordinate name="{name}"><default_value>0</default_value><range>-3.14 3.14</range><clamped>true</clamped><locked>false</locked></Coordinate>'
        for name in [*PELVIS_ANGLES, "hip_flexion_r"]
    )
    xml = '<OpenSimDocument>\r\n<!-- preserve -->\r\n<Model>' + coords + '</Model></OpenSimDocument>\r\n'
    source = tmp_path / "frozen.osim"
    source.write_bytes(xml.encode())
    ref = asset(source)
    target = tmp_path / "runtime.osim"
    receipt = runtime_pelvis_model(ref, target)
    expected = xml
    for name in PELVIS_ANGLES:
        start = expected.index(f'<Coordinate name="{name}">')
        stop = expected.index('</Coordinate>', start)
        expected = expected[:start] + expected[start:stop].replace('-3.14 3.14', '-1000 1000').replace('<clamped>true</clamped>', '<clamped>false</clamped>') + expected[stop:]
    assert target.read_bytes() == expected.encode()
    assert receipt["source_model"] == ref
    verify(ref)
    verify(receipt["model"])
    with pytest.raises(FileExistsError):
        runtime_pelvis_model(ref, source)
    verify(ref)


def test_runtime_opensim_model_accepts_multiple_turns(tmp_path, monkeypatch):
    import opensim as osim

    monkeypatch.chdir(tmp_path)
    osim.Logger.removeFileSink()
    model = osim.Model()
    body = osim.Body("pelvis", 1.0, osim.Vec3(0), osim.Inertia(1, 1, 1))
    joint = osim.FreeJoint("root", model.getGround(), osim.Vec3(0), osim.Vec3(0), body, osim.Vec3(0), osim.Vec3(0))
    for i, name in enumerate([*PELVIS_ANGLES, "pelvis_tx", "pelvis_ty", "pelvis_tz"]):
        c = joint.upd_coordinates(i)
        c.setName(name)
        c.setRangeMin(-np.pi)
        c.setRangeMax(np.pi)
        c.setDefaultClamped(True)
    model.addBody(body)
    model.addJoint(joint)
    model.finalizeConnections()
    source = tmp_path / "frozen.osim"
    model.printToXML(str(source))
    original = asset(source)
    receipt = runtime_pelvis_model(original, tmp_path / "runtime.osim")
    runtime = osim.Model(receipt["model"]["path"])
    state = runtime.initSystem()
    for name in PELVIS_ANGLES:
        coord = runtime.updCoordinateSet().get(name)
        assert coord.getRangeMin() == -1000
        assert coord.getRangeMax() == 1000
        assert coord.getDefaultClamped() is False
        for value in [-4 * np.pi, 4 * np.pi]:
            coord.setValue(state, value, True)
            assert coord.getValue(state) == value
    # Translation and the source model keep their original clamp policies.
    assert runtime.getCoordinateSet().get("pelvis_tx").getDefaultClamped() is True
    verify(original)


def test_missing_coordinate_is_rejected_before_runtime_copy(tmp_path):
    source = tmp_path / "incomplete.osim"
    source.write_text('<OpenSimDocument><Model/></OpenSimDocument>')
    target = tmp_path / "runtime.osim"
    with pytest.raises(ValueError, match="requires one coordinate"):
        runtime_pelvis_model(asset(source), target)
    assert not target.exists()


def test_m1_coupler_binding_preserves_frozen_function_and_other_model_input(tmp_path):
    from types import FunctionType

    source = tmp_path / "frozen.osim"
    source.write_text("synthetic frozen fixture")
    calls = []

    def couple(path, order, q):
        calls.append((path, order, q))
        return q.copy()

    def solver(model, order, q, option="frozen", *, policy="same"):
        return model, _couple_patellofemoral_betas(model, order, q), option, policy

    frozen = FunctionType(solver.__code__, {"_couple_patellofemoral_betas": couple}, argdefs=solver.__defaults__)
    frozen.__kwdefaults__ = solver.__kwdefaults__
    adapted = m1_runtime_solver(frozen, asset(source))
    q = np.tile(np.array([7.0, -8.0, 10.0]), (2, 1))
    used, returned, option, policy = adapted("runtime.osim", PELVIS_ANGLES, q)
    assert used == "runtime.osim"  # The ID/SO model input is still the runtime copy.
    assert calls[0][0] == source and calls[0][2] is q
    assert returned.tobytes() == q.tobytes()  # No clamp of already unwrapped angles.
    assert option == "frozen" and policy == "same"
    assert adapted.__code__ is frozen.__code__
    assert frozen.__globals__["_couple_patellofemoral_betas"] is couple
    frozen("original.osim", PELVIS_ANGLES, q)
    assert calls[-1][0] == "original.osim"


def m1_fixture_model(tmp_path, limit=1.0):
    source = tmp_path / "frozen.osim"
    source.write_bytes((
        '<OpenSimDocument>\r\n<Model>' + ''.join(
            f'<Coordinate name="{name}"><range>{-limit} {limit}</range><clamped>true</clamped></Coordinate>'
            for name in PELVIS_ANGLES
        ) + '</Model>\r\n</OpenSimDocument>'
    ).encode())
    return asset(source)


def test_m1_no_wrap_model_is_bit_identical(tmp_path):
    source = m1_fixture_model(tmp_path)
    q = np.zeros((20, 3))
    q[0] = -0.0
    original = q.tobytes()
    _, unwrap = unwrap_pelvis_coordinates(q, PELVIS_ANGLES, np.zeros(20, bool))
    receipt = m1_pelvis_model(source, tmp_path / "runtime.osim", PELVIS_ANGLES, unwrap,
                             {"native": q, "resampled_100hz": q, "filtered_100hz": q})
    assert receipt["relaxation_applied"] is False
    assert receipt["unwrap_trigger"] is False
    assert receipt["model"]["sha256"] == source["sha256"]
    assert q.tobytes() == original
    assert all(not any(v.values()) for v in receipt["outside_original_range_count"].values())
    verify(source)


def test_m1_actual_wrap_activates_model_even_with_wide_original_bounds(tmp_path):
    source = m1_fixture_model(tmp_path, limit=1000)
    q = np.tile(np.deg2rad([-179, 179])[:, None], (1, 3))
    continuous, unwrap = unwrap_pelvis_coordinates(q, PELVIS_ANGLES, [True, False])
    receipt = m1_pelvis_model(source, tmp_path / "runtime.osim", PELVIS_ANGLES, unwrap, {"native": continuous})
    assert receipt["relaxation_applied"] is True
    assert receipt["unwrap_trigger"] is True
    assert all(v["default_clamped"] is False for v in receipt["coordinates"].values())


@pytest.mark.parametrize("axis", PELVIS_ANGLES)
@pytest.mark.parametrize("stage", ["native", "resampled_100hz", "filtered_100hz"])
def test_m1_out_of_range_activates_model_without_wrap(tmp_path, axis, stage):
    source = m1_fixture_model(tmp_path)
    q = np.zeros((20, 3))
    _, unwrap = unwrap_pelvis_coordinates(q, PELVIS_ANGLES, np.zeros(20, bool))
    samples = {key: q.copy() for key in ["native", "resampled_100hz", "filtered_100hz"]}
    samples[stage][10, PELVIS_ANGLES.index(axis)] = -1.01
    receipt = m1_pelvis_model(source, tmp_path / "runtime.osim", PELVIS_ANGLES, unwrap, samples)
    assert receipt["relaxation_applied"] is True
    assert receipt["unwrap_trigger"] is False
    assert receipt["outside_original_range_count"][stage][axis] == 1
    assert all(v["range"] == [-1000, 1000] for v in receipt["coordinates"].values())


def test_m1_filter_overshoot_alone_activates_model(tmp_path):
    source = m1_fixture_model(tmp_path, limit=np.pi / 2)
    q = np.zeros((100, 3))
    q[50:, 0] = 1.5
    _, unwrap = unwrap_pelvis_coordinates(q, PELVIS_ANGLES, np.zeros(100, bool))
    filtered = sosfiltfilt(butter(4, 10, fs=100, output="sos"), q, axis=0, padtype="odd", padlen=15)
    assert q.max() < np.pi / 2 < filtered.max()
    receipt = m1_pelvis_model(source, tmp_path / "runtime.osim", PELVIS_ANGLES, unwrap,
                             {"resampled_100hz": q, "filtered_100hz": filtered})
    assert receipt["relaxation_applied"] is True
    assert not any(receipt["outside_original_range_count"]["resampled_100hz"].values())
    assert receipt["outside_original_range_count"]["filtered_100hz"]["pelvis_tilt"] > 0
