import os
import struct
from pathlib import Path

import numpy as np
import pytest

from adapter import (
    AXIAL,
    WORLD,
    attributable_floor_stance,
    bind_calibration,
    calibration_hips,
    c3d_metadata,
    ground_wrench,
    optical_points,
    optical_record,
    point_names,
)
from boundary import allowed


def test_bounded_reader(tmp_path, monkeypatch):
    def entry(name, group, body):
        return (
            struct.pack("bb", len(name), group)
            + name
            + struct.pack("<h", len(body) + 2)
            + body
        )

    content = b"".join(
        [
            entry(b"POINT", -1, b"\x00"),
            entry(b"DATA_START", 1, b"\x02\x00\x03\x00\x00"),
            entry(b"USED", 1, b"\x02\x00\x01\x00\x00"),
            entry(b"LABELS", 1, b"\xff\x02\x02\x01C7\x00"),
        ]
    )
    h = bytearray(512)
    h[:2] = bytes([2, 80])
    struct.pack_into("<H", h, 16, 3)
    path = tmp_path / "toy.c3d"
    path.write_bytes(
        h + (bytes([0, 0, 1, 84]) + content).ljust(512, b"\x00") + b"sealed"
    )
    pread = os.pread

    def bounded(fd, size, offset):
        assert offset + size <= 1024
        return pread(fd, size, offset)

    monkeypatch.setattr(os, "pread", bounded)
    params, bounds = c3d_metadata(path)
    assert point_names(params) == ["C7"] and bounds["parameter_end"] == 1024
    b = bytearray(path.read_bytes())
    b[514] = 2
    path.write_bytes(b)
    with pytest.raises(ValueError, match="boundary"):
        c3d_metadata(path)


def test_observation_masks_and_axes():
    p = np.ones((2, 3, 3)) * [1000, 2000, 3000]
    xyz, ok = optical_points(
        p,
        ["A", "B", "B"],
        ["A", "B", "C"],
        np.array([[1, 1, 1], [0, 1, 1]], bool),
        WORLD,
        np.zeros(3),
    )
    np.testing.assert_array_equal(xyz[0, 0], [1.0, 3.0, -2.0])
    assert ok.sum() == 1 and np.isnan(xyz[~ok]).all()


def test_moment_about_world_origin():
    w = ground_wrench(
        [0.0, 0.0, 10.0], [0.0, 1000.0, 0.0], "Nmm", WORLD, [1.0, 0.0, 0.0]
    )
    np.testing.assert_allclose(w, [0.0, 10.0, 0.0, 0.0, 0.0, 9.0])
    with pytest.raises(ValueError):
        ground_wrench([0, 0, 0], [0, 0, 0], "Nm", -np.eye(3), [0, 0, 0])


@pytest.mark.parametrize(
    "contacts,expected",
    [
        ([], False),
        ([("bar", "right", 3)], False),
        ([("floor", "?", 1)], False),
        ([("floor", "left", 1), ("floor", "right", 1)], False),
        ([("floor", "left", 1), ("floor", "right", 2)], True),
    ],
)
def test_contact_attribution(contacts, expected):
    assert attributable_floor_stance(contacts) == expected


@pytest.mark.parametrize("study", ["grouvel", "laas"])
def test_optical_entry_and_frozen_calibration_scope(study):
    actor = "grouvel/P01" if study == "grouvel" else "laas/kv"
    # Only exercise actor admission and observation conversion on generated data.
    rows = [{"actor": actor, "role": "calibration", "id": i} for i in ("c1", "c2")]
    bound = bind_calibration(actor, {"roster": rows})
    with pytest.raises(PermissionError):
        bind_calibration("andy/5124", {"roster": rows})
    from types import SimpleNamespace

    with pytest.raises(PermissionError):
        bound(SimpleNamespace(access=SimpleNamespace(actor_id=actor)), [], None, None)
    names = sorted(
        {v for vs in AXIAL[study].values() for v in vs}
        | {side + s for side in "LR" for s in ("GT", "LM", "SPH", "LFE", "MFE")}
    )
    rng = np.random.default_rng(47)
    xyz = rng.normal(size=(4, len(names), 3))
    marks = dict(zip(names, xyz.transpose(1, 0, 2) / 1000))
    hips = calibration_hips(study, [marks, marks], 0.9)
    c3d = {
        "parameters": {
            "POINT": {"UNITS": {"value": ["mm"]}, "LABELS": {"value": names}}
        },
        "header": {"points": {"first_frame": 11, "frame_rate": 100}},
        "data": {
            "points": xyz.transpose(2, 1, 0),
            "meta_points": {"residuals": np.ones((1, len(names), 4))},
        },
    }
    record = optical_record(c3d, study, hips)
    assert record["frames"].shape == (4, 15, 4, 4)
    np.testing.assert_allclose(record["time"], [0.11, 0.12, 0.13, 0.14])
    assert record["rotation_valid"][:, :3].all()
    assert not record["position_valid"][:, 7:9].any()


@pytest.mark.parametrize(
    "path",
    [
        "/tmp/akxm_upload/file",
        "/foo/Participant_909/a",
        "/foo/andy/5319/S2T2",
        "/foo/opencap/subject4/STSweakLegs1",
        "/foo/opencap/subject11/squatsAsym1",
        "/benchmark/tasks/ardy.json",
    ],
)
def test_denied_before_stat(path):
    with pytest.raises(PermissionError):
        allowed(Path(path))


def test_three_type2_plate_channels():
    from adapter import grouvel_reaction, type2_plate_to_lab

    def values(v):
        return {"values": v}

    names = [
        axis + str(i)
        for i in range(1, 4)
        for axis in ("Fx", "Fy", "Fz", "Mx", "My", "Mz")
    ]
    # Registered Grouvel CORNERS, in laboratory mm and C3D quadrant order.
    corners = np.array([
        [[lo, 496, 0], [hi, 496, 0], [hi, 0, 0], [lo, 0, 0]]
        for lo, hi in [(-501, -4), (0, 496), (500, 998)]
    ])
    for plate in corners:
        np.testing.assert_array_equal(type2_plate_to_lab(plate), np.diag([-1, 1, -1]))
    profile = {
        "FORCE_PLATFORM": {
            "TYPE": values([2] * 3),
            "ORIGIN": values([0] * 9),
            "CORNERS": values(corners.ravel().tolist()),
            "CHANNEL": values(list(range(1, 19))),
        },
        "ANALOG": {
            "LABELS": values(names),
            "UNITS": values((["N"] * 3 + ["Nmm"] * 3) * 3),
        },
    }
    a = np.zeros((1, 18))
    a[0, :6] = [2, 3, -10, 1000, 2000, 3000]
    w = grouvel_reaction(a, profile)
    # Plate 1 center is (-0.2525, 0, -0.248) world m. Add center x force
    # to the rotated center moment (-1, -3, -2) Nm.
    np.testing.assert_allclose(w[0, 0], [-2, 10, -3, 1.48, -3.2615, -4.525])
    assert not w[:, 1:].any()
    profile["FORCE_PLATFORM"]["CHANNEL"]["values"][0] = 2
    with pytest.raises(ValueError, match="ambiguous"):
        grouvel_reaction(a, profile)


def test_type2_plate_basis_follows_corners():
    from adapter import type2_plate_to_lab

    # A translated, vertical plate with local X along lab Y and Y along lab Z.
    corners = np.array([[2, 5, 7], [2, 1, 7], [2, 1, 5], [2, 5, 5]])
    np.testing.assert_array_equal(
        type2_plate_to_lab(corners), [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    )
    with pytest.raises(ValueError, match="degenerate"):
        type2_plate_to_lab(np.zeros((4, 3)))
