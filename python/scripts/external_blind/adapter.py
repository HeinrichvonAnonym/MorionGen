"""External optical source metadata and coordinate conversion, with no solver changes."""

import hashlib
import math
import os
import re
import struct

import numpy as np


def c3d_metadata(path):
    """Read only the Intel C3D header and parameter blocks, never sample storage."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        header = os.pread(fd, 512, 0)
        if len(header) != 512 or header[1] != 80:
            raise ValueError("invalid C3D header")
        param = (header[0] - 1) * 512
        sample = (struct.unpack_from("<H", header, 16)[0] - 1) * 512
        if not 512 <= param <= sample - 512 or sample > os.fstat(fd).st_size:
            raise ValueError("overlapping C3D sections")
        ph = os.pread(fd, 4, param)
        if len(ph) != 4 or ph[3] != 84:
            raise ValueError("unsupported parameter format")
        length = ph[2] * 512
        if not 512 <= length <= sample - param:
            raise ValueError("parameter section exceeds sample boundary")
        data = os.pread(fd, length - 4, param + 4)
        if len(data) != length - 4:
            raise ValueError("truncated parameters")
    finally:
        os.close(fd)
    groups, entries = {}, []
    i = 0
    while i + 2 <= len(data):
        nl, gid = struct.unpack_from("bb", data, i)
        if not nl or not gid:
            break
        i += 2
        name = data[i : i + abs(nl)].decode("latin1").upper()
        i += abs(nl)
        offset = struct.unpack_from("<h", data, i)[0]
        end = i + offset if offset else len(data)
        if not i + 2 <= end <= len(data):
            raise ValueError("invalid parameter offset")
        if gid < 0:
            groups[-gid] = name
        else:
            entries.append((gid, name, data[i + 2 : end]))
        i = end
    result = {}
    selected = {
        "POINT": {"USED", "RATE", "UNITS", "X_SCREEN", "Y_SCREEN", "DATA_START"},
        "ANALOG": {"USED", "RATE"},
        "FORCE_PLATFORM": {
            "USED",
            "TYPE",
            "CHANNEL",
            "CORNERS",
            "ORIGIN",
            "CAL_MATRIX",
        },
        "SUBJECTS": {
            "GENDER",
            "HEIGHT_MM",
            "WEIGHT_KG",
            "LLEGLENGTH_MM",
            "RLEGLENGTH_MM",
        },
        "PROCESSING": {"BODYMASS", "HEIGHT", "BODYHEIGHT", "SEX", "GENDER"},
    }
    for gid, name, buf in entries:
        group = groups[gid]
        if name not in selected.get(group, ()) and not (
            group in ("POINT", "ANALOG") and re.fullmatch(r"LABELS\d*|UNITS\d*", name)
        ):
            continue
        dtype, nd = struct.unpack_from("bB", buf)
        dims = buf[2 : 2 + nd]
        size = math.prod(dims)
        raw = buf[2 + nd : 2 + nd + size * abs(dtype)]
        if dtype == -1:
            width = dims[0] if dims else 1
            values = [
                raw[j : j + width].decode("latin1").strip(" \x00")
                for j in range(0, len(raw), max(1, width))
            ]
        else:
            fmt = {1: "b", 2: "h", 4: "f"}[dtype]
            values = list(struct.unpack("<" + str(size) + fmt, raw))
        result.setdefault(group, {})[name] = dict(dimensions=list(dims), values=values)
    if (int(result["POINT"]["DATA_START"]["values"][0]) - 1) * 512 != sample:
        raise ValueError("conflicting sample address")
    return result, dict(
        header_sha256=hashlib.sha256(header + ph + data).hexdigest(),
        first_frame=struct.unpack_from("<H", header, 6)[0],
        last_frame=struct.unpack_from("<H", header, 8)[0],
        sample_offset=sample,
        parameter_end=param + length,
        parameter_offset=param,
    )


def point_names(params):
    block = params["POINT"]
    labels = []
    for key in sorted(
        (k for k in block if re.fullmatch(r"LABELS\d*", k)),
        key=lambda k: int(k[6:] or 1),
    ):
        labels.extend(block[key]["values"])
    return [v.split(":")[-1].upper() for v in labels[: block["USED"]["values"][0]]]


def optical_points(points_mm, labels, required, valid, rotation, origin_mm):
    """Canonical meters, with absent or ambiguous markers explicitly unobserved."""
    rotation = proper_rotation(rotation)
    xyz = (np.asarray(points_mm) - origin_mm) @ rotation.T / 1000
    out = np.full((len(xyz), len(required), 3), np.nan)
    mask = np.zeros(out.shape[:2], bool)
    for j, name in enumerate(required):
        if labels.count(name) == 1:
            k = labels.index(name)
            mask[:, j] = valid[:, k] & np.isfinite(xyz[:, k]).all(axis=1)
            out[mask[:, j], j] = xyz[mask[:, j], k]
    return out, mask


def proper_rotation(matrix):
    r = np.asarray(matrix, dtype=float)
    if (
        r.shape != (3, 3)
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-10, rtol=0)
        or not np.isclose(np.linalg.det(r), 1)
    ):
        raise ValueError("expected right-handed orthonormal coordinate basis")
    return r


def ground_wrench(force_n, moment_at_sensor, moment_unit, rotation, origin_ground_m):
    """Map an already decoded sensor wrench to the canonical ground origin."""
    factor = {"Nm": 1.0, "Nmm": 0.001}[moment_unit]
    r = proper_rotation(rotation)
    f = np.asarray(force_n) @ r.T
    m = np.asarray(moment_at_sensor) @ r.T * factor + np.cross(origin_ground_m, f)
    return np.concatenate([f, m], axis=-1)


def attributable_floor_stance(contacts):
    """Per-frame contact declarations are (sensor kind, unique foot, plate ID)."""
    if not contacts:
        return False
    feet = set()
    plates = set()
    for kind, foot, plate in contacts:
        if (
            kind != "floor"
            or foot not in ("left", "right")
            or plate is None
            or foot in feet
            or plate in plates
        ):
            return False
        feet.add(foot)
        plates.add(plate)
    return True


def bind_calibration(actor_id, prereg):
    """Bind only the authorization global using the frozen Phase 2 scope adapter."""
    from motiogen.evalkit.alignment.protocol_d_v2 import access, calibration
    from motiogen.evalkit.alignment.protocol_d_v2_phase2.access import clone

    if not re.fullmatch(r"grouvel/P(?:0[1-9]|10)|laas/(?:kv|mu|pu|sv)", actor_id):
        raise PermissionError("unregistered external actor")
    rows = [
        r
        for r in prereg["roster"]
        if r["actor"] == actor_id and r["role"] == "calibration"
    ]
    calibration_ids = {r["id"] for r in rows}
    if len(rows) != 2 or len(calibration_ids) != 2:
        raise PermissionError("missing or duplicate calibration rows")

    def require_actor(value, *, phase):
        if value != actor_id or phase != "dev":
            raise PermissionError("external roster mismatch")
        return value.replace("/", "__")

    validate = clone(access.validate_calibration, require_actor=require_actor)
    implementation = clone(calibration.calibrate, validate_calibration=validate)

    def run(source, records, output, protocol_ref):
        if source.access.actor_id != actor_id or set(calibration_ids) != {
            r["motion_id"] for r in records
        }:
            raise PermissionError("external calibration split mismatch")
        return implementation(source, records, output, protocol_ref)

    return run


WORLD = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
AXIAL = {
    "grouvel": {
        "asis": ("LASI", "RASI"),
        "psis": ("LPSI", "RPSI"),
        "chest": ("C7", "CLAV", "T10", "STRN"),
        "head": ("LFHD", "RFHD", "LBHD", "RBHD"),
    },
    "laas": {
        "asis": ("LASIS", "RASIS"),
        "psis": ("LPSIS", "RPSIS"),
        "chest": ("C7", "SUP", "T10", "STR"),
        "head": ("LTEMP", "RTEMP", "SEL"),
    },
}


def canonical_observations(study, points_mm, labels, valid, time, hip_local):
    """External tracking proxies. hip_local is fixed using the two calibration records."""
    from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES
    from motiogen.evalkit.alignment.pig_tracking import frame, frame_yx, unit

    labels = [s.split(":")[-1].upper() for s in labels]
    names = sorted(set(labels))
    points, _ = optical_points(points_mm, labels, names, valid, WORLD, np.zeros(3))
    points_by_name = dict(zip(names, points.transpose(1, 0, 2)))
    unknown = np.full((len(time), 3), np.nan)

    def marker(name):
        return points_by_name.get(name, unknown)

    axial = AXIAL[study]
    left, right = map(marker, axial["asis"])
    anterior = (left + right) / 2
    posterior = sum(map(marker, axial["psis"])) / 2
    right_axis = unit(right - left)
    forward = anterior - posterior
    forward = unit(forward - (forward * right_axis).sum(-1, keepdims=True) * right_axis)
    pelvic = np.stack([forward, np.cross(right_axis, forward), right_axis], -1)
    c7, clav, t10, strn = map(marker, axial["chest"])
    trunk = frame_yx(c7 + clav - t10 - strn, clav + strn - c7 - t10)
    head = list(map(marker, axial["head"]))
    if study == "grouvel":
        hl, hr, bl, br = head
        lateral = hr + br - hl - bl
        facing = hl + hr - bl - br
    else:
        hl, hr, nose = head
        lateral = hr - hl
        facing = nose - (hl + hr) / 2
    rotations = dict(
        Pelvis=pelvic, Thorax=trunk, Head=frame(np.cross(lateral, facing), lateral)
    )
    positions = dict(Pelvis=anterior, Thorax=clav, Head=sum(head) / len(head))
    for side in "LR":

        def limb(suffix):
            return marker(side + suffix)

        if study == "grouvel":
            shoulder, elbow, knee, ankle = map(limb, ("SHO", "ELB", "KNE", "ANK"))
            wrist = (limb("WRA") + limb("WRB")) / 2
            for body, prefix in (("Thigh", "T"), ("Shank", "S")):
                a, b, c = [limb(prefix + n) for n in "123"]
                rotations[side + body] = frame_yx(b - a, c - a)
            heel, toe, lateral_foot = map(limb, ("HEE", "TOE", "FMH"))
            # FMH is first metatarsal. The foot transverse axis points to the right.
            transverse = (toe - lateral_foot) * (1 if side == "R" else -1)
        else:
            shoulder = limb("A")
            elbow = (limb("LHE") + limb("MHE")) / 2
            knee = (limb("LFE") + limb("MFE")) / 2
            ankle = (limb("LM") + limb("SPH")) / 2
            wrist = (limb("RS") + limb("US")) / 2
            for body, up, axis in (
                ("UpperArm", shoulder - elbow, limb("LHE") - limb("MHE")),
                ("Forearm", elbow - wrist, limb("RS") - limb("US")),
                ("Thigh", limb("GT") - knee, limb("LFE") - limb("MFE")),
                ("Shank", knee - ankle, limb("LM") - limb("SPH")),
            ):
                rotations[side + body] = frame(up, axis * (1 if side == "R" else -1))
            heel, toe, lateral_foot = map(limb, ("CAL", "TT2", "MFH5"))
            transverse = (lateral_foot - limb("MFH1")) * (1 if side == "R" else -1)
        x = unit(toe - heel)
        z = unit(transverse - (transverse * x).sum(-1, keepdims=True) * x)
        rotations[side + "Foot"] = np.stack([x, np.cross(z, x), z], -1)
        hip = anterior + np.einsum("nij,j->ni", pelvic, hip_local[side])
        for part, origin in zip(
            ("UpperArm", "Forearm", "Hand", "Thigh", "Shank", "Foot"),
            (shoulder, elbow, wrist, hip, knee, ankle),
        ):
            positions[side + part] = origin
    frames = np.broadcast_to(np.eye(4), (len(time), len(CANONICAL_BODIES), 4, 4)).copy()
    rv = np.zeros(frames.shape[:2], bool)
    for j, name in enumerate(CANONICAL_BODIES):
        frames[:, j, :3, 3] = positions[name]
        if name in rotations:
            r = rotations[name]
            rv[:, j] = np.isfinite(r).all(axis=(1, 2))
            frames[rv[:, j], j, :3, :3] = r[rv[:, j]]
    return dict(
        time=np.asarray(time),
        frames=frames,
        position_valid=np.isfinite(frames[:, :, :3, 3]).all(2),
        rotation_valid=rv,
    )


def optical_record(c3d, study, hip_local):
    """Convert an already decoded ezc3d file. Caller gates payload access in Phase 1."""
    point = c3d["parameters"]["POINT"]
    if list(point["UNITS"]["value"]) != ["mm"]:
        raise ValueError("unregistered length unit")
    order = sorted(
        (k for k in point if re.fullmatch(r"LABELS\d*", k)),
        key=lambda k: int(k[6:] or 1),
    )
    labels = [label for k in order for label in point[k]["value"]]
    xyz = np.asarray(c3d["data"]["points"])[:3].transpose(2, 1, 0)
    residual = np.asarray(c3d["data"]["meta_points"]["residuals"])[0].T
    if xyz.shape[:2] != residual.shape or len(labels) != xyz.shape[1]:
        raise ValueError("point labels/residuals disagree")
    hdr = c3d["header"]["points"]
    t = (np.arange(len(xyz)) + hdr["first_frame"]) / hdr["frame_rate"]
    return canonical_observations(study, xyz, labels, residual >= 0, t, hip_local)


def calibration_hips(study, calibration, leg_length_m=None):
    """Equal-motion surface proxy convention using the frozen Davis hip offsets.

    Each input is one registered calibration marker dictionary in meters, with
    invalid samples already NaN. Stature and provider-calculated centers are unused.
    """
    from motiogen.evalkit.alignment.pig_tracking import hip_offsets

    if len(calibration) != 2:
        raise ValueError("exactly two calibration motions")
    widths, lengths = [], []
    for markers in calibration:
        left, right = AXIAL[study]["asis"]
        widths.append(
            np.nanmean(np.linalg.norm(markers[left] - markers[right], axis=1))
        )
        if study == "laas":
            edges = []
            for side in "LR":
                knee = (markers[side + "LFE"] + markers[side + "MFE"]) / 2
                ankle = (markers[side + "LM"] + markers[side + "SPH"]) / 2
                edges.append(
                    np.linalg.norm(markers[side + "GT"] - knee, axis=1)
                    + np.linalg.norm(knee - ankle, axis=1)
                )
            lengths.append(np.nanmean(edges))
    length = np.mean(lengths) if study == "laas" else leg_length_m
    if (
        length is None
        or not np.isfinite([*widths, length]).all()
        or min(*widths, length) <= 0
    ):
        raise ValueError("unavailable calibration ruler")
    return hip_offsets(length, np.mean(widths), 0.007 if study == "grouvel" else 0.0)


def type2_plate_to_lab(corners):
    """Return the plate basis in lab coordinates from ordered C3D corners."""
    c0, c1, c2, c3 = np.asarray(corners, dtype=float)
    px = (c0 - c1) + (c3 - c2)
    py = (c0 - c3) + (c1 - c2)
    nx, ny = np.linalg.norm(px), np.linalg.norm(py)
    if not np.isfinite([nx, ny]).all() or min(nx, ny) == 0:
        raise ValueError("degenerate Type-2 plate corners")
    px, py = px / nx, py / ny
    return proper_rotation(np.column_stack((px, py, np.cross(px, py))))


def grouvel_reaction(analogs, profile):
    """Rotate ezc3d-scaled Type-2 plate components (N and Nmm) into world axes.

    Return three ground-on-subject wrenches about the canonical world origin.
    Type-2 moments refer to the sensor origin. The registered Grouvel sources
    have zero FORCE_PLATFORM:ORIGIN relative to the plate surface center.
    """
    plates = profile["FORCE_PLATFORM"]
    if plates["TYPE"]["values"] != [2, 2, 2] or any(plates["ORIGIN"]["values"]):
        raise ValueError("unregistered Grouvel plate origin/type")
    corners = np.asarray(plates["CORNERS"]["values"]).reshape(3, 4, 3)
    indices = np.asarray(plates["CHANNEL"]["values"]).reshape(3, 6) - 1
    if indices.min() < 0 or len(np.unique(indices)) != 18:
        raise ValueError("ambiguous force channel registration")
    block = profile["ANALOG"]
    labels, units = (
        np.asarray(block[k]["values"])[indices] for k in ("LABELS", "UNITS")
    )
    out = []
    for i, ix in enumerate(indices):
        if (
            labels[i].tolist()
            != [f"{axis}{i + 1}" for axis in ("Fx", "Fy", "Fz", "Mx", "My", "Mz")]
            or units[i].tolist() != ["N"] * 3 + ["Nmm"] * 3
        ):
            raise ValueError("unexpected plate channel names/units")
        components = np.asarray(analogs)[:, ix]
        out.append(
            ground_wrench(
                components[:, :3],
                components[:, 3:],
                "Nmm",
                WORLD @ type2_plate_to_lab(corners[i]),
                WORLD @ corners[i].mean(axis=0) / 1000,
            )
        )
    return np.stack(out, axis=1)
