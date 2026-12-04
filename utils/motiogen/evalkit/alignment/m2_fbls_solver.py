"""Standalone M2 lumbar solver on Raabe & Chaudhari (2016) 324-muscle FBLSmodel.osim."""
from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import opensim as osim
osim.Logger.setLevelString("error")
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt

from .m2_m3_access import (
    DISK,
    FBLS_MODEL_PATH,
    OUT_M2,
    require_m2_dev_subject,
    require_m2_dev_trial,
    require_m2_dev_window,
    sha256_file,
)

GRAVITY_G = 9.80665
NIOSH_COMPRESSION_LIMIT_N = 3400.0

PELVIS_6 = (
    "pelvis_tilt",
    "pelvis_list",
    "pelvis_rotation",
    "pelvis_tx",
    "pelvis_ty",
    "pelvis_tz",
)
LUMBAR_3 = ("flex_extension", "lat_bending", "axial_rotation")
LOWER_10 = tuple(
    f"{c}_{s}"
    for c in ("hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle")
    for s in ("r", "l")
)
ARM_10 = tuple(
    f"{c}_{s}"
    for c in ("arm_flex", "arm_add", "arm_rot", "elbow_flex", "pro_sup")
    for s in ("r", "l")
)
FREE_29 = PELVIS_6 + LOWER_10 + LUMBAR_3 + ARM_10

LUMBAR_JOINTS = {
    "L5_S1": ("L5_S1_IVDjnt", "lumbar5"),
    "L4_L5": ("L4_L5_IVDjnt", "lumbar4"),
    "L3_L4": ("L3_L4_IVDjnt", "lumbar3"),
    "L2_L3": ("L2_L3_IVD_jnt", "lumbar2"),
    "L1_L2": ("L1_L2_IVD_jnt", "lumbar1"),
}

# Exact vertebral inferior-to-superior tangents in child body frame from FBLSmodel.osim geometry
LUMBAR_TANGENTS = {
    "L5_S1": np.array([0.32006596599210785, 0.9473952593366397, 0.0], dtype=float),
    "L4_L5": np.array([-0.028973338686962988, 0.9995801847002223, 0.0], dtype=float),
    "L3_L4": np.array([-0.22266139600977855, 0.9748958419887618, 0.0], dtype=float),
    "L2_L3": np.array([-0.2882596809287388, 0.9575522734299479, 0.0], dtype=float),
    "L1_L2": np.array([-0.2882596809287388, 0.9575522734299479, 0.0], dtype=float),
}

TRUNK_GROUPS = {
    "erector_spinae": ("IL_", "LTpT_", "LTpL_"),
    "multifidus": ("MF_",),
    "quadratus_lumborum": ("QL_",),
    "psoas": ("Ps_",),
    "abdominals": ("rect_abd", "EO", "IO"),
    "latissimus": ("LD_",),
}

HIP_FLEXOR_COUPLING_GROUPS = {
    "psoas_22": ("Ps_",),
    "iliacus_2": ("iliacus_",),
    "rect_fem_2": ("rect_fem_",),
}

FBLS_SEGMENTS = {
    "pelvis": ["pelvis", "sacrum"],
    "femur": ["femur_r", "femur_l", "patella_r", "patella_l"],
    "tibia": ["tibia_r", "tibia_l"],
    "foot": ["talus_r", "talus_l", "calcn_r", "calcn_l", "toes_r", "toes_l"],
    "torso": ["lumbar5", "lumbar4", "lumbar3", "lumbar2", "lumbar1", "torso", "Abdomen", "LB_wrap"],
    "humerus": ["humerus_r", "humerus_l"],
    "forearm": ["ulna_r", "ulna_l", "radius_r", "radius_l", "hand_r", "hand_l"],
}

LOAD_KEY_MAP_V2 = {
    "J": "minimum_joint_moment_temporal_0.0001_lp10",
    "L": "legacy_0_lp10",
}

_SO_FAIL_RE = re.compile(
    r"StaticOptimization\.record:\s*WARN\s*-\s*The optimizer could not find a solution at time\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
)

_HAN_REG_CACHE: dict[str, Any] | None = None
_HAN_SP_CACHE: dict[str, Any] | None = None


def _remove_tree_abs(root: Path) -> None:
    r = Path(root).resolve()
    if not r.exists():
        return
    for child in sorted(r.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if child.is_symlink() or child.is_file():
            child.unlink()
        elif child.is_dir():
            child.rmdir()
    r.rmdir()


def load_han_registration() -> dict[str, Any]:
    global _HAN_REG_CACHE
    if _HAN_REG_CACHE is None:
        reg_path = DISK / "outputs/20261129_s8_core1_han_force_audit_and_closure/registration.json"
        _HAN_REG_CACHE = json.loads(reg_path.read_text(encoding="utf-8"))
    return _HAN_REG_CACHE


def load_han_stress_panel() -> dict[str, Any]:
    global _HAN_SP_CACHE
    if _HAN_SP_CACHE is None:
        sp_path = DISK / "outputs/20261129_s8_prep_part2_han_k2_stress/stress_panel.json"
        _HAN_SP_CACHE = json.loads(sp_path.read_text(encoding="utf-8"))
    return _HAN_SP_CACHE


def get_han_actor_meta(actor_id: str, subject_authorizer: Any = require_m2_dev_subject) -> dict[str, Any]:
    aid = subject_authorizer(actor_id)
    reg = load_han_registration()
    for a in reg["actors"]:
        if a["actor_id"] == aid:
            if sha256_file(a["model"]["path"]) != a["model"]["sha256"]:
                raise ValueError(f"M_K_actor SHA-256 mismatch for {aid}")
            return a
    raise KeyError(f"Actor {aid} not found in Han registration")


def get_han_full_record(actor_id: str, motion_id: str, subject_authorizer: Any = require_m2_dev_subject) -> dict[str, Any]:
    aid = subject_authorizer(actor_id)
    reg = load_han_registration()
    for r in reg["records"]:
        if r["actor_id"] == aid and r["motion_id"] == motion_id:
            if sha256_file(r["states"]["path"]) != r["states"]["sha256"]:
                raise ValueError(f"States SHA-256 mismatch for {aid}/{motion_id}")
            return r
    raise KeyError(f"Record {aid}/{motion_id} not found in Han registration")


def write_storage_file(
    path: Path,
    times: np.ndarray,
    col_names: Sequence[str],
    values: np.ndarray,
    in_degrees: bool = False,
    title: str = "M2_FBLS",
) -> None:
    vals = np.asarray(values, dtype=float)
    t = np.asarray(times, dtype=float)
    if vals.shape != (len(t), len(col_names)) or not np.isfinite(vals).all() or not np.isfinite(t).all():
        raise ValueError(f"Non-finite or mismatched storage array for {path}: {vals.shape}")
    with path.open("w", encoding="utf-8") as f:
        f.write(
            f"{title}\nversion=1\nnRows={len(t)}\nnColumns={len(col_names) + 1}\n"
            f"inDegrees={'yes' if in_degrees else 'no'}\nendheader\n"
            f"time\t" + "\t".join(col_names) + "\n"
        )
        np.savetxt(f, np.c_[t, vals], fmt="%.16g", delimiter="\t")


def read_storage_file(path: Path) -> tuple[np.ndarray, list[str], np.ndarray]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    end = next(i for i, l in enumerate(lines) if l.strip().lower() == "endheader")
    cols = lines[end + 1].split()
    data = np.loadtxt(lines[end + 2 :], ndmin=2)
    if data.shape[1] != len(cols):
        raise ValueError(f"Storage column width mismatch in {path}: {data.shape[1]} != {len(cols)}")
    return data[:, 0], cols[1:], data[:, 1:]


def parse_so_failed_times(log_text: str, t_grid: np.ndarray, tol: float = 2e-3) -> dict[str, Any]:
    raw_times = [float(m.group(1)) for m in _SO_FAIL_RE.finditer(log_text)]
    matched_indices: set[int] = set()
    for ts in raw_times:
        if len(t_grid) == 0:
            continue
        idx = int(np.argmin(np.abs(t_grid - ts)))
        if abs(float(t_grid[idx]) - ts) <= tol:
            matched_indices.add(idx)
    n_grid = int(len(t_grid))
    fail_mask = np.zeros(n_grid, dtype=bool)
    for idx in matched_indices:
        fail_mask[idx] = True
    return {
        "raw_warning_count": len(raw_times),
        "failed_step_count": len(matched_indices),
        "total_steps": n_grid,
        "failure_fraction": float(len(matched_indices) / max(1, n_grid)),
        "failed_mask": fail_mask,
    }


def boundary_hold_fill_250hz(wrench_250: np.ndarray, eligible_250: np.ndarray) -> np.ndarray:
    """Fill non-eligible frames of (T, 2, 6) wrench by nearest-neighbor hold; all-zero if no eligible frame exists."""
    w = np.array(wrench_250, dtype=float, copy=True)
    elig = np.asarray(eligible_250, dtype=bool)
    valid_rows = elig & np.isfinite(w).all(axis=(1, 2))
    if not np.any(valid_rows):
        return np.zeros_like(w)
    valid_idx = np.flatnonzero(valid_rows)
    invalid_idx = np.flatnonzero(~valid_rows)
    if len(invalid_idx) > 0:
        pos = np.searchsorted(valid_idx, invalid_idx)
        left = np.clip(pos - 1, 0, len(valid_idx) - 1)
        right = np.clip(pos, 0, len(valid_idx) - 1)
        choose_right = np.abs(valid_idx[right] - invalid_idx) < np.abs(invalid_idx - valid_idx[left])
        nearest = np.where(choose_right, valid_idx[right], valid_idx[left])
        w[invalid_idx] = w[nearest]
    return w


def write_external_loads_250hz_no_filter(
    work_dir: Path,
    time_250: np.ndarray,
    wrench_250_filled: np.ndarray,
) -> Path:
    """Write 250 Hz world-origin foot wrenches (0=calcn_l, 1=calcn_r) with lowpass_cutoff=-1."""
    col_names: list[str] = []
    arrays: list[np.ndarray] = []
    loads = osim.ExternalLoads()
    forces_sto = work_dir / "forces_250hz.sto"
    loads.setDataFileName(str(forces_sto))

    for side_idx, side in enumerate(("l", "r")):
        col_names += [f"{side}_{kind}{ax}" for kind in ("F", "p", "M") for ax in "xyz"]
        arrays += [
            wrench_250_filled[:, side_idx, :3],
            np.zeros((len(time_250), 3), dtype=float),
            wrench_250_filled[:, side_idx, 3:],
        ]
        ef = osim.ExternalForce()
        ef.setName(f"foot_{side}")
        ef.set_applied_to_body(f"calcn_{side}")
        ef.set_force_expressed_in_body("ground")
        ef.set_point_expressed_in_body("ground")
        ef.set_force_identifier(f"{side}_F")
        ef.set_point_identifier(f"{side}_p")
        ef.set_torque_identifier(f"{side}_M")
        loads.cloneAndAppend(ef)

    write_storage_file(forces_sto, time_250, col_names, np.concatenate(arrays, axis=1), in_degrees=False)
    grf_xml = work_dir / "grf.xml"
    loads.printToXML(str(grf_xml))
    return grf_xml


def _child_origin(model: osim.Model, state: osim.State, joint_name: str) -> np.ndarray:
    p = model.getJointSet().get(joint_name).getChildFrame().getTransformInGround(state).p()
    return np.array([p.get(0), p.get(1), p.get(2)], dtype=float)


def _body_origin(model: osim.Model, state: osim.State, body_name: str) -> np.ndarray:
    p = model.getBodySet().get(body_name).getTransformInGround(state).p()
    return np.array([p.get(0), p.get(1), p.get(2)], dtype=float)


def _neutral_segment_lengths(model: osim.Model, knee_joint_prefix: str) -> dict[str, float]:
    state = model.initSystem()
    cs = model.updCoordinateSet()
    for i in range(cs.getSize()):
        c = cs.get(i)
        if not c.isConstrained(state) and not c.getDefaultLocked():
            c.setValue(state, 0.0, False)
    model.assemble(state)
    model.realizePosition(state)
    c = lambda j: _child_origin(model, state, j)
    n = lambda a, b: float(np.linalg.norm(c(a) - c(b)))
    return {
        "pelvis": n("hip_r", "hip_l"),
        "femur": 0.5 * (n("hip_r", f"{knee_joint_prefix}_r") + n("hip_l", f"{knee_joint_prefix}_l")),
        "tibia": 0.5 * (n(f"{knee_joint_prefix}_r", "ankle_r") + n(f"{knee_joint_prefix}_l", "ankle_l")),
        "foot": 0.5 * (n("ankle_r", "mtp_r") + n("ankle_l", "mtp_l")),
        "torso": float(np.linalg.norm(0.5 * (c("acromial_r") + c("acromial_l")) - 0.5 * (c("hip_r") + c("hip_l")))),
        "humerus": 0.5 * (n("acromial_r", "elbow_r") + n("acromial_l", "elbow_l")),
        "forearm": 0.5 * (n("elbow_r", "radius_hand_r") + n("elbow_l", "radius_hand_l")),
    }


# Homologous virtual marker specifications: (marker_name, body_name, weight)
VIRTUAL_MARKER_WEIGHTS: dict[str, float] = {
    "pelvis_o": 2.5,
    "pelvis_fwd": 1.5,
    "hip_r": 2.5,
    "hip_l": 2.5,
    "torso_mid": 2.0,
    "torso_fwd": 1.5,
    "acromial_r": 2.0,
    "acromial_l": 2.0,
    "knee_r": 2.5,
    "knee_l": 2.5,
    "femur_lat_r": 0.6,
    "femur_lat_l": 0.6,
    "ankle_r": 2.5,
    "ankle_l": 2.5,
    "calcn_r": 3.0,
    "calcn_l": 3.0,
    "toe_r": 2.0,
    "toe_l": 2.0,
    "elbow_r": 1.2,
    "elbow_l": 1.2,
    "humerus_lat_r": 0.4,
    "humerus_lat_l": 0.4,
    "wrist_r": 1.2,
    "wrist_l": 1.2,
}


def _compute_neutral_marker_locals(model: osim.Model, knee_joint_prefix: str) -> dict[str, tuple[str, np.ndarray]]:
    """Compute body-local station coordinates for all 24 virtual markers at exact q=0 neutral pose."""
    state = model.initSystem()
    cs = model.updCoordinateSet()
    for i in range(cs.getSize()):
        c = cs.get(i)
        if not c.isConstrained(state) and not c.getDefaultLocked():
            c.setValue(state, 0.0, False)
    model.assemble(state)
    model.realizePosition(state)

    def g2b(pt_g: np.ndarray, bname: str) -> np.ndarray:
        loc = model.getGround().findStationLocationInAnotherFrame(
            state, osim.Vec3(float(pt_g[0]), float(pt_g[1]), float(pt_g[2])), model.getBodySet().get(bname)
        )
        return np.array([loc.get(0), loc.get(1), loc.get(2)], dtype=float)

    pelv_o = _body_origin(model, state, "pelvis")
    acr_mid = 0.5 * (_child_origin(model, state, "acromial_r") + _child_origin(model, state, "acromial_l"))

    stations: dict[str, tuple[str, np.ndarray]] = {
        "pelvis_o": ("pelvis", g2b(pelv_o, "pelvis")),
        "pelvis_fwd": ("pelvis", g2b(pelv_o + np.array([0.15, 0.0, 0.0]), "pelvis")),
        "torso_mid": ("torso", g2b(acr_mid, "torso")),
        "torso_fwd": ("torso", g2b(acr_mid + np.array([0.15, 0.0, 0.0]), "torso")),
    }
    for s, sign_z in (("r", 1.0), ("l", -1.0)):
        hip_g = _child_origin(model, state, f"hip_{s}")
        knee_g = _child_origin(model, state, f"{knee_joint_prefix}_{s}")
        ank_g = _child_origin(model, state, f"ankle_{s}")
        cal_g = _body_origin(model, state, f"calcn_{s}")
        toe_g = _child_origin(model, state, f"mtp_{s}")
        acr_g = _child_origin(model, state, f"acromial_{s}")
        elb_g = _child_origin(model, state, f"elbow_{s}")
        wri_g = _child_origin(model, state, f"radius_hand_{s}")

        stations[f"hip_{s}"] = (f"femur_{s}", g2b(hip_g, f"femur_{s}"))
        stations[f"knee_{s}"] = (f"tibia_{s}", g2b(knee_g, f"tibia_{s}"))
        stations[f"femur_lat_{s}"] = (f"femur_{s}", g2b(knee_g + np.array([0.0, 0.0, 0.10 * sign_z]), f"femur_{s}"))
        stations[f"ankle_{s}"] = (f"talus_{s}", g2b(ank_g, f"talus_{s}"))
        stations[f"calcn_{s}"] = (f"calcn_{s}", g2b(cal_g, f"calcn_{s}"))
        stations[f"toe_{s}"] = (f"toes_{s}", g2b(toe_g, f"toes_{s}"))
        # acromial is fixed on torso parent frame, attach to humerus child origin so shoulder joint center aligns
        stations[f"acromial_{s}"] = (f"humerus_{s}", g2b(acr_g, f"humerus_{s}"))
        stations[f"elbow_{s}"] = (f"ulna_{s}", g2b(elb_g, f"ulna_{s}"))
        stations[f"humerus_lat_{s}"] = (
            f"humerus_{s}",
            g2b(elb_g + np.array([0.0, 0.0, 0.08 * sign_z]), f"humerus_{s}"),
        )
        stations[f"wrist_{s}"] = (f"hand_{s}", g2b(wri_g, f"hand_{s}"))

    return stations


def ensure_actor_scaled_fbls(
    actor_id: str,
    cache_root: Path | None = None,
    subject_authorizer: Any = require_m2_dev_subject,
) -> dict[str, Any]:
    """Scale FBLSmodel.osim once per Han actor using neutral M_K_actor segment lengths & laboratory mass."""
    actor_meta = get_han_actor_meta(actor_id, subject_authorizer=subject_authorizer)
    aid = actor_meta["actor_id"]
    mass_kg = float(actor_meta["mass_kg"])
    actor_dir = (cache_root or (OUT_M2 / "actor_models")) / aid.replace("/", "__")
    scaled_osim = actor_dir / "scaled_fbls.osim"
    receipt_json = actor_dir / "scaling_receipt.json"

    if scaled_osim.exists() and receipt_json.exists():
        return json.loads(receipt_json.read_text(encoding="utf-8"))

    actor_dir.mkdir(parents=True, exist_ok=True)
    m_raj = osim.Model(str(actor_meta["model"]["path"]))
    target_len = _neutral_segment_lengths(m_raj, knee_joint_prefix="walker_knee")

    m_fbls = osim.Model(str(FBLS_MODEL_PATH))
    base_len = _neutral_segment_lengths(m_fbls, knee_joint_prefix="knee")
    factors = {k: float(target_len[k] / base_len[k]) for k in target_len}

    state = m_fbls.initSystem()
    scales = osim.ScaleSet()
    for seg_name, bodies in FBLS_SEGMENTS.items():
        fac = factors[seg_name]
        for bname in bodies:
            s = osim.Scale()
            s.setSegmentName(bname)
            s.setScaleFactors(osim.Vec3(fac, fac, fac))
            s.setApply(True)
            scales.cloneAndAppend(s)
    m_fbls.scale(state, scales, True, mass_kg)

    for cname in PELVIS_6:
        c = m_fbls.updCoordinateSet().get(cname)
        c.setRangeMin(-1000.0)
        c.setRangeMax(1000.0)
        c.setDefaultClamped(False)

    fbls_stations = _compute_neutral_marker_locals(m_fbls, knee_joint_prefix="knee")
    for mname in VIRTUAL_MARKER_WEIGHTS:
        bname, loc = fbls_stations[mname]
        m_fbls.addMarker(
            osim.Marker(
                mname,
                m_fbls.getBodySet().get(bname),
                osim.Vec3(float(loc[0]), float(loc[1]), float(loc[2])),
            )
        )
    m_fbls.finalizeConnections()
    m_fbls.printToXML(str(scaled_osim))

    raj_stations = _compute_neutral_marker_locals(m_raj, knee_joint_prefix="walker_knee")
    receipt = {
        "actor_id": aid,
        "mass_kg": mass_kg,
        "height_m": float(actor_meta["height_m"]),
        "m_k_actor_osim": actor_meta["model"],
        "scaled_fbls_osim": str(scaled_osim),
        "scaled_fbls_sha256": sha256_file(scaled_osim),
        "segment_factors": factors,
        "target_lengths_m": target_len,
        "base_lengths_m": base_len,
        "raj_marker_locals": {k: [v[0], v[1].tolist()] for k, v in raj_stations.items()},
    }
    receipt_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def synthesize_rajagopal_virtual_markers(
    m_k_actor_path: Path,
    raj_marker_locals: dict[str, Any],
    coord_names: Sequence[str],
    q_traj: np.ndarray,
) -> np.ndarray:
    """Evaluate 24 virtual marker positions (N, 24, 3) in OpenSim ground from Rajagopal q trajectory."""
    m = osim.Model(str(m_k_actor_path))
    state = m.initSystem()
    cs = m.updCoordinateSet()
    bs = m.getBodySet()
    c_objs = [cs.get(str(cn)) if cs.contains(str(cn)) else None for cn in coord_names]
    marker_order = list(VIRTUAL_MARKER_WEIGHTS.keys())
    body_objs = [bs.get(str(raj_marker_locals[mn][0])) for mn in marker_order]
    loc_vecs = [osim.Vec3(*[float(x) for x in raj_marker_locals[mn][1]]) for mn in marker_order]

    n_frames = len(q_traj)
    pts = np.empty((n_frames, len(marker_order), 3), dtype=float)
    for ti in range(n_frames):
        row = q_traj[ti]
        for ci, cobj in enumerate(c_objs):
            if cobj is not None and not cobj.isConstrained(state) and not cobj.getDefaultLocked():
                cobj.setValue(state, float(row[ci]), False)
        m.realizePosition(state)
        for mi, (bobj, lvec) in enumerate(zip(body_objs, loc_vecs)):
            pg = bobj.findStationLocationInGround(state, lvec)
            pts[ti, mi, 0] = pg.get(0)
            pts[ti, mi, 1] = pg.get(1)
            pts[ti, mi, 2] = pg.get(2)
    return pts


def write_trc_from_virtual_markers(times: np.ndarray, pts: np.ndarray, trc_path: Path) -> None:
    labels = list(VIRTUAL_MARKER_WEIGHTS.keys())
    fps = float(1.0 / np.median(np.diff(times))) if len(times) > 1 else 50.0
    table = osim.TimeSeriesTableVec3()
    table.setColumnLabels(labels)
    for ti in range(len(times)):
        row = osim.RowVectorVec3(len(labels))
        for mi in range(len(labels)):
            row[mi] = osim.Vec3(float(pts[ti, mi, 0]), float(pts[ti, mi, 1]), float(pts[ti, mi, 2]))
        table.appendRow(float(times[ti]), row)
    table.addTableMetaDataString("DataRate", f"{fps:.6g}")
    table.addTableMetaDataString("Units", "m")
    osim.TRCFileAdapter.write(table, str(trc_path))


def solve_or_load_fbls_ik(
    actor_receipt: dict[str, Any],
    time_250: np.ndarray,
    coord_names_raj: Sequence[str],
    q_raj_250: np.ndarray,
    ik_cache_dir: Path,
    ik_step_250: int = 5,
) -> dict[str, Any]:
    """Solve (or load cached) 50 Hz FBLS InverseKinematics from 250 Hz Rajagopal q trajectory."""
    ik_npz = ik_cache_dir / "fbls_ik_50hz.npz"
    ik_meta_json = ik_cache_dir / "fbls_ik_meta.json"
    if ik_npz.exists() and ik_meta_json.exists():
        meta = json.loads(ik_meta_json.read_text(encoding="utf-8"))
        with np.load(ik_npz, allow_pickle=False) as z:
            return {
                "meta": meta,
                "time_ik": z["time_ik"].astype(float),
                "q_ik_rad": z["q_ik_rad"].astype(float),
                "coord_order": [str(x) for x in z["coord_order"]],
            }

    ik_cache_dir.mkdir(parents=True, exist_ok=True)
    work_dir = ik_cache_dir / "_ik_work"
    _remove_tree_abs(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Subsample 250 Hz -> 50 Hz (every 5th sample) ensuring exact t_250[0::5]
    idx_50 = np.arange(0, len(time_250), ik_step_250, dtype=int)
    if idx_50[-1] != len(time_250) - 1 and (len(time_250) - 1 - idx_50[-1]) >= ik_step_250:
        idx_50 = np.append(idx_50, len(time_250) - 1)
    t_50 = time_250[idx_50]
    q_50 = q_raj_250[idx_50]

    pts_50 = synthesize_rajagopal_virtual_markers(
        Path(actor_receipt["m_k_actor_osim"]["path"]),
        actor_receipt["raj_marker_locals"],
        coord_names_raj,
        q_50,
    )
    trc_path = work_dir / "virtual_markers_50hz.trc"
    write_trc_from_virtual_markers(t_50, pts_50, trc_path)

    osim.Logger.removeFileSink()
    osim.Logger.setLevelString("error")

    scaled_fbls_path = Path(actor_receipt["scaled_fbls_osim"])
    m_fbls = osim.Model(str(scaled_fbls_path))
    m_fbls.initSystem()
    ik_mot = work_dir / "ik_50hz.mot"

    ik_tool = osim.InverseKinematicsTool()
    ik_tool.setName("fbls_ik")
    ik_tool.setModel(m_fbls)
    ik_tool.setMarkerDataFileName(str(trc_path))
    ik_tool.setStartTime(float(t_50[0]))
    ik_tool.setEndTime(float(t_50[-1]))
    ik_tool.setOutputMotionFileName(str(ik_mot))
    ik_tool.set_report_errors(True)
    ik_tool.setResultsDir(str(work_dir))
    tasks = ik_tool.getIKTaskSet()
    for mname, w in VIRTUAL_MARKER_WEIGHTS.items():
        tk = osim.IKMarkerTask()
        tk.setName(mname)
        tk.setWeight(float(w))
        tk.setApply(True)
        tasks.cloneAndAppend(tk)
    if not ik_tool.run():
        raise RuntimeError(f"FBLS IK failed in {ik_cache_dir}")

    t_ik, labels_ik, data_ik = read_storage_file(ik_mot)
    # InverseKinematicsTool writes rotational coordinates in DEGREES (`inDegrees=yes`)! Convert rotational coords to radians.
    m_check = osim.Model(str(scaled_fbls_path))
    s_check = m_check.initSystem()
    cs = m_check.getCoordinateSet()
    coord_order = [cs.get(i).getName() for i in range(cs.getSize())]
    q_ik_rad = np.zeros((len(t_ik), len(coord_order)), dtype=float)
    for col_i, cname in enumerate(coord_order):
        if cname in labels_ik:
            src_i = labels_ik.index(cname)
            c = cs.get(cname)
            q_ik_rad[:, col_i] = np.deg2rad(data_ik[:, src_i]) if c.getMotionType() == 1 else data_ik[:, src_i]

    # Read IK marker errors + verify calcn_l/r tracking error directly
    err_sto = next(work_dir.glob("*_ik_marker_errors.sto"))
    _, err_labels, err_data = read_storage_file(err_sto)
    rms_arr = err_data[:, err_labels.index("marker_error_RMS")]
    max_arr = err_data[:, err_labels.index("marker_error_max")]

    # Direct calcn_l / calcn_r position discrepancy check (since external wrenches act on calcn_l/r!)
    marker_order = list(VIRTUAL_MARKER_WEIGHTS.keys())
    calcn_errs = []
    cs_upd = m_check.updCoordinateSet()
    for ti in range(len(t_ik)):
        for ci, cname in enumerate(coord_order):
            c = cs_upd.get(cname)
            if not c.isConstrained(s_check) and not c.getDefaultLocked():
                c.setValue(s_check, float(q_ik_rad[ti, ci]), False)
        m_check.realizePosition(s_check)
        for s in ("l", "r"):
            p_fbls = _body_origin(m_check, s_check, f"calcn_{s}")
            p_raj = pts_50[ti, marker_order.index(f"calcn_{s}")]
            calcn_errs.append(float(np.linalg.norm(p_fbls - p_raj)))

    meta = {
        "actor_id": actor_receipt["actor_id"],
        "ik_fps_hz": float(1.0 / np.median(np.diff(t_ik))),
        "n_frames_ik": int(len(t_ik)),
        "ik_marker_rms_mean_m": float(np.mean(rms_arr)),
        "ik_marker_rms_p95_m": float(np.percentile(rms_arr, 95)),
        "ik_marker_max_m": float(np.max(max_arr)),
        "calcn_pos_err_rms_m": float(np.sqrt(np.mean(np.square(calcn_errs)))),
        "calcn_pos_err_max_m": float(np.max(calcn_errs)),
    }
    np.savez_compressed(
        ik_npz,
        time_ik=t_ik,
        q_ik_rad=q_ik_rad,
        coord_order=np.array(coord_order, dtype="U64"),
    )
    ik_meta_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    _remove_tree_abs(work_dir)
    return {
        "meta": meta,
        "time_ik": t_ik,
        "q_ik_rad": q_ik_rad,
        "coord_order": coord_order,
    }


_FBLS_COUPLER_SPLINE_CACHE: dict[str, dict[str, tuple[float, float, np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]]] = {}


def _get_fbls_coupler_splines(
    scaled_fbls_path: Path,
) -> dict[str, tuple[float, float, np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]]:
    """Evaluate & cache exact analytical Function.calcValue splines & derivatives once per scaled FBLS model (<0.1s)."""
    key = str(scaled_fbls_path)
    if key in _FBLS_COUPLER_SPLINE_CACHE:
        return _FBLS_COUPLER_SPLINE_CACHE[key]

    m = osim.Model(key)
    cs = m.getCoordinateSet()
    con_set = m.getConstraintSet()
    vec1 = osim.Vector(1, 0.0)
    table: dict[str, tuple[float, float, np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]] = {}

    for i in range(con_set.getSize()):
        cc = osim.CoordinateCouplerConstraint.safeDownCast(con_set.get(i))
        if cc is None or cc.getIndependentCoordinateNames().getSize() != 1:
            continue
        ind_name = cc.getIndependentCoordinateNames().get(0)
        dep_name = cc.getDependentCoordinateName()
        ic = cs.get(ind_name)
        lo, hi = float(ic.getRangeMin()), float(ic.getRangeMax())
        if ind_name not in table:
            table[ind_name] = (lo, hi, np.linspace(lo, hi, 161), {})
        _, _, grid, dep_map = table[ind_name]
        fn = cc.getFunction()
        vals = np.empty_like(grid)
        for gi, gval in enumerate(grid):
            vec1.set(0, float(gval))
            vals[gi] = float(fn.calcValue(vec1))
        slopes = np.gradient(vals, grid)
        dep_map[dep_name] = (vals, slopes)

    _FBLS_COUPLER_SPLINE_CACHE[key] = table
    return table


def _project_fbls_couplers(scaled_fbls_path: Path, coord_order: Sequence[str], q_rad: np.ndarray) -> np.ndarray:
    """Re-evaluate all 19 1D CoordinateCouplerConstraints in FBLSmodel after low-pass filtering (<0.5ms)."""
    out = q_rad.copy()
    splines = _get_fbls_coupler_splines(scaled_fbls_path)
    for ind_name, (lo, hi, grid, dep_map) in splines.items():
        if ind_name not in coord_order:
            continue
        ind_idx = coord_order.index(ind_name)
        out[:, ind_idx] = np.clip(out[:, ind_idx], lo, hi)
        q_col = out[:, ind_idx]
        for dep_name, (d_vals, _) in dep_map.items():
            if dep_name in coord_order:
                out[:, coord_order.index(dep_name)] = np.interp(q_col, grid, d_vals)
    return out


def filter_fbls_coordinates(
    scaled_fbls_path: Path,
    time_ik: np.ndarray,
    coord_order: Sequence[str],
    q_ik_rad: np.ndarray,
    cutoff_hz: float = 10.0,
    target_rate_hz: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """4th-order zero-phase Butterworth low-pass on unwrapped independent coordinates + exact coupler projection."""
    fps = float(1.0 / np.median(np.diff(time_ik)))
    q_work = q_ik_rad.copy()
    for rot_c in ("pelvis_tilt", "pelvis_list", "pelvis_rotation"):
        if rot_c in coord_order:
            ri = coord_order.index(rot_c)
            q_work[:, ri] = np.unwrap(q_work[:, ri])
    if cutoff_hz > 0.0 and len(time_ik) > 15:
        sos = butter(4, float(cutoff_hz), btype="low", fs=fps, output="sos")
        free_indices = [coord_order.index(c) for c in FREE_29 if c in coord_order]
        q_work[:, free_indices] = sosfiltfilt(sos, q_work[:, free_indices], axis=0)

    if target_rate_hz is not None and abs(target_rate_hz - fps) > 1e-4:
        t_out = np.arange(float(time_ik[0]), float(time_ik[-1]) + 0.5 / target_rate_hz, 1.0 / target_rate_hz)
        t_out = t_out[t_out <= float(time_ik[-1]) + 1e-9]
        q_work = CubicSpline(time_ik, q_work, axis=0)(t_out)
    else:
        t_out = time_ik.copy()

    q_out = _project_fbls_couplers(scaled_fbls_path, coord_order, q_work)
    return t_out, q_out


_FBLS_SOLVER_MODEL_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


def build_fbls_models(
    scaled_fbls_path: Path,
    work_dir: Path,
    pelvis_mode: str = "uniform_1000",
    lumbar_reserve_nm: float = 1.0,
    lower_reserve_nm: float = 1.0,
    arm_torque_nm: float = 200.0,
) -> dict[str, Any]:
    """Build or reuse cached `model_id.osim` and `model_so.osim` per actor & pelvis_mode."""
    cache_key = (str(scaled_fbls_path), pelvis_mode)
    if cache_key in _FBLS_SOLVER_MODEL_CACHE:
        cached = _FBLS_SOLVER_MODEL_CACHE[cache_key]
        if Path(cached["id_model_path"]).exists() and Path(cached["so_model_path"]).exists():
            return cached

    # Store reusable actor solver models alongside scaled_fbls.osim if inside OUT_M2, else in work_dir
    model_store = scaled_fbls_path.parent / f"solver_models_{pelvis_mode}"
    model_store.mkdir(parents=True, exist_ok=True)
    id_model_path = model_store / "model_id.osim"
    so_model_path = model_store / "model_so.osim"

    if pelvis_mode == "uniform_1000":
        pelvis_opt = {c: 1000.0 for c in PELVIS_6}
    elif pelvis_mode == "raabe_100_200_80":
        pelvis_opt = {
            "pelvis_tilt": 80.0,
            "pelvis_list": 80.0,
            "pelvis_rotation": 80.0,
            "pelvis_tx": 100.0,
            "pelvis_ty": 200.0,
            "pelvis_tz": 100.0,
        }
    else:
        raise ValueError(f"Unknown pelvis_mode: {pelvis_mode}")

    if not id_model_path.exists():
        m_id = osim.Model(str(scaled_fbls_path))
        m_id.updForceSet().clearAndDestroy()
        m_id.finalizeConnections()
        m_id.printToXML(str(id_model_path))

    m_so = osim.Model(str(scaled_fbls_path))
    if not so_model_path.exists():
        actuator_specs = [
            *[(c, pelvis_opt[c]) for c in PELVIS_6],
            *[(c, float(lumbar_reserve_nm)) for c in LUMBAR_3],
            *[(c, float(lower_reserve_nm)) for c in LOWER_10],
            *[(c, float(arm_torque_nm)) for c in ARM_10],
        ]
        for cname, opt_force in actuator_specs:
            act = osim.CoordinateActuator(cname)
            act.setName(f"reserve_{cname}")
            act.setOptimalForce(float(opt_force))
            act.setMinControl(-1e4)
            act.setMaxControl(1e4)
            m_so.addForce(act)
        m_so.finalizeConnections()
        m_so.printToXML(str(so_model_path))

    ms = m_so.getMuscles()
    muscle_names = [ms.get(i).getName() for i in range(ms.getSize())]
    muscle_fmax = {ms.get(i).getName(): float(ms.get(i).getMaxIsometricForce()) for i in range(ms.getSize())}
    cs = m_so.getCoordinateSet()
    coord_order = [cs.get(i).getName() for i in range(cs.getSize())]
    coord_ranges = {
        cname: (float(cs.get(cname).getRangeMin()), float(cs.get(cname).getRangeMax()))
        for cname in LUMBAR_3 + LOWER_10
    }

    info = {
        "id_model_path": id_model_path,
        "so_model_path": so_model_path,
        "muscle_names": muscle_names,
        "muscle_fmax": muscle_fmax,
        "coord_order": coord_order,
        "coord_ranges": coord_ranges,
        "pelvis_opt": pelvis_opt,
    }
    _FBLS_SOLVER_MODEL_CACHE[cache_key] = info
    return info


def _id_col_index(id_labels: Sequence[str], cname: str) -> int:
    for cand in (f"{cname}_moment", f"{cname}_force", cname):
        if cand in id_labels:
            return id_labels.index(cand)
    raise KeyError(f"Coordinate {cname} not found in ID labels")


def _effective_independent_moments(
    model_path: Path,
    coord_order: Sequence[str],
    q_rad: np.ndarray,
    id_labels: Sequence[str],
    id_vals: np.ndarray,
    target_coords: Sequence[str],
) -> np.ndarray:
    """Project tree generalized forces onto independent coordinates via cached 1D coupler virtual-work Jacobian (<0.5ms)."""
    splines = _get_fbls_coupler_splines(model_path)
    out = np.zeros((len(q_rad), len(target_coords)), dtype=float)
    for ti, cname in enumerate(target_coords):
        tau = id_vals[:, _id_col_index(id_labels, cname)].copy()
        if cname in splines and cname in coord_order:
            _, _, grid, dep_map = splines[cname]
            q_col = q_rad[:, coord_order.index(cname)]
            for dep_name, (_, slope_grid) in dep_map.items():
                jac = np.interp(q_col, grid, slope_grid)
                tau += jac * id_vals[:, _id_col_index(id_labels, dep_name)]
        out[:, ti] = tau
    return out


def _project_spine_jrf(
    jrf_labels: Sequence[str],
    jrf_vals: np.ndarray,
    joint_name: str,
    child_body: str,
    tangent: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project inferior-on-superior reaction onto local spinal tangent (positive along +tangent = compression)."""
    prefix = f"{joint_name}_on_{child_body}_in_{child_body}_f"
    cols = [jrf_labels.index(f"{prefix}{ax}") for ax in ("x", "y", "z")]
    f_vec = jrf_vals[:, cols]
    u = np.asarray(tangent, dtype=float)
    u = u / np.linalg.norm(u)
    a = np.cross(u, np.array([0.0, 0.0, 1.0], dtype=float))
    a = a / np.linalg.norm(a)
    comp = f_vec @ u
    ap_shear = np.abs(f_vec @ a)
    ml_shear = np.abs(f_vec[:, 2])
    tot_shear = np.sqrt(np.maximum(0.0, np.sum(f_vec * f_vec, axis=1) - comp * comp))
    return comp, ap_shear, ml_shear, tot_shear


def execute_fbls_dynamics_and_so(
    actor_receipt: dict[str, Any],
    ik_bundle: dict[str, Any],
    time_250: np.ndarray,
    eligible_250: np.ndarray,
    wrench_250_raw: np.ndarray,
    load_name: str,
    use_muscle_physiology: bool,
    out_dir: Path,
    so_hz: float = 10.0,
    coord_cutoff_hz: float = 10.0,
    pelvis_mode: str = "uniform_1000",
    score_all_frames_when_unmeasured: bool = False,
    keep_sto_files: bool = False,
) -> dict[str, Any]:
    """Run FBLS ID + SO + 5-level IVD JointReaction and extract complete M2 audit & coupling metrics."""
    t_wall0 = time.monotonic()
    mass_kg = float(actor_receipt["mass_kg"])
    bw = mass_kg * GRAVITY_G
    scaled_fbls_path = Path(actor_receipt["scaled_fbls_osim"])

    # Determine coordinate sampling rate & integer step_interval
    if abs(so_hz - 10.0) < 1e-6:
        mot_rate_hz, step_interval = 50.0, 5
    elif abs(so_hz - 25.0) < 1e-6:
        mot_rate_hz, step_interval = 50.0, 2
    elif abs(so_hz - 50.0) < 1e-6:
        mot_rate_hz, step_interval = 50.0, 1
    elif abs(so_hz - 20.0) < 1e-6:
        mot_rate_hz, step_interval = 100.0, 5
    else:
        raise ValueError(f"Unsupported M2 so_hz={so_hz}; expected 10, 20, 25, or 50 Hz")

    t_mot, q_mot = filter_fbls_coordinates(
        scaled_fbls_path,
        ik_bundle["time_ik"],
        ik_bundle["coord_order"],
        ik_bundle["q_ik_rad"],
        cutoff_hz=coord_cutoff_hz,
        target_rate_hz=mot_rate_hz,
    )

    # OpenSim AnalyzeTool steps at row_index % step_interval == 0 from row 0 of coordinates.mot!
    t_so_expected = t_mot[::step_interval]
    idx_250_near = np.clip(np.round((t_so_expected - float(time_250[0])) * 250.0).astype(int), 0, len(time_250) - 1)
    elig_so = np.asarray(eligible_250, dtype=bool)[idx_250_near]
    unmeasured_support = not bool(np.any(eligible_250))
    if unmeasured_support and score_all_frames_when_unmeasured:
        # Unmodeled chair diagnostic window: score interior frames excluding 0.2s filter edge
        edge = int(round(0.2 * so_hz))
        score_mask = np.ones(len(t_so_expected), dtype=bool)
        if len(score_mask) > 2 * edge + 4:
            score_mask[:edge] = False
            score_mask[-edge:] = False
    else:
        score_mask = elig_so.copy()

    if not np.any(score_mask):
        raise RuntimeError(f"Zero scored SO frames at {so_hz} Hz for {actor_receipt['actor_id']} ({load_name})")

    valid_so_indices = np.flatnonzero(score_mask)
    first_so_i = int(valid_so_indices[0])
    last_so_i = int(valid_so_indices[-1])
    t_init = float(t_so_expected[first_so_i])
    t_final = float(t_so_expected[last_so_i])
    t_so_slice_expected = t_so_expected[first_so_i : last_so_i + 1]
    score_slice_mask = score_mask[first_so_i : last_so_i + 1]
    q_so_slice = q_mot[::step_interval][first_so_i : last_so_i + 1]

    w_filled_250 = boundary_hold_fill_250hz(wrench_250_raw, eligible_250)

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_work"
    _remove_tree_abs(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "so").mkdir()
    (work_dir / "jrf").mkdir()

    osim.Logger.removeFileSink()
    osim.Logger.setLevelString("error")

    models_info = build_fbls_models(scaled_fbls_path, work_dir, pelvis_mode=pelvis_mode)
    coord_order = models_info["coord_order"]

    # Trim coordinates.mot & forces_250hz.sto to active [t_init, t_final] + 3*step_interval padding,
    # keeping start_mot_i an EXACT multiple of step_interval so AnalyzeTool row_index % step_interval == 0 aligns!
    pad_steps = max(3, int(round(0.25 * so_hz)))
    start_mot_i = max(0, (first_so_i - pad_steps) * step_interval)
    end_mot_i = min(len(t_mot), (last_so_i + pad_steps) * step_interval + 1)
    t_mot_sub = t_mot[start_mot_i:end_mot_i]
    q_mot_sub = q_mot[start_mot_i:end_mot_i]

    f_keep = (time_250 >= float(t_mot_sub[0]) - 0.08) & (time_250 <= float(t_mot_sub[-1]) + 0.08)
    if int(np.sum(f_keep)) < 8:
        f_keep = np.ones(len(time_250), dtype=bool)

    coords_mot = work_dir / "coordinates.mot"
    write_storage_file(coords_mot, t_mot_sub, coord_order, q_mot_sub, in_degrees=False)
    grf_xml = write_external_loads_250hz_no_filter(work_dir, time_250[f_keep], w_filled_250[f_keep])

    # 1. Pure rigid-body InverseDynamicsTool (cutoff = -1 because coordinates are pre-filtered!)
    id_tool = osim.InverseDynamicsTool()
    id_tool.setName("m2_id")
    id_tool.setModelFileName(str(models_info["id_model_path"]))
    id_tool.setCoordinatesFileName(str(coords_mot))
    id_tool.setExternalLoadsFileName(str(grf_xml))
    id_tool.setLowpassCutoffFrequency(-1.0)
    id_tool.setStartTime(float(t_mot_sub[0]))
    id_tool.setEndTime(float(t_mot_sub[-1]))
    id_sto_name = "inverse_dynamics.sto"
    id_tool.setResultsDir(str(work_dir))
    id_tool.setOutputGenForceFileName(id_sto_name)
    id_setup_xml = work_dir / "id_setup.xml"
    id_tool.printToXML(str(id_setup_xml))
    if not osim.InverseDynamicsTool(str(id_setup_xml)).run():
        raise RuntimeError(f"M2 InverseDynamicsTool failed in {out_dir}")

    t_id_all, id_labels, id_vals_all = read_storage_file(work_dir / id_sto_name)
    id_idx = np.clip(np.searchsorted(t_id_all, t_so_slice_expected), 0, len(t_id_all) - 1)
    for k_i in range(len(id_idx)):
        jc = id_idx[k_i]
        if jc > 0 and abs(t_id_all[jc - 1] - t_so_slice_expected[k_i]) < abs(t_id_all[jc] - t_so_slice_expected[k_i]):
            id_idx[k_i] = jc - 1
    id_vals_so = id_vals_all[id_idx]

    # Build contiguous scored segments, splitting non-eligible interior gaps >= 4 steps (saves >2,500 wasted frames)
    raw_segments: list[list[int]] = []
    idx_true = np.flatnonzero(score_slice_mask)
    cur_s = int(idx_true[0])
    cur_e = int(idx_true[0])
    for idx_val in idx_true[1:]:
        iv = int(idx_val)
        if iv - cur_e - 1 >= 4:
            raw_segments.append([cur_s, cur_e])
            cur_s = iv
        cur_e = iv
    raw_segments.append([cur_s, cur_e])

    # Ensure every segment has >= 2 SO steps (s_k < e_k) and remains strictly disjoint
    segments: list[tuple[int, int]] = []
    n_slice = len(t_so_slice_expected)
    for si, (s_k, e_k) in enumerate(raw_segments):
        if s_k == e_k:
            if e_k + 1 < n_slice and (si + 1 == len(raw_segments) or e_k + 1 < raw_segments[si + 1][0]):
                e_k = e_k + 1
            elif s_k > 0 and (not segments or s_k - 1 > segments[-1][1]):
                s_k = s_k - 1
        segments.append((s_k, e_k))

    def _astr(items: Sequence[str]) -> osim.ArrayStr:
        arr = osim.ArrayStr()
        for it in items:
            arr.append(it)
        return arr

    # 2. StaticOptimization + 3. 5-level Lumbar IVD JointReaction across active segments
    native_log = work_dir / "native.log"
    osim.Logger.setLevelString("info")
    osim.Logger.addFileSink(str(native_log))
    seg_t_list: list[np.ndarray] = []
    seg_acts_list: list[np.ndarray] = []
    seg_forces_list: list[np.ndarray] = []
    seg_jrf_list: list[np.ndarray] = []
    seg_orig_indices: list[np.ndarray] = []
    act_labels: list[str] = []
    force_labels: list[str] = []
    jrf_labels: list[str] = []
    try:
        for seg_idx, (s_k, e_k) in enumerate(segments):
            seg_t0 = float(t_so_slice_expected[s_k])
            seg_t1 = float(t_so_slice_expected[e_k])
            so_seg_dir = work_dir / f"so_{seg_idx}"
            jr_seg_dir = work_dir / f"jrf_{seg_idx}"
            so_seg_dir.mkdir(exist_ok=True)
            jr_seg_dir.mkdir(exist_ok=True)

            if len(segments) > 1:
                seg_start_mot = max(0, (first_so_i + s_k - pad_steps) * step_interval)
                seg_end_mot = min(len(t_mot), (first_so_i + e_k + pad_steps) * step_interval + 1)
                t_seg_mot = t_mot[seg_start_mot:seg_end_mot]
                q_seg_mot = q_mot[seg_start_mot:seg_end_mot]
                seg_coords_mot = work_dir / f"coordinates_seg_{seg_idx}.mot"
                write_storage_file(seg_coords_mot, t_seg_mot, coord_order, q_seg_mot, in_degrees=False)
                f_seg_keep = (time_250 >= float(t_seg_mot[0]) - 0.08) & (time_250 <= float(t_seg_mot[-1]) + 0.08)
                if int(np.sum(f_seg_keep)) < 8:
                    f_seg_keep = f_keep
                seg_grf_dir = work_dir / f"grf_seg_{seg_idx}"
                seg_grf_dir.mkdir(exist_ok=True)
                seg_grf_xml = write_external_loads_250hz_no_filter(
                    seg_grf_dir, time_250[f_seg_keep], w_filled_250[f_seg_keep]
                )
            else:
                t_seg_mot = t_mot_sub
                q_seg_mot = q_mot_sub
                f_seg_keep = f_keep
                seg_coords_mot = coords_mot
                seg_grf_xml = grf_xml

            so = osim.StaticOptimization()
            so.setName("so")
            so.setStartTime(seg_t0 - 1e-6)
            so.setEndTime(seg_t1 + 1e-6)
            so.setStepInterval(int(step_interval))
            so.setUseModelForceSet(True)
            so.setActivationExponent(2)
            so.setUseMusclePhysiology(bool(use_muscle_physiology))

            so_tool = osim.AnalyzeTool()
            so_tool.setName("so")
            so_tool.setModelFilename(str(models_info["so_model_path"]))
            so_tool.setCoordinatesFileName(str(seg_coords_mot))
            so_tool.setExternalLoadsFileName(str(seg_grf_xml))
            so_tool.setLowpassCutoffFrequency(-1.0)
            so_tool.setInitialTime(seg_t0 + 1e-6)
            so_tool.setFinalTime(seg_t1 + 1e-6)
            so_tool.setResultsDir(str(so_seg_dir))
            so_tool.setReplaceForceSet(False)
            so_tool.getAnalysisSet().cloneAndAppend(so)
            so_setup_xml = work_dir / f"so_setup_{seg_idx}.xml"
            so_tool.printToXML(str(so_setup_xml))

            init_t_used = seg_t0 + 1e-6
            try:
                osim.AnalyzeTool(str(so_setup_xml)).run()
            except RuntimeError as exc:
                if "equilibrateMuscles" not in str(exc):
                    raise
                # Zero-velocity lead-in anchor (2*step_interval rows before t_seg_mot[0]) so AnalyzeTool cold-start
                # muscle equilibrium runs at u == 0 while [seg_t0, seg_t1] spline & timestamps remain untouched.
                n_pre = 2 * int(step_interval)
                dt_mot = 1.0 / float(mot_rate_hz)
                t_pre = float(t_seg_mot[0]) - dt_mot * np.arange(n_pre, 0, -1, dtype=float)
                q_pre = np.repeat(q_seg_mot[[0], :], n_pre, axis=0)
                seg_coords_mot = work_dir / f"coordinates_lead_{seg_idx}.mot"
                write_storage_file(
                    seg_coords_mot,
                    np.concatenate([t_pre, t_seg_mot]),
                    coord_order,
                    np.vstack([q_pre, q_seg_mot]),
                    in_degrees=False,
                )
                t_f_sub = time_250[f_seg_keep]
                w_f_sub = w_filled_250[f_seg_keep]
                if float(t_f_sub[0]) > float(t_pre[0]) - 0.08:
                    nf_pre = max(4, int(np.ceil((float(t_f_sub[0]) - (float(t_pre[0]) - 0.12)) * 250.0)))
                    tf_pre = float(t_f_sub[0]) - 0.004 * np.arange(nf_pre, 0, -1, dtype=float)
                    wf_pre = np.repeat(w_f_sub[[0], :, :], nf_pre, axis=0)
                    t_f_sub = np.concatenate([tf_pre, t_f_sub])
                    w_f_sub = np.concatenate([wf_pre, w_f_sub], axis=0)
                lead_grf_dir = work_dir / f"grf_lead_{seg_idx}"
                lead_grf_dir.mkdir(exist_ok=True)
                seg_grf_xml = write_external_loads_250hz_no_filter(lead_grf_dir, t_f_sub, w_f_sub)
                init_t_used = float(t_pre[0]) + 1e-6
                so_tool.setCoordinatesFileName(str(seg_coords_mot))
                so_tool.setExternalLoadsFileName(str(seg_grf_xml))
                so_tool.setInitialTime(init_t_used)
                so_tool.printToXML(str(so_setup_xml))
                osim.AnalyzeTool(str(so_setup_xml)).run()

            jr = osim.JointReaction()
            jr.setName("jrf")
            jr.setStartTime(seg_t0 - 1e-6)
            jr.setEndTime(seg_t1 + 1e-6)
            jr.setStepInterval(int(step_interval))
            jr.setJointNames(_astr([j for j, _ in LUMBAR_JOINTS.values()]))
            jr.setOnBody(_astr(["child"] * len(LUMBAR_JOINTS)))
            jr.setInFrame(_astr(["child"] * len(LUMBAR_JOINTS)))
            jr.setForcesFileName(str(so_seg_dir / "so_so_force.sto"))

            jr_tool = osim.AnalyzeTool()
            jr_tool.setName("reaction")
            jr_tool.setModelFilename(str(models_info["so_model_path"]))
            jr_tool.setCoordinatesFileName(str(seg_coords_mot))
            jr_tool.setExternalLoadsFileName(str(seg_grf_xml))
            jr_tool.setLowpassCutoffFrequency(-1.0)
            jr_tool.setInitialTime(init_t_used)
            jr_tool.setFinalTime(seg_t1 + 1e-6)
            jr_tool.setResultsDir(str(jr_seg_dir))
            jr_tool.setReplaceForceSet(False)
            jr_tool.getAnalysisSet().cloneAndAppend(jr)
            jr_setup_xml = work_dir / f"jrf_setup_{seg_idx}.xml"
            jr_tool.printToXML(str(jr_setup_xml))
            if not osim.AnalyzeTool(str(jr_setup_xml)).run():
                raise RuntimeError(f"M2 JointReaction failed in {out_dir} seg {seg_idx}")

            t_s, act_labels, a_s = read_storage_file(so_seg_dir / "so_so_activation.sto")
            _, force_labels, f_s = read_storage_file(so_seg_dir / "so_so_force.sto")
            t_js, jrf_labels, j_s = read_storage_file(jr_seg_dir / "reaction_jrf_ReactionLoads.sto")
            keep_so = (t_s >= seg_t0 - 1e-4) & (t_s <= seg_t1 + 1e-4)
            keep_jr = (t_js >= seg_t0 - 1e-4) & (t_js <= seg_t1 + 1e-4)
            t_s, a_s, f_s = t_s[keep_so], a_s[keep_so], f_s[keep_so]
            j_s = j_s[keep_jr]
            exp_s = t_so_slice_expected[s_k : e_k + 1]
            if len(t_s) != len(exp_s) or len(j_s) != len(exp_s) or float(np.max(np.abs(t_s - exp_s))) > 1e-4:
                raise RuntimeError(f"M2 SO segment timestamp mismatch: {len(t_s)}/{len(j_s)} vs {len(exp_s)}")
            seg_t_list.append(t_s)
            seg_acts_list.append(a_s)
            seg_forces_list.append(f_s)
            seg_jrf_list.append(j_s)
            seg_orig_indices.append(np.arange(s_k, e_k + 1, dtype=int))
    finally:
        osim.Logger.removeFileSink()
        osim.Logger.setLevelString("error")

    log_text = native_log.read_text(encoding="utf-8", errors="replace")
    t_so_cat = np.concatenate(seg_t_list)
    so_acts_cat = np.vstack(seg_acts_list)
    so_forces_cat = np.vstack(seg_forces_list)
    jrf_vals_cat = np.vstack(seg_jrf_list)
    orig_idx_cat = np.concatenate(seg_orig_indices)
    keep_scored = score_slice_mask[orig_idx_cat]

    fail_info_all = parse_so_failed_times(log_text, t_so_cat)
    scored_fail_mask = fail_info_all["failed_mask"][keep_scored]
    n_scored = int(np.sum(keep_scored))
    if n_scored != int(np.sum(score_slice_mask)):
        raise RuntimeError(f"M2 scored frame count mismatch: {n_scored} vs {int(np.sum(score_slice_mask))}")
    so_fail_frac = float(np.mean(scored_fail_mask))

    # Slice all arrays strictly to scored frames
    t_sc = t_so_cat[keep_scored]
    q_sc = q_so_slice[orig_idx_cat[keep_scored]]
    id_sc = id_vals_so[orig_idx_cat[keep_scored]]
    acts_sc = so_acts_cat[keep_scored]
    forces_sc = so_forces_cat[keep_scored]
    jrf_sc = jrf_vals_cat[keep_scored]

    def _rms(x: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.square(x))))

    # Separate actuator accounting: lumbar_3dof vs lower_10dof vs arm_10dof vs pelvis_6dof
    lumbar_res = np.column_stack([forces_sc[:, force_labels.index(f"reserve_{c}")] for c in LUMBAR_3])
    lumbar_id = _effective_independent_moments(scaled_fbls_path, coord_order, q_sc, id_labels, id_sc, LUMBAR_3)
    lumbar_res_rms = _rms(lumbar_res)
    lumbar_id_rms = _rms(lumbar_id)
    lumbar_res_ratio = float(lumbar_res_rms / max(lumbar_id_rms, 1.0))

    lower_res = np.column_stack([forces_sc[:, force_labels.index(f"reserve_{c}")] for c in LOWER_10])
    lower_id = _effective_independent_moments(scaled_fbls_path, coord_order, q_sc, id_labels, id_sc, LOWER_10)
    lower_res_rms = _rms(lower_res)
    lower_id_rms = _rms(lower_id)
    lower_res_ratio = float(lower_res_rms / max(lower_id_rms, 1.0))

    arm_res = np.column_stack([forces_sc[:, force_labels.index(f"reserve_{c}")] for c in ARM_10])
    arm_rms_nm = _rms(arm_res)

    pelv_f = np.column_stack([forces_sc[:, force_labels.index(f"reserve_pelvis_t{ax}")] for ax in ("x", "y", "z")])
    pelv_m = np.column_stack(
        [forces_sc[:, force_labels.index(f"reserve_pelvis_{r}")] for r in ("tilt", "list", "rotation")]
    )
    pelv_f_rms_bw = float(_rms(np.linalg.norm(pelv_f, axis=1)) / bw)
    pelv_m_rms_nm = float(_rms(np.linalg.norm(pelv_m, axis=1)))
    pelv_f_max_n = float(np.max(np.abs(pelv_f)))
    pelv_m_max_nm = float(np.max(np.abs(pelv_m)))

    # Lumbar 3-DOF coordinate limit ledger (<= 0.5 deg from bounds) + E3 type2 comparison
    tol_rad = np.deg2rad(0.5)
    lumbar_limit_per_dof: dict[str, float] = {}
    lumbar_at_limit_any = np.zeros(n_scored, dtype=bool)
    for cname in LUMBAR_3:
        lo, hi = models_info["coord_ranges"][cname]
        vals = q_sc[:, coord_order.index(cname)]
        hit = (vals <= lo + tol_rad) | (vals >= hi - tol_rad)
        lumbar_limit_per_dof[cname] = float(np.mean(hit))
        lumbar_at_limit_any |= hit
    lumbar_limit_fraction = float(np.mean(lumbar_at_limit_any))

    # E3 legacy type2 comparison flags (`external`: F>50N or M>50Nm; `internal`: any reserve >25Nm; `kinematic`: any clamped coord at limit)
    e3_ext_flag = (np.max(np.abs(pelv_f), axis=1) > 50.0) | (np.max(np.abs(pelv_m), axis=1) > 50.0)
    e3_int_flag = np.max(np.abs(np.hstack([lumbar_res, lower_res])), axis=1) > 25.0
    e3_type2_fraction = float(np.mean(e3_ext_flag | e3_int_flag | lumbar_at_limit_any))

    # 5-level IVD reactions
    ivd_metrics: dict[str, dict[str, float]] = {}
    l5s1_comp_bw_series: np.ndarray | None = None
    l5s1_shear_n_series: np.ndarray | None = None
    for lvl, (jname, child_body) in LUMBAR_JOINTS.items():
        comp_n, ap_n, ml_n, sh_n = _project_spine_jrf(jrf_labels, jrf_sc, jname, child_body, LUMBAR_TANGENTS[lvl])
        comp_bw = comp_n / bw
        if lvl == "L5_S1":
            l5s1_comp_bw_series = comp_bw
            l5s1_shear_n_series = sh_n
        ivd_metrics[lvl] = {
            "compression_mean_bw": float(np.mean(comp_bw)),
            "compression_p95_bw": float(np.percentile(comp_bw, 95)),
            "compression_max_bw": float(np.max(comp_bw)),
            "compression_p95_n": float(np.percentile(comp_n, 95)),
            "compression_over_3400n_fraction": float(np.mean(comp_n > NIOSH_COMPRESSION_LIMIT_N)),
            "ap_shear_p95_n": float(np.percentile(ap_n, 95)),
            "ml_shear_p95_n": float(np.percentile(ml_n, 95)),
            "total_shear_mean_bw": float(np.mean(sh_n / bw)),
            "total_shear_p95_bw": float(np.percentile(sh_n / bw, 95)),
            "total_shear_p95_n": float(np.percentile(sh_n, 95)),
        }

    # 6 Trunk muscle groups (Fmax-weighted activation & axial force sum)
    muscle_fmax = models_info["muscle_fmax"]
    trunk_metrics: dict[str, dict[str, float]] = {}
    psoas_act_series: np.ndarray | None = None
    psoas_force_bw_series: np.ndarray | None = None
    for gname, prefixes in TRUNK_GROUPS.items():
        g_cols_act = [act_labels.index(m) for m in models_info["muscle_names"] if m.startswith(prefixes)]
        g_cols_frc = [force_labels.index(m) for m in models_info["muscle_names"] if m.startswith(prefixes)]
        w_fmax = np.array(
            [muscle_fmax[m] for m in models_info["muscle_names"] if m.startswith(prefixes)], dtype=float
        )
        w_norm = w_fmax / np.sum(w_fmax)
        g_act = acts_sc[:, g_cols_act] @ w_norm
        g_frc_bw = np.sum(forces_sc[:, g_cols_frc], axis=1) / bw
        if gname == "psoas":
            psoas_act_series = g_act
            psoas_force_bw_series = g_frc_bw
        trunk_metrics[gname] = {
            "act_mean": float(np.mean(g_act)),
            "act_p95": float(np.percentile(g_act, 95)),
            "force_mean_bw": float(np.mean(g_frc_bw)),
            "force_p95_bw": float(np.percentile(g_frc_bw, 95)),
            "fascicle_count": int(len(g_cols_act)),
        }

    # Hip-flexion coupling channels (`iliacus`, `rect_fem`, bilateral `hip_flexion` ID moment)
    hip_flex_id_r = id_sc[:, id_labels.index("hip_flexion_r_moment")]
    hip_flex_id_l = id_sc[:, id_labels.index("hip_flexion_l_moment")]
    # Positive hip_flexion moment demand (flexor internal moment >= 0) + RMS bilateral demand
    hip_flex_pos_sum_nm = np.maximum(0.0, hip_flex_id_r) + np.maximum(0.0, hip_flex_id_l)
    hip_flex_abs_sum_nm = np.abs(hip_flex_id_r) + np.abs(hip_flex_id_l)

    iliacus_cols = [act_labels.index(m) for m in ("iliacus_r", "iliacus_l")]
    iliacus_act = np.mean(acts_sc[:, iliacus_cols], axis=1)
    rect_fem_cols = [act_labels.index(m) for m in ("rect_fem_r", "rect_fem_l")]
    rect_fem_act = np.mean(acts_sc[:, rect_fem_cols], axis=1)

    lumbar_flex_deg = -np.rad2deg(q_sc[:, coord_order.index("flex_extension")])

    # Save compact frame-level `.npz` for exact paired propagation & psoas coupling correlation
    series_npz = out_dir / "scored_series.npz"
    np.savez_compressed(
        series_npz,
        time_scored=t_sc,
        l5s1_comp_bw=l5s1_comp_bw_series,
        l5s1_shear_n=l5s1_shear_n_series,
        psoas_act=psoas_act_series,
        psoas_force_bw=psoas_force_bw_series,
        iliacus_act=iliacus_act,
        rect_fem_act=rect_fem_act,
        hip_flex_pos_sum_nm=hip_flex_pos_sum_nm,
        hip_flex_abs_sum_nm=hip_flex_abs_sum_nm,
        lumbar_flex_deg=lumbar_flex_deg,
        lumbar_id_flex_nm=lumbar_id[:, 0],
        failed_mask=scored_fail_mask,
    )

    if not keep_sto_files:
        _remove_tree_abs(work_dir)

    m2_gate_passed = (
        ik_bundle["meta"]["ik_marker_rms_mean_m"] <= 0.025
        and so_fail_frac <= 0.05
        and lumbar_res_ratio <= 0.05
    )

    result = {
        "actor_id": actor_receipt["actor_id"],
        "mass_kg": mass_kg,
        "load_name": load_name,
        "use_muscle_physiology": bool(use_muscle_physiology),
        "solver_tag": "PhysON" if use_muscle_physiology else "PhysOFF",
        "so_hz": float(so_hz),
        "coord_cutoff_hz": float(coord_cutoff_hz),
        "pelvis_mode": pelvis_mode,
        "unmeasured_support": unmeasured_support,
        "scored_frames": n_scored,
        "ik": ik_bundle["meta"],
        "numerical_self_consistency": {
            "so_failure_fraction": so_fail_frac,
            "so_failed_steps": int(np.sum(scored_fail_mask)),
            "so_raw_warnings": int(fail_info_all["raw_warning_count"]),
            "lumbar_3dof_reserve_rms_nm": lumbar_res_rms,
            "lumbar_3dof_id_rms_nm": lumbar_id_rms,
            "lumbar_3dof_reserve_to_id_ratio": lumbar_res_ratio,
            "lower_10dof_reserve_rms_nm": lower_res_rms,
            "lower_10dof_id_rms_nm": lower_id_rms,
            "lower_10dof_reserve_to_id_ratio": lower_res_ratio,
            "arm_10dof_torque_rms_nm": arm_rms_nm,
            "pelvis_residual_force_rms_bw": pelv_f_rms_bw,
            "pelvis_residual_moment_rms_nm": pelv_m_rms_nm,
            "pelvis_residual_force_max_n": pelv_f_max_n,
            "pelvis_residual_moment_max_nm": pelv_m_max_nm,
            "lumbar_limit_fraction": lumbar_limit_fraction,
            "lumbar_limit_per_dof": lumbar_limit_per_dof,
            "lumbar_flexion_max_deg": float(np.max(lumbar_flex_deg)),
            "lumbar_flexion_p95_deg": float(np.percentile(lumbar_flex_deg, 95)),
            "e3_legacy_type2_fraction": e3_type2_fraction,
            "e3_external_over_50_fraction": float(np.mean(e3_ext_flag)),
            "e3_internal_over_25_fraction": float(np.mean(e3_int_flag)),
        },
        "m2_valid_gate": {
            "passed": bool(m2_gate_passed),
            "criteria": {
                "ik_marker_rms_mean_m_le_0.025": bool(ik_bundle["meta"]["ik_marker_rms_mean_m"] <= 0.025),
                "so_failure_fraction_le_0.05": bool(so_fail_frac <= 0.05),
                "lumbar_3dof_reserve_to_id_ratio_le_0.05": bool(lumbar_res_ratio <= 0.05),
            },
        },
        "ivd_loads": ivd_metrics,
        "trunk_muscles": trunk_metrics,
        "hip_coupling_summary": {
            "hip_flex_pos_sum_mean_nm": float(np.mean(hip_flex_pos_sum_nm)),
            "hip_flex_abs_sum_mean_nm": float(np.mean(hip_flex_abs_sum_nm)),
            "iliacus_act_mean": float(np.mean(iliacus_act)),
            "iliacus_act_p95": float(np.percentile(iliacus_act, 95)),
            "rect_fem_act_mean": float(np.mean(rect_fem_act)),
            "rect_fem_act_p95": float(np.percentile(rect_fem_act, 95)),
        },
        "series_npz": str(series_npz),
        "wall_seconds": float(time.monotonic() - t_wall0),
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def run_m2_exp1_trial(
    actor_id: str,
    motion_id: str,
    load_name: str,
    use_muscle_physiology: bool,
    out_dir: Path,
    ik_cache_root: Path | None = None,
    so_hz: float = 10.0,
    coord_cutoff_hz: float = 10.0,
    pelvis_mode: str = "uniform_1000",
    trial_authorizer: Any = require_m2_dev_trial,
    subject_authorizer: Any = require_m2_dev_subject,
) -> dict[str, Any]:
    """Run one M2-Exp1 Han prediction trial cell (`X_gold`, `J`, `L`, or `ZeroFoot`)."""
    trial_meta = trial_authorizer(actor_id, motion_id)
    aid = trial_meta["actor_id"]
    actor_receipt = ensure_actor_scaled_fbls(aid, subject_authorizer=subject_authorizer)
    full_rec = get_han_full_record(aid, motion_id, subject_authorizer=subject_authorizer)

    pred_dir = DISK / "outputs/20261129_s8_core2a_v2_han_xpred_and_propagation" / aid.replace("/", "__") / "prediction" / motion_id
    pred_res = json.loads((pred_dir / "result.json").read_text(encoding="utf-8"))
    src_res_path = Path(pred_res["source"]["path"])
    if sha256_file(src_res_path) != pred_res["source"]["sha256"]:
        raise ValueError(f"Native source result SHA mismatch for {aid}/{motion_id}")
    src_res = json.loads(src_res_path.read_text(encoding="utf-8"))
    nat_arrays_path = Path(src_res["arrays"]["path"])
    if sha256_file(nat_arrays_path) != src_res["arrays"]["sha256"]:
        raise ValueError(f"Native arrays SHA mismatch for {aid}/{motion_id}")

    with np.load(full_rec["states"]["path"], allow_pickle=False) as sz:
        t_states = sz["time"].astype(float)
        q_states = sz["q"].astype(float)
        cnames_raj = [str(x) for x in sz["coordinate_names"]]

    with np.load(pred_dir / "predictions.npz", allow_pickle=False) as pz, np.load(
        nat_arrays_path, allow_pickle=False
    ) as nz:
        time_250 = pz["time"].astype(float)
        elig_250 = pz["eligible"].astype(bool)
        if load_name == "X_gold":
            wrench_250 = nz["gold_lp10"].astype(float)
        elif load_name in LOAD_KEY_MAP_V2:
            wrench_250 = pz[LOAD_KEY_MAP_V2[load_name]].astype(float)
        elif load_name == "ZeroFoot":
            wrench_250 = np.zeros_like(nz["gold_lp10"], dtype=float)
        else:
            raise ValueError(f"Unknown M2 load_name: {load_name}")

    if len(t_states) != len(time_250) or float(np.max(np.abs(t_states - time_250))) > 1e-5:
        raise RuntimeError(f"States vs predictions 250 Hz time mismatch on {aid}/{motion_id}")

    ik_dir = (ik_cache_root or (OUT_M2 / "ik_cache/exp1")) / aid.replace("/", "__") / motion_id
    ik_bundle = solve_or_load_fbls_ik(actor_receipt, time_250, cnames_raj, q_states, ik_dir)

    res = execute_fbls_dynamics_and_so(
        actor_receipt=actor_receipt,
        ik_bundle=ik_bundle,
        time_250=time_250,
        eligible_250=elig_250,
        wrench_250_raw=wrench_250,
        load_name=load_name,
        use_muscle_physiology=use_muscle_physiology,
        out_dir=out_dir,
        so_hz=so_hz,
        coord_cutoff_hz=coord_cutoff_hz,
        pelvis_mode=pelvis_mode,
        score_all_frames_when_unmeasured=False,
    )
    res["motion_id"] = motion_id
    res["family"] = trial_meta["family"]
    res["stratum"] = trial_meta["stratum"]
    (Path(out_dir) / "result.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def run_m2_exp2_window_route(
    window_id: str,
    route: str,
    use_muscle_physiology: bool,
    out_dir: Path,
    ik_cache_root: Path | None = None,
    so_hz: float = 10.0,
    coord_cutoff_hz: float = 10.0,
    pelvis_mode: str = "uniform_1000",
    window_authorizer: Any = require_m2_dev_window,
    subject_authorizer: Any = require_m2_dev_subject,
) -> dict[str, Any]:
    """Run one M2-Exp2 K2.0 window x route (`R_K` or 8 baselines, each driven by its own `J` wrench)."""
    win_meta = window_authorizer(window_id)
    aid = win_meta["actor_id"]
    actor_receipt = ensure_actor_scaled_fbls(aid, subject_authorizer=subject_authorizer)

    sp = load_han_stress_panel()
    w_rec = next(w for w in sp["windows"] if w["window_id"] == window_id)
    prop_npz_path = (
        DISK
        / "outputs/20261129_s8_core2a_v2_han_xpred_and_propagation"
        / aid.replace("/", "__")
        / "propagation"
        / window_id
        / route
        / "propagation.npz"
    )
    with np.load(prop_npz_path, allow_pickle=False) as pz:
        t_prop = pz["time"].astype(float)
        sup_prop = pz["support"].astype(bool)
        wrench_j = (
            pz["control_prediction"].astype(float)
            if "control_prediction" in pz.files
            else np.zeros((len(t_prop), 2, 6), dtype=float)
        )

    if route == "R_K":
        with np.load(w_rec["reference_k"]["path"], allow_pickle=False) as rz:
            t_all = rz["time"].astype(float)
            q_all = rz["q"].astype(float)
            cnames_raj = [str(x) for x in rz["coordinate_names"]]
        idx = np.clip(np.searchsorted(t_all, t_prop), 0, len(t_all) - 1)
        for k_i in range(len(idx)):
            jc = idx[k_i]
            if jc > 0 and abs(t_all[jc - 1] - t_prop[k_i]) < abs(t_all[jc] - t_prop[k_i]):
                idx[k_i] = jc - 1
        if float(np.max(np.abs(t_all[idx] - t_prop))) > 1e-5:
            raise RuntimeError(f"R_K window time mismatch on {window_id}")
        q_250 = q_all[idx]
    else:
        eval_npz = (
            DISK
            / "outputs/20261129_s8_prep_part2_han_k2_stress/evaluations/C"
            / aid.replace("/", "__")
            / f"{window_id}_{route}"
            / "evaluation_trajectory.npz"
        )
        with np.load(eval_npz, allow_pickle=False) as ez:
            t_ev = ez["time"].astype(float)
            q_ev = ez["q"].astype(float)
            cnames_raj = [str(x) for x in ez["coordinate_names"]]
        # Note: propagation.npz can have 1-2 extra boundary samples vs evaluation_trajectory (e.g. 1053 vs 1051);
        # intersect exact common timestamps!
        idx_ev = np.clip(np.searchsorted(t_ev, t_prop), 0, len(t_ev) - 1)
        for k_i in range(len(idx_ev)):
            jc = idx_ev[k_i]
            if jc > 0 and abs(t_ev[jc - 1] - t_prop[k_i]) < abs(t_ev[jc] - t_prop[k_i]):
                idx_ev[k_i] = jc - 1
        keep_prop = np.abs(t_ev[idx_ev] - t_prop) <= 1e-5
        t_prop = t_prop[keep_prop]
        sup_prop = sup_prop[keep_prop]
        wrench_j = wrench_j[keep_prop]
        q_250 = q_ev[idx_ev[keep_prop]]

    ik_dir = (ik_cache_root or (OUT_M2 / "ik_cache/exp2")) / window_id / route
    ik_bundle = solve_or_load_fbls_ik(actor_receipt, t_prop, cnames_raj, q_250, ik_dir)

    res = execute_fbls_dynamics_and_so(
        actor_receipt=actor_receipt,
        ik_bundle=ik_bundle,
        time_250=t_prop,
        eligible_250=sup_prop,
        wrench_250_raw=wrench_j,
        load_name="J_route",
        use_muscle_physiology=use_muscle_physiology,
        out_dir=out_dir,
        so_hz=so_hz,
        coord_cutoff_hz=coord_cutoff_hz,
        pelvis_mode=pelvis_mode,
        score_all_frames_when_unmeasured=(win_meta["support_stratum"] == "unmeasured_chair"),
    )
    res["window_id"] = window_id
    res["route"] = route
    res["motion_id"] = win_meta["motion_id"]
    res["support_stratum"] = win_meta["support_stratum"]
    (Path(out_dir) / "result.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res
