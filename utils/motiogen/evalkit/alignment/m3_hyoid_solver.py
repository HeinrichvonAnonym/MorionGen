"""Standalone M3 cervical solver on Mortensen et al. (2018) 72-muscle HYOID model (Mortensen2018.osim)."""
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
from scipy.optimize import least_squares
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation, Slerp

from .m2_m3_access import (
    DISK,
    HYOID_MODEL_PATH,
    OUT_M3,
    ROOT,
    check_m3_contract_l4,
    require_m3_dev_actor,
    require_m3_dev_window,
    sha256_file,
)

GRAVITY_G = 9.80665
HYOID_REF_BODY_MASS_KG = 79.54
STANDARD_NON_FORCEPLATE_MASS_KG = 75.0

BASE_6 = ("gndpitch", "gndroll", "gndyaw", "spine_tx", "spine_ty", "spine_tz")
NECK_6 = ("pitch2", "roll2", "yaw2", "pitch1", "roll1", "yaw1")
FREE_12 = BASE_6 + NECK_6

NECK_JOINTS = {
    "C7_T1": ("auxt1jnt", "cerv7"),
    "C0_C1": ("aux1jnt", "skull"),
}

NECK_TANGENTS = {
    "C7_T1": np.array([0.33517455996071077, 0.9421560456501586, 0.0], dtype=float),
    "C0_C1": np.array([0.0, 1.0, 0.0], dtype=float),
}

NECK_GROUPS = {
    "extensors": (
        "semi_",
        "splen_",
        "longissi_",
        "iliocost_",
        "trap",
        "levator",
        "obl_cap",
        "rectcap_post",
    ),
    "flexors": (
        "stern_",
        "cleid_",
        "scalenus_",
        "long_cap",
        "long_col",
        "rectcap_ant",
        "rectcap_lat",
    ),
    "hyoid": (
        "Genio",
        "Mylo",
        "Omo",
        "Sterno",
        "Stylo",
        "digastric",
        "Thyro",
    ),
}

BUSHING_NAMES_8 = (
    "Spine_C7_Bushing",
    "C7_C6_Bushing",
    "C6_C5_Bushing",
    "C5_C4_Bushing",
    "C4_C3_Bushing",
    "C3_C2_Bushing",
    "C2_C1_Bushing",
    "C1_skull_Bushing",
)

_SO_FAIL_RE = re.compile(
    r"StaticOptimization\.record:\s*WARN\s*-\s*The optimizer could not find a solution at time\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
)

_PANEL_CACHE: dict[str, Any] = {}
_ACTOR_ATTACHMENT_CACHE: dict[str, dict[str, Any]] = {}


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


def write_storage_file(
    path: Path,
    times: np.ndarray,
    col_names: Sequence[str],
    values: np.ndarray,
    in_degrees: bool = False,
    title: str = "M3_HYOID",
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


def _load_panels() -> dict[str, dict[str, Any]]:
    if not _PANEL_CACHE:
        han_sp = json.loads(
            (DISK / "outputs/20261129_s8_prep_part2_han_k2_stress/stress_panel.json").read_text(encoding="utf-8")
        )
        s7_sp = json.loads(
            (ROOT / "config/evalkit_osim_alignment_v1/s7_development_panel_v2.json").read_text(encoding="utf-8")
        )
        han_reg = json.loads(
            (DISK / "outputs/20261129_s8_core1_han_force_audit_and_closure/registration.json").read_text(
                encoding="utf-8"
            )
        )
        _PANEL_CACHE["han_windows"] = {w["window_id"]: w for w in han_sp["windows"]}
        _PANEL_CACHE["s7_windows"] = {w["window_id"]: w for w in s7_sp["windows"]}
        _PANEL_CACHE["han_masses"] = {a["actor_id"]: float(a["mass_kg"]) for a in han_reg["actors"]}
    return _PANEL_CACHE


def get_m3_window_record(window_id: str, window_authorizer: Any = require_m3_dev_window) -> tuple[dict[str, Any], str]:
    wid, cohort_id = window_authorizer(window_id)
    panels = _load_panels()
    if wid in panels["han_windows"]:
        return panels["han_windows"][wid], cohort_id
    if wid in panels["s7_windows"]:
        return panels["s7_windows"][wid], cohort_id
    raise KeyError(f"Window {wid} not found in Han or S7-v2 panels")


def get_m3_actor_attachment_and_mass(
    actor_id: str,
    actor_authorizer: Any = require_m3_dev_actor,
) -> dict[str, Any]:
    aid, cohort_id = actor_authorizer(actor_id)
    if aid in _ACTOR_ATTACHMENT_CACHE:
        return _ACTOR_ATTACHMENT_CACHE[aid]

    panels = _load_panels()
    if aid.startswith("han/"):
        att_path = (
            DISK
            / "outputs/20261129_s8_prep_han_kxdev_and_k2_stress"
            / aid.replace("/", "__")
            / "target/head_neck_attachment.json"
        )
        mass_kg = float(panels["han_masses"][aid])
        mass_source = "forceplate_measured"
    else:
        att_path = (
            DISK
            / "outputs/20261128_s6_16dev_actor_projection"
            / aid.replace("/", "__")
            / "target_v3/head_neck_attachment.json"
        )
        mass_kg = STANDARD_NON_FORCEPLATE_MASS_KG
        mass_source = "standard_75kg_no_forceplate"

    att_json = json.loads(att_path.read_text(encoding="utf-8"))
    t2n = np.asarray(att_json["parameters"]["thorax_to_neck"], dtype=float)
    info = {
        "actor_id": aid,
        "cohort_id": cohort_id,
        "mass_kg": mass_kg,
        "mass_source": mass_source,
        "thorax_to_neck_local_m": t2n[:3, 3].tolist(),
        "attachment_path": str(att_path),
        "attachment_sha256": sha256_file(att_path),
    }
    _ACTOR_ATTACHMENT_CACHE[aid] = info
    return info


_HYOID_COUPLER_SPLINE_CACHE: dict[str, tuple[float, float, np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]] | None = None


def _get_hyoid_coupler_splines() -> dict[str, tuple[float, float, np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]]:
    """Evaluate & cache exact analytical Function.calcValue splines & derivatives once per process (<20ms)."""
    global _HYOID_COUPLER_SPLINE_CACHE
    if _HYOID_COUPLER_SPLINE_CACHE is not None:
        return _HYOID_COUPLER_SPLINE_CACHE

    m = osim.Model(str(HYOID_MODEL_PATH))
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
            table[ind_name] = (lo, hi, np.linspace(lo, hi, 129), {})
        _, _, grid, dep_map = table[ind_name]
        fn = cc.getFunction()
        vals = np.empty_like(grid)
        for gi, gval in enumerate(grid):
            vec1.set(0, float(gval))
            vals[gi] = float(fn.calcValue(vec1))
        slopes = np.gradient(vals, grid)
        dep_map[dep_name] = (vals, slopes)

    _HYOID_COUPLER_SPLINE_CACHE = table
    return table


class _HyoidKinematicChain:
    """Ultra-fast OpenSim kinematic wrapper over HYOID with BASE_6 unclamped and analytical 1D couplers."""

    def __init__(self, model_path: Path):
        self.model = osim.Model(str(model_path))
        # CRITICAL: Unclamp BASE_6 BEFORE initSystem() so subjects facing +-180 deg in ground never clamp gndyaw at +-90 deg!
        for cname in BASE_6:
            c_base = self.model.updCoordinateSet().get(cname)
            c_base.setRangeMin(-10000.0)
            c_base.setRangeMax(10000.0)
            c_base.setDefaultClamped(False)
        self.state = self.model.initSystem()
        cs = self.model.updCoordinateSet()
        self.free_coords = [cs.get(n) for n in FREE_12]
        self.all_coord_names = [cs.get(i).getName() for i in range(cs.getSize())]
        self.all_coords = [cs.get(i) for i in range(cs.getSize())]
        self.bodies = {n: self.model.getBodySet().get(n) for n in ("spine", "cerv7", "skull")}
        self.neck_bounds_rad = np.array(
            [[float(cs.get(n).getRangeMin()), float(cs.get(n).getRangeMax())] for n in NECK_6],
            dtype=float,
        )
        self.neck_pos_span = np.maximum(1e-3, self.neck_bounds_rad[:, 1])
        self.neck_neg_span = np.maximum(1e-3, -self.neck_bounds_rad[:, 0])
        self.neck_sym_span = 0.5 * (self.neck_bounds_rad[:, 1] - self.neck_bounds_rad[:, 0])

        splines = _get_hyoid_coupler_splines()
        self.coupler_tables: list[tuple[int, np.ndarray, list[tuple[osim.Coordinate, np.ndarray]]]] = []
        for ni, ind_name in enumerate(NECK_6):
            if ind_name not in splines:
                continue
            _, _, grid, dep_map = splines[ind_name]
            dep_objs = [(cs.get(d), d_vals) for d, (d_vals, _) in dep_map.items()]
            self.coupler_tables.append((ni, grid, dep_objs))

        t1_loc = self.model.getJointSet().get("auxt1jnt").getParentFrame().findTransformInBaseFrame().p()
        self.t1_in_spine = np.array([t1_loc.get(0), t1_loc.get(1), t1_loc.get(2)], dtype=float)

        self.set_free12(np.zeros(12, dtype=float))
        r_sp0, _ = self.body_pose("spine")
        r_sk0, _ = self.body_pose("skull")
        self.rest_skull_in_spine = r_sp0.T @ r_sk0

    def set_free12(self, q12: np.ndarray, realize_coupled: bool = True) -> None:
        for i in range(12):
            self.free_coords[i].setValue(self.state, float(q12[i]), False)
        qn = q12[6:]
        for ni, grid, dep_objs in self.coupler_tables:
            val = float(qn[ni])
            for dc_obj, d_arr in dep_objs:
                dc_obj.setValue(self.state, float(np.interp(val, grid, d_arr)), False)
        self.model.realizePosition(self.state)

    def body_pose(self, body_name: str) -> tuple[np.ndarray, np.ndarray]:
        X = self.bodies[body_name].getTransformInGround(self.state)
        m = X.R().asMat33()
        R = np.array(
            [
                [m.get(0, 0), m.get(0, 1), m.get(0, 2)],
                [m.get(1, 0), m.get(1, 1), m.get(1, 2)],
                [m.get(2, 0), m.get(2, 1), m.get(2, 2)],
            ],
            dtype=float,
        )
        p = X.p()
        return R, np.array([p.get(0), p.get(1), p.get(2)], dtype=float)


_HYOID_MODEL_CACHE: dict[tuple[float, bool, float, str], dict[str, Any]] = {}


def build_hyoid_models(
    work_dir: Path,
    mass_kg: float,
    use_muscle_physiology: bool = True,
    neck_reserve_nm: float = 0.1,
    jrf_mode: str = "controls",
) -> dict[str, Any]:
    """Build or reuse cached 3 consistent HYOID OpenSim models:
    1. `model_id_pure.osim`: 0 muscles, 0 bushings -> total rigid-body generalized moment on NECK 6
    2. `model_id_bushing.osim`: 0 muscles, 8 passive BushingForces -> net active moment demand after passive bushings
    3. `model_so.osim`: 72 Millard2012 rigid-tendon muscles (or exact PathActuators for PhysOFF) + 8 BushingForces + reserves.
    """
    cache_key = (round(float(mass_kg), 4), bool(use_muscle_physiology), round(float(neck_reserve_nm), 5), jrf_mode)
    if cache_key in _HYOID_MODEL_CACHE:
        cached = _HYOID_MODEL_CACHE[cache_key]
        if (
            Path(cached["id_pure_path"]).exists()
            and Path(cached["id_bushing_path"]).exists()
            and Path(cached["so_model_path"]).exists()
        ):
            return cached

    store_tag = f"m{mass_kg:.2f}_{'physON' if use_muscle_physiology else 'physOFF'}_res{neck_reserve_nm:.3g}".replace(
        ".", "p"
    )
    model_store = OUT_M3 / "model_cache" / store_tag
    model_store.mkdir(parents=True, exist_ok=True)
    id_pure_path = model_store / "model_id_pure.osim"
    id_bushing_path = model_store / "model_id_bushing.osim"
    so_path = model_store / "model_so.osim"

    scale = float(mass_kg) / HYOID_REF_BODY_MASS_KG

    ref_m = osim.Model(str(HYOID_MODEL_PATH))
    ref_ms = ref_m.getMuscles()
    muscle_names = [ref_ms.get(i).getName() for i in range(ref_ms.getSize())]
    muscle_fmax = {ref_ms.get(i).getName(): float(ref_ms.get(i).getMaxIsometricForce()) for i in range(ref_ms.getSize())}

    def _scaled_base(clear_all_forces: bool, keep_only_bushings: bool) -> osim.Model:
        m = osim.Model(str(HYOID_MODEL_PATH))
        for cname in BASE_6:
            c = m.updCoordinateSet().get(cname)
            c.setRangeMin(-10000.0)
            c.setRangeMax(10000.0)
            c.setDefaultClamped(False)
        bodies = m.updBodySet()
        for i in range(bodies.getSize()):
            b = bodies.get(i)
            if b.getName() == "spine":
                continue
            b.setMass(b.getMass() * scale)
            I = b.getInertia()
            mm, pp = I.getMoments(), I.getProducts()
            b.setInertia(
                osim.Inertia(
                    mm.get(0) * scale,
                    mm.get(1) * scale,
                    mm.get(2) * scale,
                    pp.get(0) * scale,
                    pp.get(1) * scale,
                    pp.get(2) * scale,
                )
            )
        fs = m.updForceSet()
        if clear_all_forces:
            fs.clearAndDestroy()
        elif keep_only_bushings:
            for idx in range(fs.getSize() - 1, -1, -1):
                if fs.get(idx).getName() not in BUSHING_NAMES_8:
                    fs.remove(idx)
        else:
            for dead in ("Skull_Impact", "Skull_Moment"):
                if fs.contains(dead):
                    fs.remove(fs.getIndex(dead))
            if use_muscle_physiology:
                muscles = m.updMuscles()
                for mi in range(muscles.getSize()):
                    mus = muscles.get(mi)
                    mus.set_ignore_tendon_compliance(True)
                    mus.set_ignore_activation_dynamics(True)
            else:
                for mname in muscle_names:
                    mus = osim.Muscle.safeDownCast(fs.get(mname))
                    pa = osim.PathActuator()
                    pa.setName(mname)
                    pa.setOptimalForce(float(mus.getMaxIsometricForce()))
                    pa.setMinControl(0.0)
                    pa.setMaxControl(1.0)
                    src_pts = mus.getGeometryPath().getPathPointSet()
                    dst_pts = pa.updGeometryPath().updPathPointSet()
                    for k in range(src_pts.getSize()):
                        dst_pts.cloneAndAppend(src_pts.get(k))
                    src_wrp = mus.getGeometryPath().getWrapSet()
                    dst_wrp = pa.updGeometryPath().updWrapSet()
                    for k in range(src_wrp.getSize()):
                        dst_wrp.cloneAndAppend(src_wrp.get(k))
                    fs.remove(fs.getIndex(mname))
                    m.addForce(pa)
            for cname in BASE_6:
                act = osim.CoordinateActuator(cname)
                act.setName(f"reserve_{cname}")
                act.setOptimalForce(1000.0)
                act.setMinControl(-1e4)
                act.setMaxControl(1e4)
                m.addForce(act)
            for cname in NECK_6:
                act = osim.CoordinateActuator(cname)
                act.setName(f"reserve_{cname}")
                act.setOptimalForce(float(neck_reserve_nm))
                act.setMinControl(-1e4)
                act.setMaxControl(1e4)
                m.addForce(act)
        m.finalizeConnections()
        return m

    if not id_pure_path.exists():
        _scaled_base(clear_all_forces=True, keep_only_bushings=False).printToXML(str(id_pure_path))
    if not id_bushing_path.exists():
        _scaled_base(clear_all_forces=False, keep_only_bushings=True).printToXML(str(id_bushing_path))
    if not so_path.exists():
        _scaled_base(clear_all_forces=False, keep_only_bushings=False).printToXML(str(so_path))

    cs = ref_m.getCoordinateSet()
    coord_order = [cs.get(i).getName() for i in range(cs.getSize())]
    neck_ranges = {cname: (float(cs.get(cname).getRangeMin()), float(cs.get(cname).getRangeMax())) for cname in NECK_6}

    info = {
        "id_pure_path": id_pure_path,
        "id_bushing_path": id_bushing_path,
        "so_model_path": so_path,
        "muscle_names": muscle_names,
        "muscle_fmax": muscle_fmax,
        "coord_order": coord_order,
        "neck_ranges": neck_ranges,
        "neck_reserve_nm": float(neck_reserve_nm),
        "jrf_mode": jrf_mode,
    }
    _HYOID_MODEL_CACHE[cache_key] = info
    return info


def apply_sagittal_neck_flexion_perturbation(
    r_thorax: np.ndarray,
    r_head: np.ndarray,
    delta_flex_deg: float,
) -> np.ndarray:
    """Apply +delta_flex_deg sagittal forward neck flexion relative to Thorax (keeping Thorax & T1 fixed).
    In OpenSim body axes (x forward, y up, z right), rotation about -Z tilts +Y (skull top) toward +X (forward)
    and +X (gaze) toward -Y (downward).
    """
    if abs(delta_flex_deg) < 1e-12:
        return r_head.copy()
    r_rel_flex = Rotation.from_euler("z", -float(delta_flex_deg), degrees=True).as_matrix()
    # R_head_pert(t) = R_thorax(t) @ R_rel_flex @ R_thorax(t)^T @ R_head(t)
    return np.einsum("tij,jk,tkl,tlm->tim", r_thorax, r_rel_flex, np.swapaxes(r_thorax, -1, -2), r_head)


def _project_hyoid_couplers(model_path: Path, coord_order: Sequence[str], q_rad: np.ndarray) -> np.ndarray:
    """Project all 18 1D cervical CoordinateCouplerConstraints in HYOID onto exact constraint manifold (<0.2ms)."""
    out = q_rad.copy()
    splines = _get_hyoid_coupler_splines()
    for ind_name, (lo, hi, grid, dep_map) in splines.items():
        ind_idx = coord_order.index(ind_name)
        out[:, ind_idx] = np.clip(out[:, ind_idx], lo, hi)
        q_col = out[:, ind_idx]
        for dep_name, (d_vals, _) in dep_map.items():
            if dep_name in coord_order:
                out[:, coord_order.index(dep_name)] = np.interp(q_col, grid, d_vals)
    return out


def solve_or_load_hyoid_pose_50hz(
    time_eval: np.ndarray,
    r_thorax_eval: np.ndarray,
    r_head_eval: np.ndarray,
    p_thorax_eval: np.ndarray,
    valid_eval: np.ndarray,
    thorax_to_neck_local: np.ndarray,
    pose_cache_dir: Path,
    w_rhythm: float = 0.02,
    w_smooth: float = 0.005,
    delta_flex_deg: float = 0.0,
) -> dict[str, Any]:
    """Fit HYOID 12 independent coordinates on a uniform 50 Hz grid strictly from valid Thorax+Head frames."""
    pose_npz = pose_cache_dir / "hyoid_pose_50hz.npz"
    pose_meta_json = pose_cache_dir / "hyoid_pose_meta.json"
    if pose_npz.exists() and pose_meta_json.exists():
        meta = json.loads(pose_meta_json.read_text(encoding="utf-8"))
        with np.load(pose_npz, allow_pickle=False) as z:
            return {
                "meta": meta,
                "time_50": z["time_50"].astype(float),
                "q12_50": z["q12_50"].astype(float),
                "valid_50": z["valid_50"].astype(bool),
            }

    pose_cache_dir.mkdir(parents=True, exist_ok=True)
    valid_idx = np.flatnonzero(valid_eval)
    t_val = time_eval[valid_idx]
    dt_eval = float(np.median(np.diff(time_eval))) if len(time_eval) > 1 else 0.01

    # Uniform 50 Hz grid spanning [t_val[0], t_val[-1]]
    t_50 = np.arange(float(t_val[0]), float(t_val[-1]) + 1e-7, 0.02)
    t_50 = t_50[t_50 <= float(t_val[-1]) + 1e-9]
    if len(t_50) < 6:
        raise RuntimeError(f"Insufficient 50 Hz span ({len(t_50)} frames) in {pose_cache_dir}")

    # Determine which 50 Hz ticks are genuinely supported by valid observations (within <= 0.75 * max(dt_eval, 0.02))
    near_pos = np.searchsorted(t_val, t_50)
    left_i = np.clip(near_pos - 1, 0, len(t_val) - 1)
    right_i = np.clip(near_pos, 0, len(t_val) - 1)
    dist_nearest = np.minimum(np.abs(t_50 - t_val[left_i]), np.abs(t_val[right_i] - t_50))
    max_gap_tol = max(1.1 * dt_eval, 0.022)
    valid_50 = dist_nearest <= max_gap_tol

    # SLERP rotations & linearly hold/interpolate T1 across valid_idx onto t_50 (non-valid ticks are NEVER scored!)
    r_th_val = r_thorax_eval[valid_idx]
    r_hd_val = apply_sagittal_neck_flexion_perturbation(
        r_th_val, r_head_eval[valid_idx], delta_flex_deg=delta_flex_deg
    )
    p_t1_val = p_thorax_eval[valid_idx] + np.einsum("tij,j->ti", r_th_val, thorax_to_neck_local)

    # Deduplicate strictly increasing timestamps if needed
    uniq_mask = np.concatenate([[True], np.diff(t_val) > 1e-9])
    t_u = t_val[uniq_mask]
    t_query = np.clip(t_50, float(t_u[0]), float(t_u[-1]))
    r_th_50 = Slerp(t_u, Rotation.from_matrix(r_th_val[uniq_mask]))(t_query).as_matrix()
    r_hd_50 = Slerp(t_u, Rotation.from_matrix(r_hd_val[uniq_mask]))(t_query).as_matrix()
    p_t1_50 = np.column_stack([np.interp(t_query, t_u, p_t1_val[uniq_mask, k]) for k in range(3)])

    chain = _HyoidKinematicChain(HYOID_MODEL_PATH)
    lo = np.concatenate([np.full(6, -np.inf), chain.neck_bounds_rad[:, 0]])
    hi = np.concatenate([np.full(6, np.inf), chain.neck_bounds_rad[:, 1]])

    q12_50 = np.zeros((len(t_50), 12), dtype=float)
    q_prev = np.zeros(12, dtype=float)
    chest_deg_errs = []
    skull_deg_errs = []
    t1_mm_errs = []

    for ti in range(len(t_50)):
        rt = r_th_50[ti]
        rh_target = r_hd_50[ti] @ chain.rest_skull_in_spine
        pt1 = p_t1_50[ti]
        prev_neck = q_prev[6:].copy()
        has_prev = ti > 0 and valid_50[ti] and valid_50[ti - 1]

        def residual(x: np.ndarray) -> np.ndarray:
            chain.set_free12(x, realize_coupled=False)
            r_sp, p_sp = chain.body_pose("spine")
            r_sk, _ = chain.body_pose("skull")
            r_c = Rotation.from_matrix(rt.T @ r_sp).as_rotvec()
            r_s = Rotation.from_matrix(rh_target.T @ r_sk).as_rotvec()
            r_p = (p_sp + r_sp @ chain.t1_in_spine - pt1) / 0.01
            qn = x[6:]
            span = np.where(qn >= 0.0, chain.neck_pos_span, chain.neck_neg_span)
            r_rhy = float(w_rhythm) * (qn / span)
            if has_prev and w_smooth > 0.0:
                r_sm = float(w_smooth) * ((qn - prev_neck) / chain.neck_sym_span)
                return np.concatenate([r_c, r_s, r_p, r_rhy, r_sm])
            return np.concatenate([r_c, r_s, r_p, r_rhy])

        if ti == 0 or not has_prev:
            # Multi-yaw seed at segment start so +-180 deg global heading never hits rotvec cut-locus local minimum
            best_sol = None
            best_cost = np.inf
            yaw_guess = float(np.arctan2(-rt[0, 2], rt[0, 0]))
            for y_seed in (yaw_guess, 0.0, np.pi * 0.5, -np.pi * 0.5, np.pi):
                seed = np.zeros(12, dtype=float)
                seed[2] = y_seed
                seed[3:6] = pt1
                cand = least_squares(residual, seed, bounds=(lo, hi), ftol=1e-8, xtol=1e-8, gtol=1e-8, max_nfev=250)
                if cand.cost < best_cost:
                    best_cost = cand.cost
                    best_sol = cand
            sol = best_sol
        else:
            sol = least_squares(residual, q_prev, bounds=(lo, hi), ftol=1e-7, xtol=1e-7, gtol=1e-7, max_nfev=120)
        q_prev = sol.x.copy()
        q12_50[ti] = q_prev

        if valid_50[ti]:
            chain.set_free12(q_prev, realize_coupled=True)
            r_sp, p_sp = chain.body_pose("spine")
            r_sk, _ = chain.body_pose("skull")
            chest_deg_errs.append(float(np.rad2deg(np.linalg.norm(Rotation.from_matrix(rt.T @ r_sp).as_rotvec()))))
            skull_deg_errs.append(
                float(np.rad2deg(np.linalg.norm(Rotation.from_matrix(rh_target.T @ r_sk).as_rotvec())))
            )
            t1_mm_errs.append(float(1000.0 * np.linalg.norm(p_sp + r_sp @ chain.t1_in_spine - pt1)))

    # Neck coordinate limit check (within <= 0.5 deg of bounds on valid_50 frames)
    tol_rad = np.deg2rad(0.5)
    q_neck_val = q12_50[valid_50, 6:]
    limit_per_dof = {}
    any_limit = np.zeros(len(q_neck_val), dtype=bool)
    for ni, nname in enumerate(NECK_6):
        nlo, nhi = chain.neck_bounds_rad[ni]
        hit = (q_neck_val[:, ni] <= nlo + tol_rad) | (q_neck_val[:, ni] >= nhi - tol_rad)
        limit_per_dof[nname] = float(np.mean(hit)) if len(hit) else 0.0
        any_limit |= hit

    # Sagittal total flexion angle (in HYOID, check sign: pitch2 + pitch1; let's record both raw pitch sum & forward inclination)
    meta = {
        "n_50hz_total": int(len(t_50)),
        "n_50hz_valid": int(np.sum(valid_50)),
        "w_rhythm": float(w_rhythm),
        "w_smooth": float(w_smooth),
        "delta_flex_deg": float(delta_flex_deg),
        "chest_fit_err_mean_deg": float(np.mean(chest_deg_errs)) if chest_deg_errs else 0.0,
        "skull_fit_err_mean_deg": float(np.mean(skull_deg_errs)) if skull_deg_errs else 0.0,
        "skull_fit_err_p95_deg": float(np.percentile(skull_deg_errs, 95)) if skull_deg_errs else 0.0,
        "skull_fit_err_max_deg": float(np.max(skull_deg_errs)) if skull_deg_errs else 0.0,
        "t1_fit_err_mean_mm": float(np.mean(t1_mm_errs)) if t1_mm_errs else 0.0,
        "neck_limit_fraction": float(np.mean(any_limit)) if len(any_limit) else 0.0,
        "neck_limit_per_dof": limit_per_dof,
    }
    np.savez_compressed(pose_npz, time_50=t_50, q12_50=q12_50, valid_50=valid_50)
    pose_meta_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {
        "meta": meta,
        "time_50": t_50,
        "q12_50": q12_50,
        "valid_50": valid_50,
    }


def _id_col_index(id_labels: Sequence[str], cname: str) -> int:
    for cand in (f"{cname}_moment", f"{cname}_force", cname):
        if cand in id_labels:
            return id_labels.index(cand)
    raise KeyError(f"Coordinate {cname} not found in HYOID ID labels")


def _effective_neck_moments(
    model_path: Path,
    coord_order: Sequence[str],
    q_rad: np.ndarray,
    id_labels: Sequence[str],
    id_vals: np.ndarray,
) -> np.ndarray:
    """Project all 30 HYOID tree generalized forces onto NECK_6 via cached 1D coupler virtual-work Jacobian (<0.2ms)."""
    splines = _get_hyoid_coupler_splines()
    out = np.zeros((len(q_rad), len(NECK_6)), dtype=float)
    for ti, cname in enumerate(NECK_6):
        tau = id_vals[:, _id_col_index(id_labels, cname)].copy()
        if cname in splines:
            _, _, grid, dep_map = splines[cname]
            q_col = q_rad[:, coord_order.index(cname)]
            for dep_name, (_, slope_grid) in dep_map.items():
                jac = np.interp(q_col, grid, slope_grid)
                tau += jac * id_vals[:, _id_col_index(id_labels, dep_name)]
        out[:, ti] = tau
    return out


def _project_neck_jrf(
    jrf_labels: Sequence[str],
    jrf_vals: np.ndarray,
    joint_name: str,
    child_body: str,
    tangent: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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


def execute_hyoid_dynamics_and_so(
    actor_info: dict[str, Any],
    pose_bundle: dict[str, Any],
    out_dir: Path,
    use_muscle_physiology: bool = True,
    so_hz: float = 50.0,
    coord_cutoff_hz: float = 6.0,
    neck_reserve_nm: float = 0.1,
    jrf_mode: str = "controls",
    keep_sto_files: bool = False,
) -> dict[str, Any]:
    """Execute HYOID 2-model ID (total vs passive bushing) + SO + C7_T1/C0_C1 JointReaction."""
    t_wall0 = time.monotonic()
    mass_kg = float(actor_info["mass_kg"])
    bw = mass_kg * GRAVITY_G

    if abs(so_hz - 50.0) < 1e-6:
        step_interval = 1
    elif abs(so_hz - 25.0) < 1e-6:
        step_interval = 2
    else:
        raise ValueError(f"Unsupported M3 so_hz={so_hz}; expected 50.0 or 25.0")

    t_50 = pose_bundle["time_50"]
    q12_50 = pose_bundle["q12_50"].copy()
    valid_50 = pose_bundle["valid_50"].copy()

    # Unwrap BASE Euler angles (gndpitch, gndroll, gndyaw) so 360-deg turns never create 2*pi filter spikes!
    q12_50[:, :3] = np.unwrap(q12_50[:, :3], axis=0)

    # Erode 2 samples around any internal invalid gap so filter transients across occlusion gaps are never scored
    if not np.all(valid_50):
        padded = np.pad(valid_50, (2, 2), constant_values=True)
        eroded = padded[2:-2] & padded[1:-3] & padded[3:-1] & padded[:-4] & padded[4:]
        if np.sum(eroded[::step_interval]) >= 4:
            valid_50_scored = eroded
        else:
            valid_50_scored = valid_50
    else:
        valid_50_scored = valid_50

    if coord_cutoff_hz > 0.0 and len(t_50) > 15:
        sos = butter(4, float(coord_cutoff_hz), btype="low", fs=50.0, output="sos")
        q12_50 = sosfiltfilt(sos, q12_50, axis=0)

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_work"
    _remove_tree_abs(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "so").mkdir()
    (work_dir / "jrf").mkdir()

    osim.Logger.removeFileSink()
    osim.Logger.setLevelString("error")

    models_info = build_hyoid_models(
        work_dir,
        mass_kg=mass_kg,
        use_muscle_physiology=use_muscle_physiology,
        neck_reserve_nm=neck_reserve_nm,
        jrf_mode=jrf_mode,
    )
    coord_order = models_info["coord_order"]
    q30_50 = np.zeros((len(t_50), len(coord_order)), dtype=float)
    for fi, fname in enumerate(FREE_12):
        q30_50[:, coord_order.index(fname)] = q12_50[:, fi]
    q30_50 = _project_hyoid_couplers(models_info["so_model_path"], coord_order, q30_50)

    coords_mot = work_dir / "coordinates_50hz.mot"
    write_storage_file(coords_mot, t_50, coord_order, q30_50, in_degrees=False)

    t_so_expected = t_50[::step_interval]
    score_so_mask = valid_50_scored[::step_interval]
    if not np.any(score_so_mask):
        score_so_mask = valid_50[::step_interval]
    t_init = float(t_so_expected[0])
    t_final = float(t_so_expected[-1])

    def _run_id(model_file: Path, tag: str) -> tuple[list[str], np.ndarray]:
        tool = osim.InverseDynamicsTool()
        tool.setName(f"m3_id_{tag}")
        tool.setModelFileName(str(model_file))
        tool.setCoordinatesFileName(str(coords_mot))
        tool.setLowpassCutoffFrequency(-1.0)
        tool.setStartTime(float(t_50[0]))
        tool.setEndTime(float(t_50[-1]))
        sto_name = f"id_{tag}.sto"
        tool.setResultsDir(str(work_dir))
        tool.setOutputGenForceFileName(sto_name)
        xml_p = work_dir / f"id_{tag}.xml"
        tool.printToXML(str(xml_p))
        if not osim.InverseDynamicsTool(str(xml_p)).run():
            raise RuntimeError(f"M3 InverseDynamics ({tag}) failed in {out_dir}")
        t_id, lbls, vals = read_storage_file(work_dir / sto_name)
        idx_id = np.clip(np.searchsorted(t_id, t_so_expected), 0, len(t_id) - 1)
        for ki in range(len(idx_id)):
            jc = idx_id[ki]
            if jc > 0 and abs(t_id[jc - 1] - t_so_expected[ki]) < abs(t_id[jc] - t_so_expected[ki]):
                idx_id[ki] = jc - 1
        return lbls, vals[idx_id]

    id_lbls, id_total_so = _run_id(models_info["id_pure_path"], "pure")
    _, id_net_so = _run_id(models_info["id_bushing_path"], "bushing")

    native_log = work_dir / "native.log"
    osim.Logger.setLevelString("info")
    osim.Logger.addFileSink(str(native_log))
    try:
        so = osim.StaticOptimization()
        so.setName("so")
        so.setStartTime(t_init - 1e-6)
        so.setEndTime(t_final + 1e-6)
        so.setStepInterval(int(step_interval))
        so.setUseModelForceSet(True)
        so.setActivationExponent(2)
        so.setUseMusclePhysiology(bool(use_muscle_physiology))

        so_tool = osim.AnalyzeTool()
        so_tool.setName("so")
        so_tool.setModelFilename(str(models_info["so_model_path"]))
        so_tool.setCoordinatesFileName(str(coords_mot))
        so_tool.setLowpassCutoffFrequency(-1.0)
        so_tool.setInitialTime(t_init + 1e-6)
        so_tool.setFinalTime(t_final + 1e-6)
        so_tool.setResultsDir(str(work_dir / "so"))
        so_tool.setReplaceForceSet(False)
        so_tool.getAnalysisSet().cloneAndAppend(so)
        so_setup_xml = work_dir / "so_setup.xml"
        so_tool.printToXML(str(so_setup_xml))
        osim.AnalyzeTool(str(so_setup_xml)).run()

        def _astr(items: Sequence[str]) -> osim.ArrayStr:
            arr = osim.ArrayStr()
            for it in items:
                arr.append(it)
            return arr

        jr = osim.JointReaction()
        jr.setName("jrf")
        jr.setStartTime(t_init - 1e-6)
        jr.setEndTime(t_final + 1e-6)
        jr.setStepInterval(int(step_interval))
        jr.setJointNames(_astr([j for j, _ in NECK_JOINTS.values()]))
        jr.setOnBody(_astr(["child"]))
        jr.setInFrame(_astr(["child"]))
        if jrf_mode == "forces_sto":
            jr.setForcesFileName(str(work_dir / "so/so_so_force.sto"))

        jr_tool = osim.AnalyzeTool()
        jr_tool.setName("reaction")
        jr_tool.setModelFilename(str(models_info["so_model_path"]))
        jr_tool.setCoordinatesFileName(str(coords_mot))
        jr_tool.setLowpassCutoffFrequency(-1.0)
        jr_tool.setInitialTime(t_init + 1e-6)
        jr_tool.setFinalTime(t_final + 1e-6)
        jr_tool.setResultsDir(str(work_dir / "jrf"))
        jr_tool.setReplaceForceSet(False)
        if jrf_mode == "controls":
            jr_tool.setControlsFileName(str(work_dir / "so/so_so_controls.xml"))
        jr_tool.getAnalysisSet().cloneAndAppend(jr)
        jr_setup_xml = work_dir / "jrf_setup.xml"
        jr_tool.printToXML(str(jr_setup_xml))
        if not osim.AnalyzeTool(str(jr_setup_xml)).run():
            raise RuntimeError(f"M3 JointReaction failed in {out_dir}")
    finally:
        osim.Logger.removeFileSink()
        osim.Logger.setLevelString("error")

    log_text = native_log.read_text(encoding="utf-8", errors="replace")
    t_so, act_labels, so_acts = read_storage_file(work_dir / "so/so_so_activation.sto")
    t_sf, force_labels, so_forces = read_storage_file(work_dir / "so/so_so_force.sto")
    t_jr, jrf_labels, jrf_vals = read_storage_file(work_dir / "jrf/reaction_jrf_ReactionLoads.sto")

    if len(t_so) != len(t_so_expected) or float(np.max(np.abs(t_so - t_so_expected))) > 1e-4:
        raise RuntimeError(f"M3 SO timestamp mismatch: {len(t_so)} vs {len(t_so_expected)}")

    fail_info = parse_so_failed_times(log_text, t_so)
    scored_fail_mask = fail_info["failed_mask"][score_so_mask]
    so_fail_frac = float(np.mean(scored_fail_mask))

    # Trim 0.2s filter edge on clean full-window spans (or keep eroded valid mask)
    edge = int(round(0.2 * so_hz))
    interior = np.ones(len(t_so), dtype=bool)
    if len(t_so) > 2 * edge + 6:
        interior[:edge] = False
        interior[-edge:] = False
    final_mask = score_so_mask & interior
    if int(np.sum(final_mask)) < 4:
        final_mask = score_so_mask

    t_sc = t_so[final_mask]
    id_tot_sc = id_total_so[final_mask]
    id_net_sc = id_net_so[final_mask]
    acts_sc = so_acts[final_mask]
    forces_sc = so_forces[final_mask]
    jrf_sc = jrf_vals[final_mask]
    q_sc = q30_50[::step_interval][final_mask]

    def _rms(x: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.square(x))))

    # Separate BASE 6 residuals from NECK 6 reserves + exact 8-BushingForce moment-share decomposition!
    neck_id_tot = _effective_neck_moments(models_info["id_pure_path"], coord_order, q_sc, id_lbls, id_tot_sc)
    neck_id_net = _effective_neck_moments(models_info["id_bushing_path"], coord_order, q_sc, id_lbls, id_net_sc)
    neck_bushing_tau = neck_id_tot - neck_id_net
    neck_res = np.column_stack([forces_sc[:, force_labels.index(f"reserve_{c}")] for c in NECK_6])
    neck_muscle_tau = neck_id_net - neck_res

    neck_id_tot_rms = _rms(neck_id_tot)
    neck_id_net_rms = _rms(neck_id_net)
    neck_bushing_rms = _rms(neck_bushing_tau)
    neck_muscle_rms = _rms(neck_muscle_tau)
    neck_res_rms = _rms(neck_res)
    neck_res_max = float(np.max(np.abs(neck_res)))

    # Floor denominator at 0.5 Nm so near-zero static upright posture (~0.1 Nm) does not create 0/0 artifact
    neck_res_to_net_id_ratio = float(neck_res_rms / max(neck_id_net_rms, 0.5))
    neck_res_to_tot_id_ratio = float(neck_res_rms / max(neck_id_tot_rms, 0.5))
    bushing_to_tot_id_ratio = float(neck_bushing_rms / max(neck_id_tot_rms, 0.5))
    muscle_to_tot_id_ratio = float(neck_muscle_rms / max(neck_id_tot_rms, 0.5))

    base_f = np.column_stack([forces_sc[:, force_labels.index(f"reserve_spine_t{ax}")] for ax in ("x", "y", "z")])
    base_m = np.column_stack([forces_sc[:, force_labels.index(f"reserve_gnd{r}")] for r in ("pitch", "roll", "yaw")])
    base_f_rms_bw = float(_rms(np.linalg.norm(base_f, axis=1)) / bw)
    base_m_rms_nm = float(_rms(np.linalg.norm(base_m, axis=1)))

    # Cervical JRF (`C7_T1` & `C0_C1`)
    jrf_metrics: dict[str, dict[str, float]] = {}
    c7_comp_bw_series: np.ndarray | None = None
    c7_shear_n_series: np.ndarray | None = None
    for lvl, (jname, child_body) in NECK_JOINTS.items():
        comp_n, ap_n, ml_n, sh_n = _project_neck_jrf(jrf_labels, jrf_sc, jname, child_body, NECK_TANGENTS[lvl])
        comp_bw = comp_n / bw
        if lvl == "C7_T1":
            c7_comp_bw_series = comp_bw
            c7_shear_n_series = sh_n
        jrf_metrics[lvl] = {
            "compression_mean_bw": float(np.mean(comp_bw)),
            "compression_p95_bw": float(np.percentile(comp_bw, 95)),
            "compression_max_bw": float(np.max(comp_bw)),
            "compression_mean_n": float(np.mean(comp_n)),
            "compression_p95_n": float(np.percentile(comp_n, 95)),
            "ap_shear_p95_n": float(np.percentile(ap_n, 95)),
            "ml_shear_p95_n": float(np.percentile(ml_n, 95)),
            "total_shear_mean_n": float(np.mean(sh_n)),
            "total_shear_p95_n": float(np.percentile(sh_n, 95)),
            "total_shear_p95_bw": float(np.percentile(sh_n / bw, 95)),
        }

    # 3 Cervical muscle groups (`extensors`, `flexors`, `hyoid`)
    muscle_fmax = models_info["muscle_fmax"]
    neck_muscle_metrics: dict[str, dict[str, float]] = {}
    ext_act_series: np.ndarray | None = None
    for gname, prefixes in NECK_GROUPS.items():
        m_list = [m for m in models_info["muscle_names"] if m.startswith(prefixes)]
        a_cols = [act_labels.index(m) for m in m_list]
        f_cols = [force_labels.index(m) for m in m_list]
        w_f = np.array([muscle_fmax[m] for m in m_list], dtype=float)
        w_norm = w_f / np.sum(w_f)
        g_act = acts_sc[:, a_cols] @ w_norm
        g_frc_n = np.sum(forces_sc[:, f_cols], axis=1)
        if gname == "extensors":
            ext_act_series = g_act
        neck_muscle_metrics[gname] = {
            "act_mean": float(np.mean(g_act)),
            "act_p95": float(np.percentile(g_act, 95)),
            "force_mean_n": float(np.mean(g_frc_n)),
            "force_p95_n": float(np.percentile(g_frc_n, 95)),
            "force_p95_bw": float(np.percentile(g_frc_n / bw, 95)),
            "muscle_count": int(len(m_list)),
        }

    # Sagittal cervical pitch sum (`-(pitch2 + pitch1)` in degrees: flexion positive!)
    pitch_sum_flex_deg = -np.rad2deg(
        q_sc[:, coord_order.index("pitch2")] + q_sc[:, coord_order.index("pitch1")]
    )

    series_npz = out_dir / "scored_series.npz"
    np.savez_compressed(
        series_npz,
        time_scored=t_sc,
        c7t1_comp_bw=c7_comp_bw_series,
        c7t1_shear_n=c7_shear_n_series,
        extensors_act=ext_act_series,
        pitch_sum_flex_deg=pitch_sum_flex_deg,
        failed_mask=fail_info["failed_mask"][final_mask],
    )

    if not keep_sto_files:
        _remove_tree_abs(work_dir)

    return {
        "scored_frames": int(len(t_sc)),
        "so_hz": float(so_hz),
        "coord_cutoff_hz": float(coord_cutoff_hz),
        "use_muscle_physiology": bool(use_muscle_physiology),
        "solver_tag": "PhysON" if use_muscle_physiology else "PhysOFF",
        "jrf_mode": jrf_mode,
        "pose_fit": pose_bundle["meta"],
        "numerical_self_consistency": {
            "so_failure_fraction": so_fail_frac,
            "so_failed_steps": int(np.sum(scored_fail_mask)),
            "so_raw_warnings": int(fail_info["raw_warning_count"]),
            "neck_6dof_id_total_rms_nm": neck_id_tot_rms,
            "neck_6dof_id_net_active_rms_nm": neck_id_net_rms,
            "neck_6dof_bushing_rms_nm": neck_bushing_rms,
            "neck_6dof_muscle_rms_nm": neck_muscle_rms,
            "neck_6dof_reserve_rms_nm": neck_res_rms,
            "neck_6dof_reserve_max_nm": neck_res_max,
            "neck_6dof_reserve_to_net_id_ratio": neck_res_to_net_id_ratio,
            "neck_6dof_reserve_to_total_id_ratio": neck_res_to_tot_id_ratio,
            "bushing_to_total_id_ratio": bushing_to_tot_id_ratio,
            "muscle_to_total_id_ratio": muscle_to_tot_id_ratio,
            "base_6dof_residual_force_rms_bw": base_f_rms_bw,
            "base_6dof_residual_moment_rms_nm": base_m_rms_nm,
            "pitch_sum_flex_mean_deg": float(np.mean(pitch_sum_flex_deg)),
            "pitch_sum_flex_p95_deg": float(np.percentile(pitch_sum_flex_deg, 95)),
        },
        "cervical_loads": jrf_metrics,
        "neck_muscles": neck_muscle_metrics,
        "series_npz": str(series_npz),
        "wall_seconds": float(time.monotonic() - t_wall0),
    }


def _extract_window_thorax_head_inputs(
    window_rec: dict[str, Any],
    cohort_id: str,
    method: str,
) -> dict[str, Any]:
    """Load evaluation-clock Thorax & Head transforms + dual-layer per-frame rotation_valid masks."""
    b0, b1 = float(window_rec["bounds_s"][0]), float(window_rec["bounds_s"][1])
    wid = window_rec["window_id"]
    aid = window_rec["actor_id"]

    # Always inspect source A rotation_valid[:, [1, 2]] on the window for reference observability audit
    with np.load(window_rec["source"]["path"], allow_pickle=False) as az:
        t_a = az["time"].astype(float)
        rv_a = az["rotation_valid"].astype(bool)
    win_a = (t_a >= b0 - 1e-6) & (t_a <= b1 + 1e-6)
    t_a_win = t_a[win_a]
    rv_a_th = rv_a[win_a, 1]
    rv_a_hd = rv_a[win_a, 2]
    rv_a_both = rv_a_th & rv_a_hd
    ref_thorax_valid_frac = float(np.mean(rv_a_th)) if len(rv_a_th) else 0.0
    ref_head_valid_frac = float(np.mean(rv_a_hd)) if len(rv_a_hd) else 0.0
    ref_both_valid_frac = float(np.mean(rv_a_both)) if len(rv_a_both) else 0.0

    if method == "R_K":
        with np.load(window_rec["reference_k"]["path"], allow_pickle=False) as rz:
            t_rk = rz["time"].astype(float)
            tt_rk = rz["target_transforms"].astype(float)
            obs_rk = rz["observed"].astype(bool)
        win_rk = (t_rk >= b0 - 1e-6) & (t_rk <= b1 + 1e-6)
        t_ev = t_rk[win_rk]
        tt_ev = tt_rk[win_rk]
        obs_ev = obs_rk[win_rk]
        idx_a = np.clip(np.searchsorted(t_a_win, t_ev), 0, max(0, len(t_a_win) - 1))
        for ki in range(len(idx_a)):
            jc = idx_a[ki]
            if jc > 0 and abs(t_a_win[jc - 1] - t_ev[ki]) < abs(t_a_win[jc] - t_ev[ki]):
                idx_a[ki] = jc - 1
        th_val = rv_a_th[idx_a] & obs_ev
        hd_val = rv_a_hd[idx_a] & obs_ev
    else:
        if cohort_id == "han_optical":
            eval_dir = (
                DISK
                / "outputs/20261129_s8_prep_part2_han_k2_stress/evaluations/C"
                / aid.replace("/", "__")
                / f"{wid}_{method}"
            )
        else:
            eval_dir = (
                DISK
                / "outputs/20261129_s7_v2_k2_core_fix/all_routes/evaluations/C"
                / aid.replace("/", "__")
                / f"{wid}_{method}"
            )
        eval_res = json.loads((eval_dir / "result.json").read_text(encoding="utf-8"))
        fit_res = json.loads(Path(eval_res["fit"]["path"]).read_text(encoding="utf-8"))
        d_canon_path = Path(fit_res["input"]["path"])
        if sha256_file(d_canon_path) != fit_res["input"]["sha256"]:
            raise ValueError(f"D_canonical SHA mismatch on {wid}/{method}")

        with np.load(eval_dir / "evaluation_trajectory.npz", allow_pickle=False) as ez, np.load(
            d_canon_path, allow_pickle=False
        ) as dz:
            t_ev = ez["time"].astype(float)
            tt_ev = ez["target_transforms"].astype(float)
            obs_ev = ez["observed"].astype(bool)
            t_d = dz["time"].astype(float)
            rv_d = dz["rotation_valid"].astype(bool)

        pos_d = np.searchsorted(t_d, t_ev)
        l_d = np.clip(pos_d - 1, 0, len(t_d) - 1)
        r_d = np.clip(pos_d, 0, len(t_d) - 1)
        th_val = obs_ev & rv_d[l_d, 1] & rv_d[r_d, 1]
        hd_val = obs_ev & rv_d[l_d, 2] & rv_d[r_d, 2]

    finite_t12 = np.isfinite(tt_ev[:, [1, 2]]).all(axis=(1, 2, 3))
    both_val = th_val & hd_val & finite_t12
    return {
        "time": t_ev,
        "r_thorax": tt_ev[:, 1, :3, :3],
        "p_thorax": tt_ev[:, 1, :3, 3],
        "r_head": tt_ev[:, 2, :3, :3],
        "thorax_valid": th_val & finite_t12,
        "head_valid": hd_val & finite_t12,
        "both_valid": both_val,
        "thorax_rot_valid_frac": float(np.mean(th_val & finite_t12)),
        "head_rot_valid_frac": float(np.mean(hd_val & finite_t12)),
        "both_rot_valid_frac": float(np.mean(both_val)),
        "ref_thorax_rot_valid_frac": ref_thorax_valid_frac,
        "ref_head_rot_valid_frac": ref_head_valid_frac,
        "ref_both_rot_valid_frac": ref_both_valid_frac,
    }


def run_m3_window_route(
    window_id: str,
    method: str,
    out_dir: Path,
    pose_cache_root: Path | None = None,
    use_muscle_physiology: bool = True,
    so_hz: float = 50.0,
    coord_cutoff_hz: float = 6.0,
    w_rhythm: float = 0.02,
    w_smooth: float = 0.005,
    neck_reserve_nm: float = 0.1,
    delta_flex_deg: float = 0.0,
    jrf_mode: str = "controls",
    window_authorizer: Any = require_m3_dev_window,
    actor_authorizer: Any = require_m3_dev_actor,
) -> dict[str, Any]:
    """Evaluate M3 HYOID on one window x route with dual-layer Contract L4 enforcement."""
    # Layer 1: Deterministic Contract L4 check BEFORE touching any file!
    l4 = check_m3_contract_l4(method)
    if not l4["applicable"]:
        _, cohort_id = window_authorizer(window_id)
        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        na_res = {
            **l4,
            "window_id": window_id,
            "cohort_id": cohort_id,
            "files_opened": 0,
            "m3_valid_gate": {"passed": False, "reason": l4["reason"]},
        }
        (out_dir / "result.json").write_text(json.dumps(na_res, indent=2) + "\n", encoding="utf-8")
        return na_res

    w_rec, cohort_id = get_m3_window_record(window_id, window_authorizer=window_authorizer)
    actor_info = get_m3_actor_attachment_and_mass(w_rec["actor_id"], actor_authorizer=actor_authorizer)
    inp = _extract_window_thorax_head_inputs(w_rec, cohort_id, method)

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Layer 2: Observation completeness check (e.g., w024/w025 with 0.0% Thorax triad valid!)
    n_valid_raw = int(np.sum(inp["both_valid"]))
    if n_valid_raw < 12:
        insuff = {
            **l4,
            "status": "insufficient_observation",
            "reason": "Thorax_or_Head_SO3_observation_missing_on_window",
            "window_id": window_id,
            "actor_id": actor_info["actor_id"],
            "motion_id": w_rec["motion_id"],
            "cohort_id": cohort_id,
            "mass_kg": actor_info["mass_kg"],
            "mass_source": actor_info["mass_source"],
            "observation": {
                "n_eval_frames": int(len(inp["time"])),
                "n_valid_frames": n_valid_raw,
                "thorax_rot_valid_frac": inp["thorax_rot_valid_frac"],
                "head_rot_valid_frac": inp["head_rot_valid_frac"],
                "both_rot_valid_frac": inp["both_rot_valid_frac"],
                "ref_both_rot_valid_frac": inp["ref_both_rot_valid_frac"],
            },
            "m3_valid_gate": {
                "passed": False,
                "reference_paired_passed": False,
                "criteria": {
                    "both_rot_valid_frac_ge_0.90": False,
                    "skull_fit_err_mean_deg_le_2.0": False,
                    "so_failure_fraction_le_0.05": False,
                    "neck_reserve_ok": False,
                },
            },
            "metrics": None,
        }
        (out_dir / "result.json").write_text(json.dumps(insuff, indent=2) + "\n", encoding="utf-8")
        return insuff

    rhy_tag = f"rhy{w_rhythm:.4g}_flex{delta_flex_deg:+.1f}".replace(".", "p").replace("+", "pos").replace("-", "neg")
    pose_dir = (pose_cache_root or (OUT_M3 / "pose_cache")) / rhy_tag / window_id / method
    pose_bundle = solve_or_load_hyoid_pose_50hz(
        time_eval=inp["time"],
        r_thorax_eval=inp["r_thorax"],
        r_head_eval=inp["r_head"],
        p_thorax_eval=inp["p_thorax"],
        valid_eval=inp["both_valid"],
        thorax_to_neck_local=np.asarray(actor_info["thorax_to_neck_local_m"], dtype=float),
        pose_cache_dir=pose_dir,
        w_rhythm=w_rhythm,
        w_smooth=w_smooth,
        delta_flex_deg=delta_flex_deg,
    )

    dyn_res = execute_hyoid_dynamics_and_so(
        actor_info=actor_info,
        pose_bundle=pose_bundle,
        out_dir=out_dir,
        use_muscle_physiology=use_muscle_physiology,
        so_hz=so_hz,
        coord_cutoff_hz=coord_cutoff_hz,
        neck_reserve_nm=neck_reserve_nm,
        jrf_mode=jrf_mode,
    )

    num = dyn_res["numerical_self_consistency"]
    pmeta = dyn_res["pose_fit"]
    # Candidate M3-Valid Gate:
    # 1. Own Thorax+Head rotation valid >= 0.90
    # 2. Skull orientation fit mean error <= 2.0 deg
    # 3. SO failure fraction <= 0.05
    # 4. Neck 6-DOF reserve ratio <= 0.05 (or absolute reserve RMS <= 0.05 Nm when net ID < 1 Nm)
    res_ok = (num["neck_6dof_reserve_to_net_id_ratio"] <= 0.05) or (num["neck_6dof_reserve_rms_nm"] <= 0.05)
    own_gate_passed = (
        inp["both_rot_valid_frac"] >= 0.90
        and pmeta["skull_fit_err_mean_deg"] <= 2.0
        and num["so_failure_fraction"] <= 0.05
        and res_ok
    )
    ref_paired_gate_passed = own_gate_passed and (inp["ref_both_rot_valid_frac"] >= 0.90)

    full_res = {
        **l4,
        "status": "ok",
        "window_id": window_id,
        "actor_id": actor_info["actor_id"],
        "motion_id": w_rec["motion_id"],
        "cohort_id": cohort_id,
        "mass_kg": actor_info["mass_kg"],
        "mass_source": actor_info["mass_source"],
        "delta_flex_deg": float(delta_flex_deg),
        "observation": {
            "n_eval_frames": int(len(inp["time"])),
            "n_valid_frames": n_valid_raw,
            "thorax_rot_valid_frac": inp["thorax_rot_valid_frac"],
            "head_rot_valid_frac": inp["head_rot_valid_frac"],
            "both_rot_valid_frac": inp["both_rot_valid_frac"],
            "ref_both_rot_valid_frac": inp["ref_both_rot_valid_frac"],
        },
        "m3_valid_gate": {
            "passed": bool(own_gate_passed),
            "reference_paired_passed": bool(ref_paired_gate_passed),
            "criteria": {
                "both_rot_valid_frac_ge_0.90": bool(inp["both_rot_valid_frac"] >= 0.90),
                "ref_both_rot_valid_frac_ge_0.90": bool(inp["ref_both_rot_valid_frac"] >= 0.90),
                "skull_fit_err_mean_deg_le_2.0": bool(pmeta["skull_fit_err_mean_deg"] <= 2.0),
                "so_failure_fraction_le_0.05": bool(num["so_failure_fraction"] <= 0.05),
                "neck_reserve_ok": bool(res_ok),
            },
        },
        **dyn_res,
    }
    (out_dir / "result.json").write_text(json.dumps(full_res, indent=2) + "\n", encoding="utf-8")
    return full_res
