"""Dedicated M1 OpenSim solver for OpenCap full-body Rajagopal/Lai-Arnold 80-muscle models.

Does NOT modify frozen utils/motiogen/biomech.py or s9_load_native.py.
Explicitly separates:
  - 6 pelvis residual actuators (1000 N / Nm)
  - 13 native upper-body torque actuators normalized to 250 Nm (lumbar) / 100 Nm (arm/elbow/pro_sup), [-1e4, 1e4]
  - 14 (or 12 when lock_mtp=True) lower-limb weak reserve actuators (1.0 Nm, [-1e4, 1e4])
  - Exact 50 Hz common grid (`step=2` from 100 Hz Mocap IK aligned to 250 Hz X4.2 wrenches)
  - Zero ExternalLoads filtering (`ExternalLoads` native OpenSim 4.6 raw knot lookup on hold-filled 250 Hz grid)
"""
from __future__ import annotations

import json
def _remove_tree_abs(root: Path) -> None:
    """Remove temporary work tree using explicit absolute paths (clean for strace & audit hooks)."""
    p = root.resolve()
    if not p.exists():
        return
    for child in sorted(p.rglob("*"), key=lambda x: len(x.parts), reverse=True):
        if child.is_file() or child.is_symlink():
            child.unlink()
        elif child.is_dir():
            child.rmdir()
    p.rmdir()
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import opensim as osim

from .m1_opencap_access import X42_OUT, require_dev_trial, verify_asset
from .m1_opencap_metrics import (
    LOWER_DOF14,
    MTP_2,
    NATIVE_UPPER_ACTUATOR_BY_COORD,
    PELVIS_6,
    UPPER_ARMS_10,
    UPPER_LUMBAR_3,
    boundary_hold_fill_250hz,
    compute_consistency_metrics,
    extract_jrf_series_bw,
    lowpass_sos10,
    match_failed_samples,
    parse_so_failed_times,
    select_50hz_common_grid,
)

LOAD_KEY_MAP = {
    "X_gold": "gold_lp10",
    "J": "minimum_joint_moment_temporal_0.0001",
    "L": "legacy_0",
}


def write_storage_file(
    path: Path,
    times: np.ndarray,
    col_names: Sequence[str],
    values: np.ndarray,
    in_degrees: bool = False,
    title: str = "M1_OpenCap",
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


def write_external_loads_250hz(
    work_dir: Path,
    time_250: np.ndarray,
    wrench_250_filled: np.ndarray,
) -> Path:
    """Write 250 Hz world-origin wrenches (0=calcn_l, 1=calcn_r) and ExternalLoads XML without load filtering."""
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


def build_m1_models(
    scaled_osim_path: Path,
    work_dir: Path,
    reserve_nm: float = 1.0,
    pelvis_residual: float = 1000.0,
    lumbar_opt_nm: float | None = 250.0,
    arm_opt_nm: float | None = 100.0,
    lock_mtp: bool = False,
) -> dict[str, Any]:
    """Build two consistent OpenSim models in work_dir:
      1. `model_id.osim`: all internal muscles & actuators removed (pure rigid-body InverseDynamics)
      2. `model_so.osim`: 80 muscles + normalized 13 upper-body CoordinateActuators + 6 pelvis residuals + lower-limb reserves.
         If `lumbar_opt_nm is None`, leaves the native OpenCap 10.0 Nm [-inf, +inf] actuators untouched (for smoke test comparison).
    """
    # 1. Pure ID model
    m_id = osim.Model(str(scaled_osim_path))
    if lock_mtp:
        for cname in MTP_2:
            if m_id.getCoordinateSet().contains(cname):
                m_id.updCoordinateSet().get(cname).setDefaultLocked(True)
    m_id.updForceSet().clearAndDestroy()
    m_id.finalizeConnections()
    id_model_path = work_dir / "model_id.osim"
    m_id.printToXML(str(id_model_path))

    # 2. M1 SO model
    m_so = osim.Model(str(scaled_osim_path))
    if lock_mtp:
        for cname in MTP_2:
            if m_so.getCoordinateSet().contains(cname):
                m_so.updCoordinateSet().get(cname).setDefaultLocked(True)

    # Normalize or preserve the 13 native upper-body CoordinateActuators
    fs = m_so.updForceSet()
    lumbar_act_names = {NATIVE_UPPER_ACTUATOR_BY_COORD[c] for c in UPPER_LUMBAR_3}
    arm_act_names = {NATIVE_UPPER_ACTUATOR_BY_COORD[c] for c in UPPER_ARMS_10}
    upper_configured = []
    for i in range(fs.getSize()):
        ca = osim.CoordinateActuator.safeDownCast(fs.get(i))
        if ca is None:
            continue
        aname = ca.getName()
        if aname in lumbar_act_names and lumbar_opt_nm is not None:
            ca.setOptimalForce(float(lumbar_opt_nm))
            ca.setMinControl(-1e4)
            ca.setMaxControl(1e4)
            upper_configured.append((aname, float(lumbar_opt_nm)))
        elif aname in arm_act_names and arm_opt_nm is not None:
            ca.setOptimalForce(float(arm_opt_nm))
            ca.setMinControl(-1e4)
            ca.setMaxControl(1e4)
            upper_configured.append((aname, float(arm_opt_nm)))

    state = m_so.initSystem()
    cs = m_so.getCoordinateSet()
    unlocked_lower = [
        cname
        for cname in LOWER_DOF14
        if not (cs.get(cname).getDefaultLocked() or cs.get(cname).isConstrained(state))
    ]

    # Add 6 pelvis residual actuators + unlocked lower-limb reserve actuators
    added_reserves = []
    for cname in PELVIS_6:
        act = osim.CoordinateActuator(cname)
        act.setName(f"reserve_{cname}")
        act.setOptimalForce(float(pelvis_residual))
        act.setMinControl(-1e4)
        act.setMaxControl(1e4)
        m_so.addForce(act)

    for cname in unlocked_lower:
        act = osim.CoordinateActuator(cname)
        act.setName(f"reserve_{cname}")
        act.setOptimalForce(float(reserve_nm))
        act.setMinControl(-1e4)
        act.setMaxControl(1e4)
        m_so.addForce(act)
        added_reserves.append(cname)

    m_so.finalizeConnections()
    so_model_path = work_dir / "model_so.osim"
    m_so.printToXML(str(so_model_path))

    ms = m_so.getMuscles()
    muscle_names = [ms.get(i).getName() for i in range(ms.getSize())]
    muscle_fmax = {ms.get(i).getName(): float(ms.get(i).getMaxIsometricForce()) for i in range(ms.getSize())}
    coord_order = [cs.get(i).getName() for i in range(cs.getSize())]

    return {
        "id_model_path": id_model_path,
        "so_model_path": so_model_path,
        "muscle_names": muscle_names,
        "muscle_fmax": muscle_fmax,
        "coord_order": coord_order,
        "added_lower_reserves": added_reserves,
        "locked_coords": list(MTP_2) if lock_mtp else [],
        "upper_configured": upper_configured,
    }


def _couple_patellofemoral_betas(model_path: Path, coord_order: Sequence[str], q_rad: np.ndarray) -> np.ndarray:
    """Project patellofemoral beta coordinates onto the exact model 1D knee coupler spline in <0.1s."""
    out = q_rad.copy()
    if "knee_angle_r_beta" not in coord_order and "knee_angle_l_beta" not in coord_order:
        return out
    m = osim.Model(str(model_path))
    s = m.initSystem()
    cs = m.updCoordinateSet()
    for side in ("r", "l"):
        kname = f"knee_angle_{side}"
        bname = f"knee_angle_{side}_beta"
        if kname not in coord_order or bname not in coord_order:
            continue
        ki = coord_order.index(kname)
        bi = coord_order.index(bname)
        kc = cs.get(kname)
        bc = cs.get(bname)
        k_grid = np.linspace(float(kc.getRangeMin()), float(kc.getRangeMax()), 129)
        b_grid = np.empty_like(k_grid)
        for idx, kval in enumerate(k_grid):
            kc.setValue(s, float(kval), True)
            b_grid[idx] = float(bc.getValue(s))
        out[:, bi] = np.interp(out[:, ki], k_grid, b_grid)
    return out


def run_m1_trial(
    record: dict[str, Any],
    load_name: str,
    use_muscle_physiology: bool,
    out_dir: Path,
    coord_filter_policy: str = "x42_sos10",
    lumbar_opt_nm: float | None = 250.0,
    arm_opt_nm: float | None = 100.0,
    lock_mtp: bool = False,
    reserve_nm: float = 1.0,
    keep_sto_files: bool = False,
    wrench_override_250: np.ndarray | None = None,
    trial_authorizer: Any = require_dev_trial,
) -> dict[str, Any]:
    """Execute ID + SO + JointReaction on the exact 50 Hz common grid for one authorized trial."""
    t_wall0 = time.monotonic()
    subject, motion = trial_authorizer(record["subject"], record["motion"])
    verify_asset(record["model"])

    x42_trial_dir = X42_OUT / subject / motion
    nat_meta = json.loads((x42_trial_dir / "native.json").read_text())
    pred_meta = json.loads((x42_trial_dir / "prediction.json").read_text())
    verify_asset(nat_meta["arrays"])
    verify_asset(pred_meta["arrays"])

    mass_kg = float(nat_meta["mass"])
    height_m = float(nat_meta["height"])
    bw = mass_kg * 9.80665

    with np.load(x42_trial_dir / "native.npz", allow_pickle=False) as nz, np.load(
        x42_trial_dir / "predictions.npz", allow_pickle=False
    ) as pz:
        source_time = nz["source_time"].astype(float)
        source_q = nz["source_q"].astype(float)
        time_250 = nz["time"].astype(float)
        elig_250 = nz["eligible"].astype(bool)
        if wrench_override_250 is not None:
            w_raw_250 = np.asarray(wrench_override_250, dtype=float)
        elif load_name == "X_gold":
            w_raw_250 = nz["gold_lp10"].astype(float)
        elif load_name in ("J", "L"):
            w_raw_250 = pz[LOAD_KEY_MAP[load_name]].astype(float)
        else:
            raise ValueError(f"Unknown load_name: {load_name}")

    grid_info = select_50hz_common_grid(source_time, time_250, elig_250)
    w_filled_250 = boundary_hold_fill_250hz(w_raw_250, elig_250)

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_work"
    if work_dir.exists():
        _remove_tree_abs(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "so").mkdir()
    (work_dir / "jrf").mkdir()

    osim.Logger.removeFileSink()
    osim.Logger.setLevelString("error")

    models_info = build_m1_models(
        Path(record["model"]["path"]),
        work_dir,
        reserve_nm=reserve_nm,
        lumbar_opt_nm=lumbar_opt_nm,
        arm_opt_nm=arm_opt_nm,
        lock_mtp=lock_mtp,
    )
    coord_order = models_info["coord_order"]

    # Prepare full-duration 100 Hz coordinates.mot according to coord_filter_policy
    if coord_filter_policy == "x42_sos10":
        q_filt = lowpass_sos10(source_q, cutoff=10.0, fs=100.0)
        q_mot = _couple_patellofemoral_betas(Path(record["model"]["path"]), coord_order, q_filt)
        tool_cutoff = -1.0
    elif coord_filter_policy == "analyzetool_iir10":
        q_mot = source_q.copy()
        tool_cutoff = 10.0
    else:
        raise ValueError(f"Unknown coord_filter_policy: {coord_filter_policy}")

    # Ensure row 0 of coordinates.mot is ALWAYS an even 100 Hz tick (multiple of 0.02s),
    # because OpenSim AnalyzeTool checks `storage_row_index % step_interval == 0` (not relative to InitialTime)!
    if int(round(float(source_time[0]) * 100.0)) % 2 != 0:
        mot_time = source_time[1:]
        q_mot_write = q_mot[1:]
    else:
        mot_time = source_time
        q_mot_write = q_mot

    coords_mot = work_dir / "coordinates.mot"
    write_storage_file(coords_mot, mot_time, coord_order, q_mot_write, in_degrees=False)
    grf_xml = write_external_loads_250hz(work_dir, time_250, w_filled_250)

    t_init = grid_info["t_initial"]
    t_final = grid_info["t_final"]

    # 1. Run InverseDynamicsTool over full mot_time trajectory (with identical cutoff) then slice exact 50 Hz timestamps
    id_tool = osim.InverseDynamicsTool()
    id_tool.setName("m1_id")
    id_tool.setModelFileName(str(models_info["id_model_path"]))
    id_tool.setCoordinatesFileName(str(coords_mot))
    id_tool.setExternalLoadsFileName(str(grf_xml))
    id_tool.setLowpassCutoffFrequency(tool_cutoff)
    id_tool.setStartTime(float(mot_time[0]))
    id_tool.setEndTime(float(mot_time[-1]))
    id_sto_name = "inverse_dynamics.sto"
    id_tool.setResultsDir(str(work_dir))
    id_tool.setOutputGenForceFileName(id_sto_name)
    id_setup_xml = work_dir / "id_setup.xml"
    id_tool.printToXML(str(id_setup_xml))
    if not osim.InverseDynamicsTool(str(id_setup_xml)).run():
        raise RuntimeError(f"InverseDynamicsTool failed on {subject}/{motion}")

    t_id_all, id_labels, id_vals_all = read_storage_file(work_dir / id_sto_name)
    id_match_idx = np.searchsorted(t_id_all, grid_info["t50"])
    # Snap to nearest index in case of floating-point ulp
    id_match_idx = np.clip(id_match_idx, 0, len(t_id_all) - 1)
    for k_i in range(len(id_match_idx)):
        j_curr = id_match_idx[k_i]
        if j_curr > 0 and abs(t_id_all[j_curr - 1] - grid_info["t50"][k_i]) < abs(t_id_all[j_curr] - grid_info["t50"][k_i]):
            id_match_idx[k_i] = j_curr - 1
    id_vals_50 = id_vals_all[id_match_idx]
    if float(np.max(np.abs(t_id_all[id_match_idx] - grid_info["t50"]))) > 1e-6:
        raise RuntimeError("ID output timestamps drifted from 50 Hz grid")

    # 2. Run StaticOptimization at step=2 from t_init to t_final (captures native.log warnings!)
    native_log = work_dir / "native.log"
    osim.Logger.setLevelString("info")
    osim.Logger.addFileSink(str(native_log))
    try:
        so = osim.StaticOptimization()
        so.setName("so")
        so.setStartTime(t_init)
        so.setEndTime(t_final)
        so.setStepInterval(2)
        so.setUseModelForceSet(True)
        so.setActivationExponent(2)
        so.setUseMusclePhysiology(bool(use_muscle_physiology))

        so_tool = osim.AnalyzeTool()
        so_tool.setName("so")
        so_tool.setModelFilename(str(models_info["so_model_path"]))
        so_tool.setCoordinatesFileName(str(coords_mot))
        so_tool.setExternalLoadsFileName(str(grf_xml))
        so_tool.setLowpassCutoffFrequency(tool_cutoff)
        so_tool.setInitialTime(t_init)
        so_tool.setFinalTime(t_final)
        so_tool.setResultsDir(str(work_dir / "so"))
        so_tool.setReplaceForceSet(False)
        so_tool.getAnalysisSet().cloneAndAppend(so)
        so_setup_xml = work_dir / "so_setup.xml"
        so_tool.printToXML(str(so_setup_xml))
        osim.AnalyzeTool(str(so_setup_xml)).run()

        # 3. Run JointReaction at step=2 using SO forces
        jr = osim.JointReaction()
        jr.setName("jrf")
        jr.setStartTime(t_init)
        jr.setEndTime(t_final)
        jr.setStepInterval(2)

        def _astr(items: Sequence[str]) -> osim.ArrayStr:
            arr = osim.ArrayStr()
            for it in items:
                arr.append(it)
            return arr

        jr.setJointNames(_astr(["walker_knee_l", "walker_knee_r", "hip_l", "hip_r", "back"]))
        jr.setOnBody(_astr(["child"]))
        jr.setInFrame(_astr(["child"]))
        jr.setForcesFileName(str(work_dir / "so/so_so_force.sto"))

        jr_tool = osim.AnalyzeTool()
        jr_tool.setName("reaction")
        jr_tool.setModelFilename(str(models_info["so_model_path"]))
        jr_tool.setCoordinatesFileName(str(coords_mot))
        jr_tool.setExternalLoadsFileName(str(grf_xml))
        jr_tool.setLowpassCutoffFrequency(tool_cutoff)
        jr_tool.setInitialTime(t_init)
        jr_tool.setFinalTime(t_final)
        jr_tool.setResultsDir(str(work_dir / "jrf"))
        jr_tool.setReplaceForceSet(False)
        jr_tool.getAnalysisSet().cloneAndAppend(jr)
        jr_setup_xml = work_dir / "jrf_setup.xml"
        jr_tool.printToXML(str(jr_setup_xml))
        if not osim.AnalyzeTool(str(jr_setup_xml)).run():
            raise RuntimeError(f"JointReaction failed on {subject}/{motion}")
    finally:
        osim.Logger.removeFileSink()
        osim.Logger.setLevelString("error")

    log_text = native_log.read_text(encoding="utf-8", errors="replace")
    t_so, act_labels, so_acts_50 = read_storage_file(work_dir / "so/so_so_activation.sto")
    t_sf, force_labels, so_forces_50 = read_storage_file(work_dir / "so/so_so_force.sto")
    t_jr, jrf_labels, jrf_vals_50 = read_storage_file(work_dir / "jrf/reaction_jrf_ReactionLoads.sto")

    if len(t_so) != len(grid_info["t50"]) or float(np.max(np.abs(t_so - grid_info["t50"]))) > 1e-5:
        raise RuntimeError(
            f"SO 50 Hz timestamps mismatch on {subject}/{motion}: len {len(t_so)} vs {len(grid_info['t50'])}"
        )
    if len(t_jr) != len(t_so) or float(np.max(np.abs(t_jr - t_so))) > 1e-5:
        raise RuntimeError(f"JointReaction 50 Hz timestamps mismatch on {subject}/{motion}")

    failed_times = parse_so_failed_times(log_text)
    fail_info = match_failed_samples(grid_info["t50"], grid_info["elig50"], failed_times)

    consistency = compute_consistency_metrics(
        force_labels=force_labels,
        so_forces_50=so_forces_50,
        act_labels=act_labels,
        so_acts_50=so_acts_50,
        id_labels=id_labels,
        id_gen_50=id_vals_50,
        muscle_names=models_info["muscle_names"],
        elig50=grid_info["elig50"],
        failed_mask_50=fail_info["failed_mask_50"],
        mass_kg=mass_kg,
        height_m=height_m,
        locked_coords=models_info["locked_coords"],
    )
    jrf_series_bw = extract_jrf_series_bw(jrf_labels, jrf_vals_50, bw=bw)

    # Save compact compressed arrays for fast downstream EMG & JRF cross-chain analysis
    arrays_npz = out_dir / "series_50hz.npz"
    np.savez_compressed(
        arrays_npz,
        t50=grid_info["t50"],
        idx250=grid_info["idx250"],
        elig50=grid_info["elig50"],
        failed_mask_50=fail_info["failed_mask_50"],
        act_labels=np.asarray(act_labels, dtype=str),
        so_acts_50=so_acts_50,
        force_labels=np.asarray(force_labels, dtype=str),
        so_forces_50=so_forces_50,
        id_labels=np.asarray(id_labels, dtype=str),
        id_vals_50=id_vals_50,
        muscle_names=np.asarray(models_info["muscle_names"], dtype=str),
        muscle_fmax_vals=np.asarray([models_info["muscle_fmax"][m] for m in models_info["muscle_names"]], dtype=float),
        **{f"jrf_{k}_bw": v for k, v in jrf_series_bw.items()},
    )

    if not keep_sto_files:
        _remove_tree_abs(work_dir)

    elig = grid_info["elig50"]
    jrf_summary = {
        joint: {
            "mean_bw": float(np.nanmean(jrf_series_bw[joint][elig])),
            "rms_bw": float(np.sqrt(np.nanmean(jrf_series_bw[joint][elig] ** 2))),
            "peak_bw": float(np.nanmax(jrf_series_bw[joint][elig])),
        }
        for joint in ("walker_knee_l", "walker_knee_r", "hip_l", "hip_r", "back")
    }

    summary = {
        "actor_id": record["actor_id"],
        "subject": subject,
        "motion": motion,
        "condition": nat_meta["condition"],
        "variant": nat_meta["variant"],
        "mass_kg": mass_kg,
        "height_m": height_m,
        "load_name": load_name,
        "use_muscle_physiology": bool(use_muscle_physiology),
        "coord_filter_policy": coord_filter_policy,
        "lumbar_opt_nm": lumbar_opt_nm,
        "arm_opt_nm": arm_opt_nm,
        "lock_mtp": bool(lock_mtp),
        "reserve_nm": float(reserve_nm),
        "grid_50hz": {
            "n_run_50hz": grid_info["n_run_50hz"],
            "n_elig_50hz": grid_info["n_elig_50hz"],
            "t_initial": grid_info["t_initial"],
            "t_final": grid_info["t_final"],
            "max_align_err_s": grid_info["max_align_err_s"],
            "odd_source_start": grid_info["odd_source_start"],
        },
        "so_convergence": {
            k: v for k, v in fail_info.items() if k != "failed_mask_50"
        },
        "consistency": consistency,
        "jrf_summary_bw": jrf_summary,
        "arrays_npz": str(arrays_npz),
        "elapsed_seconds": round(time.monotonic() - t_wall0, 3),
    }
    (out_dir / "result.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
