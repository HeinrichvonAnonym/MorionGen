"""CARBON adapters. Every native call executes in a disposable fork child."""

from pathlib import Path
import numpy as np
from kineload.io import asset, read_ref, read_json, write_json, verify


def load_inputs(job):
    prep = job["inputs"]["kinematics"]
    x = job["inputs"].get("x")
    if x:
        verify(x["arrays"])
        with np.load(x["arrays"]["path"], allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
    else:
        data = None
    return prep, data


def m1(job):
    from motiogen.evalkit.alignment.m1_opencap_solver import run_m1_trial
    from motiogen.evalkit.alignment.m1_opencap_metrics import evaluate_m1_valid_gate
    from .pelvis import m1_runtime_solver

    out = Path(job["stage_dir"])
    out.mkdir()
    prep, z = load_inputs(job)
    if np.sum(z.get("source_break", [])) > 1:
        return insufficient_breaks()
    # X42 fixed-path reads are mounted onto this job's compat folder by bwrap.
    compat = Path(job["compat_dir"]) / "kineload" / job["config"]["motion"]["motion_id"]
    if not compat.is_dir():
        raise ValueError("missing M1 compatibility inputs")
    metadata = read_json(compat / "native.json")
    runtime_model = metadata["pelvis_runtime_model"]
    if runtime_model["source_model"] != read_ref(prep["mx"])["model"]:
        raise ValueError("M1 runtime model source mismatch")
    model = runtime_model["model"]
    run_m1_trial = m1_runtime_solver(run_m1_trial, runtime_model["source_model"])
    cfg = job["config"]

    def authorize(subject, motion):
        if (subject, motion) != ("kineload", cfg["motion"]["motion_id"]):
            raise PermissionError("undeclared M1 compatibility trial")
        return subject, motion

    raw = run_m1_trial(
        {
            "subject": "kineload",
            "motion": cfg["motion"]["motion_id"],
            "actor_id": cfg["actor"]["actor_id"],
            "model": model,
        },
        "J",
        True,
        out,
        coord_filter_policy="x42_sos10",
        reserve_nm=1.0,
        keep_sto_files=True,
        trial_authorizer=authorize,
    )
    g = evaluate_m1_valid_gate(
        raw["so_convergence"]["SO_failure_fraction"],
        raw["consistency"]["lower_dof10"]["reserve_to_ID_ratio"],
    )
    return dict(
        metrics={
            k: raw[k] for k in ("consistency", "so_convergence", "jrf_summary_bw")
        },
        metric_units=metric_units(raw),
        gate={"passed": g["m1_gate_passed"], "criteria": g},
        artifacts={
            "raw": asset(out / "result.json"),
            "series": asset(raw["arrays_npz"]),
        },
        extensions={
            **{k: v for k, v in metadata.items() if k.startswith("pelvis_")},
            "patellofemoral_coupler_model": runtime_model["source_model"],
        },
    )


def m2(job):
    from motiogen.evalkit.alignment.m2_fbls_solver import (
        ensure_actor_scaled_fbls,
        solve_or_load_fbls_ik,
        execute_fbls_dynamics_and_so,
    )

    out = Path(job["stage_dir"])
    out.mkdir()
    prep, z = load_inputs(job)
    cfg = job["config"]
    actor = cfg["actor"]["actor_id"]
    if np.sum(z.get("source_break", [])) > 1 or not np.isfinite(z["q"]).all():
        return insufficient_breaks()

    def authorize(a):
        if a != actor:
            raise PermissionError("undeclared actor")
        return a

    if cfg["actor"].get("scaled_fbls_osim"):
        manifest = read_json(cfg["actor"]["asset_manifest"])
        receipt = read_ref(manifest["fbls_scaling_receipt"])
        if receipt["scaled_fbls_osim"] != cfg["actor"]["scaled_fbls_osim"]:
            raise ValueError("FBLS receipt/model mismatch")
        from kineload.io import verify

        verify(
            {
                "path": receipt["scaled_fbls_osim"],
                "sha256": receipt["scaled_fbls_sha256"],
            }
        )
        if abs(receipt["mass_kg"] - prep["mass_kg"]) > 1e-8:
            raise ValueError("FBLS mass mismatch")
    else:
        receipt = ensure_actor_scaled_fbls(
            actor, cache_root=out / "actor_models", subject_authorizer=authorize
        )
    ik = solve_or_load_fbls_ik(
        receipt, z["time"], z["coordinate_names"].tolist(), z["q"], out / "ik"
    )
    zero = any(l["kind"] == "zero_foot" for l in cfg["x"]["external_loads"])
    wrench = np.zeros_like(z["wrench_6d"]) if zero else z["wrench_6d"]
    unmeasured = (
        cfg["motion"]["resolved_support_regime"] == "unmeasured_external_support"
    )
    raw = execute_fbls_dynamics_and_so(
        receipt,
        ik,
        z["time"],
        np.zeros_like(z["eligible"]) if unmeasured else z["eligible"],
        wrench,
        "ZeroFoot" if zero else "J",
        True,
        out,
        so_hz=10.0,
        coord_cutoff_hz=10.0,
        score_all_frames_when_unmeasured=unmeasured,
        keep_sto_files=True,
    )
    return dict(
        metrics={
            k: raw[k]
            for k in (
                "ik",
                "numerical_self_consistency",
                "ivd_loads",
                "trunk_muscles",
                "hip_coupling_summary",
            )
        },
        metric_units=metric_units(raw),
        gate=raw["m2_valid_gate"],
        artifacts={
            "raw": asset(out / "result.json"),
            "series": asset(raw["series_npz"]),
        },
        unmeasured_support={
            "declared": unmeasured,
            "pelvis_res": {
                k: v
                for k, v in raw["numerical_self_consistency"].items()
                if k.startswith("pelvis_")
            },
        },
        load_name=raw["load_name"],
        injected_channels=(
            [l for l in cfg["x"]["external_loads"] if l["kind"] == "zero_foot"]
            if zero
            else [l for l in cfg["x"]["external_loads"] if l["kind"] != "zero_foot"]
        ),
    )


def m3(job):
    # Runner's pure capability check occurs before even importing this module.
    from motiogen.evalkit.alignment.m3_hyoid_solver import (
        solve_or_load_hyoid_pose_50hz,
        execute_hyoid_dynamics_and_so,
    )

    out = Path(job["stage_dir"])
    out.mkdir()
    prep, _ = load_inputs(job)
    verify(prep["observations"])
    verify(prep["k"])
    with np.load(prep["observations"]["path"], allow_pickle=False) as z:
        obs = {k: z[k] for k in z.files}
    with np.load(prep["k"]["path"], allow_pickle=False) as z:
        k = {key: z[key] for key in z.files}
    # K transforms carry projected head/thorax frames; raw masks remain authoritative.
    valid = (
        obs["rotation_valid"][:, 1]
        & obs["rotation_valid"][:, 2]
        & k["observed"]
        & np.isfinite(k["target_transforms"][:, [1, 2]]).all((1, 2, 3))
    )
    if np.sum(valid) < 12:
        return {
            "status": "insufficient_observation",
            "reason": "fewer than 12 observed head/thorax frames",
            "metrics": {},
            "gate": {"passed": False, "criteria": {"valid_frames_ge_12": False}},
            "artifacts": {},
        }
    f = read_ref(prep["freeze"])
    att = read_ref(f["attachment"])
    neck = np.asarray(att["parameters"]["thorax_to_neck"])[:3, 3]
    T = k["target_transforms"]
    pose = solve_or_load_hyoid_pose_50hz(
        obs["time"],
        T[:, 1, :3, :3],
        T[:, 2, :3, :3],
        T[:, 1, :3, 3],
        valid,
        neck,
        out / "pose",
        w_rhythm=0.05,
        w_smooth=0.005,
    )
    raw = execute_hyoid_dynamics_and_so(
        {"actor_id": job["config"]["actor"]["actor_id"], "mass_kg": prep["mass_kg"]},
        pose,
        out,
        use_muscle_physiology=True,
        so_hz=25.0,
        coord_cutoff_hz=6.0,
        neck_reserve_nm=0.1,
        jrf_mode="controls",
        keep_sto_files=True,
    )
    n = raw["numerical_self_consistency"]
    p = raw["pose_fit"]
    criteria = {
        "both_rot_valid_frac_ge_0.90": bool(valid.mean() >= 0.9),
        "skull_fit_err_mean_deg_le_2.0": p["skull_fit_err_mean_deg"] <= 2.0,
        "so_failure_fraction_le_0.05": n["so_failure_fraction"] <= 0.05,
        "neck_reserve_ok": n["neck_6dof_reserve_to_net_id_ratio"] <= 0.05
        or n["neck_6dof_reserve_rms_nm"] <= 0.05,
    }
    raw["observation"] = {
        "valid_fraction": float(valid.mean()),
        "valid_frames": int(valid.sum()),
    }
    write_json(out / "result.json", raw)
    return dict(
        metrics={
            k: raw[k]
            for k in (
                "pose_fit",
                "numerical_self_consistency",
                "cervical_loads",
                "neck_muscles",
                "observation",
            )
        },
        metric_units=metric_units(raw),
        gate={"passed": all(criteria.values()), "criteria": criteria},
        artifacts={
            "raw": asset(out / "result.json"),
            "series": asset(raw["series_npz"]),
        },
    )


def insufficient_breaks():
    return {
        "status": "insufficient_observation",
        "reason": "frozen whole-trial dynamics require contiguous coordinates; source discontinuities are not filled or filtered across",
        "metrics": {},
        "gate": {"passed": False, "criteria": {"contiguous_coordinates": False}},
        "artifacts": {},
    }


def metric_units(raw):
    """Units follow the frozen metric names; unknown quantities stay explicit null."""
    from kineload.ledger import numeric_leaves

    units = {}
    for path, value in numeric_leaves(raw):
        name = path.rsplit(".", 1)[-1].lower()
        unit = None
        for suffix, label in [
            ("_bwh", "BW*height"),
            ("_bw", "BW"),
            ("_nm", "N*m"),
            ("_n", "N"),
            ("_deg", "deg"),
            ("_m", "m"),
            ("_s", "s"),
            ("_hz", "Hz"),
        ]:
            if name.endswith(suffix):
                unit = label
                break
        if "ratio" in name or "fraction" in name or name.startswith("act_"):
            unit = "1"
        if name.endswith(("frames", "count", "steps")):
            unit = "count"
        units[path] = unit
    return units
