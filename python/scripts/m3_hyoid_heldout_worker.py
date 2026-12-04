"""8-shard zero-tuning worker for M3 (HYOID) Phase 3 Held-out validation (28 windows: 10 Han KX2-B + 10 TV BVH + 8 Andy Optical)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from motiogen.evalkit.alignment.m2_m3_heldout_access import (
    ALL_8_METHODS,
    KX2A_OUT,
    KX2B_OUT,
    OUT_HELDOUT_M3,
    check_m3_contract_l4,
    install_m2_m3_heldout_guard,
    load_m3_frozen_config,
    require_m3_heldout_actor,
    sha256_file,
)
from motiogen.evalkit.alignment.m3_hyoid_solver import (
    STANDARD_NON_FORCEPLATE_MASS_KG,
    build_hyoid_models,
    execute_hyoid_dynamics_and_so,
    solve_or_load_hyoid_pose_50hz,
)

_HELDOUT_M3_PANELS: dict[str, Any] = {}
_HELDOUT_M3_ACTORS: dict[str, dict[str, Any]] = {}


def load_heldout_m3_panels() -> dict[str, Any]:
    if _HELDOUT_M3_PANELS:
        return _HELDOUT_M3_PANELS

    kx2b_panel = json.loads((KX2B_OUT / "panel.json").read_text(encoding="utf-8"))
    kx2b_dyn_reg = json.loads((KX2B_OUT / "dynamics/registration.json").read_text(encoding="utf-8"))
    kx2b_win_exc = json.loads(
        (KX2B_OUT.parent.parent / "home" if False else Path("/home/heinrich/MorionGen-k2-handoff/config/evalkit_osim_alignment_v1/kx2b_window_exception_authorization_v1.json")).read_text(
            encoding="utf-8"
        )
    )
    kx2a_panel = json.loads((KX2A_OUT / "panel.json").read_text(encoding="utf-8"))
    kx2a_ledger = json.loads((KX2A_OUT / "K2_denominator_ledger.json").read_text(encoding="utf-8"))

    han_masses = {m["actor_id"]: float(m["target_mass_kg"]) for m in kx2b_dyn_reg["models"]}

    windows_by_id: dict[str, dict[str, Any]] = {}
    han_wids: list[str] = []
    bvh_wids: list[str] = []
    andy_wids: list[str] = []

    for w in kx2b_panel["windows"]:
        wid = w["window_id"]
        aid, cid = require_m3_heldout_actor(w["actor_id"])
        windows_by_id[wid] = {**w, "cohort_id": cid, "track": "KX2B", "track_out": KX2B_OUT}
        han_wids.append(wid)

    for w in kx2a_panel["windows"]:
        wid = w["window_id"]
        aid, cid = require_m3_heldout_actor(w["actor_id"])
        windows_by_id[wid] = {**w, "cohort_id": cid, "track": "KX2A", "track_out": KX2A_OUT}
        if cid == "industrial_bvh":
            bvh_wids.append(wid)
        else:
            andy_wids.append(wid)

    excluded_c_routes = {
        (e["window_id"] if "window_id" in e else e["route"].split("_", 1)[0], e["method"]): e
        for e in kx2a_ledger.get("excluded_routes", [])
        if e.get("arm") == "C"
    }

    _HELDOUT_M3_PANELS.update(
        windows_by_id=windows_by_id,
        han_window_ids=han_wids,
        bvh_window_ids=bvh_wids,
        andy_window_ids=andy_wids,
        ordered_28_windows=han_wids + bvh_wids + andy_wids,
        han_masses=han_masses,
        excluded_c_routes=excluded_c_routes,
        kx2b_missing_windows=kx2b_win_exc["missing_windows"],
    )
    return _HELDOUT_M3_PANELS


def get_heldout_m3_actor_info(actor_id: str) -> dict[str, Any]:
    aid, cohort_id = require_m3_heldout_actor(actor_id)
    if aid in _HELDOUT_M3_ACTORS:
        return _HELDOUT_M3_ACTORS[aid]

    panels = load_heldout_m3_panels()
    if aid.startswith("han/"):
        att_path = KX2B_OUT / aid.replace("/", "__") / "target_v3/head_neck_attachment.json"
        mass_kg = float(panels["han_masses"][aid])
        mass_source = "forceplate_measured_table2"
    else:
        att_path = KX2A_OUT / aid.replace("/", "__") / "target_v3/head_neck_attachment.json"
        mass_kg = float(STANDARD_NON_FORCEPLATE_MASS_KG)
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
    _HELDOUT_M3_ACTORS[aid] = info
    return info


def extract_heldout_window_thorax_head_inputs(window_rec: dict[str, Any], method: str) -> dict[str, Any]:
    """Load evaluation-clock Thorax & Head transforms + dual-layer per-frame rotation_valid masks (identical to Dev)."""
    b0, b1 = float(window_rec["bounds_s"][0]), float(window_rec["bounds_s"][1])
    wid = window_rec["window_id"]
    aid = window_rec["actor_id"]
    track_out: Path = window_rec["track_out"]

    src_path = Path(window_rec["source"]["path"])
    if sha256_file(src_path) != window_rec["source"]["sha256"]:
        raise ValueError(f"M3 Held-out source A SHA-256 mismatch on {wid}")

    with np.load(src_path, allow_pickle=False) as az:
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
        rk_path = Path(window_rec["reference_k"]["path"])
        if sha256_file(rk_path) != window_rec["reference_k"]["sha256"]:
            raise ValueError(f"M3 Held-out reference_k SHA-256 mismatch on {wid}")
        with np.load(rk_path, allow_pickle=False) as rz:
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
        eval_dir = track_out / "evaluations/C" / aid.replace("/", "__") / f"{wid}_{method}"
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


def run_heldout_m3_window_route(
    window_id: str,
    method: str,
    out_dir: Path,
    pose_cache_root: Path,
    use_muscle_physiology: bool,
    so_hz: float,
    coord_cutoff_hz: float,
    w_rhythm: float,
    w_smooth: float,
    neck_reserve_nm: float,
    delta_flex_deg: float,
    jrf_mode: str,
) -> dict[str, Any]:
    """Zero-tuning M3 Held-out evaluation invoking exact pinned `m3_hyoid_solver` kernels."""
    panels = load_heldout_m3_panels()
    if window_id not in panels["windows_by_id"]:
        raise PermissionError(f"Window {window_id} not in authorized M3 28 Held-out windows")
    w_rec = panels["windows_by_id"][window_id]
    cohort_id = w_rec["cohort_id"]

    # Layer 1: Deterministic Contract L4 check BEFORE opening any trajectory file!
    l4 = check_m3_contract_l4(method)
    if not l4["applicable"]:
        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        na_res = {
            **l4,
            "window_id": window_id,
            "actor_id": w_rec["actor_id"],
            "cohort_id": cohort_id,
            "files_opened": 0,
            "m3_valid_gate": {"passed": False, "reason": l4["reason"]},
        }
        (out_dir / "result.json").write_text(json.dumps(na_res, indent=2) + "\n", encoding="utf-8")
        return na_res

    # Preserve upstream KX2-A authorized export exception (`w016_primal`) explicitly in denominator
    if (window_id, method) in panels["excluded_c_routes"]:
        exc_info = panels["excluded_c_routes"][(window_id, method)]
        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        miss_res = {
            **l4,
            "status": "upstream_export_missing",
            "reason": exc_info["reason"],
            "upstream_status": exc_info["status"],
            "window_id": window_id,
            "actor_id": w_rec["actor_id"],
            "motion_id": w_rec["motion_id"],
            "cohort_id": cohort_id,
            "m3_valid_gate": {"passed": False, "reason": "upstream_export_missing"},
        }
        (out_dir / "result.json").write_text(json.dumps(miss_res, indent=2) + "\n", encoding="utf-8")
        return miss_res

    actor_info = get_heldout_m3_actor_info(w_rec["actor_id"])
    inp = extract_heldout_window_thorax_head_inputs(w_rec, method)

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Layer 2: Observation completeness check (< 12 valid frames -> insufficient_observation)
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
    pose_dir = pose_cache_root / rhy_tag / window_id / method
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("prep_models", "shard"), default="shard")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=8)
    args = parser.parse_args()

    install_m2_m3_heldout_guard(allow_notes_write=False)
    t0 = time.monotonic()

    cfg = load_m3_frozen_config()
    fparams = cfg["frozen_solver_parameters"]
    so_hz = float(fparams["so_evaluation_grid_hz"])
    cutoff_hz = float(fparams["coord_lowpass_hz"])
    w_rhythm = float(fparams["w_rhythm"])
    w_smooth = float(fparams["w_smooth"])
    neck_reserve_nm = float(fparams["neck_6dof_reserve_optimal_force_nm"])
    primary_phys = bool(fparams["use_muscle_physiology"])
    pert_angles = [float(a) for a in fparams["exp3_sagittal_flexion_perturbation_deg"]]

    panels = load_heldout_m3_panels()
    all_28 = panels["ordered_28_windows"]
    han_10_set = set(panels["han_window_ids"])

    if args.stage == "prep_models":
        seen_masses = set()
        for wid in all_28:
            ainfo = get_heldout_m3_actor_info(panels["windows_by_id"][wid]["actor_id"])
            seen_masses.add(round(float(ainfo["mass_kg"]), 4))
        for mkg in sorted(seen_masses):
            for phys_on in (True, False):
                build_hyoid_models(
                    OUT_HELDOUT_M3,
                    mass_kg=mkg,
                    use_muscle_physiology=phys_on,
                    neck_reserve_nm=neck_reserve_nm,
                )
        print(f"[M3-HELDOUT-PREP] Prebuilt HYOID models for {len(seen_masses)} distinct actor masses: {sorted(seen_masses)}", flush=True)
        return

    my_windows = [w for i, w in enumerate(all_28) if i % args.num_shards == args.shard_id]
    pose_cache = OUT_HELDOUT_M3 / "pose_cache"
    counts = {"exp1": 0, "exp2": 0, "exp3": 0}

    for wid in my_windows:
        # 1. M3-Heldout-Exp1: frozen primary `PhysON_lp6` + reference `PhysOFF_lp6` on R_K
        for cell_tag, phys_on in (("PhysON_lp6", True), ("PhysOFF_lp6", False)):
            out_dir = OUT_HELDOUT_M3 / "exp1" / cell_tag / wid
            if not (out_dir / "result.json").exists():
                run_heldout_m3_window_route(
                    window_id=wid,
                    method="R_K",
                    out_dir=out_dir,
                    pose_cache_root=pose_cache,
                    use_muscle_physiology=phys_on,
                    so_hz=so_hz,
                    coord_cutoff_hz=cutoff_hz,
                    w_rhythm=w_rhythm,
                    w_smooth=w_smooth,
                    neck_reserve_nm=neck_reserve_nm,
                    delta_flex_deg=0.0,
                    jrf_mode="controls",
                )
            counts["exp1"] += 1

        # 2. M3-Heldout-Exp2: R_K + all 8 baselines (6 rot6 solved under frozen primary PhysON_lp6; 2 pos2 N/A with 0 files opened)
        primary_rk_json = OUT_HELDOUT_M3 / "exp1/PhysON_lp6" / wid / "result.json"
        rk_exp2_dir = OUT_HELDOUT_M3 / "exp2" / wid / "R_K"
        if not (rk_exp2_dir / "result.json").exists():
            rk_exp2_dir.mkdir(parents=True, exist_ok=True)
            (rk_exp2_dir / "result.json").write_text(primary_rk_json.read_text(encoding="utf-8"), encoding="utf-8")
        counts["exp2"] += 1

        for method in ALL_8_METHODS:
            m_dir = OUT_HELDOUT_M3 / "exp2" / wid / method
            if not (m_dir / "result.json").exists():
                run_heldout_m3_window_route(
                    window_id=wid,
                    method=method,
                    out_dir=m_dir,
                    pose_cache_root=pose_cache,
                    use_muscle_physiology=primary_phys,
                    so_hz=so_hz,
                    coord_cutoff_hz=cutoff_hz,
                    w_rhythm=w_rhythm,
                    w_smooth=w_smooth,
                    neck_reserve_nm=neck_reserve_nm,
                    delta_flex_deg=0.0,
                    jrf_mode="controls",
                )
            counts["exp2"] += 1

        # 3. M3-Heldout-Exp3: controlled +0/+10/+20/+30 deg sagittal flexion perturbation on all 10 Han KX2-B windows
        if wid in han_10_set:
            for ang in pert_angles:
                p_dir = OUT_HELDOUT_M3 / "exp3" / wid / f"deg_{int(round(ang)):02d}"
                if not (p_dir / "result.json").exists():
                    if abs(ang) < 1e-12 and primary_rk_json.exists():
                        p_dir.mkdir(parents=True, exist_ok=True)
                        (p_dir / "result.json").write_text(
                            primary_rk_json.read_text(encoding="utf-8"), encoding="utf-8"
                        )
                    else:
                        run_heldout_m3_window_route(
                            window_id=wid,
                            method="R_K",
                            out_dir=p_dir,
                            pose_cache_root=pose_cache,
                            use_muscle_physiology=primary_phys,
                            so_hz=so_hz,
                            coord_cutoff_hz=cutoff_hz,
                            w_rhythm=w_rhythm,
                            w_smooth=w_smooth,
                            neck_reserve_nm=neck_reserve_nm,
                            delta_flex_deg=ang,
                            jrf_mode="controls",
                        )
                counts["exp3"] += 1

        print(f"[M3-HELDOUT shard={args.shard_id}] Completed window {wid} ({counts})", flush=True)

    receipt = {
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
        "windows": my_windows,
        "counts": counts,
        "wall_seconds": float(time.monotonic() - t0),
    }
    rec_dir = OUT_HELDOUT_M3 / "shard_receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    (rec_dir / f"shard_{args.shard_id:02d}.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[M3-HELDOUT shard={args.shard_id}] ALL DONE in {receipt['wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
