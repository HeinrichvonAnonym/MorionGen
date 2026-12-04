#!/usr/bin/env python3
"""Parallel, cache-aware 3-Trial M1 Dev Smoke Test prior to full 47-trial run."""
from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path
from typing import Any

import numpy as np

from motiogen.evalkit.alignment.m1_opencap_access import OUT_PILOT, X42_OUT, install_guard, load_dev_roster
from motiogen.evalkit.alignment.m1_opencap_solver import run_m1_trial

SMOKE_TRIALS = (
    ("subject3", "walking1"),
    ("subject11", "squats1"),
    ("subject11", "DJ1"),
)


def _worker_init() -> None:
    install_guard()


def _run_or_reuse(spec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    out_dir = Path(spec["out_dir"])
    res_json = out_dir / "result.json"
    npz_path = out_dir / "series_50hz.npz"
    if res_json.exists() and npz_path.exists() and spec.get("wrench_override_250") is None:
        return spec["job_id"], json.loads(res_json.read_text(encoding="utf-8"))
    res = run_m1_trial(
        record=spec["record"],
        load_name=spec["load_name"],
        use_muscle_physiology=spec["use_muscle_physiology"],
        out_dir=out_dir,
        coord_filter_policy=spec["coord_filter_policy"],
        lumbar_opt_nm=spec.get("lumbar_opt_nm", 250.0),
        arm_opt_nm=spec.get("arm_opt_nm", 100.0),
        lock_mtp=spec.get("lock_mtp", False),
        wrench_override_250=spec.get("wrench_override_250"),
    )
    return spec["job_id"], res


def _load_arrays(res: dict[str, Any]) -> dict[str, np.ndarray]:
    with np.load(res["arrays_npz"], allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def main() -> None:
    install_guard()
    roster = {(r["subject"], r["motion"]): r for r in load_dev_roster()}
    smoke_root = OUT_PILOT / "smoke_3trials"
    smoke_root.mkdir(parents=True, exist_ok=True)

    with np.load(X42_OUT / "subject3/walking1/native.npz", allow_pickle=False) as nz:
        elig250_w = nz["eligible"].astype(bool)
        gold250_w = nz["gold_lp10"].copy()
    perturbed_w = gold250_w.copy()
    perturbed_w[~elig250_w, :, :3] = 500.0
    perturbed_w[~elig250_w, :, 3:] = 200.0

    # Build deduplicated job list across all 3 smoke checks
    specs: dict[str, dict[str, Any]] = {}
    for sub, mot in SMOKE_TRIALS:
        rec = roster[(sub, mot)]
        for phys_tag, phys_bool in (("PhysON", True), ("PhysOFF", False)):
            # 1. sos10 + normUB (used in Check 1, 2, 3)
            jid = f"{sub}/{mot}/X_gold_{phys_tag}_sos10_normUB"
            specs[jid] = dict(
                job_id=jid, record=rec, load_name="X_gold", use_muscle_physiology=phys_bool,
                out_dir=str(smoke_root / sub / mot / f"X_gold_{phys_tag}_sos10_normUB"),
                coord_filter_policy="x42_sos10", lumbar_opt_nm=250.0, arm_opt_nm=100.0, lock_mtp=False,
            )
            # 2. sos10 + native 10Nm UB (Check 1)
            jid = f"{sub}/{mot}/X_gold_{phys_tag}_sos10_native10NmUB"
            specs[jid] = dict(
                job_id=jid, record=rec, load_name="X_gold", use_muscle_physiology=phys_bool,
                out_dir=str(smoke_root / sub / mot / f"X_gold_{phys_tag}_sos10_native10NmUB"),
                coord_filter_policy="x42_sos10", lumbar_opt_nm=None, arm_opt_nm=None, lock_mtp=False,
            )
            # 3. analyzetool_iir10 + normUB (Check 2)
            jid = f"{sub}/{mot}/X_gold_{phys_tag}_analyzetool10_normUB"
            specs[jid] = dict(
                job_id=jid, record=rec, load_name="X_gold", use_muscle_physiology=phys_bool,
                out_dir=str(smoke_root / sub / mot / f"X_gold_{phys_tag}_analyzetool10_normUB"),
                coord_filter_policy="analyzetool_iir10", lumbar_opt_nm=250.0, arm_opt_nm=100.0, lock_mtp=False,
            )
            # 4. X_gold lock_mtp (Check 3)
            jid = f"{sub}/{mot}/X_gold_{phys_tag}_sos10_lockMTP"
            specs[jid] = dict(
                job_id=jid, record=rec, load_name="X_gold", use_muscle_physiology=phys_bool,
                out_dir=str(smoke_root / sub / mot / f"X_gold_{phys_tag}_sos10_lockMTP"),
                coord_filter_policy="x42_sos10", lumbar_opt_nm=250.0, arm_opt_nm=100.0, lock_mtp=True,
            )
            # 5. J normUB and J lock_mtp (Check 3)
            for lmtp, suffix in ((False, "normUB"), (True, "lockMTP")):
                jid = f"{sub}/{mot}/J_{phys_tag}_sos10_{suffix}"
                specs[jid] = dict(
                    job_id=jid, record=rec, load_name="J", use_muscle_physiology=phys_bool,
                    out_dir=str(smoke_root / sub / mot / f"J_{phys_tag}_sos10_{suffix}"),
                    coord_filter_policy="x42_sos10", lumbar_opt_nm=250.0, arm_opt_nm=100.0, lock_mtp=lmtp,
                )

    jid_pert = "subject3/walking1/leakage_probe_perturbed_nonelig"
    specs[jid_pert] = dict(
        job_id=jid_pert, record=roster[("subject3", "walking1")], load_name="X_gold",
        use_muscle_physiology=False, out_dir=str(smoke_root / "subject3/walking1/leakage_probe_perturbed_nonelig"),
        coord_filter_policy="x42_sos10", lumbar_opt_nm=250.0, arm_opt_nm=100.0, lock_mtp=False,
        wrench_override_250=perturbed_w,
    )

    ordered = sorted(specs.values(), key=lambda s: int(s["record"].get("source_optical_frames", 0)), reverse=True)
    print(f"Executing {len(ordered)} deduplicated smoke specs across 12 workers (reusing cached completed runs)...", flush=True)
    results: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=12, initializer=_worker_init) as pool:
        futs = [pool.submit(_run_or_reuse, s) for s in ordered]
        for fut in concurrent.futures.as_completed(futs):
            jid, r = fut.result()
            results[jid] = r
            print(f"  Done: {jid} (fail={r['so_convergence']['SO_failure_fraction']:.3f}, {r['elapsed_seconds']}s)", flush=True)

    report: dict[str, Any] = {
        "smoke_trials": [f"{s}/{m}" for s, m in SMOKE_TRIALS],
        "check1_upper_body_scaling": {},
        "check2_coord_filter_policy": {},
        "check2b_non_eligible_hold_zero_leakage": {},
        "check3_mtp_14dof_vs_lock_mtp": {},
    }

    for sub, mot in SMOKE_TRIALS:
        key = f"{sub}/{mot}"
        c1_rows = {}
        c2_rows = {}
        for phys_tag in ("PhysON", "PhysOFF"):
            r_norm_sos = results[f"{key}/X_gold_{phys_tag}_sos10_normUB"]
            r_nat_sos = results[f"{key}/X_gold_{phys_tag}_sos10_native10NmUB"]
            r_norm_iir = results[f"{key}/X_gold_{phys_tag}_analyzetool10_normUB"]

            a_norm = _load_arrays(r_norm_sos)
            a_nat = _load_arrays(r_nat_sos)
            elig = a_norm["elig50"].astype(bool)
            conv = elig & (~a_norm["failed_mask_50"].astype(bool)) & (~a_nat["failed_mask_50"].astype(bool))
            m_cols = [list(a_norm["act_labels"]).index(m) for m in a_norm["muscle_names"]]
            max_act_diff_all = float(np.max(np.abs(a_norm["so_acts_50"][elig][:, m_cols] - a_nat["so_acts_50"][elig][:, m_cols])))
            rms_act_diff_conv = (
                float(np.sqrt(np.mean((a_norm["so_acts_50"][conv][:, m_cols] - a_nat["so_acts_50"][conv][:, m_cols]) ** 2)))
                if np.any(conv)
                else None
            )
            max_knee_jrf_diff_bw = float(
                max(
                    np.max(np.abs(a_norm["jrf_walker_knee_l_bw"][elig] - a_nat["jrf_walker_knee_l_bw"][elig])),
                    np.max(np.abs(a_norm["jrf_walker_knee_r_bw"][elig] - a_nat["jrf_walker_knee_r_bw"][elig])),
                )
            )
            c1_rows[phys_tag] = {
                "fail_frac_normUB": r_norm_sos["so_convergence"]["SO_failure_fraction"],
                "fail_frac_native10NmUB": r_nat_sos["so_convergence"]["SO_failure_fraction"],
                "dof14_res_rms_normUB": r_norm_sos["consistency"]["lower_dof14"]["reserve_rms_nm"],
                "dof14_res_rms_native10NmUB": r_nat_sos["consistency"]["lower_dof14"]["reserve_rms_nm"],
                "ub_decoupling_err_nm_normUB": r_norm_sos["consistency"]["upper_body_13dof_audit"]["max_abs_decoupling_diff_converged_nm"],
                "max_muscle_act_diff_all_elig": max_act_diff_all,
                "rms_muscle_act_diff_converged": rms_act_diff_conv,
                "max_knee_jrf_diff_bw": max_knee_jrf_diff_bw,
                "elapsed_s_normUB": r_norm_sos["elapsed_seconds"],
                "elapsed_s_native10NmUB": r_nat_sos["elapsed_seconds"],
            }
            c2_rows[phys_tag] = {
                "x42_sos10": {
                    "pelvis_id_force_rms_bw": r_norm_sos["consistency"]["pelvis_residual"]["id_force_rms_bw"],
                    "pelvis_id_moment_rms_bwh": r_norm_sos["consistency"]["pelvis_residual"]["id_moment_rms_bwh"],
                    "pelvis_so_force_rms_bw": r_norm_sos["consistency"]["pelvis_residual"]["so_force_rms_bw"],
                    "SO_failure_fraction": r_norm_sos["so_convergence"]["SO_failure_fraction"],
                    "dof10_reserve_rms_nm": r_norm_sos["consistency"]["lower_dof10"]["reserve_rms_nm"],
                    "dof14_reserve_rms_nm": r_norm_sos["consistency"]["lower_dof14"]["reserve_rms_nm"],
                    "elapsed_s": r_norm_sos["elapsed_seconds"],
                },
                "analyzetool_iir10": {
                    "pelvis_id_force_rms_bw": r_norm_iir["consistency"]["pelvis_residual"]["id_force_rms_bw"],
                    "pelvis_id_moment_rms_bwh": r_norm_iir["consistency"]["pelvis_residual"]["id_moment_rms_bwh"],
                    "pelvis_so_force_rms_bw": r_norm_iir["consistency"]["pelvis_residual"]["so_force_rms_bw"],
                    "SO_failure_fraction": r_norm_iir["so_convergence"]["SO_failure_fraction"],
                    "dof10_reserve_rms_nm": r_norm_iir["consistency"]["lower_dof10"]["reserve_rms_nm"],
                    "dof14_reserve_rms_nm": r_norm_iir["consistency"]["lower_dof14"]["reserve_rms_nm"],
                    "elapsed_s": r_norm_iir["elapsed_seconds"],
                },
            }
        report["check1_upper_body_scaling"][key] = c1_rows
        report["check2_coord_filter_policy"][key] = c2_rows

        c3_rows = {}
        for load_name in ("X_gold", "J"):
            for phys_tag in ("PhysON", "PhysOFF"):
                r_free = results[f"{key}/{load_name}_{phys_tag}_sos10_normUB"]
                r_lock = results[f"{key}/{load_name}_{phys_tag}_sos10_lockMTP"]
                c3_rows[f"{load_name}_{phys_tag}"] = {
                    "14dof_unlocked": {
                        "SO_failure_fraction": r_free["so_convergence"]["SO_failure_fraction"],
                        "dof10_res_rms_nm": r_free["consistency"]["lower_dof10"]["reserve_rms_nm"],
                        "dof12_res_rms_nm": r_free["consistency"]["lower_dof12"]["reserve_rms_nm"],
                        "dof14_res_rms_nm": r_free["consistency"]["lower_dof14"]["reserve_rms_nm"],
                        "mtp_res_rms_nm": r_free["consistency"]["joint_breakdown"]["mtp_2"]["reserve_rms_nm"],
                        "mtp_res_peak_nm": r_free["consistency"]["joint_breakdown"]["mtp_2"]["reserve_peak_nm"],
                        "ankle_res_rms_nm": r_free["consistency"]["joint_breakdown"]["ankle_2"]["reserve_rms_nm"],
                        "toe_muscles_act_rms": r_free["consistency"]["muscle_saturation_and_effort"]["toe_long_muscles_act_rms"],
                        "toe_muscles_act_peak": r_free["consistency"]["muscle_saturation_and_effort"]["toe_long_muscles_act_peak"],
                        "knee_r_peak_bw": r_free["jrf_summary_bw"]["walker_knee_r"]["peak_bw"],
                    },
                    "12dof_lock_mtp": {
                        "SO_failure_fraction": r_lock["so_convergence"]["SO_failure_fraction"],
                        "dof10_res_rms_nm": r_lock["consistency"]["lower_dof10"]["reserve_rms_nm"],
                        "dof12_res_rms_nm": r_lock["consistency"]["lower_dof12"]["reserve_rms_nm"],
                        "ankle_res_rms_nm": r_lock["consistency"]["joint_breakdown"]["ankle_2"]["reserve_rms_nm"],
                        "toe_muscles_act_rms": r_lock["consistency"]["muscle_saturation_and_effort"]["toe_long_muscles_act_rms"],
                        "toe_muscles_act_peak": r_lock["consistency"]["muscle_saturation_and_effort"]["toe_long_muscles_act_peak"],
                        "knee_r_peak_bw": r_lock["jrf_summary_bw"]["walker_knee_r"]["peak_bw"],
                    },
                }
        report["check3_mtp_14dof_vs_lock_mtp"][key] = c3_rows

    r_base = results["subject3/walking1/X_gold_PhysOFF_sos10_normUB"]
    r_pert = results[jid_pert]
    ab = _load_arrays(r_base)
    ap = _load_arrays(r_pert)
    el = ab["elig50"].astype(bool)
    report["check2b_non_eligible_hold_zero_leakage"] = {
        "trial": "subject3/walking1",
        "non_eligible_250hz_frames_perturbed": int((~elig250_w).sum()),
        "eligible_50hz_frames_checked": int(el.sum()),
        "max_id_generalized_diff_on_eligible": float(np.max(np.abs(ab["id_vals_50"][el] - ap["id_vals_50"][el]))),
        "max_so_activation_diff_on_eligible": float(np.max(np.abs(ab["so_acts_50"][el] - ap["so_acts_50"][el]))),
        "max_jrf_diff_bw_on_eligible": float(np.max(np.abs(ab["jrf_walker_knee_r_bw"][el] - ap["jrf_walker_knee_r_bw"][el]))),
    }

    out_json = OUT_PILOT / "smoke_3trials.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Smoke test finished -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
