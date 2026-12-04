#!/usr/bin/env python3
"""Execute Phase 3 Within-OpenCap Subject Held-out Validation (subject4, 5, 9; 47 dynamic trials).

Zero-modification, zero-tuning validation of frozen M1 solver configuration (`m1_opencap_frozen_config_v1.json`):
  - Primary matrix: 47 Held-out trials x SO-PhysON x {X_gold, J, L} = 141 runs
  - Optional DJ capacity reference: 18 Held-out DJ/DJAsym trials x SO-PhysOFF x {X_gold} = 18 runs
  - Mandatory dual reporting: ALL eligible trials side-by-side with M1-Valid Gate-passing subset
    (`SO_failure_fraction <= 0.05` AND `DOF10 reserve_to_ID_ratio <= 0.05`), zero silent censoring.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from motiogen.evalkit.alignment.m1_opencap_heldout_access import (
    HELDOUT_SUBJECTS,
    OUT_DEV_PILOT,
    OUT_HELDOUT,
    install_heldout_guard,
    load_heldout_roster,
    require_heldout_trial,
)
from motiogen.evalkit.alignment.m1_opencap_metrics import (
    EMG_ALL_16_COLS,
    EMG_BILATERAL_7,
    EMG_EXTENSOR_5,
    align_emg_to_50hz,
    compare_jrf_pair,
    compute_bilateral_7ch_left_share,
    compute_emg_channel_pair_stats,
    evaluate_m1_valid_gate,
    map_so_activations_to_emg_channels,
)
from motiogen.evalkit.alignment.m1_opencap_solver import read_storage_file, run_m1_trial

VARIANTS_ORDER = (
    "walking",
    "walkingTS",
    "squats",
    "squatsAsym",
    "STS",
    "STSweakLegs",
    "DJ",
    "DJAsym",
)
NON_DJ_VARIANTS = ("walking", "walkingTS", "squats", "squatsAsym", "STS", "STSweakLegs")
DJ_VARIANTS = ("DJ", "DJAsym")

PAIRED_CONTRASTS = (
    ("squats_to_squatsAsym", "squats", "squatsAsym"),
    ("walking_to_walkingTS", "walking", "walkingTS"),
    ("STS_to_STSweakLegs", "STS", "STSweakLegs"),
    ("DJ_to_DJAsym", "DJ", "DJAsym"),
)

LOAD_CHAINS = ("X_gold", "J", "L")
MUSCLE_BASES_9 = ("soleus", "gasmed", "tibant", "recfem", "vasmed", "vaslat", "semiten", "bflh", "glmed1")
COL_TO_BASE = {col: col.split("_")[0] for col in EMG_ALL_16_COLS}


def _disclosed_clue_for(subject: str, motion: str) -> str | None:
    if subject == "subject9" and motion == "DJAsym2":
        return "DJAsym2 right-thigh interchange clue retained per opencap_optical_disposition_v2"
    return None


def _execute_one_job(job: dict[str, Any]) -> dict[str, Any]:
    out_dir = Path(job["out_dir"])
    res_json = out_dir / "result.json"
    npz_file = out_dir / "series_50hz.npz"
    if res_json.exists() and npz_file.exists() and not job.get("force_rerun", False):
        cached = json.loads(res_json.read_text(encoding="utf-8"))
        if (
            cached.get("coord_filter_policy") == job["coord_filter_policy"]
            and cached.get("lock_mtp") == job["lock_mtp"]
            and cached.get("use_muscle_physiology") == job["use_muscle_physiology"]
            and cached.get("load_name") == job["load_name"]
        ):
            return cached
    return run_m1_trial(
        record=job["record"],
        load_name=job["load_name"],
        use_muscle_physiology=job["use_muscle_physiology"],
        out_dir=out_dir,
        coord_filter_policy=job["coord_filter_policy"],
        lumbar_opt_nm=float(job["lumbar_opt_nm"]),
        arm_opt_nm=float(job["arm_opt_nm"]),
        lock_mtp=bool(job["lock_mtp"]),
        reserve_nm=float(job["reserve_nm"]),
        keep_sto_files=False,
        trial_authorizer=require_heldout_trial,
    )


def _safe_stats(vals: Sequence[float | None]) -> dict[str, float | int | None]:
    arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
    if len(arr) == 0:
        return {"n": 0, "mean": None, "median": None, "p95": None, "max": None}
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p95": float(np.quantile(arr, 0.95)),
        "max": float(np.max(arr)),
    }


def _gate_of_result(r: dict[str, Any], fail_max: float, ratio_max: float) -> dict[str, Any]:
    return evaluate_m1_valid_gate(
        so_failure_fraction=float(r["so_convergence"]["SO_failure_fraction"]),
        dof10_reserve_to_id_ratio=float(r["consistency"]["lower_dof10"]["reserve_to_ID_ratio"]),
        max_failure_fraction=fail_max,
        max_dof10_reserve_to_id_ratio=ratio_max,
    )


def _summarize_group_a_rows(sub_rows: list[dict[str, Any]], fail_max: float, ratio_max: float) -> dict[str, Any]:
    if not sub_rows:
        return {"n_trials": 0, "m1_gate_passed_trials": 0, "m1_gate_pass_fraction": None}
    tot_elig = sum(int(r["so_convergence"]["n_elig_50hz"]) for r in sub_rows)
    tot_fail = sum(int(r["so_convergence"]["n_failed_eligible"]) for r in sub_rows)
    f_fracs = [float(r["so_convergence"]["SO_failure_fraction"]) for r in sub_rows]
    gates = [_gate_of_result(r, fail_max, ratio_max) for r in sub_rows]
    n_pass = sum(1 for g in gates if g["m1_gate_passed"])
    return {
        "n_trials": len(sub_rows),
        "m1_gate_passed_trials": n_pass,
        "m1_gate_pass_fraction": float(n_pass / len(sub_rows)),
        "m1_gate_failed_so_only": sum(1 for g in gates if (not g["fail_ok"]) and g["ratio_ok"]),
        "m1_gate_failed_ratio_only": sum(1 for g in gates if g["fail_ok"] and (not g["ratio_ok"])),
        "m1_gate_failed_both": sum(1 for g in gates if (not g["fail_ok"]) and (not g["ratio_ok"])),
        "total_elig_50hz_samples": tot_elig,
        "total_failed_elig_samples": tot_fail,
        "pooled_SO_failure_fraction": float(tot_fail / max(1, tot_elig)),
        "trial_SO_failure_fraction": _safe_stats(f_fracs),
        "trials_zero_failure": sum(x == 0.0 for x in f_fracs),
        "trials_gt_5pct_failure": sum(x > 0.05 for x in f_fracs),
        "trials_gt_20pct_failure": sum(x > 0.20 for x in f_fracs),
        "dof10_reserve_rms_nm": _safe_stats([r["consistency"]["lower_dof10"]["reserve_rms_nm"] for r in sub_rows]),
        "dof10_reserve_peak_nm": _safe_stats([r["consistency"]["lower_dof10"]["reserve_peak_nm"] for r in sub_rows]),
        "dof10_reserve_to_ID_ratio": _safe_stats([r["consistency"]["lower_dof10"]["reserve_to_ID_ratio"] for r in sub_rows]),
        "dof10_converged_reserve_rms_nm": _safe_stats(
            [r["consistency"]["lower_dof10"]["converged_only_reserve_rms_nm"] for r in sub_rows]
        ),
        "dof12_reserve_rms_nm": _safe_stats([r["consistency"]["lower_dof12"]["reserve_rms_nm"] for r in sub_rows]),
        "dof12_reserve_to_ID_ratio": _safe_stats([r["consistency"]["lower_dof12"]["reserve_to_ID_ratio"] for r in sub_rows]),
        "dof14_reserve_rms_nm": _safe_stats([r["consistency"]["lower_dof14"]["reserve_rms_nm"] for r in sub_rows]),
        "dof14_reserve_peak_nm": _safe_stats([r["consistency"]["lower_dof14"]["reserve_peak_nm"] for r in sub_rows]),
        "dof14_reserve_to_ID_ratio": _safe_stats([r["consistency"]["lower_dof14"]["reserve_to_ID_ratio"] for r in sub_rows]),
        "mtp_2dof_reserve_rms_nm": _safe_stats(
            [r["consistency"]["joint_breakdown"]["mtp_2"]["reserve_rms_nm"] for r in sub_rows]
        ),
        "ankle_2dof_reserve_rms_nm": _safe_stats(
            [r["consistency"]["joint_breakdown"]["ankle_2"]["reserve_rms_nm"] for r in sub_rows]
        ),
        "knee_2dof_reserve_rms_nm": _safe_stats(
            [r["consistency"]["joint_breakdown"]["knee_2"]["reserve_rms_nm"] for r in sub_rows]
        ),
        "hip_6dof_reserve_rms_nm": _safe_stats(
            [r["consistency"]["joint_breakdown"]["hip_6"]["reserve_rms_nm"] for r in sub_rows]
        ),
        "pelvis_so_force_rms_bw": _safe_stats([r["consistency"]["pelvis_residual"]["so_force_rms_bw"] for r in sub_rows]),
        "pelvis_so_moment_rms_bwh": _safe_stats([r["consistency"]["pelvis_residual"]["so_moment_rms_bwh"] for r in sub_rows]),
        "pelvis_so_moment_rms_nm": _safe_stats([r["consistency"]["pelvis_residual"]["so_moment_rms_nm"] for r in sub_rows]),
        "upper_body_max_decoupling_nm": _safe_stats(
            [r["consistency"]["upper_body_13dof_audit"]["max_abs_decoupling_diff_converged_nm"] for r in sub_rows]
        ),
        "any_muscle_sat_099_frame_frac": _safe_stats(
            [r["consistency"]["muscle_saturation_and_effort"]["any_muscle_sat_099_frame_fraction"] for r in sub_rows]
        ),
        "entry_muscle_sat_099_frac": _safe_stats(
            [r["consistency"]["muscle_saturation_and_effort"]["pooled_muscle_sat_099_entry_fraction"] for r in sub_rows]
        ),
        "vaslat_peak_force_bw": _safe_stats(
            [
                max(
                    r["consistency"]["muscle_saturation_and_effort"]["key_muscle_peak_force_bw"].get("vaslat_r", 0.0),
                    r["consistency"]["muscle_saturation_and_effort"]["key_muscle_peak_force_bw"].get("vaslat_l", 0.0),
                )
                for r in sub_rows
            ]
        ),
        "knee_jrf_peak_bw": _safe_stats(
            [
                max(r["jrf_summary_bw"]["walker_knee_l"]["peak_bw"], r["jrf_summary_bw"]["walker_knee_r"]["peak_bw"])
                for r in sub_rows
            ]
        ),
    }


def aggregate_metric_group_a_dual(
    results_by_cell: dict[str, list[dict[str, Any]]],
    fail_max: float,
    ratio_max: float,
) -> dict[str, Any]:
    """Dual-report Metric Group A across BOTH `all_eligible_trials` AND `m1_valid_gate_passed` subsets."""
    out: dict[str, Any] = {}
    for cell_key, rows in sorted(results_by_cell.items()):
        gated_rows = [r for r in rows if _gate_of_result(r, fail_max, ratio_max)["m1_gate_passed"]]
        rejected_ledger = []
        for r in rows:
            g = _gate_of_result(r, fail_max, ratio_max)
            if not g["m1_gate_passed"]:
                rejected_ledger.append(
                    {
                        "subject": r["subject"],
                        "motion": r["motion"],
                        "variant": r["variant"],
                        "disclosed_clue": _disclosed_clue_for(r["subject"], r["motion"]),
                        "SO_failure_fraction": r["so_convergence"]["SO_failure_fraction"],
                        "dof10_reserve_rms_nm": r["consistency"]["lower_dof10"]["reserve_rms_nm"],
                        "dof10_reserve_to_ID_ratio": r["consistency"]["lower_dof10"]["reserve_to_ID_ratio"],
                        "reasons": g["reasons"],
                    }
                )

        def build_stratified(view_rows: list[dict[str, Any]]) -> dict[str, Any]:
            return {
                "all": _summarize_group_a_rows(view_rows, fail_max, ratio_max),
                "non_DJ": _summarize_group_a_rows([r for r in view_rows if r["variant"] in NON_DJ_VARIANTS], fail_max, ratio_max),
                "DJ_family": _summarize_group_a_rows([r for r in view_rows if r["variant"] in DJ_VARIANTS], fail_max, ratio_max),
                "DJ_family_excl_s9_DJAsym2": _summarize_group_a_rows(
                    [r for r in view_rows if r["variant"] in DJ_VARIANTS and not (r["subject"] == "subject9" and r["motion"] == "DJAsym2")],
                    fail_max,
                    ratio_max,
                ),
                "by_variant": {
                    v: _summarize_group_a_rows([r for r in view_rows if r["variant"] == v], fail_max, ratio_max)
                    for v in VARIANTS_ORDER
                },
                "by_subject": {
                    s: _summarize_group_a_rows([r for r in view_rows if r["subject"] == s], fail_max, ratio_max)
                    for s in HELDOUT_SUBJECTS
                },
                "by_subject_non_DJ": {
                    s: _summarize_group_a_rows(
                        [r for r in view_rows if r["subject"] == s and r["variant"] in NON_DJ_VARIANTS], fail_max, ratio_max
                    )
                    for s in HELDOUT_SUBJECTS
                },
            }

        out[cell_key] = {
            "all_eligible_trials": build_stratified(rows),
            "m1_valid_gate_passed": build_stratified(gated_rows),
            "gate_rejected_trials_disclosed": rejected_ledger,
        }
    return out


def compute_heldout_emg_asymmetry_jrf_dual(
    roster: list[dict[str, Any]],
    run_lookup: dict[tuple[str, str, str], dict[str, Any]],
    emg_audit: dict[str, Any],
    fail_max: float,
    ratio_max: float,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Compute dual-reported (all_eligible vs m1_valid_gate_passed) Metric Groups B, C, and D on Held-out."""
    emg_root = OUT_HELDOUT / "heldout_emg"

    # Subject-wide Held-out EMG P95 on eligible 50Hz grid (zero per-trial fitting, frozen Dev protocol)
    subj_emg_p95: dict[str, dict[str, float]] = {
        s: {col: float(emg_audit["subjects"][s]["channels"][col]["p95_elig50"]) for col in EMG_ALL_16_COLS}
        for s in HELDOUT_SUBJECTS
    }
    dup_pairs_by_sub = {
        s: emg_audit["subjects"][s]["near_duplicate_pairs_r_gt_0999"] for s in HELDOUT_SUBJECTS
    }

    emg_aligned_cache: dict[tuple[str, str], dict[str, Any]] = {}
    so_mapped_cache: dict[tuple[str, str, str, str], dict[str, np.ndarray]] = {}
    jrf_cache: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}
    elig_cache: dict[tuple[str, str], np.ndarray] = {}
    fail_cache: dict[tuple[str, str, str], np.ndarray] = {}
    gate_pass_cache: dict[tuple[str, str, str], bool] = {}
    subj_so_samples: dict[tuple[str, str, str, str], list[np.ndarray]] = defaultdict(list)

    for rec in roster:
        sub, mot = rec["subject"], rec["motion"]
        te, ecols, ve_raw = read_storage_file(emg_root / sub / f"{mot}_EMG.sto")
        ve_clamped = np.maximum(0.0, ve_raw)

        ref_res = run_lookup[(sub, mot, "X_gold")]
        with np.load(ref_res["arrays_npz"], allow_pickle=False) as z0:
            t50 = z0["t50"]
            elig50 = z0["elig50"].astype(bool)
        elig_cache[(sub, mot)] = elig50

        e0_clamp, v0, _ = align_emg_to_50hz(te, ve_clamped, t50, emd_ms=0.0)
        e40_clamp, v40, _ = align_emg_to_50hz(te, ve_clamped, t50, emd_ms=40.0)
        emg_aligned_cache[(sub, mot)] = {
            "0ms": {col: e0_clamp[:, i] for i, col in enumerate(ecols)},
            "40ms": {col: e40_clamp[:, i] for i, col in enumerate(ecols)},
            "valid_0ms": v0,
            "valid_40ms": v40,
        }

        for load_name in LOAD_CHAINS:
            r = run_lookup[(sub, mot, load_name)]
            gate_pass_cache[(sub, mot, load_name)] = _gate_of_result(r, fail_max, ratio_max)["m1_gate_passed"]
            with np.load(r["arrays_npz"], allow_pickle=False) as z:
                act_labels = z["act_labels"].tolist()
                so_acts = z["so_acts_50"]
                m_names = z["muscle_names"].tolist()
                m_fmax = dict(zip(m_names, z["muscle_fmax_vals"].tolist()))
                fail_cache[(sub, mot, load_name)] = z["failed_mask_50"].astype(bool)
                jrf_cache[(sub, mot, load_name)] = {
                    jn: z[f"jrf_{jn}_bw"] for jn in ("walker_knee_l", "walker_knee_r", "hip_l", "hip_r", "back")
                }
            for map_mode in ("primary", "synergist"):
                mapped = map_so_activations_to_emg_channels(act_labels, so_acts, m_fmax, mapping_mode=map_mode)
                so_mapped_cache[(sub, mot, load_name, map_mode)] = mapped
                for col in EMG_ALL_16_COLS:
                    subj_so_samples[(sub, load_name, map_mode, col)].append(mapped[col][elig50])

    subj_so_p95: dict[tuple[str, str, str, str], float] = {
        k: float(np.quantile(np.concatenate(vs), 0.95)) for k, vs in subj_so_samples.items()
    }

    # =========================================================================
    # METRIC GROUP B: 16-Channel (9 muscle groups) sEMG Alignment (Dual-Reported)
    # =========================================================================
    group_b: dict[str, Any] = {
        "heldout_duplicate_sensor_pairs_r_gt_0999": dup_pairs_by_sub,
    }
    for map_mode in ("primary", "synergist"):
        group_b[map_mode] = {}
        for load_name in LOAD_CHAINS:
            cell_b: dict[str, Any] = {}
            for lag_key, valid_key in (("0ms", "valid_0ms"), ("40ms", "valid_40ms")):
                per_trial_rows = []
                for rec in roster:
                    sub, mot, var = rec["subject"], rec["motion"], rec["variant"]
                    elig = elig_cache[(sub, mot)] & emg_aligned_cache[(sub, mot)][valid_key]
                    emg_dict = emg_aligned_cache[(sub, mot)][lag_key]
                    so_dict = so_mapped_cache[(sub, mot, load_name, map_mode)]
                    passed_gate = gate_pass_cache[(sub, mot, load_name)]

                    for col in EMG_ALL_16_COLS:
                        st = compute_emg_channel_pair_stats(
                            so_dict[col],
                            emg_dict[col],
                            elig,
                            subj_emg_p95=subj_emg_p95[sub][col],
                            subj_so_p95=subj_so_p95[(sub, load_name, map_mode, col)],
                        )
                        per_trial_rows.append(
                            {
                                "subject": sub,
                                "motion": mot,
                                "variant": var,
                                "col": col,
                                "base": COL_TO_BASE[col],
                                "m1_gate_passed": passed_gate,
                                **st,
                            }
                        )

                def agg_emg_rows(rows_sub: list[dict[str, Any]]) -> dict[str, Any]:
                    return {
                        "n_channel_trials": len(rows_sub),
                        "n_trials": len({(r["subject"], r["motion"]) for r in rows_sub}),
                        "pearson_r_mean": _safe_stats([r["pearson_r"] for r in rows_sub])["mean"],
                        "pearson_r_median": _safe_stats([r["pearson_r"] for r in rows_sub])["median"],
                        "rmse_raw_mean": _safe_stats([r["rmse_raw"] for r in rows_sub])["mean"],
                        "nrmse_emg_p95_mean": _safe_stats([r["nrmse_emg_p95"] for r in rows_sub])["mean"],
                        "shape_nrmse_p95_mean": _safe_stats([r["shape_nrmse_p95"] for r in rows_sub])["mean"],
                    }

                def build_emg_view(gate_only: bool) -> dict[str, Any]:
                    vrows = [r for r in per_trial_rows if (not gate_only) or r["m1_gate_passed"]]
                    # Also build subject-concatenated pools for this view
                    concat_pools: dict[tuple[str, str, str], tuple[list[np.ndarray], list[np.ndarray]]] = defaultdict(
                        lambda: ([], [])
                    )
                    for rec in roster:
                        sub, mot, var = rec["subject"], rec["motion"], rec["variant"]
                        if gate_only and not gate_pass_cache[(sub, mot, load_name)]:
                            continue
                        elig = elig_cache[(sub, mot)] & emg_aligned_cache[(sub, mot)][valid_key]
                        if not np.any(elig):
                            continue
                        emg_dict = emg_aligned_cache[(sub, mot)][lag_key]
                        so_dict = so_mapped_cache[(sub, mot, load_name, map_mode)]
                        for col in EMG_ALL_16_COLS:
                            for scope in ("all", "non_DJ" if var in NON_DJ_VARIANTS else "DJ_family", f"var::{var}"):
                                concat_pools[(scope, sub, col)][0].append(so_dict[col][elig])
                                concat_pools[(scope, sub, col)][1].append(emg_dict[col][elig])

                    def agg_concat(scope_name: str) -> dict[str, Any]:
                        rs: list[float] = []
                        nrmses: list[float] = []
                        by_base_r: dict[str, list[float]] = defaultdict(list)
                        by_base_nrmse: dict[str, list[float]] = defaultdict(list)
                        for sub in HELDOUT_SUBJECTS:
                            for col in EMG_ALL_16_COLS:
                                a_list, e_list = concat_pools.get((scope_name, sub, col), ([], []))
                                if not a_list:
                                    continue
                                a_cat = np.concatenate(a_list)
                                e_cat = np.concatenate(e_list)
                                st = compute_emg_channel_pair_stats(
                                    a_cat,
                                    e_cat,
                                    np.ones(len(a_cat), dtype=bool),
                                    subj_emg_p95=subj_emg_p95[sub][col],
                                    subj_so_p95=subj_so_p95[(sub, load_name, map_mode, col)],
                                )
                                if st["pearson_r"] is not None:
                                    rs.append(float(st["pearson_r"]))
                                    by_base_r[COL_TO_BASE[col]].append(float(st["pearson_r"]))
                                if st["shape_nrmse_p95"] is not None:
                                    nrmses.append(float(st["shape_nrmse_p95"]))
                                    by_base_nrmse[COL_TO_BASE[col]].append(float(st["shape_nrmse_p95"]))
                        return {
                            "n_subject_channels": len(rs),
                            "concat_pearson_r_mean": float(np.mean(rs)) if rs else None,
                            "concat_pearson_r_median": float(np.median(rs)) if rs else None,
                            "concat_shape_nrmse_mean": float(np.mean(nrmses)) if nrmses else None,
                            "by_muscle_base": {
                                b: {
                                    "concat_r_mean": float(np.mean(by_base_r[b])) if by_base_r[b] else None,
                                    "concat_shape_nrmse_mean": float(np.mean(by_base_nrmse[b])) if by_base_nrmse[b] else None,
                                }
                                for b in MUSCLE_BASES_9
                            },
                        }

                    return {
                        "trial_level": {
                            "all": agg_emg_rows(vrows),
                            "non_DJ": agg_emg_rows([r for r in vrows if r["variant"] in NON_DJ_VARIANTS]),
                            "DJ_family": agg_emg_rows([r for r in vrows if r["variant"] in DJ_VARIANTS]),
                            "DJ_family_excl_s9_DJAsym2": agg_emg_rows(
                                [r for r in vrows if r["variant"] in DJ_VARIANTS and not (r["subject"] == "subject9" and r["motion"] == "DJAsym2")]
                            ),
                            "by_variant": {
                                v: agg_emg_rows([r for r in vrows if r["variant"] == v]) for v in VARIANTS_ORDER
                            },
                            "by_muscle_base_non_DJ": {
                                b: agg_emg_rows([r for r in vrows if r["base"] == b and r["variant"] in NON_DJ_VARIANTS])
                                for b in MUSCLE_BASES_9
                            },
                            "by_muscle_base_DJ": {
                                b: agg_emg_rows([r for r in vrows if r["base"] == b and r["variant"] in DJ_VARIANTS])
                                for b in MUSCLE_BASES_9
                            },
                        },
                        "subject_concatenated": {
                            "all": agg_concat("all"),
                            "non_DJ": agg_concat("non_DJ"),
                            "DJ_family": agg_concat("DJ_family"),
                            "by_variant": {v: agg_concat(f"var::{v}") for v in VARIANTS_ORDER},
                        },
                    }

                cell_b[lag_key] = {
                    "all_eligible_trials": build_emg_view(gate_only=False),
                    "m1_valid_gate_passed": build_emg_view(gate_only=True),
                }
            group_b[map_mode][f"PhysON__{load_name}"] = cell_b

    # =========================================================================
    # METRIC GROUP C: Paired Asymmetric Contrasts (Strictly 7 Shared Symmetric Channels)
    # =========================================================================
    def compute_group_c_for_filter(gate_only: bool, exclude_s9_djasym2: bool = False) -> dict[str, Any]:
        # Per-chain, per-(subject, variant) trial averages
        out_c: dict[str, Any] = {}
        for contrast_name, base_v, asym_v in PAIRED_CONTRASTS:
            chain_fidelity: dict[str, Any] = {}
            per_chain_subject_deltas: dict[str, Any] = {}

            for load_name in LOAD_CHAINS:
                tag = f"PhysON_{load_name}"
                cell_trials: dict[tuple[str, str], list[dict[str, float | None]]] = defaultdict(list)
                for rec in roster:
                    sub, mot, var = rec["subject"], rec["motion"], rec["variant"]
                    if var not in (base_v, asym_v):
                        continue
                    if exclude_s9_djasym2 and sub == "subject9" and mot == "DJAsym2":
                        continue
                    if gate_only and not gate_pass_cache[(sub, mot, load_name)]:
                        continue
                    elig = elig_cache[(sub, mot)] & emg_aligned_cache[(sub, mot)]["valid_0ms"]
                    emg_0 = emg_aligned_cache[(sub, mot)]["0ms"]
                    so_sy = so_mapped_cache[(sub, mot, load_name, "synergist")]
                    so_g_sy = so_mapped_cache[(sub, mot, "X_gold", "synergist")]
                    jrf_d = jrf_cache[(sub, mot, load_name)]
                    jrf_g = jrf_cache[(sub, mot, "X_gold")]

                    kl = float(np.nanmean(jrf_d["walker_knee_l"][elig]))
                    kr = float(np.nanmean(jrf_d["walker_knee_r"][elig]))
                    hl = float(np.nanmean(jrf_d["hip_l"][elig]))
                    hr = float(np.nanmean(jrf_d["hip_r"][elig]))

                    gkl = float(np.nanmean(jrf_g["walker_knee_l"][elig]))
                    gkr = float(np.nanmean(jrf_g["walker_knee_r"][elig]))
                    ghl = float(np.nanmean(jrf_g["hip_l"][elig]))
                    ghr = float(np.nanmean(jrf_g["hip_r"][elig]))

                    cell_trials[(sub, var)].append(
                        {
                            "emg_7ch_raw_left_share": compute_bilateral_7ch_left_share(emg_0, elig, EMG_BILATERAL_7)["left_share"],
                            "emg_7ch_p95norm_left_share": compute_bilateral_7ch_left_share(
                                emg_0, elig, EMG_BILATERAL_7, channel_scales=subj_emg_p95[sub]
                            )["left_share"],
                            "emg_5ext_p95norm_left_share": compute_bilateral_7ch_left_share(
                                emg_0, elig, EMG_EXTENSOR_5, channel_scales=subj_emg_p95[sub]
                            )["left_share"],
                            "so_7ch_left_share": compute_bilateral_7ch_left_share(so_sy, elig, EMG_BILATERAL_7)["left_share"],
                            "so_5ext_left_share": compute_bilateral_7ch_left_share(so_sy, elig, EMG_EXTENSOR_5)["left_share"],
                            "knee_jrf_left_share": kl / (kl + kr) if (kl + kr) > 1e-12 else None,
                            "hip_jrf_left_share": hl / (hl + hr) if (hl + hr) > 1e-12 else None,
                            "Xgold_so_7ch_left_share": compute_bilateral_7ch_left_share(so_g_sy, elig, EMG_BILATERAL_7)["left_share"],
                            "Xgold_knee_jrf_left_share": gkl / (gkl + gkr) if (gkl + gkr) > 1e-12 else None,
                            "Xgold_hip_jrf_left_share": ghl / (ghl + ghr) if (ghl + ghr) > 1e-12 else None,
                        }
                    )

                subj_means: dict[tuple[str, str], dict[str, float]] = {}
                for (sub, var), rlist in cell_trials.items():
                    keys = rlist[0].keys()
                    subj_means[(sub, var)] = {
                        k: float(np.mean([r[k] for r in rlist if r[k] is not None and np.isfinite(r[k])]))
                        for k in keys
                        if any(r[k] is not None and np.isfinite(r[k]) for r in rlist)
                    }

                paired_subs = [s for s in HELDOUT_SUBJECTS if (s, base_v) in subj_means and (s, asym_v) in subj_means]
                sub_detail = {}
                for s in paired_subs:
                    bmap = subj_means[(s, base_v)]
                    amap = subj_means[(s, asym_v)]
                    sub_detail[s] = {
                        "n_trials_base": len(cell_trials[(s, base_v)]),
                        "n_trials_asym": len(cell_trials[(s, asym_v)]),
                        "base_left_share": bmap,
                        "asym_left_share": amap,
                        "delta_asym_minus_base": {k: float(amap[k] - bmap[k]) for k in bmap if k in amap},
                    }
                per_chain_subject_deltas[tag] = sub_detail

                if paired_subs:
                    emg_ds = [sub_detail[s]["delta_asym_minus_base"]["emg_7ch_p95norm_left_share"] for s in paired_subs]
                    so_ds = [sub_detail[s]["delta_asym_minus_base"]["so_7ch_left_share"] for s in paired_subs]
                    knee_ds = [sub_detail[s]["delta_asym_minus_base"]["knee_jrf_left_share"] for s in paired_subs]
                    hip_ds = [sub_detail[s]["delta_asym_minus_base"]["hip_jrf_left_share"] for s in paired_subs]
                    g_so_ds = [sub_detail[s]["delta_asym_minus_base"]["Xgold_so_7ch_left_share"] for s in paired_subs]
                    g_knee_ds = [sub_detail[s]["delta_asym_minus_base"]["Xgold_knee_jrf_left_share"] for s in paired_subs]
                    g_hip_ds = [sub_detail[s]["delta_asym_minus_base"]["Xgold_hip_jrf_left_share"] for s in paired_subs]

                    n_p = len(paired_subs)
                    chain_fidelity[tag] = {
                        "paired_subjects": paired_subs,
                        "n_paired_subjects": n_p,
                        "so7ch_vs_emg7ch_sign_agree": f"{sum(np.sign(a) == np.sign(b) for a, b in zip(so_ds, emg_ds))}/{n_p}",
                        "so7ch_vs_emg7ch_sign_wins": int(sum(np.sign(a) == np.sign(b) for a, b in zip(so_ds, emg_ds))),
                        "so7ch_vs_emg7ch_delta_mae": float(np.mean(np.abs(np.array(so_ds) - np.array(emg_ds)))),
                        "knee_jrf_vs_emg7ch_sign_agree": f"{sum(np.sign(a) == np.sign(b) for a, b in zip(knee_ds, emg_ds))}/{n_p}",
                        "so7ch_vs_Xgold_sign_agree": f"{sum(np.sign(a) == np.sign(b) for a, b in zip(so_ds, g_so_ds))}/{n_p}",
                        "so7ch_vs_Xgold_delta_mae": float(np.mean(np.abs(np.array(so_ds) - np.array(g_so_ds)))),
                        "knee_jrf_vs_Xgold_sign_agree": f"{sum(np.sign(a) == np.sign(b) for a, b in zip(knee_ds, g_knee_ds))}/{n_p}",
                        "knee_jrf_vs_Xgold_delta_mae": float(np.mean(np.abs(np.array(knee_ds) - np.array(g_knee_ds)))),
                        "hip_jrf_vs_Xgold_sign_agree": f"{sum(np.sign(a) == np.sign(b) for a, b in zip(hip_ds, g_hip_ds))}/{n_p}",
                        "hip_jrf_vs_Xgold_delta_mae": float(np.mean(np.abs(np.array(hip_ds) - np.array(g_hip_ds)))),
                    }
                else:
                    chain_fidelity[tag] = {"paired_subjects": [], "n_paired_subjects": 0}

            out_c[contrast_name] = {
                "chain_fidelity": chain_fidelity,
                "per_chain_subject_details": per_chain_subject_deltas,
            }
        return out_c

    group_c = {
        "all_eligible_trials": compute_group_c_for_filter(gate_only=False, exclude_s9_djasym2=False),
        "m1_valid_gate_passed": compute_group_c_for_filter(gate_only=True, exclude_s9_djasym2=False),
        "all_eligible_excl_s9_DJAsym2_sensitivity": compute_group_c_for_filter(gate_only=False, exclude_s9_djasym2=True),
    }

    # =========================================================================
    # METRIC GROUP D: X_gold -> J / L Propagation on Knee & Hip 3D JRF (BW) (Dual-Reported)
    # =========================================================================
    group_d: dict[str, Any] = {"PhysON": {}}
    for pred_load in ("J", "L"):
        trial_d_rows = []
        for rec in roster:
            sub, mot, var = rec["subject"], rec["motion"], rec["variant"]
            elig = elig_cache[(sub, mot)]
            conv_both = elig & (~fail_cache[(sub, mot, "X_gold")]) & (~fail_cache[(sub, mot, pred_load)])
            g_jrf = jrf_cache[(sub, mot, "X_gold")]
            p_jrf = jrf_cache[(sub, mot, pred_load)]

            row_d: dict[str, Any] = {
                "subject": sub,
                "motion": mot,
                "variant": var,
                "disclosed_clue": _disclosed_clue_for(sub, mot),
                "pred_gate_passed": gate_pass_cache[(sub, mot, pred_load)],
                "gold_gate_passed": gate_pass_cache[(sub, mot, "X_gold")],
                "both_gates_passed": gate_pass_cache[(sub, mot, pred_load)] and gate_pass_cache[(sub, mot, "X_gold")],
            }
            for mask_label, m_arr in (("all_eligible", elig), ("jointly_converged", conv_both)):
                kl = compare_jrf_pair(p_jrf["walker_knee_l"], g_jrf["walker_knee_l"], m_arr)
                kr = compare_jrf_pair(p_jrf["walker_knee_r"], g_jrf["walker_knee_r"], m_arr)
                hl = compare_jrf_pair(p_jrf["hip_l"], g_jrf["hip_l"], m_arr)
                hr = compare_jrf_pair(p_jrf["hip_r"], g_jrf["hip_r"], m_arr)

                def _pair_comb(a: dict[str, Any], b: dict[str, Any], metric: str, worse: bool = False) -> float | None:
                    va, vb = a.get(metric), b.get(metric)
                    vals = [x for x in (va, vb) if x is not None and np.isfinite(x)]
                    if not vals:
                        return None
                    return float(max(vals) if worse else np.mean(vals))

                row_d[mask_label] = {
                    "n_frames": kl["n"],
                    "knee_mean_rmse_bw": _pair_comb(kl, kr, "rmse_bw", worse=False),
                    "knee_worse_rmse_bw": _pair_comb(kl, kr, "rmse_bw", worse=True),
                    "knee_mean_signed_peak_diff_bw": _pair_comb(kl, kr, "signed_peak_diff_bw", worse=False),
                    "knee_worse_abs_peak_err_bw": _pair_comb(kl, kr, "abs_peak_error_bw", worse=True),
                    "knee_mean_pearson_r": _pair_comb(kl, kr, "pearson_r", worse=False),
                    "hip_mean_rmse_bw": _pair_comb(hl, hr, "rmse_bw", worse=False),
                    "hip_worse_rmse_bw": _pair_comb(hl, hr, "rmse_bw", worse=True),
                    "hip_mean_signed_peak_diff_bw": _pair_comb(hl, hr, "signed_peak_diff_bw", worse=False),
                    "hip_worse_abs_peak_err_bw": _pair_comb(hl, hr, "abs_peak_error_bw", worse=True),
                    "hip_mean_pearson_r": _pair_comb(hl, hr, "pearson_r", worse=False),
                }
            trial_d_rows.append(row_d)

        def summarize_d_subset(sub_rows: list[dict[str, Any]], mask_label: str) -> dict[str, Any]:
            return {
                "n_trials_total": len(sub_rows),
                "n_trials_with_frames": sum((r[mask_label]["n_frames"] or 0) > 0 for r in sub_rows),
                "knee_mean_rmse_bw": _safe_stats([r[mask_label]["knee_mean_rmse_bw"] for r in sub_rows]),
                "knee_worse_rmse_bw": _safe_stats([r[mask_label]["knee_worse_rmse_bw"] for r in sub_rows]),
                "knee_signed_peak_diff_bw": _safe_stats([r[mask_label]["knee_mean_signed_peak_diff_bw"] for r in sub_rows]),
                "knee_worse_abs_peak_err_bw": _safe_stats([r[mask_label]["knee_worse_abs_peak_err_bw"] for r in sub_rows]),
                "knee_pearson_r": _safe_stats([r[mask_label]["knee_mean_pearson_r"] for r in sub_rows]),
                "hip_mean_rmse_bw": _safe_stats([r[mask_label]["hip_mean_rmse_bw"] for r in sub_rows]),
                "hip_worse_rmse_bw": _safe_stats([r[mask_label]["hip_worse_rmse_bw"] for r in sub_rows]),
                "hip_signed_peak_diff_bw": _safe_stats([r[mask_label]["hip_mean_signed_peak_diff_bw"] for r in sub_rows]),
                "hip_worse_abs_peak_err_bw": _safe_stats([r[mask_label]["hip_worse_abs_peak_err_bw"] for r in sub_rows]),
                "hip_pearson_r": _safe_stats([r[mask_label]["hip_mean_pearson_r"] for r in sub_rows]),
            }

        def build_d_trial_view(rows_view: list[dict[str, Any]], mask_label: str) -> dict[str, Any]:
            return {
                "all": summarize_d_subset(rows_view, mask_label),
                "non_DJ": summarize_d_subset([r for r in rows_view if r["variant"] in NON_DJ_VARIANTS], mask_label),
                "DJ_family": summarize_d_subset([r for r in rows_view if r["variant"] in DJ_VARIANTS], mask_label),
                "DJ_family_excl_s9_DJAsym2": summarize_d_subset(
                    [r for r in rows_view if r["variant"] in DJ_VARIANTS and not (r["subject"] == "subject9" and r["motion"] == "DJAsym2")],
                    mask_label,
                ),
                "by_variant": {
                    v: summarize_d_subset([r for r in rows_view if r["variant"] == v], mask_label) for v in VARIANTS_ORDER
                },
                "by_subject_non_DJ": {
                    s: summarize_d_subset(
                        [r for r in rows_view if r["subject"] == s and r["variant"] in NON_DJ_VARIANTS], mask_label
                    )
                    for s in HELDOUT_SUBJECTS
                },
            }

        pred_gated_rows = [r for r in trial_d_rows if r["pred_gate_passed"]]
        both_gated_rows = [r for r in trial_d_rows if r["both_gates_passed"]]

        group_d["PhysON"][f"{pred_load}_vs_X_gold"] = {
            "all_eligible_trials": {
                "all_eligible_frames": build_d_trial_view(trial_d_rows, "all_eligible"),
                "jointly_converged_frames": build_d_trial_view(trial_d_rows, "jointly_converged"),
            },
            "m1_valid_gate_passed_pred_chain": {
                "all_eligible_frames": build_d_trial_view(pred_gated_rows, "all_eligible"),
                "jointly_converged_frames": build_d_trial_view(pred_gated_rows, "jointly_converged"),
            },
            "m1_valid_gate_passed_both_chains": {
                "all_eligible_frames": build_d_trial_view(both_gated_rows, "all_eligible"),
                "jointly_converged_frames": build_d_trial_view(both_gated_rows, "jointly_converged"),
            },
            "per_trial": trial_d_rows,
        }

    return group_b, group_c, group_d


def compute_dev_baseline_gate_comparison(fail_max: float, ratio_max: float) -> dict[str, Any]:
    """Read top-level Phase 2 `dev_pilot_results.json` to build an exact Dev-vs-Held-out reference table."""
    dev_path = OUT_DEV_PILOT / "dev_pilot_results.json"
    dev_data = json.loads(dev_path.read_text(encoding="utf-8"))
    out_dev_gate: dict[str, Any] = {}

    for load_name in LOAD_CHAINS:
        cell_key = f"PhysON__{load_name}"
        ledger = dev_data["per_trial_ledger"][cell_key]

        def summarize_dev_ledger(sub_l: list[dict[str, Any]]) -> dict[str, Any]:
            if not sub_l:
                return {"n_trials": 0}
            gates = [
                evaluate_m1_valid_gate(float(x["SO_failure_fraction"]), float(x["dof10_reserve_to_ID_ratio"]), fail_max, ratio_max)
                for x in sub_l
            ]
            passed = [x for x, g in zip(sub_l, gates) if g["m1_gate_passed"]]
            tot_e = sum(int(x["n_elig_50hz"]) for x in sub_l)
            tot_f = sum(int(x["n_failed_elig"]) for x in sub_l)
            tot_e_g = sum(int(x["n_elig_50hz"]) for x in passed)
            tot_f_g = sum(int(x["n_failed_elig"]) for x in passed)
            return {
                "n_trials_all": len(sub_l),
                "m1_gate_passed_trials": len(passed),
                "m1_gate_pass_fraction": float(len(passed) / len(sub_l)),
                "all_pooled_SO_failure_fraction": float(tot_f / max(1, tot_e)),
                "all_dof10_reserve_rms_nm_mean": _safe_stats([x["dof10_reserve_rms_nm"] for x in sub_l])["mean"],
                "all_dof10_reserve_to_ID_ratio_mean": _safe_stats([x["dof10_reserve_to_ID_ratio"] for x in sub_l])["mean"],
                "gated_pooled_SO_failure_fraction": float(tot_f_g / max(1, tot_e_g)) if passed else None,
                "gated_dof10_reserve_rms_nm_mean": _safe_stats([x["dof10_reserve_rms_nm"] for x in passed])["mean"],
                "gated_dof10_reserve_to_ID_ratio_mean": _safe_stats([x["dof10_reserve_to_ID_ratio"] for x in passed])["mean"],
            }

        out_dev_gate[cell_key] = {
            "all_47": summarize_dev_ledger(ledger),
            "non_DJ_29": summarize_dev_ledger([x for x in ledger if x["variant"] in NON_DJ_VARIANTS]),
            "DJ_family_18": summarize_dev_ledger([x for x in ledger if x["variant"] in DJ_VARIANTS]),
            "by_variant": {v: summarize_dev_ledger([x for x in ledger if x["variant"] == v]) for v in VARIANTS_ORDER},
            "gate_rejected_trials": [
                {
                    "subject": x["subject"],
                    "motion": x["motion"],
                    "variant": x["variant"],
                    "SO_failure_fraction": x["SO_failure_fraction"],
                    "dof10_reserve_rms_nm": x["dof10_reserve_rms_nm"],
                    "dof10_reserve_to_ID_ratio": x["dof10_reserve_to_ID_ratio"],
                }
                for x in ledger
                if not evaluate_m1_valid_gate(
                    float(x["SO_failure_fraction"]), float(x["dof10_reserve_to_ID_ratio"]), fail_max, ratio_max
                )["m1_gate_passed"]
            ],
        }

    return {
        "dev_m1_valid_gate_audit": out_dev_gate,
        "dev_group_B_synergist_summary": {
            load_name: {
                lag: dev_data["metric_group_B_emg_alignment"]["synergist"][load_name]["PhysON"][lag]["trial_level_dedup_s11"]
                for lag in ("0ms", "40ms")
            }
            for load_name in LOAD_CHAINS
        },
        "dev_group_C_paired_asymmetry": {
            cname: {
                f"PhysON_{load_name}": dev_data["metric_group_C_paired_asymmetry"][cname]["chain_fidelity"][f"PhysON_{load_name}"]
                for load_name in LOAD_CHAINS
            }
            for cname, _, _ in PAIRED_CONTRASTS
        },
        "dev_group_D_jrf_propagation": dev_data["metric_group_D_jrf_propagation"]["PhysON"],
    }


def main() -> None:
    guard_info = install_heldout_guard(allow_notes_write=True)
    frozen_cfg = guard_info["config"]
    f_params = frozen_cfg["frozen_solver_parameters"]
    gate_cfg = frozen_cfg["m1_valid_trial_gate"]
    fail_max = float(gate_cfg["SO_failure_fraction_max"])
    ratio_max = float(gate_cfg["dof10_reserve_to_ID_ratio_max"])

    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-index", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=None)
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--skip-dj-physoff-ref", action="store_true")
    parser.add_argument("--force-rerun", action="store_true")
    opts = parser.parse_args()

    t0 = time.monotonic()
    roster = load_heldout_roster()
    emg_audit = json.loads((OUT_HELDOUT / "heldout_emg_audit.json").read_text(encoding="utf-8"))

    # 1. Build 47 x 3 = 141 primary frozen SO-PhysON jobs + 18 optional DJ SO-PhysOFF X_gold capacity reference jobs
    runs_root = OUT_HELDOUT / "runs_14dof"
    dj_ref_root = OUT_HELDOUT / "runs_dj_physoff_ref"
    jobs: list[dict[str, Any]] = []

    for rec in roster:
        for load_name in LOAD_CHAINS:
            jobs.append(
                {
                    "job_kind": "primary_physon",
                    "record": rec,
                    "mode_tag": "PhysON",
                    "use_muscle_physiology": bool(f_params["use_muscle_physiology"]),
                    "load_name": load_name,
                    "coord_filter_policy": str(f_params["coord_filter_policy"]),
                    "lumbar_opt_nm": float(f_params["upper_body_13dof_lumbar_optimal_force_nm"]),
                    "arm_opt_nm": float(f_params["upper_body_13dof_arm_optimal_force_nm"]),
                    "lock_mtp": bool(f_params["lock_mtp"]),
                    "reserve_nm": float(f_params["lower_limb_reserve_optimal_force_nm"]),
                    "force_rerun": opts.force_rerun,
                    "out_dir": str(runs_root / rec["subject"] / rec["motion"] / f"{load_name}_PhysON"),
                }
            )
        if (not opts.skip_dj_physoff_ref) and rec["variant"] in DJ_VARIANTS:
            jobs.append(
                {
                    "job_kind": "dj_physoff_capacity_ref",
                    "record": rec,
                    "mode_tag": "PhysOFF",
                    "use_muscle_physiology": False,
                    "load_name": "X_gold",
                    "coord_filter_policy": str(f_params["coord_filter_policy"]),
                    "lumbar_opt_nm": float(f_params["upper_body_13dof_lumbar_optimal_force_nm"]),
                    "arm_opt_nm": float(f_params["upper_body_13dof_arm_optimal_force_nm"]),
                    "lock_mtp": bool(f_params["lock_mtp"]),
                    "reserve_nm": float(f_params["lower_limb_reserve_optimal_force_nm"]),
                    "force_rerun": opts.force_rerun,
                    "out_dir": str(dj_ref_root / rec["subject"] / rec["motion"] / "X_gold_PhysOFF"),
                }
            )

    # Deterministic LPT sort so round-robin sharding distributes long squats/STS trials evenly
    jobs.sort(
        key=lambda j: (
            -int(j["record"].get("source_optical_frames", 0)),
            j["record"]["subject"],
            j["record"]["motion"],
            j["job_kind"],
            j["load_name"],
        )
    )

    if opts.shard_index is not None and opts.num_shards is not None:
        shard_jobs = jobs[opts.shard_index :: opts.num_shards]
        print(
            f"[Held-out Shard {opts.shard_index}/{opts.num_shards}] Running {len(shard_jobs)}/{len(jobs)} jobs "
            f"(frozen policy={f_params['coord_filter_policy']})...",
            flush=True,
        )
        for idx, j in enumerate(shard_jobs, 1):
            res = _execute_one_job(j)
            if idx % 4 == 0 or idx == len(shard_jobs):
                print(
                    f"  [Shard {opts.shard_index}] {idx}/{len(shard_jobs)} ({time.monotonic() - t0:.1f}s) "
                    f"{res['subject']}/{res['motion']} {j['mode_tag']}__{j['load_name']} "
                    f"fail={res['so_convergence']['SO_failure_fraction']:.3f} "
                    f"res10_rat={res['consistency']['lower_dof10']['reserve_to_ID_ratio']:.4f}",
                    flush=True,
                )
        return

    if not opts.aggregate_only:
        print(f"Running {len(jobs)} Held-out jobs sequentially...", flush=True)
        for j in jobs:
            _execute_one_job(j)

    primary_by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
    dj_ref_rows: list[dict[str, Any]] = []
    run_lookup: dict[tuple[str, str, str], dict[str, Any]] = {}

    for j in jobs:
        res_json = Path(j["out_dir"]) / "result.json"
        if not res_json.exists():
            raise FileNotFoundError(f"Missing Held-out run output: {res_json}")
        res = json.loads(res_json.read_text(encoding="utf-8"))
        if j["job_kind"] == "primary_physon":
            cell_key = f"PhysON__{j['load_name']}"
            primary_by_cell[cell_key].append(res)
            run_lookup[(res["subject"], res["motion"], j["load_name"])] = res
        else:
            dj_ref_rows.append(res)

    for k in primary_by_cell:
        primary_by_cell[k].sort(key=lambda r: (r["subject"], r["motion"]))
    dj_ref_rows.sort(key=lambda r: (r["subject"], r["motion"]))

    group_a = aggregate_metric_group_a_dual(primary_by_cell, fail_max=fail_max, ratio_max=ratio_max)
    dj_physoff_ref_summary = (
        _summarize_group_a_rows(dj_ref_rows, fail_max=fail_max, ratio_max=ratio_max) if dj_ref_rows else None
    )
    group_b, group_c, group_d = compute_heldout_emg_asymmetry_jrf_dual(
        roster=roster,
        run_lookup=run_lookup,
        emg_audit=emg_audit,
        fail_max=fail_max,
        ratio_max=ratio_max,
    )
    dev_reference = compute_dev_baseline_gate_comparison(fail_max=fail_max, ratio_max=ratio_max)

    per_trial_ledger = {}
    for cell, rows in sorted(primary_by_cell.items()):
        per_trial_ledger[cell] = []
        for r in rows:
            g = _gate_of_result(r, fail_max=fail_max, ratio_max=ratio_max)
            per_trial_ledger[cell].append(
                {
                    "subject": r["subject"],
                    "motion": r["motion"],
                    "variant": r["variant"],
                    "disclosed_clue": _disclosed_clue_for(r["subject"], r["motion"]),
                    "m1_gate_passed": g["m1_gate_passed"],
                    "m1_gate_reasons": g["reasons"],
                    "n_elig_50hz": r["so_convergence"]["n_elig_50hz"],
                    "n_failed_elig": r["so_convergence"]["n_failed_eligible"],
                    "SO_failure_fraction": r["so_convergence"]["SO_failure_fraction"],
                    "dof10_reserve_rms_nm": r["consistency"]["lower_dof10"]["reserve_rms_nm"],
                    "dof10_reserve_to_ID_ratio": r["consistency"]["lower_dof10"]["reserve_to_ID_ratio"],
                    "dof14_reserve_rms_nm": r["consistency"]["lower_dof14"]["reserve_rms_nm"],
                    "dof14_reserve_to_ID_ratio": r["consistency"]["lower_dof14"]["reserve_to_ID_ratio"],
                    "mtp_reserve_rms_nm": r["consistency"]["joint_breakdown"]["mtp_2"]["reserve_rms_nm"],
                    "pelvis_so_force_rms_bw": r["consistency"]["pelvis_residual"]["so_force_rms_bw"],
                    "pelvis_so_moment_rms_nm": r["consistency"]["pelvis_residual"]["so_moment_rms_nm"],
                    "any_muscle_sat_099_frac": r["consistency"]["muscle_saturation_and_effort"]["any_muscle_sat_099_frame_fraction"],
                    "vaslat_peak_force_bw": max(
                        r["consistency"]["muscle_saturation_and_effort"]["key_muscle_peak_force_bw"].get("vaslat_r", 0.0),
                        r["consistency"]["muscle_saturation_and_effort"]["key_muscle_peak_force_bw"].get("vaslat_l", 0.0),
                    ),
                    "knee_l_peak_bw": r["jrf_summary_bw"]["walker_knee_l"]["peak_bw"],
                    "knee_r_peak_bw": r["jrf_summary_bw"]["walker_knee_r"]["peak_bw"],
                    "hip_l_peak_bw": r["jrf_summary_bw"]["hip_l"]["peak_bw"],
                    "hip_r_peak_bw": r["jrf_summary_bw"]["hip_r"]["peak_bw"],
                }
            )

    s9_djasym2_ledger = {
        cell: next(x for x in rows if x["subject"] == "subject9" and x["motion"] == "DJAsym2")
        for cell, rows in per_trial_ledger.items()
    }

    full_output = {
        "schema": "m1-opencap-heldout-validation-v1",
        "honest_scope": frozen_cfg["honest_scope_label"],
        "frozen_config_manifest": "config/evalkit_osim_alignment_v1/m1_opencap_frozen_config_v1.json",
        "subject_split_manifest": "config/evalkit_osim_alignment_v1/m1_opencap_subject_split_v1.json",
        "heldout_subjects": list(HELDOUT_SUBJECTS),
        "n_heldout_dynamic_trials": len(roster),
        "n_primary_physon_runs": sum(len(v) for v in primary_by_cell.values()),
        "n_optional_dj_physoff_ref_runs": len(dj_ref_rows),
        "m1_valid_trial_gate": gate_cfg,
        "elapsed_seconds_aggregation": round(time.monotonic() - t0, 2),
        "metric_group_A_consistency_dual": group_a,
        "dj_18_physoff_Xgold_capacity_reference": dj_physoff_ref_summary,
        "metric_group_B_emg_alignment_dual": group_b,
        "metric_group_C_paired_asymmetry_dual": group_c,
        "metric_group_D_jrf_propagation_dual": group_d,
        "subject9_DJAsym2_disclosed_trial_audit": s9_djasym2_ledger,
        "dev_baseline_reference": dev_reference,
        "per_trial_ledger": per_trial_ledger,
    }

    ext_path = OUT_HELDOUT / "heldout_validation_results.json"
    ext_path.write_text(json.dumps(full_output, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Within-OpenCap Subject Held-out validation results -> {ext_path}", flush=True)


if __name__ == "__main__":
    main()
