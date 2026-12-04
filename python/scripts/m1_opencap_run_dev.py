#!/usr/bin/env python3
"""Execute full Phase 2 M1 Dev Pilot (47 trials x 2x3 matrix) and compute Metrics A, B, C, D."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import pearsonr

from motiogen.evalkit.alignment.m1_opencap_access import (
    DEV_SUBJECTS,
    OUT_PILOT,
    ROOT,
    X42_OUT,
    install_guard,
    load_dev_roster,
)
from motiogen.evalkit.alignment.m1_opencap_metrics import (
    EMG_ALL_16_COLS,
    EMG_BILATERAL_7,
    EMG_EXTENSOR_5,
    EMG_PRIMARY_MAP,
    EMG_SYNERGIST_MAP,
    align_emg_to_50hz,
    compare_jrf_pair,
    compute_bilateral_7ch_left_share,
    compute_emg_channel_pair_stats,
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
SOLVER_MODES = (("PhysON", True), ("PhysOFF", False))


def _worker_init() -> None:
    install_guard()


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
        lumbar_opt_nm=250.0,
        arm_opt_nm=100.0,
        lock_mtp=job["lock_mtp"],
        reserve_nm=1.0,
        keep_sto_files=False,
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


def aggregate_metric_group_a(results_by_cell: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Aggregate Metric Group A (numerical self-consistency & gate audit) by cell, variant, non-DJ vs DJ, and subject."""
    out: dict[str, Any] = {}
    for cell_key, rows in sorted(results_by_cell.items()):
        def summarize_subset(sub_rows: list[dict[str, Any]]) -> dict[str, Any]:
            if not sub_rows:
                return {"n_trials": 0}
            tot_elig = sum(r["so_convergence"]["n_elig_50hz"] for r in sub_rows)
            tot_fail = sum(r["so_convergence"]["n_failed_eligible"] for r in sub_rows)
            f_fracs = [r["so_convergence"]["SO_failure_fraction"] for r in sub_rows]
            return {
                "n_trials": len(sub_rows),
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

        out[cell_key] = {
            "all_47": summarize_subset(rows),
            "non_DJ_29": summarize_subset([r for r in rows if r["variant"] in NON_DJ_VARIANTS]),
            "DJ_family_18": summarize_subset([r for r in rows if r["variant"] in DJ_VARIANTS]),
            "by_variant": {v: summarize_subset([r for r in rows if r["variant"] == v]) for v in VARIANTS_ORDER},
            "by_subject": {s: summarize_subset([r for r in rows if r["subject"] == s]) for s in DEV_SUBJECTS},
        }
    return out


def compute_emg_and_asymmetry_and_jrf(
    roster: list[dict[str, Any]],
    run_lookup: dict[tuple[str, str, str, str], dict[str, Any]],
    emg_audit: dict[str, Any],
    tag_prefix: str = "",
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Compute Metric Groups B (EMG alignment), C (Paired asymmetry on 7 bilateral ch + JRF), and D (JRF X_gold->J/L)."""
    emg_root = OUT_PILOT / "dev_emg"

    # Subject-wide EMG P95 on eligible 50Hz grid (already computed in dev_emg_audit.json, zero per-trial fitting!)
    subj_emg_p95: dict[str, dict[str, float]] = {
        s: {col: float(emg_audit["subjects"][s]["channels"][col]["p95_elig50"]) for col in EMG_ALL_16_COLS}
        for s in DEV_SUBJECTS
    }

    # Preload 50 Hz arrays for all (sub, mot, mode, load) + aligned EMG
    emg_aligned_cache: dict[tuple[str, str], dict[str, Any]] = {}
    so_mapped_cache: dict[tuple[str, str, str, str, str], dict[str, np.ndarray]] = {}
    jrf_cache: dict[tuple[str, str, str, str], dict[str, np.ndarray]] = {}
    elig_cache: dict[tuple[str, str], np.ndarray] = {}
    fail_cache: dict[tuple[str, str, str, str], np.ndarray] = {}

    # Also compute subject-wide SO P95 per (sub, mode, load, map_mode, col) for shape_nrmse
    subj_so_samples: dict[tuple[str, str, str, str, str], list[np.ndarray]] = defaultdict(list)

    for rec in roster:
        sub, mot = rec["subject"], rec["motion"]
        te, ecols, ve_raw = read_storage_file(emg_root / sub / f"{mot}_EMG.sto")
        ve_clamped = np.maximum(0.0, ve_raw)  # remove negative cubic-spline ringing

        # Reference 50Hz grid from X_gold PhysOFF
        ref_res = run_lookup[(sub, mot, "PhysOFF", "X_gold")]
        with np.load(ref_res["arrays_npz"], allow_pickle=False) as z0:
            t50 = z0["t50"]
            elig50 = z0["elig50"].astype(bool)
        elig_cache[(sub, mot)] = elig50

        e0_clamp, v0, _ = align_emg_to_50hz(te, ve_clamped, t50, emd_ms=0.0)
        e40_clamp, v40, _ = align_emg_to_50hz(te, ve_clamped, t50, emd_ms=40.0)
        e0_raw, _, _ = align_emg_to_50hz(te, ve_raw, t50, emd_ms=0.0)
        emg_aligned_cache[(sub, mot)] = {
            "0ms": {col: e0_clamp[:, i] for i, col in enumerate(ecols)},
            "40ms": {col: e40_clamp[:, i] for i, col in enumerate(ecols)},
            "0ms_unclamped": {col: e0_raw[:, i] for i, col in enumerate(ecols)},
            "valid_0ms": v0,
            "valid_40ms": v40,
        }

        for mode_tag, _ in SOLVER_MODES:
            for load_name in LOAD_CHAINS:
                r = run_lookup[(sub, mot, mode_tag, load_name)]
                with np.load(r["arrays_npz"], allow_pickle=False) as z:
                    act_labels = z["act_labels"].tolist()
                    so_acts = z["so_acts_50"]
                    m_names = z["muscle_names"].tolist()
                    m_fmax = dict(zip(m_names, z["muscle_fmax_vals"].tolist()))
                    fail_cache[(sub, mot, mode_tag, load_name)] = z["failed_mask_50"].astype(bool)
                    jrf_cache[(sub, mot, mode_tag, load_name)] = {
                        jn: z[f"jrf_{jn}_bw"] for jn in ("walker_knee_l", "walker_knee_r", "hip_l", "hip_r", "back")
                    }
                for map_mode in ("primary", "synergist"):
                    mapped = map_so_activations_to_emg_channels(act_labels, so_acts, m_fmax, mapping_mode=map_mode)
                    so_mapped_cache[(sub, mot, mode_tag, load_name, map_mode)] = mapped
                    for col in EMG_ALL_16_COLS:
                        subj_so_samples[(sub, mode_tag, load_name, map_mode, col)].append(mapped[col][elig50])

    subj_so_p95: dict[tuple[str, str, str, str, str], float] = {
        k: float(np.quantile(np.concatenate(vs), 0.95)) for k, vs in subj_so_samples.items()
    }

    # =========================================================================
    # METRIC GROUP B: 16-Channel (9 muscle groups) sEMG Alignment
    # =========================================================================
    MUSCLE_BASES_9 = ("soleus", "gasmed", "tibant", "recfem", "vasmed", "vaslat", "semiten", "bflh", "glmed1")
    COL_TO_BASE = {col: col.split("_")[0] for col in EMG_ALL_16_COLS}

    group_b: dict[str, Any] = {}
    for map_mode in ("primary", "synergist"):
        group_b[map_mode] = {}
        for load_name in LOAD_CHAINS:
            group_b[map_mode][load_name] = {}
            for mode_tag, _ in SOLVER_MODES:
                cell_b: dict[str, Any] = {}
                for lag_key, valid_key in (("0ms", "valid_0ms"), ("40ms", "valid_40ms")):
                    # 1. Per-trial channel stats
                    per_trial_rows = []
                    # 2. Subject-concatenated pools within (subject, regime/variant, channel) for high-SNR dynamic envelope r
                    concat_pools: dict[tuple[str, str, str], tuple[list[np.ndarray], list[np.ndarray]]] = defaultdict(
                        lambda: ([], [])
                    )

                    for rec in roster:
                        sub, mot, var = rec["subject"], rec["motion"], rec["variant"]
                        elig = elig_cache[(sub, mot)] & emg_aligned_cache[(sub, mot)][valid_key]
                        emg_dict = emg_aligned_cache[(sub, mot)][lag_key]
                        so_dict = so_mapped_cache[(sub, mot, mode_tag, load_name, map_mode)]

                        for col in EMG_ALL_16_COLS:
                            # Also flag subject11 gasmed_r duplicate of soleus_r
                            is_dup_s11 = (sub == "subject11" and col == "gasmed_r_activation")
                            st = compute_emg_channel_pair_stats(
                                so_dict[col],
                                emg_dict[col],
                                elig,
                                subj_emg_p95=subj_emg_p95[sub][col],
                                subj_so_p95=subj_so_p95[(sub, mode_tag, load_name, map_mode, col)],
                            )
                            per_trial_rows.append(
                                {
                                    "subject": sub,
                                    "motion": mot,
                                    "variant": var,
                                    "col": col,
                                    "base": COL_TO_BASE[col],
                                    "is_s11_dup_sensor": is_dup_s11,
                                    **st,
                                }
                            )
                            if np.any(elig):
                                for scope in ("all_47", "non_DJ_29" if var in NON_DJ_VARIANTS else "DJ_family_18", f"var::{var}"):
                                    concat_pools[(scope, sub, col)][0].append(so_dict[col][elig])
                                    concat_pools[(scope, sub, col)][1].append(emg_dict[col][elig])

                    # Summarize trial-level & concatenated r / NRMSE across scopes, muscle bases, and variants
                    def agg_emg_rows(rows_sub: list[dict[str, Any]], dedup_s11: bool = True) -> dict[str, Any]:
                        filt = [r for r in rows_sub if not (dedup_s11 and r["is_s11_dup_sensor"])]
                        return {
                            "n_channel_trials": len(filt),
                            "pearson_r_mean": _safe_stats([r["pearson_r"] for r in filt])["mean"],
                            "pearson_r_median": _safe_stats([r["pearson_r"] for r in filt])["median"],
                            "rmse_raw_mean": _safe_stats([r["rmse_raw"] for r in filt])["mean"],
                            "nrmse_emg_p95_mean": _safe_stats([r["nrmse_emg_p95"] for r in filt])["mean"],
                            "shape_nrmse_p95_mean": _safe_stats([r["shape_nrmse_p95"] for r in filt])["mean"],
                        }

                    def agg_concat_scope(scope_name: str, dedup_s11: bool = True) -> dict[str, Any]:
                        rs = []
                        nrmses = []
                        by_base_r: dict[str, list[float]] = defaultdict(list)
                        by_base_nrmse: dict[str, list[float]] = defaultdict(list)
                        for sub in DEV_SUBJECTS:
                            for col in EMG_ALL_16_COLS:
                                if dedup_s11 and sub == "subject11" and col == "gasmed_r_activation":
                                    continue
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
                                    subj_so_p95=subj_so_p95[(sub, mode_tag, load_name, map_mode, col)],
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

                    cell_b[lag_key] = {
                        "trial_level_dedup_s11": {
                            "all_47": agg_emg_rows(per_trial_rows, dedup_s11=True),
                            "non_DJ_29": agg_emg_rows([r for r in per_trial_rows if r["variant"] in NON_DJ_VARIANTS], dedup_s11=True),
                            "DJ_family_18": agg_emg_rows([r for r in per_trial_rows if r["variant"] in DJ_VARIANTS], dedup_s11=True),
                            "by_variant": {
                                v: agg_emg_rows([r for r in per_trial_rows if r["variant"] == v], dedup_s11=True)
                                for v in VARIANTS_ORDER
                            },
                            "by_muscle_base_non_DJ": {
                                b: agg_emg_rows(
                                    [r for r in per_trial_rows if r["base"] == b and r["variant"] in NON_DJ_VARIANTS],
                                    dedup_s11=True,
                                )
                                for b in MUSCLE_BASES_9
                            },
                            "by_muscle_base_DJ": {
                                b: agg_emg_rows(
                                    [r for r in per_trial_rows if r["base"] == b and r["variant"] in DJ_VARIANTS],
                                    dedup_s11=True,
                                )
                                for b in MUSCLE_BASES_9
                            },
                        },
                        "trial_level_all16_raw_columns": agg_emg_rows(per_trial_rows, dedup_s11=False),
                        "subject_concatenated_dedup_s11": {
                            "all_47": agg_concat_scope("all_47", dedup_s11=True),
                            "non_DJ_29": agg_concat_scope("non_DJ_29", dedup_s11=True),
                            "DJ_family_18": agg_concat_scope("DJ_family_18", dedup_s11=True),
                            "by_variant": {v: agg_concat_scope(f"var::{v}", dedup_s11=True) for v in VARIANTS_ORDER},
                        },
                    }
                group_b[map_mode][load_name][mode_tag] = cell_b

            # Direct PhysON vs PhysOFF head-to-head win/loss count on per-trial Pearson r (40ms EMD, dedup s11)
            for lag_key, valid_key in (("0ms", "valid_0ms"), ("40ms", "valid_40ms")):
                wins_on = 0
                wins_off = 0
                ties = 0
                diffs_on_minus_off = []
                for rec in roster:
                    sub, mot = rec["subject"], rec["motion"]
                    elig = elig_cache[(sub, mot)] & emg_aligned_cache[(sub, mot)][valid_key]
                    emg_dict = emg_aligned_cache[(sub, mot)][lag_key]
                    so_on = so_mapped_cache[(sub, mot, "PhysON", load_name, map_mode)]
                    so_off = so_mapped_cache[(sub, mot, "PhysOFF", load_name, map_mode)]
                    for col in EMG_ALL_16_COLS:
                        if sub == "subject11" and col == "gasmed_r_activation":
                            continue
                        r_on = compute_emg_channel_pair_stats(so_on[col], emg_dict[col], elig, subj_emg_p95[sub][col])["pearson_r"]
                        r_off = compute_emg_channel_pair_stats(so_off[col], emg_dict[col], elig, subj_emg_p95[sub][col])["pearson_r"]
                        if r_on is not None and r_off is not None:
                            d = float(r_on - r_off)
                            diffs_on_minus_off.append(d)
                            if d > 1e-4:
                                wins_on += 1
                            elif d < -1e-4:
                                wins_off += 1
                            else:
                                ties += 1
                group_b[map_mode][load_name][f"head_to_head_PhysON_vs_PhysOFF_{lag_key}"] = {
                    "n_paired": len(diffs_on_minus_off),
                    "PhysON_wins": wins_on,
                    "PhysOFF_wins": wins_off,
                    "ties": ties,
                    "mean_r_diff_PhysON_minus_PhysOFF": float(np.mean(diffs_on_minus_off)) if diffs_on_minus_off else None,
                    "median_r_diff_PhysON_minus_PhysOFF": float(np.median(diffs_on_minus_off)) if diffs_on_minus_off else None,
                }

    # =========================================================================
    # METRIC GROUP C: Paired Asymmetric Contrasts (Strictly 7 Bilateral Channels!)
    # =========================================================================
    # Compute per-(subject, variant) equal-weighted trial averages first
    cell_trial_metrics: dict[tuple[str, str], list[dict[str, float | None]]] = defaultdict(list)
    for rec in roster:
        sub, mot, var = rec["subject"], rec["motion"], rec["variant"]
        elig = elig_cache[(sub, mot)] & emg_aligned_cache[(sub, mot)]["valid_0ms"]
        emg_0 = emg_aligned_cache[(sub, mot)]["0ms"]

        row_c: dict[str, float | None] = {
            "emg_7ch_raw_left_share": compute_bilateral_7ch_left_share(emg_0, elig, EMG_BILATERAL_7)["left_share"],
            "emg_7ch_p95norm_left_share": compute_bilateral_7ch_left_share(
                emg_0, elig, EMG_BILATERAL_7, channel_scales=subj_emg_p95[sub]
            )["left_share"],
            "emg_5ext_p95norm_left_share": compute_bilateral_7ch_left_share(
                emg_0, elig, EMG_EXTENSOR_5, channel_scales=subj_emg_p95[sub]
            )["left_share"],
        }
        for mode_tag, _ in SOLVER_MODES:
            for load_name in LOAD_CHAINS:
                so_sy = so_mapped_cache[(sub, mot, mode_tag, load_name, "synergist")]
                jrf_d = jrf_cache[(sub, mot, mode_tag, load_name)]
                kl = float(np.nanmean(jrf_d["walker_knee_l"][elig]))
                kr = float(np.nanmean(jrf_d["walker_knee_r"][elig]))
                hl = float(np.nanmean(jrf_d["hip_l"][elig]))
                hr = float(np.nanmean(jrf_d["hip_r"][elig]))
                tag = f"{mode_tag}_{load_name}"
                row_c[f"so_{tag}_7ch_left_share"] = compute_bilateral_7ch_left_share(so_sy, elig, EMG_BILATERAL_7)["left_share"]
                row_c[f"so_{tag}_5ext_left_share"] = compute_bilateral_7ch_left_share(so_sy, elig, EMG_EXTENSOR_5)["left_share"]
                row_c[f"jrf_{tag}_knee_left_share"] = kl / (kl + kr) if (kl + kr) > 1e-12 else None
                row_c[f"jrf_{tag}_hip_left_share"] = hl / (hl + hr) if (hl + hr) > 1e-12 else None
                row_c[f"jrf_{tag}_knee_l_mean_bw"] = kl
                row_c[f"jrf_{tag}_knee_r_mean_bw"] = kr
        cell_trial_metrics[(sub, var)].append(row_c)

    # Average across trials within (sub, var)
    subj_var_means: dict[tuple[str, str], dict[str, float]] = {}
    for (sub, var), rlist in cell_trial_metrics.items():
        keys = rlist[0].keys()
        subj_var_means[(sub, var)] = {
            k: float(np.mean([r[k] for r in rlist if r[k] is not None and np.isfinite(r[k])]))
            for k in keys
            if any(r[k] is not None and np.isfinite(r[k]) for r in rlist)
        }

    group_c: dict[str, Any] = {}
    for contrast_name, base_v, asym_v in PAIRED_CONTRASTS:
        paired_subs = [s for s in DEV_SUBJECTS if (s, base_v) in subj_var_means and (s, asym_v) in subj_var_means]
        per_sub_deltas: dict[str, dict[str, float]] = {}
        for s in paired_subs:
            bmap = subj_var_means[(s, base_v)]
            amap = subj_var_means[(s, asym_v)]
            per_sub_deltas[s] = {k: float(amap[k] - bmap[k]) for k in bmap if k in amap}

        # Evaluate sign agreement & delta MAE of M1 (X_gold, J, L) against measured sEMG AND J/L against X_gold
        comparisons: dict[str, Any] = {}
        for mode_tag, _ in SOLVER_MODES:
            for load_name in LOAD_CHAINS:
                tag = f"{mode_tag}_{load_name}"
                # 1) SO 7ch left-share delta vs measured sEMG 7ch P95-norm left-share delta
                emg_ds = [per_sub_deltas[s]["emg_7ch_p95norm_left_share"] for s in paired_subs]
                so_ds = [per_sub_deltas[s][f"so_{tag}_7ch_left_share"] for s in paired_subs]
                knee_ds = [per_sub_deltas[s][f"jrf_{tag}_knee_left_share"] for s in paired_subs]
                gold_so_ds = [per_sub_deltas[s][f"so_{mode_tag}_X_gold_7ch_left_share"] for s in paired_subs]
                gold_knee_ds = [per_sub_deltas[s][f"jrf_{mode_tag}_X_gold_knee_left_share"] for s in paired_subs]
                gold_hip_ds = [per_sub_deltas[s][f"jrf_{mode_tag}_X_gold_hip_left_share"] for s in paired_subs]
                hip_ds = [per_sub_deltas[s][f"jrf_{tag}_hip_left_share"] for s in paired_subs]

                comparisons[tag] = {
                    "n_paired_subjects": len(paired_subs),
                    "so7ch_vs_emg7ch_sign_agree": f"{sum(np.sign(a) == np.sign(b) for a, b in zip(so_ds, emg_ds))}/{len(paired_subs)}",
                    "so7ch_vs_emg7ch_delta_mae": float(np.mean(np.abs(np.array(so_ds) - np.array(emg_ds)))),
                    "knee_jrf_vs_emg7ch_sign_agree": f"{sum(np.sign(a) == np.sign(b) for a, b in zip(knee_ds, emg_ds))}/{len(paired_subs)}",
                    "so7ch_vs_Xgold_sign_agree": f"{sum(np.sign(a) == np.sign(b) for a, b in zip(so_ds, gold_so_ds))}/{len(paired_subs)}",
                    "so7ch_vs_Xgold_delta_mae": float(np.mean(np.abs(np.array(so_ds) - np.array(gold_so_ds)))),
                    "knee_jrf_vs_Xgold_sign_agree": f"{sum(np.sign(a) == np.sign(b) for a, b in zip(knee_ds, gold_knee_ds))}/{len(paired_subs)}",
                    "knee_jrf_vs_Xgold_delta_mae": float(np.mean(np.abs(np.array(knee_ds) - np.array(gold_knee_ds)))),
                    "hip_jrf_vs_Xgold_sign_agree": f"{sum(np.sign(a) == np.sign(b) for a, b in zip(hip_ds, gold_hip_ds))}/{len(paired_subs)}",
                    "hip_jrf_vs_Xgold_delta_mae": float(np.mean(np.abs(np.array(hip_ds) - np.array(gold_hip_ds)))),
                }

        group_c[contrast_name] = {
            "paired_subjects": paired_subs,
            "per_subject_deltas_asym_minus_base": per_sub_deltas,
            "chain_fidelity": comparisons,
        }

    # =========================================================================
    # METRIC GROUP D: X_gold -> J / L Propagation on Knee & Hip 3D JRF (BW)
    # =========================================================================
    group_d: dict[str, Any] = {}
    for mode_tag, _ in SOLVER_MODES:
        group_d[mode_tag] = {}
        for pred_load in ("J", "L"):
            trial_d_rows = []
            for rec in roster:
                sub, mot, var = rec["subject"], rec["motion"], rec["variant"]
                elig = elig_cache[(sub, mot)]
                conv_both = (
                    elig
                    & (~fail_cache[(sub, mot, mode_tag, "X_gold")])
                    & (~fail_cache[(sub, mot, mode_tag, pred_load)])
                )
                g_jrf = jrf_cache[(sub, mot, mode_tag, "X_gold")]
                p_jrf = jrf_cache[(sub, mot, mode_tag, pred_load)]

                row_d: dict[str, Any] = {"subject": sub, "motion": mot, "variant": var}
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

            group_d[mode_tag][f"{pred_load}_vs_X_gold"] = {
                mask_label: {
                    "all_47": summarize_d_subset(trial_d_rows, mask_label),
                    "non_DJ_29": summarize_d_subset([r for r in trial_d_rows if r["variant"] in NON_DJ_VARIANTS], mask_label),
                    "DJ_family_18": summarize_d_subset([r for r in trial_d_rows if r["variant"] in DJ_VARIANTS], mask_label),
                    "by_variant": {
                        v: summarize_d_subset([r for r in trial_d_rows if r["variant"] == v], mask_label)
                        for v in VARIANTS_ORDER
                    },
                    "by_subject_non_DJ": {
                        s: summarize_d_subset(
                            [r for r in trial_d_rows if r["subject"] == s and r["variant"] in NON_DJ_VARIANTS], mask_label
                        )
                        for s in DEV_SUBJECTS
                    },
                }
                for mask_label in ("all_eligible", "jointly_converged")
            }

    return group_b, group_c, group_d


def main() -> None:
    install_guard(allow_notes_write=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shard-index", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=None)
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--coord-filter-policy", choices=["x42_sos10", "analyzetool_iir10"], default="x42_sos10")
    parser.add_argument("--include-lock-mtp-ablation", action="store_true")
    parser.add_argument("--force-rerun", action="store_true")
    opts = parser.parse_args()

    t0 = time.monotonic()
    roster = load_dev_roster()
    emg_audit = json.loads((OUT_PILOT / "dev_emg_audit.json").read_text(encoding="utf-8"))

    # Build 47 x 6 = 282 primary 14-DOF jobs
    runs_root = OUT_PILOT / "runs_14dof"
    jobs: list[dict[str, Any]] = []
    for rec in roster:
        for mode_tag, phys_bool in SOLVER_MODES:
            for load_name in LOAD_CHAINS:
                jobs.append(
                    {
                        "record": rec,
                        "mode_tag": mode_tag,
                        "use_muscle_physiology": phys_bool,
                        "load_name": load_name,
                        "coord_filter_policy": opts.coord_filter_policy,
                        "lock_mtp": False,
                        "force_rerun": opts.force_rerun,
                        "out_dir": str(runs_root / rec["subject"] / rec["motion"] / f"{load_name}_{mode_tag}"),
                    }
                )

    # Deterministic LPT sort so round-robin sharding balances long squats/STS trials evenly across shards
    jobs.sort(
        key=lambda j: (
            -int(j["record"].get("source_optical_frames", 0)),
            j["record"]["subject"],
            j["record"]["motion"],
            j["mode_tag"],
            j["load_name"],
        )
    )

    if opts.shard_index is not None and opts.num_shards is not None:
        shard_jobs = jobs[opts.shard_index :: opts.num_shards]
        print(
            f"[Shard {opts.shard_index}/{opts.num_shards}] Running {len(shard_jobs)}/{len(jobs)} M1 14-DOF jobs "
            f"in-process (policy={opts.coord_filter_policy})...",
            flush=True,
        )
        for idx, j in enumerate(shard_jobs, 1):
            res = _execute_one_job(j)
            if idx % 5 == 0 or idx == len(shard_jobs):
                print(
                    f"  [Shard {opts.shard_index}] {idx}/{len(shard_jobs)} ({time.monotonic() - t0:.1f}s) "
                    f"{res['subject']}/{res['motion']} {j['mode_tag']}__{j['load_name']} "
                    f"fail={res['so_convergence']['SO_failure_fraction']:.3f}",
                    flush=True,
                )
        return

    results_by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
    run_lookup: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    if opts.aggregate_only:
        print(f"Loading {len(jobs)} completed M1 14-DOF runs for aggregation...", flush=True)
        for j in jobs:
            res_json = Path(j["out_dir"]) / "result.json"
            if not res_json.exists():
                raise FileNotFoundError(f"Missing run output for aggregation: {res_json}")
            res = json.loads(res_json.read_text(encoding="utf-8"))
            cell_key = f"{j['mode_tag']}__{j['load_name']}"
            results_by_cell[cell_key].append(res)
            run_lookup[(res["subject"], res["motion"], j["mode_tag"], j["load_name"])] = res
    else:
        print(
            f"Launching {len(jobs)} primary M1 14-DOF runs across {opts.workers} workers (policy={opts.coord_filter_policy})...",
            flush=True,
        )
        with concurrent.futures.ProcessPoolExecutor(max_workers=opts.workers, initializer=_worker_init) as pool:
            futs = {pool.submit(_execute_one_job, j): j for j in jobs}
            done_cnt = 0
            for fut in concurrent.futures.as_completed(futs):
                j = futs[fut]
                res = fut.result()
                done_cnt += 1
                cell_key = f"{j['mode_tag']}__{j['load_name']}"
                results_by_cell[cell_key].append(res)
                run_lookup[(res["subject"], res["motion"], j["mode_tag"], j["load_name"])] = res
                if done_cnt % 25 == 0 or done_cnt == len(jobs):
                    print(
                        f"  Progress {done_cnt}/{len(jobs)} ({time.monotonic() - t0:.1f}s) — latest: "
                        f"{res['subject']}/{res['motion']} {cell_key} fail={res['so_convergence']['SO_failure_fraction']:.3f}",
                        flush=True,
                    )

    for k in results_by_cell:
        results_by_cell[k].sort(key=lambda r: (r["subject"], r["motion"]))

    group_a = aggregate_metric_group_a(results_by_cell)
    group_b, group_c, group_d = compute_emg_and_asymmetry_and_jrf(roster, run_lookup, emg_audit)

    # Optional lock_mtp Dev ablation (if requested after smoke test)
    lock_mtp_summary: dict[str, Any] | None = None
    if opts.include_lock_mtp_ablation:
        ab_root = OUT_PILOT / "runs_lock_mtp_ablation"
        ab_jobs = []
        for rec in roster:
            for mode_tag, phys_bool in SOLVER_MODES:
                for load_name in ("X_gold", "J"):
                    ab_jobs.append(
                        {
                            "record": rec,
                            "mode_tag": mode_tag,
                            "use_muscle_physiology": phys_bool,
                            "load_name": load_name,
                            "coord_filter_policy": opts.coord_filter_policy,
                            "lock_mtp": True,
                            "force_rerun": opts.force_rerun,
                            "out_dir": str(ab_root / rec["subject"] / rec["motion"] / f"{load_name}_{mode_tag}"),
                        }
                    )
        print(f"Launching {len(ab_jobs)} lock_mtp Dev ablation runs...", flush=True)
        ab_by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
        with concurrent.futures.ProcessPoolExecutor(max_workers=opts.workers, initializer=_worker_init) as pool:
            for fut in concurrent.futures.as_completed([pool.submit(_execute_one_job, j) for j in ab_jobs]):
                res = fut.result()
                mode_tag = "PhysON" if res["use_muscle_physiology"] else "PhysOFF"
                ab_by_cell[f"{mode_tag}__{res['load_name']}"].append(res)
        lock_mtp_summary = aggregate_metric_group_a(ab_by_cell)

    full_output = {
        "schema": "m1-opencap-dev-pilot-v1",
        "honest_scope": "OpenCap M1 Dev Pilot (3 Dev subjects: subject3, subject10, subject11; 47 dynamic trials). Within-OpenCap Subject Held-out (subject4, subject5, subject9) untouched and hard-blocked.",
        "split_manifest": "config/evalkit_osim_alignment_v1/m1_opencap_subject_split_v1.json",
        "coord_filter_policy_selected": opts.coord_filter_policy,
        "common_grid_hz": 50,
        "elapsed_seconds_total": round(time.monotonic() - t0, 2),
        "metric_group_A_consistency": group_a,
        "metric_group_B_emg_alignment": group_b,
        "metric_group_C_paired_asymmetry": group_c,
        "metric_group_D_jrf_propagation": group_d,
        "lock_mtp_dev_ablation_group_A": lock_mtp_summary,
        "per_trial_ledger": {
            cell: [
                {
                    "subject": r["subject"],
                    "motion": r["motion"],
                    "variant": r["variant"],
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
                    "knee_l_peak_bw": r["jrf_summary_bw"]["walker_knee_l"]["peak_bw"],
                    "knee_r_peak_bw": r["jrf_summary_bw"]["walker_knee_r"]["peak_bw"],
                    "hip_l_peak_bw": r["jrf_summary_bw"]["hip_l"]["peak_bw"],
                    "hip_r_peak_bw": r["jrf_summary_bw"]["hip_r"]["peak_bw"],
                }
                for r in rows
            ]
            for cell, rows in sorted(results_by_cell.items())
        },
    }

    ext_path = OUT_PILOT / "dev_pilot_results.json"
    ext_path.write_text(json.dumps(full_output, indent=2) + "\n", encoding="utf-8")
    print(f"Saved full Dev pilot results -> {ext_path}", flush=True)


if __name__ == "__main__":
    main()
