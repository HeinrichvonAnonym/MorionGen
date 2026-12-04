"""Compile complete M2 + M3 Phase 3 Held-out validation summaries, Dev-vs-Held-out comparison, and strace audit."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from motiogen.evalkit.alignment.m2_fbls_metrics import (
    compute_m2_load_sensitivity_and_psoas_coupling,
    summarize_m2_cell_dual_view,
    summarize_m2_exp2_propagation,
)
from motiogen.evalkit.alignment.m2_m3_heldout_access import (
    ALL_8_METHODS,
    OUT_HELDOUT,
    OUT_HELDOUT_LOGS,
    OUT_HELDOUT_M2,
    OUT_HELDOUT_M3,
    POS2_METHODS,
    ROOT,
    ROT6_METHODS,
    audit_phase3_strace_logs,
    install_m2_m3_heldout_guard,
    verify_phase3_frozen_assets,
)
from motiogen.evalkit.alignment.m3_hyoid_metrics import (
    _safe_stats,
    summarize_m3_cohort_dual_view,
    summarize_m3_exp3_perturbation,
)


def _load_json(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def _rekey_m2_exp2(raw: dict[str, Any]) -> dict[str, Any]:
    sup = raw["force_supported_12w"]
    chair = raw["unmeasured_chair_4w"]
    comb = raw["all_16w_combined"]
    return {
        "force_supported": sup,
        "unmeasured_chair": chair,
        "all_windows_combined": comb,
    }


def compile_m2_heldout_summary() -> dict[str, Any]:
    ledger = _load_json(OUT_HELDOUT_M2 / "heldout_denominator_ledger.json")
    exp1_cells = ("PhysON_X_gold", "PhysON_J", "PhysON_L", "PhysON_ZeroFoot")

    exp1_rows_by_cell: dict[str, list[dict[str, Any]]] = {c: [] for c in exp1_cells}
    for trow in ledger["exp1_evaluated_trials_42"]:
        aid_dir = trow["actor_id"].replace("/", "__")
        mid = trow["motion_id"]
        for c in exp1_cells:
            exp1_rows_by_cell[c].append(_load_json(OUT_HELDOUT_M2 / "exp1" / c / aid_dir / mid / "result.json"))

    def _summarize_cohort(pred_fn) -> dict[str, Any]:
        cells_out: dict[str, Any] = {}
        for c in exp1_cells:
            sub = [r for r in exp1_rows_by_cell[c] if pred_fn(r)]
            nj = [r for r in sub if r["stratum"] == "non_jump"]
            jp = [r for r in sub if r["stratum"] == "jump"]
            cells_out[c] = {
                "non_jump": summarize_m2_cell_dual_view(nj),
                "jump": summarize_m2_cell_dual_view(jp),
                "all": summarize_m2_cell_dual_view(sub),
            }

        def _couplings(stratum_flt: str | None) -> dict[str, Any]:
            def _pick(c: str) -> list[dict[str, Any]]:
                rs = [r for r in exp1_rows_by_cell[c] if pred_fn(r)]
                return rs if stratum_flt is None else [r for r in rs if r["stratum"] == stratum_flt]

            return {
                "PhysON_J_vs_X_gold": compute_m2_load_sensitivity_and_psoas_coupling(
                    _pick("PhysON_X_gold"), _pick("PhysON_J"), "PhysON: J vs X_gold"
                ),
                "PhysON_L_vs_X_gold": compute_m2_load_sensitivity_and_psoas_coupling(
                    _pick("PhysON_X_gold"), _pick("PhysON_L"), "PhysON: L vs X_gold"
                ),
                "PhysON_ZeroFoot_vs_X_gold": compute_m2_load_sensitivity_and_psoas_coupling(
                    _pick("PhysON_X_gold"), _pick("PhysON_ZeroFoot"), "PhysON: ZeroFoot vs X_gold"
                ),
            }

        return {
            "cells": cells_out,
            "load_sensitivity_and_psoas_coupling": {
                "non_jump": _couplings("non_jump"),
                "jump": _couplings("jump"),
                "all": _couplings(None),
            },
        }

    # Lumbar limit & gate failure ledger across all 42 evaluated trials
    limit_and_gate_ledger = []
    for r in exp1_rows_by_cell["PhysON_X_gold"]:
        ns = r["numerical_self_consistency"]
        j_r = next(
            x
            for x in exp1_rows_by_cell["PhysON_J"]
            if x["actor_id"] == r["actor_id"] and x["motion_id"] == r["motion_id"]
        )
        if (
            not r["m2_valid_gate"]["passed"]
            or not j_r["m2_valid_gate"]["passed"]
            or ns["lumbar_limit_fraction"] > 0.0
            or ns["lumbar_flexion_max_deg"] >= 25.0
        ):
            limit_and_gate_ledger.append(
                {
                    "actor_id": r["actor_id"],
                    "subject_stratum": r["subject_stratum"],
                    "motion_id": r["motion_id"],
                    "action": r["action"],
                    "family": r["family"],
                    "in_dev_matched_s8_panel_17": r["in_dev_matched_s8_panel_17"],
                    "is_full_alias": r["is_full_alias"],
                    "scored_frames": r["scored_frames"],
                    "ik_marker_rms_mean_m": r["ik"]["ik_marker_rms_mean_m"],
                    "calcn_pos_err_rms_m": r["ik"]["calcn_pos_err_rms_m"],
                    "so_failure_fraction_gold": ns["so_failure_fraction"],
                    "lumbar_3dof_reserve_to_id_ratio_gold": ns["lumbar_3dof_reserve_to_id_ratio"],
                    "lumbar_3dof_reserve_to_id_ratio_J": j_r["numerical_self_consistency"][
                        "lumbar_3dof_reserve_to_id_ratio"
                    ],
                    "m2_gate_passed_gold": r["m2_valid_gate"]["passed"],
                    "m2_gate_passed_J": j_r["m2_valid_gate"]["passed"],
                    "lumbar_limit_fraction": ns["lumbar_limit_fraction"],
                    "lumbar_limit_per_dof": ns["lumbar_limit_per_dof"],
                    "lumbar_flexion_max_deg": ns["lumbar_flexion_max_deg"],
                    "l5s1_comp_p95_bw_gold": r["ivd_loads"]["L5_S1"]["compression_p95_bw"],
                    "l5s1_comp_p95_bw_J": j_r["ivd_loads"]["L5_S1"]["compression_p95_bw"],
                }
            )

    # M2-Heldout-Exp2: 10 executable windows x 9 routes (+ 2 documented missing windows)
    exp2_rows = []
    for wmeta in ledger["exp2_executable_windows_10"]:
        wid = wmeta["window_id"]
        for route in ("R_K",) + ALL_8_METHODS:
            exp2_rows.append(_load_json(OUT_HELDOUT_M2 / "exp2" / wid / route / "result.json"))

    exp2_primary = _rekey_m2_exp2(
        summarize_m2_exp2_propagation([r for r in exp2_rows if r["subject_stratum"] == "primary_clean"])
    )
    exp2_s003 = _rekey_m2_exp2(
        summarize_m2_exp2_propagation([r for r in exp2_rows if r["subject_stratum"] == "s003_separate"])
    )
    exp2_all10 = _rekey_m2_exp2(summarize_m2_exp2_propagation(exp2_rows))

    actor_scaling_receipts = [
        {
            "actor_id": aid,
            "mass_kg": _load_json(OUT_HELDOUT_M2 / "actor_models" / aid.replace("/", "__") / "scaling_receipt.json")[
                "mass_kg"
            ],
            "height_m": _load_json(OUT_HELDOUT_M2 / "actor_models" / aid.replace("/", "__") / "scaling_receipt.json")[
                "height_m"
            ],
            "scaled_fbls_sha256": _load_json(
                OUT_HELDOUT_M2 / "actor_models" / aid.replace("/", "__") / "scaling_receipt.json"
            )["scaled_fbls_sha256"],
            "segment_factors": _load_json(
                OUT_HELDOUT_M2 / "actor_models" / aid.replace("/", "__") / "scaling_receipt.json"
            )["segment_factors"],
        }
        for aid in ("han/s005", "han/s007", "han/s003")
    ]

    return {
        "denominator_ledger": {
            "source_xpred_total_records": ledger["source_xpred_total_records"],
            "kx2b_deterministic_panel_evaluated_count": ledger["kx2b_deterministic_panel_evaluated_count"],
            "kx2b_panel_unique_nonalias_count": sum(
                1 for r in ledger["exp1_evaluated_trials_42"] if not r["is_full_alias"]
            ),
            "dev_matched_s8_panel_subset_count": ledger["dev_matched_s8_panel_subset_count"],
            "non_selected_repetitive_records_count": ledger["non_selected_repetitive_records_count"],
            "exp2_planned_windows": ledger["exp2_planned_windows"],
            "exp2_executable_windows": len(ledger["exp2_executable_windows_10"]),
            "exp2_authorized_missing_windows": ledger["exp2_authorized_missing_windows_2"],
        },
        "actor_scaling": actor_scaling_receipts,
        "exp1_cohorts": {
            "primary_clean_s005_s007_26t": _summarize_cohort(lambda r: r["subject_stratum"] == "primary_clean"),
            "primary_clean_s005_s007_nonalias_20t": _summarize_cohort(
                lambda r: r["subject_stratum"] == "primary_clean" and not r["is_full_alias"]
            ),
            "primary_clean_dev_matched_10t": _summarize_cohort(
                lambda r: r["subject_stratum"] == "primary_clean" and r["in_dev_matched_s8_panel_17"]
            ),
            "separately_tabulated_s003_16t": _summarize_cohort(lambda r: r["subject_stratum"] == "s003_separate"),
            "separately_tabulated_s003_dev_matched_7t": _summarize_cohort(
                lambda r: r["subject_stratum"] == "s003_separate" and r["in_dev_matched_s8_panel_17"]
            ),
            "all_3_heldout_42t": _summarize_cohort(lambda _: True),
            "all_3_heldout_nonalias_36t": _summarize_cohort(lambda r: not r["is_full_alias"]),
            "all_3_heldout_dev_matched_17t": _summarize_cohort(lambda r: r["in_dev_matched_s8_panel_17"]),
        },
        "lumbar_limit_and_gate_ledger": limit_and_gate_ledger,
        "exp2_k2_propagation": {
            "primary_clean_s005_s007_6w": exp2_primary,
            "separately_tabulated_s003_4w": exp2_s003,
            "all_3_heldout_10w": exp2_all10,
            "authorized_missing_windows_2": ledger["exp2_missing_windows_2"]
            if "exp2_missing_windows_2" in ledger
            else ledger["exp2_authorized_missing_windows_2"],
        },
    }


def _summarize_m3_exp2_heldout(rows: Sequence[dict[str, Any]], target_wids: Sequence[str]) -> dict[str, Any]:
    by_wm = {(r["window_id"], r["method"]): r for r in rows}
    per_method: dict[str, Any] = {}
    signed_comp_all: dict[str, list[float]] = {w: [] for w in target_wids}
    signed_comp_gate: dict[str, list[float]] = {w: [] for w in target_wids}
    signed_shear_gate: dict[str, list[float]] = {w: [] for w in target_wids}
    signed_ext_gate: dict[str, list[float]] = {w: [] for w in target_wids}

    for m in ROT6_METHODS + POS2_METHODS:
        if m in POS2_METHODS:
            na_cnt = sum(1 for w in target_wids if by_wm.get((w, m), {}).get("status") == "not_applicable")
            per_method[m] = {
                "group": "pos2",
                "status": "not_applicable",
                "denominator_windows": len(target_wids),
                "not_applicable_count": na_cnt,
                "files_opened_sum": sum(int(by_wm.get((w, m), {}).get("files_opened", 0)) for w in target_wids),
            }
            continue

        abs_comp_all, abs_shear_all, abs_ext_all = [], [], []
        abs_comp_gate, abs_shear_gate, abs_ext_gate = [], [], []
        signed_bias_gate = []
        n_obs_paired, n_gate_paired, n_upstream_missing, n_insuff = 0, 0, 0, 0

        for w in target_wids:
            rk = by_wm.get((w, "R_K"))
            fk = by_wm.get((w, m))
            if fk is not None and fk.get("status") == "upstream_export_missing":
                n_upstream_missing += 1
                continue
            if (rk is not None and rk.get("status") == "insufficient_observation") or (
                fk is not None and fk.get("status") == "insufficient_observation"
            ):
                n_insuff += 1
                continue
            if rk is None or fk is None or rk.get("status") != "ok" or fk.get("status") != "ok":
                continue

            n_obs_paired += 1
            dc = fk["cervical_loads"]["C7_T1"]["compression_p95_bw"] - rk["cervical_loads"]["C7_T1"]["compression_p95_bw"]
            ds = fk["cervical_loads"]["C7_T1"]["total_shear_p95_n"] - rk["cervical_loads"]["C7_T1"]["total_shear_p95_n"]
            de = fk["neck_muscles"]["extensors"]["act_mean"] - rk["neck_muscles"]["extensors"]["act_mean"]
            abs_comp_all.append(abs(dc))
            abs_shear_all.append(abs(ds))
            abs_ext_all.append(abs(de))
            signed_comp_all[w].append(dc)

            if rk["m3_valid_gate"]["passed"] and fk["m3_valid_gate"]["passed"]:
                n_gate_paired += 1
                abs_comp_gate.append(abs(dc))
                abs_shear_gate.append(abs(ds))
                abs_ext_gate.append(abs(de))
                signed_bias_gate.append(dc)
                signed_comp_gate[w].append(dc)
                signed_shear_gate[w].append(ds)
                signed_ext_gate[w].append(de)

        per_method[m] = {
            "group": "rot6",
            "status": "applicable",
            "denominator_windows": len(target_wids),
            "upstream_export_missing_windows": n_upstream_missing,
            "insufficient_observation_windows": n_insuff,
            "observable_paired_windows": n_obs_paired,
            "gate_passing_paired_windows": n_gate_paired,
            "all_observable": {
                "c7t1_comp_p95_abs_err_bw": _safe_stats(abs_comp_all),
                "c7t1_shear_p95_abs_err_n": _safe_stats(abs_shear_all),
                "extensors_act_abs_err": _safe_stats(abs_ext_all),
            },
            "gate_passing_subset": {
                "c7t1_comp_p95_abs_err_bw": _safe_stats(abs_comp_gate),
                "c7t1_comp_p95_signed_bias_bw": _safe_stats(signed_bias_gate),
                "c7t1_shear_p95_abs_err_n": _safe_stats(abs_shear_gate),
                "extensors_act_abs_err": _safe_stats(abs_ext_gate),
            },
        }

    def _sigma_conv(win_dict: dict[str, list[float]]) -> float | None:
        vars_w = [float(np.var(vs, ddof=1)) for vs in win_dict.values() if len(vs) >= 2]
        return float(np.sqrt(np.mean(vars_w))) if vars_w else None

    sc_all = _sigma_conv(signed_comp_all)
    sc_gate = _sigma_conv(signed_comp_gate)
    ss_gate = _sigma_conv(signed_shear_gate)
    se_gate = _sigma_conv(signed_ext_gate)

    rot6_all_means = [
        per_method[m]["all_observable"]["c7t1_comp_p95_abs_err_bw"]["mean"]
        for m in ROT6_METHODS
        if per_method[m]["all_observable"]["c7t1_comp_p95_abs_err_bw"]["mean"] is not None
    ]
    rot6_gate_means = [
        per_method[m]["gate_passing_subset"]["c7t1_comp_p95_abs_err_bw"]["mean"]
        for m in ROT6_METHODS
        if per_method[m]["gate_passing_subset"]["c7t1_comp_p95_abs_err_bw"]["mean"] is not None
    ]
    return {
        "denominator_windows": len(target_wids),
        "per_method": per_method,
        "rot6_dispersion": {
            "mean_of_rot6_means_c7t1_comp_p95_abs_err_bw_all_observable": float(np.mean(rot6_all_means))
            if rot6_all_means
            else None,
            "mean_of_rot6_means_c7t1_comp_p95_abs_err_bw_gated": float(np.mean(rot6_gate_means))
            if rot6_gate_means
            else None,
            "sigma_conv_c7t1_comp_p95_bw_all_observable": sc_all,
            "sigma_conv_c7t1_comp_p95_bw_gated": sc_gate,
            "mdd_95_c7t1_comp_p95_bw_gated": float(1.96 * np.sqrt(2.0) * sc_gate) if sc_gate is not None else None,
            "sigma_conv_c7t1_shear_p95_n_gated": ss_gate,
            "mdd_95_c7t1_shear_p95_n_gated": float(1.96 * np.sqrt(2.0) * ss_gate) if ss_gate is not None else None,
            "sigma_conv_extensors_act_mean_gated": se_gate,
            "mdd_95_extensors_act_mean_gated": float(1.96 * np.sqrt(2.0) * se_gate) if se_gate is not None else None,
        },
    }


def compile_m3_heldout_summary() -> dict[str, Any]:
    from m3_hyoid_heldout_worker import load_heldout_m3_panels

    panels = load_heldout_m3_panels()
    han_wids = panels["han_window_ids"]
    bvh_wids = panels["bvh_window_ids"]
    andy_wids = panels["andy_window_ids"]
    clean_20_wids = han_wids + bvh_wids
    all_28_wids = panels["ordered_28_windows"]

    han_clean_6_wids = [w for w in han_wids if panels["windows_by_id"][w]["actor_id"] in ("han/s005", "han/s007")]
    han_s003_4_wids = [w for w in han_wids if panels["windows_by_id"][w]["actor_id"] == "han/s003"]

    exp1_cells = sorted(p.name for p in (OUT_HELDOUT_M3 / "exp1").iterdir() if p.is_dir())
    exp1_summary = {}
    for ctag in exp1_cells:
        by_w = {wid: _load_json(OUT_HELDOUT_M3 / "exp1" / ctag / wid / "result.json") for wid in all_28_wids}
        exp1_summary[ctag] = {
            "han_kx2b_10w": summarize_m3_cohort_dual_view([by_w[w] for w in han_wids]),
            "han_kx2b_primary_s005_s007_6w": summarize_m3_cohort_dual_view([by_w[w] for w in han_clean_6_wids]),
            "han_kx2b_separate_s003_4w": summarize_m3_cohort_dual_view([by_w[w] for w in han_s003_4_wids]),
            "kx2a_industrial_bvh_10w": summarize_m3_cohort_dual_view([by_w[w] for w in bvh_wids]),
            "kx2a_andy_optical_8w": summarize_m3_cohort_dual_view([by_w[w] for w in andy_wids]),
            "clean_two_cohorts_20w": summarize_m3_cohort_dual_view([by_w[w] for w in clean_20_wids]),
            "all_28w_combined": summarize_m3_cohort_dual_view([by_w[w] for w in all_28_wids]),
        }

    # Andy optical 8-window occlusion ledger + any non-passing window ledger across all 28 windows
    andy_ledger = []
    for wid in andy_wids:
        r = _load_json(OUT_HELDOUT_M3 / "exp1/PhysON_lp6" / wid / "result.json")
        andy_ledger.append(
            {
                "window_id": wid,
                "actor_id": r["actor_id"],
                "motion_id": r["motion_id"],
                "status": r["status"],
                "thorax_rot_valid_frac": r["observation"]["thorax_rot_valid_frac"],
                "head_rot_valid_frac": r["observation"]["head_rot_valid_frac"],
                "both_rot_valid_frac": r["observation"]["both_rot_valid_frac"],
                "skull_fit_err_mean_deg": r["pose_fit"]["skull_fit_err_mean_deg"] if r.get("status") == "ok" else None,
                "so_failure_fraction": r["numerical_self_consistency"]["so_failure_fraction"]
                if r.get("status") == "ok"
                else None,
                "neck_reserve_to_net_id_ratio": r["numerical_self_consistency"]["neck_6dof_reserve_to_net_id_ratio"]
                if r.get("status") == "ok"
                else None,
                "m3_gate_passed": r["m3_valid_gate"]["passed"],
                "c7t1_comp_p95_bw": r["cervical_loads"]["C7_T1"]["compression_p95_bw"]
                if r.get("status") == "ok"
                else None,
            }
        )

    non_passing_rk_ledger = []
    for wid in all_28_wids:
        r = _load_json(OUT_HELDOUT_M3 / "exp1/PhysON_lp6" / wid / "result.json")
        if not r["m3_valid_gate"]["passed"]:
            non_passing_rk_ledger.append(
                {
                    "window_id": wid,
                    "cohort_id": r["cohort_id"],
                    "actor_id": r["actor_id"],
                    "motion_id": r["motion_id"],
                    "status": r["status"],
                    "both_rot_valid_frac": r["observation"]["both_rot_valid_frac"],
                    "skull_fit_err_mean_deg": r["pose_fit"]["skull_fit_err_mean_deg"]
                    if r.get("status") == "ok"
                    else None,
                    "so_failure_fraction": r["numerical_self_consistency"]["so_failure_fraction"]
                    if r.get("status") == "ok"
                    else None,
                    "neck_reserve_to_net_id_ratio": r["numerical_self_consistency"]["neck_6dof_reserve_to_net_id_ratio"]
                    if r.get("status") == "ok"
                    else None,
                    "gate_criteria": r["m3_valid_gate"].get("criteria"),
                }
            )

    # Exp2: 28 windows x (R_K + 8 baselines)
    exp2_rows = []
    for wid in all_28_wids:
        for route in ("R_K",) + ALL_8_METHODS:
            rr = _load_json(OUT_HELDOUT_M3 / "exp2" / wid / route / "result.json")
            if "method" not in rr:
                rr["method"] = route
            exp2_rows.append(rr)

    exp2_summary = {
        "han_kx2b_10w": _summarize_m3_exp2_heldout(exp2_rows, han_wids),
        "han_kx2b_primary_s005_s007_6w": _summarize_m3_exp2_heldout(exp2_rows, han_clean_6_wids),
        "han_kx2b_separate_s003_4w": _summarize_m3_exp2_heldout(exp2_rows, han_s003_4_wids),
        "kx2a_industrial_bvh_10w": _summarize_m3_exp2_heldout(exp2_rows, bvh_wids),
        "kx2a_andy_optical_8w": _summarize_m3_exp2_heldout(exp2_rows, andy_wids),
        "clean_two_cohorts_20w": _summarize_m3_exp2_heldout(exp2_rows, clean_20_wids),
        "all_28w_combined": _summarize_m3_exp2_heldout(exp2_rows, all_28_wids),
    }

    # Exp3: 10 Han KX2-B windows x (0, +10, +20, +30 deg)
    exp3_rows = []
    for wid in han_wids:
        for ang in (0, 10, 20, 30):
            exp3_rows.append(_load_json(OUT_HELDOUT_M3 / "exp3" / wid / f"deg_{ang:02d}" / "result.json"))

    exp3_all10 = summarize_m3_exp3_perturbation(
        exp3_rows,
        rot6_dispersion_han=exp2_summary["han_kx2b_10w"]["rot6_dispersion"],
    )
    exp3_primary6 = summarize_m3_exp3_perturbation(
        [r for r in exp3_rows if r["window_id"] in set(han_clean_6_wids)],
        rot6_dispersion_han=exp2_summary["han_kx2b_primary_s005_s007_6w"]["rot6_dispersion"],
    )
    exp3_s003_4 = summarize_m3_exp3_perturbation(
        [r for r in exp3_rows if r["window_id"] in set(han_s003_4_wids)],
        rot6_dispersion_han=exp2_summary["han_kx2b_separate_s003_4w"]["rot6_dispersion"],
    )

    return {
        "denominator_ledger": {
            "planned_han_kx2b_windows": 12,
            "executable_han_kx2b_windows": len(han_wids),
            "authorized_missing_han_kx2b_windows": panels["kx2b_missing_windows"],
            "executable_kx2a_industrial_bvh_windows": len(bvh_wids),
            "executable_kx2a_andy_optical_windows": len(andy_wids),
            "total_executable_heldout_windows": len(all_28_wids),
            "kx2a_upstream_export_exceptions": list(panels["excluded_c_routes"].values()),
        },
        "exp1_3subcohorts_cells": exp1_summary,
        "andy_optical_8w_occlusion_ledger": andy_ledger,
        "non_passing_rk_windows_ledger": non_passing_rk_ledger,
        "exp2_k2_propagation_and_contract_l4": exp2_summary,
        "exp3_sagittal_flexion_perturbation": {
            "all_10w_han_kx2b": exp3_all10,
            "primary_clean_s005_s007_6w": exp3_primary6,
            "separately_tabulated_s003_4w": exp3_s003_4,
        },
    }


def build_dev_vs_heldout_headline_comparison(
    dev: dict[str, Any],
    m2_h: dict[str, Any],
    m3_h: dict[str, Any],
) -> dict[str, Any]:
    d_m2 = dev["m2_fbls_lumbar_324"]
    d_m3 = dev["m3_hyoid_neck_72"]

    return {
        "m2_headline": {
            "dev_27t": {
                "gate_pass_rate_non_jump_J": d_m2["exp1_stratified_cells"]["PhysON_J"]["non_jump_23"]["gate_pass_rate"],
                "gate_pass_rate_all_J": d_m2["exp1_stratified_cells"]["PhysON_J"]["all_27"]["gate_pass_rate"],
                "so_fail_mean_J": d_m2["exp1_stratified_cells"]["PhysON_J"]["all_27"]["all_eligible"][
                    "so_failure_fraction"
                ]["mean"],
                "J_vs_gold_comp_p95_abs_bw_all": d_m2["exp1_load_sensitivity_and_psoas_coupling"]["all_27"][
                    "PhysON_J_vs_X_gold"
                ]["all_eligible"]["l5s1_comp_p95_abs_diff_bw"]["mean"],
                "J_vs_gold_comp_p95_rel_pct_all": d_m2["exp1_load_sensitivity_and_psoas_coupling"]["all_27"][
                    "PhysON_J_vs_X_gold"
                ]["all_eligible"]["l5s1_comp_p95_rel_diff_pct"]["mean"],
                "L_vs_gold_comp_p95_abs_bw_all": d_m2["exp1_load_sensitivity_and_psoas_coupling"]["all_27"][
                    "PhysON_L_vs_X_gold"
                ]["all_eligible"]["l5s1_comp_p95_abs_diff_bw"]["mean"],
                "ZeroFoot_vs_gold_comp_p95_abs_bw_all": d_m2["exp1_load_sensitivity_and_psoas_coupling"]["all_27"][
                    "PhysON_ZeroFoot_vs_X_gold"
                ]["all_eligible"]["l5s1_comp_p95_abs_diff_bw"]["mean"],
                "exp2_rot6_sigma_conv_gated_bw": d_m2["exp2_k2_propagation"]["force_supported_12w"]["rot6_summary"][
                    "sigma_conv_l5s1_comp_p95_bw_gated"
                ],
                "exp2_pos2_sigma_conv_gated_bw": d_m2["exp2_k2_propagation"]["force_supported_12w"]["pos2_summary"][
                    "sigma_conv_l5s1_comp_p95_bw_gated"
                ],
            },
            "heldout_primary_clean_s005_s007_26t": {
                "gate_pass_rate_non_jump_J": m2_h["exp1_cohorts"]["primary_clean_s005_s007_26t"]["cells"]["PhysON_J"][
                    "non_jump"
                ]["gate_pass_rate"],
                "gate_pass_rate_all_J": m2_h["exp1_cohorts"]["primary_clean_s005_s007_26t"]["cells"]["PhysON_J"][
                    "all"
                ]["gate_pass_rate"],
                "so_fail_mean_J": m2_h["exp1_cohorts"]["primary_clean_s005_s007_26t"]["cells"]["PhysON_J"]["all"][
                    "all_eligible"
                ]["so_failure_fraction"]["mean"],
                "J_vs_gold_comp_p95_abs_bw_all": m2_h["exp1_cohorts"]["primary_clean_s005_s007_26t"][
                    "load_sensitivity_and_psoas_coupling"
                ]["all"]["PhysON_J_vs_X_gold"]["all_eligible"]["l5s1_comp_p95_abs_diff_bw"]["mean"],
                "J_vs_gold_comp_p95_rel_pct_all": m2_h["exp1_cohorts"]["primary_clean_s005_s007_26t"][
                    "load_sensitivity_and_psoas_coupling"
                ]["all"]["PhysON_J_vs_X_gold"]["all_eligible"]["l5s1_comp_p95_rel_diff_pct"]["mean"],
                "L_vs_gold_comp_p95_abs_bw_all": m2_h["exp1_cohorts"]["primary_clean_s005_s007_26t"][
                    "load_sensitivity_and_psoas_coupling"
                ]["all"]["PhysON_L_vs_X_gold"]["all_eligible"]["l5s1_comp_p95_abs_diff_bw"]["mean"],
                "ZeroFoot_vs_gold_comp_p95_abs_bw_all": m2_h["exp1_cohorts"]["primary_clean_s005_s007_26t"][
                    "load_sensitivity_and_psoas_coupling"
                ]["all"]["PhysON_ZeroFoot_vs_X_gold"]["all_eligible"]["l5s1_comp_p95_abs_diff_bw"]["mean"],
                "exp2_rot6_sigma_conv_gated_bw": m2_h["exp2_k2_propagation"]["primary_clean_s005_s007_6w"][
                    "force_supported"
                ]["rot6_summary"]["sigma_conv_l5s1_comp_p95_bw_gated"],
                "exp2_pos2_sigma_conv_gated_bw": m2_h["exp2_k2_propagation"]["primary_clean_s005_s007_6w"][
                    "force_supported"
                ]["pos2_summary"]["sigma_conv_l5s1_comp_p95_bw_gated"],
            },
            "heldout_all3_42t": {
                "gate_pass_rate_non_jump_J": m2_h["exp1_cohorts"]["all_3_heldout_42t"]["cells"]["PhysON_J"]["non_jump"][
                    "gate_pass_rate"
                ],
                "gate_pass_rate_all_J": m2_h["exp1_cohorts"]["all_3_heldout_42t"]["cells"]["PhysON_J"]["all"][
                    "gate_pass_rate"
                ],
                "J_vs_gold_comp_p95_abs_bw_all": m2_h["exp1_cohorts"]["all_3_heldout_42t"][
                    "load_sensitivity_and_psoas_coupling"
                ]["all"]["PhysON_J_vs_X_gold"]["all_eligible"]["l5s1_comp_p95_abs_diff_bw"]["mean"],
                "L_vs_gold_comp_p95_abs_bw_all": m2_h["exp1_cohorts"]["all_3_heldout_42t"][
                    "load_sensitivity_and_psoas_coupling"
                ]["all"]["PhysON_L_vs_X_gold"]["all_eligible"]["l5s1_comp_p95_abs_diff_bw"]["mean"],
                "exp2_rot6_sigma_conv_gated_bw": m2_h["exp2_k2_propagation"]["all_3_heldout_10w"]["force_supported"][
                    "rot6_summary"
                ]["sigma_conv_l5s1_comp_p95_bw_gated"],
            },
        },
        "m3_headline": {
            "dev_48w": {
                "han_gate_pass_rate": d_m3["exp1_3subcohorts_cells"]["PhysON_lp6"]["han_optical"][
                    "gate_pass_rate_over_denominator"
                ],
                "bvh_gate_pass_rate": d_m3["exp1_3subcohorts_cells"]["PhysON_lp6"]["industrial_bvh"][
                    "gate_pass_rate_over_denominator"
                ],
                "andy_gate_pass_rate": d_m3["exp1_3subcohorts_cells"]["PhysON_lp6"]["andy_optical"][
                    "gate_pass_rate_over_denominator"
                ],
                "clean_rot6_sigma_conv_gated_bw": d_m3["exp2_k2_propagation_and_contract_l4"]["clean_two_cohorts_38w"][
                    "rot6_dispersion"
                ]["sigma_conv_c7t1_comp_p95_bw_gated"],
                "exp3_all_han_mdd95_deg": d_m3["exp3_sagittal_flexion_perturbation_16w"].get(
                    "mdd_95_equivalent_neck_flexion_deg"
                ),
                "exp3_workstation_mdd95_deg": d_m3["exp3_sagittal_flexion_perturbation_16w"]["regime_stratified"][
                    "forward_or_neutral_baseline_pitch0_ge_0deg"
                ].get("mdd_95_equivalent_neck_flexion_deg"),
            },
            "heldout_28w": {
                "han_gate_pass_rate": m3_h["exp1_3subcohorts_cells"]["PhysON_lp6"]["han_kx2b_10w"][
                    "gate_pass_rate_over_denominator"
                ],
                "bvh_gate_pass_rate": m3_h["exp1_3subcohorts_cells"]["PhysON_lp6"]["kx2a_industrial_bvh_10w"][
                    "gate_pass_rate_over_denominator"
                ],
                "andy_gate_pass_rate": m3_h["exp1_3subcohorts_cells"]["PhysON_lp6"]["kx2a_andy_optical_8w"][
                    "gate_pass_rate_over_denominator"
                ],
                "clean_rot6_sigma_conv_gated_bw": m3_h["exp2_k2_propagation_and_contract_l4"]["clean_two_cohorts_20w"][
                    "rot6_dispersion"
                ]["sigma_conv_c7t1_comp_p95_bw_gated"],
                "exp3_all_han_mdd95_deg": m3_h["exp3_sagittal_flexion_perturbation"]["all_10w_han_kx2b"].get(
                    "mdd_95_equivalent_neck_flexion_deg"
                ),
                "exp3_workstation_mdd95_deg": m3_h["exp3_sagittal_flexion_perturbation"]["all_10w_han_kx2b"][
                    "regime_stratified"
                ]["forward_or_neutral_baseline_pitch0_ge_0deg"].get("mdd_95_equivalent_neck_flexion_deg"),
            },
        },
    }


def main() -> None:
    install_m2_m3_heldout_guard(allow_notes_write=True)
    verified = verify_phase3_frozen_assets()
    dev_summary = _load_json(ROOT / "develop_logs/notes/20261202_m2_m3_dev_pilot.summary.json")
    m2_sum = compile_m2_heldout_summary()
    m3_sum = compile_m3_heldout_summary()
    headline = build_dev_vs_heldout_headline_comparison(dev_summary, m2_sum, m3_sum)
    strace_audit = audit_phase3_strace_logs(OUT_HELDOUT_LOGS)

    payload = {
        "schema": "m2-m3-heldout-validation-summary-v1",
        "phase": "Phase_3_Internal_Subject_Heldout_Validation_Complete",
        "zero_tuning_verified": True,
        "honest_scope_labels": {
            "m2": "Within-Authorized-Cohort Subject Held-out for M2 (Dev: Han KX-dev 4 actors [s001, s002, s004, s006]; Held-out: Han KX2-B [s005, s007 primary clean + s003 separately tabulated]; kinematics and GRF previously seen in KX2-B confirmation; NOT cross-lab blind; NO direct in-vivo lumbar intradiscal pressure gold standard)",
            "m3": "Within-Authorized-Cohort Subject Held-out for M3 (Dev: 48w [16 Han + 22 Industrial BVH + 10 Andy Optical]; Held-out: 28w [10 Han KX2-B + 10 Television_AssemblyPackaging BVH + 8 Andy Optical]; NO neck sEMG or cervical disc load truth)",
        },
        "verified_frozen_assets": verified,
        "strace_zero_violation_audit": strace_audit,
        "dev_vs_heldout_headline_comparison": headline,
        "m2_fbls_lumbar_324_heldout": m2_sum,
        "m3_hyoid_neck_72_heldout": m3_sum,
    }

    ext_path = OUT_HELDOUT / "m2_m3_heldout_summary.json"
    notes_path = ROOT / "develop_logs/notes/20261202_m2_m3_heldout_validation.summary.json"
    notes_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2) + "\n"
    ext_path.write_text(text, encoding="utf-8")
    notes_path.write_text(text, encoding="utf-8")
    print(
        f"[HELDOUT-SUMMARY] Wrote {notes_path} | strace traces={strace_audit['trace_file_count']} "
        f"unclosed={len(strace_audit['unclosed_trace_files'])} violations={strace_audit['total_violations']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
