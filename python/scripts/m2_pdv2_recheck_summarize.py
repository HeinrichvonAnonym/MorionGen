"""Summarize M2 (FBLS) x Protocol D v2 single-column `PhysON + J` replacement recheck (`v1 J vs X_gold -> v2 J vs X_gold`)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from motiogen.evalkit.alignment.m2_fbls_metrics import (
    _safe_stats,
    compute_m2_load_sensitivity_and_psoas_coupling,
    summarize_m2_cell_dual_view,
)
from motiogen.evalkit.alignment.m2_m3_access import OUT_M2, ROOT
from motiogen.evalkit.alignment.m2_m3_heldout_access import OUT_HELDOUT_M2
from motiogen.evalkit.alignment.m2_pdv2_recheck_access import (
    OUT_RECHECK,
    OUT_RECHECK_LOGS,
    audit_pdv2_recheck_strace_logs,
    install_m2_pdv2_recheck_guard,
    verify_pdv2_recheck_frozen_assets,
)
from m2_pdv2_recheck_worker import build_trial_roster


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required result JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _frame_rmse_l5s1_bw(gold_row: dict[str, Any], comp_row: dict[str, Any]) -> float:
    with np.load(Path(gold_row["series_npz"]), allow_pickle=False) as gz, np.load(
        Path(comp_row["series_npz"]), allow_pickle=False
    ) as cz:
        diff = cz["l5s1_comp_bw"] - gz["l5s1_comp_bw"]
        return float(np.sqrt(np.mean(np.square(diff))))


def load_all_69_paired_bundles() -> list[dict[str, Any]]:
    """Load read-only frozen (`X_gold`, `v1 J`, `L`, `ZeroFoot`) + new Protocol D v2 `J` across all 69 Han trials."""
    roster = build_trial_roster("all")
    bundles: list[dict[str, Any]] = []
    for trow in roster:
        cohort = trow["cohort"]
        aid = trow["actor_id"]
        aid_dir = aid.replace("/", "__")
        mid = trow["motion_id"]
        if cohort == "dev":
            base_frozen = OUT_M2 / "dev_full/exp1"
        else:
            base_frozen = OUT_HELDOUT_M2 / "exp1"

        x_gold = _load_json(base_frozen / "PhysON_X_gold" / aid_dir / mid / "result.json")
        j_v1 = _load_json(base_frozen / "PhysON_J" / aid_dir / mid / "result.json")
        l_frozen = _load_json(base_frozen / "PhysON_L" / aid_dir / mid / "result.json")
        zf_frozen = _load_json(base_frozen / "PhysON_ZeroFoot" / aid_dir / mid / "result.json")
        j_v2 = _load_json(OUT_RECHECK / cohort / "PhysON_J" / aid_dir / mid / "result.json")

        # Enrich metadata uniformly on read-only copies for cohort/stratum filtering
        for doc in (x_gold, j_v1, l_frozen, zf_frozen, j_v2):
            doc["cohort"] = cohort
            doc["motion_id"] = mid
            doc["action"] = trow["action"]
            doc["family"] = trow["family"]
            doc["stratum"] = trow["stratum"]
            doc["subject_stratum"] = trow["subject_stratum"]
            doc["in_dev_matched_s8_panel_17"] = trow["in_dev_matched_s8_panel_17"]

        g_l5 = x_gold["ivd_loads"]["L5_S1"]
        v1_l5 = j_v1["ivd_loads"]["L5_S1"]
        v2_l5 = j_v2["ivd_loads"]["L5_S1"]

        e_comp_v1 = abs(v1_l5["compression_p95_bw"] - g_l5["compression_p95_bw"])
        e_comp_v2 = abs(v2_l5["compression_p95_bw"] - g_l5["compression_p95_bw"])
        denom_comp = max(float(g_l5["compression_p95_bw"]), 0.1)
        e_comp_pct_v1 = 100.0 * e_comp_v1 / denom_comp
        e_comp_pct_v2 = 100.0 * e_comp_v2 / denom_comp

        e_shear_v1 = abs(v1_l5["total_shear_p95_n"] - g_l5["total_shear_p95_n"])
        e_shear_v2 = abs(v2_l5["total_shear_p95_n"] - g_l5["total_shear_p95_n"])

        e_psoas_v1 = abs(j_v1["trunk_muscles"]["psoas"]["act_mean"] - x_gold["trunk_muscles"]["psoas"]["act_mean"])
        e_psoas_v2 = abs(j_v2["trunk_muscles"]["psoas"]["act_mean"] - x_gold["trunk_muscles"]["psoas"]["act_mean"])

        rmse_v1 = _frame_rmse_l5s1_bw(x_gold, j_v1)
        rmse_v2 = _frame_rmse_l5s1_bw(x_gold, j_v2)

        pelv_v1 = float(j_v1["numerical_self_consistency"]["pelvis_residual_force_rms_bw"])
        pelv_v2 = float(j_v2["numerical_self_consistency"]["pelvis_residual_force_rms_bw"])
        pelv_gold = float(x_gold["numerical_self_consistency"]["pelvis_residual_force_rms_bw"])

        low_v1 = float(j_v1["numerical_self_consistency"]["lower_10dof_reserve_to_id_ratio"])
        low_v2 = float(j_v2["numerical_self_consistency"]["lower_10dof_reserve_to_id_ratio"])
        low_gold = float(x_gold["numerical_self_consistency"]["lower_10dof_reserve_to_id_ratio"])

        so_fail_v1 = float(j_v1["numerical_self_consistency"]["so_failure_fraction"])
        so_fail_v2 = float(j_v2["numerical_self_consistency"]["so_failure_fraction"])

        bundles.append(
            {
                "meta": trow,
                "X_gold": x_gold,
                "J_v1": j_v1,
                "J_v2": j_v2,
                "L_frozen": l_frozen,
                "ZeroFoot_frozen": zf_frozen,
                "per_trial_ledger": {
                    "cohort": cohort,
                    "actor_id": aid,
                    "motion_id": mid,
                    "action": trow["action"],
                    "family": trow["family"],
                    "stratum": trow["stratum"],
                    "subject_stratum": trow["subject_stratum"],
                    "in_dev_matched_s8_panel_17": trow["in_dev_matched_s8_panel_17"],
                    "scored_frames": int(j_v2["scored_frames"]),
                    "ik_marker_rms_mean_m": float(j_v2["ik"]["ik_marker_rms_mean_m"]),
                    "ik_rms_abs_drift_vs_x_gold": abs(
                        float(j_v2["ik"]["ik_marker_rms_mean_m"]) - float(x_gold["ik"]["ik_marker_rms_mean_m"])
                    ),
                    "gate_x_gold": bool(x_gold["m2_valid_gate"]["passed"]),
                    "gate_j_v1": bool(j_v1["m2_valid_gate"]["passed"]),
                    "gate_j_v2": bool(j_v2["m2_valid_gate"]["passed"]),
                    "so_fail_v1": so_fail_v1,
                    "so_fail_v2": so_fail_v2,
                    "pelvis_res_rms_bw_gold": pelv_gold,
                    "pelvis_res_rms_bw_v1": pelv_v1,
                    "pelvis_res_rms_bw_v2": pelv_v2,
                    "lower_10dof_res_ratio_gold": low_gold,
                    "lower_10dof_res_ratio_v1": low_v1,
                    "lower_10dof_res_ratio_v2": low_v2,
                    "l5s1_comp_p95_bw_gold": float(g_l5["compression_p95_bw"]),
                    "l5s1_comp_p95_bw_v1": float(v1_l5["compression_p95_bw"]),
                    "l5s1_comp_p95_bw_v2": float(v2_l5["compression_p95_bw"]),
                    "abs_err_l5s1_comp_p95_bw_v1": e_comp_v1,
                    "abs_err_l5s1_comp_p95_bw_v2": e_comp_v2,
                    "delta_abs_err_l5s1_comp_p95_bw_v2_minus_v1": e_comp_v2 - e_comp_v1,
                    "rel_err_l5s1_comp_p95_pct_v1": e_comp_pct_v1,
                    "rel_err_l5s1_comp_p95_pct_v2": e_comp_pct_v2,
                    "delta_rel_err_l5s1_comp_p95_pct_v2_minus_v1": e_comp_pct_v2 - e_comp_pct_v1,
                    "frame_rmse_l5s1_comp_bw_v1": rmse_v1,
                    "frame_rmse_l5s1_comp_bw_v2": rmse_v2,
                    "delta_frame_rmse_l5s1_comp_bw_v2_minus_v1": rmse_v2 - rmse_v1,
                    "abs_err_l5s1_shear_p95_n_v1": e_shear_v1,
                    "abs_err_l5s1_shear_p95_n_v2": e_shear_v2,
                    "delta_abs_err_l5s1_shear_p95_n_v2_minus_v1": e_shear_v2 - e_shear_v1,
                    "abs_err_psoas_act_mean_v1": e_psoas_v1,
                    "abs_err_psoas_act_mean_v2": e_psoas_v2,
                    "delta_abs_err_psoas_act_mean_v2_minus_v1": e_psoas_v2 - e_psoas_v1,
                    "j_pdv2_vs_x_gold_force_rms_bw": float(
                        j_v2["input_wrench_diagnostics"]["j_pdv2_vs_x_gold_force_rms_bw"]
                    ),
                    "j_pdv2_vs_x_gold_moment_rms_bhbw": float(
                        j_v2["input_wrench_diagnostics"]["j_pdv2_vs_x_gold_moment_rms_bhbw"]
                    ),
                },
            }
        )
    return bundles


def _win_tie_loss(v1_vals: Sequence[float], v2_vals: Sequence[float], tol: float) -> dict[str, Any]:
    """Compare paired non-negative errors/residuals (`v2 < v1 - tol` => v2_win)."""
    n = len(v1_vals)
    if n == 0:
        return {
            "paired_trials": 0,
            "tolerance": tol,
            "v2_wins": 0,
            "ties": 0,
            "v1_wins": 0,
            "v2_win_rate_excl_ties": None,
            "v2_win_or_tie_rate": None,
            "v2_strict_zero_tol_wins": 0,
            "v1_strict_zero_tol_wins": 0,
            "delta_v2_minus_v1": _safe_stats([]),
        }
    a1 = np.asarray(v1_vals, dtype=float)
    a2 = np.asarray(v2_vals, dtype=float)
    diff = a2 - a1
    v2_wins = int(np.sum(diff < -tol))
    v1_wins = int(np.sum(diff > tol))
    ties = int(n - v2_wins - v1_wins)
    decisive = v2_wins + v1_wins
    return {
        "paired_trials": int(n),
        "tolerance": float(tol),
        "v2_wins": v2_wins,
        "ties": ties,
        "v1_wins": v1_wins,
        "v2_win_rate_excl_ties": float(v2_wins / decisive) if decisive > 0 else None,
        "v2_win_rate_all": float(v2_wins / n),
        "v2_win_or_tie_rate": float((v2_wins + ties) / n),
        "v2_strict_zero_tol_wins": int(np.sum(diff < 0.0)),
        "v1_strict_zero_tol_wins": int(np.sum(diff > 0.0)),
        "delta_v2_minus_v1": _safe_stats(diff.tolist()),
    }


def _summarize_win_rates_dual_view(ledgers: Sequence[dict[str, Any]]) -> dict[str, Any]:
    def _eval_sub(sub: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return {
            "trial_count": len(sub),
            "l5s1_comp_p95_abs_err_bw": _win_tie_loss(
                [r["abs_err_l5s1_comp_p95_bw_v1"] for r in sub],
                [r["abs_err_l5s1_comp_p95_bw_v2"] for r in sub],
                tol=1e-4,
            ),
            "l5s1_comp_p95_rel_err_pct": _win_tie_loss(
                [r["rel_err_l5s1_comp_p95_pct_v1"] for r in sub],
                [r["rel_err_l5s1_comp_p95_pct_v2"] for r in sub],
                tol=1e-2,
            ),
            "l5s1_frame_rmse_bw": _win_tie_loss(
                [r["frame_rmse_l5s1_comp_bw_v1"] for r in sub],
                [r["frame_rmse_l5s1_comp_bw_v2"] for r in sub],
                tol=1e-4,
            ),
            "l5s1_shear_p95_abs_err_n": _win_tie_loss(
                [r["abs_err_l5s1_shear_p95_n_v1"] for r in sub],
                [r["abs_err_l5s1_shear_p95_n_v2"] for r in sub],
                tol=0.05,
            ),
            "psoas_act_mean_abs_err": _win_tie_loss(
                [r["abs_err_psoas_act_mean_v1"] for r in sub],
                [r["abs_err_psoas_act_mean_v2"] for r in sub],
                tol=1e-4,
            ),
            "pelvis_residual_force_rms_bw_intrinsic": _win_tie_loss(
                [r["pelvis_res_rms_bw_v1"] for r in sub],
                [r["pelvis_res_rms_bw_v2"] for r in sub],
                tol=1e-4,
            ),
            "lower_10dof_reserve_to_id_ratio_intrinsic": _win_tie_loss(
                [r["lower_10dof_res_ratio_v1"] for r in sub],
                [r["lower_10dof_res_ratio_v2"] for r in sub],
                tol=1e-4,
            ),
            "so_failure_fraction_intrinsic": _win_tie_loss(
                [r["so_fail_v1"] for r in sub],
                [r["so_fail_v2"] for r in sub],
                tol=1e-6,
            ),
        }

    common_3way_gate = [
        r for r in ledgers if r["gate_x_gold"] and r["gate_j_v1"] and r["gate_j_v2"]
    ]
    both_j_gate = [r for r in ledgers if r["gate_j_v1"] and r["gate_j_v2"]]
    return {
        "gate_transitions_j_v1_to_v2": {
            "total_trials": len(ledgers),
            "v1_gate_pass_count": sum(1 for r in ledgers if r["gate_j_v1"]),
            "v2_gate_pass_count": sum(1 for r in ledgers if r["gate_j_v2"]),
            "both_pass": sum(1 for r in ledgers if r["gate_j_v1"] and r["gate_j_v2"]),
            "gained_gate_v1_fail_to_v2_pass": [
                f"{r['actor_id']}/{r['motion_id']}"
                for r in ledgers
                if (not r["gate_j_v1"]) and r["gate_j_v2"]
            ],
            "lost_gate_v1_pass_to_v2_fail": [
                f"{r['actor_id']}/{r['motion_id']}"
                for r in ledgers
                if r["gate_j_v1"] and (not r["gate_j_v2"])
            ],
            "both_fail": sum(1 for r in ledgers if (not r["gate_j_v1"]) and (not r["gate_j_v2"])),
            "common_3way_gate_with_x_gold_count": len(common_3way_gate),
        },
        "all_eligible": _eval_sub(ledgers),
        "common_3way_gate_passing_subset": _eval_sub(common_3way_gate),
        "both_j_gate_passing_subset": _eval_sub(both_j_gate),
    }


def _summarize_cohort_block(bundles: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for st_label, pred in (
        ("all", lambda b: True),
        ("non_jump", lambda b: b["meta"]["stratum"] == "non_jump"),
        ("jump", lambda b: b["meta"]["stratum"] == "jump"),
    ):
        sub = [b for b in bundles if pred(b)]
        gold_rows = [b["X_gold"] for b in sub]
        v1_rows = [b["J_v1"] for b in sub]
        v2_rows = [b["J_v2"] for b in sub]
        l_rows = [b["L_frozen"] for b in sub]
        zf_rows = [b["ZeroFoot_frozen"] for b in sub]
        ledgers = [b["per_trial_ledger"] for b in sub]

        out[st_label] = {
            "trial_count": len(sub),
            "scored_frames_10hz_sum": int(sum(r["scored_frames"] for r in v2_rows)),
            "input_wrench_pdv2_j_vs_x_gold": {
                "force_rms_bw": _safe_stats([r["j_pdv2_vs_x_gold_force_rms_bw"] for r in ledgers]),
                "moment_rms_bhbw": _safe_stats([r["j_pdv2_vs_x_gold_moment_rms_bhbw"] for r in ledgers]),
            },
            "cells_dual_view": {
                "PhysON_X_gold_frozen": summarize_m2_cell_dual_view(gold_rows),
                "PhysON_J_v1_frozen": summarize_m2_cell_dual_view(v1_rows),
                "PhysON_J_v2_pdv2": summarize_m2_cell_dual_view(v2_rows),
                "PhysON_L_frozen": summarize_m2_cell_dual_view(l_rows),
                "PhysON_ZeroFoot_frozen": summarize_m2_cell_dual_view(zf_rows),
            },
            "load_sensitivity_and_psoas_coupling_vs_x_gold": {
                "v1_J_vs_X_gold": compute_m2_load_sensitivity_and_psoas_coupling(
                    gold_rows, v1_rows, "PhysON_J_v1_vs_X_gold"
                ),
                "v2_J_vs_X_gold": compute_m2_load_sensitivity_and_psoas_coupling(
                    gold_rows, v2_rows, "PhysON_J_v2_pdv2_vs_X_gold"
                ),
                "frozen_L_vs_X_gold": compute_m2_load_sensitivity_and_psoas_coupling(
                    gold_rows, l_rows, "PhysON_L_frozen_vs_X_gold"
                ),
                "frozen_ZeroFoot_vs_X_gold": compute_m2_load_sensitivity_and_psoas_coupling(
                    gold_rows, zf_rows, "PhysON_ZeroFoot_frozen_vs_X_gold"
                ),
            },
            "v2_vs_v1_win_rate_ledger": _summarize_win_rates_dual_view(ledgers),
        }
    return out


def compile_pdv2_j_recheck_summary() -> dict[str, Any]:
    verified_assets = verify_pdv2_recheck_frozen_assets()
    bundles = load_all_69_paired_bundles()

    dev_27 = [b for b in bundles if b["meta"]["cohort"] == "dev"]
    ho_all_42 = [b for b in bundles if b["meta"]["cohort"] == "heldout"]
    ho_prim_26 = [b for b in ho_all_42 if b["meta"]["subject_stratum"] == "primary_clean"]
    ho_s003_16 = [b for b in ho_all_42 if b["meta"]["subject_stratum"] == "s003_separate"]
    ho_dev_matched_17 = [b for b in ho_all_42 if b["meta"]["in_dev_matched_s8_panel_17"]]

    all_ledgers = [b["per_trial_ledger"] for b in bundles]
    reused_ik_all = all(bool(b["J_v2"]["provenance"]["reused_frozen_fbls_ik"]) for b in bundles)
    reused_gold_all = all(bool(b["J_v2"]["provenance"]["reused_frozen_x_gold_reference"]) for b in bundles)
    max_ik_drift = float(max(r["ik_rms_abs_drift_vs_x_gold"] for r in all_ledgers))
    scored_mismatch = sum(
        1 for b in bundles if int(b["J_v2"]["scored_frames"]) != int(b["X_gold"]["scored_frames"])
    )

    # Top-10 largest improvements & shifts in |ΔL5_S1 comp p95| (BW)
    sorted_by_improvement = sorted(
        all_ledgers, key=lambda r: r["delta_abs_err_l5s1_comp_p95_bw_v2_minus_v1"]
    )

    strace_audit = audit_pdv2_recheck_strace_logs(OUT_RECHECK_LOGS)

    summary = {
        "schema": "m2-protocol-d-v2-j-single-column-recheck-v1",
        "base_git_head": "320c7d42a7bb6333b7b8eac5c3bfaeb5a815fd63",
        "honest_scope_label": (
            "Lightweight M2 (FBLS 324-muscle) x Protocol D v2 single-column PhysON + J replacement recheck "
            "(27 Dev trials [s001,s002,s004,s006] + 42 Held-out trials [primary clean s005,s007 26t + separate s003 16t]; "
            "ceteris-paribus read-only reuse of frozen 50 Hz FBLS IK and frozen PhysON_X_gold/L/ZeroFoot references; "
            "zero-byte modification to Phase 2/3 frozen configs, solvers, metrics, and 20261202 deliverables)"
        ),
        "provenance_and_zero_modification_audit": {
            "verified_frozen_assets_count": len(verified_assets),
            "reused_frozen_fbls_ik_all_69_trials": reused_ik_all,
            "reused_frozen_x_gold_reference_all_69_trials": reused_gold_all,
            "reran_x_gold_l_zerofoot_exp2_m3": False,
            "max_abs_ik_marker_rms_drift_m": max_ik_drift,
            "scored_frames_mismatch_vs_x_gold_count": scored_mismatch,
            "total_evaluated_trials": len(bundles),
            "dev_trials": len(dev_27),
            "heldout_primary_clean_trials": len(ho_prim_26),
            "heldout_separate_s003_trials": len(ho_s003_16),
            "heldout_all3_trials": len(ho_all_42),
            "heldout_dev_matched_17_trials": len(ho_dev_matched_17),
            "protocol_d_v2_branch_used": "new/X4_1:J",
            "concurrency_cap_enforced": 4,
        },
        "cohorts": {
            "dev_27t": _summarize_cohort_block(dev_27),
            "heldout_primary_clean_s005_s007_26t": _summarize_cohort_block(ho_prim_26),
            "heldout_separate_s003_16t": _summarize_cohort_block(ho_s003_16),
            "heldout_all3_42t": _summarize_cohort_block(ho_all_42),
            "heldout_dev_matched_17t": _summarize_cohort_block(ho_dev_matched_17),
            "combined_all_69t": _summarize_cohort_block(bundles),
        },
        "notable_trial_shifts_l5s1_comp_p95_bw": {
            "largest_v2_improvements_top8": sorted_by_improvement[:8],
            "largest_v2_regressions_top8": list(reversed(sorted_by_improvement[-8:])),
        },
        "strace_zero_violation_audit": strace_audit,
    }
    return summary, all_ledgers


def main() -> None:
    install_m2_pdv2_recheck_guard(allow_notes_write=True)
    summary, all_ledgers = compile_pdv2_j_recheck_summary()

    (OUT_RECHECK / "per_trial_v1_vs_v2_ledger_69t.json").write_text(
        json.dumps(all_ledgers, indent=2) + "\n", encoding="utf-8"
    )
    (OUT_RECHECK / "m2_protocol_d_v2_j_recheck.summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    notes_json = ROOT / "develop_logs/notes/20261203_m2_protocol_d_v2_j_recheck.summary.json"
    notes_json.parent.mkdir(parents=True, exist_ok=True)
    notes_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[M2-PDV2-SUMMARY] Wrote {notes_json} "
        f"(69 trials, strace violations={summary['strace_zero_violation_audit']['total_violations']}, "
        f"unclosed={len(summary['strace_zero_violation_audit']['unclosed_trace_files'])})",
        flush=True,
    )


if __name__ == "__main__":
    main()
