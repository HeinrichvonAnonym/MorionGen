"""M2 (FBLS) dual-view aggregation, psoas hip-lumbar coupling ledger, and K2.0 propagation sigma_conv."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .m2_m3_access import ALL_8_METHODS, POS2_METHODS, ROT6_METHODS


def _safe_stats(vals: Sequence[float]) -> dict[str, float | int | None]:
    arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
    if len(arr) == 0:
        return {"n": 0, "mean": None, "median": None, "iqr": None, "p95": None, "max": None}
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "iqr": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def _pearson_r(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 3 or float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def summarize_m2_cell_dual_view(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize an M2 cell strictly dual-reporting `all_eligible` alongside `m2_gate_passing`."""

    def _agg(sub: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return {
            "trial_count": len(sub),
            "ik_marker_rms_mean_m": _safe_stats([r["ik"]["ik_marker_rms_mean_m"] for r in sub]),
            "calcn_pos_err_rms_m": _safe_stats([r["ik"]["calcn_pos_err_rms_m"] for r in sub]),
            "so_failure_fraction": _safe_stats([r["numerical_self_consistency"]["so_failure_fraction"] for r in sub]),
            "lumbar_3dof_reserve_to_id_ratio": _safe_stats(
                [r["numerical_self_consistency"]["lumbar_3dof_reserve_to_id_ratio"] for r in sub]
            ),
            "lumbar_3dof_reserve_rms_nm": _safe_stats(
                [r["numerical_self_consistency"]["lumbar_3dof_reserve_rms_nm"] for r in sub]
            ),
            "lower_10dof_reserve_to_id_ratio": _safe_stats(
                [r["numerical_self_consistency"]["lower_10dof_reserve_to_id_ratio"] for r in sub]
            ),
            "arm_10dof_torque_rms_nm": _safe_stats(
                [r["numerical_self_consistency"]["arm_10dof_torque_rms_nm"] for r in sub]
            ),
            "pelvis_residual_force_rms_bw": _safe_stats(
                [r["numerical_self_consistency"]["pelvis_residual_force_rms_bw"] for r in sub]
            ),
            "pelvis_residual_moment_rms_nm": _safe_stats(
                [r["numerical_self_consistency"]["pelvis_residual_moment_rms_nm"] for r in sub]
            ),
            "lumbar_limit_fraction": _safe_stats(
                [r["numerical_self_consistency"]["lumbar_limit_fraction"] for r in sub]
            ),
            "e3_legacy_type2_fraction": _safe_stats(
                [r["numerical_self_consistency"]["e3_legacy_type2_fraction"] for r in sub]
            ),
            "l5s1_compression_mean_bw": _safe_stats([r["ivd_loads"]["L5_S1"]["compression_mean_bw"] for r in sub]),
            "l5s1_compression_p95_bw": _safe_stats([r["ivd_loads"]["L5_S1"]["compression_p95_bw"] for r in sub]),
            "l5s1_total_shear_p95_n": _safe_stats([r["ivd_loads"]["L5_S1"]["total_shear_p95_n"] for r in sub]),
            "l5s1_ap_shear_p95_n": _safe_stats([r["ivd_loads"]["L5_S1"]["ap_shear_p95_n"] for r in sub]),
            "l5s1_over_3400n_fraction": _safe_stats(
                [r["ivd_loads"]["L5_S1"]["compression_over_3400n_fraction"] for r in sub]
            ),
            "psoas_act_mean": _safe_stats([r["trunk_muscles"]["psoas"]["act_mean"] for r in sub]),
            "psoas_act_p95": _safe_stats([r["trunk_muscles"]["psoas"]["act_p95"] for r in sub]),
            "erector_spinae_act_mean": _safe_stats([r["trunk_muscles"]["erector_spinae"]["act_mean"] for r in sub]),
            "multifidus_act_mean": _safe_stats([r["trunk_muscles"]["multifidus"]["act_mean"] for r in sub]),
            "abdominals_act_mean": _safe_stats([r["trunk_muscles"]["abdominals"]["act_mean"] for r in sub]),
        }

    passed = [r for r in rows if r["m2_valid_gate"]["passed"]]
    return {
        "denominator_count": len(rows),
        "gate_pass_count": len(passed),
        "gate_pass_rate": float(len(passed) / max(1, len(rows))),
        "all_eligible": _agg(rows),
        "gate_passing_subset": _agg(passed),
    }


def compute_m2_load_sensitivity_and_psoas_coupling(
    gold_rows: Sequence[dict[str, Any]],
    comp_rows: Sequence[dict[str, Any]],
    comparison_label: str,
) -> dict[str, Any]:
    """Quantify top-down insensitivity + `Δτ_hip -> Δa_psoas -> ΔF_L5S1` coupling across paired frames & trials."""
    gold_by_key = {(r["actor_id"], r["motion_id"]): r for r in gold_rows}
    comp_by_key = {(r["actor_id"], r["motion_id"]): r for r in comp_rows}
    keys = sorted(set(gold_by_key) & set(comp_by_key))

    def _compute_subset(sub_keys: Sequence[tuple[str, str]]) -> dict[str, Any]:
        trial_abs_comp_mean_bw = []
        trial_abs_comp_p95_bw = []
        trial_rel_comp_p95_pct = []
        trial_abs_shear_p95_n = []
        trial_abs_psoas_act = []
        trial_abs_es_act = []
        trial_abs_iliacus_act = []
        frame_rmse_comp_bw = []

        all_d_tau_hip: list[np.ndarray] = []
        all_d_a_psoas: list[np.ndarray] = []
        all_d_f_psoas_bw: list[np.ndarray] = []
        all_d_a_iliacus: list[np.ndarray] = []
        all_d_f_l5s1_bw: list[np.ndarray] = []

        for k in sub_keys:
            gr = gold_by_key[k]
            cr = comp_by_key[k]
            g_l5 = gr["ivd_loads"]["L5_S1"]
            c_l5 = cr["ivd_loads"]["L5_S1"]
            trial_abs_comp_mean_bw.append(abs(c_l5["compression_mean_bw"] - g_l5["compression_mean_bw"]))
            trial_abs_comp_p95_bw.append(abs(c_l5["compression_p95_bw"] - g_l5["compression_p95_bw"]))
            trial_rel_comp_p95_pct.append(
                100.0 * abs(c_l5["compression_p95_bw"] - g_l5["compression_p95_bw"]) / max(g_l5["compression_p95_bw"], 0.1)
            )
            trial_abs_shear_p95_n.append(abs(c_l5["total_shear_p95_n"] - g_l5["total_shear_p95_n"]))
            trial_abs_psoas_act.append(
                abs(cr["trunk_muscles"]["psoas"]["act_mean"] - gr["trunk_muscles"]["psoas"]["act_mean"])
            )
            trial_abs_es_act.append(
                abs(
                    cr["trunk_muscles"]["erector_spinae"]["act_mean"]
                    - gr["trunk_muscles"]["erector_spinae"]["act_mean"]
                )
            )
            trial_abs_iliacus_act.append(
                abs(cr["hip_coupling_summary"]["iliacus_act_mean"] - gr["hip_coupling_summary"]["iliacus_act_mean"])
            )

            with np.load(Path(gr["series_npz"]), allow_pickle=False) as gz, np.load(
                Path(cr["series_npz"]), allow_pickle=False
            ) as cz:
                d_f_l5 = cz["l5s1_comp_bw"] - gz["l5s1_comp_bw"]
                d_tau = cz["hip_flex_pos_sum_nm"] - gz["hip_flex_pos_sum_nm"]
                d_aps = cz["psoas_act"] - gz["psoas_act"]
                d_fps = cz["psoas_force_bw"] - gz["psoas_force_bw"]
                d_ail = cz["iliacus_act"] - gz["iliacus_act"]
                frame_rmse_comp_bw.append(float(np.sqrt(np.mean(np.square(d_f_l5)))))
                all_d_tau_hip.append(d_tau)
                all_d_a_psoas.append(d_aps)
                all_d_f_psoas_bw.append(d_fps)
                all_d_a_iliacus.append(d_ail)
                all_d_f_l5s1_bw.append(d_f_l5)

        if all_d_tau_hip:
            v_dtau = np.concatenate(all_d_tau_hip)
            v_daps = np.concatenate(all_d_a_psoas)
            v_dfps = np.concatenate(all_d_f_psoas_bw)
            v_dail = np.concatenate(all_d_a_iliacus)
            v_dl5 = np.concatenate(all_d_f_l5s1_bw)
            slope_l5_per_fps = (
                float(np.polyfit(v_dfps, v_dl5, 1)[0]) if float(np.std(v_dfps)) > 1e-9 else None
            )
            coupling = {
                "pooled_frames": int(len(v_dtau)),
                "r_delta_tau_hip_vs_delta_a_psoas": _pearson_r(v_dtau, v_daps),
                "r_delta_tau_hip_vs_delta_a_iliacus": _pearson_r(v_dtau, v_dail),
                "r_delta_a_psoas_vs_delta_l5s1_comp_bw": _pearson_r(v_daps, v_dl5),
                "r_delta_f_psoas_bw_vs_delta_l5s1_comp_bw": _pearson_r(v_dfps, v_dl5),
                "r_delta_tau_hip_vs_delta_l5s1_comp_bw": _pearson_r(v_dtau, v_dl5),
                "slope_delta_l5s1_bw_per_delta_f_psoas_bw": slope_l5_per_fps,
                "mean_abs_delta_f_psoas_bw": float(np.mean(np.abs(v_dfps))),
                "mean_abs_delta_l5s1_comp_bw": float(np.mean(np.abs(v_dl5))),
            }
        else:
            coupling = {"pooled_frames": 0}

        return {
            "trial_count": len(sub_keys),
            "l5s1_comp_mean_abs_diff_bw": _safe_stats(trial_abs_comp_mean_bw),
            "l5s1_comp_p95_abs_diff_bw": _safe_stats(trial_abs_comp_p95_bw),
            "l5s1_comp_p95_rel_diff_pct": _safe_stats(trial_rel_comp_p95_pct),
            "l5s1_frame_rmse_bw": _safe_stats(frame_rmse_comp_bw),
            "l5s1_shear_p95_abs_diff_n": _safe_stats(trial_abs_shear_p95_n),
            "psoas_act_mean_abs_diff": _safe_stats(trial_abs_psoas_act),
            "erector_spinae_act_mean_abs_diff": _safe_stats(trial_abs_es_act),
            "iliacus_act_mean_abs_diff": _safe_stats(trial_abs_iliacus_act),
            "psoas_hip_lumbar_coupling": coupling,
        }

    both_gate_keys = [
        k for k in keys if gold_by_key[k]["m2_valid_gate"]["passed"] and comp_by_key[k]["m2_valid_gate"]["passed"]
    ]
    return {
        "comparison": comparison_label,
        "paired_trials": len(keys),
        "both_gate_passing_trials": len(both_gate_keys),
        "all_eligible": _compute_subset(keys),
        "gate_passing_subset": _compute_subset(both_gate_keys),
    }


def summarize_m2_exp2_propagation(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute M2-Exp2 K2.0 propagation noise floor and cross-method sigma_conv for rot6 vs pos2."""
    by_wr = {(r["window_id"], r["route"]): r for r in rows}
    wids = sorted({r["window_id"] for r in rows})

    def _analyze_windows(target_wids: Sequence[str]) -> dict[str, Any]:
        per_method: dict[str, Any] = {}
        rot6_signed_comp_all: dict[str, list[float]] = {w: [] for w in target_wids}
        rot6_signed_shear_all: dict[str, list[float]] = {w: [] for w in target_wids}
        pos2_signed_comp_all: dict[str, list[float]] = {w: [] for w in target_wids}
        rot6_signed_comp_gate: dict[str, list[float]] = {w: [] for w in target_wids}
        rot6_signed_shear_gate: dict[str, list[float]] = {w: [] for w in target_wids}
        pos2_signed_comp_gate: dict[str, list[float]] = {w: [] for w in target_wids}

        for m in ALL_8_METHODS:
            abs_comp_all, signed_comp_all, abs_shear_all, abs_psoas_all, abs_es_all = [], [], [], [], []
            abs_comp_gate, signed_comp_gate, abs_shear_gate, abs_psoas_gate, abs_es_gate = [], [], [], [], []
            fk_gate_pass = 0
            both_gate_pass = 0
            n_avail = 0
            for w in target_wids:
                if (w, "R_K") not in by_wr or (w, m) not in by_wr:
                    continue
                rk = by_wr[(w, "R_K")]
                fk = by_wr[(w, m)]
                n_avail += 1
                if fk["m2_valid_gate"]["passed"]:
                    fk_gate_pass += 1
                dc = fk["ivd_loads"]["L5_S1"]["compression_p95_bw"] - rk["ivd_loads"]["L5_S1"]["compression_p95_bw"]
                ds = fk["ivd_loads"]["L5_S1"]["total_shear_p95_n"] - rk["ivd_loads"]["L5_S1"]["total_shear_p95_n"]
                dp = abs(fk["trunk_muscles"]["psoas"]["act_mean"] - rk["trunk_muscles"]["psoas"]["act_mean"])
                de = abs(
                    fk["trunk_muscles"]["erector_spinae"]["act_mean"]
                    - rk["trunk_muscles"]["erector_spinae"]["act_mean"]
                )
                signed_comp_all.append(dc)
                abs_comp_all.append(abs(dc))
                abs_shear_all.append(abs(ds))
                abs_psoas_all.append(dp)
                abs_es_all.append(de)
                if m in ROT6_METHODS:
                    rot6_signed_comp_all[w].append(dc)
                    rot6_signed_shear_all[w].append(ds)
                elif m in POS2_METHODS:
                    pos2_signed_comp_all[w].append(dc)

                if rk["m2_valid_gate"]["passed"] and fk["m2_valid_gate"]["passed"]:
                    both_gate_pass += 1
                    signed_comp_gate.append(dc)
                    abs_comp_gate.append(abs(dc))
                    abs_shear_gate.append(abs(ds))
                    abs_psoas_gate.append(dp)
                    abs_es_gate.append(de)
                    if m in ROT6_METHODS:
                        rot6_signed_comp_gate[w].append(dc)
                        rot6_signed_shear_gate[w].append(ds)
                    elif m in POS2_METHODS:
                        pos2_signed_comp_gate[w].append(dc)

            per_method[m] = {
                "group": "rot6" if m in ROT6_METHODS else "pos2",
                "denominator_windows": n_avail,
                "fk_gate_pass_count": fk_gate_pass,
                "both_gate_pass_count": both_gate_pass,
                "all_eligible": {
                    "l5s1_comp_p95_abs_err_bw": _safe_stats(abs_comp_all),
                    "l5s1_comp_p95_signed_bias_bw": _safe_stats(signed_comp_all),
                    "l5s1_shear_p95_abs_err_n": _safe_stats(abs_shear_all),
                    "psoas_act_abs_err": _safe_stats(abs_psoas_all),
                    "erector_spinae_act_abs_err": _safe_stats(abs_es_all),
                },
                "gate_passing_subset": {
                    "l5s1_comp_p95_abs_err_bw": _safe_stats(abs_comp_gate),
                    "l5s1_comp_p95_signed_bias_bw": _safe_stats(signed_comp_gate),
                    "l5s1_shear_p95_abs_err_n": _safe_stats(abs_shear_gate),
                    "psoas_act_abs_err": _safe_stats(abs_psoas_gate),
                    "erector_spinae_act_abs_err": _safe_stats(abs_es_gate),
                },
            }

        def _sigma_conv(win_dict: dict[str, list[float]]) -> float | None:
            vars_w = [float(np.var(vs, ddof=1)) for vs in win_dict.values() if len(vs) >= 2]
            return float(np.sqrt(np.mean(vars_w))) if vars_w else None

        rot6_abs_all = [
            per_method[m]["all_eligible"]["l5s1_comp_p95_abs_err_bw"]["mean"]
            for m in ROT6_METHODS
            if per_method[m]["all_eligible"]["l5s1_comp_p95_abs_err_bw"]["mean"] is not None
        ]
        rot6_abs_gate = [
            per_method[m]["gate_passing_subset"]["l5s1_comp_p95_abs_err_bw"]["mean"]
            for m in ROT6_METHODS
            if per_method[m]["gate_passing_subset"]["l5s1_comp_p95_abs_err_bw"]["mean"] is not None
        ]
        pos2_abs_all = [
            per_method[m]["all_eligible"]["l5s1_comp_p95_abs_err_bw"]["mean"]
            for m in POS2_METHODS
            if per_method[m]["all_eligible"]["l5s1_comp_p95_abs_err_bw"]["mean"] is not None
        ]
        pos2_abs_gate = [
            per_method[m]["gate_passing_subset"]["l5s1_comp_p95_abs_err_bw"]["mean"]
            for m in POS2_METHODS
            if per_method[m]["gate_passing_subset"]["l5s1_comp_p95_abs_err_bw"]["mean"] is not None
        ]
        sigma_rot6_comp_all = _sigma_conv(rot6_signed_comp_all)
        sigma_rot6_shear_all = _sigma_conv(rot6_signed_shear_all)
        sigma_rot6_comp_gate = _sigma_conv(rot6_signed_comp_gate)
        sigma_rot6_shear_gate = _sigma_conv(rot6_signed_shear_gate)
        sigma_pos2_comp_all = _sigma_conv(pos2_signed_comp_all)
        sigma_pos2_comp_gate = _sigma_conv(pos2_signed_comp_gate)

        return {
            "window_count": len(target_wids),
            "reference_rk_summary": summarize_m2_cell_dual_view(
                [by_wr[(w, "R_K")] for w in target_wids if (w, "R_K") in by_wr]
            ),
            "per_method": per_method,
            "rot6_summary": {
                "mean_of_method_means_l5s1_comp_p95_abs_err_bw_all": float(np.mean(rot6_abs_all))
                if rot6_abs_all
                else None,
                "mean_of_method_means_l5s1_comp_p95_abs_err_bw_gated": float(np.mean(rot6_abs_gate))
                if rot6_abs_gate
                else None,
                "sigma_conv_l5s1_comp_p95_bw_all": sigma_rot6_comp_all,
                "sigma_conv_l5s1_comp_p95_bw_gated": sigma_rot6_comp_gate,
                "mdd_95_l5s1_comp_p95_bw_all": float(1.96 * np.sqrt(2.0) * sigma_rot6_comp_all)
                if sigma_rot6_comp_all is not None
                else None,
                "mdd_95_l5s1_comp_p95_bw_gated": float(1.96 * np.sqrt(2.0) * sigma_rot6_comp_gate)
                if sigma_rot6_comp_gate is not None
                else None,
                "sigma_conv_l5s1_shear_p95_n_all": sigma_rot6_shear_all,
                "sigma_conv_l5s1_shear_p95_n_gated": sigma_rot6_shear_gate,
                "mdd_95_l5s1_shear_p95_n_gated": float(1.96 * np.sqrt(2.0) * sigma_rot6_shear_gate)
                if sigma_rot6_shear_gate is not None
                else None,
            },
            "pos2_summary": {
                "mean_of_method_means_l5s1_comp_p95_abs_err_bw_all": float(np.mean(pos2_abs_all))
                if pos2_abs_all
                else None,
                "mean_of_method_means_l5s1_comp_p95_abs_err_bw_gated": float(np.mean(pos2_abs_gate))
                if pos2_abs_gate
                else None,
                "sigma_conv_l5s1_comp_p95_bw_all": sigma_pos2_comp_all,
                "sigma_conv_l5s1_comp_p95_bw_gated": sigma_pos2_comp_gate,
                "mdd_95_l5s1_comp_p95_bw_gated": float(1.96 * np.sqrt(2.0) * sigma_pos2_comp_gate)
                if sigma_pos2_comp_gate is not None
                else None,
            },
        }

    sup_wids = [w for w in wids if by_wr[(w, "R_K")]["support_stratum"] == "force_supported"]
    chair_wids = [w for w in wids if by_wr[(w, "R_K")]["support_stratum"] == "unmeasured_chair"]
    return {
        "force_supported_12w": _analyze_windows(sup_wids),
        "unmeasured_chair_4w": _analyze_windows(chair_wids),
        "all_16w_combined": _analyze_windows(wids),
    }
