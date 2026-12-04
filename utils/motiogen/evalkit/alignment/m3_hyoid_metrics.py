"""M3 (HYOID) 3-subcohort dual-view aggregation, Contract L4 accounting, rot6 sigma_conv, and Exp3 perturbation MDD."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .m2_m3_access import POS2_METHODS, ROT6_METHODS

M3_COHORT_ORDER = ("han_optical", "industrial_bvh", "andy_optical")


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


def summarize_m3_cohort_dual_view(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize M3 R_K or baseline rows strictly preserving full window denominator alongside M3-Valid subset."""
    na_rows = [r for r in rows if r.get("status") == "not_applicable"]
    insuff_rows = [r for r in rows if r.get("status") == "insufficient_observation"]
    ok_rows = [r for r in rows if r.get("status") == "ok"]
    gate_rows = [r for r in ok_rows if r["m3_valid_gate"]["passed"]]

    def _agg(sub: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return {
            "evaluated_window_count": len(sub),
            "both_rot_valid_frac": _safe_stats([r["observation"]["both_rot_valid_frac"] for r in sub]),
            "skull_fit_err_mean_deg": _safe_stats([r["pose_fit"]["skull_fit_err_mean_deg"] for r in sub]),
            "neck_limit_fraction": _safe_stats([r["pose_fit"]["neck_limit_fraction"] for r in sub]),
            "so_failure_fraction": _safe_stats([r["numerical_self_consistency"]["so_failure_fraction"] for r in sub]),
            "neck_6dof_id_total_rms_nm": _safe_stats(
                [r["numerical_self_consistency"]["neck_6dof_id_total_rms_nm"] for r in sub]
            ),
            "neck_6dof_id_net_active_rms_nm": _safe_stats(
                [r["numerical_self_consistency"]["neck_6dof_id_net_active_rms_nm"] for r in sub]
            ),
            "neck_6dof_bushing_rms_nm": _safe_stats(
                [r["numerical_self_consistency"]["neck_6dof_bushing_rms_nm"] for r in sub]
            ),
            "neck_6dof_muscle_rms_nm": _safe_stats(
                [r["numerical_self_consistency"]["neck_6dof_muscle_rms_nm"] for r in sub]
            ),
            "bushing_to_total_id_ratio": _safe_stats(
                [r["numerical_self_consistency"]["bushing_to_total_id_ratio"] for r in sub]
            ),
            "muscle_to_total_id_ratio": _safe_stats(
                [r["numerical_self_consistency"]["muscle_to_total_id_ratio"] for r in sub]
            ),
            "neck_6dof_reserve_rms_nm": _safe_stats(
                [r["numerical_self_consistency"]["neck_6dof_reserve_rms_nm"] for r in sub]
            ),
            "neck_6dof_reserve_to_net_id_ratio": _safe_stats(
                [r["numerical_self_consistency"]["neck_6dof_reserve_to_net_id_ratio"] for r in sub]
            ),
            "base_6dof_residual_force_rms_bw": _safe_stats(
                [r["numerical_self_consistency"]["base_6dof_residual_force_rms_bw"] for r in sub]
            ),
            "c7t1_compression_mean_bw": _safe_stats(
                [r["cervical_loads"]["C7_T1"]["compression_mean_bw"] for r in sub]
            ),
            "c7t1_compression_p95_bw": _safe_stats(
                [r["cervical_loads"]["C7_T1"]["compression_p95_bw"] for r in sub]
            ),
            "c7t1_compression_p95_n": _safe_stats(
                [r["cervical_loads"]["C7_T1"]["compression_p95_n"] for r in sub]
            ),
            "c7t1_total_shear_p95_n": _safe_stats(
                [r["cervical_loads"]["C7_T1"]["total_shear_p95_n"] for r in sub]
            ),
            "c0c1_compression_p95_bw": _safe_stats(
                [r["cervical_loads"]["C0_C1"]["compression_p95_bw"] for r in sub]
            ),
            "c0c1_total_shear_p95_n": _safe_stats(
                [r["cervical_loads"]["C0_C1"]["total_shear_p95_n"] for r in sub]
            ),
            "extensors_act_mean": _safe_stats([r["neck_muscles"]["extensors"]["act_mean"] for r in sub]),
            "extensors_act_p95": _safe_stats([r["neck_muscles"]["extensors"]["act_p95"] for r in sub]),
            "flexors_act_mean": _safe_stats([r["neck_muscles"]["flexors"]["act_mean"] for r in sub]),
            "hyoid_act_mean": _safe_stats([r["neck_muscles"]["hyoid"]["act_mean"] for r in sub]),
        }

    return {
        "denominator_window_count": len(rows),
        "not_applicable_count": len(na_rows),
        "insufficient_observation_count": len(insuff_rows),
        "insufficient_observation_windows": [r["window_id"] for r in insuff_rows],
        "evaluated_ok_count": len(ok_rows),
        "gate_pass_count": len(gate_rows),
        "gate_pass_rate_over_denominator": float(len(gate_rows) / max(1, len(rows))),
        "gate_pass_rate_over_evaluated": float(len(gate_rows) / max(1, len(ok_rows))) if ok_rows else 0.0,
        "all_evaluated": _agg(ok_rows),
        "gate_passing_subset": _agg(gate_rows),
    }


def summarize_m3_by_three_subcohorts(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for cid in M3_COHORT_ORDER:
        sub = [r for r in rows if r.get("cohort_id") == cid]
        out[cid] = summarize_m3_cohort_dual_view(sub)
    out["clean_two_cohorts_38w"] = summarize_m3_cohort_dual_view(
        [r for r in rows if r.get("cohort_id") in ("han_optical", "industrial_bvh")]
    )
    out["all_48w_combined"] = summarize_m3_cohort_dual_view(rows)
    return out


def summarize_m3_exp2_propagation(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize M3-Exp2 rot6 propagation errors + deterministic pos2 N/A audit stratified by the 3 subcohorts."""
    by_wm = {(r["window_id"], r["method"]): r for r in rows}
    all_wids = sorted({r["window_id"] for r in rows})

    def _analyze_cohort(target_wids: Sequence[str]) -> dict[str, Any]:
        per_method: dict[str, Any] = {}
        # Compute paired errors on (a) all observable R_K windows, and (b) paired M3-Valid windows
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
            n_obs_paired, n_gate_paired = 0, 0

            for w in target_wids:
                rk = by_wm.get((w, "R_K"))
                fk = by_wm.get((w, m))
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

        rot6_gate_means = [
            per_method[m]["gate_passing_subset"]["c7t1_comp_p95_abs_err_bw"]["mean"]
            for m in ROT6_METHODS
            if per_method[m]["gate_passing_subset"]["c7t1_comp_p95_abs_err_bw"]["mean"] is not None
        ]
        return {
            "denominator_windows": len(target_wids),
            "per_method": per_method,
            "rot6_dispersion": {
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

    wids_by_cohort = {
        cid: sorted({r["window_id"] for r in rows if r.get("cohort_id") == cid}) for cid in M3_COHORT_ORDER
    }
    clean_38_wids = sorted(wids_by_cohort["han_optical"] + wids_by_cohort["industrial_bvh"])
    return {
        "han_optical_16w": _analyze_cohort(wids_by_cohort["han_optical"]),
        "industrial_bvh_22w": _analyze_cohort(wids_by_cohort["industrial_bvh"]),
        "andy_optical_10w": _analyze_cohort(wids_by_cohort["andy_optical"]),
        "clean_two_cohorts_38w": _analyze_cohort(clean_38_wids),
        "all_48w_combined": _analyze_cohort(all_wids),
    }


def summarize_m3_exp3_perturbation(
    pert_rows: Sequence[dict[str, Any]],
    rot6_dispersion_han: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Quantify +0/+10/+20/+30 deg sagittal flexion sensitivity, monotonicity, and SNR/MDD on 16 Han windows."""
    angles = sorted({float(r["delta_flex_deg"]) for r in pert_rows})
    by_wa = {(r["window_id"], float(r["delta_flex_deg"])): r for r in pert_rows if r.get("status") == "ok"}
    wids = sorted({r["window_id"] for r in pert_rows})

    per_angle: dict[str, Any] = {}
    for ang in angles:
        sub = [by_wa[(w, ang)] for w in wids if (w, ang) in by_wa]
        per_angle[f"+{ang:g}deg"] = {
            "window_count": len(sub),
            "gate_pass_count": sum(1 for r in sub if r["m3_valid_gate"]["passed"]),
            "neck_limit_fraction": _safe_stats([r["pose_fit"]["neck_limit_fraction"] for r in sub]),
            "pitch_sum_flex_mean_deg": _safe_stats(
                [r["numerical_self_consistency"]["pitch_sum_flex_mean_deg"] for r in sub]
            ),
            "c7t1_comp_mean_bw": _safe_stats([r["cervical_loads"]["C7_T1"]["compression_mean_bw"] for r in sub]),
            "c7t1_comp_p95_bw": _safe_stats([r["cervical_loads"]["C7_T1"]["compression_p95_bw"] for r in sub]),
            "c7t1_comp_p95_n": _safe_stats([r["cervical_loads"]["C7_T1"]["compression_p95_n"] for r in sub]),
            "c7t1_shear_p95_n": _safe_stats([r["cervical_loads"]["C7_T1"]["total_shear_p95_n"] for r in sub]),
            "extensors_act_mean": _safe_stats([r["neck_muscles"]["extensors"]["act_mean"] for r in sub]),
            "extensors_act_p95": _safe_stats([r["neck_muscles"]["extensors"]["act_p95"] for r in sub]),
            "bushing_to_total_id_ratio": _safe_stats(
                [r["numerical_self_consistency"]["bushing_to_total_id_ratio"] for r in sub]
            ),
        }

    # Monotonicity & linear sensitivity slopes across 0 -> +10 -> +20 -> +30 deg
    mono_comp_p95 = 0
    mono_comp_mean = 0
    mono_shear_p95 = 0
    mono_ext_mean = 0
    slopes_comp_p95_bw_per_10deg = []
    slopes_comp_p95_n_per_10deg = []
    slopes_shear_p95_n_per_10deg = []
    slopes_ext_per_10deg = []
    deltas_10, deltas_20, deltas_30 = [], [], []
    complete_wids = []

    for w in wids:
        if not all((w, a) in by_wa for a in angles):
            continue
        complete_wids.append(w)
        c_p95 = [by_wa[(w, a)]["cervical_loads"]["C7_T1"]["compression_p95_bw"] for a in angles]
        c_p95_n = [by_wa[(w, a)]["cervical_loads"]["C7_T1"]["compression_p95_n"] for a in angles]
        c_mean = [by_wa[(w, a)]["cervical_loads"]["C7_T1"]["compression_mean_bw"] for a in angles]
        s_p95 = [by_wa[(w, a)]["cervical_loads"]["C7_T1"]["total_shear_p95_n"] for a in angles]
        e_mean = [by_wa[(w, a)]["neck_muscles"]["extensors"]["act_mean"] for a in angles]

        if all(c_p95[i] < c_p95[i + 1] for i in range(len(angles) - 1)):
            mono_comp_p95 += 1
        if all(c_mean[i] < c_mean[i + 1] for i in range(len(angles) - 1)):
            mono_comp_mean += 1
        if all(s_p95[i] < s_p95[i + 1] for i in range(len(angles) - 1)):
            mono_shear_p95 += 1
        if all(e_mean[i] <= e_mean[i + 1] + 1e-6 and e_mean[-1] > e_mean[0] for i in range(len(angles) - 1)):
            mono_ext_mean += 1

        x10 = np.asarray(angles, dtype=float) / 10.0
        slopes_comp_p95_bw_per_10deg.append(float(np.polyfit(x10, c_p95, 1)[0]))
        slopes_comp_p95_n_per_10deg.append(float(np.polyfit(x10, c_p95_n, 1)[0]))
        slopes_shear_p95_n_per_10deg.append(float(np.polyfit(x10, s_p95, 1)[0]))
        slopes_ext_per_10deg.append(float(np.polyfit(x10, e_mean, 1)[0]))

        if 0.0 in angles and 10.0 in angles:
            deltas_10.append(
                by_wa[(w, 10.0)]["cervical_loads"]["C7_T1"]["compression_p95_bw"]
                - by_wa[(w, 0.0)]["cervical_loads"]["C7_T1"]["compression_p95_bw"]
            )
        if 0.0 in angles and 20.0 in angles:
            deltas_20.append(
                by_wa[(w, 20.0)]["cervical_loads"]["C7_T1"]["compression_p95_bw"]
                - by_wa[(w, 0.0)]["cervical_loads"]["C7_T1"]["compression_p95_bw"]
            )
        if 0.0 in angles and 30.0 in angles:
            deltas_30.append(
                by_wa[(w, 30.0)]["cervical_loads"]["C7_T1"]["compression_p95_bw"]
                - by_wa[(w, 0.0)]["cervical_loads"]["C7_T1"]["compression_p95_bw"]
            )

    n_comp = max(1, len(complete_wids))
    slope_bw_mean = float(np.mean(slopes_comp_p95_bw_per_10deg)) if slopes_comp_p95_bw_per_10deg else None
    mdd_deg_equivalent = None
    mdd_bw = rot6_dispersion_han.get("mdd_95_c7t1_comp_p95_bw_gated") if rot6_dispersion_han else None
    if mdd_bw is not None and slope_bw_mean and slope_bw_mean > 1e-6:
        mdd_deg_equivalent = float(10.0 * mdd_bw / slope_bw_mean)

    # Stratify by baseline sagittal pitch regime: forward/neutral (pitch_0 >= 0 deg) vs extended (pitch_0 < 0 deg, U-curve unloading toward 0 deg)
    def _regime_summary(sub_wids: list[str]) -> dict[str, Any]:
        if not sub_wids:
            return {"window_count": 0}
        mc_p95, mc_mn, me_mn = 0, 0, 0
        sl_p95_bw, sl_p95_n, sl_sh_n, sl_ext = [], [], [], []
        x10 = np.asarray(angles, dtype=float) / 10.0
        for w in sub_wids:
            cp95 = [by_wa[(w, a)]["cervical_loads"]["C7_T1"]["compression_p95_bw"] for a in angles]
            cp95n = [by_wa[(w, a)]["cervical_loads"]["C7_T1"]["compression_p95_n"] for a in angles]
            cmn = [by_wa[(w, a)]["cervical_loads"]["C7_T1"]["compression_mean_bw"] for a in angles]
            sp95 = [by_wa[(w, a)]["cervical_loads"]["C7_T1"]["total_shear_p95_n"] for a in angles]
            emn = [by_wa[(w, a)]["neck_muscles"]["extensors"]["act_mean"] for a in angles]
            if all(cp95[i] < cp95[i + 1] for i in range(len(angles) - 1)):
                mc_p95 += 1
            if all(cmn[i] < cmn[i + 1] for i in range(len(angles) - 1)):
                mc_mn += 1
            if all(emn[i] <= emn[i + 1] + 1e-6 and emn[-1] > emn[0] for i in range(len(angles) - 1)):
                me_mn += 1
            sl_p95_bw.append(float(np.polyfit(x10, cp95, 1)[0]))
            sl_p95_n.append(float(np.polyfit(x10, cp95n, 1)[0]))
            sl_sh_n.append(float(np.polyfit(x10, sp95, 1)[0]))
            sl_ext.append(float(np.polyfit(x10, emn, 1)[0]))
        ns = len(sub_wids)
        sbw = float(np.mean(sl_p95_bw))
        return {
            "window_count": ns,
            "window_ids": sub_wids,
            "strict_monotonic_c7t1_comp_p95_fraction": float(mc_p95 / ns),
            "strict_monotonic_c7t1_comp_mean_fraction": float(mc_mn / ns),
            "monotonic_extensors_act_mean_fraction": float(me_mn / ns),
            "c7t1_comp_p95_bw_per_10deg": _safe_stats(sl_p95_bw),
            "c7t1_comp_p95_n_per_10deg": _safe_stats(sl_p95_n),
            "c7t1_shear_p95_n_per_10deg": _safe_stats(sl_sh_n),
            "extensors_act_mean_per_10deg": _safe_stats(sl_ext),
            "mdd_95_equivalent_neck_flexion_deg": float(10.0 * mdd_bw / sbw)
            if (mdd_bw is not None and sbw > 1e-6)
            else None,
        }

    flex_wids = [
        w for w in complete_wids if by_wa[(w, 0.0)]["numerical_self_consistency"]["pitch_sum_flex_mean_deg"] >= 0.0
    ]
    ext_wids = [
        w for w in complete_wids if by_wa[(w, 0.0)]["numerical_self_consistency"]["pitch_sum_flex_mean_deg"] < 0.0
    ]

    return {
        "window_count": len(complete_wids),
        "per_angle": per_angle,
        "monotonicity": {
            "strict_monotonic_c7t1_comp_p95_fraction": float(mono_comp_p95 / n_comp),
            "strict_monotonic_c7t1_comp_mean_fraction": float(mono_comp_mean / n_comp),
            "strict_monotonic_c7t1_shear_p95_fraction": float(mono_shear_p95 / n_comp),
            "monotonic_extensors_act_mean_fraction": float(mono_ext_mean / n_comp),
        },
        "sensitivity_slopes_per_10deg": {
            "c7t1_comp_p95_bw_per_10deg": _safe_stats(slopes_comp_p95_bw_per_10deg),
            "c7t1_comp_p95_n_per_10deg": _safe_stats(slopes_comp_p95_n_per_10deg),
            "c7t1_shear_p95_n_per_10deg": _safe_stats(slopes_shear_p95_n_per_10deg),
            "extensors_act_mean_per_10deg": _safe_stats(slopes_ext_per_10deg),
        },
        "paired_deltas_from_0deg_c7t1_comp_p95_bw": {
            "delta_10deg_bw": _safe_stats(deltas_10),
            "delta_20deg_bw": _safe_stats(deltas_20),
            "delta_30deg_bw": _safe_stats(deltas_30),
        },
        "mdd_95_equivalent_neck_flexion_deg": mdd_deg_equivalent,
        "regime_stratified": {
            "forward_or_neutral_baseline_pitch0_ge_0deg": _regime_summary(flex_wids),
            "extended_baseline_pitch0_lt_0deg_unloading_toward_neutral": _regime_summary(ext_wids),
        },
    }
