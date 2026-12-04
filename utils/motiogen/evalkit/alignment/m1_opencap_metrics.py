"""Pure mathematical, biomechanical, EMG, and JRF metrics for M1 OpenCap Dev Pilot."""
from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any, Sequence

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.stats import pearsonr

G_ACC = 9.80665

PELVIS_TRANS_3 = ("pelvis_tx", "pelvis_ty", "pelvis_tz")
PELVIS_ROT_3 = ("pelvis_tilt", "pelvis_list", "pelvis_rotation")
PELVIS_6 = PELVIS_ROT_3 + PELVIS_TRANS_3

LOWER_DOF10 = (
    "hip_flexion_r",
    "hip_adduction_r",
    "hip_rotation_r",
    "knee_angle_r",
    "ankle_angle_r",
    "hip_flexion_l",
    "hip_adduction_l",
    "hip_rotation_l",
    "knee_angle_l",
    "ankle_angle_l",
)
SUBTALAR_2 = ("subtalar_angle_r", "subtalar_angle_l")
MTP_2 = ("mtp_angle_r", "mtp_angle_l")
LOWER_DOF12 = LOWER_DOF10 + SUBTALAR_2
LOWER_DOF14 = LOWER_DOF12 + MTP_2

TOE_LONG_MUSCLES = (
    "edl_r",
    "ehl_r",
    "fdl_r",
    "fhl_r",
    "edl_l",
    "ehl_l",
    "fdl_l",
    "fhl_l",
)

UPPER_LUMBAR_3 = ("lumbar_extension", "lumbar_bending", "lumbar_rotation")
UPPER_ARMS_10 = (
    "arm_flex_r",
    "arm_add_r",
    "arm_rot_r",
    "elbow_flex_r",
    "pro_sup_r",
    "arm_flex_l",
    "arm_add_l",
    "arm_rot_l",
    "elbow_flex_l",
    "pro_sup_l",
)
UPPER_13 = UPPER_LUMBAR_3 + UPPER_ARMS_10

NATIVE_UPPER_ACTUATOR_BY_COORD = {
    "lumbar_extension": "lumbar_ext",
    "lumbar_bending": "lumbar_bend",
    "lumbar_rotation": "lumbar_rot",
    "arm_flex_r": "shoulder_flex_r",
    "arm_add_r": "shoulder_add_r",
    "arm_rot_r": "shoulder_rot_r",
    "elbow_flex_r": "elbow_flex_r",
    "pro_sup_r": "pro_sup_r",
    "arm_flex_l": "shoulder_flex_l",
    "arm_add_l": "shoulder_add_l",
    "arm_rot_l": "shoulder_rot_l",
    "elbow_flex_l": "elbow_flex_l",
    "pro_sup_l": "pro_sup_l",
}

EMG_ALL_16_COLS = (
    "soleus_l_activation",
    "gasmed_l_activation",
    "tibant_l_activation",
    "recfem_l_activation",
    "vasmed_l_activation",
    "vaslat_l_activation",
    "semiten_l_activation",
    "bflh_l_activation",
    "glmed1_l_activation",
    "soleus_r_activation",
    "gasmed_r_activation",
    "vasmed_r_activation",
    "vaslat_r_activation",
    "semiten_r_activation",
    "bflh_r_activation",
    "glmed1_r_activation",
)

# Frozen 1-to-1 primary muscle mapping (exact OpenCap header namesake in Rajagopal2023)
EMG_PRIMARY_MAP: dict[str, str] = {col: col[: -len("_activation")] for col in EMG_ALL_16_COLS}

# Frozen anatomical synergist-group mapping (Fmax-weighted activation across co-located Rajagopal2023 compartments)
EMG_SYNERGIST_MAP: dict[str, tuple[str, ...]] = {
    "soleus_l_activation": ("soleus_l",),
    "gasmed_l_activation": ("gasmed_l", "gaslat_l"),
    "tibant_l_activation": ("tibant_l",),
    "recfem_l_activation": ("recfem_l",),
    "vasmed_l_activation": ("vasmed_l", "vasint_l"),
    "vaslat_l_activation": ("vaslat_l", "vasint_l"),
    "semiten_l_activation": ("semiten_l", "semimem_l"),
    "bflh_l_activation": ("bflh_l", "bfsh_l"),
    "glmed1_l_activation": ("glmed1_l", "glmed2_l", "glmed3_l"),
    "soleus_r_activation": ("soleus_r",),
    "gasmed_r_activation": ("gasmed_r", "gaslat_r"),
    "vasmed_r_activation": ("vasmed_r", "vasint_r"),
    "vaslat_r_activation": ("vaslat_r", "vasint_r"),
    "semiten_r_activation": ("semiten_r", "semimem_r"),
    "bflh_r_activation": ("bflh_r", "bfsh_r"),
    "glmed1_r_activation": ("glmed1_r", "glmed2_r", "glmed3_r"),
}

# Strictly symmetric bilateral base names (excludes unilateral tibant_l and recfem_l)
EMG_BILATERAL_7 = ("soleus", "gasmed", "vasmed", "vaslat", "semiten", "bflh", "glmed1")
EMG_EXTENSOR_5 = ("soleus", "gasmed", "vasmed", "vaslat", "glmed1")


def lowpass_sos10(values: np.ndarray, cutoff: float = 10.0, fs: float = 100.0) -> np.ndarray:
    """Exact X4.2 4th-order zero-phase Butterworth lowpass on continuous trajectory."""
    arr = np.asarray(values, dtype=float)
    if len(arr) < 4 or cutoff is None or cutoff <= 0:
        return arr.copy()
    pad = min(15, len(arr) - 1)
    sos = butter(4, cutoff, fs=fs, output="sos")
    return sosfiltfilt(sos, arr, axis=0, padtype="odd", padlen=pad)


def select_50hz_common_grid(
    source_time_100hz: np.ndarray,
    grid_time_250hz: np.ndarray,
    eligible_250hz: np.ndarray,
    tol_s: float = 5e-5,
) -> dict[str, Any]:
    """Select exact 50 Hz common grid by stepping by 2 from the first even 100 Hz tick in [t_elig_min, t_elig_max]."""
    tn = np.asarray(source_time_100hz, dtype=float)
    t250 = np.asarray(grid_time_250hz, dtype=float)
    elig250 = np.asarray(eligible_250hz, dtype=bool)
    elig_idx = np.flatnonzero(elig250)
    if len(elig_idx) == 0:
        raise ValueError("No eligible frames in X4.2 250 Hz mask")

    t_min = float(t250[elig_idx[0]])
    t_max = float(t250[elig_idx[-1]])
    ticks100 = np.rint(tn * 100.0).astype(int)
    cand = [
        i
        for i in range(len(tn))
        if (ticks100[i] % 2 == 0) and (tn[i] >= t_min - tol_s) and (tn[i] <= t_max + tol_s)
    ]
    if not cand:
        raise ValueError("No aligned 50 Hz common grid ticks inside eligible window")

    ik_indices = np.arange(cand[0], cand[-1] + 1, 2, dtype=int)
    t50 = tn[ik_indices]
    idx250 = np.rint((t50 - t250[0]) * 250.0).astype(int)
    if np.any(idx250 < 0) or np.any(idx250 >= len(t250)):
        raise ValueError("Matched 250 Hz indices out of bounds")
    align_err = np.abs(t50 - t250[idx250])
    max_err = float(np.max(align_err))
    if max_err > tol_s:
        raise ValueError(f"50 Hz to 250 Hz clock alignment error {max_err:.3e}s exceeds tolerance {tol_s:.3e}s")

    elig50 = elig250[idx250]
    return {
        "ik_indices": ik_indices,
        "t_initial": float(t50[0]),
        "t_final": float(t50[-1]),
        "t50": t50,
        "idx250": idx250,
        "elig50": elig50,
        "n_run_50hz": int(len(t50)),
        "n_elig_50hz": int(elig50.sum()),
        "max_align_err_s": max_err,
        "odd_source_start": bool(ticks100[0] % 2 != 0),
    }


def boundary_hold_fill_250hz(w_250: np.ndarray, eligible_250: np.ndarray) -> np.ndarray:
    """Fill non-eligible/NaN 250 Hz wrench samples via nearest valid eligible sample hold (zero NaNs)."""
    w = np.asarray(w_250, dtype=float).copy()
    elig = np.asarray(eligible_250, dtype=bool) & np.isfinite(w).all(axis=(1, 2))
    valid_idx = np.flatnonzero(elig)
    if len(valid_idx) == 0:
        raise ValueError("No finite eligible wrench samples to hold-fill")
    all_idx = np.arange(len(w))
    # Nearest index in valid_idx for every row
    pos = np.searchsorted(valid_idx, all_idx)
    pos_hi = np.clip(pos, 0, len(valid_idx) - 1)
    pos_lo = np.clip(pos - 1, 0, len(valid_idx) - 1)
    dist_hi = np.abs(valid_idx[pos_hi] - all_idx)
    dist_lo = np.abs(valid_idx[pos_lo] - all_idx)
    nearest = np.where(dist_lo <= dist_hi, valid_idx[pos_lo], valid_idx[pos_hi])
    invalid = ~elig
    w[invalid] = w[nearest[invalid]]
    if not np.isfinite(w).all():
        raise AssertionError("Hold-filled wrench still contains non-finite values")
    return w


def parse_so_failed_times(log_text: str) -> np.ndarray:
    """Extract unique timestamps where OpenSim StaticOptimization reported convergence failure."""
    matches = re.findall(
        r"could not find a solution at time\s*=\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
        log_text,
    )
    if not matches:
        return np.empty(0, dtype=float)
    return np.unique(np.asarray([float(x) for x in matches], dtype=float))


def match_failed_samples(
    t50: np.ndarray,
    elig50: np.ndarray,
    failed_times: np.ndarray,
    tol_s: float = 1e-4,
) -> dict[str, Any]:
    """Map native log failure timestamps onto 50 Hz output grid and eligible mask."""
    t = np.asarray(t50, dtype=float)
    elig = np.asarray(elig50, dtype=bool)
    ft = np.asarray(failed_times, dtype=float)
    failed_mask = np.zeros(len(t), dtype=bool)
    unmatched = 0
    for fval in ft:
        diffs = np.abs(t - fval)
        j = int(np.argmin(diffs)) if len(diffs) else -1
        if j >= 0 and diffs[j] <= tol_s:
            failed_mask[j] = True
        else:
            unmatched += 1
    n_run = int(len(t))
    n_elig = int(elig.sum())
    n_fail_run = int(failed_mask.sum())
    n_fail_elig = int((failed_mask & elig).sum())
    return {
        "failed_mask_50": failed_mask,
        "n_run_50hz": n_run,
        "n_elig_50hz": n_elig,
        "n_failed_log_raw": int(len(ft)),
        "n_failed_unmatched": unmatched,
        "n_failed_run": n_fail_run,
        "n_failed_eligible": n_fail_elig,
        "SO_failure_fraction": float(n_fail_elig / max(1, n_elig)),
        "SO_failure_fraction_all_run": float(n_fail_run / max(1, n_run)),
    }


def _rms(arr: np.ndarray) -> float:
    v = np.asarray(arr, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(v**2)))


def compute_consistency_metrics(
    force_labels: Sequence[str],
    so_forces_50: np.ndarray,
    act_labels: Sequence[str],
    so_acts_50: np.ndarray,
    id_labels: Sequence[str],
    id_gen_50: np.ndarray,
    muscle_names: Sequence[str],
    elig50: np.ndarray,
    failed_mask_50: np.ndarray,
    mass_kg: float,
    height_m: float,
    locked_coords: Sequence[str] = (),
) -> dict[str, Any]:
    """Compute Metric Group A: reserves (10/12/14/mtp), reserve_to_ID_ratio, pelvis residuals, UB decoupling, saturation."""
    elig = np.asarray(elig50, dtype=bool)
    conv_elig = elig & (~np.asarray(failed_mask_50, dtype=bool))
    bw = float(mass_kg) * G_ACC
    bwh = bw * float(height_m)
    locked_set = set(locked_coords)

    f_idx = {name: i for i, name in enumerate(force_labels)}
    a_idx = {name: i for i, name in enumerate(act_labels)}
    id_idx = {name: i for i, name in enumerate(id_labels)}

    def tier_reserve_vs_id(coords: Sequence[str]) -> dict[str, float | int | None]:
        active = [c for c in coords if c not in locked_set and f"reserve_{c}" in f_idx and f"{c}_moment" in id_idx]
        if not active or not np.any(elig):
            return {
                "n_dofs": len(active),
                "reserve_rms_nm": None,
                "reserve_peak_nm": None,
                "id_rms_nm": None,
                "reserve_to_ID_ratio": None,
                "converged_only_reserve_rms_nm": None,
                "converged_only_reserve_to_ID_ratio": None,
            }
        res_mat = so_forces_50[elig][:, [f_idx[f"reserve_{c}"] for c in active]]
        id_mat = id_gen_50[elig][:, [id_idx[f"{c}_moment"] for c in active]]
        res_rms = _rms(res_mat)
        id_rms = _rms(id_mat)
        res_pk = float(np.nanmax(np.abs(res_mat))) if res_mat.size else float("nan")
        ratio = float(res_rms / id_rms) if id_rms > 1e-12 else None

        if np.any(conv_elig):
            res_c = so_forces_50[conv_elig][:, [f_idx[f"reserve_{c}"] for c in active]]
            id_c = id_gen_50[conv_elig][:, [id_idx[f"{c}_moment"] for c in active]]
            rc_rms = _rms(res_c)
            ic_rms = _rms(id_c)
            rc_ratio = float(rc_rms / ic_rms) if ic_rms > 1e-12 else None
        else:
            rc_rms = None
            rc_ratio = None

        return {
            "n_dofs": len(active),
            "reserve_rms_nm": res_rms,
            "reserve_peak_nm": res_pk,
            "id_rms_nm": id_rms,
            "reserve_to_ID_ratio": ratio,
            "converged_only_reserve_rms_nm": rc_rms,
            "converged_only_reserve_to_ID_ratio": rc_ratio,
        }

    # Pelvis 6-DOF residuals (both from ID generalized and SO pelvis actuators)
    p_fx_so = np.column_stack([so_forces_50[elig, f_idx[f"reserve_{c}"]] for c in PELVIS_TRANS_3])
    p_mx_so = np.column_stack([so_forces_50[elig, f_idx[f"reserve_{c}"]] for c in PELVIS_ROT_3])
    p_fx_id = np.column_stack([id_gen_50[elig, id_idx[f"{c}_force"]] for c in PELVIS_TRANS_3])
    p_mx_id = np.column_stack([id_gen_50[elig, id_idx[f"{c}_moment"]] for c in PELVIS_ROT_3])

    p_fnorm_so_bw = np.linalg.norm(p_fx_so, axis=1) / bw
    p_mnorm_so_nm = np.linalg.norm(p_mx_so, axis=1)
    p_fnorm_id_bw = np.linalg.norm(p_fx_id, axis=1) / bw
    p_mnorm_id_nm = np.linalg.norm(p_mx_id, axis=1)

    # Upper-body 13-DOF actuator audit (separate from lower-limb reserves!)
    ub_coords = [c for c in UPPER_13 if NATIVE_UPPER_ACTUATOR_BY_COORD[c] in f_idx and f"{c}_moment" in id_idx]
    ub_so = so_forces_50[elig][:, [f_idx[NATIVE_UPPER_ACTUATOR_BY_COORD[c]] for c in ub_coords]]
    ub_id = id_gen_50[elig][:, [id_idx[f"{c}_moment"] for c in ub_coords]]
    if np.any(conv_elig):
        ub_so_c = so_forces_50[conv_elig][:, [f_idx[NATIVE_UPPER_ACTUATOR_BY_COORD[c]] for c in ub_coords]]
        ub_id_c = id_gen_50[conv_elig][:, [id_idx[f"{c}_moment"] for c in ub_coords]]
        ub_max_diff_conv = float(np.nanmax(np.abs(ub_so_c - ub_id_c)))
    else:
        ub_max_diff_conv = None

    # 80 lower-limb muscle activations & forces
    m_act_cols = [a_idx[m] for m in muscle_names]
    m_frc_cols = [f_idx[m] for m in muscle_names]
    a_mat = so_acts_50[elig][:, m_act_cols]
    f_mat = so_forces_50[elig][:, m_frc_cols]

    any_sat_099 = float(np.mean(np.any(a_mat >= 0.99, axis=1))) if len(a_mat) else float("nan")
    entry_sat_099 = float(np.mean(a_mat >= 0.99)) if a_mat.size else float("nan")

    # Key muscles & long toe muscles diagnostics
    key_muscle_peaks_bw = {}
    for km in ("vaslat_r", "vaslat_l", "soleus_r", "soleus_l", "gasmed_r", "gasmed_l", "recfem_r", "recfem_l", "glmax2_r", "glmax2_l"):
        if km in f_idx and len(f_mat):
            key_muscle_peaks_bw[km] = float(np.nanmax(so_forces_50[elig, f_idx[km]]) / bw)

    toe_act_cols = [a_idx[m] for m in TOE_LONG_MUSCLES if m in a_idx]
    toe_act_mat = so_acts_50[elig][:, toe_act_cols] if toe_act_cols else np.empty((0, 0))

    return {
        "lower_dof10": tier_reserve_vs_id(LOWER_DOF10),
        "lower_dof12": tier_reserve_vs_id(LOWER_DOF12),
        "lower_dof14": tier_reserve_vs_id(LOWER_DOF14),
        "joint_breakdown": {
            "hip_6": tier_reserve_vs_id([c for c in LOWER_DOF10 if c.startswith("hip_")]),
            "knee_2": tier_reserve_vs_id([c for c in LOWER_DOF10 if c.startswith("knee_")]),
            "ankle_2": tier_reserve_vs_id([c for c in LOWER_DOF10 if c.startswith("ankle_")]),
            "subtalar_2": tier_reserve_vs_id(SUBTALAR_2),
            "mtp_2": tier_reserve_vs_id(MTP_2),
        },
        "pelvis_residual": {
            "so_force_rms_bw": _rms(p_fnorm_so_bw),
            "so_force_p95_bw": float(np.nanpercentile(p_fnorm_so_bw, 95)) if len(p_fnorm_so_bw) else None,
            "so_moment_rms_bwh": float(_rms(p_mnorm_so_nm) / bwh) if bwh > 0 else None,
            "so_moment_rms_nm": _rms(p_mnorm_so_nm),
            "so_moment_peak_nm": float(np.nanmax(p_mnorm_so_nm)) if len(p_mnorm_so_nm) else None,
            "id_force_rms_bw": _rms(p_fnorm_id_bw),
            "id_moment_rms_bwh": float(_rms(p_mnorm_id_nm) / bwh) if bwh > 0 else None,
            "id_moment_rms_nm": _rms(p_mnorm_id_nm),
        },
        "upper_body_13dof_audit": {
            "n_dofs": len(ub_coords),
            "id_rms_nm": _rms(ub_id),
            "so_actuator_rms_nm": _rms(ub_so),
            "so_actuator_peak_nm": float(np.nanmax(np.abs(ub_so))) if ub_so.size else None,
            "max_abs_decoupling_diff_converged_nm": ub_max_diff_conv,
        },
        "muscle_saturation_and_effort": {
            "n_muscles": len(muscle_names),
            "any_muscle_sat_099_frame_fraction": any_sat_099,
            "pooled_muscle_sat_099_entry_fraction": entry_sat_099,
            "muscle_activation_mean": float(np.nanmean(a_mat)) if a_mat.size else None,
            "muscle_activation_peak": float(np.nanmax(a_mat)) if a_mat.size else None,
            "muscle_effort_sum_a2_mean": float(np.nanmean(np.sum(a_mat**2, axis=1))) if len(a_mat) else None,
            "toe_long_muscles_act_rms": _rms(toe_act_mat) if toe_act_mat.size else None,
            "toe_long_muscles_act_peak": float(np.nanmax(toe_act_mat)) if toe_act_mat.size else None,
            "key_muscle_peak_force_bw": key_muscle_peaks_bw,
        },
    }


def extract_jrf_series_bw(
    jrf_labels: Sequence[str],
    jrf_values_50: np.ndarray,
    bw: float,
    joints: Sequence[str] = ("walker_knee_l", "walker_knee_r", "hip_l", "hip_r", "back"),
) -> dict[str, np.ndarray]:
    """Extract 3D resultant JRF norm in BW for each requested joint."""
    out: dict[str, np.ndarray] = {}
    for jname in joints:
        pat = re.compile(rf"^{re.escape(jname)}_on_\S+_in_\S+_f([xyz])$")
        axis_cols: dict[str, int] = {}
        for idx, col in enumerate(jrf_labels):
            m = pat.match(col)
            if m:
                axis_cols[m.group(1)] = idx
        if set(axis_cols.keys()) != {"x", "y", "z"}:
            raise ValueError(f"Could not uniquely locate fx/fy/fz in JointReaction for {jname}; found {axis_cols}")
        fvec = jrf_values_50[:, [axis_cols["x"], axis_cols["y"], axis_cols["z"]]]
        out[jname] = np.linalg.norm(fvec, axis=1) / float(bw)
        out[f"{jname}_compression"] = -fvec[:, 1] / float(bw)
    return out


def compare_jrf_pair(
    pred_bw: np.ndarray,
    gold_bw: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float | int | None]:
    """Compute JRF waveform RMSE (BW), peak bias/error (BW), and Pearson r over masked finite samples."""
    p = np.asarray(pred_bw, dtype=float)
    g = np.asarray(gold_bw, dtype=float)
    m = np.asarray(mask, dtype=bool) & np.isfinite(p) & np.isfinite(g)
    n = int(m.sum())
    if n == 0:
        return {
            "n": 0,
            "rmse_bw": None,
            "peak_pred_bw": None,
            "peak_gold_bw": None,
            "signed_peak_diff_bw": None,
            "abs_peak_error_bw": None,
            "pearson_r": None,
        }
    pm, gm = p[m], g[m]
    pk_p = float(np.max(pm))
    pk_g = float(np.max(gm))
    r_val = float(pearsonr(pm, gm)[0]) if (n >= 3 and np.std(pm) > 1e-12 and np.std(gm) > 1e-12) else None
    return {
        "n": n,
        "rmse_bw": float(np.sqrt(np.mean((pm - gm) ** 2))),
        "peak_pred_bw": pk_p,
        "peak_gold_bw": pk_g,
        "signed_peak_diff_bw": float(pk_p - pk_g),
        "abs_peak_error_bw": float(abs(pk_p - pk_g)),
        "pearson_r": r_val,
    }


def align_emg_to_50hz(
    emg_time_100: np.ndarray,
    emg_values_100: np.ndarray,
    t50: np.ndarray,
    emd_ms: float = 0.0,
    tol_s: float = 2e-4,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Align 100 Hz sEMG to 50 Hz mechanical SO grid under physiological EMD.

    Physiological convention: surface EMG (electrical excitation) precedes mechanical force/SO by `emd_ms >= 0`.
    Therefore mechanical sample `a_SO(t_k)` pairs with `sEMG(t_k - emd_ms / 1000.0)`.
    """
    te = np.asarray(emg_time_100, dtype=float)
    ve = np.asarray(emg_values_100, dtype=float)
    target = np.asarray(t50, dtype=float) - float(emd_ms) * 1e-3
    aligned = np.full((len(target), ve.shape[1]), np.nan, dtype=float)
    valid = np.zeros(len(target), dtype=bool)
    max_err = 0.0

    idx = np.searchsorted(te, target)
    for k, t_req in enumerate(target):
        candidates = []
        if idx[k] < len(te):
            candidates.append(idx[k])
        if idx[k] > 0:
            candidates.append(idx[k] - 1)
        if not candidates:
            continue
        best = min(candidates, key=lambda j: abs(te[j] - t_req))
        err = abs(float(te[best] - t_req))
        if err <= tol_s and np.isfinite(ve[best]).all():
            aligned[k] = ve[best]
            valid[k] = True
            max_err = max(max_err, err)
    return aligned, valid, max_err


def map_so_activations_to_emg_channels(
    act_labels: Sequence[str],
    so_acts_50: np.ndarray,
    muscle_fmax: dict[str, float],
    mapping_mode: str = "primary",
) -> dict[str, np.ndarray]:
    """Extract 16 EMG-matched SO activation time series using 'primary' (1-to-1) or 'synergist' (Fmax-weighted)."""
    a_idx = {name: i for i, name in enumerate(act_labels)}
    out: dict[str, np.ndarray] = {}
    if mapping_mode == "primary":
        for col, mname in EMG_PRIMARY_MAP.items():
            out[col] = so_acts_50[:, a_idx[mname]].copy()
    elif mapping_mode == "synergist":
        for col, group in EMG_SYNERGIST_MAP.items():
            weights = np.asarray([float(muscle_fmax[m]) for m in group], dtype=float)
            mats = np.column_stack([so_acts_50[:, a_idx[m]] for m in group])
            out[col] = (mats @ weights) / float(np.sum(weights))
    else:
        raise ValueError(f"Unknown mapping_mode: {mapping_mode}")
    return out


def compute_emg_channel_pair_stats(
    so_series: np.ndarray,
    emg_series: np.ndarray,
    mask: np.ndarray,
    subj_emg_p95: float,
    subj_so_p95: float | None = None,
) -> dict[str, float | int | None]:
    """Compute Pearson r, raw RMSE, subject-P95 NRMSE, and P95-normalized waveform shape NRMSE."""
    a = np.asarray(so_series, dtype=float)
    e = np.asarray(emg_series, dtype=float)
    m = np.asarray(mask, dtype=bool) & np.isfinite(a) & np.isfinite(e)
    n = int(m.sum())
    if n < 3:
        return {"n": n, "pearson_r": None, "rmse_raw": None, "nrmse_emg_p95": None, "shape_nrmse_p95": None}
    am, em = a[m], e[m]
    r_val = float(pearsonr(am, em)[0]) if (np.std(am) > 1e-12 and np.std(em) > 1e-12) else None
    rmse_raw = float(np.sqrt(np.mean((am - em) ** 2)))
    nrmse_p95 = float(rmse_raw / subj_emg_p95) if subj_emg_p95 > 1e-6 else None
    if subj_so_p95 is not None and subj_so_p95 > 1e-6 and subj_emg_p95 > 1e-6:
        an = am / subj_so_p95
        en = em / subj_emg_p95
        shape_nrmse = float(np.sqrt(np.mean((an - en) ** 2)))
    else:
        shape_nrmse = None
    return {
        "n": n,
        "pearson_r": r_val,
        "rmse_raw": rmse_raw,
        "nrmse_emg_p95": nrmse_p95,
        "shape_nrmse_p95": shape_nrmse,
    }


def evaluate_m1_valid_gate(
    so_failure_fraction: float | None,
    dof10_reserve_to_id_ratio: float | None,
    max_failure_fraction: float = 0.05,
    max_dof10_reserve_to_id_ratio: float = 0.05,
) -> dict[str, Any]:
    """Evaluate frozen M1-Valid trial gate (`SO_failure_fraction <= 0.05` AND `DOF10 reserve_to_ID_ratio <= 0.05`)."""
    fail_ok = (
        so_failure_fraction is not None
        and np.isfinite(so_failure_fraction)
        and float(so_failure_fraction) <= float(max_failure_fraction)
    )
    ratio_ok = (
        dof10_reserve_to_id_ratio is not None
        and np.isfinite(dof10_reserve_to_id_ratio)
        and float(dof10_reserve_to_id_ratio) <= float(max_dof10_reserve_to_id_ratio)
    )
    reasons: list[str] = []
    if not fail_ok:
        reasons.append("SO_failure_fraction_exceeded")
    if not ratio_ok:
        reasons.append("DOF10_reserve_to_ID_ratio_exceeded")
    return {
        "m1_gate_passed": bool(fail_ok and ratio_ok),
        "fail_ok": bool(fail_ok),
        "ratio_ok": bool(ratio_ok),
        "reasons": reasons,
    }


def compute_bilateral_7ch_left_share(
    channel_dict: dict[str, np.ndarray],
    mask: np.ndarray,
    channel_bases: Sequence[str] = EMG_BILATERAL_7,
    channel_scales: dict[str, float] | None = None,
) -> dict[str, float | int | None]:
    """Compute bilateral left-leg share L / (L + R) strictly over symmetric channel pairs (default: exact 7 shared channels).

    Never includes unilateral tibant_l or recfem_l!
    """
    m = np.asarray(mask, dtype=bool)
    n = int(m.sum())
    if n == 0:
        return {"n": 0, "left_mean": None, "right_mean": None, "left_share": None}

    left_terms = []
    right_terms = []
    for base in channel_bases:
        if base in ("tibant", "recfem"):
            raise ValueError(f"Unilateral channel {base} forbidden in bilateral symmetry calculation")
        kl = f"{base}_l_activation"
        kr = f"{base}_r_activation"
        vl = np.asarray(channel_dict[kl], dtype=float)[m]
        vr = np.asarray(channel_dict[kr], dtype=float)[m]
        if channel_scales is not None:
            sl = max(float(channel_scales.get(kl, 1.0)), 1e-6)
            sr = max(float(channel_scales.get(kr, 1.0)), 1e-6)
            vl = vl / sl
            vr = vr / sr
        left_terms.append(np.nanmean(vl))
        right_terms.append(np.nanmean(vr))

    l_sum = float(np.sum(left_terms))
    r_sum = float(np.sum(right_terms))
    denom = l_sum + r_sum
    return {
        "n": n,
        "left_mean_sum": l_sum,
        "right_mean_sum": r_sum,
        "left_share": float(l_sum / denom) if denom > 1e-12 else None,
    }
