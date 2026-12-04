"""Pure statistical & residual-calibration library for X-layer joint noise-floor analysis.

Contains zero disk I/O so every statistical primitive (residual calculation, edge-trimming,
dynamic-regime binning, correlation, cluster bootstrap CIs, out-of-sample coverage,
minimum detectable defect MDD, and 8-baseline indistinguishability band Delta_min)
is deterministic and directly unit-testable.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
from scipy import stats

G_ACC = 9.80665

# Sealed & forbidden path fragments (absolute zero-read boundary)
SEALED_FRAGMENTS = (
    "grouvel",
    "laas",
    "benchmark_heldout",
    "heldout_benchmark",
    "20261117_benchmark_heldout",
)
FORBIDDEN_MAIN_ROOT = Path("/home/heinrich/MorionGen")
WORKTREE_ROOT = Path("/home/heinrich/MorionGen-k2-handoff")


def is_sealed_path(path: os.PathLike | str) -> bool:
    """Return True if path touches still-sealed datasets or the untouched main workspace."""
    raw = os.fsdecode(path)
    low = raw.lower()
    if any(frag in low for frag in SEALED_FRAGMENTS):
        return True
    try:
        p = Path(os.path.abspath(raw))
    except Exception:
        return True
    # Allow MorionGen-k2-handoff and external disk /media/.../MorionGen/outputs,
    # but strictly block /home/heinrich/MorionGen (main workspace with WIP).
    if p == FORBIDDEN_MAIN_ROOT or FORBIDDEN_MAIN_ROOT in p.parents:
        return True
    return False


def compute_residuals(
    required: np.ndarray,
    predicted: np.ndarray,
    com: np.ndarray,
    mass: float,
    height: float,
) -> dict[str, np.ndarray]:
    """Exact X-Tip v2 / X4.1 normalized balance residuals (BW, BWh, 6D combined)."""
    req = np.asarray(required, dtype=float)
    pred = np.asarray(predicted, dtype=float)
    c = np.asarray(com, dtype=float)
    bw = float(mass) * G_ACC
    bwh = bw * float(height)
    diff = req - np.sum(pred, axis=1)
    f = diff[:, :3] / bw
    m_com = (diff[:, 3:] - np.cross(c, diff[:, :3])) / bwh
    m_world = diff[:, 3:] / bwh
    force = np.linalg.norm(f, axis=1)
    moment_com = np.linalg.norm(m_com, axis=1)
    moment_world = np.linalg.norm(m_world, axis=1)
    return {
        "force": force,
        "moment_com": moment_com,
        "moment_world": moment_world,
        "joint6": np.sqrt(force**2 + moment_com**2),
    }


def trim_interior_mask(
    time: np.ndarray,
    eligible: np.ndarray,
    filter_edge: np.ndarray | None = None,
    trim_s: float = 0.0,
) -> np.ndarray:
    """Build valid interior frame mask by excluding filter_edge and/or fixed time margins."""
    t = np.asarray(time, dtype=float)
    mask = np.asarray(eligible, dtype=bool).copy()
    if filter_edge is not None:
        mask &= ~np.asarray(filter_edge, dtype=bool)
    if trim_s > 0.0 and len(t) > 0:
        t0, t1 = float(t[0]), float(t[-1])
        mask &= (t >= t0 + trim_s - 1e-12) & (t <= t1 - trim_s + 1e-12)
    return mask


def window_rms(values: np.ndarray, mask: np.ndarray) -> float:
    """RMS over masked finite samples; returns nan if empty."""
    v = np.asarray(values, dtype=float)
    m = np.asarray(mask, dtype=bool) & np.isfinite(v)
    if not np.any(m):
        return float("nan")
    return float(np.sqrt(np.mean(v[m] ** 2)))


def window_quantile(values: np.ndarray, mask: np.ndarray, q: float) -> float:
    v = np.asarray(values, dtype=float)
    m = np.asarray(mask, dtype=bool) & np.isfinite(v)
    if not np.any(m):
        return float("nan")
    return float(np.quantile(v[m], q))


def kinetic_regime_bin(peak_req_force_bw: float) -> str:
    """Continuous kinetic-demand regime binning based on 10 Hz peak required force (BW)."""
    if not np.isfinite(peak_req_force_bw):
        return "unknown"
    if peak_req_force_bw < 1.15:
        return "low_demand (<1.15 BW)"
    if peak_req_force_bw < 1.50:
        return "moderate_demand (1.15-1.50 BW)"
    return "high_demand (>=1.50 BW)"


def closure_quality_bin(native_lp10_rms_bw: float) -> str:
    """Stratify trials by native 10 Hz force-plate closure quality (BW)."""
    if not np.isfinite(native_lp10_rms_bw):
        return "unknown"
    if native_lp10_rms_bw < 0.05:
        return "clean (<0.05 BW)"
    if native_lp10_rms_bw < 0.10:
        return "moderate (0.05-0.10 BW)"
    return "degraded (>=0.10 BW)"


def spearman_pearson(x: Sequence[float], y: Sequence[float]) -> dict[str, float | int | None]:
    """Compute Spearman rho and Pearson r over jointly finite pairs."""
    ax = np.asarray(x, dtype=float)
    ay = np.asarray(y, dtype=float)
    m = np.isfinite(ax) & np.isfinite(ay)
    n = int(m.sum())
    if n < 3 or np.std(ax[m]) == 0.0 or np.std(ay[m]) == 0.0:
        return {"n": n, "spearman_rho": None, "spearman_p": None, "pearson_r": None, "pearson_p": None}
    rho, sp_p = stats.spearmanr(ax[m], ay[m])
    r, pr_p = stats.pearsonr(ax[m], ay[m])
    return {
        "n": n,
        "spearman_rho": float(rho),
        "spearman_p": float(sp_p),
        "pearson_r": float(r),
        "pearson_p": float(pr_p),
    }


def cluster_bootstrap_ci(
    values: Sequence[float],
    clusters: Sequence[str],
    stat_fn: Callable[[np.ndarray], float],
    n_boot: int = 2000,
    seed: int = 20261201,
    alpha: float = 0.05,
) -> dict[str, float | int | None]:
    """Deterministic cluster bootstrap CI resampling whole clusters with replacement."""
    v = np.asarray(values, dtype=float)
    c = np.asarray(clusters, dtype=object)
    m = np.isfinite(v)
    v, c = v[m], c[m]
    n = int(len(v))
    if n == 0:
        return {"estimate": None, "ci_low": None, "ci_high": None, "n": 0, "n_clusters": 0}
    uniq = sorted(set(c.tolist()))
    k = len(uniq)
    est = float(stat_fn(v))
    if k < 2:
        return {"estimate": est, "ci_low": est, "ci_high": est, "n": n, "n_clusters": k}
    groups = [v[c == u] for u in uniq]
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, k, size=k)
        sample = np.concatenate([groups[i] for i in idx])
        boots[b] = float(stat_fn(sample))
    lo = float(np.quantile(boots, alpha / 2.0))
    hi = float(np.quantile(boots, 1.0 - alpha / 2.0))
    return {"estimate": est, "ci_low": lo, "ci_high": hi, "n": n, "n_clusters": k}


def empirical_null_distribution(
    values: Sequence[float],
    clusters: Sequence[str],
    n_boot: int = 2000,
    seed: int = 20261201,
) -> dict[str, object]:
    """Empirical quantiles + cluster-bootstrap 95% CIs for clean null residual distribution."""
    v = np.asarray(values, dtype=float)
    c = np.asarray(clusters, dtype=object)
    m = np.isfinite(v)
    v, c = v[m], c[m]
    n = int(len(v))
    if n == 0:
        return {"n": 0, "n_clusters": 0}
    q50 = cluster_bootstrap_ci(v, c, lambda a: float(np.quantile(a, 0.50)), n_boot=n_boot, seed=seed)
    q95 = cluster_bootstrap_ci(v, c, lambda a: float(np.quantile(a, 0.95)), n_boot=n_boot, seed=seed + 1)
    q99 = cluster_bootstrap_ci(v, c, lambda a: float(np.quantile(a, 0.99)), n_boot=n_boot, seed=seed + 2)
    q25 = float(np.quantile(v, 0.25))
    q75 = float(np.quantile(v, 0.75))
    return {
        "n": n,
        "n_clusters": q50["n_clusters"],
        "mean": float(np.mean(v)),
        "sd": float(np.std(v, ddof=1)) if n > 1 else 0.0,
        "p50": float(np.quantile(v, 0.50)),
        "p90": float(np.quantile(v, 0.90)),
        "p95": float(np.quantile(v, 0.95)),
        "p99": float(np.quantile(v, 0.99)),
        "max": float(np.max(v)),
        "iqr": float(q75 - q25),
        "p50_ci95": [q50["ci_low"], q50["ci_high"]],
        "p95_ci95": [q95["ci_low"], q95["ci_high"]],
        "p99_ci95": [q99["ci_low"], q99["ci_high"]],
    }


def roc_and_power(
    clean_vals: Sequence[float],
    defect_vals: Sequence[float],
    defect_clusters: Sequence[str] | None = None,
    threshold_override: float | None = None,
    fpr_target: float = 0.05,
    n_boot: int = 2000,
    seed: int = 20261201,
) -> dict[str, object]:
    """Compute exact Mann-Whitney AUROC, SNR vs Dev P95, and TPR@fixed-FPR with cluster bootstrap CI."""
    cv = np.asarray(clean_vals, dtype=float)
    dv = np.asarray(defect_vals, dtype=float)
    cv = cv[np.isfinite(cv)]
    m_d = np.isfinite(dv)
    dv = dv[m_d]
    if len(cv) == 0 or len(dv) == 0:
        return {"n_clean": int(len(cv)), "n_defect": int(len(dv)), "auroc": None}
    # Exact tie-aware AUROC
    cmp = (dv[:, None] > cv[None, :]).astype(float) + 0.5 * (dv[:, None] == cv[None, :]).astype(float)
    auroc = float(np.mean(cmp))
    p95 = float(np.quantile(cv, 1.0 - fpr_target))
    thresh = p95 if threshold_override is None else float(threshold_override)
    fpr = float(np.mean(cv > thresh))
    hits = (dv > thresh).astype(float)
    tpr = float(np.mean(hits))
    if defect_clusters is None:
        dc = [f"d{i}" for i in range(len(dv))]
    else:
        dc = np.asarray(defect_clusters, dtype=object)[m_d].tolist()
    tpr_ci = cluster_bootstrap_ci(hits, dc, lambda a: float(np.mean(a)), n_boot=n_boot, seed=seed)
    clean_mean = float(np.mean(cv))
    defect_mean = float(np.mean(dv))
    snr_p95 = float(defect_mean / p95) if p95 > 1e-12 else None
    ratio_mean = float(defect_mean / clean_mean) if clean_mean > 1e-12 else None
    return {
        "n_clean": int(len(cv)),
        "n_defect": int(len(dv)),
        "clean_mean": clean_mean,
        "clean_p95": p95,
        "defect_mean": defect_mean,
        "defect_p50": float(np.median(dv)),
        "ratio_mean": ratio_mean,
        "snr_vs_p95": snr_p95,
        "auroc": auroc,
        "threshold": thresh,
        "fpr": fpr,
        "tpr": tpr,
        "fnr": float(1.0 - tpr),
        "tpr_ci95": [tpr_ci["ci_low"], tpr_ci["ci_high"]],
        "n_defect_clusters": tpr_ci["n_clusters"],
    }


def estimate_mdd(
    amplitudes: Sequence[float],
    tprs: Sequence[float],
    target_power: float = 0.80,
) -> dict[str, object]:
    """Estimate Minimum Detectable Defect amplitude achieving target_power via linear interpolation."""
    pairs = sorted(
        [(float(a), float(t)) for a, t in zip(amplitudes, tprs) if a is not None and t is not None and np.isfinite(a) and np.isfinite(t)],
        key=lambda x: x[0],
    )
    if not pairs:
        return {"status": "unavailable", "mdd": None}
    if pairs[0][1] >= target_power:
        return {"status": "below_min_tested", "mdd": pairs[0][0], "bound": f"<= {pairs[0][0]}"}
    for (a0, t0), (a1, t1) in zip(pairs[:-1], pairs[1:]):
        if t0 < target_power <= t1:
            if abs(t1 - t0) < 1e-12:
                val = a1
            else:
                val = a0 + (target_power - t0) / (t1 - t0) * (a1 - a0)
            return {"status": "interpolated", "mdd": float(val), "bracket": [a0, a1]}
    return {"status": "above_max_tested", "mdd": None, "bound": f"> {pairs[-1][0]}"}


def indistinguishability_band(
    clean_p95: float,
    cross_method_sd: float,
    native_floor_p95: float | None = None,
) -> dict[str, float | None]:
    """Derive 95% model-ranking indistinguishability band Delta_min for 8-baseline comparison.

    Components:
      - clean_p95: 95th percentile of clean F_K+J residuals in the target regime & skeleton family
      - cross_method_sd: empirical SD across skeleton conversion methods on identical human windows
      - paired_conversion_band_95: 1.96 * sqrt(2) * cross_method_sd (two-model 95% conversion spread)
      - delta_min_eval: max(clean_p95, paired_conversion_band_95) — minimum residual difference
        between two motion-generation models required to exceed evaluator noise floor.
    """
    paired_conv = float(1.96 * math.sqrt(2.0) * float(cross_method_sd))
    delta_eval = float(max(float(clean_p95), paired_conv))
    joint_with_native = (
        float(math.sqrt(delta_eval**2 + float(native_floor_p95) ** 2))
        if native_floor_p95 is not None and np.isfinite(native_floor_p95)
        else None
    )
    return {
        "clean_p95": float(clean_p95),
        "cross_method_sd": float(cross_method_sd),
        "paired_conversion_band_95": paired_conv,
        "delta_min_eval": delta_eval,
        "native_floor_p95": float(native_floor_p95) if native_floor_p95 is not None else None,
        "delta_min_joint_with_native": joint_with_native,
    }


def orthogonal_two_foot_mse_decomposition(
    req_force: np.ndarray,
    gold_feet_force: np.ndarray,
    pred_feet_force: np.ndarray,
    bw: float,
    mask: np.ndarray,
) -> dict[str, float | int | None]:
    """Exact algebraic two-layer orthogonal MSE decomposition for bilateral GRF prediction.

    Layer 1 (exact parallelogram identity, zero cross-term):
      MSE_total = 0.5 * E[||e_0||^2 + ||e_1||^2]
                = 0.25 * E[||e_0 + e_1||^2]   (net balance MSE)
                + 0.25 * E[||e_0 - e_1||^2]   (left-right load-sharing MSE)

    Layer 2 (exact expansion of net balance MSE using e_0 + e_1 = r_native - r_pred):
      0.25 * E[||e_0 + e_1||^2]
                = 0.25 * E[||r_native||^2]          (dataset native closure noise)
                + 0.25 * E[||r_pred||^2]            (solver balance residual)
                - 0.50 * E[r_native . r_pred]       (explicit net cross-covariance term)

    All 4 components sum identically to MSE_total (shares sum to exact 1.0).
    """
    req = np.asarray(req_force, dtype=float)
    gold = np.asarray(gold_feet_force, dtype=float)
    pred = np.asarray(pred_feet_force, dtype=float)
    m = (
        np.asarray(mask, dtype=bool)
        & np.isfinite(req).all(axis=1)
        & np.isfinite(gold).all(axis=(1, 2))
        & np.isfinite(pred).all(axis=(1, 2))
    )
    n = int(m.sum())
    if n == 0 or bw <= 0.0:
        return {"n_frames": 0}

    e0 = (pred[m, 0, :3] - gold[m, 0, :3]) / bw
    e1 = (pred[m, 1, :3] - gold[m, 1, :3]) / bw
    r_nat = (req[m, :3] - (gold[m, 0, :3] + gold[m, 1, :3])) / bw
    r_pred = (req[m, :3] - (pred[m, 0, :3] + pred[m, 1, :3])) / bw

    e_sum = e0 + e1
    e_diff = e0 - e1

    mse_total = float(0.5 * np.mean(np.sum(e0**2, axis=1) + np.sum(e1**2, axis=1)))
    mse_net = float(0.25 * np.mean(np.sum(e_sum**2, axis=1)))
    mse_load_sharing = float(0.25 * np.mean(np.sum(e_diff**2, axis=1)))

    mse_native = float(0.25 * np.mean(np.sum(r_nat**2, axis=1)))
    mse_solver = float(0.25 * np.mean(np.sum(r_pred**2, axis=1)))
    mse_cross = float(-0.5 * np.mean(np.sum(r_nat * r_pred, axis=1)))

    layer1_err = abs(mse_total - (mse_net + mse_load_sharing))
    layer2_err = abs(mse_net - (mse_native + mse_solver + mse_cross))

    denom = mse_total if mse_total > 1e-18 else None
    return {
        "n_frames": n,
        "rmse_total_bw": float(math.sqrt(max(0.0, mse_total))),
        "rmse_net_half_bw": float(math.sqrt(max(0.0, mse_net))),
        "rmse_load_sharing_half_bw": float(math.sqrt(max(0.0, mse_load_sharing))),
        "rmse_native_full_bw": float(math.sqrt(max(0.0, 4.0 * mse_native))),
        "rmse_solver_full_bw": float(math.sqrt(max(0.0, 4.0 * mse_solver))),
        "mse_total": mse_total,
        "mse_net": mse_net,
        "mse_load_sharing": mse_load_sharing,
        "mse_native_closure": mse_native,
        "mse_solver_balance": mse_solver,
        "mse_net_cross": mse_cross,
        "share_net": (mse_net / denom) if denom else None,
        "share_load_sharing": (mse_load_sharing / denom) if denom else None,
        "share_native_closure": (mse_native / denom) if denom else None,
        "share_solver_balance": (mse_solver / denom) if denom else None,
        "share_net_cross": (mse_cross / denom) if denom else None,
        "identity_error_max": float(max(layer1_err, layer2_err)),
    }


def trial_variance_components(
    values: Sequence[float],
    actors: Sequence[str],
    families: Sequence[str],
) -> dict[str, float | int | None]:
    """Exact nested SS variance decomposition: Between-Actor + Between-Family(within Actor) + Within-Cell."""
    v = np.asarray(values, dtype=float)
    a = np.asarray(actors, dtype=object)
    f = np.asarray(families, dtype=object)
    m = np.isfinite(v)
    v, a, f = v[m], a[m], f[m]
    n = int(len(v))
    if n < 2:
        return {"n": n}
    grand = float(np.mean(v))
    ss_total = float(np.sum((v - grand) ** 2))
    if ss_total <= 1e-18:
        return {"n": n, "ss_total": 0.0}

    # Marginal SS_actor and marginal SS_family
    ss_actor = 0.0
    actor_means: dict[str, float] = {}
    for act in sorted(set(a.tolist())):
        idx = a == act
        mu_a = float(np.mean(v[idx]))
        actor_means[act] = mu_a
        ss_actor += float(idx.sum()) * (mu_a - grand) ** 2

    ss_family_marginal = 0.0
    for fam in sorted(set(f.tolist())):
        idx = f == fam
        mu_f = float(np.mean(v[idx]))
        ss_family_marginal += float(idx.sum()) * (mu_f - grand) ** 2

    # Nested: Actor -> (Actor, Family) -> Within-Cell
    ss_fam_within_actor = 0.0
    ss_within_cell = 0.0
    cells = sorted(set(zip(a.tolist(), f.tolist())))
    for act, fam in cells:
        idx = (a == act) & (f == fam)
        mu_af = float(np.mean(v[idx]))
        ss_fam_within_actor += float(idx.sum()) * (mu_af - actor_means[act]) ** 2
        ss_within_cell += float(np.sum((v[idx] - mu_af) ** 2))

    return {
        "n": n,
        "n_actors": len(actor_means),
        "n_families": len(set(f.tolist())),
        "n_cells": len(cells),
        "ss_total": ss_total,
        "share_between_actor": ss_actor / ss_total,
        "share_family_within_actor": ss_fam_within_actor / ss_total,
        "share_within_cell": ss_within_cell / ss_total,
        "share_family_marginal": ss_family_marginal / ss_total,
        "identity_error": float(abs(ss_total - (ss_actor + ss_fam_within_actor + ss_within_cell))),
    }
