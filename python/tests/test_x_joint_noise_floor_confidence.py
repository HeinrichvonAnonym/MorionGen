"""Unit and artifact-integrity tests for X-layer joint noise-floor & MDD confidence analysis."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO / "python" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import x_joint_noise_floor_lib as lib


def test_compute_residuals_exact_balance_and_com_moment():
    mass, height = 70.0, 1.75
    bw = mass * lib.G_ACC
    bwh = bw * height
    com = np.array([[0.1, 1.0, -0.2], [0.0, 0.9, 0.0]])
    # Frame 0: exact balance -> 0 residual; Frame 1: pure vertical force deficit of 0.1 BW at world origin
    req = np.array([
        [10.0, bw, -5.0, 2.0, -1.0, 3.0],
        [0.0, 1.1 * bw, 0.0, 0.0, 0.0, 0.0],
    ])
    pred = np.array([
        [[4.0, 0.4 * bw, -2.0, 1.0, -0.5, 1.0], [6.0, 0.6 * bw, -3.0, 1.0, -0.5, 2.0]],
        [[0.0, 0.5 * bw, 0.0, 0.0, 0.0, 0.0], [0.0, 0.5 * bw, 0.0, 0.0, 0.0, 0.0]],
    ])
    res = lib.compute_residuals(req, pred, com, mass, height)
    assert res["force"][0] == pytest.approx(0.0, abs=1e-14)
    assert res["moment_com"][0] == pytest.approx(0.0, abs=1e-14)
    assert res["joint6"][0] == pytest.approx(0.0, abs=1e-14)
    assert res["force"][1] == pytest.approx(0.1, abs=1e-12)
    assert res["moment_com"][1] == pytest.approx(0.0, abs=1e-12)
    assert res["joint6"][1] == pytest.approx(0.1, abs=1e-12)

    # Offset COM horizontally by 0.25 m -> vertical 0.1 BW deficit creates 0.1 * 0.25 / height BWh moment
    com_off = np.array([[0.25, 1.0, 0.0]])
    res2 = lib.compute_residuals(req[1:2], pred[1:2], com_off, mass, height)
    expected_m = 0.1 * 0.25 / height
    assert res2["moment_com"][0] == pytest.approx(expected_m, abs=1e-12)
    assert res2["joint6"][0] == pytest.approx(math.hypot(0.1, expected_m), abs=1e-12)


def test_trim_interior_mask_removes_boundary_spikes():
    t = np.linspace(0.0, 1.0, 101)  # 100 Hz
    elig = np.ones(101, dtype=bool)
    f_edge = np.zeros(101, dtype=bool)
    f_edge[:3] = True
    f_edge[-3:] = True
    vals = np.full(101, 0.01)
    vals[0] = 2.0
    vals[-1] = 2.0
    vals[5] = 1.5

    m_fedge = lib.trim_interior_mask(t, elig, filter_edge=f_edge, trim_s=0.0)
    assert int(m_fedge.sum()) == 95
    assert not m_fedge[0] and not m_fedge[-1]

    m_trim10 = lib.trim_interior_mask(t, elig, filter_edge=f_edge, trim_s=0.10)
    assert int(m_trim10.sum()) == 81  # t in [0.10, 0.90] inclusive
    assert lib.window_rms(vals, elig) > 0.25
    assert lib.window_rms(vals, m_trim10) == pytest.approx(0.01, abs=1e-12)


def test_regime_and_closure_binning():
    assert lib.kinetic_regime_bin(1.02) == "low_demand (<1.15 BW)"
    assert lib.kinetic_regime_bin(1.30) == "moderate_demand (1.15-1.50 BW)"
    assert lib.kinetic_regime_bin(2.10) == "high_demand (>=1.50 BW)"
    assert lib.kinetic_regime_bin(float("nan")) == "unknown"

    assert lib.closure_quality_bin(0.03) == "clean (<0.05 BW)"
    assert lib.closure_quality_bin(0.07) == "moderate (0.05-0.10 BW)"
    assert lib.closure_quality_bin(0.25) == "degraded (>=0.10 BW)"


def test_cluster_bootstrap_deterministic_and_bounded():
    vals = [0.01, 0.02, 0.03, 0.04, 0.05, 0.10, 0.12, 0.15]
    clusters = ["a", "a", "b", "b", "c", "c", "d", "d"]
    r1 = lib.cluster_bootstrap_ci(vals, clusters, lambda x: float(np.median(x)), n_boot=500, seed=42)
    r2 = lib.cluster_bootstrap_ci(vals, clusters, lambda x: float(np.median(x)), n_boot=500, seed=42)
    assert r1 == r2
    assert r1["n"] == 8 and r1["n_clusters"] == 4
    assert r1["ci_low"] <= r1["estimate"] <= r1["ci_high"]

    # Single cluster fallback
    r_single = lib.cluster_bootstrap_ci([0.1, 0.2], ["only", "only"], lambda x: float(np.mean(x)))
    assert r_single["ci_low"] == r_single["estimate"] == r_single["ci_high"]


def test_roc_power_and_mdd_interpolation():
    clean = [0.01, 0.015, 0.02, 0.025, 0.03]
    defect_hi = [0.10, 0.12, 0.15, 0.20, 0.25]
    res = lib.roc_and_power(clean, defect_hi, defect_clusters=["w1", "w2", "w3", "w4", "w5"], n_boot=400)
    assert res["auroc"] == pytest.approx(1.0)
    assert res["tpr"] == pytest.approx(1.0)
    assert res["fnr"] == pytest.approx(0.0)
    assert res["snr_vs_p95"] > 3.0

    mdd_interp = lib.estimate_mdd([10.0, 20.0, 30.0], [0.40, 0.80, 1.00], target_power=0.80)
    assert mdd_interp["status"] == "interpolated"
    assert mdd_interp["mdd"] == pytest.approx(20.0)

    mdd_mid = lib.estimate_mdd([10.0, 20.0, 30.0], [0.60, 1.00, 1.00], target_power=0.80)
    assert mdd_mid["status"] == "interpolated"
    assert mdd_mid["mdd"] == pytest.approx(15.0)

    mdd_low = lib.estimate_mdd([10.0, 20.0, 30.0], [0.95, 1.00, 1.00], target_power=0.80)
    assert mdd_low["status"] == "below_min_tested"
    assert mdd_low["mdd"] == pytest.approx(10.0)

    mdd_hi = lib.estimate_mdd([1.5, 2.0], [0.20, 0.65], target_power=0.80)
    assert mdd_hi["status"] == "above_max_tested"
    assert mdd_hi["mdd"] is None


def test_indistinguishability_band_math():
    band = lib.indistinguishability_band(clean_p95=0.020, cross_method_sd=0.010, native_floor_p95=0.050)
    expected_paired = 1.96 * math.sqrt(2.0) * 0.010
    assert band["paired_conversion_band_95"] == pytest.approx(expected_paired, abs=1e-12)
    assert band["delta_min_eval"] == pytest.approx(max(0.020, expected_paired), abs=1e-12)
    assert band["delta_min_joint_with_native"] == pytest.approx(math.hypot(band["delta_min_eval"], 0.050), abs=1e-12)


def test_sealed_path_guard_blocks_forbidden_and_allows_worktree():
    assert lib.is_sealed_path("/media/heinrich/disk/datasets/grouvel/subject1.c3d")
    assert lib.is_sealed_path("/media/heinrich/disk/datasets/LAAS_human_motion/trial.mot")
    assert lib.is_sealed_path("/home/heinrich/MorionGen/python/scripts/evalkit_x.py")
    assert lib.is_sealed_path("/media/heinrich/disk/benchmark_heldout/task_rows.json")

    assert not lib.is_sealed_path("/home/heinrich/MorionGen-k2-handoff/develop_logs/notes/a.json")
    assert not lib.is_sealed_path(
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261201_x_tipping_v2_rigid_dev/analysis.json"
    )


def test_orthogonal_two_foot_mse_decomposition_exact_identities():
    rng = np.random.default_rng(12345)
    n = 200
    bw = 700.0
    req = rng.normal(0.0, 100.0, size=(n, 3)) + np.array([0.0, bw, 0.0])
    gold = rng.normal(0.0, 50.0, size=(n, 2, 3)) + np.array([0.0, 0.5 * bw, 0.0])
    pred = rng.normal(0.0, 50.0, size=(n, 2, 3)) + np.array([0.0, 0.5 * bw, 0.0])
    mask = np.ones(n, dtype=bool)
    mask[:5] = False

    dec = lib.orthogonal_two_foot_mse_decomposition(req, gold, pred, bw, mask)
    assert dec["n_frames"] == n - 5
    assert dec["identity_error_max"] < 1e-13
    assert dec["share_net"] + dec["share_load_sharing"] == pytest.approx(1.0, abs=1e-12)
    assert (
        dec["share_native_closure"]
        + dec["share_solver_balance"]
        + dec["share_net_cross"]
        + dec["share_load_sharing"]
    ) == pytest.approx(1.0, abs=1e-12)

    # Pure load-sharing error with exact net balance (r_nat == 0, r_pred == 0)
    pred_balanced = gold.copy()
    pred_balanced[:, 0, 1] += 0.1 * bw
    pred_balanced[:, 1, 1] -= 0.1 * bw
    req_exact = gold.sum(axis=1)
    dec2 = lib.orthogonal_two_foot_mse_decomposition(req_exact, gold, pred_balanced, bw, np.ones(n, dtype=bool))
    assert dec2["share_load_sharing"] == pytest.approx(1.0, abs=1e-12)
    assert dec2["share_native_closure"] == pytest.approx(0.0, abs=1e-12)
    assert dec2["share_solver_balance"] == pytest.approx(0.0, abs=1e-12)


def test_trial_variance_components_exact_sum():
    vals = [0.05, 0.07, 0.12, 0.14, 0.20, 0.22, 0.30, 0.34]
    actors = ["a1", "a1", "a1", "a1", "a2", "a2", "a2", "a2"]
    fams = ["walk", "walk", "jump", "jump", "walk", "walk", "jump", "jump"]
    vc = lib.trial_variance_components(vals, actors, fams)
    assert vc["identity_error"] < 1e-13
    assert (
        vc["share_between_actor"] + vc["share_family_within_actor"] + vc["share_within_cell"]
    ) == pytest.approx(1.0, abs=1e-12)


def test_committed_joint_noise_floor_summary_integrity():
    summary_path = REPO / "develop_logs/notes/20261201_x_joint_noise_floor_confidence.summary.json"
    if not summary_path.exists():
        pytest.skip("Joint noise-floor summary not yet generated")
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    assert s["schema"] == "x-joint-noise-floor-confidence-v1"
    assert all(v == 0 for v in s["reruns"].values())
    assert s["counts"]["han_dev_trials"] == 27
    assert s["counts"]["opencap_trials"] == 94
    assert s["counts"]["kx2b_blind_trials"] == 134
    assert s["counts"]["xtip_v2_cases"] == 972
    assert s["access_audit"]["preserved_hashes_unchanged"] is True
    assert s["access_audit"]["strace"]["trace_found"] is True
    assert s["access_audit"]["strace"]["total_violations"] == 0
    assert s["module_a"]["kx2b_blind_all3"]["n_trials"] == 134
    assert s["module_c"]["opencap_oos_coverage"]["trim_010s"]["J_force"]["n"] == 94
    assert "trim_010s" in s["module_d"]["indistinguishability_band_delta_min"]
    if "module_e" in s:
        fp = s["module_e"]["kx2b_blind_all3"]["double"]["frame_pooled"]
        assert fp["share_sum_check"] == pytest.approx(1.0, abs=1e-10)
        assert fp["identity_error_max"] < 1e-12
