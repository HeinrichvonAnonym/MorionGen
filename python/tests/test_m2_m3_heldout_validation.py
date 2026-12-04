"""Unit tests for M2 (FBLS) + M3 (HYOID) Phase 3 Held-out validation: zero-tuning hashes, sealed-path guards, Contract L4, denominator preservation, and strace audit."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from motiogen.evalkit.alignment.m2_m3_heldout_access import (
    KX2A_OUT,
    KX2B_OUT,
    M2_FROZEN_CONFIG_PATH,
    M2_FROZEN_CONFIG_SHA256,
    M2_METRICS_PY,
    M2_METRICS_SHA256,
    M2_SOLVER_PY,
    M2_SOLVER_SHA256,
    M3_FROZEN_CONFIG_PATH,
    M3_FROZEN_CONFIG_SHA256,
    M3_METRICS_PY,
    M3_METRICS_SHA256,
    M3_SOLVER_PY,
    M3_SOLVER_SHA256,
    OUT_HELDOUT_LOGS,
    OUT_HELDOUT_M2,
    OUT_HELDOUT_M3,
    ROOT,
    audit_phase3_strace_logs,
    install_m2_m3_heldout_guard,
    is_forbidden_path_phase3,
    require_m2_heldout_subject,
    require_m3_heldout_actor,
    sha256_file,
    verify_phase3_frozen_assets,
)


def test_phase3_frozen_configs_and_pinned_code_sha256() -> None:
    verified = verify_phase3_frozen_assets()
    assert len(verified) >= 14
    assert sha256_file(M2_FROZEN_CONFIG_PATH) == M2_FROZEN_CONFIG_SHA256
    assert sha256_file(M3_FROZEN_CONFIG_PATH) == M3_FROZEN_CONFIG_SHA256
    assert sha256_file(M2_SOLVER_PY) == M2_SOLVER_SHA256
    assert sha256_file(M2_METRICS_PY) == M2_METRICS_SHA256
    assert sha256_file(M3_SOLVER_PY) == M3_SOLVER_SHA256
    assert sha256_file(M3_METRICS_PY) == M3_METRICS_SHA256


def test_phase3_access_guard_blocks_sealed_benchmarks_and_unlocks_kx2() -> None:
    install_m2_m3_heldout_guard(allow_notes_write=False)

    # Dev subjects are rejected by Held-out subject authorizer
    for dsub in ("han/s001", "han/s002", "han/s004", "han/s006"):
        with pytest.raises(PermissionError):
            require_m2_heldout_subject(dsub)
        with pytest.raises(PermissionError):
            require_m3_heldout_actor(dsub)

    # Authorized Held-out subjects succeed
    for hsub in ("han/s003", "han/s005", "han/s007"):
        assert require_m2_heldout_subject(hsub) == hsub
        assert require_m3_heldout_actor(hsub) == (hsub, "han_optical")
    assert require_m3_heldout_actor("bvh/Television_AssemblyPackaging/Packaging/S01") == (
        "bvh/Television_AssemblyPackaging/Packaging/S01",
        "industrial_bvh",
    )
    assert require_m3_heldout_actor("andy/541") == ("andy/541", "andy_optical")

    # Permanently excluded Andy actors fail
    for excl in ("andy/5124", "andy/909", "andy/2193", "andy/8524"):
        with pytest.raises(PermissionError):
            require_m3_heldout_actor(excl)

    forbidden_paths = [
        "/home/heinrich/MorionGen/README.md",
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/Benchmark/heldout/row_001.json",
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/grouvel/trial.c3d",
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/grand_challenge/1/gc.trc",
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/orthoload/lumbar.csv",
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/laas/subject1.c3d",
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/andy/Participant_5124/mvnx",
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/andy/5319/S2T2.c3d",
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/opencap/subject2/walk.trc",
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/opencap/subject4/STSweakLegs1.trc",
    ]
    for fp in forbidden_paths:
        assert is_forbidden_path_phase3(fp), f"Expected forbidden Phase 3 path: {fp}"

    allowed_paths = [
        str(KX2B_OUT / "panel.json"),
        str(KX2A_OUT / "panel.json"),
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/groundlink_v1/raw/s005/walk.c3d",
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/andy/Participant_541/S3T2.c3d",
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/bvh/Television_AssemblyPackaging/Packaging/S01/a.bvh",
    ]
    for ap in allowed_paths:
        assert not is_forbidden_path_phase3(ap), f"Expected allowed Phase 3 path: {ap}"


def test_m3_heldout_contract_l4_and_w016_primal_denominator_preservation(tmp_path: Path) -> None:
    from m3_hyoid_heldout_worker import run_heldout_m3_window_route

    for pm in ("motionlcm", "omnicontrol"):
        res = run_heldout_m3_window_route(
            window_id="h000",
            method=pm,
            out_dir=tmp_path / pm,
            pose_cache_root=tmp_path / "pose",
            use_muscle_physiology=True,
            so_hz=25.0,
            coord_cutoff_hz=6.0,
            w_rhythm=0.05,
            w_smooth=0.005,
            neck_reserve_nm=0.1,
            delta_flex_deg=0.0,
            jrf_mode="controls",
        )
        assert res["status"] == "not_applicable"
        assert res["files_opened"] == 0
        assert res["m3_valid_gate"]["passed"] is False

    miss = run_heldout_m3_window_route(
        window_id="w016",
        method="primal",
        out_dir=tmp_path / "w016_primal",
        pose_cache_root=tmp_path / "pose",
        use_muscle_physiology=True,
        so_hz=25.0,
        coord_cutoff_hz=6.0,
        w_rhythm=0.05,
        w_smooth=0.005,
        neck_reserve_nm=0.1,
        delta_flex_deg=0.0,
        jrf_mode="controls",
    )
    assert miss["status"] == "upstream_export_missing"
    assert miss["m3_valid_gate"]["passed"] is False


def test_m3_heldout_28_windows_three_subcohorts_and_exp3() -> None:
    if not (OUT_HELDOUT_M3 / "exp1/PhysON_lp6/h000/result.json").exists():
        pytest.skip("M3 Held-out outputs not yet generated")
    from m2_m3_heldout_summarize import compile_m3_heldout_summary

    m3 = compile_m3_heldout_summary()
    c_on = m3["exp1_3subcohorts_cells"]["PhysON_lp6"]
    assert c_on["han_kx2b_10w"]["denominator_window_count"] == 10
    assert c_on["kx2a_industrial_bvh_10w"]["denominator_window_count"] == 10
    assert c_on["kx2a_andy_optical_8w"]["denominator_window_count"] == 8
    assert c_on["all_28w_combined"]["denominator_window_count"] == 28
    assert len(m3["denominator_ledger"]["authorized_missing_han_kx2b_windows"]) == 2
    assert c_on["han_kx2b_10w"]["gate_passing_subset"]["bushing_to_total_id_ratio"]["mean"] > 0.1

    exp2_all = m3["exp2_k2_propagation_and_contract_l4"]["all_28w_combined"]["per_method"]
    for pm in ("motionlcm", "omnicontrol"):
        assert exp2_all[pm]["status"] == "not_applicable"
        assert exp2_all[pm]["not_applicable_count"] == 28
        assert exp2_all[pm]["files_opened_sum"] == 0
    assert exp2_all["primal"]["upstream_export_missing_windows"] == 1
    assert exp2_all["primal"]["denominator_windows"] == 28

    exp3 = m3["exp3_sagittal_flexion_perturbation"]["all_10w_han_kx2b"]
    assert exp3["window_count"] == 10
    assert exp3["sensitivity_slopes_per_10deg"]["c7t1_comp_p95_bw_per_10deg"]["mean"] > 0.0


def test_m2_heldout_han_kx2b_stratification_psoas_and_exp2() -> None:
    if not (OUT_HELDOUT_M2 / "heldout_denominator_ledger.json").exists():
        pytest.skip("M2 Held-out outputs not yet generated")
    summary_p = ROOT / "develop_logs/notes/20261202_m2_m3_heldout_validation.summary.json"
    if not summary_p.exists():
        pytest.skip("Held-out summary JSON not yet generated")

    payload = json.loads(summary_p.read_text(encoding="utf-8"))
    m2 = payload["m2_fbls_lumbar_324_heldout"]
    dl = m2["denominator_ledger"]
    assert dl["source_xpred_total_records"] == 134
    assert dl["kx2b_deterministic_panel_evaluated_count"] == 42
    assert dl["dev_matched_s8_panel_subset_count"] == 17
    assert dl["non_selected_repetitive_records_count"] == 92
    assert dl["exp2_planned_windows"] == 12
    assert dl["exp2_executable_windows"] == 10
    assert len(dl["exp2_authorized_missing_windows"]) == 2

    prim = m2["exp1_cohorts"]["primary_clean_s005_s007_26t"]
    assert prim["cells"]["PhysON_J"]["all"]["denominator_count"] == 26
    s003 = m2["exp1_cohorts"]["separately_tabulated_s003_16t"]
    assert s003["cells"]["PhysON_J"]["all"]["denominator_count"] == 16
    j_err = prim["load_sensitivity_and_psoas_coupling"]["all"]["PhysON_J_vs_X_gold"]["all_eligible"][
        "l5s1_comp_p95_abs_diff_bw"
    ]["mean"]
    l_err = prim["load_sensitivity_and_psoas_coupling"]["all"]["PhysON_L_vs_X_gold"]["all_eligible"][
        "l5s1_comp_p95_abs_diff_bw"
    ]["mean"]
    assert j_err < l_err

    exp2_all = m2["exp2_k2_propagation"]["all_3_heldout_10w"]
    assert exp2_all["force_supported"]["window_count"] == 7
    assert exp2_all["unmeasured_chair"]["window_count"] == 3
    assert exp2_all["all_windows_combined"]["window_count"] == 10


def test_phase3_strace_zero_violation_and_final_summary() -> None:
    fake_dir = Path("/tmp/m2_m3_phase3_test_strace")
    fake_dir.mkdir(parents=True, exist_ok=True)
    bad_tf = fake_dir / "bad_p3.trace"
    bad_tf.write_text(
        '99 openat(AT_FDCWD, "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/grouvel/a.c3d", O_RDONLY) = 4\n'
        "99 +++ exited with 0 +++\n",
        encoding="utf-8",
    )
    rep = audit_phase3_strace_logs(fake_dir)
    assert rep["total_violations"] == 1
    bad_tf.unlink()
    fake_dir.rmdir()

    summary_p = ROOT / "develop_logs/notes/20261202_m2_m3_heldout_validation.summary.json"
    if not summary_p.exists():
        pytest.skip("Held-out summary JSON not yet generated")
    payload = json.loads(summary_p.read_text(encoding="utf-8"))
    assert payload["strace_zero_violation_audit"]["total_violations"] == 0
    assert payload["strace_zero_violation_audit"]["unclosed_trace_files"] == []

    live_audit = audit_phase3_strace_logs(OUT_HELDOUT_LOGS)
    assert live_audit["total_violations"] == 0
    assert live_audit["unclosed_trace_files"] == []
