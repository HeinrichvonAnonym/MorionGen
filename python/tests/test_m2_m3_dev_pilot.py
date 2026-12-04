"""Unit tests for M2 (FBLS) + M3 (HYOID) Phase 2 Dev Pilot: guards, Contract L4, physics invariants, dual-view gates, and strace audit."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from motiogen.evalkit.alignment.m2_fbls_metrics import (
    summarize_m2_cell_dual_view,
    summarize_m2_exp2_propagation,
)
from motiogen.evalkit.alignment.m2_m3_access import (
    ALL_8_METHODS,
    M2_SPLIT_MANIFEST,
    M2_SPLIT_SHA256,
    M3_SPLIT_MANIFEST,
    M3_SPLIT_SHA256,
    OUT_M2,
    OUT_M3,
    OUT_ROOT,
    ROOT,
    audit_closed_strace_logs,
    check_m3_contract_l4,
    install_m2_m3_guard,
    is_forbidden_path_phase2,
    load_m2_split,
    load_m3_split,
    require_m2_dev_subject,
    require_m2_dev_trial,
    require_m2_dev_window,
    require_m3_dev_actor,
    require_m3_dev_window,
    sha256_file,
    verify_frozen_manifests,
)
from motiogen.evalkit.alignment.m3_hyoid_metrics import summarize_m3_cohort_dual_view
from motiogen.evalkit.alignment.m3_hyoid_solver import (
    apply_sagittal_neck_flexion_perturbation,
    run_m3_window_route,
)


def test_split_manifests_sha256_and_counts() -> None:
    verify_frozen_manifests()
    assert sha256_file(M2_SPLIT_MANIFEST) == M2_SPLIT_SHA256
    assert sha256_file(M3_SPLIT_MANIFEST) == M3_SPLIT_SHA256

    m2 = load_m2_split()
    assert [s["actor_id"] for s in m2["dev_subjects"]] == ["han/s001", "han/s002", "han/s004", "han/s006"]
    assert len(m2["dev_exp1_xpred_27_trials"]) == 27
    assert sum(1 for r in m2["dev_exp1_xpred_27_trials"] if r["stratum"] == "non_jump") == 23
    assert sum(1 for r in m2["dev_exp1_xpred_27_trials"] if r["stratum"] == "jump") == 4
    assert len(m2["dev_exp2_k2_16_windows"]) == 16
    assert sum(1 for r in m2["dev_exp2_k2_16_windows"] if r["support_stratum"] == "force_supported") == 12
    assert sum(1 for r in m2["dev_exp2_k2_16_windows"] if r["support_stratum"] == "unmeasured_chair") == 4

    m3 = load_m3_split()
    c = m3["dev_cohorts"]
    assert len(c["han_optical"]["window_ids"]) == 16
    assert len(c["industrial_bvh"]["window_ids"]) == 22
    assert len(c["andy_optical"]["window_ids"]) == 10


def test_phase2_heldout_and_forbidden_path_hard_block() -> None:
    install_m2_m3_guard(allow_notes_write=False)

    # M2 Held-out subjects MUST raise PermissionError
    for hsub in ("han/s003", "han/s005", "han/s007", "han__s005", "s007"):
        with pytest.raises(PermissionError):
            require_m2_dev_subject(hsub)

    with pytest.raises(PermissionError):
        require_m2_dev_trial("han/s005", "s005_20220601_walk_1")
    with pytest.raises(PermissionError):
        require_m2_dev_window("h999")

    # M3 Held-out actors MUST raise PermissionError
    for hact in (
        "han/s005",
        "bvh/Television_AssemblyPackaging/S01",
        "andy/541",
        "andy/5535",
        "andy/9266",
        "andy/9875",
        "andy/5124",
    ):
        with pytest.raises(PermissionError):
            require_m3_dev_actor(hact)

    with pytest.raises(PermissionError):
        require_m3_dev_window("kx2_w000")

    # Path classifier checks
    forbidden_samples = [
        "/home/heinrich/MorionGen/README.md",
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261130_kx2b_han_confirmation/registration.json",
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261130_kx2a_confirmation/summary.json",
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/han_s005/trial.c3d",
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/andy/Participant_541/mvnx",
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/Television_AssemblyPackaging/S01.bvh",
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/orthoload/lumbar.csv",
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/andy/5319/S2T2.c3d",
    ]
    for fp in forbidden_samples:
        assert is_forbidden_path_phase2(fp), f"Expected forbidden path: {fp}"


def test_contract_l4_pos2_deterministic_na_without_file_reads(tmp_path: Path) -> None:
    for m in ("motionlcm", "omnicontrol"):
        c = check_m3_contract_l4(m)
        assert not c["applicable"]
        assert c["status"] == "not_applicable"
        res = run_m3_window_route("h000", m, tmp_path / m)
        assert res["status"] == "not_applicable"
        assert res["files_opened"] == 0
        assert not res["m3_valid_gate"]["passed"]


def test_sagittal_neck_flexion_perturbation_invariants() -> None:
    rng = np.random.default_rng(42)
    r_th = Rotation.random(20, random_state=rng).as_matrix()
    r_hd = Rotation.random(20, random_state=rng).as_matrix()

    # 0 deg is exact identity
    np.testing.assert_allclose(apply_sagittal_neck_flexion_perturbation(r_th, r_hd, 0.0), r_hd, atol=1e-12)

    # +10, +20, +30 deg preserve SO(3) orthogonality and rotate strictly around Thorax Z axis by exact delta_flex_deg
    for ang in (10.0, 20.0, 30.0):
        r_pert = apply_sagittal_neck_flexion_perturbation(r_th, r_hd, ang)
        # Check det == +1 and R^T R == I
        np.testing.assert_allclose(
            np.einsum("tij,tik->tjk", r_pert, r_pert),
            np.broadcast_to(np.eye(3), (20, 3, 3)),
            atol=1e-12,
        )
        # Relative rotation in Thorax frame: (R_th^T R_pert) @ (R_th^T R_hd)^T == R_z(-ang)
        rel_0 = np.einsum("tji,tjk->tik", r_th, r_hd)
        rel_p = np.einsum("tji,tjk->tik", r_th, r_pert)
        delta_in_th = np.einsum("tij,tkj->tik", rel_p, rel_0)
        expected = Rotation.from_euler("z", -ang, degrees=True).as_matrix()
        np.testing.assert_allclose(delta_in_th, np.broadcast_to(expected, (20, 3, 3)), atol=1e-12)

    # Verify neutral head +Y tilts forward (+X in Thorax) under +30 deg perturbation
    eye = np.eye(3)[None, :, :]
    r30 = apply_sagittal_neck_flexion_perturbation(eye, eye, 30.0)[0]
    y_tilted = r30 @ np.array([0.0, 1.0, 0.0])
    assert y_tilted[0] > 0.49  # +sin(30 deg) = +0.5 forward!
    assert y_tilted[1] > 0.86  # +cos(30 deg) = +0.866 up!


def test_dual_view_never_drops_denominator_and_smoke_artifacts() -> None:
    # Synthetic dual-view preservation check for M2 and M3
    fake_m2 = [
        {
            "ik": {"ik_marker_rms_mean_m": 0.008, "calcn_pos_err_rms_m": 0.004},
            "numerical_self_consistency": {
                "so_failure_fraction": 0.0,
                "lumbar_3dof_reserve_to_id_ratio": 0.002,
                "lumbar_3dof_reserve_rms_nm": 0.1,
                "lower_10dof_reserve_to_id_ratio": 0.005,
                "arm_10dof_torque_rms_nm": 4.0,
                "pelvis_residual_force_rms_bw": 0.03,
                "pelvis_residual_moment_rms_nm": 8.0,
                "lumbar_limit_fraction": 0.0,
                "e3_legacy_type2_fraction": 0.0,
            },
            "m2_valid_gate": {"passed": True},
            "ivd_loads": {
                "L5_S1": {
                    "compression_mean_bw": 1.3,
                    "compression_p95_bw": 2.1,
                    "total_shear_p95_n": 240.0,
                    "ap_shear_p95_n": 220.0,
                    "compression_over_3400n_fraction": 0.0,
                }
            },
            "trunk_muscles": {
                "psoas": {"act_mean": 0.04, "act_p95": 0.09},
                "erector_spinae": {"act_mean": 0.08},
                "multifidus": {"act_mean": 0.07},
                "abdominals": {"act_mean": 0.02},
            },
        },
        {
            "ik": {"ik_marker_rms_mean_m": 0.012, "calcn_pos_err_rms_m": 0.006},
            "numerical_self_consistency": {
                "so_failure_fraction": 0.12,
                "lumbar_3dof_reserve_to_id_ratio": 0.09,
                "lumbar_3dof_reserve_rms_nm": 4.5,
                "lower_10dof_reserve_to_id_ratio": 0.08,
                "arm_10dof_torque_rms_nm": 9.0,
                "pelvis_residual_force_rms_bw": 0.15,
                "pelvis_residual_moment_rms_nm": 25.0,
                "lumbar_limit_fraction": 0.2,
                "e3_legacy_type2_fraction": 0.5,
            },
            "m2_valid_gate": {"passed": False},
            "ivd_loads": {
                "L5_S1": {
                    "compression_mean_bw": 2.0,
                    "compression_p95_bw": 3.8,
                    "total_shear_p95_n": 480.0,
                    "ap_shear_p95_n": 450.0,
                    "compression_over_3400n_fraction": 0.1,
                }
            },
            "trunk_muscles": {
                "psoas": {"act_mean": 0.12, "act_p95": 0.25},
                "erector_spinae": {"act_mean": 0.20},
                "multifidus": {"act_mean": 0.18},
                "abdominals": {"act_mean": 0.05},
            },
        },
    ]
    s2 = summarize_m2_cell_dual_view(fake_m2)
    assert s2["denominator_count"] == 2
    assert s2["gate_pass_count"] == 1
    assert s2["all_eligible"]["trial_count"] == 2
    assert s2["gate_passing_subset"]["trial_count"] == 1

    # Verify real on-disk smoke checks (negative knee flexion in squat & w024 insufficient_observation)
    m2_smoke_path = OUT_M2 / "smoke/m2_smoke_summary.json"
    if m2_smoke_path.exists():
        m2s = json.loads(m2_smoke_path.read_text(encoding="utf-8"))
        assert m2s["knee_sign_check"]["negative_flexion_verified"] is True

    m3_smoke_path = OUT_M3 / "smoke/m3_smoke_summary.json"
    if m3_smoke_path.exists():
        m3s = json.loads(m3_smoke_path.read_text(encoding="utf-8"))
        assert m3s["w024_occlusion_guard"]["status"] == "insufficient_observation"
        assert m3s["w024_occlusion_guard"]["both_rot_valid_frac"] == 0.0

    # Verify synthetic strace violation detection + real logs clean
    fake_log_dir = Path("/tmp/m2_m3_test_strace_audit")
    fake_log_dir.mkdir(parents=True, exist_ok=True)
    bad_trace = fake_log_dir / "bad.trace"
    bad_trace.write_text(
        '1234 openat(AT_FDCWD, "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/han_s005/x.npz", O_RDONLY) = 3\n'
        "1234 +++ exited with 0 +++\n",
        encoding="utf-8",
    )
    bad_rep = audit_closed_strace_logs(fake_log_dir)
    assert bad_rep["total_violations"] == 1
    bad_trace.unlink()
    fake_log_dir.rmdir()


def test_m3_dev_full_640_cells_and_bushing_share() -> None:
    if not (OUT_M3 / "dev_full/exp1/PhysON_lp6/h000/result.json").exists():
        pytest.skip("M3 full dev outputs not yet generated")
    from m2_m3_dev_summarize import compile_m3_summary

    m3 = compile_m3_summary()
    c_on = m3["exp1_3subcohorts_cells"]["PhysON_lp6"]
    assert c_on["han_optical"]["denominator_window_count"] == 16
    assert c_on["industrial_bvh"]["denominator_window_count"] == 22
    assert c_on["andy_optical"]["denominator_window_count"] == 10
    assert c_on["andy_optical"]["insufficient_observation_windows"] == ["w024", "w025"]
    assert c_on["han_optical"]["gate_passing_subset"]["bushing_to_total_id_ratio"]["mean"] > 0.1

    exp2_all = m3["exp2_k2_propagation_and_contract_l4"]["all_48w_combined"]["per_method"]
    for pm in ("motionlcm", "omnicontrol"):
        assert exp2_all[pm]["status"] == "not_applicable"
        assert exp2_all[pm]["not_applicable_count"] == 48
        assert exp2_all[pm]["files_opened_sum"] == 0

    fwd_reg = m3["exp3_sagittal_flexion_perturbation_16w"]["regime_stratified"][
        "forward_or_neutral_baseline_pitch0_ge_0deg"
    ]
    assert fwd_reg["window_count"] == 7
    assert fwd_reg["strict_monotonic_c7t1_comp_mean_fraction"] == 1.0
    assert fwd_reg["monotonic_extensors_act_mean_fraction"] == 1.0


def test_m2_exp2_dual_view_schema_and_final_summary_when_present() -> None:
    rows = []
    for wid, stratum, passed in (("h000", "force_supported", True), ("h002", "unmeasured_chair", False)):
        for route in ("R_K",) + ALL_8_METHODS:
            rows.append(
                {
                    "window_id": wid,
                    "route": route,
                    "support_stratum": stratum,
                    "ik": {"ik_marker_rms_mean_m": 0.012, "calcn_pos_err_rms_m": 0.005},
                    "numerical_self_consistency": {
                        "so_failure_fraction": 0.0,
                        "lumbar_3dof_reserve_to_id_ratio": 0.004 if passed else 0.08,
                        "lumbar_3dof_reserve_rms_nm": 0.2,
                        "lower_10dof_reserve_to_id_ratio": 0.02,
                        "arm_10dof_torque_rms_nm": 3.0,
                        "pelvis_residual_force_rms_bw": 0.04,
                        "pelvis_residual_moment_rms_nm": 7.0,
                        "lumbar_limit_fraction": 0.0,
                        "e3_legacy_type2_fraction": 0.0,
                    },
                    "m2_valid_gate": {"passed": passed},
                    "ivd_loads": {
                        "L5_S1": {
                            "compression_mean_bw": 1.4,
                            "compression_p95_bw": 2.2 if route == "R_K" else 2.3,
                            "total_shear_p95_n": 250.0,
                            "ap_shear_p95_n": 230.0,
                            "compression_over_3400n_fraction": 0.0,
                        }
                    },
                    "trunk_muscles": {
                        "psoas": {"act_mean": 0.05, "act_p95": 0.1},
                        "erector_spinae": {"act_mean": 0.09},
                        "multifidus": {"act_mean": 0.08},
                        "abdominals": {"act_mean": 0.02},
                    },
                }
            )
    s = summarize_m2_exp2_propagation(rows)
    assert s["force_supported_12w"]["window_count"] == 1
    assert s["unmeasured_chair_4w"]["window_count"] == 1
    assert s["all_16w_combined"]["per_method"]["ardy"]["denominator_windows"] == 2
    assert s["all_16w_combined"]["per_method"]["ardy"]["both_gate_pass_count"] == 1

    final_summary = ROOT / "develop_logs/notes/20261202_m2_m3_dev_pilot.summary.json"
    assert final_summary.exists(), "Expected 20261202_m2_m3_dev_pilot.summary.json to exist"
    payload = json.loads(final_summary.read_text(encoding="utf-8"))
    assert payload["strace_zero_violation_audit"]["total_violations"] == 0
    assert payload["strace_zero_violation_audit"]["unclosed_trace_files"] == []

    m2_sum = payload["m2_fbls_lumbar_324"]
    assert m2_sum["exp1_stratified_cells"]["PhysON_X_gold"]["non_jump_23"]["denominator_count"] == 23
    assert m2_sum["exp1_stratified_cells"]["PhysON_X_gold"]["jump_4"]["denominator_count"] == 4
    assert m2_sum["exp1_stratified_cells"]["PhysON_X_gold"]["all_27"]["denominator_count"] == 27
    coup = m2_sum["exp1_load_sensitivity_and_psoas_coupling"]["all_27"]["PhysON_ZeroFoot_vs_X_gold"]["all_eligible"][
        "psoas_hip_lumbar_coupling"
    ]
    assert coup["pooled_frames"] > 1500
    assert coup["r_delta_tau_hip_vs_delta_a_psoas"] is not None
    assert m2_sum["exp2_k2_propagation"]["force_supported_12w"]["window_count"] == 12
    assert m2_sum["exp2_k2_propagation"]["unmeasured_chair_4w"]["window_count"] == 4

    live_audit = audit_closed_strace_logs(OUT_ROOT / "logs")
    assert live_audit["total_violations"] == 0
    assert live_audit["unclosed_trace_files"] == []
