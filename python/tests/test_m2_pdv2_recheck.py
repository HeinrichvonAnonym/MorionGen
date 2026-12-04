"""Unit tests for M2 (FBLS) x Protocol D v2 single-column `PhysON + J` replacement recheck."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from motiogen.evalkit.alignment.m2_m3_access import OUT_M2, ROOT, sha256_file
from motiogen.evalkit.alignment.m2_m3_heldout_access import (
    M2_FROZEN_CONFIG_PATH,
    M2_FROZEN_CONFIG_SHA256,
    M2_METRICS_PY,
    M2_METRICS_SHA256,
    M2_SOLVER_PY,
    M2_SOLVER_SHA256,
    OUT_HELDOUT_M2,
)
from motiogen.evalkit.alignment.m2_pdv2_recheck_access import (
    FROZEN_PHASE2_PHASE3_NOTES,
    OUT_RECHECK,
    OUT_RECHECK_LOGS,
    PDV2_FORCES_RESULT_SHA256,
    audit_pdv2_recheck_strace_logs,
    install_m2_pdv2_recheck_guard,
    is_forbidden_path_pdv2_recheck,
    require_m2_pdv2_subject,
    validate_num_shards,
    verify_pdv2_recheck_frozen_assets,
)


def test_pdv2_recheck_zero_modification_sha256_all_31_assets() -> None:
    verified = verify_pdv2_recheck_frozen_assets()
    assert len(verified) == 31
    assert sha256_file(M2_FROZEN_CONFIG_PATH) == M2_FROZEN_CONFIG_SHA256
    assert sha256_file(M2_SOLVER_PY) == M2_SOLVER_SHA256
    assert sha256_file(M2_METRICS_PY) == M2_METRICS_SHA256
    for note_p, expected_sha in FROZEN_PHASE2_PHASE3_NOTES:
        assert sha256_file(note_p) == expected_sha
    for _, (fr_p, expected_sha) in PDV2_FORCES_RESULT_SHA256.items():
        assert sha256_file(fr_p) == expected_sha


def test_pdv2_recheck_guard_blocks_forbidden_paths_writes_and_shards_gt_4() -> None:
    state = install_m2_pdv2_recheck_guard(allow_notes_write=False)
    check_path = state["check_path"]

    # Hard concurrency cap <= 4
    for ok_n in (1, 2, 3, 4):
        validate_num_shards(ok_n, shard_id=ok_n - 1)
    for bad_n in (0, 5, 6, 8, 14):
        with pytest.raises(ValueError):
            validate_num_shards(bad_n, shard_id=0)
    with pytest.raises(ValueError):
        validate_num_shards(4, shard_id=4)

    # Cohort subject checks
    for ds in ("han/s001", "han/s002", "han/s004", "han/s006"):
        assert require_m2_pdv2_subject(ds, "dev") == ds
        with pytest.raises(PermissionError):
            require_m2_pdv2_subject(ds, "heldout")
    for hs in ("han/s003", "han/s005", "han/s007"):
        assert require_m2_pdv2_subject(hs, "heldout") == hs
        with pytest.raises(PermissionError):
            require_m2_pdv2_subject(hs, "dev")

    # Sealed / unauthorized paths strictly blocked
    for fp in (
        "/home/heinrich/MorionGen/README.md",
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/Benchmark/heldout/row_01.json",
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/grouvel/a.c3d",
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/laas/s1.c3d",
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/grand_challenge/1.trc",
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/orthoload/l5.csv",
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/andy/Participant_5124/a.c3d",
        "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/andy/5319/S2T2.c3d",
    ):
        assert is_forbidden_path_pdv2_recheck(fp)
        with pytest.raises(PermissionError):
            check_path(fp, writing=False)

    # Writes to frozen Phase 2 / Phase 3 outputs or frozen 20261202 notes are strictly denied
    for ro_target in (
        str(OUT_M2 / "dev_full/exp1/PhysON_J/overwrite.json"),
        str(OUT_HELDOUT_M2 / "exp1/PhysON_J/overwrite.json"),
        str(ROOT / "develop_logs/notes/20261202_m2_m3_heldout_validation.md"),
    ):
        with pytest.raises(PermissionError):
            check_path(ro_target, writing=True)


def test_pdv2_recheck_69_trials_provenance_dual_view_and_win_rates() -> None:
    summary_p = ROOT / "develop_logs/notes/20261203_m2_protocol_d_v2_j_recheck.summary.json"
    if not summary_p.exists():
        pytest.skip("Protocol D v2 J recheck summary not yet generated")

    payload = json.loads(summary_p.read_text(encoding="utf-8"))
    prov = payload["provenance_and_zero_modification_audit"]
    assert prov["verified_frozen_assets_count"] == 31
    assert prov["reused_frozen_fbls_ik_all_69_trials"] is True
    assert prov["reused_frozen_x_gold_reference_all_69_trials"] is True
    assert prov["reran_x_gold_l_zerofoot_exp2_m3"] is False
    assert prov["max_abs_ik_marker_rms_drift_m"] == 0.0
    assert prov["scored_frames_mismatch_vs_x_gold_count"] == 0
    assert prov["total_evaluated_trials"] == 69
    assert prov["dev_trials"] == 27
    assert prov["heldout_primary_clean_trials"] == 26
    assert prov["heldout_separate_s003_trials"] == 16
    assert prov["heldout_all3_trials"] == 42
    assert prov["heldout_dev_matched_17_trials"] == 17
    assert prov["concurrency_cap_enforced"] == 4

    cohorts = payload["cohorts"]
    assert cohorts["dev_27t"]["all"]["trial_count"] == 27
    assert cohorts["dev_27t"]["non_jump"]["trial_count"] == 23
    assert cohorts["dev_27t"]["jump"]["trial_count"] == 4
    assert cohorts["heldout_primary_clean_s005_s007_26t"]["all"]["trial_count"] == 26
    assert cohorts["heldout_separate_s003_16t"]["all"]["trial_count"] == 16
    assert cohorts["heldout_all3_42t"]["all"]["trial_count"] == 42

    # Check dual-view presence + physical ordering preserved under Protocol D v2:
    # J suppresses psoas contamination vs L (`j2_err < l_err`) and avoids ZeroFoot pelvis residual dump (`j2_pelv < l_pelv < zf_pelv`)
    for ck in ("dev_27t", "heldout_primary_clean_s005_s007_26t", "heldout_all3_42t"):
        sens = cohorts[ck]["all"]["load_sensitivity_and_psoas_coupling_vs_x_gold"]
        cells = cohorts[ck]["all"]["cells_dual_view"]
        j2_err = sens["v2_J_vs_X_gold"]["all_eligible"]["l5s1_comp_p95_abs_diff_bw"]["mean"]
        l_err = sens["frozen_L_vs_X_gold"]["all_eligible"]["l5s1_comp_p95_abs_diff_bw"]["mean"]
        assert j2_err < l_err
        j2_pelv = cells["PhysON_J_v2_pdv2"]["all_eligible"]["pelvis_residual_force_rms_bw"]["mean"]
        l_pelv = cells["PhysON_L_frozen"]["all_eligible"]["pelvis_residual_force_rms_bw"]["mean"]
        zf_pelv = cells["PhysON_ZeroFoot_frozen"]["all_eligible"]["pelvis_residual_force_rms_bw"]["mean"]
        assert j2_pelv < l_pelv < zf_pelv
        wr = cohorts[ck]["all"]["v2_vs_v1_win_rate_ledger"]["all_eligible"]["l5s1_comp_p95_abs_err_bw"]
        assert wr["v2_wins"] + wr["ties"] + wr["v1_wins"] == cohorts[ck]["all"]["trial_count"]


def test_pdv2_recheck_strace_zero_violations_and_closed_logs(tmp_path: Path) -> None:
    bad_tf = tmp_path / "bad_recheck.trace"
    bad_tf.write_text(
        '42 openat(AT_FDCWD, "/home/heinrich/MorionGen/secret.txt", O_RDONLY) = 3\n'
        "42 +++ exited with 0 +++\n",
        encoding="utf-8",
    )
    bad_rep = audit_pdv2_recheck_strace_logs(tmp_path)
    assert bad_rep["total_violations"] == 1
    assert bad_rep["unclosed_trace_files"] == []

    summary_p = ROOT / "develop_logs/notes/20261203_m2_protocol_d_v2_j_recheck.summary.json"
    if summary_p.exists():
        payload = json.loads(summary_p.read_text(encoding="utf-8"))
        assert payload["strace_zero_violation_audit"]["total_violations"] == 0
        assert payload["strace_zero_violation_audit"]["unclosed_trace_files"] == []

    live_rep = audit_pdv2_recheck_strace_logs(OUT_RECHECK_LOGS)
    assert live_rep["total_violations"] == 0
    assert live_rep["unclosed_trace_files"] == []
