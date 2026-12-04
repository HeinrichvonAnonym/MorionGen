"""Unit tests for M1 OpenCap Phase 3 Within-OpenCap Subject Held-out guard, frozen code lock, and M1-Valid gate."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from motiogen.evalkit.alignment.m1_opencap_heldout_access import (
    DEV_SUBJECTS,
    HELDOUT_SUBJECTS,
    install_heldout_member_guard,
    is_forbidden_heldout_path,
    load_heldout_roster,
    require_heldout_subject,
    require_heldout_trial,
    verify_frozen_m1_lock,
)
from motiogen.evalkit.alignment.m1_opencap_metrics import evaluate_m1_valid_gate


def test_frozen_m1_config_and_solver_code_hashes_intact() -> None:
    info = verify_frozen_m1_lock()
    cfg = info["config"]
    assert cfg["frozen_solver_parameters"]["primary_solver_mode"] == "SO-PhysON"
    assert cfg["frozen_solver_parameters"]["use_muscle_physiology"] is True
    assert cfg["frozen_solver_parameters"]["coord_filter_policy"] == "x42_sos10"
    assert cfg["m1_valid_trial_gate"]["SO_failure_fraction_max"] == 0.05
    assert cfg["m1_valid_trial_gate"]["dof10_reserve_to_ID_ratio_max"] == 0.05
    assert len(info["verified_assets"]) == 7  # frozen_cfg + 4 parent manifests + 2 pinned code files


def test_heldout_roster_exact_47_trials_and_complete_3of3_squats_asym() -> None:
    rows = load_heldout_roster()
    assert len(rows) == 47
    subs = {r["subject"] for r in rows}
    assert subs == set(HELDOUT_SUBJECTS)
    assert subs.isdisjoint(DEV_SUBJECTS)
    for r in rows:
        assert not r["motion"].startswith("static")
        assert (r["subject"], r["motion"]) != ("subject4", "STSweakLegs1")
    sq_asym_subs = {r["subject"] for r in rows if r["variant"] == "squatsAsym"}
    assert sq_asym_subs == {"subject4", "subject5", "subject9"}


@pytest.mark.parametrize("dev_sub", ["subject3", "subject10", "subject11", 3, 10, 11])
def test_dev_subjects_rejected_by_heldout_authorizer(dev_sub: str | int) -> None:
    with pytest.raises(PermissionError, match="M1_dev_subject_denied_in_heldout_runner"):
        require_heldout_subject(dev_sub)


@pytest.mark.parametrize("excl_sub", ["subject2", "subject6", "subject7", "subject8", 2, 6, 7, 8])
def test_excluded_subjects_rejected_by_heldout_authorizer(excl_sub: str | int) -> None:
    with pytest.raises(PermissionError, match="M1_subject_not_authorized_for_heldout"):
        require_heldout_subject(excl_sub)


def test_quarantined_subject4_stsweaklegs_and_static_rejected() -> None:
    with pytest.raises(PermissionError, match="M1_quarantined_or_static_trial_denied"):
        require_heldout_trial("subject4", "STSweakLegs1")
    with pytest.raises(PermissionError, match="M1_quarantined_or_static_trial_denied"):
        require_heldout_trial("subject5", "static1")


@pytest.mark.parametrize(
    "bad_path",
    [
        "/synthetic/subject3/walking1/native.npz",
        "/synthetic/subject10/EMGData/squats1_EMG.sto",
        "/synthetic/subject11/DJ1/native.npz",
        "/synthetic/subject4/STSweakLegs1/native.npz",
        "/synthetic/subject2/walking1/native.npz",
        "/synthetic/subject6/DJ1/native.npz",
        "/sealed_probe/grand_challenge/jw_ngait1.csv",
        "/sealed_probe/grouvel/trial1.c3d",
        "/sealed_probe/orthoload/wp1.csv",
        "/sealed_probe/laas/seq01.npz",
        "/raw/s003/walk1.trc",
        "/sealed_probe/benchmark/heldout/row_01.json",
        "/home/heinrich/MorionGen/utils/motiogen/biomech.py",
        "/synthetic/LabValidation_withoutVideos/subject5/OpenSimData/Mocap/SO/squats1_setup_so.xml",
    ],
)
def test_heldout_forbidden_path_classifier(bad_path: str) -> None:
    assert is_forbidden_heldout_path(bad_path) is True


def test_heldout_zip_member_guard(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("LabValidation_withoutVideos/subject5/EMGData/squatsAsym1_EMG.sto", "ok_ho")
        zf.writestr("LabValidation_withoutVideos/subject4/EMGData/STSweakLegs1_EMG.sto", "quar_s4")
        zf.writestr("LabValidation_withoutVideos/subject3/EMGData/walking1_EMG.sto", "dev_s3")
        zf.writestr("LabValidation_withoutVideos/subject2/EMGData/walking1_EMG.sto", "excl_s2")
        zf.writestr("LabValidation_withoutVideos/subject5/OpenSimData/Mocap/SO/squats1_setup_so.xml", "pub_so")
    buf.seek(0)

    prev_open = zipfile.ZipFile.open
    install_heldout_member_guard(log_dir=tmp_path)
    try:
        zread = zipfile.ZipFile(buf, "r")
        zread.filename = "/synthetic/LabValidation_withoutVideos.zip"

        with zread.open("LabValidation_withoutVideos/subject5/EMGData/squatsAsym1_EMG.sto", "r") as fp:
            assert fp.read() == b"ok_ho"

        for bad_member in (
            "LabValidation_withoutVideos/subject4/EMGData/STSweakLegs1_EMG.sto",
            "LabValidation_withoutVideos/subject3/EMGData/walking1_EMG.sto",
            "LabValidation_withoutVideos/subject2/EMGData/walking1_EMG.sto",
            "LabValidation_withoutVideos/subject5/OpenSimData/Mocap/SO/squats1_setup_so.xml",
        ):
            with pytest.raises(PermissionError):
                zread.open(bad_member, "r")
    finally:
        zipfile.ZipFile.open = prev_open  # type: ignore[assignment]


def test_evaluate_m1_valid_gate_dual_conditions() -> None:
    g_pass = evaluate_m1_valid_gate(0.05, 0.05)
    assert g_pass["m1_gate_passed"] is True
    assert g_pass["reasons"] == []

    g_fail_so = evaluate_m1_valid_gate(0.051, 0.02)
    assert g_fail_so["m1_gate_passed"] is False
    assert g_fail_so["reasons"] == ["SO_failure_fraction_exceeded"]

    g_fail_rat = evaluate_m1_valid_gate(0.0, 0.051)
    assert g_fail_rat["m1_gate_passed"] is False
    assert g_fail_rat["reasons"] == ["DOF10_reserve_to_ID_ratio_exceeded"]
