"""Unit tests for M1 OpenCap Phase 2 Dev Pilot: Held-out hard blocks, sealed boundaries, and M1 math."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pytest

from motiogen.evalkit.alignment.m1_opencap_access import (
    DEV_SUBJECTS,
    HELDOUT_SUBJECTS,
    install_guard,
    install_member_guard,
    is_forbidden_path,
    load_dev_roster,
    require_dev_subject,
    require_dev_trial,
    verify_frozen_manifests,
)
from motiogen.evalkit.alignment.m1_opencap_metrics import (
    EMG_ALL_16_COLS,
    EMG_BILATERAL_7,
    EMG_PRIMARY_MAP,
    EMG_SYNERGIST_MAP,
    align_emg_to_50hz,
    boundary_hold_fill_250hz,
    compare_jrf_pair,
    compute_bilateral_7ch_left_share,
    compute_consistency_metrics,
    compute_emg_channel_pair_stats,
    extract_jrf_series_bw,
    match_failed_samples,
    parse_so_failed_times,
    select_50hz_common_grid,
)


def test_frozen_manifests_sha256_intact() -> None:
    verified = verify_frozen_manifests()
    assert len(verified) == 4


def test_dev_roster_exact_47_trials_and_no_heldout_or_quarantined() -> None:
    rows = load_dev_roster()
    assert len(rows) == 47
    subjects = {r["subject"] for r in rows}
    assert subjects == set(DEV_SUBJECTS)
    assert subjects.isdisjoint(HELDOUT_SUBJECTS)
    for r in rows:
        assert not r["motion"].startswith("static")
        assert (r["subject"], r["motion"]) != ("subject11", "squatsAsym1")
        assert (r["subject"], r["motion"]) != ("subject4", "STSweakLegs1")


@pytest.mark.parametrize("heldout", ["subject4", "subject5", "subject9", "opencap/subject4", 4, 5, 9])
def test_heldout_subjects_hard_rejected(heldout: str | int) -> None:
    with pytest.raises(PermissionError, match="M1_heldout_subject_denied_in_phase2"):
        require_dev_subject(heldout)
    with pytest.raises(PermissionError):
        require_dev_trial(heldout, "walking1")


@pytest.mark.parametrize("unauth", ["subject2", "subject6", "subject7", "subject8", "subject99", 2, 6, 7, 8])
def test_excluded_opencap_subjects_rejected(unauth: str | int) -> None:
    with pytest.raises(PermissionError, match="M1_subject_not_authorized"):
        require_dev_subject(unauth)


def test_quarantined_and_static_trials_rejected() -> None:
    with pytest.raises(PermissionError, match="M1_quarantined_or_static_trial_denied"):
        require_dev_trial("subject11", "squatsAsym1")
    with pytest.raises(PermissionError, match="M1_quarantined_or_static_trial_denied"):
        require_dev_trial("subject3", "static1")


@pytest.mark.parametrize(
    "bad_path",
    [
        "/synthetic/subject4/walking1/native.npz",
        "/synthetic/subject5/EMGData/squats1_EMG.sto",
        "/synthetic/subject9/prediction.json",
        "/synthetic/subject2/walking1/native.npz",
        "/synthetic/subject6/DJ1/native.npz",
        "/synthetic/subject11/squatsAsym1/native.npz",
        "/sealed_probe/grand_challenge/jw_ngait1.csv",
        "/sealed_probe/grouvel/trial1.c3d",
        "/sealed_probe/orthoload/wp1.csv",
        "/sealed_probe/laas/seq01.npz",
        "/raw/s003/walk1.trc",
        "/sealed_probe/s005/jump.npz",
        "/sealed_probe/s007/squat.npz",
        "/sealed_probe/benchmark/heldout/row_01.json",
        "/home/heinrich/MorionGen/utils/motiogen/biomech.py",
        "/synthetic/LabValidation_withoutVideos/subject3/OpenSimData/Mocap/SO/squats1_setup_so.xml",
        "/synthetic/LabValidation_withoutVideos/subject3/OpenSimData/Mocap/JR/walking1.sto",
    ],
)
def test_forbidden_path_classifier_and_runtime_guard(bad_path: str) -> None:
    assert is_forbidden_path(bad_path) is True
    install_guard()
    with pytest.raises(PermissionError):
        open(bad_path, "r")


def test_zip_member_guard_blocks_heldout_quarantine_and_publisher_so(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("LabValidation_withoutVideos/subject3/EMGData/walking1_EMG.sto", "ok_dev")
        zf.writestr("LabValidation_withoutVideos/subject4/EMGData/walking1_EMG.sto", "heldout4")
        zf.writestr("LabValidation_withoutVideos/subject5/sessionMetadata.yaml", "heldout5")
        zf.writestr("LabValidation_withoutVideos/subject9/EMGData/squats1_EMG.sto", "heldout9")
        zf.writestr("LabValidation_withoutVideos/subject2/EMGData/walking1_EMG.sto", "excl2")
        zf.writestr("LabValidation_withoutVideos/subject11/EMGData/squatsAsym1_EMG.sto", "quarantined")
        zf.writestr("LabValidation_withoutVideos/subject3/OpenSimData/Mocap/SO/squats1_StaticOptimization_activation.sto", "pub_so")
    buf.seek(0)

    install_member_guard(log_dir=tmp_path)
    zread = zipfile.ZipFile(buf, "r")
    zread.filename = "/synthetic/LabValidation_withoutVideos.zip"

    # Authorized Dev EMG allowed
    with zread.open("LabValidation_withoutVideos/subject3/EMGData/walking1_EMG.sto", "r") as fp:
        assert fp.read() == b"ok_dev"

    # Held-out, excluded, quarantined, and publisher SO strictly blocked before payload read
    for denied_member in (
        "LabValidation_withoutVideos/subject4/EMGData/walking1_EMG.sto",
        "LabValidation_withoutVideos/subject5/sessionMetadata.yaml",
        "LabValidation_withoutVideos/subject9/EMGData/squats1_EMG.sto",
        "LabValidation_withoutVideos/subject2/EMGData/walking1_EMG.sto",
        "LabValidation_withoutVideos/subject11/EMGData/squatsAsym1_EMG.sto",
        "LabValidation_withoutVideos/subject3/OpenSimData/Mocap/SO/squats1_StaticOptimization_activation.sto",
    ):
        with pytest.raises(PermissionError):
            zread.open(denied_member, "r")


def test_50hz_common_grid_handles_odd_start_dj_with_zero_drift() -> None:
    # Simulate subject11/DJ1 starting at odd 100 Hz tick 0.89s
    tn = np.round(0.89 + np.arange(80) * 0.01, 10)
    t250 = np.round(0.892 + np.arange(195) * 0.004, 10)
    elig250 = np.ones(len(t250), dtype=bool)
    elig250[:3] = False
    grid = select_50hz_common_grid(tn, t250, elig250)
    assert grid["odd_source_start"] is True
    assert grid["max_align_err_s"] == 0.0
    # Every selected 50 Hz timestamp must be an exact integer multiple of 0.02s
    rem = np.abs(grid["t50"] * 50.0 - np.rint(grid["t50"] * 50.0))
    assert float(np.max(rem)) < 1e-12


def test_boundary_hold_fill_250hz_preserves_eligible_and_removes_nans() -> None:
    w = np.full((10, 2, 6), np.nan)
    elig = np.array([False, False, True, True, False, False, True, False, False, False])
    w[2] = 10.0
    w[3] = 20.0
    w[6] = 50.0
    filled = boundary_hold_fill_250hz(w, elig)
    assert np.isfinite(filled).all()
    assert np.all(filled[0] == 10.0)
    assert np.all(filled[2] == 10.0)
    assert np.all(filled[3] == 20.0)
    assert np.all(filled[4] == 20.0)  # closer to index 3 than 6
    assert np.all(filled[5] == 50.0)  # closer to index 6 than 3
    assert np.all(filled[9] == 50.0)


def test_emd_40ms_physiological_lag_direction() -> None:
    # Electrical sEMG peaks at t = 1.00 s; mechanical SO activation peaks 40 ms later at t = 1.04 s
    te = np.arange(0, 201) * 0.01  # 0.00 .. 2.00 s at 100 Hz
    emg_100 = np.exp(-(((te - 1.00) / 0.08) ** 2))[:, None]
    t50 = np.arange(10, 95) * 0.02  # 0.20 .. 1.88 s at 50 Hz
    so_50 = np.exp(-(((t50 - 1.04) / 0.08) ** 2))
    mask = np.ones(len(t50), dtype=bool)

    emg_0, val_0, err_0 = align_emg_to_50hz(te, emg_100, t50, emd_ms=0.0)
    emg_40, val_40, err_40 = align_emg_to_50hz(te, emg_100, t50, emd_ms=40.0)
    assert err_0 < 1e-12 and err_40 < 1e-12
    assert val_0.all() and val_40.all()

    st_0 = compute_emg_channel_pair_stats(so_50, emg_0[:, 0], mask, subj_emg_p95=0.5, subj_so_p95=0.5)
    st_40 = compute_emg_channel_pair_stats(so_50, emg_40[:, 0], mask, subj_emg_p95=0.5, subj_so_p95=0.5)
    emg_neg40, val_n40, _ = align_emg_to_50hz(te, emg_100, t50, emd_ms=-40.0)
    assert val_n40.all()
    st_n40 = compute_emg_channel_pair_stats(so_50, emg_neg40[:, 0], mask, subj_emg_p95=0.5, subj_so_p95=0.5)
    assert st_40["pearson_r"] == pytest.approx(1.0, abs=1e-12)
    assert st_40["pearson_r"] > st_0["pearson_r"] + 0.10
    assert st_0["pearson_r"] > st_n40["pearson_r"] + 0.25


def test_bilateral_7ch_left_share_excludes_unilateral_channels() -> None:
    mask = np.array([True, True, True, False])
    ch = {c: np.ones(4) * 0.2 for c in EMG_ALL_16_COLS}
    # Inflate unilateral left-only channels massively; must have ZERO effect on 7-ch bilateral share!
    ch["tibant_l_activation"] = np.ones(4) * 999.0
    ch["recfem_l_activation"] = np.ones(4) * 999.0
    res = compute_bilateral_7ch_left_share(ch, mask, EMG_BILATERAL_7)
    assert res["left_share"] == pytest.approx(0.5, abs=1e-12)

    with pytest.raises(ValueError, match="Unilateral channel"):
        compute_bilateral_7ch_left_share(ch, mask, ("soleus", "tibant"))


def test_so_failure_log_parsing_and_jrf_metrics() -> None:
    log = """
    StaticOptimization.record: WARN- The optimizer could not find a solution at time = 0.24
    StaticOptimization.record: WARN- The optimizer could not find a solution at time = 0.24
    StaticOptimization.record: WARN- The optimizer could not find a solution at time = 0.28
    StaticOptimization.record: WARN- The optimizer could not find a solution at time = 1.00e+00
    """
    ft = parse_so_failed_times(log)
    assert np.allclose(ft, [0.24, 0.28, 1.00])
    t50 = np.array([0.22, 0.24, 0.26, 0.28, 1.00])
    elig = np.array([True, True, True, False, True])
    m = match_failed_samples(t50, elig, ft)
    assert m["n_elig_50hz"] == 4
    assert m["n_failed_eligible"] == 2  # 0.24 and 1.00 (0.28 is ~elig)
    assert m["SO_failure_fraction"] == pytest.approx(0.5)
    assert m["SO_failure_fraction_all_run"] == pytest.approx(3.0 / 5.0)

    jrf_labels = [
        "walker_knee_l_on_tibia_l_in_tibia_l_fx",
        "walker_knee_l_on_tibia_l_in_tibia_l_fy",
        "walker_knee_l_on_tibia_l_in_tibia_l_fz",
    ]
    jrf_vals = np.array([[300.0, -400.0, 0.0], [0.0, -1000.0, 0.0]])
    s = extract_jrf_series_bw(jrf_labels, jrf_vals, bw=500.0, joints=("walker_knee_l",))
    assert np.allclose(s["walker_knee_l"], [1.0, 2.0])
    assert np.allclose(s["walker_knee_l_compression"], [0.8, 2.0])
    cmp = compare_jrf_pair(np.array([1.2, 2.3]), s["walker_knee_l"], np.array([True, True]))
    assert cmp["signed_peak_diff_bw"] == pytest.approx(0.3)
    assert cmp["rmse_bw"] == pytest.approx(np.sqrt(0.5 * (0.04 + 0.09)))
