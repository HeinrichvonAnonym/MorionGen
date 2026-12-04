import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from kineload.backends.eligibility import score_eligibility
from kineload.backends.inputs import validate
from kineload.io import read_json
from kineload.registry import default_x
from kineload.specs import ActorSpec, MotionSpec, RunConfig, XSpec, ConfigurationError


def test_fixed_demo_default_trim_and_frame_receipt():
    eligible, receipt = score_eligibility(
        np.ones(1078, bool), np.zeros(1078, int), 250.0, XSpec().edge_trim_seconds
    )
    np.testing.assert_array_equal(np.flatnonzero(eligible), np.arange(50, 1028))
    assert receipt["total_frames"] == 1078
    assert receipt["eligible_frames"] == 978
    assert receipt["edge_trim_seconds"] == 0.20
    assert receipt["edge_trim_frames_per_side"] == 50
    assert receipt["excluded_supported_frames"] == 100


def test_trim_respects_gaps_breaks_and_short_segments():
    support = np.ones(1000, bool)
    support[300:310] = False
    segments = np.zeros(1000, int)
    segments[600:] = 1
    segments[950:] = 2
    eligible, receipt = score_eligibility(support, segments, 250.0, 0.20)
    expected = np.zeros(1000, bool)
    expected[50:250] = True
    expected[360:550] = True
    expected[650:900] = True
    np.testing.assert_array_equal(eligible, expected)
    assert len(receipt["segments"]) == 4


@pytest.mark.parametrize("fps,ntrim", [(100.0, 20), (125.0, 25), (250.0, 50)])
def test_trim_uses_clock_rate(fps, ntrim):
    eligible, _ = score_eligibility(np.ones(200, bool), np.zeros(200, int), fps, 0.20)
    np.testing.assert_array_equal(
        np.flatnonzero(eligible), np.arange(ntrim, 200 - ntrim)
    )


def test_upstream_window_is_preserved_without_double_trim():
    support = np.ones(100, bool)
    support[45] = False
    upstream = np.ones(100, bool)
    upstream[30:40] = False
    eligible, receipt = score_eligibility(
        support, np.zeros(100, int), 250, 0.20, upstream
    )
    np.testing.assert_array_equal(eligible, support & upstream)
    assert eligible[0] and eligible[-1]
    assert receipt["policy"] == "upstream_eligible"
    assert receipt["edge_trim_applied"] is False
    assert receipt["edge_trim_frames_per_side"] == 0


@pytest.mark.parametrize(
    "mask", [np.ones(4), np.array([1, 1, np.nan]), np.array([0, 2, 1])]
)
def test_invalid_upstream_mask_rejected(mask):
    record = {
        "time": np.arange(3) / 250.0,
        "frames": np.tile(np.eye(4), (3, 15, 1, 1)),
        "position_valid": np.ones((3, 15), bool),
        "rotation_valid": np.ones((3, 15), bool),
        "eligible": mask,
    }
    with pytest.raises(ValueError, match="eligible"):
        validate(record, {"has_head_rotation": True})


def test_v1_rejects_edge_parameter_tuning():
    plugin = default_x().get("x_j_v1")
    plugin.validate_x(XSpec())
    with pytest.raises(ConfigurationError, match="edge_trim_seconds"):
        plugin.validate_x(XSpec(edge_trim_seconds=0.10))


def test_ledger_discloses_default_and_effective_window(tmp_path, monkeypatch):
    import kineload.supervisor as supervisor

    cfg = RunConfig(
        ActorSpec("fixture", model_mode="template_scaled", asset_manifest="/missing"),
        MotionSpec("walk", "/missing", "canonical_npz", True),
        modules=[],
    )
    (tmp_path / "logs").mkdir()
    stats = {"memory_peak": "1", "memory_max": "6000000000", "memory_swap_max": "0"}
    monkeypatch.setattr(supervisor, "require_budget", lambda: stats)
    monkeypatch.setattr(supervisor, "cgroup_stats", lambda: stats)
    monkeypatch.setattr("kineload.audit.audit_run", lambda _: {"passed": True})

    def execute(job, _):
        if job["name"] == "kinematics":
            return {"status": "ok", "data": {"input_sha256": "fixture"}}
        _, receipt = score_eligibility(
            np.ones(1078, bool),
            np.zeros(1078, int),
            250,
            job["config"]["x"]["edge_trim_seconds"],
        )
        return {"status": "ok", "data": {**receipt, "injected": []}}

    monkeypatch.setattr(supervisor, "execute_job", execute)
    assert supervisor.execute(cfg.to_dict(), tmp_path) == 0
    ledger = read_json(tmp_path / "run_ledger.json")
    assert ledger["x"]["edge_trim_seconds"] == 0.20
    assert ledger["stages"]["x"]["data"]["total_frames"] == 1078
    assert ledger["stages"]["x"]["data"]["eligible_frames"] == 978


def test_frozen_m1_boundary_hold_and_scoring_grid():
    code = r"""
import sys
import numpy as np
from kineload.backends.eligibility import score_eligibility
from kineload.provenance import install_import_verifier
root='/home/heinrich/MorionGen-k2-handoff'
sys.path[:0]=[root+'/utils',root+'/utils/motiogen',root+'/python/scripts']
install_import_verifier('m', root)
from motiogen.evalkit.alignment.m1_opencap_metrics import boundary_hold_fill_250hz, select_50hz_common_grid
n=1078
mask,_=score_eligibility(np.ones(n,bool),np.zeros(n,int),250,.20)
w=np.broadcast_to(np.arange(n)[:,None,None], (n,2,6)).copy()
filled=boundary_hold_fill_250hz(w,mask)
assert np.all(filled[:50]==w[50]) and np.all(filled[-50:]==w[-51])
np.testing.assert_array_equal(filled[mask], w[mask])
grid=select_50hz_common_grid(np.arange(431)/100.,np.arange(n)/250.,mask)
scored=grid['t50'][grid['elig50']]
assert scored.min()>=.20 and scored.max()<=1027/250.
assert grid['n_elig_50hz']==196
"""
    subprocess.run(
        [sys.executable, "-B", "-c", code],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[1] / "src")},
        check=True,
    )
