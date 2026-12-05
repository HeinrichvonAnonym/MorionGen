"""Synthetic regressions for the sealed Gate 1 harness."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import benchmark_8baselines_phase0 as bench


def test_variant_identity_and_denominators():
    variants = bench.variants("primal")
    assert len(set(variants)) == 8
    assert sum(bench.policy("primal", v)["contact_regime"] == "no_declared_floor" for v in variants) == 4
    assert bench.variants("dart") == [None]


def test_binding_is_unique():
    assert bench.selected_run([]) == (None, "missing_generation")
    assert bench.selected_run([({}, {}), ({}, {})]) == (None, "ambiguous_binding")
    assert bench.selected_run([({}, {"status": "failed"})]) == (None, "missing_generation")


def test_failed_unstable_and_missing_retained():
    clips = [dict(clip_id=k, method="dart", **bench.policy("dart", None)) for k in "abc"]
    rows = bench.outcome_rows(clips, [dict(clip_id="a", status="ok", gate_passed=False, metrics={"peak": 9}),
                                     dict(clip_id="b", status="failed", gate_passed=None)])
    assert [r["status"] for r in rows] == ["ok", "failed", "missing"]
    assert rows[0]["metrics"] == {"peak": 9}
    assert rows[0]["gate_passed"] is False
    with pytest.raises(ValueError, match="duplicate"):
        bench.outcome_rows(clips, [rows[0], rows[0]])
    with pytest.raises(ValueError, match="unregistered"):
        bench.outcome_rows([], [rows[0]])


@pytest.mark.parametrize("method", ["motionlcm", "omnicontrol"])
def test_pos2_m3(method):
    clip = dict(clip_id="a", method=method, **bench.policy(method, None))
    with pytest.raises(ValueError, match="M3"):
        bench.outcome_rows([clip], [dict(clip_id="a", m3_status="ok")])


def test_external_support():
    clip = dict(clip_id="a", method="chois", **bench.policy("chois", None))
    with pytest.raises(ValueError, match="support"):
        bench.outcome_rows([clip], [dict(clip_id="a", x_status="ok")])
    assert bench.outcome_rows([clip], [dict(clip_id="a", x_status="unsupported_load_type")])[0]["contact_regime"] == "object_carry"


def test_hash_and_missing_sidecar(tmp_path):
    p = tmp_path / "motion.npz"
    np.savez(p, joints=np.full((7, 22, 3), np.nan), joint_names=np.arange(22), fps=20.)
    clip = bench.inspect_clip("dart", tmp_path, None)
    assert clip["generated"] and clip["frames"] == 7
    assert clip["missing_files"] == ["smplx_params.npz"]
    reference = bench.ref(p)
    p.write_bytes(b"altered")
    with pytest.raises(ValueError, match="SHA-256"):
        bench.verify(reference)


def test_inventory_clock_and_summary(tmp_path):
    np.savez(tmp_path / "motion.npz", joints=np.zeros((8, 22, 3)), joint_names=np.arange(22), fps=20.)
    clip = dict(method="motionlcm", seed=24, task=1, condition=0, paraphrase=4, text_level="neutral",
                generation_attempts=[{}, {}], **bench.policy("motionlcm", None),
                **bench.inspect_clip("motionlcm", tmp_path, None))
    s = bench.summarize([clip])
    assert (s["motionlcm"]["frames"], s["motionlcm"]["seconds"], s["motionlcm"]["extra_attempts"]) == (8, .4, 1)
    assert s["ardy"]["expected"] == 0


@pytest.mark.parametrize("path", ["andy/5124", "andy/909", "participant_2193", "andy/8524",
                                  "andy__5319/S2T2", "opencap/subject4/STSweakLegs1", "opencap/subject11/squatsAsym1"])
def test_forbidden_trace_including_unsuccessful_open(tmp_path, path):
    trace = tmp_path / "audit.trace"
    trace.write_text(f'openat(AT_FDCWD, "/fixture/{path}/x", O_RDONLY) = -1 ENOENT\n')
    with pytest.raises(ValueError, match="forbidden pathname"):
        bench.audit_trace(trace)
