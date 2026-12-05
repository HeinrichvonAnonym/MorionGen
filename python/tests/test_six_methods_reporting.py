from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_six_methods import inspect_trace
from report_six_methods import LAYERS, aggregate, stage_outcomes


def test_gate_failure_retained_and_empty_strata():
    def row(value, passed):
        statuses = {
            k: {"status": "ok", "applicable": True, "gate_passed": None} for k in LAYERS
        }
        statuses["M1"]["gate_passed"] = passed
        return {"values": {"physical": value}, "complete": True, "stages": statuses}

    result = aggregate([row(2, False), row(4, True), row(None, True)], ["physical"])
    assert result["metrics"]["physical"] == dict(
        roster_n=3,
        finite_n=2,
        missing_n=1,
        missing_by_reason={"no_finite_value": 1},
        p25=2.5,
        median=3,
        p75=3.5,
        p95=3.9,
        maximum=4,
    )
    assert result["stages"]["M1"]["passed_per_applicable"] == 2 / 3
    assert result["stages"]["K"]["passed_per_applicable"] is None
    assert aggregate([], ["physical"])["metrics"]["physical"]["median"] is None


def test_unsupported_and_pos2_status():
    ledger = dict(
        stages={}, external_loads={"unsupported": ["carried object"]}, modules={}
    )
    ledger["modules"][LAYERS["M3"]] = dict(
        status="not_applicable",
        applicable=False,
        gate={"passed": False, "criteria": {}},
    )
    stages = stage_outcomes(ledger, {"has_head_rotation": False})
    assert stages["X"]["status"] == "unsupported_load_type"
    assert stages["M3"]["gate_passed"] is None
    assert stages["M3"]["emitted_gate_passed"] is False


def test_trace_relative_paths_resumed_opens_and_completeness(tmp_path):
    trace = tmp_path / "stage.trace"
    lines = [
        '318 execve("/usr/bin/python", ["python", "-m", "kineload.worker"], 0x0) = 0',
        '318 openat(AT_FDCWD</media/inputs>, "registered.npz", O_RDONLY <unfinished ...>',
        "318 <... openat resumed>) = 4</media/inputs/registered.npz>",
        '318 openat(3</media/inputs>, "other.npz", O_RDONLY) = 4</media/inputs/other.npz>',
        '318 openat(AT_FDCWD</>, "andy/5124/file", O_RDONLY) = -1 ENOENT (No such file or directory)',
        "318 +++ exited with 0 +++",
    ]
    trace.write_text("\n".join(lines) + "\n")
    allowed = {"/media/inputs/registered.npz"}
    audit = inspect_trace(trace, allowed, tmp_path, [])
    assert audit["open_calls"] == 3
    assert audit["successful_opens"] == 2
    assert {v[1] for v in audit["violations"]} == {
        "/media/inputs/other.npz",
        "/andy/5124/file",
    }
    trace.write_text("\n".join(lines[:-1]))
    with pytest.raises(ValueError, match="incomplete"):
        inspect_trace(trace, allowed, tmp_path, [])


def test_relaunch_preserves_completed_stage(tmp_path, monkeypatch):
    import json
    import run_six_methods

    monkeypatch.setattr(run_six_methods, "OUT", tmp_path)
    jobs = tmp_path / "runs/example/001/jobs"
    jobs.mkdir(parents=True)
    (jobs / "kinematics.result.json").write_text(json.dumps({"status": "ok"}))
    with pytest.raises(RuntimeError, match="already has a scientific receipt"):
        run_six_methods.one("example", tmp_path, "digest")
    assert sorted(p.name for p in jobs.parent.parent.iterdir()) == ["001"]
