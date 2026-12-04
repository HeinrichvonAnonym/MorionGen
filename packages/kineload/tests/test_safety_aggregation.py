import copy
import json
import os
import subprocess
import sys
from pathlib import Path
import pytest
from kineload.security import deny_name, checked_path, ForbiddenPath
from kineload.ledger import aggregate_ledgers
from kineload.io import write_json
from kineload.registry import Plugin, envelope
from kineload import MotionSpec, ModuleSpec


@pytest.mark.parametrize(
    "name",
    [
        "/data/Grouvel/a.npz",
        "/data/LAAS/raw",
        "/data/GrandChallenge/x",
        "/data/OrthoLoad/x",
        "/data/benchmark_8/heldout/ardy.npz",
        "/data/andy/5124/raw",
        "/data/andy__909/raw",
        "/data/Participant_2193.csv",
        "/data/andy/8524/run",
        "/data/subject4/STSweakLegs1",
        "/data/andy/5319/S2T2",
        "/data/han/s005/forces",
        "/data/LAAS/../safe",
        "archive.zip!/Grouvel/file",
    ],
)
def test_sealed_denial_precedes_metadata(monkeypatch, name):
    def fail(*a, **kw):
        raise AssertionError("metadata lookup before denial")

    monkeypatch.setattr("kineload.security._LSTAT", fail)
    with pytest.raises(ForbiddenPath):
        checked_path(name)


def test_symlink_alias_denied_before_target_metadata(tmp_path, monkeypatch):
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path / "Grouvel" / "absent")
    import kineload.security as s

    original = s._LSTAT

    def check(path):
        assert "Grouvel" not in path
        return original(path)

    monkeypatch.setattr(s, "_LSTAT", check)
    with pytest.raises(ForbiddenPath):
        checked_path(alias)


def test_allowed_symlink_and_cycle(tmp_path):
    p = tmp_path / "data"
    p.write_text("x")
    a = tmp_path / "alias"
    a.symlink_to(p)
    assert checked_path(a) == p
    a.unlink()
    a.symlink_to(a)
    with pytest.raises(ForbiddenPath):
        checked_path(a)


def test_write_guard_in_child(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    bad = tmp_path / "other"
    code = """from kineload.security import install_guard
from pathlib import Path
import sys
out=Path(sys.argv[1]); install_guard(out,out/'audit.jsonl')
(out/'ok.txt').write_text('ok')
try:Path(sys.argv[2]).write_text('forbidden')
except PermissionError:pass
else:raise AssertionError('escaped write boundary')
"""
    subprocess.run(
        [sys.executable, "-B", "-c", code, str(out), str(bad)],
        check=True,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[1] / "src")},
    )
    assert not bad.exists() and (out / "ok.txt").read_text() == "ok"


def ledger(
    run="one",
    version="1",
    gate=True,
    status="ok",
    value=10.0,
    support="ground_only",
    xversion="1",
    fingerprint="f",
):
    p = Plugin("custom", "M4", version, "unused:run")
    m = envelope(
        ModuleSpec("custom", "M4", version),
        p,
        MotionSpec("m", "p", "canonical_npz", True),
        status,
    )
    m["gate"]["passed"] = gate
    m["metrics"] = {
        "all_eligible": {"load": value},
        "gate_passing": {"load": value} if gate else {},
    }
    m["x_kernel_ref"] = {"kernel": "x_j_v1", "version": xversion}
    m["extensions"] = {"config_fingerprint": fingerprint, "metric_units": {"load": "N"}}
    return {
        "schema_version": "kineload-run-ledger-v1",
        "run_id": run,
        "modules": {"custom": m},
        "motion": {
            "impact_regime": "routine",
            "support_regime": support,
            "source_format": "rot6",
        },
    }


def aggregate(tmp_path, *rows):
    paths = []
    for i, row in enumerate(rows):
        p = tmp_path / f"{i}.json"
        write_json(p, row)
        paths.append(p)
    return aggregate_ledgers(paths)


def test_dual_denominator_and_failed_gate(tmp_path):
    a = aggregate(tmp_path, ledger(), ledger("two", gate=False, value=30.0))["groups"][
        0
    ]
    assert a["gate_rate"] == 0.5 and a["metrics"]["all_eligible"]["load"] == {
        "n": 2,
        "mean": 20.0,
        "median": 20.0,
    }
    assert a["metrics"]["gate_passing"]["load"]["mean"] == 10.0


@pytest.mark.parametrize(
    "changes",
    [
        {"version": "2"},
        {"support": "unmeasured_external_support"},
        {"xversion": "2"},
        {"fingerprint": "different"},
    ],
)
def test_versions_and_strata_never_mix(tmp_path, changes):
    assert len(aggregate(tmp_path, ledger(), ledger("two", **changes))["groups"]) == 2


def test_duplicate_identity_and_conflict(tmp_path):
    assert aggregate(tmp_path, ledger(), ledger())["unique_runs"] == 1
    with pytest.raises(ValueError, match="conflicting"):
        aggregate_ledgers(
            [
                write_json(tmp_path / "a.json", ledger())["path"],
                write_json(tmp_path / "b.json", ledger(value=11.0))["path"],
            ]
        )


def test_missing_and_nonapplicable_not_zero(tmp_path):
    a = ledger()
    b = ledger("two", value=None, status="failed", gate=False)
    c = ledger("three", value=None, status="not_applicable", gate=False)
    c["modules"]["custom"]["applicable"] = False
    g = aggregate(tmp_path, a, b, c)["groups"][0]
    assert (
        g["applicable_denominator"] == 2
        and g["gate_rate"] == 0.5
        and g["metrics"]["all_eligible"]["load"]["n"] == 1
    )
