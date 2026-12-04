import copy
import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest
from kineload.backends.inputs import decode, validate
from kineload.runtime import sandbox_command, THREAD_ENV, environment
from kineload.audit import audit_run
from kineload.specs import RunConfig, ActorSpec, MotionSpec, ModuleSpec
from kineload.registry import Plugin, ModuleRegistry
from kineload.io import read_json


def canonical(n=20):
    return {
        "time": np.arange(n) / 50.0,
        "frames": np.tile(np.eye(4), (n, 15, 1, 1)),
        "position_valid": np.ones((n, 15), bool),
        "rotation_valid": np.ones((n, 15), bool),
    }


def test_canonical_decoder_axis_and_masks(tmp_path):
    z = canonical()
    z["frames"][:, :, 2, 3] = 1
    z["rotation_valid"][:, 2] = False
    p = tmp_path / "m.npz"
    np.savez(p, **z)
    m = {
        "source_format": "canonical_npz",
        "source_path": str(p),
        "up_axis": "Z",
        "has_head_rotation": False,
    }
    a = decode(m)
    assert np.all(a["frames"][:, :, 1, 3] == 1) and not a["rotation_valid"][:, 2].any()


@pytest.mark.parametrize(
    "change", ["duplicate_time", "bad_rotation", "bad_shape", "nonfinite_observation"]
)
def test_invalid_observations_rejected(change):
    z = canonical()
    if change == "duplicate_time":
        z["time"][1] = 0
    elif change == "bad_rotation":
        z["frames"][0, 0, 0, 0] = 2
    elif change == "bad_shape":
        z["rotation_valid"] = z["rotation_valid"][:, :3]
    else:
        z["frames"][0, 0, 0, 3] = np.nan
    with pytest.raises(ValueError):
        validate(z, {"has_head_rotation": True})


def test_unobserved_nan_is_not_promoted():
    z = canonical()
    z["rotation_valid"][:, 2] = False
    z["frames"][:, 2, :3, :3] = np.nan
    validate(z, {"has_head_rotation": False})
    assert not z["rotation_valid"][:, 2].any()


def test_thread_environment_overrides_host(tmp_path, monkeypatch):
    for k in THREAD_ENV:
        monkeypatch.setenv(k, "32")
    env = environment(tmp_path)
    assert all(env[k] == "1" for k in THREAD_ENV)


def test_native_read_isolation(tmp_path):
    # Native /bin/cat cannot open an undeclared synthetic input despite host access.
    secret = tmp_path / "unlisted.txt"
    secret.write_text("fixture")
    out = tmp_path / "out"
    out.mkdir()
    (out / "tmp").mkdir()
    cfg = RunConfig(
        ActorSpec("a", model_mode="template_scaled", asset_manifest="/missing"),
        MotionSpec("m", "/missing", "canonical_npz", True),
    ).to_dict()
    job = {"name": "read-test", "source": "akx", "config": cfg}
    cmd = sandbox_command(job, out / "unused.json", out)
    cmd = cmd[: cmd.index(cfg["runtime"]["python"])] + ["/bin/cat", str(secret)]
    r = subprocess.run(cmd, capture_output=True)
    assert r.returncode != 0 and b"fixture" not in r.stdout


def test_syscall_audit_includes_native_paths(tmp_path):
    (tmp_path / "logs").mkdir()
    p = tmp_path / "logs" / "native.trace"
    p.write_text('12 openat(AT_FDCWD, "/data/Grouvel/file", O_RDONLY) = -1 EACCES\n')
    a = audit_run(tmp_path)
    assert not a["passed"] and len(a["sealed_path_syscalls"]) == 1


def test_l4_supervisor_does_not_check_module_assets(tmp_path, monkeypatch):
    import kineload.supervisor as s

    cfg = RunConfig(
        ActorSpec("a", model_mode="template_scaled", asset_manifest="/missing"),
        MotionSpec("m", "/missing", "canonical_npz", False),
    )
    cfg.x.enabled = False
    cfg.modules = [ModuleSpec("m3_cervical72_v1", "M3", config_path="/Grouvel/missing")]
    (tmp_path / "logs").mkdir()
    stats = {"memory_peak": "1", "memory_max": "6000000000", "memory_swap_max": "0"}
    monkeypatch.setattr(s, "require_budget", lambda: stats)
    monkeypatch.setattr(s, "cgroup_stats", lambda: stats)

    def fail(*a, **kw):
        raise AssertionError("M3 module configuration or execution reached")

    monkeypatch.setattr(Plugin, "validate_config", fail)
    monkeypatch.setattr(s, "execute_job", fail)
    assert s.execute(cfg.to_dict(), tmp_path) == 0
    d = read_json(tmp_path / "run_ledger.json")
    m = d["modules"]["m3_cervical72_v1"]
    assert (
        m["status"] == "not_applicable"
        and m["extensions"]["files_opened"] == 0
        and d["motion"]["input_sha256"] is None
    )


def test_new_module_runs_without_runner_changes(tmp_path, monkeypatch):
    import kineload.supervisor as s

    class NewPlugin(Plugin):
        def validate_config(self, spec, root):
            return {}, None

    p = NewPlugin("m4_fixture", "M4", "2", "custom:run")
    registry = ModuleRegistry()
    registry.register(p)
    cfg = RunConfig(
        ActorSpec("a", model_mode="template_scaled", asset_manifest="/missing"),
        MotionSpec("m", "/missing", "canonical_npz", True),
    )
    cfg.x.enabled = False
    cfg.modules = [ModuleSpec("m4_fixture", "M4", "2")]
    (tmp_path / "logs").mkdir()
    stats = {"memory_peak": "1", "memory_max": "6000000000", "memory_swap_max": "0"}
    monkeypatch.setattr(s, "require_budget", lambda: stats)
    monkeypatch.setattr(s, "cgroup_stats", lambda: stats)
    monkeypatch.setattr(s, "default_modules", lambda: registry)
    monkeypatch.setattr("kineload.audit.audit_run", lambda p: {"passed": True})

    def execute(job, out):
        if job["name"] == "kinematics":
            return {"status": "ok", "data": {"input_sha256": "abc"}}
        return {
            "status": "ok",
            "data": {
                "metrics": {"novel_metric": 4.0},
                "gate": {"passed": True, "criteria": {"novel": True}},
                "artifacts": {},
            },
            "access": {"opens": 1},
        }

    monkeypatch.setattr(s, "execute_job", execute)
    assert s.execute(cfg.to_dict(), tmp_path) == 0
    d = read_json(tmp_path / "run_ledger.json")
    assert d["modules"]["m4_fixture"]["metrics"]["gate_passing"]["novel_metric"] == 4.0
