import builtins
import copy
import json
from pathlib import Path
import pytest
from kineload import ActorSpec, MotionSpec, ExternalLoadSpec, RunConfig, ModuleSpec
from kineload.specs import ConfigurationError
from kineload.registry import (
    default_modules,
    envelope,
    ModuleRegistry,
    Plugin,
    ordered_modules,
)
from kineload.config import apply_overrides, load_config
from kineload.io import write_json, asset, verify
from kineload.provenance import module_config


def actor(**kw):
    return ActorSpec(
        actor_id="local/alice",
        model_mode="template_scaled",
        asset_manifest="/missing/manifest.json",
        **kw
    )


def motion(**kw):
    return MotionSpec(
        "walk",
        "/missing/data.npz",
        "canonical_npz",
        **{"has_head_rotation": True, **kw}
    )


def test_default_mass_and_no_shared_extensions():
    a = actor()
    a.validate()
    assert a.effective_mass_kg == 75.337 and a.mass_source == "template_default"
    a.extensions["x"] = 1
    assert actor().extensions == {}


def test_serialized_config_preserves_virtualenv_interpreter(tmp_path):
    target = tmp_path / "base-python"
    target.write_text("synthetic interpreter fixture")
    entry = tmp_path / "venv" / "bin" / "python"
    entry.parent.mkdir(parents=True)
    entry.symlink_to(target)
    config = RunConfig(actor(), motion()).to_dict()
    config["runtime"]["python"] = "venv/bin/python"
    path = tmp_path / "run.json"
    write_json(path, config)
    restored = load_config(path)
    assert restored.runtime.python == str(entry)


@pytest.mark.parametrize(
    "kw",
    [
        {"mass_kg": -1},
        {"mass_kg": float("nan")},
        {"mass_kg": True},
        {"mass_source": "measured"},
        {"muscle_strength_scale": 1.2},
        {"segment_lengths_override": {"femur": 0}},
    ],
)
def test_invalid_actor(kw):
    with pytest.raises(ConfigurationError):
        actor(**kw).validate()


def test_prebuilt_requires_all_assets():
    a = actor()
    a.model_mode = "prebuilt_assets"
    with pytest.raises(ConfigurationError):
        a.validate()
    a.mk_osim = "mk"
    a.mx_osim = "mx"
    a.canonical_mapping = "map"
    a.validate()


def test_frozen_calibration_does_not_accept_geometry_override():
    a = actor(segment_lengths_override={"femur": 0.4})
    a.model_mode = "calibrate_protocol_d_v2"
    with pytest.raises(ConfigurationError):
        a.validate()


@pytest.mark.parametrize(
    "kind",
    [
        "foot_grf_predicted",
        "hand_wrench_known",
        "object_inertia_mass",
        "seat_contact",
        "custom_wrench",
        "zero_foot",
        "future_load_v3",
    ],
)
def test_open_external_channel_contract(kind):
    a = ExternalLoadSpec("load", kind, wrench_6d=[0, 1, 2, 3, 4, 5])
    assert a.validate() is a


def test_measured_load_requires_source():
    with pytest.raises(ConfigurationError):
        ExternalLoadSpec("x", "foot_grf_measured").validate()
    with pytest.raises(ConfigurationError):
        ExternalLoadSpec("x", "hand_wrench_known", wrench_6d=[1, 2]).validate()


def test_pos2_head_capability_conflict():
    m = motion()
    m.source_format = "pos2"
    with pytest.raises(ConfigurationError):
        m.validate()
    m.has_head_rotation = False
    m.validate()


def test_l4_no_io_even_with_unreadable_assets(monkeypatch):
    # Build the descriptor in memory; the dispatcher must not inspect ANY path.
    p = Plugin("m3_cervical72_v1", "M3", "1", "missing.module:run", needs_head=True)
    s = ModuleSpec(
        p.plugin_id, "M3", config_path="/Grouvel/missing.json", config_sha256="bad"
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("L4 touched filesystem")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(Path, "stat", forbidden)
    monkeypatch.setattr(Path, "resolve", forbidden)
    result = envelope(s, p, motion(has_head_rotation=False))
    assert result["status"] == "not_applicable" and result["applicable"] is False
    assert result["extensions"]["files_opened"] == 0


def test_new_plugin_registration_and_dependency_order():
    r = ModuleRegistry()
    r.register(Plugin("upper", "M4", "2", "thirdparty:execute"))
    r.register(Plugin("hand", "M5", "1", "thirdparty:hand", requires=("upper",)))
    assert [
        s.module_id
        for s in ordered_modules(
            [ModuleSpec("hand", "M5"), ModuleSpec("upper", "M4", "2")], r
        )
    ] == ["upper", "hand"]
    with pytest.raises(ConfigurationError):
        r.register(r.get("upper", "2"))
    with pytest.raises(ConfigurationError):
        ordered_modules([ModuleSpec("hand", "M5")], r)


def test_overrides_are_typed_ordered_and_no_mutation():
    d = {"modules": [{"params_override": {}}]}
    out = apply_overrides(
        d, ["modules.0.params_override.so_hz=10", "modules.0.params_override.so_hz=25"]
    )
    assert (
        out["modules"][0]["params_override"]["so_hz"] == 25
        and d["modules"][0]["params_override"] == {}
    )


def test_json_yaml_equivalence(tmp_path):
    d = RunConfig(actor(), motion()).to_dict()
    p = tmp_path / "a.json"
    p.write_text(json.dumps(d))
    q = tmp_path / "b.yaml"
    import yaml

    q.write_text(yaml.safe_dump(d))
    assert load_config(p).to_dict() == load_config(q).to_dict()


def test_exclusive_artifacts_and_sha(tmp_path):
    p = tmp_path / "artifact.json"
    r = write_json(p, {"x": 2})
    verify(r)
    with pytest.raises(FileExistsError):
        write_json(p, {"x": 3})
    p.write_text("{}")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        verify(r)


def test_frozen_config_override_and_tamper(tmp_path):
    root = "/home/heinrich/MorionGen-k2-handoff"
    p = default_modules().get("m3_cervical72_v1")
    s = ModuleSpec(p.plugin_id, p.family)
    cfg, ref = module_config(p, s, root)
    assert cfg["frozen_solver_parameters"]["w_rhythm"] == 0.05
    s.params_override = {"w_rhythm": 0.02}
    with pytest.raises(ConfigurationError):
        module_config(p, s, root)
    s.params_override = {}
    fake = tmp_path / "frozen.json"
    fake.write_text("{}")
    s.config_path = str(fake)
    with pytest.raises(ValueError):
        module_config(p, s, root)


def test_worker_limits_and_unique_ids():
    c = RunConfig(actor(), motion())
    c.runtime.workers = 5
    with pytest.raises(ConfigurationError):
        c.validate()
    c.runtime.workers = 1
    c.modules.append(c.modules[0])
    with pytest.raises(ConfigurationError):
        c.validate()
