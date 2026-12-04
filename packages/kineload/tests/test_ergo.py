import importlib.util
from pathlib import Path

import numpy as np
import pytest

from kineload.backends.ergo import geometry, neck_angles
from kineload.backends.ergo_rules import frame_class, load_inputs, score_interval
from kineload.io import read_json, verify
from kineload.registry import default_modules, Plugin
from kineload.specs import (
    ActorSpec,
    MotionSpec,
    RunConfig,
    ModuleSpec,
    ExternalLoadSpec,
    ConfigurationError,
)

ROOT = Path("/home/heinrich/MorionGen-protocold-v2")


@pytest.fixture(scope="module")
def frozen():
    path = ROOT / "utils/motiogen/ergonomics.py"
    verify(
        {
            "path": str(path),
            "sha256": "810e6158f87d83e1d9ffb6aae912e37551e0473d203cb3ebd04c9d3f707019d1",
        }
    )
    spec = importlib.util.spec_from_file_location("frozen_ergo_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def complete_inputs():
    return dict(
        upper_arm_flexion_deg=0,
        elbow_flexion_deg=90,
        wrist_flexion_deg=0,
        wrist_deviated=0,
        wrist_deviated_or_twisted=0,
        wrist_twist_score=1,
        neck_flexion_deg=0,
        neck_twisted=0,
        neck_side_bent=0,
        trunk_flexion_deg=0,
        trunk_twisted=0,
        trunk_side_bent=0,
        shoulder_raised=0,
        arm_abducted_or_rotated=0,
        arm_supported=0,
        forearm_across_midline_or_outside=0,
        trunk_supported_seated=0,
        legs_score=1,
        leg_support_score=1,
        seated=0,
        knee_flexion_deg=0,
        muscle_use_a=0,
        muscle_use_b=0,
        load_score_a=0,
        load_score_b=0,
        load_score=0,
        coupling_score=0,
        static_over_minute=0,
        repeated_small_range_over4_per_minute=0,
        rapid_change_or_unstable=0,
    )


@pytest.mark.parametrize("threshold", [4, 5])
def test_classification_boundaries_and_unmeasurable(threshold):
    assert frame_class([threshold, threshold], True, threshold) == "certain_risk"
    assert frame_class([1, threshold], True, threshold) == "indeterminate"
    assert frame_class([1, threshold - 1], True, threshold) == "certain_acceptable"
    assert frame_class([None, None], False, threshold) == "unmeasurable"


@pytest.mark.parametrize("method", ["RULA", "REBA"])
def test_unknown_neck_wrist_expands_frozen_interval(frozen, method):
    known = complete_inputs()
    neutral, _ = score_interval(known, method, 89.5, frozen.score)
    partial = {k: v for k, v in known.items() if not k.startswith(("neck_", "wrist_"))}
    interval, missing = score_interval(partial, method, 89.5, frozen.score)
    assert interval[0] <= neutral[0] and interval[1] > neutral[1]
    assert "neck_flexion_deg" in missing and "wrist_flexion_deg" in missing
    assert interval == frozen.score(partial, method)["score_range"]


@pytest.mark.parametrize("method", ["RULA", "REBA"])
def test_upper_arm_clipping_union_matches_frozen_scores(frozen, method):
    inp = {**complete_inputs(), "upper_arm_flexion_deg": 89.5}
    actual, _ = score_interval(inp, method, 89.5, frozen.score)
    values = set()
    for angle in (90, 91):
        values.update(
            frozen.score({**inp, "upper_arm_flexion_deg": angle}, method)[
                "possible_scores"
            ]
        )
    assert actual == [min(values), max(values)]


def test_pos2_neck_is_unknown_even_with_finite_fitted_rotation():
    transforms = np.tile(np.eye(4), (3, 15, 1, 1))
    valid = np.ones((3, 15), bool)
    neck, observed = neck_angles(transforms, valid, False)
    assert not observed.any() and np.isnan(neck).all()
    valid[:, 2] = False
    neck, observed = neck_angles(transforms, valid, True)
    assert not observed.any() and np.isnan(neck).all()


def test_observed_canonical_neck_angle_sign():
    transforms = np.tile(np.eye(4), (1, 15, 1, 1))
    a = np.radians(-30)
    transforms[0, 2, :3, :3] = [
        [np.cos(a), -np.sin(a), 0],
        [np.sin(a), np.cos(a), 0],
        [0, 0, 1],
    ]
    neck, observed = neck_angles(transforms, np.ones((1, 15), bool), True)
    assert observed[0]
    np.testing.assert_allclose(neck, [[30, 0, 0]], atol=1e-12)


def test_protocol_d_geometry_uses_acromial_joints_without_neck_marker():
    class FakeFK:
        free = []
        index = {}
        joints = [
            {"name": name, "parent": parent, "tp": np.array(point)}
            for name, parent, point in [
                ("acromial_l", "torso", [0, 0, -0.2]),
                ("acromial_r", "torso", [0, 0, 0.2]),
                ("hip_l", "pelvis", [0, 0, -0.1]),
                ("hip_r", "pelvis", [0, 0, 0.1]),
            ]
        ]

        def forward(self, _):
            return {b: np.eye(3)[None] for b in ("pelvis", "torso")}, {
                "pelvis": np.array([[0, 0, 0]]),
                "torso": np.array([[0.2, 1, 0]]),
            }

    trunk, good, _, _ = geometry(FakeFK(), np.empty((1, 0)))
    assert good[0]
    np.testing.assert_allclose(trunk, [[np.degrees(np.arctan(0.2)), 0]])


@pytest.mark.parametrize(
    "mass,rula,reba",
    [
        (1.99, [0, 1, 2, 3], [0, 1]),
        (2, [1, 2, 3], [0, 1]),
        (5, [1, 2, 3], [1, 2]),
        (10, [1, 2, 3], [1, 2]),
        (10.01, [3], [2, 3]),
    ],
)
def test_explicit_object_mass_and_uncertain_modifiers(mass, rula, reba):
    inputs, receipt = load_inputs(
        [
            {
                "load_id": "object",
                "kind": "object_inertia_mass",
                "constant_mass_kg": mass,
            }
        ],
        "ground_only",
    )
    assert inputs["load_score_a"] == rula and inputs["load_score"] == reba
    assert receipt["mass_kg"] == mass and "shock" in receipt["unknown_modifiers"]


def test_load_unknown_and_known_zero_are_distinct():
    zero, rz = load_inputs([], "ground_only")
    unknown, ru = load_inputs([], "unknown")
    wrench, rw = load_inputs(
        [{"kind": "hand_wrench_known", "wrench_6d": [0, 98.0665, 0, 0, 0, 0]}],
        "ground_only",
    )
    assert zero["load_score"] == [0] and rz["mass_kg"] == 0
    assert unknown["load_score"] == wrench["load_score"] == [0, 1, 2, 3]
    assert ru["mass_kg"] is None and rw["mass_kg"] is None


def test_plugin_registration_and_frozen_parameters():
    plugin = default_modules().get("ergo_rula_reba_v1")
    assert plugin.family == "ERGO" and plugin.version == "1"
    assert plugin.requires == ("kinematics",) and plugin.uses_load_declarations
    spec = ModuleSpec(plugin.plugin_id, "ERGO")
    cfg, ref = plugin.validate_config(spec, ROOT)
    assert any(r.get("id") == "r3" for r in cfg["revisions"])
    spec.params_override = {"missing_dof_policy": "neutral"}
    with pytest.raises(ConfigurationError):
        plugin.validate_config(spec, ROOT)


def test_ergo_does_not_depend_on_unsupported_X_or_muscle_gate(tmp_path, monkeypatch):
    import kineload.supervisor as s

    cfg = RunConfig(
        ActorSpec("fixture", model_mode="template_scaled", asset_manifest="/missing"),
        MotionSpec("pose", "/missing", "pos2", False),
    )
    cfg.modules.append(ModuleSpec("ergo_rula_reba_v1", "ERGO"))
    cfg.x.external_loads = [
        ExternalLoadSpec("hand", "hand_wrench_known", constant_mass_kg=12)
    ]
    cfg.runtime.unsupported_load_policy = "record"
    cfg.modules[2].config_path = "/unavailable/m3-config.json"
    stats = {"memory_peak": "1", "memory_max": "6000000000", "memory_swap_max": "0"}
    monkeypatch.setattr(s, "require_budget", lambda: stats)
    monkeypatch.setattr(s, "cgroup_stats", lambda: stats)
    monkeypatch.setattr(Plugin, "validate_config", lambda *a: ({}, None))
    monkeypatch.setattr("kineload.audit.audit_run", lambda _: {"passed": True})
    (tmp_path / "logs").mkdir()

    def execute(job, out):
        if job["name"] == "kinematics":
            return {"status": "ok", "data": {"input_sha256": "fixture"}}
        assert job["name"] == "ergo_rula_reba_v1"
        _, receipt = load_inputs(job["config"]["x"]["external_loads"], "ground_only")
        return {
            "status": "ok",
            "data": {
                "metrics": {"valid_frame_coverage": 1.0},
                "gate": {"passed": True, "criteria": {}},
                "extensions": {"load_assumptions": receipt},
            },
        }

    monkeypatch.setattr(s, "execute_job", execute)
    assert s.execute(cfg.to_dict(), tmp_path) == 0
    results = read_json(tmp_path / "run_ledger.json")["modules"]
    assert results["m1_lower80_v1"]["status"] == "unsupported_load_type"
    assert results["m2_lumbar324_v1"]["status"] == "unsupported_load_type"
    assert results["m3_cervical72_v1"]["extensions"]["files_opened"] == 0
    ergo = results["ergo_rula_reba_v1"]
    assert ergo["status"] == "ok" and ergo["x_kernel_ref"] is None
    assert ergo["extensions"]["plugin"]["load_assumptions"]["mass_kg"] == 12
