"""Lazy plugin descriptors: discovery and applicability never import OpenSim."""

from dataclasses import dataclass, field
from importlib.metadata import entry_points
from .specs import ConfigurationError


@dataclass(frozen=True)
class Plugin:
    plugin_id: str
    family: str
    version: str
    backend: str
    source: str = "m"
    requires: tuple[str, ...] = ("kinematics",)
    config_name: str | None = None
    expected_config_sha256: str | None = None
    needs_head: bool = False
    heavy: bool = False
    capabilities: tuple[str, ...] = ()
    prepare_backend: str | None = None
    prepare_source: str = "akx"
    frozen_params: dict | None = None
    uses_load_declarations: bool = False

    def validate_x(self, spec):
        if self.frozen_params is not None and any(
            k not in self.frozen_params or self.frozen_params[k] != v
            for k, v in spec.params.items()
        ):
            raise ConfigurationError("frozen X parameter override")

    def resolve_loads(self, spec):
        from dataclasses import asdict

        return [asdict(load) for load in spec.external_loads]

    def validate_config(self, spec, root):
        from .provenance import module_config

        return module_config(self, spec, root)

    def applicable(self, motion):
        if self.needs_head and not motion.has_head_rotation:
            return False, "Contract L4: has_head_rotation=False"
        return True, None

    def describe(self):
        from dataclasses import asdict

        return asdict(self)


class FootV1Plugin(Plugin):
    def validate_x(self, spec):
        super().validate_x(spec)
        if spec.edge_trim_seconds != 0.20:
            raise ConfigurationError("frozen X v1 edge_trim_seconds must be 0.20")

    def resolve_loads(self, spec):
        loads = super().resolve_loads(spec)
        foot_kinds = ("foot_grf_predicted", "foot_grf_measured")
        if spec.enabled and not any(l["kind"] in foot_kinds for l in loads):
            from .specs import ExternalLoadSpec
            from dataclasses import asdict

            loads.append(
                asdict(
                    ExternalLoadSpec(
                        "__default_predicted_feet",
                        "foot_grf_predicted",
                        target_bodies=["calcn_l", "calcn_r"],
                        params={"moment_origin": "world_origin"},
                    )
                )
            )
        feet = [l for l in loads if l["kind"] in foot_kinds]
        if len(feet) > 1:
            raise ConfigurationError(
                "v1 accepts one bilateral predicted or measured foot channel"
            )
        for load in feet:
            if not load["target_bodies"]:
                load["target_bodies"] = ["calcn_l", "calcn_r"]
            if (
                load["target_bodies"] != ["calcn_l", "calcn_r"]
                or load["frame"] != "ground"
                or load["constant_mass_kg"] is not None
                or load["wrench_6d"] is not None
            ):
                raise ConfigurationError(
                    "v1 foot channels require calcn_l/r ground-frame time series"
                )
            if (
                set(load["params"]) - {"moment_origin"}
                or load["params"].get("moment_origin", "world_origin") != "world_origin"
            ):
                raise ConfigurationError("unsupported v1 foot params")
        zeros = [l for l in loads if l["kind"] == "zero_foot"]
        if len(zeros) > 1 or any(
            l["source_path"]
            or l["constant_mass_kg"] is not None
            or l["wrench_6d"] is not None
            or l["params"]
            for l in zeros
        ):
            raise ConfigurationError("zero_foot is the parameter-free M2 ablation")
        if len({l["load_id"] for l in loads}) != len(loads):
            raise ConfigurationError("duplicate resolved load_id")
        return loads


class ErgoPlugin(Plugin):
    def validate_config(self, spec, root):
        from pathlib import Path
        from .io import read_ref

        expected = self.expected_config_sha256
        if spec.config_sha256 not in (None, expected):
            raise ConfigurationError("frozen ERGO configuration SHA cannot change")
        if any(
            self.frozen_params.get(k) != v or k not in self.frozen_params
            for k, v in spec.params_override.items()
        ):
            raise ConfigurationError("frozen ERGO scientific parameter override")
        ref = {
            "path": spec.config_path or str(Path(root) / "config" / self.config_name),
            "sha256": expected,
        }
        return read_ref(ref), ref


class Registry:
    group = ""

    def __init__(self):
        self._plugins = {}

    def register(self, plugin):
        key = (plugin.plugin_id, plugin.version)
        if key in self._plugins:
            raise ConfigurationError("duplicate plugin " + str(key))
        self._plugins[key] = plugin
        return plugin

    def get(self, name, version="1"):
        try:
            return self._plugins[(name, version)]
        except KeyError:
            raise ConfigurationError("unknown plugin " + str((name, version))) from None

    def discover(self):
        for ep in entry_points(group=self.group):
            ep.load()(self)
        return self

    def describe(self):
        return [p.describe() for p in self._plugins.values()]


class ModuleRegistry(Registry):
    group = "kineload.modules"


class XRegistry(Registry):
    group = "kineload.x_kernels"


class InputAdapterRegistry(Registry):
    group = "kineload.input_adapters"


def default_modules():
    r = ModuleRegistry()
    r.register(
        Plugin(
            "m1_lower80_v1",
            "M1",
            "1",
            "kineload.backends.carbon:m1",
            requires=("kinematics", "x"),
            config_name="m1_opencap_frozen_config_v1.json",
            expected_config_sha256="5678a338f4c3c327fdd74588bf365ffa0a87fb8fe31ee29ed1892c4d7e22d896",
            prepare_backend="kineload.backends.compat:m1",
            capabilities=("foot_grf_predicted", "foot_grf_measured", "zero_foot"),
        )
    )
    r.register(
        Plugin(
            "m2_lumbar324_v1",
            "M2",
            "1",
            "kineload.backends.carbon:m2",
            requires=("kinematics", "x"),
            config_name="m2_fbls_frozen_config_v1.json",
            expected_config_sha256="0e8d50339b2dbc0728ac8d17141caca8d3c42fc0c629cf1834f91d45226d5bd6",
            heavy=True,
            prepare_backend="kineload.backends.compat:m2",
            capabilities=("foot_grf_predicted", "foot_grf_measured", "zero_foot"),
        )
    )
    r.register(
        Plugin(
            "m3_cervical72_v1",
            "M3",
            "1",
            "kineload.backends.carbon:m3",
            config_name="m3_hyoid_frozen_config_v1.json",
            expected_config_sha256="5e7b9fed06ea06b9ce2504dc3ecdb8b5e0bf9c404334b087f83061c6628cc046",
            needs_head=True,
            prepare_backend="kineload.backends.compat:m3",
        )
    )
    r.register(
        ErgoPlugin(
            "ergo_rula_reba_v1",
            "ERGO",
            "1",
            "kineload.backends.ergo:run",
            source="akx",
            requires=("kinematics",),
            uses_load_declarations=True,
            config_name="ergo_rula_reba_20261105.json",
            expected_config_sha256="c807553bc3a867af5fe3557c790f6b3acbbc75f53cc893b35e06c94f18c60cbd",
            frozen_params={
                "revision": "r3",
                "missing_dof_policy": "unknown_interval",
                "sampling": "every_native_K_frame",
                "dimension_gating": "independent",
            },
        )
    )
    return r.discover()


def default_x():
    r = XRegistry()
    r.register(
        FootV1Plugin(
            "x_j_v1",
            "X",
            "1",
            "kineload.backends.akx:x",
            source="akx",
            capabilities=("foot_grf_predicted", "foot_grf_measured", "zero_foot"),
            frozen_params={
                "family": "minimum_joint_moment_temporal",
                "weight": 0.0001,
                "lowpass_hz": 10.0,
                "mu": 0.8,
                "f_floor": 0.005,
            },
        )
    )
    return r.discover()


def default_inputs():
    r = InputAdapterRegistry()
    for n in ("canonical_npz", "rot6", "pos2", "c3d"):
        r.register(
            Plugin(n, "input", "1", "kineload.backends.inputs:decode", source="akx")
        )
    return r.discover()


def ordered_modules(specs, registry):
    todo = {s.module_id: s for s in specs}
    done = {"actor", "kinematics", "x"}
    result = []
    while todo:
        ready = [
            s
            for s in todo.values()
            if (set(s.depends_on) | set(registry.get(s.module_id, s.version).requires))
            <= done
        ]
        if not ready:
            raise ConfigurationError(
                "missing or cyclic module dependencies: " + ",".join(todo)
            )
        for s in ready:
            result.append(s)
            done.add(s.module_id)
            del todo[s.module_id]
    return result


def envelope(spec, plugin, motion, status="skipped", reason=None):
    applicable, why = plugin.applicable(motion)
    if not applicable:
        status, reason = "not_applicable", why
    return dict(
        module_id=spec.module_id,
        family=plugin.family,
        version=plugin.version,
        x_kernel_ref=None,
        applicable=applicable,
        status=status,
        reason=reason,
        gate={"gate_name": plugin.family + "-Valid", "passed": False, "criteria": {}},
        metrics={"all_eligible": {}, "gate_passing": {}},
        noise_floor_ref={
            "sigma_conv": None,
            "mdd_95": None,
            "unit": None,
            "source_config_sha256": None,
        },
        artifacts={},
        extensions=(
            {
                "files_opened": 0,
                "frozen_verification": {
                    "status": "not_read_contract_l4",
                    "expected_config_sha256": plugin.expected_config_sha256,
                },
            }
            if not applicable
            else {}
        ),
    )
