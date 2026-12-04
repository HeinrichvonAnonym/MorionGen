"""Public, JSON round-trippable contracts; importing this module performs no I/O."""

from dataclasses import dataclass, field, asdict, fields
from typing import Any, TypedDict
import math


class ConfigurationError(ValueError):
    pass


def positive(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ConfigurationError(f"{name} must be finite and positive")


def choice(value, values, name):
    if value not in values:
        raise ConfigurationError(f"{name}: {value!r}; expected {values}")


@dataclass
class ActorSpec:
    actor_id: str
    mass_kg: float | None = None
    mass_source: str = "template_default"
    height_m: float | None = None
    height_source: str = "unknown"
    sex: str | None = None
    segment_lengths_override: dict[str, float] | None = None
    model_mode: str = "prebuilt_assets"
    mk_osim: str | None = None
    mx_osim: str | None = None
    canonical_mapping: str | None = None
    scaled_fbls_osim: str | None = None
    calibration_motions: list[str] = field(default_factory=list)
    asset_manifest: str | None = None
    muscle_strength_scale: float = 1.0
    extensions: dict = field(default_factory=dict)

    def validate(self):
        if not isinstance(self.actor_id, str) or not self.actor_id:
            raise ConfigurationError("actor_id required")
        choice(
            self.mass_source,
            ("measured", "estimated", "template_default"),
            "mass_source",
        )
        choice(
            self.model_mode,
            ("calibrate_protocol_d_v2", "prebuilt_assets", "template_scaled"),
            "model_mode",
        )
        for n in ("mass_kg", "height_m"):
            if getattr(self, n) is not None:
                positive(getattr(self, n), n)
        if self.mass_kg is None and self.mass_source != "template_default":
            raise ConfigurationError("missing mass requires template_default")
        if self.muscle_strength_scale != 1.0:
            raise ConfigurationError(
                "muscle_strength_scale is reserved; v1 requires 1.0"
            )
        if self.segment_lengths_override:
            if self.model_mode != "template_scaled":
                raise ConfigurationError("segment overrides require template_scaled")
            for k, v in self.segment_lengths_override.items():
                positive(v, k)
        if not self.asset_manifest:
            raise ConfigurationError("explicit actor asset_manifest required")
        if self.model_mode == "prebuilt_assets" and not all(
            (self.mk_osim, self.mx_osim, self.canonical_mapping)
        ):
            raise ConfigurationError(
                "prebuilt_assets requires mk_osim, mx_osim, canonical_mapping"
            )
        return self

    @property
    def effective_mass_kg(self):
        return 75.337 if self.mass_kg is None else float(self.mass_kg)


@dataclass
class MotionSpec:
    motion_id: str
    source_path: str
    source_format: str
    has_head_rotation: bool
    fps: float | None = None
    up_axis: str = "Y"
    support_regime: str = "auto"
    impact_regime: str = "unknown"
    extensions: dict = field(default_factory=dict)

    def validate(self):
        if not self.motion_id or not self.source_path:
            raise ConfigurationError("motion identity and path required")
        choice(
            self.source_format,
            ("rot6", "pos2", "bvh", "c3d", "smpl", "osim_mot", "canonical_npz"),
            "source_format",
        )
        if type(self.has_head_rotation) is not bool:
            raise ConfigurationError("has_head_rotation must be boolean")
        if self.source_format == "pos2" and self.has_head_rotation:
            raise ConfigurationError("pos2 cannot declare observed head rotation")
        if self.fps is not None:
            positive(self.fps, "fps")
        choice(self.up_axis, ("Y", "Z"), "up_axis")
        choice(
            self.support_regime,
            ("auto", "ground_only", "unmeasured_external_support"),
            "support_regime",
        )
        choice(
            self.impact_regime,
            ("routine", "high_impact_jump", "unknown"),
            "impact_regime",
        )
        return self


LOAD_KINDS = (
    "foot_grf_predicted",
    "foot_grf_measured",
    "hand_wrench_known",
    "object_inertia_mass",
    "seat_contact",
    "custom_wrench",
    "zero_foot",
)


@dataclass
class ExternalLoadSpec:
    load_id: str
    kind: str
    target_bodies: list[str] = field(default_factory=list)
    frame: str = "ground"
    source_path: str | None = None
    constant_mass_kg: float | None = None
    wrench_6d: list[float] | None = None
    params: dict = field(default_factory=dict)
    extensions: dict = field(default_factory=dict)

    def validate(self):
        if not self.load_id or not self.kind:
            raise ConfigurationError("load_id and kind required")
        # kind is deliberately open: plugin capability checks decide support.
        if self.constant_mass_kg is not None:
            positive(self.constant_mass_kg, "constant_mass_kg")
        if self.wrench_6d is not None and (
            len(self.wrench_6d) != 6
            or not all(
                isinstance(v, (int, float))
                and not isinstance(v, bool)
                and math.isfinite(v)
                for v in self.wrench_6d
            )
        ):
            raise ConfigurationError(
                "wrench_6d requires six finite [Fx,Fy,Fz,Mx,My,Mz] values"
            )
        if self.kind == "foot_grf_measured" and not self.source_path:
            raise ConfigurationError("measured foot load requires source_path")
        return self


@dataclass
class XSpec:
    kernel: str = "x_j_v1"
    version: str = "1"
    enabled: bool = True
    edge_trim_seconds: float = 0.20
    params: dict = field(default_factory=dict)
    external_loads: list[ExternalLoadSpec] = field(default_factory=list)
    extensions: dict = field(default_factory=dict)


@dataclass
class ModuleSpec:
    module_id: str
    family: str
    version: str = "1"
    enabled: bool = True
    config_path: str | None = None
    config_sha256: str | None = None
    params_override: dict = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)
    extensions: dict = field(default_factory=dict)


@dataclass
class RuntimeSpec:
    workers: int = 1
    python: str = "/home/heinrich/.local/share/opensim-api/bin/python"
    akx_root: str = "/home/heinrich/MorionGen-protocold-v2"
    m_root: str = "/home/heinrich/MorionGen-k2-handoff"
    unsupported_load_policy: str = "error"
    timeout_seconds: float = 21600.0
    read_paths: list[str] = field(default_factory=list)


@dataclass
class RunConfig:
    actor: ActorSpec
    motion: MotionSpec
    x: XSpec = field(default_factory=XSpec)
    modules: list[ModuleSpec] = field(
        default_factory=lambda: [
            ModuleSpec("m1_lower80_v1", "M1"),
            ModuleSpec("m2_lumbar324_v1", "M2"),
            ModuleSpec("m3_cervical72_v1", "M3"),
        ]
    )
    runtime: RuntimeSpec = field(default_factory=RuntimeSpec)
    extensions: dict = field(default_factory=dict)

    def validate(self):
        self.actor.validate()
        self.motion.validate()
        positive(self.x.edge_trim_seconds, "x.edge_trim_seconds")
        if type(self.runtime.workers) is not int or not 1 <= self.runtime.workers <= 4:
            raise ConfigurationError("workers must be 1..4")
        positive(self.runtime.timeout_seconds, "timeout_seconds")
        choice(
            self.runtime.unsupported_load_policy,
            ("error", "record"),
            "unsupported_load_policy",
        )
        for x in self.x.external_loads:
            x.validate()
        for name, ids in [
            ("module_id", [m.module_id for m in self.modules]),
            ("load_id", [x.load_id for x in self.x.external_loads]),
        ]:
            if len(ids) != len(set(ids)):
                raise ConfigurationError("duplicate " + name)
        return self

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d["actor"] = construct(ActorSpec, d["actor"])
        d["motion"] = construct(MotionSpec, d["motion"])
        if "x" in d:
            x = dict(d["x"])
            x["external_loads"] = [
                construct(ExternalLoadSpec, v) for v in x.get("external_loads", [])
            ]
            d["x"] = construct(XSpec, x)
        if "modules" in d:
            d["modules"] = [construct(ModuleSpec, v) for v in d["modules"]]
        if "runtime" in d:
            d["runtime"] = construct(RuntimeSpec, d["runtime"])
        return construct(cls, d).validate()


def construct(cls, d):
    extra = set(d) - {f.name for f in fields(cls)}
    if extra:
        raise ConfigurationError(
            f"{cls.__name__}: unknown fields {sorted(extra)}; use extensions"
        )
    return cls(**d)


class ModuleResult(TypedDict):
    module_id: str
    family: str
    version: str
    x_kernel_ref: dict | None
    applicable: bool
    status: str
    reason: str | None
    gate: dict
    metrics: dict
    noise_floor_ref: dict
    artifacts: dict
    extensions: dict


RunLedger = dict[str, Any]
AggregateReport = dict[str, Any]
