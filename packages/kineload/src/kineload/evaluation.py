"""Opt-in Phase 1 capability. The checked-in digest authenticates the manifest."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
MANIFEST = ROOT / "config/evalkit_osim_alignment_v1/six_methods_phase1_v1.json"
PIN = Path(__file__).parent / "data/six_methods_phase1.sha256"
MEDIA = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
OUT = MEDIA / "eval_runs/20261205_six_methods_v1"
BATCH = MEDIA / "batch_runs"


SMOKE_MANIFEST = MANIFEST.with_name("six_methods_v2_smoke.json")
SMOKE_PIN = PIN.with_name("six_methods_v2_smoke.sha256")
SMOKE_OUT = OUT.with_name("20261205_six_methods_v2_smoke")
FULL_MANIFEST = MANIFEST.with_name("six_methods_v2.json")
FULL_PIN = PIN.with_name("six_methods_v2.sha256")
FULL_OUT = OUT.with_name("20261206_six_methods_v2")
FULL_BATCHES = [["closd", "dart", "chois"], ["motionlcm"], ["primal"], ["omnicontrol"]]
FULL_COUNTS = {"closd": 56, "dart": 56, "chois": 24, "motionlcm": 160, "primal": 224, "omnicontrol": 320}
SMOKE_IDS = tuple(m + "_0001" for m in ("closd", "dart", "chois", "primal", "motionlcm", "omnicontrol"))


def inputs_for(doc, clip):
    return clip["files"] + clip.get("actor_files", []) + doc["shared"]


@lru_cache(maxsize=3)
def manifest(path, sha256):
    registered = {MANIFEST: PIN, SMOKE_MANIFEST: SMOKE_PIN, FULL_MANIFEST: FULL_PIN}
    path = Path(path)
    if path not in registered or path.resolve(strict=True) != path:
        raise PermissionError("unregistered evaluation manifest")
    data = path.read_bytes()
    if sha256 != registered[path].read_text().strip() or hashlib.sha256(data).hexdigest() != sha256:
        raise PermissionError("evaluation manifest SHA-256 mismatch")
    doc = json.loads(data)
    if path == SMOKE_MANIFEST and (set(doc["clips"]) != set(SMOKE_IDS) or doc["output_root"] != str(SMOKE_OUT)):
        raise PermissionError("incorrect six-clip smoke scope")
    if path == FULL_MANIFEST:
        expected_ids = {f"{method}_{i:04d}" for method, n in FULL_COUNTS.items() for i in range(1, n + 1)}
        if (doc["output_root"] != str(FULL_OUT) or doc["batches"] != FULL_BATCHES
                or doc["methods"] != FULL_COUNTS or set(doc["clips"]) != expected_ids):
            raise PermissionError("incorrect full v2 scope")
        for clip in doc["clips"].values():
            actor = doc["actors"][clip["static_identity"]]
            clip.update({key: actor[key] for key in ("actor_spec", "actor_files", "anatomy")})
            clip["files"] = clip["original_files"] + ([actor["rig"]] if clip["representation"] == "rot6" else [])
    return doc


def permit(token, out, config):
    doc = manifest(token["manifest"], token["sha256"])
    clip = doc["clips"][token["id"]]
    run = Path(doc["output_root"]) / "runs" / token["id"] / token["attempt"]
    if not token["attempt"].isascii() or not token["attempt"].isdigit() or len(token["attempt"]) != 3:
        raise PermissionError("invalid attempt")
    if run != Path(out) or run.resolve() != run:
        raise PermissionError("unregistered output")
    paths = inputs_for(doc, clip)
    expected = {r["path"] for r in paths}
    expected_config = configuration(doc, token)
    for key in ("runtime", "modules"):
        if config[key] != expected_config[key]:
            raise PermissionError(f"unregistered {key}")
    for key, derived in (("actor", "effective_mass_kg"), ("motion", "resolved_support_regime")):
        if {k:v for k,v in config[key].items() if k != derived} != expected_config[key]:
            raise PermissionError(f"unregistered {key}")
    from .registry import default_x
    from .specs import RunConfig
    x = expected_config["x"]
    resolved = default_x().get(x["kernel"], x["version"]).resolve_loads(RunConfig.from_dict(expected_config).x)
    if config["x"] not in (x, dict(x, external_loads=resolved)):
        raise PermissionError("unregistered external load or X configuration")
    for item in paths:
        path = Path(item["path"])
        if path.resolve(strict=True) != path:
            raise PermissionError(f"input alias: {path}")
    return expected


def pair_primal(files, dest):
    """Copy original NPY members verbatim into the S7 container."""
    import zipfile
    from .io import asset, verify

    native, canonical = (verify(r)["path"] for r in files)
    if canonical != native.removesuffix(".npz") + "_canonical.npz":
        raise ValueError("mismatched PRIMAL companion")
    path = dest / "factorial/reference.npz"
    path.parent.mkdir()
    with zipfile.ZipFile(native) as source, zipfile.ZipFile(canonical) as clock:
        with zipfile.ZipFile(path, "x") as target:
            for member in ("joints.npy", "pose.npy"):
                target.writestr(member, source.read(member))
            target.writestr("fps.npy", clock.read("fps.npy"))
    return asset(path)


def configuration(doc, token):
    from .specs import ActorSpec, ExternalLoadSpec, MotionSpec, RunConfig, RuntimeSpec, XSpec
    clip = doc["clips"][token["id"]]
    m = clip["method"]
    motion = MotionSpec(token["id"], clip["files"][0]["path"], clip["representation"],
                        clip["has_head_rotation"], fps=clip["fps"],
                        support_regime={"floor_only":"ground_only", "object_carry":"unmeasured_external_support",
                                        "no_declared_floor":"auto"}[clip["contact_regime"]],
                        impact_regime="unknown",
                        extensions={"input":{"files":clip["files"], "adapter":m},
                                    "paired_primal_clock":m=="primal"})
    loads = [ExternalLoadSpec("carried_object", "object_inertia_mass")] if m == "chois" else []
    cfg = RunConfig(ActorSpec(**(clip["actor_spec"] if "actor_spec" in clip else doc["actor_spec"])), motion, XSpec(external_loads=loads),
                     runtime=RuntimeSpec(workers=1, python=doc["python"], akx_root=str(ROOT), m_root=str(ROOT),
                                         unsupported_load_policy="record",
                                         read_paths=[r["path"] for r in inputs_for(doc, clip)]),
                     extensions={"evaluation":token})
    if token["manifest"] in (str(SMOKE_MANIFEST), str(FULL_MANIFEST)):
        from .specs import ModuleSpec
        cfg.modules.append(ModuleSpec("ergo_rula_reba_v1", "ERGO"))
    return cfg.to_dict()
