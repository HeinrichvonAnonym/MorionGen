"""Metadata-only inventory. No evaluation imports or held-out motion decoding."""
import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import re
import subprocess
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MEDIA = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
OUT = MEDIA / "outputs/20261205_benchmark_8baselines_v1"
BATCH = MEDIA / "batch_runs/20261110_batch_main"
CONFIG = ROOT / "config/evalkit_osim_alignment_v1"
MANIFEST = CONFIG / "benchmark_8baselines_prereg_v1.json"
ROSTER = ROOT / "config/inference_tasks_20261109.json"
METHODS = ("ardy", "chois", "closd", "dart", "kimodo", "primal", "motionlcm", "omnicontrol")
POS = {"motionlcm", "omnicontrol"}
BASE = "c49ab225cff73b22a2c209e1fc2c4e784beb1a4f"
KEYS = ("method", "task", "seed", "condition", "text_level", "paraphrase")
SIDES = {"chois": "raw/native_prediction.npz", "closd": "native_physics.npz", "dart": "smplx_params.npz"}


FORBIDDEN = re.compile(
    r"(?:andy[/_]+|participant[/_]+)(?:5124|909|2193|8524)(?:[^0-9]|$)"
    r"|subject[/_]?4(?:/|_).*?stsweaklegs1|subject[/_]?11(?:/|_).*?squatsasym1"
    r"|5319(?:/|_).*?s2t2", re.I)


def audit_trace(path):
    """Inspect the metadata-only process and children, including failed pathname calls."""
    calls = 0
    for line in path.open():
        if FORBIDDEN.search(line.replace("__", "/")):
            raise ValueError("forbidden pathname in trace: " + line[:300])
        if re.search(r"\b(?:openat2?|open|creat)\(", line):
            calls += 1
    if not calls:
        raise ValueError("missing syscall coverage")
    return calls


def read(p):
    return json.loads(p.read_text())


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ref(p):
    return {"path": str(p), "sha256": digest(p)}


def verify(reference):
    if digest(Path(reference["path"])) != reference["sha256"]:
        raise ValueError("SHA-256 mismatch: " + reference["path"])


def publish(path, data):
    """Immutable, reproducible publication; identical reruns are allowed."""
    payload = (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"existing output differs: {path}")
        return
    with path.open("xb") as f:
        f.write(payload)


def key(row):
    return tuple(row[k] for k in KEYS)


def variants(method):
    if method != "primal":
        return [None]
    return [f"ground{g}_reproject{r}_inertialize{i}" for g, r, i in product(range(2), repeat=3)]


def policy(method, variant):
    contact = "object_carry" if method == "chois" else "floor_only"
    if variant and variant.startswith("ground0"):
        contact = "no_declared_floor"
    return dict(representation="pos2" if method in POS else "rot6",
                has_head_rotation=method not in POS, contact_regime=contact,
                external_channels=["hand_object"] if method == "chois" else [])


def selected_run(candidates):
    if len(candidates) != 1:
        return None, "ambiguous_binding" if candidates else "missing_generation"
    job, state = candidates[0]
    if state.get("status") != "success" or not state.get("run_dir"):
        return None, "missing_generation"
    # Resolve only the registered run-root prefix. Never follow arbitrary paths in queue metadata.
    p = Path(state["run_dir"])
    prefix = ROOT / "develop_logs/test_runs/20261110_batch_main/runs"
    if p.parent not in (prefix, BATCH / "runs") or not re.fullmatch(
            r"\d{8}_\d{6}_" + re.escape(job["method"]) + r"_demo_[a-z0-9]+", p.name):
        raise ValueError(f"unexpected queue location {p}")
    return BATCH / "runs" / p.name, "available"


def headers(path):
    """Only NPY headers and the scalar FPS are interpreted."""
    shapes = {}
    fps = None
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            with archive.open(name) as stream:
                version = np.lib.format.read_magic(stream)
                parse = {(1, 0): np.lib.format.read_array_header_1_0,
                         (2, 0): np.lib.format.read_array_header_2_0}[version]
                shape, _, dtype = parse(stream)
                shapes[name.removesuffix(".npy")] = shape
                if name == "fps.npy":
                    if shape not in ((), (1,)) or dtype.kind not in "fiu":
                        raise ValueError("invalid scalar FPS")
                    fps = float(np.frombuffer(stream.read(dtype.itemsize), dtype=dtype)[0])
                    if not math.isfinite(fps) or fps <= 0:
                        raise ValueError("invalid FPS")
    return shapes, fps


def physical_file(path, run):
    if FORBIDDEN.search(str(path)):
        raise ValueError("forbidden source path")
    if not path.is_relative_to(run) or path.resolve() != path:
        raise ValueError(f"unexpected input alias {path}")
    return path.is_file()


def inspect_clip(method, run, variant):
    source = (f"factorial/{variant}.npz" if variant else "motion.npz")
    canonical = f"factorial/{variant}_canonical.npz" if variant else source
    names = list(dict.fromkeys([source, canonical] + ([SIDES[method]] if method in SIDES else [])))
    if physical_file(run / "input_rig.json", run):
        names.append("input_rig.json")
    files, shapes, clocks, missing = [], {}, {}, []
    for name in names:
        p = run / name
        if not physical_file(p, run):
            missing.append(name)
            continue
        files.append(ref(p))
        if name.endswith(".npz"):
            shapes[name], clocks[name] = headers(p)
    result = dict(files=files, missing_files=missing, generated=source in shapes,
                  status="missing_native_file" if missing else "available")
    if canonical not in shapes:
        return result
    joints = shapes[canonical]["joints"]
    fps = clocks[canonical]
    if len(joints) != 3 or joints[-1] != 3 or fps is None:
        raise ValueError(f"invalid motion headers in {run}/{canonical}")
    n = joints[0]
    result.update(frames=n, fps=fps, duration_s=n/fps)
    if variant and source in shapes:
        if shapes[source]["joints"] != (1, n, 22, 3) or shapes[source]["pose"] != (1, n, 69):
            result["status"] = "native_shape_mismatch"
        else:
            # S7 demands a specifically named file AND fps in the very same NPZ.
            result["status"] = "unbound_primal_variant"
    elif not missing:
        if shapes[canonical].get("joint_names") != joints[1:2]:
            result["status"] = "native_shape_mismatch"
        side = shapes.get(SIDES.get(method), {})
        required = {"chois": {"global_rotations": (n, 22, 3, 3)},
                    "closd": {"joints": (n, 24, 3), "body_names": (24,), "rotations_xyzw": (n, 24, 4)},
                    "dart": {"global_orient": (n, 3, 3), "body_pose": (n, 21, 3, 3)}}
        if any(side.get(k) != v for k, v in required.get(method, {}).items()):
            result["status"] = "native_shape_mismatch"
    return result


def inventory():
    spec = read(ROSTER)
    candidates = defaultdict(list)
    sources = [ref(ROSTER)]
    for queue in ("main", "chois"):
        plan = BATCH / f"plans/plan_{queue}.json"
        state = BATCH / f"queue_{queue}/state.json"
        sources.extend(map(ref, (plan, state)))
        jobs = read(plan)
        if jobs["source_sha256"] != digest(ROSTER):
            raise ValueError("generation plan registration drift")
        states = read(state)["jobs"]
        for job in jobs["jobs"]:
            r = job["inference_row"]
            if r["split"] == "held_out":
                candidates[key(r)].append((job, states.get(job["id"], {})))
    links = BATCH / "plans/links.json"
    sources.append(ref(links))
    for link in read(links)["links"]:
        if link["row"]["split"] == "held_out":
            raise ValueError("unexpected held-out reuse requires provenance review")
    seen = set()
    clips = []
    for values in spec["rows"]["data"]:
        r = dict(zip(spec["rows"]["header"], values, strict=True))
        if r["split"] != "held_out":
            continue
        identity = key(r)
        if identity in seen:
            raise ValueError(f"duplicate registered row {identity}")
        seen.add(identity)
        m = r["method"]
        matched = candidates.get(identity, [])
        run, status = selected_run(matched)
        row = dict(r, job_ids=[job["id"] for job, _ in matched], status=status, generated=False,
                   generation_attempts=[a for _, state in matched for a in state.get("attempts", [])])
        if run is not None:
            job = matched[0][0]
            if job["inference_row"] != r:
                raise ValueError(f"generation row differs {identity}")
            manifest = run / "manifest.json"
            if not physical_file(manifest, run):
                row["status"] = "missing_generation_manifest"
                run = None
            else:
                provenance = read(manifest)
                scenario = provenance["scenario"]
                if (provenance["baseline"], provenance["seed"], scenario.get("task_id"),
                    scenario.get("paraphrase_id"), scenario.get("text_condition"), scenario.get("prompt")) != (
                        m, r["seed"], r["task"], r["paraphrase"], r["text_level"], job["scene"].get("prompt")):
                    raise ValueError(f"generation manifest identity mismatch {identity}")
                config_file, world_file = run / "config.json", run / "world.json"
                if not all(physical_file(f, run) for f in (config_file, world_file)):
                    raise ValueError(f"missing generation metadata {run}")
                actual = read(config_file)
                if actual.get("_intervention") != job["config"].get("_intervention"):
                    raise ValueError(f"generation condition mismatch {identity}")
                world = read(world_file)
                if world["method_world"] != f"config/motion_world/{m}.json":
                    raise ValueError(f"unexpected world binding {identity}")
                verify({"path": str(ROOT / world["method_world"]), "sha256": world["method_world_sha256"]})
                row.update(run=str(run), provenance=ref(manifest), run_config=ref(config_file),
                           world=ref(world_file), world_contract=world["method_world"],
                           prompt=scenario.get("prompt"), scenario=scenario["name"],
                           task_definition=next(t for t in spec["methods"][m]["tasks"] if t["id"] == r["task"]))
        for index, variant in enumerate(variants(m)):
            clip = dict(row, variant=variant, **policy(m, variant))
            clip["condition_settings"] = spec["methods"][m]["conditions"][index if variant else r["condition"]]
            clip["clip_id"] = "/".join(str(v) for v in (*identity, variant))
            if run is not None:
                clip.update(inspect_clip(m, run, variant))
            clips.append(clip)
    if set(candidates) - seen:
        raise ValueError("unregistered held-out generation")
    return dict(clips=clips, sources=sources)


def summarize(clips):
    result = {}
    for m in METHODS:
        rows = [c for c in clips if c["method"] == m]
        result[m] = dict(expected=len(rows), available=sum(c["generated"] for c in rows),
                         generation_rows=len({key(c) for c in rows}), tasks=sorted({c["task"] for c in rows}),
                         seeds=sorted({c["seed"] for c in rows}), fps=sorted({c["fps"] for c in rows if "fps" in c}),
                         frames=sum(c.get("frames", 0) for c in rows),
                         seconds=math.fsum(c.get("duration_s", 0) for c in rows),
                         status=dict(Counter(c["status"] for c in rows)),
                         contact=dict(Counter(c["contact_regime"] for c in rows)),
                         extra_attempts=sum(max(0, len(c["generation_attempts"])-1) for c in
                                            {key(c): c for c in rows}.values()))
    return result


def outcome_rows(clips, receipts):
    """Left join clip outcomes. Enforce the two-modality contract before summaries."""
    by_id = {}
    for receipt in receipts:
        clip_id = receipt["clip_id"]
        if clip_id in by_id:
            raise ValueError(f"duplicate clip outcome: {clip_id}")
        by_id[clip_id] = receipt
    outcomes = []
    for clip in clips:
        receipt = by_id.pop(clip["clip_id"], None)
        if receipt is None:
            receipt = dict(clip_id=clip["clip_id"], status="missing", gate_passed=None, metrics={})
        if not clip["has_head_rotation"] and receipt.get("m3_status", "not_applicable") != "not_applicable":
            raise ValueError("position-only clip cannot have an M3 result")
        if clip["external_channels"] and receipt.get("x_status") == "ok":
            raise ValueError("frozen foot-only X cannot consume hand/object support")
        outcomes.append(dict(receipt, method=clip["method"], contact_regime=clip["contact_regime"]))
    if by_id:
        raise ValueError("unregistered clip outcome")
    return outcomes


def verify_gate(expected_sha256):
    verify({"path": str(MANIFEST), "sha256": expected_sha256})
    branch = subprocess.check_output(["git", "-C", ROOT, "branch", "--show-current"], text=True).strip()
    if branch != "codex/benchmark-8baselines-eval-v1":
        raise ValueError("incorrect benchmark branch")
    subprocess.run(["git", "-C", ROOT, "merge-base", "--is-ancestor", BASE, "HEAD"], check=True)
    manifest = read(MANIFEST)
    for record in manifest["locks"]:
        verify(record)
    verify(manifest["core_sources"])
    for record in read(Path(manifest["core_sources"]["path"])):
        verify(record)
    verify(manifest["roster"])
    roster = read(Path(manifest["roster"]["path"]))
    for source in roster["sources"]:
        verify(source)
    for c in roster["clips"]:
        for item in c.get("files", ()):
            verify(item)
        for field in ("provenance", "world", "run_config"):
            if field in c:
                verify(c[field])
    if summarize(roster["clips"]) != manifest["inventory"]:
        raise ValueError("inventory drift")
    print("SHA-256 locks verified; STOP GATE 1; Phase 1 blocked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inventory", "verify"])
    parser.add_argument("--sha256", help="published SHA-256 of the preregistration")
    args = parser.parse_args()
    if args.action == "inventory":
        if not MEDIA.parent.is_mount() or OUT.resolve() != OUT:
            raise ValueError("external mount unavailable")
        data = inventory()
        publish(OUT / "roster.json", data)
        print(json.dumps(summarize(data["clips"]), indent=2))
    else:
        if not args.sha256:
            parser.error("verify requires --sha256")
        verify_gate(args.sha256)
