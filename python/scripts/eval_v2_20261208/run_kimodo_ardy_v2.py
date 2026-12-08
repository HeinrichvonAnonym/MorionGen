#!/usr/bin/env python3
"""10-worker resilient KineLoad v2 full-chain runner for Kimodo & ARDY internal ablations.

Runs all 272 clips:
  - 128 Kimodo (64 pairs raw vs postprocess, 3-5s, rot6, floor_only)
  - 72  ARDY 5s paused (36 pairs C0_nocorr vs C1_corr, 5.0s, t=2.0s switch, rot6, floor_only)
  - 72  ARDY 5s realtime (36 pairs C0_nocorr vs C1_corr, 5.0s, t=2.0s switch, rot6, floor_only)

Full chain per clip: K -> X -> M1 (80 muscles) -> M2 (238 muscles) -> M3 (72 muscles) -> ERGO (RULA/REBA).
Output root: /media/...8391/MorionGen/eval_runs/20261207_kimodo_ardy_ablation_v2/
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

EVAL_REPO = Path("/home/heinrich/MorionGen-eval-v1")
DATA = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
PREP = DATA / "eval_runs/20261207_kimodo_ardy_ablation_prep"
SETUP = PREP / "setup"
OUT_ROOT = DATA / "eval_runs/20261207_kimodo_ardy_ablation_v2"
OSIM_PY = Path("/home/heinrich/.local/share/opensim-api/bin/python")
REF_CFG_PATH = DATA / "eval_runs/20261205_six_methods_v2_smoke/runs/dart_0001/001/run_config.json"


def ref(path):
    p = Path(path)
    return dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def collect_actor_read_paths(method: str):
    frozen = SETUP / "actors" / method / "frozen"
    assets = json.loads((frozen / "assets.json").read_text(encoding="utf-8"))
    fr = json.loads(Path(assets["freeze"]["path"]).read_text(encoding="utf-8"))
    mx = json.loads(Path(assets["mx_receipt"]["path"]).read_text(encoding="utf-8"))
    paths = [
        str(SETUP / "native" / method / "input_rig.json"),
        str(frozen / "assets.json"),
        str(frozen / "actor_spec.json"),
        assets["freeze"]["path"],
        assets["mx_receipt"]["path"],
        assets["head_neck_attachment"]["path"],
        assets["shoe_geometry"]["path"],
        assets["model_contract"]["path"],
        assets["anatomy"]["path"],
        mx["model"]["path"],
    ]
    for it in fr["immutable_assets"]:
        paths.append(it["path"])

    def walk(node):
        if isinstance(node, dict):
            if str(node.get("path", "")).endswith(".json") and Path(node["path"]).is_file():
                paths.append(node["path"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(json.loads((EVAL_REPO / "config/evalkit_k_v2.json").read_text(encoding="utf-8")))
    for s6 in EVAL_REPO.rglob("s6_projection_v3_3.json"):
        walk(json.loads(s6.read_text(encoding="utf-8")))
    return list(dict.fromkeys(paths))


def build_clip_config(clip: dict, base_read_paths: list, actor_specs: dict, rig_refs: dict, actor_reads: dict) -> dict:
    method = clip["method"]
    cid = clip["clip_id"]
    src_ref = {"path": clip["source_path"], "sha256": clip["source_sha256"]}
    read_paths = list(dict.fromkeys([
        *base_read_paths,
        *actor_reads[method],
        clip["source_path"],
    ]))
    return {
        "actor": actor_specs[method],
        "motion": {
            "motion_id": cid,
            "source_path": clip["source_path"],
            "source_format": "rot6",
            "has_head_rotation": True,
            "fps": float(clip["fps"]),
            "up_axis": "Y",
            "support_regime": "ground_only",
            "impact_regime": "unknown",
            "extensions": {
                "input": {
                    "files": [src_ref, rig_refs[method]],
                    "adapter": method,
                },
                "paired_primal_clock": False,
                "ablation_group": clip.get("ablation_group"),
                "pair_id": clip.get("pair_id"),
                "variant": clip.get("variant"),
            },
        },
        "x": {
            "kernel": "x_j_v1",
            "version": "1",
            "enabled": True,
            "edge_trim_seconds": 0.2,
            "params": {},
            "external_loads": [],
            "extensions": {},
        },
        "modules": [
            {"module_id": "m1_lower80_v1", "family": "M1", "version": "1", "enabled": True, "config_path": None, "config_sha256": None, "params_override": {}, "depends_on": [], "extensions": {}},
            {"module_id": "m2_lumbar324_v1", "family": "M2", "version": "1", "enabled": True, "config_path": None, "config_sha256": None, "params_override": {}, "depends_on": [], "extensions": {}},
            {"module_id": "m3_cervical72_v1", "family": "M3", "version": "1", "enabled": True, "config_path": None, "config_sha256": None, "params_override": {}, "depends_on": [], "extensions": {}},
            {"module_id": "ergo_rula_reba_v1", "family": "ERGO", "version": "1", "enabled": True, "config_path": None, "config_sha256": None, "params_override": {}, "depends_on": [], "extensions": {}},
        ],
        "runtime": {
            "workers": 1,
            "python": str(OSIM_PY),
            "akx_root": str(EVAL_REPO),
            "m_root": str(EVAL_REPO),
            "unsupported_load_policy": "record",
            "timeout_seconds": 7200.0,
            "read_paths": read_paths,
        },
    }


def is_complete(run_dir: Path) -> bool:
    lf = run_dir / "run_ledger.json"
    if not lf.is_file():
        return False
    try:
        led = json.loads(lf.read_text(encoding="utf-8"))
        st = led.get("stages") or {}
        if not st:
            return False
        needed = {"kinematics", "x", "m1_lower80_v1", "m2_lumbar324_v1", "m3_cervical72_v1", "ergo_rula_reba_v1"}
        if not needed.issubset(st.keys()):
            return False
        return all((st[k] or {}).get("status") in ("ok", "not_applicable", "skipped", "insufficient_observation") for k in st if isinstance(st[k], dict))
    except Exception:
        return False


def run_one_clip_worker(cfg_path: Path, out_dir: Path):
    sys.path.insert(0, str(EVAL_REPO / "packages/kineload/src"))
    sys.path.insert(0, str(EVAL_REPO / "utils"))
    from kineload.runner import run
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    run(cfg, out_dir)


def run_clip_subprocess(clip: dict, cfg: dict, out_root: Path):
    cid = clip["clip_id"]
    out_dir = out_root / "runs" / cid / "001"
    if is_complete(out_dir):
        return cid, "skipped", 0.0
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cfg_dir = out_root / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / f"{cid}.json"
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    log_path = log_dir / f"{cid}.log"

    t0 = time.perf_counter()
    env = dict(os.environ)
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(
            [str(OSIM_PY), "-B", str(Path(__file__).resolve()), "--worker", str(cfg_path), str(out_dir)],
            env=env, stdout=lf, stderr=subprocess.STDOUT, check=False,
        )
    wall = time.perf_counter() - t0
    ok = (proc.returncode == 0) and is_complete(out_dir)
    return cid, ("ok" if ok else f"fail(rc={proc.returncode})"), wall


def load_all_clips() -> list:
    clips = []
    # 1. Kimodo 128
    km = json.loads((PREP / "kimodo_ablation_manifest.json").read_text(encoding="utf-8"))
    for c in km["clips"]:
        row = dict(c)
        row["ablation_group"] = "kimodo_raw_vs_postprocess"
        clips.append(row)
    # 2. ARDY 5s paused 72
    ap = json.loads((PREP / "ardy_5s_paused_manifest.json").read_text(encoding="utf-8"))
    for c in ap["clips"]:
        row = dict(c)
        row["clip_id"] = row["clip_id"].replace("ardy_", "ardy_paused_", 1)
        row["ablation_group"] = "ardy_5s_paused"
        clips.append(row)
    # 3. ARDY 5s realtime 72 (if present)
    rt_mf = PREP / "ardy_5s_realtime_manifest.json"
    if rt_mf.is_file():
        ar = json.loads(rt_mf.read_text(encoding="utf-8"))
        for c in ar["clips"]:
            row = dict(c)
            row["clip_id"] = row["clip_id"].replace("ardy_", "ardy_realtime_", 1)
            row["ablation_group"] = "ardy_5s_realtime"
            clips.append(row)
    # 4. ARDY 5s paused C2_prefix 36 (if present)
    c2_mf = PREP / "ardy_5s_paused_c2_prefix_manifest.json"
    if c2_mf.is_file():
        ac2 = json.loads(c2_mf.read_text(encoding="utf-8"))
        for c in ac2["clips"]:
            row = dict(c)
            row["clip_id"] = row["clip_id"].replace("ardy_", "ardy_paused_", 1)
            row["ablation_group"] = "ardy_5s_paused_c2_prefix"
            clips.append(row)
    return clips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=2, metavar=("CFG", "OUT"))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = ap.parse_args()

    if args.worker:
        run_one_clip_worker(Path(args.worker[0]), Path(args.worker[1]))
        return

    out_root = args.out_root
    out_root.mkdir(parents=True, exist_ok=True)
    clips = load_all_clips()

    ref_cfg = json.loads(REF_CFG_PATH.read_text(encoding="utf-8"))
    base_read_paths = [
        p for p in ref_cfg["runtime"]["read_paths"]
        if "/dart/" not in p and "dart_demo" not in p
    ]
    actor_specs = {
        m: json.loads((SETUP / "actors" / m / "frozen/actor_spec.json").read_text(encoding="utf-8"))
        for m in ("kimodo", "ardy")
    }
    rig_refs = {m: ref(SETUP / "native" / m / "input_rig.json") for m in ("kimodo", "ardy")}
    actor_reads = {m: collect_actor_read_paths(m) for m in ("kimodo", "ardy")}

    # Save combined manifest
    manifest = {
        "schema": "kimodo_ardy_ablation_v2_manifest",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "workers": args.workers,
        "total_clips": len(clips),
        "groups": {
            g: sum(1 for c in clips if c["ablation_group"] == g)
            for g in ("kimodo_raw_vs_postprocess", "ardy_5s_paused", "ardy_5s_realtime", "ardy_5s_paused_c2_prefix")
        },
        "clips": clips,
    }
    (out_root / "ablation_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Starting Kimodo+ARDY KineLoad v2 full run: {len(clips)} clips, {args.workers} workers -> {out_root}", flush=True)
    t_start = time.perf_counter()
    done = ok_n = skip_n = fail_n = 0
    failures = []

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {}
        for c in clips:
            cfg = build_clip_config(c, base_read_paths, actor_specs, rig_refs, actor_reads)
            futs[ex.submit(run_clip_subprocess, c, cfg, out_root)] = c["clip_id"]
        for fut in as_completed(futs):
            cid, status, wall = fut.result()
            done += 1
            if status == "ok":
                ok_n += 1
            elif status == "skipped":
                skip_n += 1
            else:
                fail_n += 1
                failures.append({"clip_id": cid, "status": status, "wall_s": round(wall, 1)})
            elapsed_m = (time.perf_counter() - t_start) / 60.0
            print(
                f"[{done:3d}/{len(clips)}] {cid:36s} {status:12s} ({wall:5.1f}s) | ok={ok_n} skip={skip_n} fail={fail_n} | elapsed={elapsed_m:.1f}m",
                flush=True,
            )

    summary = {
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total": len(clips),
        "ok": ok_n,
        "skipped": skip_n,
        "failed": fail_n,
        "failures": failures,
        "elapsed_seconds": round(time.perf_counter() - t_start, 1),
    }
    (out_root / "run_complete.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("RUN COMPLETE:", json.dumps(summary, ensure_ascii=False), flush=True)
    if fail_n > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
