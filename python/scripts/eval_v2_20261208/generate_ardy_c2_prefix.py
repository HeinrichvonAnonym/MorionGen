#!/usr/bin/env python3
"""Generate 36 paired ARDY 5.0s C2_prefix clips (correction=1, boundary_prefix_frames=4).

Exact same 12 tasks x 3 seeds (20,21,22) x 5.0s (t=2.0s switch) as C0_nocorr and C1_corr,
isolating strictly the causal effect of adding 4-frame cross-window full-body prefix anchoring
inside official ARDY MotionCorrection.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

REPO_ROOT = Path("/home/heinrich/MorionGen")
DATA_ROOT = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
PREP_ROOT = DATA_ROOT / "eval_runs/20261207_kimodo_ardy_ablation_prep"
OUT_ROOT = PREP_ROOT / "ardy_5s_paused_c2_prefix"
CACHE_DIR = DATA_ROOT / "outputs/assets/text/llm2vec/exact_prompt_cache_v2/e4cbdff153c1c0c6b8185a8e40b08689da43e263b55aecdf310dc9aaecce4980"

sys.path.insert(0, str(REPO_ROOT / "utils"))
sys.path.insert(0, str(DATA_ROOT / "baselines/ardy"))
sys.path.insert(0, str(DATA_ROOT / "staged_third_party/cpp/ardy/MotionCorrection/python"))

import numpy as np
import torch

from motiogen.config import load_config
from motiogen.adapters import Nvidia, joint_aliases, TimedTextEncoder
from motiogen.local_llm import FrozenTextEncoder
from motiogen import ardy_native

TASKS = []
for _before, _after in [(0.4, -0.2), (0.2, -0.1), (0.6, -0.3)]:
    for _dir in [[0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]]:
        TASKS.append({
            "direction_xz": _dir,
            "speed_before_m_s": _before,
            "speed_after_m_s": _after,
            "switch_seconds": 2.0,
        })

SEEDS = [20, 21, 22]
COND = {
    "name": "C2_prefix",
    "history_frames": 32,
    "correction": 1,
    "boundary_prefix_frames": 4,
    "waypoints": "sparse",
    "target_mode": "path",
}


def load_verified_prompt_cache(device: str) -> FrozenTextEncoder:
    rec = json.loads((CACHE_DIR / "receipt.json").read_text(encoding="utf-8"))
    emb_path = CACHE_DIR / "embeddings.pt"
    sha = hashlib.sha256(emb_path.read_bytes()).hexdigest()
    if sha != rec["tensor_sha256"]:
        raise RuntimeError(f"Prompt cache SHA-256 mismatch: {sha} != {rec['tensor_sha256']}")
    encoded = torch.load(emb_path, map_location="cpu", weights_only=True)
    return FrozenTextEncoder(encoded, device=device)


def build_jobs():
    jobs = []
    for tid, task in enumerate(TASKS):
        for seed in SEEDS:
            cid = f"ardy_t{tid:02d}_s{seed}_C2_prefix"
            jobs.append({
                "clip_id": cid,
                "pair_id": f"ardy_t{tid:02d}_s{seed}",
                "task_id": tid,
                "seed": seed,
                "cond": COND,
                "task": task,
            })
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--clock", choices=["paused", "realtime"], default="paused")
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = ap.parse_args()
    out_root = args.out_root

    os.environ["MORIONGEN_DATA_ROOT"] = str(DATA_ROOT)
    os.environ["TEXT_ENCODER_MODE"] = "local"
    os.environ["TEXT_ENCODERS_DIR"] = str(DATA_ROOT / "outputs/assets/text/llm2vec")
    os.environ["CHECKPOINT_DIR"] = str(DATA_ROOT / "outputs/assets/ardy")

    torch.set_num_threads(2)
    cfg = load_config()
    cfg["data_root"] = str(DATA_ROOT)
    cfg["_data_root"] = str(DATA_ROOT)

    all_jobs = build_jobs()
    if args.only:
        my_jobs = [j for j in all_jobs if j["clip_id"] == args.only]
    else:
        my_jobs = [j for i, j in enumerate(all_jobs) if i % args.num_shards == args.shard]

    out_root.mkdir(parents=True, exist_ok=True)
    os.chdir(DATA_ROOT / "baselines/ardy")

    t0 = time.perf_counter()
    text_enc = load_verified_prompt_cache("cuda")
    from ardy.model.load_model import load_model
    model = load_model(
        cfg["baselines"]["ardy"]["model"],
        device="cuda",
        text_encoder=text_enc,
        checkpoints_dir=str(DATA_ROOT / "outputs/assets/ardy"),
    )
    fps = float(model.motion_rep.fps)
    native_names = [x[0] for x in model.skeleton.bone_order_names_with_parents]
    aliases = joint_aliases(model.skeleton.name)
    names = [aliases.get(x, x) for x in native_names]
    print(f"[shard {args.shard}/{args.num_shards}] Loaded ARDY ({args.clock}) in {time.perf_counter()-t0:.2f}s, jobs={len(my_jobs)}", flush=True)

    done = 0
    for j in my_jobs:
        cid = j["clip_id"]
        run_dir = out_root / "runs" / cid
        motion_npz = run_dir / "motion.npz"
        if motion_npz.is_file() and (run_dir / "ablation_meta.json").is_file():
            done += 1
            print(f"[shard {args.shard}] SKIP existing {cid} ({done}/{len(my_jobs)})", flush=True)
            continue

        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "raw").mkdir(exist_ok=True)
        scene = {
            "name": "online",
            "kind": "online",
            "duration_seconds": 5.0,
            "horizon_seconds": 2.0,
            "commit_seconds": 0.4,
            "overlap_seconds": 0.4,
            "prompt": "A person walks forward.",
            "updates": [{"time_seconds": 2.0, "prompt": "A person walks backward."}],
            "constraints": [],
            "native_root_path": j["task"],
            "clock": args.clock,
        }
        model.denoiser._forward_pre_hooks.clear()

        adapter = Nvidia(cfg, "ardy", run_dir, scene, j["seed"])
        adapter.model = model
        adapter.fps = fps
        adapter.native_names = native_names
        adapter.names = names
        adapter.output_native_names = native_names
        adapter.output_names = names
        model.text_encoder = TimedTextEncoder(text_enc, adapter)

        evidence = {"calls": {}}
        ardy_native.install(adapter, j["cond"], evidence)

        tc = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        adapter.seed_all(j["seed"])
        adapter.streaming()
        elapsed = time.perf_counter() - tc

        with np.load(motion_npz, allow_pickle=False) as z:
            pts = z["joints"]
            rots = z["global_rotations"]
            assert pts.shape == (100, 27, 3) and rots.shape == (100, 27, 3, 3)
            assert np.isfinite(pts).all() and np.isfinite(rots).all()

        sha = hashlib.sha256(motion_npz.read_bytes()).hexdigest()
        meta = {
            "clip_id": cid,
            "pair_id": j["pair_id"],
            "method": "ardy",
            "variant": "C2_prefix",
            "correction": True,
            "boundary_prefix_frames": 4,
            "history_frames": 32,
            "clock": args.clock,
            "task_id": j["task_id"],
            "seed": j["seed"],
            "task": j["task"],
            "duration_s": 5.0,
            "switch_seconds": 2.0,
            "fps": fps,
            "frames": 100,
            "modality": "rot6",
            "contact_regime": "floor_only",
            "source_path": str(motion_npz),
            "source_sha256": sha,
            "elapsed_s": round(elapsed, 3),
            "cuda_peak_gib": round(torch.cuda.max_memory_reserved() / 1024**3, 3),
            "evidence_calls": evidence["calls"],
            "boundary_prefix_summary": evidence.get("boundary_prefix"),
        }
        (run_dir / "ablation_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        done += 1
        print(
            f"[shard {args.shard}] DONE {cid} ({done}/{len(my_jobs)}) "
            f"{elapsed:.2f}s calls={evidence['calls']} prefix={evidence.get('boundary_prefix')}",
            flush=True,
        )
    print(f"[shard {args.shard}] ALL {done} DONE in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
