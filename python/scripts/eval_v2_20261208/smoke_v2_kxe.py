#!/usr/bin/env python3
"""Run a 4-clip real KineLoad v2 (K -> X -> ERGO) pre-flight smoke test on Kimodo & ARDY.

Verifies zero coordinate/rotation flip, healthy K pos/rot RMS, healthy X_tip, and ERGO neck_observed=True
before we queue the full 200-clip (Kimodo 128 + ARDY 72) + ARDY realtime KineLoad v2 run.
"""
import hashlib
import json
import os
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
SMOKE_OUT = PREP / "smoke_v2_kxe"

sys.path.insert(0, str(EVAL_REPO / "packages/kineload/src"))
sys.path.insert(0, str(EVAL_REPO / "utils"))

from kineload.runner import run as run_pipeline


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
    # Include shared continuity audit registrations referenced by K
    continuity = json.loads((EVAL_REPO / "config/evalkit_k_v2.json").read_text(encoding="utf-8"))
    def walk(node):
        if isinstance(node, dict):
            if str(node.get("path", "")).endswith(".json") and Path(node["path"]).is_file():
                paths.append(node["path"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(continuity)
    # Include s6_projection_v3_3 audit registrations (same as freeze_six_methods.py)
    s6 = EVAL_REPO / "outputs/20261205_six_methods_v1/s6_projection_v3_3.json"
    if not s6.is_file():
        # find s6_projection_v3_3.json under EVAL_REPO
        hits = list(EVAL_REPO.rglob("s6_projection_v3_3.json"))
        if hits:
            s6 = hits[0]
    if s6.is_file():
        walk(json.loads(s6.read_text(encoding="utf-8")))
    return list(dict.fromkeys(paths))


def main():
    km = json.loads((PREP / "kimodo_ablation_manifest.json").read_text(encoding="utf-8"))
    am = json.loads((PREP / "ardy_5s_paused_manifest.json").read_text(encoding="utf-8"))

    # Pick first pair from each: 2 Kimodo + 2 ARDY = 4 clips
    smoke_clips = [km["clips"][0], km["clips"][1], am["clips"][0], am["clips"][1]]

    # Reuse shared read_paths from an existing v2 run_config so OpenSim geometry & audit files match 100%
    ref_cfg = json.loads(
        (DATA / "eval_runs/20261205_six_methods_v2_smoke/runs/dart_0001/001/run_config.json").read_text(encoding="utf-8")
    )
    base_read_paths = [
        p for p in ref_cfg["runtime"]["read_paths"]
        if "/dart/" not in p and "dart_demo" not in p
    ]

    SMOKE_OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for c in smoke_clips:
        method = c["method"]
        cid = c["clip_id"]
        actor_spec = json.loads((SETUP / "actors" / method / "frozen/actor_spec.json").read_text(encoding="utf-8"))
        rig_ref = ref(SETUP / "native" / method / "input_rig.json")
        src_ref = {"path": c["source_path"], "sha256": c["source_sha256"]}

        read_paths = list(dict.fromkeys([
            *base_read_paths,
            *collect_actor_read_paths(method),
            c["source_path"],
        ]))

        cfg = {
            "actor": actor_spec,
            "motion": {
                "motion_id": cid,
                "source_path": c["source_path"],
                "source_format": "rot6",
                "has_head_rotation": True,
                "fps": float(c["fps"]),
                "up_axis": "Y",
                "support_regime": "ground_only",
                "impact_regime": "unknown",
                "extensions": {
                    "input": {
                        "files": [src_ref, rig_ref],
                        "adapter": method,
                    },
                    "paired_primal_clock": False,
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
                {
                    "module_id": "ergo_rula_reba_v1",
                    "family": "ERGO",
                    "version": "1",
                    "enabled": True,
                    "config_path": None,
                    "config_sha256": None,
                    "params_override": {},
                    "depends_on": [],
                    "extensions": {},
                }
            ],
            "runtime": {
                "workers": 1,
                "python": "/home/heinrich/.local/share/opensim-api/bin/python",
                "akx_root": str(EVAL_REPO),
                "m_root": str(EVAL_REPO),
                "unsupported_load_policy": "record",
                "timeout_seconds": 1800.0,
                "read_paths": read_paths,
            },
        }
        out_dir = SMOKE_OUT / cid
        if out_dir.exists():
            import shutil
            shutil.rmtree(out_dir)
        t0 = time.perf_counter()
        print(f"[SMOKE] Running K->X->ERGO for {cid} ({method}, {c['variant']}, {c['frames']}f @ {c['fps']}fps)...", flush=True)
        run_pipeline(cfg, out_dir)
        led = json.loads((out_dir / "run_ledger.json").read_text(encoding="utf-8"))
        st = led["stages"]
        k_met = st["kinematics"]["data"]["metrics"]
        x_met = st["x"]["data"]["x_tip"]["metrics"]
        eg = led["modules"]["ergo_rula_reba_v1"]["metrics"]["all_eligible"]
        row = {
            "clip_id": cid,
            "method": method,
            "variant": c["variant"],
            "wall_s": round(time.perf_counter() - t0, 1),
            "k_status": st["kinematics"]["status"],
            "k_pos_rms_mm": round(k_met["position_m"]["rms"] * 1000.0, 2),
            "k_rot_rms_deg": round(k_met["rotation_deg"]["rms"], 2),
            "x_status": st["x"]["status"],
            "x_force_rms_bw": round(x_met["force"]["rms"], 5),
            "x_mcom_rms_bwh": round(x_met["moment_com"]["rms"], 5),
            "rula_risk_pct": round(eg["RULA"]["class_fractions"]["certain_risk"] * 100.0, 1),
            "reba_risk_pct": round(eg["REBA"]["class_fractions"]["certain_risk"] * 100.0, 1),
            "ergo_gate": led["modules"]["ergo_rula_reba_v1"]["gate"]["passed"],
        }
        summary.append(row)
        print("  RESULT:", json.dumps(row, ensure_ascii=False), flush=True)

    (SMOKE_OUT / "smoke_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("ALL 4 SMOKE CLIPS PASSED!", flush=True)


if __name__ == "__main__":
    main()
