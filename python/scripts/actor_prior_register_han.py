#!/usr/bin/env python
"""Register Han KX-dev K5 routes before running (S3 control D; reused by S5).

Routes are the Han pilot trials x eight transport formats.  Each route binds the
trial's actor prior (its own B3D-file native model), the han_native contract,
the K5 pool, the B3D header mass and the transport floor.  Jump events use the
frozen K4 R-only rule, computed here with the frozen code root, and never enter
the fit job.  ``--reference-screen`` drops every route of a window the gold reference
screen (``rom_reference_screen.py``) discarded and lists them in the registration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
FROZEN = DATA / "outputs/evalkit_k4_20261117/closure_budget_v3_checkout"
METHODS = ("motionlcm", "omnicontrol", "ardy", "chois", "closd", "dart", "kimodo", "primal")
CODE = ["utils/motiogen/evalkit/k/actor_prior/" + n for n in
        ("contract.py", "model.py", "receipt.py", "fitting.py", "declared.py", "native.py")] + \
       ["utils/motiogen/evalkit/k/" + n for n in ("k4_fitting.py", "candidate_pool.py", "path_variant.py", "fixed_geometry.py")] + \
       ["python/scripts/" + n for n in ("actor_prior_run.py", "evalkit_k4_test_evaluate.py", "evalkit_k4_native_export_views.py",
                                        "evalkit_k4_export_audit.py", "actor_prior_han_native.py")]
EVENTS = """
import sys,json
from pathlib import Path
code=Path(sys.argv[1]);sys.path[:0]=[str(code/'utils'),str(code/'utils/motiogen'),sys.argv[2]]
import numpy as np
from motiogen.evalkit.k.motion import Motion
from evalkit_k4_test_evaluate import reference_events
out={}
for path in sys.argv[3:]:
    with np.load(path) as z:
        r=Motion(z['positions'],list(z['names']),z['times'],'reference',z['rotations'],list(z['names']))
    out[path]=reference_events(r)
print(json.dumps(out))
"""


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="s3_han_native_gate")
    parser.add_argument("--pilot", type=Path, default=DATA / "outputs/kx_han_k4_smoke_20261122")
    parser.add_argument("--actors", type=Path, default=DATA / "outputs/evalkit_actor_prior_v1/han_actors/native_model/index.json")
    parser.add_argument("--contract", type=Path, default=ROOT / "config/evalkit_actor_prior_v1/contracts/han_native.json")
    parser.add_argument("--pool", type=Path, default=ROOT / "config/evalkit_actor_prior_v1/k5_pool.json")
    parser.add_argument("--output", type=Path, default=ROOT / "config/evalkit_actor_prior_v1/registrations")
    parser.add_argument("--purpose", default="S3 control D: K5 solver on each trial's own native Han KINEMATICS model")
    parser.add_argument("--reference-screen", type=Path, help="index.json of rom_reference_screen.py")
    args = parser.parse_args()
    actors = json.loads(args.actors.read_text())
    by_trial = {t: a for a in actors["actors"].values() for t in a["trials"]}
    routes, identity = [], {}
    references = []
    for key in sorted(by_trial):
        prepared = json.loads((args.pilot / "prepared" / key / "receipt.json").read_text())
        transport = json.loads((args.pilot / "prepared" / key / "transport/receipt.json").read_text())
        references.append(prepared["reference"])
        for path, digest in ((prepared["reference"], prepared["reference_sha256"]),
                             (prepared["native_motion"], prepared["native_motion_sha256"])):
            if sha(path) != digest:
                raise ValueError(f"Prepared artifact changed: {path}")
            identity[path] = digest
        actor = by_trial[key]
        identity[actor["receipt"]] = sha(actor["receipt"])
        for method in METHODS:
            record = transport["records"][method]
            if record["status"] != "prepared":
                raise ValueError(f"{key}/{method} transport not prepared")
            for path, digest in record["input_hashes"].items():
                if sha(path) != digest:
                    raise ValueError(f"Transport input changed: {path}")
            routes.append({"key": key, "method": method, "input": record["input"], "actor_prior": actor["receipt"],
                           "contract": str(args.contract), "mass_kg": prepared["header_mass_kg"],
                           "floor_m": record["floor_m"], "reference": prepared["reference"],
                           "native_motion": prepared["native_motion"], "subject": prepared["subject"],
                           "trial": prepared["trial"], "actor_id": next(i for i, a in actors["actors"].items() if a is actor),
                           "artifact": None})
    out = subprocess.run([sys.executable, "-c", EVENTS, str(FROZEN), str(ROOT / "python/scripts"), *references],
                         capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
    events = json.loads(out)
    for route in routes:
        route["artifact"] = {"source_jump_events": events[route["reference"]], "head_neck_relative_deg": None}
    screen = None
    if args.reference_screen:
        sys.path[:0] = [str(ROOT / "utils"), str(ROOT / "utils/motiogen")]
        from motiogen.evalkit.rom.reference_screen import apply
        routes, dropped = apply(routes, args.reference_screen)
        for path in (args.reference_screen, ROOT / "utils/motiogen/evalkit/rom/reference_screen.py"):
            identity[str(path)] = sha(path)
        screen = {"index": str(args.reference_screen), "decision": json.loads(args.reference_screen.read_text())["decision"],
                  "excluded_windows": dropped, "excluded_routes": sum(len(d["routes"]) for d in dropped.values())}
    for path in [args.contract, args.pool, args.actors] + [ROOT / c for c in CODE]:
        identity[str(path)] = sha(path)
    registration = {
        "schema": "k5-route-registration-v1", "name": args.name, "purpose": args.purpose,
        "registered_unix_s": time.time(), "code_root": str(ROOT),
        "code_commit_base": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).decode().strip(),
        "scoring_code_root": str(FROZEN), "pool": str(args.pool), "minimum_free_GiB": 80, "minimum_available_GiB": 6,
        "routes": routes, "identity": identity,
        "rules": {
            "hard_gates": ["actor_prior_gate (model invariant, contract on model, contract on exported trajectory)",
                           "native/export view consistency", "export MOT readback"],
            "target": "frozen K4 strict acceptance (5 deg / 5 cm, both views, D and R clocks); reported as target_met/target_not_met",
            "native_compare": "descriptive; exported coordinates and joint centres versus native Han on the same body; no threshold",
            "excluded": "Han KX-test subjects s003/s005/s007 and TV holdout are not touched",
            "head_neck": "auxiliary head/neck chain is still estimated per clip by K (outside the OSIM); disclosed",
            "mapping": "clip_input_rig: axial markers from each clip's own Han transport rig (per-trial thorax template)",
            "jump_events": "frozen K4 R-only reference_events rule; never passed to the fit",
        },
        "counts": {"trials": len(by_trial), "actors": len(actors["actors"]), "routes": len(routes),
                   "jump_events": sum(len(v) for v in events.values()),
                   "excluded_routes": screen["excluded_routes"] if screen else 0},
    }
    if screen:
        registration["reference_screen"] = screen
        registration["rules"]["reference_screen"] = "windows discarded by the gold reference screen are not run; reported separately, never as passed"
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{args.name}.json"
    if path.exists():
        raise ValueError(f"Registration exists; registrations are append-only: {path}")
    path.write_text(json.dumps(registration, indent=1) + "\n")
    print(path, json.dumps(registration["counts"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
