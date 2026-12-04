#!/usr/bin/env python
"""Register S4 before running: K5 declared-body routes on the 82 BVH dev windows x 8 formats,
and the paired review of the frozen K4 D-only fits with the same views, scorer and audit.

Inputs are the source_v4 frozen inputs; their hashes must equal the ones the frozen
K4 manifest recorded under the (archived) runtime_inputs paths.  Mass and floor
are taken from the frozen K4 D-only fit receipt of the same route, so the pair
differs only in the actor model and the same-model candidate pool.
``--reference-screen`` drops every route of a window the gold reference screen
(``rom_reference_screen.py``) discarded and lists them in the registration.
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
sys.path[:0] = [str(ROOT / "utils"), str(ROOT / "utils/motiogen")]
DATA = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
FROZEN = DATA / "outputs/evalkit_k4_20261117/closure_budget_v3_checkout"
K4 = DATA / "outputs/evalkit_k4_frozen_20261121"
SOURCE = DATA / "outputs/degradation_20261117/source_v4"
RUNTIME = str(DATA / "outputs/evalkit_k4_20261117/runtime_inputs")
CODE = ["utils/motiogen/evalkit/k/actor_prior/" + n for n in
        ("contract.py", "model.py", "receipt.py", "fitting.py", "declared.py")] + \
       ["utils/motiogen/evalkit/k/" + n for n in ("k4_fitting.py", "candidate_pool.py", "path_variant.py", "fixed_geometry.py")] + \
       ["python/scripts/" + n for n in ("actor_prior_run.py", "evalkit_k4_test_evaluate.py", "evalkit_k4_native_export_views.py",
                                        "evalkit_k4_export_audit.py")]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    if path.exists():
        raise ValueError(f"Registration exists; registrations are append-only: {path}")
    path.write_text(json.dumps(value, indent=1) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actors", type=Path, default=DATA / "outputs/evalkit_actor_prior_v1/bvh_actors/declared_body/index.json")
    parser.add_argument("--contract", type=Path, default=ROOT / "config/evalkit_actor_prior_v1/contracts/rajagopal_base.json")
    parser.add_argument("--pool", type=Path, default=ROOT / "config/evalkit_actor_prior_v1/k5_pool.json")
    parser.add_argument("--output", type=Path, default=ROOT / "config/evalkit_actor_prior_v1/registrations")
    parser.add_argument("--suffix", default="")
    parser.add_argument("--reference-screen", type=Path, help="index.json of rom_reference_screen.py")
    args = parser.parse_args()
    actors = json.loads(args.actors.read_text())
    by_window = {w: (i, a) for i, a in actors["actors"].items() for w in a["windows"]}
    if any(not a["within_tolerance"] for a in actors["actors"].values()):
        raise ValueError("An actor has development windows outside the declared-rig mapping tolerance")
    manifest = json.loads((K4 / "manifest.json").read_text())
    artifacts = {(r["window"], r["method"]): r for r in json.loads((SOURCE / "artifact_verification.json").read_text())["records"]}
    routes, pairs, identity = [], [], {}
    for record in manifest["routes"]:
        if record["dataset"] != "development":
            continue
        window, method = record["window"], record["method"]
        source = record["d_only_selection"]["source"]
        moved = {k.replace(RUNTIME, str(SOURCE / "inputs")): v for k, v in source["input_hashes"].items()}
        for path, digest in moved.items():
            if sha(path) != digest:
                raise ValueError(f"source_v4 input differs from the frozen K4 input: {path}")
        run_input = source["input"].replace(RUNTIME, str(SOURCE / "inputs"))
        fit = K4 / record["paths"]["d_only"] / "fit"
        key = json.loads((fit / "receipt.json").read_text())["key"]
        artifact = artifacts[(window, method)]
        for path, digest in artifact["input_hashes"].items():
            if moved.get(path.replace(RUNTIME, str(SOURCE / "inputs")), digest) != digest:
                raise ValueError(f"Artifact record input hash differs: {path}")
        reference = SOURCE / "references" / f"{window}.npz"
        identity[str(reference)] = sha(reference)
        actor_id, actor = by_window[window]
        identity[actor["receipt"]] = sha(actor["receipt"])
        common = {"key": window, "method": method, "input": run_input, "reference": str(reference),
                  "artifact": {"source_jump_events": artifact["source_jump_events"],
                               "head_neck_relative_deg": artifact["head_neck_relative_deg"]},
                  "actor_id": actor_id, "template": actor["template"]}
        routes.append({**common, "actor_prior": actor["receipt"], "contract": str(args.contract),
                       "mass_kg": key["mass_kg"], "floor_m": key["floor_m"]})
        identity[str(fit / "receipt.json")] = sha(fit / "receipt.json")
        pairs.append({**common, "fit": str(fit), "input_alias": f"{RUNTIME}={SOURCE / 'inputs'}",
                      "selected": record["d_only_selection"]["candidate"],
                      "k4_manifest_passed": record["d_only_selection"]["candidate_passed"]
                      and record["d_only_selection"]["actual_export_passed"]})
    screen = None
    if args.reference_screen:
        from motiogen.evalkit.rom.reference_screen import apply
        routes, dropped = apply(routes, args.reference_screen)
        pairs = [p for p in pairs if p["key"] not in dropped]
        for path in (args.reference_screen, ROOT / "utils/motiogen/evalkit/rom/reference_screen.py"):
            identity[str(path)] = sha(path)
        screen = {"index": str(args.reference_screen), "decision": json.loads(args.reference_screen.read_text())["decision"],
                  "excluded_windows": dropped, "excluded_routes": sum(len(d["routes"]) for d in dropped.values())}
    for path in [args.contract, args.pool, args.actors, K4 / "manifest.json", SOURCE / "artifact_verification.json"] + \
            [ROOT / c for c in CODE]:
        identity[str(path)] = sha(path)
    base = {"schema": "k5-route-registration-v1", "registered_unix_s": time.time(), "code_root": str(ROOT),
            "code_commit_base": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).decode().strip(),
            "scoring_code_root": str(FROZEN), "pool": str(args.pool), "minimum_free_GiB": 80,
            "minimum_available_GiB": 6, "identity": identity}
    rules = {
        "hard_gates": ["actor_prior_gate (model invariant, contract on model, contract on exported trajectory)",
                       "native/export view consistency", "export MOT readback"],
        "target": "frozen K4 strict acceptance (5 deg / 5 cm, native and export views, D and R clocks); target_met / target_not_met",
        "pairing": "same route reviewed for frozen K4 D-only fit with identical views/scorer/audit; K4 trajectories also checked against rajagopal_base",
        "pass_rate": "K5 is not required to match K4 (user decision)",
        "excluded": "TV holdout and Han KX-test untouched",
        "head_neck": "auxiliary head/neck chain still estimated per clip by K (outside the OSIM); disclosed",
        "mapping": "declared_input_rig: one axial mapping per actor and format; clips refuse if their rig departs > 1 mm",
    }
    if screen:
        base["reference_screen"] = screen
        rules["reference_screen"] = "windows discarded by the gold reference screen are not run; reported separately, never as passed"
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / f"s4_bvh_declared{args.suffix}.json",
          {**base, "name": "s4_bvh_declared", "purpose": "S4 main line: declared-body actor prior + fixed-model K5 solve",
           "routes": routes, "rules": rules,
           "counts": {"windows": len({r['key'] for r in routes}), "actors": len(actors["actors"]), "routes": len(routes),
                      "excluded_routes": screen["excluded_routes"] if screen else 0}})
    write(args.output / f"s4_k4_pairing{args.suffix}.json",
          {**base, "name": "s4_k4_pairing", "purpose": "Frozen K4 D-only fits reviewed with the K5 route scorer for pairing",
           "routes": pairs, "rules": rules, "pairing_contract": str(args.contract),
           "counts": {"routes": len(pairs), "k4_manifest_passed": sum(p["k4_manifest_passed"] for p in pairs)}})
    print(len(routes), len(pairs), sum(p["k4_manifest_passed"] for p in pairs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
