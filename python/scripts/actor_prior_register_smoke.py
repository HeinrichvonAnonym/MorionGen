#!/usr/bin/env python
"""Register a K5 smoke before running: routes re-used from existing registrations, a new pool.

  actor_prior_register_smoke.py --name NAME --pool POOL.json --output REG.json \
      --from REG.json KEY_METHOD [KEY_METHOD ...] [--from REG.json ...] \
      [--random REG.json N SEED]

Every data file of the source registrations is re-hashed and must be unchanged;
code and pool hashes are taken now.  ``--random`` draws N further routes of that
registration uniformly (numpy ``default_rng(SEED)``), excluding the named ones,
so the smoke has an unselected part beside the stress cases.  ``--actor-indexes``
replaces each route's actor prior and contract by the same actor in other actor
indexes (e.g. built under a gold contract), everything else unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CODE = ["utils/motiogen/evalkit/k/actor_prior/" + n for n in
        ("contract.py", "model.py", "receipt.py", "fitting.py", "declared.py", "native.py", "attribution.py",
         "reachability.py", "stop_rule.py")] + \
       ["utils/motiogen/evalkit/k/" + n for n in ("k4_fitting.py", "candidate_pool.py", "path_variant.py", "fixed_geometry.py",
                                                  "refinement.py", "resampling/model.py", "resampling/coordinated.py",
                                                  "trajectory.py", "trajectory_objective.py", "trajectory_solver.py")] + \
       ["python/scripts/" + n for n in ("actor_prior_run.py", "evalkit_k4_test_evaluate.py", "evalkit_k4_native_export_views.py",
                                        "evalkit_k4_export_audit.py", "actor_prior_han_native.py", "actor_prior_pool.py")] + \
       ["utils/motiogen/evalkit/rom/" + n for n in ("constraint.py", "sets.py", "geometry.py", "gold.py")]
CHANGING = {str(ROOT / c) for c in CODE} | {str(ROOT / "config/evalkit_actor_prior_v1/k5_pool.json")}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--purpose", required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--from", dest="sources", nargs="+", action="append", default=[])
    parser.add_argument("--random", nargs=3, action="append", default=[])
    parser.add_argument("--actor-indexes", nargs="*", type=Path, default=[],
                        help="substitute every route's actor prior and contract by the same actor_id in these indexes")
    parser.add_argument("--exclude-windows", nargs="*", default=[], help="windows never drawn by --random (e.g. held out from development)")
    parser.add_argument("--reference-screen", type=Path, help="index.json of rom_reference_screen.py: its discarded windows are never drawn")
    args = parser.parse_args()
    excluded = set(args.exclude_windows)
    if args.reference_screen:
        excluded |= set(json.loads(args.reference_screen.read_text())["excluded_windows"])
    if args.output.exists():
        raise ValueError(f"Registration exists; registrations are append-only: {args.output}")
    routes, identity, origin, rules, substitution = [], {}, {}, {}, {}
    actors = {}
    for path in args.actor_indexes:
        index = json.loads(path.read_text())
        identity[str(path)] = sha(path)
        for actor_id, actor in index["actors"].items():
            actors[actor_id] = {"actor_prior": actor["receipt"], "contract": str((ROOT / index["contract"]).resolve())}
    def take(source, route):
        if args.actor_indexes:
            key = f"{route['key']}_{route['method']}"
            new = actors[route["actor_id"]]
            substitution[key] = {"from": {k: route[k] for k in ("actor_prior", "contract")}, "to": new}
            route = {**route, **new}
            contract = json.loads(Path(new["contract"]).read_text())
            for path in (new["actor_prior"], json.loads(Path(new["actor_prior"]).read_text())["model"]["path"], new["contract"],
                         *([contract["rom"]["npz"]] if contract.get("rom") else [])):
                identity[str(path)] = sha(path)
        routes.append(route)
        origin[f"{route['key']}_{route['method']}"] = {"registration": str(source), "selection": route.pop("_selection")}
        for path, digest in json.loads(Path(source).read_text())["identity"].items():
            if path in CHANGING or path in identity:
                continue
            if path in json.dumps(route) or "contracts/" in path or path.endswith("index.json") or "manifest" in path \
                    or "artifact_verification" in path:
                if sha(path) != digest:
                    raise ValueError(f"Registered data changed since {source}: {path}")
                identity[path] = digest
    named = set()
    for source, *keys in args.sources:
        registration = json.loads(Path(source).read_text())
        rules[source] = registration["rules"]
        by_key = {f"{r['key']}_{r['method']}": r for r in registration["routes"]}
        for key in keys:
            take(source, {**by_key[key], "_selection": "named"})
            named.add(key)
    for source, count, seed in args.random:
        registration = json.loads(Path(source).read_text())
        rules[source] = registration["rules"]
        pool = sorted(f"{r['key']}_{r['method']}" for r in registration["routes"]
                      if f"{r['key']}_{r['method']}" not in named and r["key"] not in excluded)
        by_key = {f"{r['key']}_{r['method']}": r for r in registration["routes"]}
        for key in np.random.default_rng(int(seed)).choice(pool, int(count), replace=False):
            take(source, {**by_key[str(key)], "_selection": f"random(seed={seed}, n={count}, of={len(pool)})"})
    for path in [args.pool, *(ROOT / c for c in CODE), *([args.reference_screen] if args.reference_screen else [])]:
        identity[str(path)] = sha(path)
    pool = json.loads(args.pool.read_text())
    registration = {
        "schema": "k5-route-registration-v1", "name": args.name, "purpose": args.purpose,
        "registered_unix_s": time.time(), "code_root": str(ROOT),
        "code_commit_base": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).decode().strip(),
        "code_dirty": bool(subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"]).strip()),
        "scoring_code_root": next(json.loads(Path(s[0]).read_text())["scoring_code_root"] for s in args.sources + args.random),
        "pool": str(args.pool), "pool_revision": pool.get("revision", 1),
        "minimum_free_GiB": 80, "minimum_available_GiB": 6, "routes": routes, "identity": identity,
        "route_origin": origin, "rules": {"inherited": rules,
                                          "stop_rule": "utils/motiogen/evalkit/k/actor_prior/stop_rule.py (evaluated on all completed routes)"},
        "counts": {"routes": len(routes), "named": len(named), "random": len(routes) - len(named)},
    }
    if excluded:
        registration["random_exclusions"] = {"windows": sorted(excluded), "declared": sorted(args.exclude_windows),
                                             "reference_screen": str(args.reference_screen) if args.reference_screen else None}
    if substitution:
        registration["actor_substitution"] = {"indexes": [str(p) for p in args.actor_indexes], "routes": substitution,
                                              "rule": "same routes, inputs, mass, floor and pool; only the actor prior and its contract differ"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(registration, indent=1) + "\n")
    print(args.output, json.dumps(registration["counts"]), sorted(origin))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
