#!/usr/bin/env python
"""Gold-set census of finished K5 routes: exported coordinates of each route's selected fit,
checked frame by frame against the gold contract sets on the route actor's gold model.

  actor_prior_rom_census.py --runs RUN_DIR... --actor-indexes INDEX.json... --output OUT.json

Each route's actor is looked up by ``actor_id`` in the gold actor indexes (built under the gold
contract); the check is ``RomConstraint.check`` (exact features by FK).  Read-only on the runs; no
reference motion is read.  Run through scripts/run_capped.sh with the OpenSim Python.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "utils"), str(ROOT / "utils/motiogen")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--actor-indexes", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    from motiogen.evalkit.k.actor_prior import contract as contracts
    from motiogen.evalkit.rom.constraint import RomConstraint
    actors, roms = {}, {}
    for path in args.actor_indexes:
        index = json.loads(path.read_text())
        contract = contracts.load(index["contract"])
        roms[contract["name"]] = RomConstraint(contract["rom"])
        for actor_id, actor in index["actors"].items():
            receipt = json.loads(Path(actor["receipt"]).read_text())
            actors[actor_id] = (receipt["model"]["path"], contract["name"])
    out = {"schema": "k5-rom-census-v1", "runs": {}, "actor_indexes": [str(p) for p in args.actor_indexes]}
    for run in args.runs:
        rows = {}
        for route in sorted((run / "routes").iterdir()):
            result_path = route / "result.json"
            if not result_path.exists():
                continue
            result = json.loads(result_path.read_text())
            if result.get("status") != "completed" or result.get("actor_id") not in actors:
                rows[route.name] = {"status": result.get("status"), "skipped": "not completed or no gold actor"}
                continue
            model, contract_name = actors[result["actor_id"]]
            with np.load(route / "fit/fit.npz") as z:
                labels, coords = [str(n) for n in z["labels"]], z["coords"]
            report = roms[contract_name].check(model, labels, coords)
            rows[route.name] = {"outcome": result["outcome"], "selected": result["selected"], "gold_contract": contract_name,
                                "frames": int(len(coords)), "satisfied": report["satisfied"],
                                "features": {n: {k: f[k] for k in ("frames_outside", "swing_excess_max_deg", "twist_excess_max_deg")}
                                             for n, f in report["features"].items()}}
            print(route.name, result["outcome"], report["satisfied"],
                  {n: f["frames_outside"] for n, f in report["features"].items() if f["frames_outside"]}, flush=True)
        completed = [r for r in rows.values() if "satisfied" in r]
        out["runs"][str(run)] = {"routes": rows, "completed": len(completed),
                                 "outside_gold_sets": sum(not r["satisfied"] for r in completed)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
