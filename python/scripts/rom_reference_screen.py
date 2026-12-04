#!/usr/bin/env python3
"""Discard whole windows whose original reference exceeds the gold contract (before any K fit).

    rom_reference_screen.py --output DIR [--config config/evalkit_rom_v1/reference_screen.json] [--workers N]

One row per distinct window of the configured registrations, screened on the gold actor of that window
(``evalkit.rom.reference_screen``).  ``index.json`` lists ``excluded_windows``; registrations take it
through ``--reference-screen``.  Reads references and actor models only, never a K output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
sys.path[:0] = [str(ROOT / "utils"), str(ROOT / "utils/motiogen")]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def windows(config):
    """key -> reference, gold actor model and contract; one window must map to one reference and actor."""
    actors, out = {}, {}
    for path in config["actor_indexes"]:
        index = json.loads((DATA / path).read_text())
        for actor_id, actor in index["actors"].items():
            receipt = json.loads(Path(actor["receipt"]).read_text())
            actors[actor_id] = {"receipt": actor["receipt"], "model": receipt["model"]["path"],
                                "contract": str((ROOT / index["contract"]).resolve())}
    for path in config["registrations"]:
        for route in json.loads((ROOT / path).read_text())["routes"]:
            row = {"key": route["key"], "reference": route["reference"], "actor_id": route["actor_id"],
                   **actors[route["actor_id"]], "registration": path}
            if route["key"] in out and any(out[route["key"]][k] != row[k] for k in ("reference", "actor_id")):
                raise ValueError(f"Window {route['key']} has more than one reference or actor")
            out.setdefault(route["key"], row)
    return out


def one(args):
    import opensim as osim
    osim.Logger.setLevelString("error")
    from motiogen.evalkit.rom.reference_screen import screen
    row, config = args
    result = screen(row["reference"], row["model"], row["contract"], config["exclude_on"], config["target_deg"])
    identity = {k: [row[k], sha(row[k])] for k in ("reference", "model", "contract", "receipt")}
    return {**row, **result, "identity": identity}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "config/evalkit_rom_v1/reference_screen.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError(f"Output exists: {args.output}")
    config = json.loads(args.config.read_text())
    rows = windows(config)
    started = time.time()
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        for r in pool.map(one, [(row, config) for row in rows.values()]):
            print(f"{r['key']} excluded={r['excluded']} " + "; ".join(
                f"{x['witness']} {x['excess_p95_deg']:.1f}" if "excess_p95_deg" in x else f"{x['witness']} {x['infeasible_fraction']:.3f}"
                for x in r["reasons"]), flush=True)
            results.append(r)
    from motiogen.evalkit.rom.constraint import implementation
    excluded = {r["key"]: {"actor_id": r["actor_id"], "reasons": r["reasons"]} for r in results if r["excluded"]}
    index = {
        "schema": "k5-rom-reference-screen-v1",
        "config": [str(args.config), sha(args.config)],
        "decision": config["decision"],
        "registrations": {p: sha(ROOT / p) for p in config["registrations"]},
        "actor_indexes": {p: sha(DATA / p) for p in config["actor_indexes"]},
        "rom_implementation": implementation(),
        "code": {p: sha(ROOT / p) for p in ("utils/motiogen/evalkit/rom/reference_screen.py",
                                             "utils/motiogen/evalkit/rom/twist_witness.py",
                                             "utils/motiogen/evalkit/k/actor_prior/reachability.py",
                                             "python/scripts/rom_reference_screen.py")},
        "windows": len(results),
        "excluded_windows": excluded,
        "rows": sorted(results, key=lambda r: r["key"]),
        "elapsed_s": time.time() - started,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "index.json").write_text(json.dumps(index, indent=1))
    print(json.dumps({"windows": len(results), "excluded": {k: [x["witness"] for x in v["reasons"]] for k, v in excluded.items()}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
