#!/usr/bin/env python3
"""Split-attribution ledger for completed K5 routes (classes: ``actor_prior.attribution``).

  actor_prior_attribution.py OUT.json RUN_DIR [RUN_DIR ...] [--pool POOL.json] [--probe reach.json ...] [--witnesses]

``--pool`` supplies declared ``secondary_targets``; without it no miss is
labelled ``contract_limited`` and contract-limited targets stay ``fit_residual``.
Routes registered with a gold contract (``rom`` block) use ``non_physiological_input``
instead of ``contract_limited`` (``--witnesses`` supplies the evidence).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "utils"), str(ROOT / "utils/motiogen")]
from motiogen.evalkit.k.actor_prior.attribution import F_D_NEGLIGIBLE, candidate_secondary, classify_review, gold  # noqa: E402
from motiogen.evalkit.k.actor_prior.reachability import input_witnesses  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--probe", nargs="*", type=Path, default=[])
    parser.add_argument("--witnesses", action="store_true", help="contract-range witnesses for missed routes (OpenSim)")
    args = parser.parse_args()
    pool = json.loads(args.pool.read_text()) if args.pool else {"candidates": {}}
    module = ROOT / "utils/motiogen/evalkit/k/actor_prior/attribution.py"
    ledger = {"schema": "k5-split-attribution-v3", "F_D_negligible": F_D_NEGLIGIBLE,
              "attribution_module_sha256": hashlib.sha256(module.read_bytes()).hexdigest(),
              "F_D_negligible_source": "convention: 1% of the 5deg/5cm target; not derived",
              "pool": str(args.pool) if args.pool else None, "runs": {}}
    for run in args.runs:
        routes = []
        registered = {f"{r['key']}_{r['method']}": r for r in json.loads((run / "registration.json").read_text())["routes"]}
        for route in sorted((run / "routes").iterdir()):
            if not (route / "result.json").exists():
                continue
            result = json.loads((route / "result.json").read_text())
            if result.get("status") != "completed":
                continue
            witness = None
            spec = registered[route.name]
            if result["outcome"] != "target_met" and args.witnesses:
                try:
                    witness = input_witnesses(route / "fit/candidates" / result["selected"] / "model.osim", spec["input"], spec["method"],
                                              spec.get("contract"))
                except Exception as error:
                    witness = {"error": str(error)}
            classes = classify_review(route / "visited" / result["selected"], candidate_secondary(pool, result["selected"]), witness,
                                      bool(spec.get("contract")) and gold(spec["contract"]))
            routes.append({"route": route.name, "outcome": result["outcome"], "selected": result["selected"], **classes})
        metric_class = defaultdict(Counter)
        for r in routes:
            for metric, value in r["metrics"].items():
                metric_class[metric][value["class"]] += 1
        ledger["runs"][run.name] = {
            "completed": len(routes), "outcomes": dict(Counter(r["outcome"] for r in routes)),
            "routes_by_class_set": dict(Counter("+".join(r["classes"]) or "none" for r in routes)),
            "metric_class_counts": {m: dict(c) for m, c in sorted(metric_class.items())},
            "routes": routes}
    ledger["reachability_probes"] = []
    for probe in args.probe:
        data = json.loads(probe.read_text())
        ledger["reachability_probes"].append({
            "file": str(probe), "fit": data["fit"], "candidate": data["candidate"], "frames": len(data["frames"]),
            "variants": {name: {kind: {k: round(v["p95"], 3) for k, v in values.items()}
                                for kind, values in variant["summary"].items()}
                         for name, variant in data["variants"].items()}})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(ledger, indent=1, allow_nan=False) + "\n")
    print(json.dumps({run: {k: v for k, v in body.items() if k != "routes"} for run, body in ledger["runs"].items()}, indent=1))


if __name__ == "__main__":
    main()
