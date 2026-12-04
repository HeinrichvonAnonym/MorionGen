#!/usr/bin/env python
"""Smoke gate: stop rule on a finished K5 smoke, with ledger classes and paired baselines.

  actor_prior_smoke_gate.py OUT.json RUN_DIR LEDGER.json [--v1 RUN_DIR ...] [--k4 PAIRING_REGISTRATION.json]

The rule counts every completed route that is not target_met (no class is
excused); ``reopen_allowed`` is only the rule outcome, the batch decision stays
with the user.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "utils"), str(ROOT / "utils/motiogen")]
from motiogen.evalkit.k.actor_prior.stop_rule import evaluate  # noqa: E402


def results(run):
    return {f.parent.name: json.loads(f.read_text()) for f in sorted((run / "routes").glob("*/result.json"))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--v1", nargs="*", type=Path, default=[])
    parser.add_argument("--k4", type=Path)
    parser.add_argument("--decision", default=None, help="recorded batch decision and its reason")
    args = parser.parse_args()
    registration = json.loads((args.run / "registration.json").read_text())
    ledger = {r["route"]: r for body in json.loads(args.ledger.read_text())["runs"].values() for r in body["routes"]}
    current = results(args.run)
    for key, value in current.items():
        if key in ledger:
            value["failure_classes"] = {k: ledger[key][k] for k in ("classes", "metrics")}
    origin = registration["route_origin"]
    parts = {"all": list(current), "named": [k for k in current if origin[k]["selection"] == "named"],
             "random": [k for k in current if origin[k]["selection"] != "named"]}
    v1 = {k: v for run in args.v1 for k, v in results(run).items()}
    k4 = ({f"{r['key']}_{r['method']}": r["k4_manifest_passed"] for r in json.loads(args.k4.read_text())["routes"]}
          if args.k4 else {})
    rows = []
    for key, value in sorted(current.items()):
        worst = max((m["p95"] / m["target"] for m in value.get("failed_metrics", []) if m.get("p95") is not None
                     and m.get("target") and m["status"] == "target_failed"), default=None)
        rows.append({"route": key, "selection": origin[key]["selection"], "outcome": value.get("outcome"),
                     "hard_gates_passed": value.get("hard_gates_passed"), "selected": value.get("selected"),
                     "classes": (value.get("failure_classes") or {}).get("classes"), "worst_failed_ratio": worst,
                     "v1_outcome": (v1.get(key) or {}).get("outcome"), "k4_frozen_passed": k4.get(key),
                     "elapsed_s": value.get("elapsed_s")})
    rule = {name: evaluate([current[k] for k in keys]) for name, keys in parts.items()}
    paired = Counter((r["v1_outcome"], r["outcome"]) for r in rows if r["v1_outcome"])
    gate = {"schema": "k5-smoke-gate-v1", "run": str(args.run), "registration": registration["name"],
            "pool": registration["pool"], "pool_revision": registration.get("pool_revision"),
            "ledger": str(args.ledger), "stop_rule": rule, "reopen_allowed_by_rule": not rule["all"]["stop"],
            "decision": args.decision,
            "hard_gates": Counter(str(r["hard_gates_passed"]) for r in rows),
            "paired_v1_to_v2": {f"{a}->{b}": n for (a, b), n in paired.items()},
            "k4_frozen_passed_on_failing": Counter(str(r["k4_frozen_passed"]) for r in rows if r["outcome"] != "target_met"),
            "routes": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(gate, indent=1, default=dict) + "\n")
    print(json.dumps({k: v for k, v in gate.items() if k != "routes"}, indent=1, default=dict))


if __name__ == "__main__":
    main()
