#!/usr/bin/env python3
"""Development gate on a finished K5 smoke (rules: ``actor_prior.dev_gate``).

  actor_prior_dev_gate.py RUN_DIR OUT.json [--config config/evalkit_actor_prior_v1/dev_gate_v1.json]

The gate routes are the config's registration minus the windows its reference screen discarded;
the run must have registered exactly those routes.  The batch decision stays with the user.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "utils"), str(ROOT / "utils/motiogen")]
DATA = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
from motiogen.evalkit.k.actor_prior.dev_gate import evaluate  # noqa: E402


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "config/evalkit_actor_prior_v1/dev_gate_v1.json")
    parser.add_argument("--allow-extra", action="store_true", help="earlier runs that also hold now-discarded routes")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    registration = ROOT / config["routes"]["registration"]
    screen = DATA / config["routes"]["reference_screen"]
    dropped = set(json.loads(screen.read_text())["excluded_windows"])
    expected = {f"{r['key']}_{r['method']}" for r in json.loads(registration.read_text())["routes"] if r["key"] not in dropped}
    registered = {f"{r['key']}_{r['method']}" for r in json.loads((args.run / "registration.json").read_text())["routes"]}
    if expected - registered or (registered - expected and not args.allow_extra):
        raise ValueError(f"Run routes differ from the gate routes: missing {sorted(expected - registered)}, "
                         f"extra {sorted(registered - expected)}")
    result = evaluate(args.run, expected, config["head_neck_relaxation"])
    gate = {"schema": "k5-dev-gate-result-v1", "run": str(args.run), "config": str(args.config),
            "identity": {str(p): sha(p) for p in (args.config, registration, screen, args.run / "registration.json",
                                                  ROOT / "utils/motiogen/evalkit/k/actor_prior/dev_gate.py")},
            "excluded_windows": sorted(dropped), "extra_routes_not_gated": sorted(registered - expected), **result,
            "decision": "the 600+ batch stays with the user"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(gate, indent=1) + "\n")
    print(json.dumps({k: v for k, v in gate.items() if k not in ("rows", "identity")}, indent=1))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
