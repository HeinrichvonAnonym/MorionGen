#!/usr/bin/env python
"""Snapshot progress of one or more K5 actor-prior runs and host resources."""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "utils"), str(ROOT / "utils/motiogen")]
from motiogen.evalkit.k.actor_prior.stop_rule import evaluate as stop_rule  # noqa: E402


def mem_gib():
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":")
        info[key] = int(value.strip().split()[0]) * 1024
    return {k: info[k] / 1024 ** 3 for k in ("MemTotal", "MemAvailable", "MemFree", "Cached", "Buffers")}


def disk_gib(path):
    import shutil
    u = shutil.disk_usage(path)
    return {"free_GiB": u.free / 1024 ** 3, "used_GiB": u.used / 1024 ** 3}


def route_stats(run: Path):
    rows = []
    for file in sorted((run / "routes").glob("*/result.json")) if (run / "routes").exists() else []:
        rows.append(json.loads(file.read_text()))
    status = Counter(r.get("status") for r in rows)
    outcome = Counter(r.get("outcome") for r in rows if r.get("status") == "completed")
    hard = sum(1 for r in rows if r.get("hard_gates_passed") is False)
    failed = [r for r in rows if r.get("status") == "failed"]
    return {
        "finished": len(rows),
        "status": dict(status),
        "outcome": dict(outcome),
        "hard_gate_failed_completed": hard,
        "failed_errors": [r.get("error", "")[:160] for r in failed[:5]],
        "stop_rule": stop_rule(rows),
        "target_met_rate": (outcome.get("target_met", 0) / max(1, sum(outcome.values()))),
        "hard_gate_pass_rate": (
            (sum(outcome.values()) - outcome.get("hard_gate_failed", 0)) / max(1, sum(outcome.values()))
            if sum(outcome.values()) else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--write", type=Path)
    args = parser.parse_args()
    snap = {"unix_s": time.time(), "mem": mem_gib(), "runs": {}}
    for run in args.runs:
        progress = json.loads((run / "progress.json").read_text()) if (run / "progress.json").exists() else {}
        summary = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else None
        snap["runs"][str(run)] = {
            "progress": progress,
            "summary": summary,
            "routes": route_stats(run),
            "disk": disk_gib(run) if run.exists() else None,
        }
    text = json.dumps(snap, indent=1)
    if args.write:
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    raise SystemExit(main())
