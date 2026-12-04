"""Development gate before a K5 batch (``config/evalkit_actor_prior_v1/dev_gate_v1.json``).

A route passes when its selected candidate passes: ``target_met`` with hard gates, or its only
misses are the head-neck metric under the declared transport condition (the degradation misses R,
K reproduces D).  The selector fails a route when a computed candidate passes and the selected
one does not.  The gate passes only if every registered route passes and no selector failed.
"""
from __future__ import annotations

import json
from pathlib import Path

from .attribution import F_D_NEGLIGIBLE, failed, p95


def head_relaxed(score, native_acceptance, export_acceptance, rule):
    """Whether every miss is ``rule['metric']`` with F-D p95 < F_D_NEGLIGIBLE and D-R p95 > target."""
    misses = {metric for _, metric in failed(native_acceptance) | failed(export_acceptance)}
    if misses != {rule["metric"]}:
        return False
    fd, dr = p95(score, "F-D", rule["metric"]), p95(score, "D-R", rule["metric"])
    return fd is not None and dr is not None and fd < F_D_NEGLIGIBLE and dr > rule["target"]


def candidate(review_dir, rule):
    """``met`` | ``head_relaxed`` | ``failed`` for one visited candidate."""
    review_dir = Path(review_dir)
    read = lambda name: json.loads((review_dir / name).read_text())
    review = read("review.json")
    if not review.get("hard_gates_passed"):
        return "failed"
    if review.get("target_met"):
        return "met"
    relaxed = head_relaxed(read("native_score.json"), read("native_score.json.acceptance.json"),
                           read("export_score.json.acceptance.json"), rule)
    return "head_relaxed" if relaxed else "failed"


def route(route_dir, rule):
    route_dir = Path(route_dir)
    result_path = route_dir / "result.json"
    if not result_path.exists():
        return {"status": "missing"}
    result = json.loads(result_path.read_text())
    if result.get("status") != "completed":
        return {"status": "missing", "run_status": result.get("status")}
    visited = {c.name: candidate(c, rule) for c in sorted((route_dir / "visited").iterdir()) if (c / "review.json").exists()}
    selected = result["selected"]
    if selected not in visited:
        raise ValueError(f"Selected candidate has no review: {route_dir.name}/{selected}")
    status = visited[selected]
    passing = sorted(n for n, s in visited.items() if s != "failed")
    return {"status": status, "selected": selected, "visited": visited, "passing_candidates": passing,
            "selector_failed": status == "failed" and bool(passing)}


def evaluate(run_dir, expected_routes, rule):
    rows = {key: route(Path(run_dir) / "routes" / key, rule) for key in sorted(expected_routes)}
    passed = [k for k, r in rows.items() if r["status"] in ("met", "head_relaxed")]
    return {"passed": len(passed) == len(rows) and not any(r.get("selector_failed") for r in rows.values()),
            "routes": len(rows), "met": sorted(k for k, r in rows.items() if r["status"] == "met"),
            "head_relaxed": sorted(k for k, r in rows.items() if r["status"] == "head_relaxed"),
            "failed": sorted(k for k, r in rows.items() if r["status"] == "failed"),
            "missing": sorted(k for k, r in rows.items() if r["status"] == "missing"),
            "selector_failed": sorted(k for k, r in rows.items() if r.get("selector_failed")),
            "rows": rows}
