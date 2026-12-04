"""Batch stop rule for K5 runs (user rule, 2026-11-22).

Stop when the sample is statistically readable, more than 30% of routes miss the
target, and the misses are large in absolute terms.  Every completed route that
is not ``target_met`` counts; failure classes are reported beside the rule and
never remove a route from it.

Numbers below are conventions, not derived:
* ``MIN_ROUTES``: smallest sample read at all;
* the rate is "above 30%" when the Wilson 95% lower bound exceeds it;
* "large" is the median, over failing routes, of the worst failed p95 / target
  being at least ``LARGE_RATIO`` (10 deg / 10 cm for the 5 deg / 5 cm target).
"""
from __future__ import annotations

import math
from collections import Counter
from statistics import median

MIN_ROUTES = 10
RATE = 0.30
Z = 1.96
LARGE_RATIO = 2.0


def wilson(failures, n, z=Z):
    if n == 0:
        return 0.0, 1.0
    p = failures / n
    centre, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n)


def worst_ratio(result):
    ratios = [m["p95"] / m["target"] for m in result.get("failed_metrics", [])
              if m.get("status") == "target_failed" and m.get("p95") is not None and m.get("target")]
    return max(ratios) if ratios else None


def evaluate(results):
    done = [r for r in results if r.get("status") == "completed"]
    failing = [r for r in done if r.get("outcome") != "target_met"]
    low, high = wilson(len(failing), len(done))
    ratios = [x for x in map(worst_ratio, failing) if x is not None]
    large = median(ratios) if ratios else None
    readable = len(done) >= MIN_ROUTES
    classes = Counter("+".join((r.get("failure_classes") or {}).get("classes") or ["unlabelled"]) for r in failing)
    return {
        "completed": len(done), "failing": len(failing), "errored": sum(r.get("status") == "failed" for r in results),
        "failure_rate": len(failing) / len(done) if done else None, "wilson95": [low, high],
        "median_worst_failed_ratio": large, "readable": readable,
        "rate_above": readable and low > RATE, "large": large is not None and large >= LARGE_RATIO,
        "stop": readable and low > RATE and large is not None and large >= LARGE_RATIO,
        "failing_by_class": dict(classes),
        "rule": {"min_routes": MIN_ROUTES, "rate": RATE, "z": Z, "large_ratio": LARGE_RATIO,
                 "source": "user rule; numeric thresholds are conventions, not derived"},
    }
