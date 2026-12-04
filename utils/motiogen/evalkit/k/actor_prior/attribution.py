"""Failure classes for strict-acceptance misses of one scored K5 candidate.

Classes never change ``target_not_met``; they say where a miss comes from:

* ``interpolation``: fails in the export view only;
* ``input_transport``: F reproduces D (F-D p95 below ``F_D_NEGLIGIBLE``) while D misses R;
  temporal limits are increases over D, so they are never input transport;
* ``non_physiological_input`` (gold contracts, i.e. with a ``rom`` block): the input demands a pose
  outside the gold range of motion: a hinge angle whose input p95 lies more than the target outside the
  gold range (``reachability`` witness), or a segment/point distal to a ball joint whose input set
  witness (``rom.constraint`` input witness, minimum over unobservable proximal-frame tilts) has a p95
  excess above the target;
* ``contract_limited`` (v1 contracts): a target whose reachability needs a contract-locked DOF
  (declared ``secondary_targets``, e.g. feet under a locked subtalar), or a hinge
  angle whose input p95 lies more than the target outside the contract range
  (``reachability`` witness; a lower bound on the fitted error, not a rule);
* ``fit_residual``: everything else, i.e. a solver miss inside the contract.  Under a gold contract the
  pool's declared secondary targets no longer stand for a locked DOF, so their misses stay here.
"""
from __future__ import annotations

import json
from pathlib import Path

# Engineering convention, not derived: 1% of the 5deg/5cm acceptance target.
F_D_NEGLIGIBLE = 0.05


def p95(score, pair, metric):
    if metric == "head_relative_thorax_deg":
        return (score.get("head_neck_rotation_comparisons", {}).get(pair) or {}).get("full", {}).get("p95")
    node = score["comparisons"][pair]["full"]
    parts = metric.split("/")
    if parts[0] == "positions_cm":
        node = next((v for v in node["positions_cm"].values() if isinstance(v, dict) and parts[1] in v), {})
        parts = parts[1:]
    for part in parts:
        node = node.get(part, {}) if isinstance(node, dict) else {}
    return node.get("p95") if isinstance(node, dict) else None


def failed(acceptance):
    """Every miss that blocks ``target_met``: required targets, temporal limits, window coverage."""
    return {(clock, m["metric"]) for clock, body in acceptance.items()
            for m in body["required"] + body.get("temporal", []) + body.get("full_window_coverage", [])
            if m["status"] not in ("passed", "unobservable")}


def secondary_metric(metric, secondary_points):
    for point in secondary_points:
        if metric in (f"directions_deg/{point}_axis", f"positions_cm/{point}/world") or metric.startswith(f"{point}_axis/"):
            return True
    return False


def witnessed(metric, witnesses, target=5.0):
    """Scored joint angle whose reachability witness alone exceeds the target."""
    if not metric.startswith("joint_angles_deg/"):
        return False
    excess = (witnesses or {}).get(metric.split("/", 1)[1], {}).get("excess_p95_deg")
    return excess is not None and excess > target


def set_witnessed(metric, witnesses, target=5.0):
    """Segment direction or point distal to a ball joint whose input set witness exceeds the target."""
    if metric.startswith("joint_angles_deg/"):
        return False
    parts = set(metric.split("/"))
    for w in ((witnesses or {}).get("rom_sets") or {}).values():
        if w.get("excess_p95_deg") is not None and w["excess_p95_deg"] > target and parts & set(w["metrics"]):
            return True
    return False


def classify(score, native_acceptance, export_acceptance, secondary_points=(), witnesses=None, gold_contract=False):
    native, export = failed(native_acceptance), failed(export_acceptance)
    metrics = {}
    for clock, metric in sorted(native | export):
        values = {pair: p95(score, pair, metric) for pair in ("D-R", "F-D", "F-R")}
        if (clock, metric) not in native:
            kind = "interpolation"
        elif values["F-D"] is not None and values["F-D"] < F_D_NEGLIGIBLE:
            kind = "input_transport"
        elif gold_contract and (witnessed(metric, witnesses) or set_witnessed(metric, witnesses)):
            kind = "non_physiological_input"
        elif not gold_contract and (secondary_metric(metric, secondary_points) or witnessed(metric, witnesses)):
            kind = "contract_limited"
        else:
            kind = "fit_residual"
        entry = metrics.setdefault(metric, {"class": kind, "clocks": [], "native_D_clock_p95": values})
        entry["clocks"].append(clock)
    classes = sorted({m["class"] for m in metrics.values()})
    return {"classes": classes, "metrics": metrics, "F_D_negligible": F_D_NEGLIGIBLE,
            "secondary_points": list(secondary_points), "range_witnesses": witnesses, "gold_contract": gold_contract}


def classify_review(review_dir, secondary_points=(), witnesses=None, gold_contract=False):
    review_dir = Path(review_dir)
    read = lambda name: json.loads((review_dir / name).read_text())
    return classify(read("native_score.json"), read("native_score.json.acceptance.json"),
                    read("export_score.json.acceptance.json"), secondary_points, witnesses, gold_contract)


def gold(contract_path):
    """Whether a contract carries a gold range-of-motion block (K5 contract v2)."""
    return bool(json.loads(Path(contract_path).read_text()).get("rom"))


def candidate_secondary(pool, candidate):
    """Declared secondary points of a pool candidate (``__coordinated`` variants share their base)."""
    config = pool["candidates"].get(candidate) or pool["candidates"].get(candidate.split("__")[0], {})
    return list(config.get("refinement", {}).get("secondary_targets", []))
