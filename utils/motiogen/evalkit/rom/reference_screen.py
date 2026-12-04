"""Reference-only window screen against the gold contract, before any K fit.

The evidence is the lower bound behind attribution's ``non_physiological_input``, computed on the
original reference R instead of the K input: knee hinge witnesses
(``k.actor_prior.reachability.witnesses``) and ball-set witnesses (``RomConstraint.input_witness``)
on the frozen gold actor model.  A p95 excess above the acceptance target proves the metric cannot
pass on that model, whatever the solver does, so the whole window is discarded.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def reference_points(path):
    from motiogen.degradation.metrics import points
    from motiogen.evalkit.k.motion import Motion
    with np.load(path) as z:
        names = [str(n) for n in z["names"]]
        named = points(Motion(z["positions"], names, z["times"], "reference"), source=True)
    keys = list(named)
    return np.stack([named[k] for k in keys], axis=1), keys


def decide(hinges, sets, exclude_on, target_deg):
    """Reasons to discard: listed hinges/sets whose p95 excess is above the target; a missing witness is an error."""
    reasons = []
    for kind, witnesses in (("hinges", hinges), ("sets", sets)):
        for name in exclude_on[kind]:
            if name not in witnesses or witnesses[name].get("not_single_coordinate"):
                raise ValueError(f"No exact witness for {name}")
            excess = witnesses[name]["excess_p95_deg"]
            if excess is not None and excess > target_deg:
                reasons.append({"witness": name, "excess_p95_deg": excess, "excess_max_deg": witnesses[name]["excess_max_deg"],
                                "frames_outside": witnesses[name]["frames_outside"], "frames": witnesses[name]["frames"]})
    return reasons


def screen(reference, model_path, contract_path, exclude_on, target_deg):
    from motiogen.evalkit.k.actor_prior.contract import load
    from motiogen.evalkit.k.actor_prior.reachability import witnesses
    from .constraint import RomConstraint
    positions, names = reference_points(reference)
    contract = load(contract_path)
    hinges = witnesses(model_path, positions, names)
    sets = RomConstraint(contract["rom"]).input_witness(model_path, contract, positions, names)
    reasons = decide(hinges, sets, exclude_on, target_deg)
    twists = None
    if exclude_on.get("twist"):
        from .twist_witness import witness as twist_witness
        twists = twist_witness(model_path, positions, names, target_deg)
        reasons += decide_twist(twists, exclude_on["twist"])
    return {"excluded": bool(reasons), "reasons": reasons, "frames": int(len(positions)), "hinges": hinges, "sets": sets,
            "twist": twists}


def decide_twist(twists, sides):
    """Reasons from ``twist_witness``: listed legs whose infeasible-frame fraction proves a p95 above the target."""
    reasons = []
    for side in sides:
        w = twists[side]
        if w["proves_p95_above_e"]:
            reasons.append({"witness": f"{side}_leg_twist", "infeasible_fraction": w["fraction"],
                            "union_fraction": w["union_fraction"], "frames_infeasible": w["frames_infeasible"],
                            "frames": w["frames"]})
    return reasons


def apply(routes, index_path):
    """Routes of windows the screen kept, and the dropped windows with their routes.

    Every window must have been screened on the same reference and the same actor prior receipt."""
    index = json.loads(Path(index_path).read_text())
    screened = {r["key"]: r for r in index["rows"]}
    for route in routes:
        row = screened.get(route["key"])
        if row is None:
            raise ValueError(f"Window {route['key']} was not screened")
        if row["reference"] != route["reference"] or row["receipt"] != route["actor_prior"]:
            raise ValueError(f"Window {route['key']} was screened on another reference or actor prior")
    excluded = index["excluded_windows"]
    dropped = {}
    for route in routes:
        if route["key"] in excluded:
            dropped.setdefault(route["key"], {**excluded[route["key"]], "routes": []})["routes"].append(f"{route['key']}_{route['method']}")
    return [r for r in routes if r["key"] not in excluded], dropped
