#!/usr/bin/env python
"""Derive the K5 same-model candidate pool from the frozen K4 pool.

Every per-clip model field is removed; candidates that become identical are
merged into the first declared name.  Solver settings, early acceptance,
selection policy and coordinated export variants are copied unchanged.
Eligibility is kept only for merged groups whose members all shared one rule.
Revision 3 also compares settings with code defaults made explicit (``SOLVER_DEFAULTS``),
so a candidate that only spells out a default merges into the first equivalent one.
Revision 4 evaluates the same contract-derived rules on the gold contracts the gold runs use
(``GOLD_CONTRACTS``) instead of the base contracts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
FROZEN_POOL = DATA / "outputs/evalkit_k4_20261117/closure_budget_v3_checkout/config/evalkit_k4_20261118/closure_budget_v1/pool.json"
FROZEN_POOL_SHA256 = "7e48648207d68460281cc45eaf989cdce6c92216cedd8f2e9e4bb048da7774db"
MODEL_FIELDS = ("independent_geometry", "joint_centres", "shoulder_width_source", "position_trunk_strategy",
                "foot_geometry", "diagnostic_domain", "kinematic_domain", "kinematic_coupling",
                "position_foot_geometry", "trajectory_kinematic_domain", "joint_domain")
DESCRIPTIVE = ("status", "scope", "condition")
CONTRACTS = [ROOT / "config/evalkit_actor_prior_v1/contracts" / f"{n}.json" for n in ("han_native", "rajagopal_base")]
GOLD_CONTRACTS = [ROOT / "config/evalkit_actor_prior_v1/contracts" / f"{n}.json" for n in ("han_gold_v1", "rajagopal_gold_v1")]


# (settings block, key) -> value the solver uses when the key is absent: utils/motiogen/evalkit/k/refinement.py
SOLVER_DEFAULTS = {("refinement", "traversal"): "forward", ("trajectory_refinement", "traversal"): "forward"}


def without_defaults(solver):
    out = dict(solver)
    for (block, key), default in SOLVER_DEFAULTS.items():
        if isinstance(out.get(block), dict) and out[block].get(key) == default:
            out[block] = {k: v for k, v in out[block].items() if k != key}
    return out


def locked_everywhere(contracts):
    sets = [{n for n, c in json.loads(p.read_text())["coordinates"].items() if c["locked"]} for p in contracts]
    return set.intersection(*sets)


def drop_locked(value, locked, removed, path=""):
    """K4 refinement lists named coordinates its per-clip domain had unlocked; contracts lock them."""
    if isinstance(value, dict):
        return {k: drop_locked(v, locked, removed, f"{path}/{k}") for k, v in value.items()}
    if isinstance(value, list) and path.endswith("active_coordinates"):
        kept = [v for v in value if v not in locked]
        if kept != value:
            removed[path] = sorted(set(value) - set(kept))
        return kept
    return value


def secondary_points(locked):
    """Foot points whose position relative to the ankle needs a contract-locked subtalar DOF."""
    return [f"{side}_foot" for side, s in (("left", "l"), ("right", "r")) if f"subtalar_angle_{s}" in locked]


def revise(value, secondary):
    """Revision 2: unreachable distal targets are secondary in every refinement objective."""
    if isinstance(value, dict):
        out = {k: revise(v, secondary) for k, v in value.items()}
        for key in ("refinement", "trajectory_refinement"):
            if isinstance(out.get(key), dict):
                out[key] = {**out[key], "secondary_targets": secondary}
        return out
    return value


REVISION_2 = {
    "secondary_targets": "contract-derived: subtalar locked in every contract, so the ankle-to-foot direction has one DOF "
                         "relative to the shank and BVH/Han 3-DOF ankle input is not generally reachable "
                         "(window 000 probe: >=51deg p95 irreducible with exact proximal chain)",
    "rotation_fallback": "geodesic_projection: SO(3) fallback intervals use the in-domain rotation nearest the geodesic "
                         "instead of linear Euler coordinates (S3 acromial_l worst case 32.6deg -> 18.6deg)",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        args.output = ROOT / "config/evalkit_actor_prior_v1" / ("k5_pool.json" if args.revision == 1 else f"k5_pool_v{args.revision}.json")
    contracts = GOLD_CONTRACTS if args.revision >= 4 else CONTRACTS
    raw = FROZEN_POOL.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FROZEN_POOL_SHA256:
        raise ValueError("Frozen K4 pool changed")
    frozen = json.loads(raw)
    groups, order = {}, []
    locked, removed = locked_everywhere(contracts), {}
    for name, candidate in frozen["candidates"].items():
        solver = {k: v for k, v in candidate.items() if k not in MODEL_FIELDS + DESCRIPTIVE}
        solver = drop_locked(solver, locked, removed, f"/candidates/{name}")
        solver["version"] = "k5-fit-1"
        key = json.dumps(without_defaults(solver) if args.revision >= 3 else solver, sort_keys=True)
        if key not in groups:
            groups[key] = {"name": name, "members": [], "solver": solver}
            order.append(key)
        groups[key]["members"].append(name)
    requirements = frozen.get("candidate_requirements", {})
    candidates, kept_requirements, merges = {}, {}, {}
    for key in order:
        group = groups[key]
        rules = {json.dumps({k: v for k, v in requirements.get(m, {}).items() if k == "input_rig"}, sort_keys=True)
                 for m in group["members"]}
        candidates[group["name"]] = {**group["solver"],
                                     "scope": "Same frozen actor model for every candidate; solver settings copied from K4"}
        if len(rules) == 1 and json.loads(next(iter(rules))):
            kept_requirements[group["name"]] = json.loads(next(iter(rules)))
        merges[group["name"]] = {"k4_members": group["members"],
                                 "eligibility": kept_requirements.get(group["name"], "all formats"),
                                 "eligibility_rule": "kept only if every merged K4 member had the same input_rig rule"}
    pool = {k: v for k, v in frozen.items() if k not in ("candidates", "candidate_requirements", "status")}
    pool.update(version="k5-candidate-pool-1",
                status="K5 same-model candidate bank derived from frozen K4 pool; development only",
                candidates=candidates, candidate_requirements=kept_requirements,
                derivation={"source": str(FROZEN_POOL), "source_sha256": FROZEN_POOL_SHA256,
                            "removed_model_fields": list(MODEL_FIELDS), "merges": merges,
                            "contract_locked_coordinates": sorted(locked),
                            "contract_locked_refinement_coordinates_removed": removed,
                            "contracts": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in contracts},
                            "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                            "unchanged": ["selection_thresholds", "selection_policy", "selection_include_export_path",
                                          "coordinated_export_variants", "candidate_budget", "candidate order"]})
    if args.revision >= 2:
        secondary = secondary_points(locked)
        pool["candidates"] = {name: {**revise(c, secondary), "rotation_fallback": "geodesic_projection"}
                              for name, c in pool["candidates"].items()}
        pool["coordinated_export_variants"] = revise(pool["coordinated_export_variants"], secondary)
        pool["revision"] = 2
        pool["derivation"]["revision_2"] = {**REVISION_2, "secondary_points": secondary,
                                            "unchanged": "all K4 weights, budgets, selection and candidate order"}
    if args.revision >= 3:
        pool["revision"] = 3
        pool["derivation"]["revision_3"] = {
            "solver_defaults": {f"{b}.{k}": v for (b, k), v in SOLVER_DEFAULTS.items()},
            "reason": "revision 2 kept rig_arm_domain_centres, which differs from balanced_targets only by an explicit "
                      "default traversal; gold smoke 20261124: identical selection metrics in 15/15 full-pool routes "
                      "(base and coordinated), 10.1 of 80.3 route-hours",
            "unchanged": "revision 2 settings of every kept candidate, budgets, selection and relative candidate order"}
    if args.revision == 4:
        pool["revision"] = 4
        pool["derivation"]["revision_4"] = {
            "contracts": [str(p) for p in contracts],
            "reason": "revisions 2-3 derived the locked coordinates from the base contracts (subtalar locked), but the gold "
                      "runs use the gold contracts (subtalar free): every candidate kept the feet secondary and the rig leg "
                      "paths dropped the subtalar. Gold smoke 20261124: 6 of 29 routes miss only right_foot_axis; "
                      "per-frame reach probe, feet primary with the unchanged K4 weights: right foot p95 046 8.4->5.2, "
                      "028 8.6->7.7, 000 10.5->8.4 deg",
            "unchanged": "every K4 weight, budget, selection rule, the revision 3 merge and candidate order"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(pool, indent=1) + "\n")
    print(json.dumps(merges, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
