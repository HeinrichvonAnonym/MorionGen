"""K5 fixed-actor-model fitting: ``fit_motion(..., actor_prior=..., contract=...)``.

The solver reuses the K4 trajectory machinery (multistart IK, refinement,
temporal candidates, SO(3) resampling, coordinated export paths) but never
builds, rescales or re-domains a model per clip.  Every completed fit carries
an ``actor_prior_gate`` with three checks: the solve model body equals the
actor model, the solve model satisfies the contract, and the exported
coordinates satisfy the contract.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import contract as contracts
from . import receipt as receipts
from .model import axial_mapping, body_digest, joint_domain, sha256, solve_model

FIT_VERSION = "k5-fit-1"
POOL_VERSION = "k5-candidate-pool-1"
# Engineering convention, not derived: twice the 0.5 mm S0 BVH rig-signature residual.
MAPPING_TOLERANCE_M = 1e-3
# Per-clip model interventions of K4; a fixed actor model makes all of them illegal.
from .fixed_settings import FORBIDDEN, validate_settings


def fixed_model(actor_prior_path):
    receipt, contract = receipts.load(actor_prior_path)
    return {"receipt": receipt, "contract": contract, "receipt_path": str(Path(actor_prior_path).resolve())}


def identity(fixed, method):
    return {**receipts.identity(fixed["receipt"], method), "receipt_path": fixed["receipt_path"]}


def clip_mapping(fixed, motion):
    """Axial markers used for this clip and how they relate to the clip's own declared rig."""
    receipt = fixed["receipt"]
    mapping = receipts.mapping(receipt, motion.method)
    rig = motion.provenance.get("input_rig")
    if mapping["source"] == "positions_only":
        if rig:
            raise ValueError("Positions-only mapping declared for a format with an input rig")
        return {}, {"source": "positions_only"}
    if not rig:
        raise ValueError("Axial mapping declared for a format without an input rig")
    own = axial_mapping(receipt["model"]["path"], rig)
    if mapping["source"] == "clip_input_rig":
        return own, {"source": "clip_input_rig", "rig_sha256": motion.provenance["input_geometry"]["sha256"],
                     "markers_sha256": receipts._digest(own)}
    if mapping["source"] != "declared_input_rig" or set(own) != set(mapping["markers"]):
        raise ValueError(f"Unsupported or inconsistent mapping for {motion.method}")
    delta = max(float(np.linalg.norm(np.subtract(own[n]["location"], m["location"]))) for n, m in mapping["markers"].items())
    if delta > MAPPING_TOLERANCE_M:
        raise ValueError(f"Clip rig departs from the actor's declared rig by {delta * 1000:.2f} mm")
    return mapping["markers"], {"source": "declared_input_rig", "clip_rig_marker_max_delta_m": delta,
                                "tolerance_m": MAPPING_TOLERANCE_M}


def prepare_solve_model(out_model, motion, fixed):
    receipt, contract = fixed["receipt"], fixed["contract"]
    markers, mapping_use = clip_mapping(fixed, motion)
    built = solve_model(receipt["model"]["path"], out_model, markers)
    issues = contracts.verify_model(out_model, contract)
    if issues:
        raise ValueError(f"Solve model violates the contract: {issues[:3]}")
    return {"actor_prior": identity(fixed, motion.method), "solve_model": built, "mapping_use": mapping_use,
            "registered_axial_markers": built["registered_axial_markers"],
            "joint_domain": joint_domain(out_model),
            "joint_domain_source": f"Frozen actor model under contract {contract['name']}; no per-clip intervention",
            "geometry_fixed_for_actor": True, "kinematic_only": True, "force_eligible": False}


def clip_search(initialization, model_path):
    """Intersect declared initialization search intervals with the fixed model domain."""
    import opensim as osim
    ranges = initialization.get("search_ranges_deg")
    if not ranges:
        return initialization, {}
    model = osim.Model(str(model_path))
    model.initSystem()
    clipped, changes = {}, {}
    for name, (low, high) in ranges.items():
        coordinate = model.getCoordinateSet().get(name)
        lo, hi = np.rad2deg([coordinate.getRangeMin(), coordinate.getRangeMax()])
        new = [float(max(low, lo)), float(min(high, hi))]
        if new[0] >= new[1]:
            raise ValueError(f"Initialization interval for {name} is outside the actor domain")
        clipped[name] = new
        if new != [low, high]:
            changes[name] = {"declared_deg": [low, high], "used_deg": new}
    return {**initialization, "search_ranges_deg": clipped}, changes


def gate(model_path, labels, coordinates, fixed_identity, contract_path):
    contract = contracts.load(contract_path)
    if contract["contract_sha256"] != fixed_identity["contract_sha256"]:
        raise ValueError("Gate contract differs from the actor prior contract")
    trajectory = contracts.check_trajectory(labels, coordinates, contract, degrees=True)
    model_issues = contracts.verify_model(model_path, contract)
    body = body_digest(model_path)
    rom_sets = None
    if contract.get("rom"):
        from ...rom.constraint import RomConstraint
        rom_sets = RomConstraint(contract["rom"]).check(model_path, labels, coordinates)
    result = {
        "model_invariant": body == fixed_identity["body_digest"],
        "model_contract_satisfied": not model_issues, "model_contract_issues": model_issues,
        "trajectory_contract_satisfied": trajectory["satisfied"], "trajectory": trajectory,
        "rom_sets_satisfied": rom_sets is None or rom_sets["satisfied"], "rom_sets": rom_sets,
        "solve_model_body_digest": body, "actor_body_digest": fixed_identity["body_digest"],
        "contract_path": str(contract_path), "contract_sha256": contract["contract_sha256"],
        "scope": "Exported constraint-consistent coordinates against the declared contract (ranges, locks and, "
                 "for contracts with a rom block, per-frame set membership); tolerance is float noise only",
    }
    result["passed"] = (result["model_invariant"] and result["model_contract_satisfied"]
                        and result["trajectory_contract_satisfied"] and result["rom_sets_satisfied"])
    return result


def fit_motion(run, work, mass, floor, config, *, actor_prior, contract=None):
    """Fit one clip on a frozen actor model; ``contract`` (path) must match the actor prior."""
    settings = json.loads(Path(config).read_text()) if not isinstance(config, dict) else dict(config)
    fixed = fixed_model(actor_prior)
    if contract is not None and contracts.load(contract)["contract_sha256"] != fixed["contract"]["contract_sha256"]:
        raise ValueError("Requested contract differs from the actor prior contract")
    if settings.get("version") == POOL_VERSION:
        from ..candidate_pool import fit as fit_pool
        return fit_pool(run, work, mass, floor, settings, fixed_model=fixed)
    if settings.get("version") != FIT_VERSION:
        raise ValueError("Fixed actor model requires a k5 fit or pool configuration")
    from ..k4_fitting import fit
    return fit(run, work, mass, floor, settings, fixed_model=fixed)
