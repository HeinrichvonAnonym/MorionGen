"""Declared-body actor model: one Rajagopal model per declared skeleton, built once.

Geometry comes only from a declared rest rig (no clip statistics): segment
lengths, joint centres and foot vectors are registered with the existing K
fixed-geometry functions, then the contract domain is applied and markers are
removed.  The builder never reads a reference motion.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from . import contract as contracts
from .model import axial_mapping, body_digest, sha256, strip_markers

DECLARED_BUILD = {
    "independent_geometry": True, "marker_registration": "owned_joint_frame", "joint_centres": "declared_rig",
    "shoulder_width_source": "declared_or_observed", "position_trunk_strategy": "model_prior",
    "foot_geometry": "declared_rig",
}


def build_declared(rig_motion, contract_path, out, mass, settings=None):
    """Return the build receipt; ``out`` receives the marker-free actor model."""
    import opensim as osim
    from ..fixed_geometry import build
    settings = dict(DECLARED_BUILD if settings is None else settings)
    if not rig_motion.provenance.get("input_rig"):
        raise ValueError("Declared-body actor model requires a declared input rig")
    contract = contracts.load(contract_path)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        built = Path(folder) / "built.osim"
        geometry = build(rig_motion, built, mass, settings["independent_geometry"], settings["marker_registration"],
                         settings["joint_centres"], settings["shoulder_width_source"],
                         settings["position_trunk_strategy"], settings["foot_geometry"])
        model = osim.Model(str(built))
        contracts.apply(model, contract)
        model.finalizeConnections()
        model.initSystem()
        domained = Path(folder) / "domained.osim"
        model.printToXML(str(domained))
        strip_markers(domained, out)
    issues = contracts.verify_model(out, contract)
    if issues:
        raise ValueError(f"Declared actor model violates contract: {issues[:3]}")
    keep = ("targets", "before", "after", "body_scales", "torso", "joint_centres", "foot_geometry")
    return {"settings": settings, "mass_kg": mass, "geometry": {k: geometry[k] for k in keep if k in geometry},
            "rig_sha256": rig_motion.provenance["input_geometry"]["sha256"],
            "model_sha256": sha256(out), "body_digest": body_digest(out),
            "contract_sha256": contract["contract_sha256"],
            "scope": "Declared rest rig only; segment lengths, centres and foot vectors fixed for the actor"}


def format_mapping(actor_model, motion):
    rig = motion.provenance.get("input_rig")
    if not rig:
        return {"source": "positions_only", "source_sha256": None, "markers": {}}
    return {"source": "declared_input_rig", "source_sha256": motion.provenance["input_geometry"]["sha256"],
            "markers": axial_mapping(actor_model, rig)}
