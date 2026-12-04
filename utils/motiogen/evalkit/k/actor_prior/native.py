"""Native-model actor (control D): a dataset-declared OSIM used verbatim except for the root policy.

The permitted changes are the contract's root policy (world-free pelvis) and, for
a gold contract (``rom`` block, K5 contract v2), the coordinates it flags
``rom_gold_*``; every other coordinate, joint and coupler must already equal the
contract, so applying it is checked to touch only those coordinates.  Native markers are
removed because markers belong to the observation mapping, not to the actor.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from . import contract as contracts
from .model import body_digest, sha256, strip_markers


def build_native(native_model, contract_path, out):
    import opensim as osim
    contract = contracts.load(contract_path)
    before = {i["coordinate"] for i in contracts.verify_model(native_model, contract) if "coordinate" in i}
    structural = [i for i in contracts.verify_model(native_model, contract) if "coordinate" not in i]
    roots = {name for name, c in contract["coordinates"].items() if c["role"] == "root_world"}
    gold = {name for name, c in contract["coordinates"].items()
            if contract.get("rom") and str((c.get("flag") or {}).get("class", "")).startswith("rom_gold_")}
    if structural or before - roots - gold:
        raise ValueError(f"Native model differs from contract outside the root: {structural[:3]} {sorted(before - roots - gold)}")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        model = osim.Model(str(native_model))
        contracts.apply(model, contract)
        model.finalizeConnections()
        model.initSystem()
        domained = Path(folder) / "domained.osim"
        model.printToXML(str(domained))
        strip_markers(domained, out)
    issues = contracts.verify_model(out, contract)
    if issues:
        raise ValueError(f"Native actor model violates contract: {issues[:3]}")
    return {"source_model": str(native_model), "source_sha256": sha256(native_model),
            "source_body_digest": body_digest(native_model), "root_policy_applied_to": sorted(before & roots),
            "gold_rom_applied_to": sorted(before & gold),
            "model_sha256": sha256(out), "body_digest": body_digest(out),
            "contract_sha256": contract["contract_sha256"],
            "scope": "Dataset-declared native model; root ranges set to the contract root policy and, for gold contracts, "
                     "the gold range-of-motion coordinates set to the contract; markers removed"}
