#!/usr/bin/env python
"""S1: generate and freeze the han_native and rajagopal_base model contracts.

han_native is taken verbatim from the Han KX-dev KINEMATICS models.  The script
first regenerates the contract from every KX-dev B3D model listed in the S0
receipt and refuses to freeze unless they are identical.  rajagopal_base is the
K base model's declared domain (subtalar/MTP already locked there, no knee
coupling extension).  Both use the K5 world-free root policy.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("k5_contract", ROOT / "utils/motiogen/evalkit/k/actor_prior/contract.py")
contract = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(contract)
BASE = Path.home() / ".local/share/opensimcreator/resources/OpenSimCreator/models/RajagopalModel/RajagopalLaiUhlrich2023.osim"

HAN_FLAGS = {
    **{name: {"class": "dataset_declared_nonphysiological",
              "note": "Right shoulder declared +/-10 rad in every Han KX-dev model while the left keeps the base range; likely an AddB processing artefact. Kept verbatim by user decision (per_dataset contract)."}
       for name in ("arm_flex_r", "arm_add_r", "arm_rot_r")},
    **{name: {"class": "dataset_declared", "note": "Narrower than the Rajagopal base; kept verbatim."}
       for name in ("knee_angle_r", "knee_angle_l", "ankle_angle_r", "ankle_angle_l", "subtalar_angle_r", "subtalar_angle_l",
                    "mtp_angle_r", "mtp_angle_l", "pro_sup_r", "pro_sup_l")},
    **{name: {"class": "dataset_declared_wide", "note": "Pelvis orientation range widened to +/-180 deg in Han; kept verbatim."}
       for name in ("pelvis_tilt", "pelvis_list")},
}
BASE_FLAGS = {
    **{name: {"class": "base_declared_locked", "note": "Locked in the base model; user decision keeps subtalar and MTP locked for BVH and Andy."}
       for name in ("subtalar_angle_r", "subtalar_angle_l", "mtp_angle_r", "mtp_angle_l")},
    **{name: {"class": "base_declared", "note": "Base knee range and polynomial coupling; no high-flexion extension (K4 knee_auxiliary_hermite_v2 is not applied)."}
       for name in ("knee_angle_r", "knee_angle_l", "knee_angle_r_beta", "knee_angle_l_beta")},
}


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def semantic(value: dict) -> dict:
    coordinates = {k: {f: v for f, v in c.items() if f not in ("source", "flag")} for k, c in value["coordinates"].items()}
    return {"coordinates": coordinates, "couplers": value["couplers"], "joint_structure": value["joint_structure"]}


def compare(han: dict, base: dict) -> list:
    rows = []
    for name, h in han["coordinates"].items():
        b = base["coordinates"][name]
        fields = {}
        for field in ("range", "locked", "clamped", "prescribed"):
            if h[field] != b[field]:
                fields[field] = {"han": h[field], "base": b[field]}
        if "declared_source_range" in h and h["declared_source_range"] != b.get("declared_source_range"):
            fields["declared_source_range"] = {"han": h["declared_source_range"], "base": b.get("declared_source_range")}
        if fields:
            if h["motion_type"] == "rotational" and "range" in fields:
                fields["range_deg"] = {"han": [round(math.degrees(v), 3) for v in h["range"]],
                                       "base": [round(math.degrees(v), 3) for v in b["range"]]}
            rows.append({"coordinate": name, "role": h["role"], **fields})
    joints = [j for j in base["joint_structure"] if base["joint_structure"][j] != han["joint_structure"].get(j)]
    return rows, joints


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--han-audit", type=Path, default=ROOT / "develop_logs/test_runs/20261122_actor_prior/s0/han_model_audit.json")
    parser.add_argument("--output", type=Path, default=ROOT / "config/evalkit_actor_prior_v1/contracts")
    args = parser.parse_args()
    audit = json.loads(args.han_audit.read_text())
    paths = [Path(r["models"]["kinematics"]["path"]) for r in audit["records"]]
    for record, path in zip(audit["records"], paths):
        if sha(path) != record["models"]["kinematics"]["sha256"]:
            raise ValueError(f"Han model changed since S0: {path}")
    candidates = [contract.contract_from_model(p, "han_native", {"model": str(p), "model_sha256": sha(p)}, HAN_FLAGS) for p in paths]
    digests = {contract._digest(semantic(c)) for c in candidates}
    if len(digests) != 1:
        raise ValueError(f"Han KX-dev contracts differ: {len(digests)} variants")
    source = paths[0]
    han = contract.contract_from_model(source, "han_native", {
        "model": "Han KX-dev KINEMATICS pass (AddBiomechanics B3D)", "representative_file": str(source),
        "representative_sha256": sha(source), "identical_in": len(paths),
        "s0_receipt": str(args.han_audit), "s0_receipt_sha256": sha(args.han_audit),
        "subjects": sorted({r["subject"] for r in audit["records"]}),
        "decision": "per_dataset: Han actors use the Han native KINEMATICS contract verbatim (user, 2026-11-22)"}, HAN_FLAGS)
    base = contract.contract_from_model(BASE, "rajagopal_base", {
        "model": "RajagopalLaiUhlrich2023 (K biomech.MODEL)", "file": str(BASE), "sha256": sha(BASE),
        "decision": "per_dataset: BVH and Andy use the Rajagopal base contract; subtalar/MTP locked; no high-flexion coupling extension (user, 2026-11-22)"}, BASE_FLAGS)
    for name in ("subtalar_angle_r", "subtalar_angle_l", "mtp_angle_r", "mtp_angle_l"):
        if not base["coordinates"][name]["locked"]:
            raise ValueError(f"Base model does not lock {name}")
    differences, joints = compare(han, base)
    args.output.mkdir(parents=True, exist_ok=True)
    for value in (han, base):
        (args.output / f"{value['name']}.json").write_text(json.dumps(value, indent=1) + "\n")
        contract.load(args.output / f"{value['name']}.json")
    comparison = {
        "schema": "k5-contract-comparison-v1",
        "han_native_sha256": han["contract_sha256"], "rajagopal_base_sha256": base["contract_sha256"],
        "coordinate_differences": differences, "coordinate_difference_count": len(differences),
        "non_root_coordinate_differences": sum(1 for d in differences if d["role"] != "root_world"),
        "joint_structure_differences": joints,
        "joint_structure_note": "Han knee uses Rajagopal-2016 SimmSpline (0-120 deg knots); base uses Lai-Uhlrich polynomial knee functions",
        "han_contract_variants_across_kx_dev": len(digests), "han_models_checked": len(paths),
    }
    (args.output / "comparison.json").write_text(json.dumps(comparison, indent=1) + "\n")
    freeze = {"schema": "k5-contract-freeze-v1", "date": "2026-11-22",
              "contracts": {n: {"path": str(args.output / f"{n}.json"), "file_sha256": sha(args.output / f"{n}.json"),
                                "contract_sha256": v["contract_sha256"]} for n, v in (("han_native", han), ("rajagopal_base", base))},
              "generator": {"script": str(Path(__file__).relative_to(ROOT)), "sha256": sha(Path(__file__)),
                            "contract_module_sha256": sha(ROOT / "utils/motiogen/evalkit/k/actor_prior/contract.py")},
              "rule": "Contracts are read-only inputs; any change requires a new contract name and a new registration"}
    (args.output / "freeze.json").write_text(json.dumps(freeze, indent=1) + "\n")
    print(json.dumps({"han_contract_variants": len(digests), "han_models": len(paths),
                      "coordinate_differences": len(differences),
                      "non_root": comparison["non_root_coordinate_differences"], "joints": joints,
                      "han": han["contract_sha256"], "base": base["contract_sha256"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
