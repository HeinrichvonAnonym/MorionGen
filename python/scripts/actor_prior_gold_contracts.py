#!/usr/bin/env python
"""S4 (K5 contract v2): generate rajagopal_gold_v1 and han_gold_v1 from the signed-off gold ROM.

Each gold contract starts from its frozen v1 contract (rajagopal_base, han_native) and replaces the
declared domain of the over-range joints with the mapping of the signed-off sets
(config/evalkit_rom_v1/signoff.json):
  shoulder, hip   driver ranges = bounding box of the set on the target's coordinates (map summary)
  knee            coordinate range covering the gold anatomical interval
  ankle/subtalar/mtp  signed-off anatomical interval through the per-model anatomical sign; unlocked
and adds a ``rom`` block: the coordinate-free sets and the target's signed-distance grids (one npz,
by path and sha256) plus the feature definitions the solver and gates must evaluate.  The v1
contracts are untouched.  Run with the OpenSim Python only for --verify (model application check).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("k5_contract", ROOT / "utils/motiogen/evalkit/k/actor_prior/contract.py")
contract = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(contract)
CONTRACTS = ROOT / "config/evalkit_actor_prior_v1/contracts"
DATA = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
TARGETS = {"rajagopal_gold_v1": "rajagopal_base", "han_gold_v1": "han_native"}
SET_KEYS = ("reachable", "twist_start", "twist_width", "counts")


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def set_range(record, lo_deg, hi_deg, flag, locked=None):
    record["range"] = [math.radians(lo_deg), math.radians(hi_deg)]
    record["range_deg"] = [float(lo_deg), float(hi_deg)]
    record["clamped"] = True
    if locked is not None:
        record["locked"] = locked
    record["flag"] = flag
    record["source"] = "K5 gold ROM (config/evalkit_rom_v1/signoff.json)"


def build(name, base_name, signoff, gold, sweep_dir, map_dir, rom_dir):
    import numpy as np
    base = contract.load(CONTRACTS / f"{base_name}.json")
    mapped = json.loads((map_dir / "summary.json").read_text())
    swept = json.loads((sweep_dir / "summary.json").read_text())
    target = mapped["targets"][base_name]
    out = copy.deepcopy(base)
    out.pop("contract_sha256")
    out["name"] = name
    decisions = signoff["decisions"]
    sets_npz, map_npz = np.load(sweep_dir / "sets.npz"), np.load(map_dir / "mapping.npz")
    arrays, features = {}, {}
    for feature in ("shoulder", "hip"):
        for k in SET_KEYS:
            arrays[f"{feature}/set/{k}"] = sets_npz[f"union/{feature}/{k}"]
    for side, entry in target["sides"].items():
        for feature in ("shoulder", "hip"):
            r = entry[feature]
            arrays[f"{feature}/{side}/sdf_deg"] = map_npz[f"{base_name}/{side}/{feature}/sdf_deg"]
            arrays[f"{feature}/{side}/axis_deg"] = map_npz[f"{base_name}/{side}/{feature}/axis_deg"]
            for coordinate, (lo, hi) in zip(r["drivers"], r["box_deg"]):
                set_range(out["coordinates"][coordinate], lo, hi,
                          {"class": "rom_gold_box", "note": f"bounding box of the signed-off {feature} set on this model "
                                                            f"(greedy box, coverage {r['box_key_coverage']:.3f}); the set itself is the constraint"})
            features[f"{feature}_{side}"] = {"feature": feature, "side": side, "drivers": r["drivers"], "box_deg": r["box_deg"],
                                             "set": f"{feature}/set", "sdf": f"{feature}/{side}/sdf_deg", "axis": f"{feature}/{side}/axis_deg",
                                             "box_key_coverage": r["box_key_coverage"]}
        knee = entry["knee"]["gold_interval_deg"]
        if not knee["covered"]:
            raise ValueError(f"{name}: knee interval not covered on the target")
        set_range(out["coordinates"][knee["coordinate"]], *knee["range_deg"],
                  {"class": "rom_gold_hinge", "note": f"covers the gold anatomical knee interval {[round(v, 2) for v in knee['interval_deg']]} deg; "
                                                       "high flexion not extended (sign-off)"})
        features[f"knee_{side}"] = {"feature": "knee", "side": side, "coordinate": knee["coordinate"],
                                    "anatomical_interval_deg": knee["interval_deg"], "coordinate_range_deg": knee["range_deg"]}
        for feature in ("ankle", "subtalar", "mtp"):
            e = entry[feature]
            lo, hi = sorted(e["anatomical_sign"] * v for v in decisions[feature]["anatomical_interval_deg"])
            set_range(out["coordinates"][e["coordinate"]], lo, hi,
                      {"class": "rom_gold_coordinate", "note": f"signed-off anatomical {decisions[feature]['anatomical_interval_deg']} deg "
                                                               f"with model sign {e['anatomical_sign']:+d}; {decisions[feature].get('reason', '')}"},
                      locked=False)
            features[f"{feature}_{side}"] = {"feature": feature, "side": side, "coordinate": e["coordinate"], "anatomical_sign": e["anatomical_sign"],
                                             "anatomical_interval_deg": decisions[feature]["anatomical_interval_deg"], "coordinate_range_deg": [lo, hi]}
    rom_dir.mkdir(parents=True, exist_ok=True)
    npz = rom_dir / f"{name}_rom.npz"
    np.savez_compressed(npz, **arrays)
    spec_name = gold["targets"][base_name]["spec"]
    out["rom"] = {
        "schema": "k5-rom-constraint-v1",
        "npz": str(npz), "npz_sha256": sha(npz),
        "rig_spec": gold["models"][spec_name]["sides"], "feature_definitions": gold["feature_definitions"],
        "features": features,
        "twist_tolerance_deg": gold["mapping"]["twist_tolerance_deg"], "grid_step_deg": gold["mapping"]["step_deg"],
        "rule": "solver: the signed distance (deg, + inside) of each ball feature is a hard constraint (>= 0); gates: every frame's "
                "features must lie in the sets (swing excess 0, twist excess <= twist_tolerance_deg) and every coordinate in range",
    }
    out["provenance"] = {
        **base["provenance"], "derived_from": {"contract": f"{base_name}.json", "contract_sha256": base["contract_sha256"]},
        "signoff": "config/evalkit_rom_v1/signoff.json", "signoff_sha256": sha(ROOT / "config/evalkit_rom_v1/signoff.json"),
        "gold_config_sha256": sha(ROOT / "config/evalkit_rom_v1/gold.json"),
        "sweep": str(sweep_dir), "sets_sha256": swept["sets_sha256"], "mapping": str(map_dir), "mapping_sha256": mapped["mapping_sha256"],
        "decision": "K5 contract v2: gold ROM (signed off by the user 2026-11-24)",
    }
    out["solver_rule"] = "Read-only; no fit or candidate may change any field; rom.features are hard constraints"
    out["contract_sha256"] = contract.contract_digest(out)
    return base, out


def differences(base, gold):
    rows = []
    for coordinate, b in base["coordinates"].items():
        g = gold["coordinates"][coordinate]
        if b["range"] != g["range"] or b["locked"] != g["locked"]:
            rows.append({"coordinate": coordinate,
                         "v1_deg": [round(math.degrees(v), 3) for v in b["range"]] if b["motion_type"] == "rotational" else b["range"],
                         "gold_deg": [round(math.degrees(v), 3) for v in g["range"]] if g["motion_type"] == "rotational" else g["range"],
                         "v1_locked": b["locked"], "gold_locked": g["locked"]})
    return rows


def verify(gold, base_name):
    """Apply the contract to the target model and check the model now matches it."""
    import tempfile
    import opensim as osim
    base = contract.load(CONTRACTS / f"{base_name}.json")
    path = Path(base["provenance"].get("file") or base["provenance"]["representative_file"])
    model = osim.Model(str(path))
    contract.apply(model, gold)
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "applied.osim"
        model.printToXML(str(out))
        return contract.verify_model(out, gold)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep", type=Path, default=ROOT / "develop_logs/test_runs/20261123_rom/sweep_signed")
    parser.add_argument("--map", type=Path, default=ROOT / "develop_logs/test_runs/20261123_rom/map_signed_sdf2p5")
    parser.add_argument("--rom-dir", type=Path, default=DATA / "outputs/evalkit_rom_v1/contracts")
    parser.add_argument("--verify", action="store_true", help="apply each contract to its model with OpenSim and diff")
    args = parser.parse_args()
    signoff = json.loads((ROOT / "config/evalkit_rom_v1/signoff.json").read_text())
    gold = json.loads((ROOT / "config/evalkit_rom_v1/gold.json").read_text())
    if gold["models"]["mobl_arms"]["gold_for"]["shoulder"]["gold"] is not True or \
            any(m.get("gold_for", {}).get("shoulder", {}).get("gold") for n, m in gold["models"].items() if n != "mobl_arms"):
        raise ValueError("gold config does not match the sign-off (shoulder gold must be MoBL-ARMS only)")
    swept = json.loads((args.sweep / "summary.json").read_text())
    if swept["union"]["shoulder"]["members"] != ["mobl_arms/r"]:
        raise ValueError(f"sweep shoulder union is {swept['union']['shoulder']['members']}, not the signed-off MoBL-ARMS set")
    comparison, freeze = {"schema": "k5-gold-contract-comparison-v1", "contracts": {}}, {}
    for name, base_name in TARGETS.items():
        base, value = build(name, base_name, signoff, gold, args.sweep, args.map, args.rom_dir)
        path = CONTRACTS / f"{name}.json"
        path.write_text(json.dumps(value, indent=1) + "\n")
        contract.load(path)
        rows = differences(base, value)
        comparison["contracts"][name] = {"derived_from": base_name, "changed_coordinates": rows, "changed": len(rows),
                                         "verify_issues": verify(value, base_name) if args.verify else None}
        freeze[name] = {"path": str(path), "file_sha256": sha(path), "contract_sha256": value["contract_sha256"],
                        "rom_npz": value["rom"]["npz"], "rom_npz_sha256": value["rom"]["npz_sha256"]}
    (CONTRACTS / "gold_comparison.json").write_text(json.dumps(comparison, indent=1) + "\n")
    (CONTRACTS / "gold_freeze.json").write_text(json.dumps({
        "schema": "k5-contract-freeze-v1", "date": "2026-11-24", "contracts": freeze,
        "generator": {"script": str(Path(__file__).relative_to(ROOT)), "sha256": sha(Path(__file__)),
                      "contract_module_sha256": sha(ROOT / "utils/motiogen/evalkit/k/actor_prior/contract.py")},
        "rule": "Contracts are read-only inputs; any change requires a new contract name and a new registration"}, indent=1) + "\n")
    print(json.dumps({n: {"changed": c["changed"], "verify_issues": c["verify_issues"]} for n, c in comparison["contracts"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
