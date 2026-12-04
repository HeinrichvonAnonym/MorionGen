#!/usr/bin/env python
"""S0 formal receipt for the Han K4 pilot: model-domain and trajectory differences.

Read-only.  For every pilot route the Han native KINEMATICS model, the selected
K4 ``model.osim`` and the final ``fit/coordinates.mot`` are compared item by
item.  Counts are reported twice: against the raw native ranges (reproducing the
ActorPriorSubPlan 2.1 numbers) and with the K5 world-free root policy.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
_spec = importlib.util.spec_from_file_location("k5_contract", ROOT / "utils/motiogen/evalkit/k/actor_prior/contract.py")
contract = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(contract)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_mot(path: Path):
    lines = path.read_text().splitlines()
    end = next(i for i, line in enumerate(lines) if line.strip() == "endheader")
    if not any(line.strip() == "inDegrees=yes" for line in lines[:end]):
        raise ValueError(f"{path} is not in degrees")
    labels = lines[end + 1].split("\t")
    values = np.loadtxt(lines[end + 2:], ndmin=2)
    return labels[1:], values[:, 1:]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=DATA / "outputs/kx_han_k4_smoke_20261122")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads((args.pilot / "protocol.json").read_text())
    rows = []
    for trial in sorted(p.name for p in (args.pilot / "routes").iterdir()):
        for method in protocol["methods"]:
            route = args.pilot / "routes" / trial / method
            audit = json.loads((route / "audit/kinematics.json").read_text())
            native = Path(audit["reference"]["source"]["path"])
            selected = Path(audit["candidate"]["source"]["path"])
            mot = route / "fit/coordinates.mot"
            if sha(native) != audit["reference"]["source"]["sha256"] or sha(selected) != audit["candidate"]["source"]["sha256"]:
                raise ValueError(f"Audit hash mismatch for {trial}/{method}")
            provenance = {"model": str(native), "model_sha256": sha(native)}
            raw = contract.contract_from_model(native, "han_native_raw", provenance, root_policy="native")
            world = contract.contract_from_model(native, "han_native_world_free", provenance)
            labels, values = read_mot(mot)
            row = {"trial": trial, "method": method, "native": str(native), "native_sha256": provenance["model_sha256"],
                   "selected_model": str(selected), "selected_model_sha256": sha(selected),
                   "coordinates_mot": str(mot), "coordinates_mot_sha256": sha(mot),
                   "model_issues_raw": contract.verify_model(selected, raw),
                   "model_issues_world_free": contract.verify_model(selected, world),
                   "trajectory_raw": contract.check_trajectory(labels, values, raw),
                   "trajectory_world_free": contract.check_trajectory(labels, values, world)}
            rows.append(row)

    def model_summary(key):
        per_route = [Counter(issue["item"] for issue in row[key]) for row in rows]
        coords = Counter(issue["coordinate"] for row in rows for issue in row[key] if "coordinate" in issue and issue["item"] != "range")
        items = Counter((issue["item"], issue.get("coordinate")) for row in rows for issue in row[key] if issue["item"] != "range")
        ranges = [c["range"] for c in per_route]
        return {"range_differences_per_route": [int(min(ranges)), int(max(ranges))],
                "non_range_items_routes": {f"{k[0]}:{k[1]}": v for k, v in sorted(items.items())},
                "non_range_coordinates": dict(coords)}

    def trajectory_summary(key):
        records = [(row["method"], name) for row in rows for name in row[key]["out_of_range"]]
        routes = sum(1 for row in rows if row[key]["out_of_range"])
        per_method = Counter(row["method"] for row in rows if row[key]["out_of_range"])
        locked = Counter(name for row in rows for name in row[key]["locked_moved"])
        return {"routes_with_out_of_range": routes, "route_coordinate_records": len(records),
                "routes_with_out_of_range_by_method": dict(per_method),
                "records_by_coordinate": dict(Counter(name for _, name in records).most_common()),
                "locked_moved_routes_by_coordinate": dict(locked),
                "missing_coordinates": sorted({name for row in rows for name in row[key]["missing"]})}

    result = {
        "schema": "k5-s0-han-pilot-receipt-v1",
        "scope": "Read-only recount of the Han K4 pilot (10 KX-dev trials x 8 formats); no refit",
        "pilot": str(args.pilot), "protocol_sha256": sha(args.pilot / "protocol.json"),
        "frozen_identity": protocol["identity"],
        "tolerance": contract.TOLERANCE,
        "tolerance_meaning": "floating-point noise only; not an accuracy threshold",
        "routes": len(rows),
        "model_domain": {"raw_native": model_summary("model_issues_raw"),
                         "world_free_root": model_summary("model_issues_world_free")},
        "trajectory": {"raw_native": trajectory_summary("trajectory_raw"),
                       "world_free_root": trajectory_summary("trajectory_world_free")},
        "per_route": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(json.dumps({k: result[k] for k in ("routes", "model_domain", "trajectory")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
