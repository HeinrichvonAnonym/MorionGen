#!/usr/bin/env python
"""Build the eight frozen K4 transport inputs from one prepared Han reference.

The native Han model and reference never enter a K4 runtime job.  This process
uses them only to create the registered D representations and an attribution
receipt.  The actual K4 child receives only ``input/method/mass/floor/config``.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import traceback

import numpy as np


METHODS = ("motionlcm", "omnicontrol", "ardy", "chois", "closd", "dart", "kimodo", "primal")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def serializable(value):
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(serializable(value), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_transport(script: Path, frozen: Path):
    spec = importlib.util.spec_from_file_location("kx_frozen_transport", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import transport module: {script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.setup(frozen)
    return module


def load_reference(path: Path, provenance_path: Path):
    from motiogen.evalkit.k.motion import Motion

    with np.load(path, allow_pickle=False) as data:
        positions = data["positions"]
        rotations = data["rotations"]
        names = [str(x) for x in data["names"]]
        times = data["times"]
    provenance = json.loads(provenance_path.read_text())
    return Motion(positions, names, times, "reference", rotations, names, provenance)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen-code", type=Path, required=True)
    parser.add_argument("--transport-script", type=Path, required=True)
    parser.add_argument("--mass-kg", type=float, required=True)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    module = load_transport(args.transport_script.resolve(), args.frozen_code.resolve())
    reference = load_reference(args.reference.resolve(), args.provenance.resolve())
    identity = {
        "reference_sha256": sha(args.reference),
        "provenance_sha256": sha(args.provenance),
        "transport_script": str(args.transport_script.resolve()),
        "transport_script_sha256": sha(args.transport_script),
        "frozen_code": str(args.frozen_code.resolve()),
        "mass_source": "Han B3D header; not DYNAMICS optimized model mass",
        "mass_kg": args.mass_kg,
        "methods": list(METHODS),
    }
    receipt_path = args.output / "receipt.json"
    if receipt_path.exists():
        saved = json.loads(receipt_path.read_text())
        recoverable_adapter_failure = (
            set(saved.get("records", {})) == set(METHODS)
            and all(row.get("status") == "adapter_failed" for row in saved["records"].values())
        )
        if saved.get("identity") != identity and not recoverable_adapter_failure:
            raise ValueError("Transport identity changed; use a new output directory")
        if saved.get("identity") == identity:
            print(receipt_path)
            return 0

    records = {}
    for method in METHODS:
        folder = args.output / "runtime_inputs" / method
        try:
            input_path, decoded, degradation, consistency = module.export_input(reference, method, folder)
            feet = [decoded.names.index(side + "_foot") for side in ("left", "right")]
            floor_m = float(min(np.percentile(decoded.positions[:, index, 1], 5) for index in feet))
            geometry = args.output / "decoded" / f"{method}.npz"
            geometry.parent.mkdir(parents=True, exist_ok=True)
            rotations = (np.asarray(decoded.rotations) if decoded.rotations is not None
                         else np.empty((0, 0, 3, 3), dtype=float))
            np.savez_compressed(
                geometry,
                positions=np.asarray(decoded.positions),
                rotations=rotations,
                names=np.asarray(decoded.names),
                times=np.asarray(decoded.times),
                has_rotations=np.asarray(decoded.rotations is not None),
            )
            files = {str(path.resolve()): sha(path) for path in sorted(folder.rglob("*")) if path.is_file()}
            records[method] = {
                "status": "prepared",
                "input": str(Path(input_path).resolve()),
                "input_hashes": files,
                "decoded_geometry": str(geometry.resolve()),
                "decoded_geometry_sha256": sha(geometry),
                "floor_m": floor_m,
                "mass_kg": args.mass_kg,
                "degradation": degradation,
                "native_consistency": consistency,
            }
        except Exception as error:  # Preserve all eight route outcomes.
            records[method] = {
                "status": "adapter_failed",
                "error": str(error),
                "traceback": traceback.format_exc(),
            }
    result = {"identity": identity, "records": records}
    save(receipt_path, result)
    print(receipt_path)
    return int(any(value["status"] != "prepared" for value in records.values()))


if __name__ == "__main__":
    raise SystemExit(main())
