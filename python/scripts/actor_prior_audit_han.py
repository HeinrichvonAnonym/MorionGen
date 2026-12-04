#!/usr/bin/env python
"""S0 Han audit: extract every KX-dev B3D model pass and compare actor models.

Only KX-dev subjects (s001/s002/s004/s006) are opened; KX-test B3D files are
refused.  The script writes the embedded KINEMATICS/DYNAMICS OSIM files to the
data disk and a receipt with hashes, coordinate-contract digests and geometry
digests, so model drift inside one subject can be counted per item.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]


def _load_contract_module():
    # The AddB environment lacks the K solver stack; load the XML-only module directly.
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "k5_contract", ROOT / "utils/motiogen/evalkit/k/actor_prior/contract.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_contract = _load_contract_module()
parse_model, _digest = _contract.parse_model, _contract._digest

DATA = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
B3D_ROOT = DATA / "datasets/addbiomechanics_v1/files"
DEV = {"s001", "s002", "s004", "s006"}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def geometry(path: Path) -> dict:
    """Per-item geometry used for drift counting: offset frames, body inertial data, markers."""
    model = ET.parse(str(path)).getroot().find("Model")
    frames, bodies, markers = {}, {}, {}
    for joint in model.find("JointSet").find("objects"):
        if not isinstance(joint.tag, str):
            continue
        for frame in joint.iter("PhysicalOffsetFrame"):
            frames[joint.get("name") + "/" + frame.get("name")] = {
                "translation": [round(float(v), 9) for v in frame.findtext("translation").split()],
                "orientation": [round(float(v), 9) for v in frame.findtext("orientation").split()],
            }
    for body in model.find("BodySet").find("objects"):
        if not isinstance(body.tag, str):
            continue
        bodies[body.get("name")] = {
            "mass": round(float(body.findtext("mass")), 9),
            "com": [round(float(v), 9) for v in body.findtext("mass_center").split()],
            "inertia": [round(float(v), 9) for v in body.findtext("inertia").split()],
        }
    marker_set = model.find("MarkerSet")
    if marker_set is not None and marker_set.find("objects") is not None:
        for marker in marker_set.find("objects"):
            if isinstance(marker.tag, str):
                markers[marker.get("name")] = {
                    "body": (marker.findtext("socket_parent_frame") or "").strip(),
                    "location": [round(float(v), 9) for v in marker.findtext("location").split()],
                }
    return {"frames": frames, "bodies": bodies, "markers": markers}


def contract_view(parsed: dict) -> dict:
    return {"coordinates": parsed["coordinates"], "couplers": parsed["couplers"],
            "joint_structure": parsed["joint_structure"]}


def main() -> int:
    import nimblephysics as nimble

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path,
                        default=ROOT / "config/kx_han_k4_smoke_20261122/split_manifest.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    split = json.loads(args.split.read_text())
    development = split["development"]
    if {row["subject"] for row in development} != DEV:
        raise ValueError("KX-dev subject set changed")
    files = sorted({(row["subject"], row["source_file"]) for row in development})
    records = []
    for subject_id, relative in files:
        if subject_id not in DEV or not Path(relative).parent.name.startswith(subject_id):
            raise ValueError(f"Refusing non-development source: {relative}")
        source = B3D_ROOT / relative
        subject = nimble.biomechanics.SubjectOnDisk(str(source))
        passes = {str(subject.getProcessingPassType(i)).split(".")[-1]: i for i in range(subject.getNumProcessingPasses())}
        target = args.output / "han_models" / subject_id / Path(relative).parent.name
        target.mkdir(parents=True, exist_ok=True)
        models = {}
        for label in ("KINEMATICS", "DYNAMICS"):
            if label not in passes:
                models[label.lower()] = {"status": "pass_missing"}
                continue
            path = target / f"{label.lower()}.osim"
            path.write_text(subject.getOpensimFileText(passes[label]))
            parsed = parse_model(path)
            shape = geometry(path)
            models[label.lower()] = {
                "path": str(path), "sha256": sha(path), "pass_index": passes[label],
                "contract_digest": _digest(contract_view(parsed)),
                "geometry_digest": _digest(shape),
                "frame_digest": _digest(shape["frames"]),
                "inertial_digest": _digest(shape["bodies"]),
                "marker_digest": _digest(shape["markers"]),
                "markers": len(shape["markers"]),
                "total_mass_kg": sum(b["mass"] for b in shape["bodies"].values()),
            }
        trials = [subject.getTrialName(i) for i in range(subject.getNumTrials())]
        records.append({
            "subject": subject_id, "source_file": relative, "source_sha256": sha(source),
            "header_mass_kg": float(subject.getMassKg()), "height_m": float(subject.getHeightM()),
            "passes": sorted(passes), "trials": trials,
            "kx_dev_trials": sorted(row["trial"] for row in development if row["source_file"] == relative),
            "models": models,
        })
        print(subject_id, relative, {k: v.get("sha256", v.get("status"))[:12] for k, v in models.items()}, flush=True)

    def distinct(subject_id, label, field):
        return sorted({r["models"][label].get(field) for r in records if r["subject"] == subject_id})

    summary = {}
    for subject_id in sorted(DEV):
        rows = [r for r in records if r["subject"] == subject_id]
        summary[subject_id] = {
            "b3d_files": len(rows),
            "kx_dev_trials": sum(len(r["kx_dev_trials"]) for r in rows),
            "header_mass_kg": sorted({r["header_mass_kg"] for r in rows}),
            "height_m": sorted({r["height_m"] for r in rows}),
            **{f"{label}_{field}_distinct": len(distinct(subject_id, label, field))
               for label in ("kinematics", "dynamics")
               for field in ("sha256", "contract_digest", "geometry_digest", "frame_digest", "inertial_digest", "marker_digest")},
        }
    contracts = sorted({r["models"]["kinematics"]["contract_digest"] for r in records})
    result = {
        "schema": "k5-s0-han-model-audit-v1",
        "scope": "KX-dev only; KX-test B3D files not opened",
        "split_manifest": str(args.split), "split_manifest_sha256": sha(args.split),
        "records": records, "per_subject": summary,
        "kinematics_contract_digests_all_dev": contracts,
        "rule": "Exact equality after rounding to 1e-9 in native units; differences are counted, not thresholded",
    }
    write_json(args.output / "han_model_audit.json", result)
    write_json(args.evidence / "han_model_audit.json", result)
    print(json.dumps(summary, indent=1))
    print("distinct kinematics contracts across all dev B3D:", len(contracts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
