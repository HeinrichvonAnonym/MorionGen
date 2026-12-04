#!/usr/bin/env python
"""Extract native Han evidence and build the fixed K transport scaffold."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import traceback

import nimblephysics as nimble
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "utils"))
from motiogen.kx.han_adapter import build_hybrid


DATA = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
B3D_ROOT = DATA / "datasets/addbiomechanics_v1/files"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def pass_index(subject, suffix: str) -> int:
    found = [
        index for index in range(subject.getNumProcessingPasses())
        if str(subject.getProcessingPassType(index)).endswith(suffix)
    ]
    if len(found) != 1:
        raise ValueError(f"expected exactly one {suffix} pass, found {found}")
    return found[0]


def marker_array(frames) -> tuple[list[str], np.ndarray]:
    names = sorted({name for frame in frames for name, _ in frame.markerObservations})
    lookup = {name: index for index, name in enumerate(names)}
    points = np.full((len(frames), len(names), 3), np.nan)
    for frame_index, frame in enumerate(frames):
        for name, value in frame.markerObservations:
            points[frame_index, lookup[name]] = np.asarray(value, dtype=float)
    return names, points


def prepare_record(record: dict, output: Path) -> dict:
    target = output / record["key"]
    receipt_path = target / "receipt.json"
    if receipt_path.exists():
        saved = json.loads(receipt_path.read_text())
        if saved.get("status") == "prepared":
            return saved
    target.mkdir(parents=True, exist_ok=True)
    source = B3D_ROOT / record["source_file"]
    subject = nimble.biomechanics.SubjectOnDisk(str(source))
    trial_matches = [
        index for index in range(subject.getNumTrials())
        if subject.getTrialName(index) == record["trial"]
    ]
    if len(trial_matches) != 1:
        raise ValueError(f"trial lookup failed: {record['trial']} -> {trial_matches}")
    trial = trial_matches[0]
    kin = pass_index(subject, "KINEMATICS")
    low = pass_index(subject, "LOW_PASS_FILTER")
    dyn = pass_index(subject, "DYNAMICS")
    frames_total = int(subject.getTrialLength(trial))
    dt = float(subject.getTrialTimestep(trial))
    count = min(frames_total, max(2, int(np.floor(5.0 / dt)) + 1))
    start = (frames_total - count) // 2
    frames = subject.readFrames(
        trial, start, count, includeSensorData=True, includeProcessingPasses=True
    )
    if len(frames) != count:
        raise ValueError(f"short B3D read: {len(frames)} != {count}")
    skel = subject.readSkel(kin, ignoreGeometry=True)
    joint_names = [skel.getJoint(index).getName() for index in range(skel.getNumJoints())]
    body_names = [skel.getBodyNode(index).getName() for index in range(skel.getNumBodyNodes())]
    joint_centers = np.stack([
        np.asarray(frame.processingPasses[kin].jointCenters, dtype=float).reshape(-1, 3)
        for frame in frames
    ])
    coordinates = np.stack([
        np.asarray(frame.processingPasses[kin].pos, dtype=float) for frame in frames
    ])
    body_positions = np.empty((count, len(body_names), 3))
    body_rotations = np.empty((count, len(body_names), 3, 3))
    for frame_index, coordinate in enumerate(coordinates):
        skel.setPositions(coordinate)
        for body_index, body_name in enumerate(body_names):
            transform = skel.getBodyNode(body_name).getWorldTransform().matrix()
            body_rotations[frame_index, body_index] = transform[:3, :3]
            body_positions[frame_index, body_index] = transform[:3, 3]
    marker_names, marker_points = marker_array(frames)
    hybrid = build_hybrid(
        joint_centers, joint_names, body_rotations, body_names, marker_points, marker_names
    )
    times = np.arange(count, dtype=float) * dt
    reference_path = target / "reference.npz"
    np.savez_compressed(
        reference_path,
        positions=hybrid["positions"], rotations=hybrid["rotations"],
        names=np.asarray(hybrid["names"]), times=times,
    )
    native_path = target / "native_motion.npz"
    np.savez_compressed(
        native_path,
        times=times, coordinates=coordinates,
        coordinate_names=np.asarray([skel.getDofByIndex(i).getName() for i in range(skel.getNumDofs())]),
        joint_centers=joint_centers, joint_names=np.asarray(joint_names),
        body_positions=body_positions, body_rotations=body_rotations,
        body_names=np.asarray(body_names), marker_points=marker_points,
        marker_names=np.asarray(marker_names),
    )
    native = target / "native"
    native.mkdir(exist_ok=True)
    osim_paths = {}
    for label, index in (("kinematics", kin), ("dynamics", dyn)):
        path = native / f"{label}.osim"
        path.write_text(subject.getOpensimFileText(index))
        osim_paths[label] = {"path": str(path.resolve()), "sha256": sha(path), "pass_index": index}
    provenance = {
        "schema": "kx-han-hybrid-v1",
        "scope": "22-node format transport only; derived_scaffold nodes excluded from native parameter scoring",
        "record": record,
        "source": str(source.resolve()),
        "source_sha256": sha(source),
        "source_trial_index": trial,
        "source_passes": {"kinematics": kin, "low_pass_filter": low, "dynamics": dyn},
        "window": {
            "start_frame": start, "frames": count, "dt_s": dt,
            "source_start_s": start * dt, "source_end_s": (start + count - 1) * dt,
            "duration_s": (count - 1) * dt,
        },
        "node_labels": hybrid["labels"],
        "parents": hybrid["parents"],
        "rest_positions": hybrid["rest_positions"].tolist(),
        "segment_basis": np.eye(3).tolist(),
        "marker_template": hybrid["marker_template"],
        "native_osim": osim_paths,
        "reference_sha256": sha(reference_path),
        "native_motion_sha256": sha(native_path),
    }
    provenance_path = target / "provenance.json"
    write_json(provenance_path, provenance)
    receipt = {
        "status": "prepared",
        "key": record["key"], "subject": record["subject"], "trial": record["trial"],
        "header_mass_kg": float(subject.getMassKg()),
        "dynamics_optimized_mass_kg": float(subject.readSkel(dyn, ignoreGeometry=True).getMass()),
        "reference": str(reference_path.resolve()), "reference_sha256": sha(reference_path),
        "provenance": str(provenance_path.resolve()), "provenance_sha256": sha(provenance_path),
        "native_motion": str(native_path.resolve()), "native_motion_sha256": sha(native_path),
        "native_osim": osim_paths,
        "window": provenance["window"],
    }
    write_json(receipt_path, receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    records = manifest["records"]
    if len(records) != 10 or len({row["trial_id"] for row in records}) != 10:
        raise ValueError("sample manifest must contain ten unique trials")
    results = []
    for record in records:
        try:
            receipt = prepare_record(record, args.output)
            results.append({"key": record["key"], "status": receipt["status"]})
        except Exception as error:
            target = args.output / record["key"]
            failure = {
                "status": "adapter_failed", "key": record["key"],
                "subject": record["subject"], "trial": record["trial"],
                "error": str(error), "traceback": traceback.format_exc(),
            }
            write_json(target / "receipt.json", failure)
            results.append({"key": record["key"], "status": "adapter_failed", "error": str(error)})
        print(record["key"], results[-1]["status"], flush=True)
    write_json(args.output / "completion.json", {"expected": 10, "results": results})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
