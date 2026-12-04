#!/usr/bin/env python
"""S0 BVH audit: group CoLLaboratE development recordings by declared skeleton.

The Television holdout archive is never opened.  For every BVH member the local
joint translations are read from the per-frame position channels (all joints
carry six channels in these exports), so the declared bone lengths and their
time variation are measured from the data actually consumed by K.  Recordings
are grouped by (package, subject, signature); the signature is the per-joint
median local translation length rounded to ``--resolution-cm``.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import zipfile

import numpy as np

DATA = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
ARCHIVES = DATA / "datasets/collaborate_mingei_mocap_v1/files"
PACKAGES = {"LAB.zip": "LAB", "AirplaneRiveting.zip": "AirplaneRiveting", "Glassblowing_Process.zip": "Glassblowing_Process",
            "MasticCultivation.zip": "MasticCultivation", "SlikWeaving.zip": "SlikWeaving"}
HOLDOUT = "Television_AssemblyPackaging.zip"
BODY = ["Spine", "Spine1", "Spine2", "Spine3", "Neck", "Head", "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
        "RightShoulder", "RightArm", "RightForeArm", "RightHand", "LeftUpLeg", "LeftLeg", "LeftFoot",
        "RightUpLeg", "RightLeg", "RightFoot"]
# Named segment = length of the child joint translation, e.g. upper arm = |LeftForeArm local translation|.
SEGMENTS = {"spine_step": "Spine1", "neck": "Head", "upper_arm_l": "LeftForeArm", "forearm_l": "LeftHand",
            "upper_arm_r": "RightForeArm", "forearm_r": "RightHand", "thigh_l": "LeftLeg", "shank_l": "LeftFoot",
            "thigh_r": "RightLeg", "shank_r": "RightFoot", "hip_l": "LeftUpLeg", "hip_r": "RightUpLeg"}


def parse(text: str):
    head, motion = text.split("MOTION", 1)
    joints, offsets, channels = [], {}, {}
    current = None
    for line in head.splitlines():
        tokens = line.split()
        if not tokens:
            continue
        if tokens[0] in ("ROOT", "JOINT"):
            current = tokens[1]
            joints.append(current)
        elif tokens[0] == "End":
            current = None
        elif tokens[0] == "OFFSET" and current is not None and current not in offsets:
            offsets[current] = np.array([float(v) for v in tokens[1:4]])
        elif tokens[0] == "CHANNELS" and current is not None:
            channels[current] = tokens[2:]
    lines = motion.strip().splitlines()
    frames = int(lines[0].split(":")[1])
    dt = float(lines[1].split(":")[1])
    values = np.array(" ".join(lines[2:2 + frames]).split(), dtype=float)
    width = sum(len(channels[j]) for j in joints)
    values = values.reshape(frames, width)
    return joints, offsets, channels, values, dt


def subject_of(package: str, member: str) -> str:
    if package == "LAB":
        return Path(member).parts[1]
    match = re.search(r"S(\d+)[GP]\d", Path(member).stem)
    return f"S{match.group(1)}" if match else "unknown"


def audit_member(job):
    archive, package, member, resolution = job
    with zipfile.ZipFile(archive) as handle:
        raw = handle.read(member)
    try:
        joints, offsets, channels, values, dt = parse(raw.decode("utf-8", "replace"))
    except (ValueError, IndexError, KeyError) as error:
        return {"package": package, "member": member, "subject": subject_of(package, member), "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(), "unreadable": f"{type(error).__name__}: {error}"}
    column = 0
    lengths, header, stds, zero = {}, {}, {}, []
    any_std = {}
    for joint in joints:
        names = channels[joint]
        block = values[:, column:column + len(names)]
        column += len(names)
        world_child = joints[0] == "reference" and joint == "Hips"
        if joint != joints[0] and not world_child and all(axis in names for axis in ("Xposition", "Yposition", "Zposition")):
            index = [names.index(axis) for axis in ("Xposition", "Yposition", "Zposition")]
            any_std[joint] = float(np.linalg.norm(block[:, index], axis=1).std())
        if joint == joints[0] or joint not in BODY:
            continue
        header[joint] = float(np.linalg.norm(offsets[joint]))
        position = [names.index(axis) for axis in ("Xposition", "Yposition", "Zposition") if axis in names]
        if len(position) != 3:
            lengths[joint] = header[joint]
            stds[joint] = 0.0
            continue
        norm = np.linalg.norm(block[:, position], axis=1)
        lengths[joint] = float(np.median(norm))
        stds[joint] = float(norm.std())
        if np.allclose(norm, 0.0):
            zero.append(joint)
    missing = sorted(set(BODY) - set(lengths))
    rounded = {j: round(round(lengths[j] / resolution) * resolution, 6) for j in sorted(lengths)}
    signature = hashlib.sha256(json.dumps(rounded, sort_keys=True).encode()).hexdigest()[:12]
    return {
        "package": package, "member": member, "subject": subject_of(package, member),
        "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "frames": int(len(values)), "dt": dt,
        "joints": len(joints), "root_joint": joints[0], "missing_body_joints": missing, "zero_length_body_joints": zero,
        "signature": signature,
        "segments_cm": {name: round(lengths.get(joint, float("nan")), 3) for name, joint in SEGMENTS.items()},
        "body_lengths_cm": {j: round(v, 4) for j, v in lengths.items()},
        "max_length_std_cm": max(stds.values()) if stds else None,
        "max_length_std_joint": max(stds, key=stds.get) if stds else None,
        "max_any_joint_length_std_cm": max(any_std.values()) if any_std else None,
        "max_any_joint_length_std_joint": max(any_std, key=any_std.get) if any_std else None,
        "header_vs_channel_max_cm": max(abs(header[j] - lengths[j]) for j in header) if header else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--resolution-cm", type=float, default=0.1)
    parser.add_argument("--time-varying-std-cm", type=float, default=0.1)
    args = parser.parse_args()
    jobs = []
    for archive_name, package in PACKAGES.items():
        archive = ARCHIVES / archive_name
        with zipfile.ZipFile(archive) as handle:
            members = sorted(n for n in handle.namelist() if n.lower().endswith(".bvh"))
        jobs += [(str(archive), package, member, args.resolution_cm) for member in members]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(audit_member, jobs, chunksize=4))
    unreadable = [row for row in rows if "unreadable" in row]
    rows = [row for row in rows if "unreadable" not in row]
    windows = json.loads(args.windows.read_text())["records"]
    window_members = {(r["source"]["archive"], r["source"]["member"]): r for r in windows}
    archive_of = {v: k for k, v in PACKAGES.items()}
    for row in rows:
        record = window_members.get((archive_of[row["package"]], row["member"]))
        row["dev_window"] = record["window_key"] if record else None
        if record and record["subject"] != row["subject"]:
            raise ValueError(f"Subject inference disagrees with windows.json for {row['member']}")
    if sum(row["dev_window"] is not None for row in rows) != len(windows):
        raise ValueError("Not every development window source was found")

    by_signature = defaultdict(list)
    for row in rows:
        by_signature[row["signature"]].append(row)
    signatures = {}
    for signature, members in sorted(by_signature.items(), key=lambda item: -len(item[1])):
        packages = Counter(r["package"] for r in members)
        subjects = Counter(f"{r['package']}/{r['subject']}" for r in members)
        signatures[signature] = {"recordings": len(members), "packages": dict(packages), "subjects": dict(subjects),
                                 "segments_cm": members[0]["segments_cm"],
                                 "dev_windows": sorted(r["dev_window"] for r in members if r["dev_window"])}
    # Default template: a signature shared by more than one package (a per-actor calibration cannot span packages).
    template = [s for s, v in signatures.items() if len(v["packages"]) > 1]
    subject_signatures = defaultdict(set)
    for row in rows:
        subject_signatures[(row["package"], row["subject"])].add(row["signature"])
    primary = max(signatures, key=lambda s: signatures[s]["recordings"])
    reference = next(r["body_lengths_cm"] for r in rows if r["signature"] == primary)
    for signature, value in signatures.items():
        sample = next(r["body_lengths_cm"] for r in rows if r["signature"] == signature)
        diff = {j: round(sample[j] - reference[j], 4) for j in reference if j in sample and abs(sample[j] - reference[j]) > args.resolution_cm / 2}
        value["differs_from_primary_template_cm"] = diff
    # Template family: signatures whose every body-joint length is within the signature resolution of a seed.
    families = {}
    for signature in signatures:
        sample = next(r["body_lengths_cm"] for r in rows if r["signature"] == signature)
        for seed, members in families.items():
            other = next(r["body_lengths_cm"] for r in rows if r["signature"] == seed)
            if set(sample) == set(other) and max(abs(sample[j] - other[j]) for j in sample) <= args.resolution_cm:
                members.append(signature)
                break
        else:
            families[signature] = [signature]
    family_of = {member: seed for seed, members in families.items() for member in members}
    for signature, value in signatures.items():
        value["family"] = family_of[signature]
    for row in rows:
        row["family"] = family_of[row["signature"]]
    template_families = sorted({family_of[s] for s in template})
    groups = defaultdict(list)
    for row in rows:
        groups[(row["package"], row["subject"], row["family"])].append(row)
    actor_entries = []
    for (package, subject, family), members in sorted(groups.items()):
        actor_entries.append({
            "entry": f"{package}/{subject}/{family}", "package": package, "subject": subject, "family": family,
            "signatures": sorted({r["signature"] for r in members}),
            "template": family in template_families, "recordings": len(members),
            "dev_windows": sorted(r["dev_window"] for r in members if r["dev_window"]),
            "root_joints": dict(Counter(r["root_joint"] for r in members)),
            "segments_cm": members[0]["segments_cm"]})
    anomalies = {
        "reference_root_files": [{k: r[k] for k in ("package", "member", "dev_window")} for r in rows if r["root_joint"] == "reference"],
        "time_varying_any_joint": [{k: r[k] for k in ("package", "member", "subject", "max_any_joint_length_std_cm", "max_any_joint_length_std_joint", "dev_window")}
                                   for r in rows if (r["max_any_joint_length_std_cm"] or 0) > args.time_varying_std_cm],
        "time_varying": [{k: r[k] for k in ("package", "member", "subject", "signature", "max_length_std_cm", "max_length_std_joint", "dev_window")}
                         for r in rows if (r["max_length_std_cm"] or 0) > args.time_varying_std_cm],
        "zero_length_body_joints": [{k: r[k] for k in ("package", "member", "zero_length_body_joints", "dev_window")}
                                    for r in rows if r["zero_length_body_joints"]],
        "unreadable": [{k: r[k] for k in ("package", "member", "bytes", "unreadable")} for r in unreadable],
        "missing_body_joints": [{k: r[k] for k in ("package", "member", "missing_body_joints")} for r in rows if r["missing_body_joints"]],
        "subjects_with_multiple_signatures": {f"{p}/{s}": sorted(v) for (p, s), v in sorted(subject_signatures.items()) if len(v) > 1},
        "subjects_with_multiple_families": {
            f"{p}/{s}": sorted({family_of[v] for v in values})
            for (p, s), values in sorted(subject_signatures.items()) if len({family_of[v] for v in values}) > 1},
    }
    result = {
        "schema": "k5-s0-bvh-skeleton-audit-v1",
        "scope": "CoLLaboratE development packages; Television holdout archive not opened",
        "holdout_not_opened": HOLDOUT,
        "windows": str(args.windows), "windows_sha256": hashlib.sha256(args.windows.read_bytes()).hexdigest(),
        "archives": {name: {"bytes": (ARCHIVES / name).stat().st_size} for name in PACKAGES},
        "rules": {"length_source": "per-frame position-channel norm; median over frames",
                  "signature_resolution_cm": args.resolution_cm,
                  "time_varying_std_cm": args.time_varying_std_cm,
                  "hyperparameter_note": "0.1 cm resolution and 0.1 cm time-variation flag are conventions (BVH offsets are printed to ~1e-5 cm); not derived",
                  "template_rule": "signature shared by more than one package",
                  "family_rule": "every body-joint length within signature_resolution_cm of the family seed"},
        "recordings": len(rows), "unreadable_recordings": len(unreadable), "signatures": len(signatures), "template_signatures": template,
        "families": families, "template_families": template_families,
        "signature_table": signatures, "actor_entries": actor_entries, "anomalies": anomalies, "per_recording": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(json.dumps({"recordings": len(rows), "unreadable": len(unreadable), "signatures": len(signatures), "template": template,
                      "families": families, "template_families": template_families,
                      "reference_root_files": len(anomalies["reference_root_files"]),
                      "reference_root_dev_windows": [r["dev_window"] for r in anomalies["reference_root_files"] if r["dev_window"]],
                      "actor_entries": len(actor_entries),
                      "dev_window_entries": sum(1 for e in actor_entries if e["dev_windows"]),
                      "time_varying": len(anomalies["time_varying"]),
                      "time_varying_any_joint": len(anomalies["time_varying_any_joint"]),
                      "zero_length": len(anomalies["zero_length_body_joints"]),
                      "multi_family_subjects": anomalies["subjects_with_multiple_families"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
