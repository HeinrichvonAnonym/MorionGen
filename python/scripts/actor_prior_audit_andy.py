#!/usr/bin/env python
"""S0 Andy audit: development-subject marker visibility, Xsens and anthropometry inventory.

Only the eight development participants are opened.  Test participants are
refused by construction; their anthropometry rows are not copied into the receipt.
Qualisys visibility uses C3D residuals (negative residual = not reconstructed).
Xsens C3D headers are parsed directly because ezc3d rejects their FRAMES parameter.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import re
import struct
import tempfile
import zipfile

import numpy as np

DATA = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
ANDY = DATA / "datasets/andydata_lab_oneperson_v1"
DEVELOPMENT = ("909", "2193", "2274", "3327", "5124", "5319", "5521", "8410")
TEST = ("541", "5535", "8524", "9266", "9875")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def c3d_header(raw: bytes) -> dict:
    words = struct.unpack("<12H", raw[:24])
    scale = struct.unpack("<f", raw[12:16])[0]
    rate = struct.unpack("<f", raw[20:24])[0]
    return {"points": words[1], "analog_per_frame": words[2], "first_frame": words[3], "last_frame": words[4],
            "frames": words[4] - words[3] + 1, "scale": scale, "rate_hz": rate,
            "storage": "float" if scale < 0 else "int"}


def longest_run(mask: np.ndarray) -> int:
    best = current = 0
    for value in mask:
        current = current + 1 if value else 0
        best = max(best, current)
    return best


def audit_qualisys(job):
    import ezc3d

    archive, member = job
    with zipfile.ZipFile(archive) as handle:
        raw = handle.read(member)
    with tempfile.NamedTemporaryFile(suffix=".c3d") as temporary:
        temporary.write(raw)
        temporary.flush()
        c3d = ezc3d.c3d(temporary.name)
    point = c3d["parameters"]["POINT"]
    labels = list(point["LABELS"]["value"])
    residual = c3d["data"]["meta_points"]["residuals"][0]
    xyz = c3d["data"]["points"][:3]
    valid = (residual >= 0) & np.isfinite(xyz).all(axis=0)
    frames = valid.shape[1]
    rate = float(point["RATE"]["value"][0])
    visibility = {label: float(valid[i].mean()) for i, label in enumerate(labels)}
    gaps = {label: longest_run(~valid[i]) / rate for i, label in enumerate(labels)}
    complete = valid.all(axis=0)
    positive = (residual > 0) & valid
    name = Path(member).name
    match = re.match(r"Participant_(\d+)_Setup_([AB])_Seq_(\d+)_Trial_(\d+)", name)
    return {"member": member, "sha256": hashlib.sha256(raw).hexdigest(), "participant": match.group(1),
            "setup": match.group(2), "sequence": int(match.group(3)), "trial": int(match.group(4)),
            "frames": int(frames), "rate_hz": rate, "units": point["UNITS"]["value"][0], "labels": labels,
            "all_marker_frame_fraction": float(complete.mean()), "longest_all_marker_run_s": longest_run(complete) / rate,
            "visibility": visibility, "longest_gap_s": gaps,
            "positive_residual_fraction": {label: float(positive[i].mean()) for i, label in enumerate(labels)}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if set(DEVELOPMENT) & set(TEST):
        raise ValueError("Split overlap")
    with (ANDY / "files/participant_specifications.csv").open() as handle:
        specifications = {row["ID"]: row for row in csv.DictReader(handle)}
    if set(specifications) != set(DEVELOPMENT) | set(TEST):
        raise ValueError("Participant table does not match the registered split")
    fields = [k for k in next(iter(specifications.values())) if k != "ID"]
    archive = ANDY / "files/qualisys_c3d.zip"
    with zipfile.ZipFile(archive) as handle:
        members = sorted(n for n in handle.namelist() if n.endswith(".c3d")
                         and re.search(r"Participant_(\d+)/", n).group(1) in DEVELOPMENT)
    with ProcessPoolExecutor(args.workers) as pool:
        trials = list(pool.map(audit_qualisys, [(str(archive), m) for m in members]))
    xsens = []
    for participant in DEVELOPMENT:
        for path in sorted((ANDY / "extracted/xsens_c3d" / f"Participant_{participant}").glob("*.c3d")):
            with path.open("rb") as stream:
                header = c3d_header(stream.read(512))
            xsens.append({"participant": participant, "file": path.name, "bytes": path.stat().st_size,
                          "sha256": sha(path), **header})
    labels = sorted({tuple(sorted(t["labels"])) for t in trials})
    orders = len({tuple(t["labels"]) for t in trials})
    per_participant = {}
    for participant in DEVELOPMENT:
        rows = [t for t in trials if t["participant"] == participant]
        x_rows = [x for x in xsens if x["participant"] == participant]
        q_keys = {(t["setup"], t["sequence"], t["trial"]) for t in rows}
        x_keys = set()
        for x in x_rows:
            m = re.match(r"Participant_\d+_Setup_([AB])_Seq_(\d+)_Trial_(\d+)", x["file"])
            x_keys.add((m.group(1), int(m.group(2)), int(m.group(3))))
        visibility = np.array([[t["visibility"][label] for label in rows[0]["labels"]] for t in rows])
        worst = {label: float(visibility[:, i].min()) for i, label in enumerate(rows[0]["labels"])}
        per_participant[participant] = {
            "anthropometry": {field: specifications[participant][field] for field in fields},
            "qualisys_trials": len(rows), "setups": sorted({t["setup"] for t in rows}),
            "sequences": sorted({t["sequence"] for t in rows}),
            "qualisys_minutes": sum(t["frames"] / t["rate_hz"] for t in rows) / 60.0,
            "median_all_marker_frame_fraction": float(np.median([t["all_marker_frame_fraction"] for t in rows])),
            "min_longest_all_marker_run_s": float(min(t["longest_all_marker_run_s"] for t in rows)),
            "worst_marker_visibility": dict(sorted(worst.items(), key=lambda item: item[1])[:8]),
            "median_positive_residual_fraction": float(np.median([np.mean(list(t["positive_residual_fraction"].values())) for t in rows])),
            "xsens_files": len(x_rows), "xsens_rate_hz": sorted({x["rate_hz"] for x in x_rows}),
            "xsens_points": sorted({x["points"] for x in x_rows}),
            "qualisys_without_xsens": sorted(map(list, q_keys - x_keys)),
            "xsens_without_qualisys": sorted(map(list, x_keys - q_keys)),
        }
    result = {
        "schema": "k5-s0-andy-dev-inventory-v1",
        "scope": "Andy development participants only; test participants not opened",
        "development": list(DEVELOPMENT), "test_not_opened": list(TEST),
        "participant_table_sha256": sha(ANDY / "files/participant_specifications.csv"),
        "anthropometry_fields": fields,
        "anthropometry_units_note": "Dataset table without unit row; body_mass presumed kg and lengths presumed cm from magnitudes (not declared)",
        "qualisys_archive": str(archive), "qualisys_archive_bytes": archive.stat().st_size,
        "marker_label_sets": [list(l) for l in labels], "marker_label_orders": orders,
        "visibility_rule": "valid = residual >= 0 and finite xyz; visibility = valid frame fraction",
        "residual_note": "residual == 0 is also valid in C3D; Qualisys exports may write 0 for gap-filled or processed samples, so positive_residual_fraction is a lower bound on directly reconstructed samples, not a proof of interpolation",
        "per_participant": per_participant, "qualisys_trials": trials, "xsens": xsens,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(json.dumps({"marker_label_sets": len(labels), "orders": orders, "markers": [len(l) for l in labels],
                      **{p: {k: v for k, v in s.items() if k != "anthropometry"} for p, s in per_participant.items()}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
