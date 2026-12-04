#!/usr/bin/env python
"""Materialize the registered Han KX split and fixed 10-trial sample."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEV = {"s001", "s002", "s004", "s006"}
TEST = {"s003", "s005", "s007"}
SEED = 20261122
EXPECTED = [
    ("s004", "20220524_worrier2_3_segment_1"),
    ("s001", "20220513_soccerkick_5_full_segment_0"),
    ("s001", "20220513_treearms_4_segment_0"),
    ("s001", "20220513_dog_2_segment_0"),
    ("s002", "20220520_balletsmalljump_3_segment_0"),
    ("s002", "20220520_worrier1_2_segment_1"),
    ("s002", "20220520_tree_1_segment_2"),
    ("s001", "20220513_taichi_1_segment_2"),
    ("s006", "20220614_worrier1_4_segment_1"),
    ("s002", "20220520_walk_2_segment_0"),
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != text:
        raise ValueError(f"Refusing to change registered manifest: {path}")
    path.write_text(text)


def compact(row: dict) -> dict:
    return {
        "trial_id": row["id"],
        "subject": row["subject"],
        "source_file": row["source"]["file"],
        "trial": row["source"].get("trial"),
        "frames": row.get("frames"),
        "dt_s": row.get("dt"),
        "source_status": row["status"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "config/kx_han_k4_smoke_20261122")
    args = parser.parse_args()
    source = ROOT / "config/gold_k_20261115/trials.jsonl"
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    han = [row for row in rows if row.get("dataset") == "han"]
    included = [row for row in han if row["status"] == "included"]
    dev = sorted((row for row in included if row["subject"] in DEV), key=lambda row: row["id"])
    test = sorted((row for row in included if row["subject"] in TEST), key=lambda row: row["id"])
    zero = sorted((row for row in han if row["status"] == "zero_bytes"), key=lambda row: row["id"])
    if (len(dev), len(test), len(zero)) != (185, 74, 5):
        raise ValueError(f"Han inventory changed: {(len(dev), len(test), len(zero))}")
    split = {
        "schema": "kx-han-split-v1",
        "source": str(source.relative_to(ROOT)),
        "source_sha256": sha(source),
        "development_subjects": sorted(DEV),
        "test_subjects": sorted(TEST),
        "counts": {"development": 185, "test": 74, "zero_bytes": 5},
        "development": [compact(row) for row in dev],
        "test": [compact(row) for row in test],
        "zero_bytes": [compact(row) for row in zero],
    }
    indices = np.random.default_rng(SEED).choice(len(dev), 10, replace=False).tolist()
    selected = [dev[index] for index in indices]
    actual = [(row["subject"], row["source"]["trial"]) for row in selected]
    if actual != EXPECTED:
        raise ValueError(f"Registered NumPy sample changed: {actual}")
    records = []
    for number, (index, row) in enumerate(zip(indices, selected)):
        duration = row["frames"] * row["dt"]
        records.append({
            "key": f"H{number:02d}",
            "sample_order": number + 1,
            "sorted_development_index": index,
            **compact(row),
            "duration_s": duration,
            "window_policy": "central at most 5 physical seconds; shorter trial full segment",
        })
    actual = [(row["subject"], row["trial"]) for row in records]
    if actual != EXPECTED:
        raise ValueError(f"Registered sample changed: {actual}")
    sample = {
        "schema": "kx-han-k4-sample-v1",
        "seed": SEED,
        "algorithm": "sort by full trial_id, then numpy.random.default_rng(seed).choice(185, 10, replace=False)",
        "split_manifest": str((args.output / "split_manifest.json").resolve()),
        "development_population": 185,
        "records": records,
    }
    write(args.output / "split_manifest.json", split)
    write(args.output / "sample_manifest.json", sample)
    print(json.dumps({"development": len(dev), "test": len(test), "zero_bytes": len(zero), "sample": actual}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
