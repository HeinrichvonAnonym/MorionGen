#!/usr/bin/env python3
"""K5 S7 option A: read-only gold-ROM flags on X reference kinematics.

    rom_x_audit.py --output DIR [--config config/evalkit_rom_v1/x_audit.json] [--workers N]

Development subjects (KX split manifest): one ``originals/<id>.npz`` of per-frame masks and a summary row
each.  Test subjects: aggregate counts only.  Nothing under the X output tree is written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "utils"), str(ROOT / "utils/motiogen")]

import numpy as np  # noqa: E402


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


STATE = {}


def init(config):
    from motiogen.evalkit.rom.constraint import RomConstraint
    contract = json.loads(resolve(config["contract"]).read_text())
    STATE.update(config=config, contract=contract, rom=RomConstraint(contract["rom"]), boxes={})


def reference(row):
    receipt = Path(row["raw_IK_receipt"])
    meta = json.loads(receipt.read_text())
    models = [m for m in Path(meta["calibration"]).glob("*.osim") if sha(m) == meta["model_sha256"]]
    if len(models) != 1:
        raise ValueError(f"{row['original_id']}: reference model with sha {meta['model_sha256']} not unique in {meta['calibration']}")
    return receipt, models[0]


def one(row):
    import biomech
    import opensim as osim
    osim.Logger.setLevelString("error")
    from motiogen.evalkit.rom import x_audit
    config, contract, rom = STATE["config"], STATE["contract"], STATE["rom"]
    receipt, model = reference(row)
    mot = receipt.parent / config["kinematics_file"]
    times, labels, q = biomech.read_storage(mot)
    times, q = np.asarray(times, float), np.array(q, float)
    if "inDegrees=no" in mot.read_text(errors="ignore")[:400]:
        rotational = [j for j, n in enumerate(labels) if not n.startswith("pelvis_t")]
        q[:, rotational] = np.degrees(q[:, rotational])
    npz = receipt.parent / config["residual_file"]
    residual = None
    if npz.exists():
        residual = dict(np.load(npz))
        if len(residual["times"]) != len(times) or not np.allclose(residual["times"], times, atol=1e-6):
            raise ValueError(f"{row['original_id']}: residual audit frames do not match the kinematics")
    if str(model) not in STATE["boxes"]:
        STATE["boxes"][str(model)] = x_audit.model_box(model)
    summary, masks = x_audit.audit(q, list(labels), times, STATE["boxes"][str(model)], contract, rom, model, residual, config)
    identity = {"kinematics": [str(mot), sha(mot)], "model": [str(model), sha(model)],
                "residual": [str(npz), sha(npz)] if residual is not None else None, "receipt": [str(receipt), sha(receipt)]}
    return row["original_id"], summary, masks, times, identity


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "config/evalkit_rom_v1/x_audit.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError(f"Output exists: {args.output}")
    config = json.loads(args.config.read_text())
    split = json.loads(resolve(config["split_manifest"]).read_text())
    dev, test = set(split["development_subjects"]), set(split["test_subjects"])
    rows = [r for r in json.loads(Path(config["x_reference_index"]).read_text())["results"] if r.get("raw_IK_receipt")]
    unavailable = [r["original_id"] for r in json.loads(Path(config["x_reference_index"]).read_text())["results"] if not r.get("raw_IK_receipt")]
    subject = lambda r: r["original_id"].split(":")[0]
    unknown = sorted({subject(r) for r in rows} - dev - test)
    if unknown:
        raise ValueError(f"Subjects outside the KX split: {unknown}")
    (args.output / "originals").mkdir(parents=True)
    started = time.time()
    dev_rows, test_counts = [], {"originals": 0, "frames": 0, "originals_flagged": 0, "flagged_frames": 0,
                                 "by_flag": defaultdict(lambda: {"originals": 0, "frames": 0})}
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(config,)) as pool:
        for original, summary, masks, times, identity in pool.map(one, rows):
            if original.split(":")[0] in dev:
                path = args.output / "originals" / (original.replace(":", "__") + ".npz")
                np.savez_compressed(path, times=times, **{k.replace("/", "__"): v for k, v in masks.items()})
                dev_rows.append({"original_id": original, "subject": original.split(":")[0], "action": original.split("_")[1].rstrip("0123456789"),
                                 **summary, "masks": str(path), "masks_sha256": sha(path), "identity": identity})
            else:
                test_counts["originals"] += 1
                test_counts["frames"] += summary["frames"]
                test_counts["originals_flagged"] += int(summary["flagged_frames"] > 0)
                test_counts["flagged_frames"] += summary["flagged_frames"]
                for kind in ("truncated", "outside"):
                    for key, entry in summary[kind].items():
                        test_counts["by_flag"][f"{kind}/{key}"]["originals"] += 1
                        test_counts["by_flag"][f"{kind}/{key}"]["frames"] += entry["frames"]
            print(f"{original} flagged={summary['flagged_frames']}/{summary['frames']}", flush=True)
    by_flag = defaultdict(lambda: {"originals": 0, "frames": 0, "actions": set(), "residual_pinned_over_near": []})
    for r in dev_rows:
        for kind in ("truncated", "outside"):
            for key, entry in r[kind].items():
                b = by_flag[f"{kind}/{key}"]
                b["originals"] += 1; b["frames"] += entry["frames"]; b["actions"].add(r["action"])
                ev = entry.get("residual") or {}
                if ev.get("pinned_median_m") and ev.get("near_median_m"):
                    b["residual_pinned_over_near"].append(ev["pinned_median_m"] / ev["near_median_m"])
    summary = {}
    for key, b in sorted(by_flag.items()):
        ratios = np.array(b["residual_pinned_over_near"])
        summary[key] = {"originals": b["originals"], "frames": b["frames"], "actions": sorted(b["actions"]),
                        "residual_ratio_originals": int(len(ratios)),
                        "residual_ratio_median": float(np.median(ratios)) if len(ratios) else None,
                        "residual_ratio_above_1": int((ratios > 1).sum())}
    test_counts["by_flag"] = dict(sorted(test_counts["by_flag"].items()))
    contract_path = resolve(config["contract"])
    from motiogen.evalkit.rom.constraint import implementation
    index = {
        "schema": "k5-rom-x-audit-v1",
        "status": "read_only_flags_not_X_qualification",
        "config": [str(args.config), sha(args.config)],
        "contract": [str(contract_path), sha(contract_path)],
        "rom_implementation": implementation(),
        "entry": [str(Path(__file__).resolve()), sha(Path(__file__).resolve())],
        "x_reference_index": [config["x_reference_index"], sha(config["x_reference_index"])],
        "split_manifest": [str(resolve(config["split_manifest"])), sha(resolve(config["split_manifest"]))],
        "development": {"subjects": sorted(dev), "originals": len(dev_rows), "frames": sum(r["frames"] for r in dev_rows),
                        "originals_flagged": sum(r["flagged_frames"] > 0 for r in dev_rows),
                        "flagged_frames": sum(r["flagged_frames"] for r in dev_rows), "by_flag": summary},
        "test_counts_only": {"subjects": sorted(test), **test_counts},
        "unavailable_reference_originals": unavailable,
        "definitions": {
            "truncated": "within pin_deg of the reference model's own limit at an end where the gold range extends further; evidence that the solver was stopped, not proof that the true pose exceeded the limit",
            "outside": "ball feature outside the gold set by exact FK on the reference model (distal hinge at the set's flexed angle)",
            "residual_ratio": "per original: median distal marker error in pinned frames / in frames within near_deg of the same limit but not pinned; evidence only",
            "locked_in_reference_free_in_gold": "structural coordinate mismatch, no frames"},
        "rows": dev_rows,
        "elapsed_s": time.time() - started,
    }
    (args.output / "index.json").write_text(json.dumps(index, indent=1))
    print(json.dumps({k: index[k] for k in ("development", "test_counts_only")}, indent=1)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
