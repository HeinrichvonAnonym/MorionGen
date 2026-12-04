"""Secondary check of the gold ROM sets against development reference mocap (K5 contract v2, S3).

  split --output config/evalkit_rom_v1/mocap_split.json
        seeded hash over subject groups (BVH group_id, Han subject) into a fit half and a check half,
        separately per dataset; written before any check is run
  check --split S --sweep DIR --output DIR
        per frame features of BVH development references and the K4 Han development trials; excess
        over the gold union; exceedance episodes with attribution (fixed conventions below,
        applied to both halves); summary.json + episodes.json

Gold wins: nothing here widens a set.  Run through scripts/run_capped.sh with the OpenSim Python.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "utils"), str(ROOT / "utils/motiogen")]

DATA = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
WINDOWS = ROOT / "config/k_degradation_20261117/windows.json"
REFERENCES = DATA / "outputs/degradation_20261117/source_v4/references"
HAN_PREPARED = DATA / "outputs/kx_han_k4_smoke_20261122/prepared"
SEED = "k5-rom-mocap-split-v1"
# Attribution conventions (not derived): an episode shorter than MIN_EPISODE_S, or whose peak segment
# direction speed exceeds SPEED_CEILING_DEG_S (single-frame branch flips in the Han native kinematics reach
# 4000-13000 deg/s), is a mocap artifact; one lasting LONG_EPISODE_S or more that survives the other rules
# is a gold-too-strict candidate for user adjudication.  The ceiling was set after inspecting both halves
# (data-fitted percentiles and Tukey fences failed: static frames dominate BVH, flips dominate Han), so the
# check half is not held out for the attribution rule; SPEED_SENSITIVITY reports how counts move.
MIN_EPISODE_S = 0.05
LONG_EPISODE_S = 0.2
SPEED_CEILING_DEG_S = 1500.
SPEED_SENSITIVITY = (1000., 3000.)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rank(group):
    return hashlib.sha256(f"{SEED}:{group}".encode()).hexdigest()


def split(output):
    windows = json.loads(WINDOWS.read_text())["records"]
    bvh = sorted({w["group_id"] for w in windows if w["partition"] == "development" and w["status"] == "included"}, key=rank)
    han_trials = {}
    for folder in sorted(HAN_PREPARED.glob("H*")):
        record = json.loads((folder / "provenance.json").read_text())["record"]
        han_trials.setdefault(record["subject"], []).append(folder.name)
    han = sorted(han_trials, key=rank)
    halves = lambda groups: {"fit": groups[:(len(groups) + 1) // 2], "check": groups[(len(groups) + 1) // 2:]}
    out = {"schema": "rom-mocap-split-v1", "seed": SEED, "rule": "groups sorted by sha256(seed:group); first ceil(n/2) fit, rest check; per dataset",
           "sources": {"bvh_windows": str(WINDOWS.relative_to(ROOT)), "bvh_windows_sha256": sha(WINDOWS),
                       "han_prepared": str(HAN_PREPARED), "han_partition": "config/kx_han_k4_smoke_20261122/split_manifest.json (development subjects)"},
           "excluded": "KX-test subjects, TV holdout and Andy final_holdout are not read",
           "bvh": {**halves(bvh), "windows": {g: sorted(w["window_key"] for w in windows if w["group_id"] == g) for g in bvh}},
           "han": {**halves(han), "trials": han_trials}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, indent=1) + "\n")
    return out


def load_gold(sweep_dir):
    import numpy as np
    from motiogen.evalkit.rom import sets
    summary = json.loads((sweep_dir / "summary.json").read_text())
    z = np.load(sweep_dir / "sets.npz")
    balls = {f: sets.BallSet.from_arrays({k: z[f"union/{f}/{k}"] for k in ("reachable", "twist_start", "twist_width", "counts")})
             for f in ("shoulder", "hip")}
    intervals = {}
    for f in ("knee", "elbow", "ankle", "subtalar", "mtp"):
        u = summary["union"][f]
        variants = {k: u[k] for k in ("gold_interval_deg", "with_literature_interval_deg") if u[k]}
        variants.update({f"literature: {l['pose']}": l["interval_deg"] for l in u["literature"]})
        intervals[f] = variants
    return summary, balls, intervals


def frame_excess(features, balls, intervals, twist_tolerance):
    """Per side and feature: dict of excess arrays (deg) by kind."""
    import numpy as np
    from motiogen.evalkit.rom import sets
    out = {}
    for side, entry in features.items():
        e = {}
        for f, value in entry.items():
            base = "shoulder" if f == "shoulder_alt" else f
            if base in balls:
                swing, twist = balls[base].excess(*value)
                e[f] = {"swing": swing, "twist": np.where(np.nan_to_num(twist) > twist_tolerance, twist, 0.)}
            elif base in intervals:
                e[f] = {k: sets.interval_excess(value, v) for k, v in intervals[base].items()}
        out[side] = e
    return out


def collect(dataset, key, group, dt, features, excess):
    """Frame-level records per (side, feature, kind) used for episodes."""
    import numpy as np
    from motiogen.evalkit.rom.mocap import angular_speed
    rows = []
    for side, entry in excess.items():
        for f, kinds in entry.items():
            value = features[side][f]
            speed = angular_speed(value[0], value[1], dt) if isinstance(value, tuple) else np.abs(np.gradient(value, dt))
            for kind, x in kinds.items():
                rows.append({"dataset": dataset, "key": key, "group": group, "side": side, "feature": f, "kind": kind,
                             "dt": dt, "excess": np.asarray(x, float), "speed": speed,
                             "alt": excess[side]["shoulder_alt"][kind] if f == "shoulder" and "shoulder_alt" in excess[side] else None})
    return rows


def shoulder_candidates(sweep_dir, summary_in, shoulders, half_of, twist_tolerance):
    """Exceed fractions of the shoulder under each candidate set (union and every single gold model), per
    dataset and half, for the sign-off choice; also each candidate's literature containment."""
    import numpy as np
    from motiogen.evalkit.rom import sets
    z = np.load(sweep_dir / "sets.npz")
    load = lambda prefix: sets.BallSet.from_arrays({k: z[f"{prefix}/{k}"] for k in ("reachable", "twist_start", "twist_width", "counts")})
    names = ["union/shoulder"] + sorted({k.rsplit("/", 1)[0] for k in z.files if k.endswith("/shoulder/reachable") and not k.startswith("union/")
                                         and k.split("/")[1] == "r"})
    literature = json.loads(Path(summary_in["config"]).read_text())["literature"]["shoulder"]
    out = {}
    for name in names:
        ball = load(name)
        cell = {"reachable_sphere_fraction": ball.summary()["reachable_sphere_fraction"],
                "median_twist_width_deg": ball.summary()["median_twist_width_deg"], "literature": [], "exceed": {}}
        for p in literature:
            swing, twist = ball.excess(np.array([p["theta_deg"]]), np.array([p["phi_deg"]]), np.array([p.get("psi_deg", np.nan)]))
            cell["literature"].append({"pose": p["pose"], "swing_excess_deg": float(swing[0]),
                                       "twist_excess_deg": None if np.isnan(twist[0]) else float(twist[0])})
        for dataset, group, features in shoulders:
            key = f"{half_of[(dataset, group)]}/{dataset}"
            acc = cell["exceed"].setdefault(key, {"frames": 0, "swing": 0, "twist": 0, "twist_defined": 0})
            for side in features:
                swing, twist = ball.excess(*features[side]["shoulder"])
                acc["frames"] += len(swing); acc["swing"] += int((swing > 0).sum())
                acc["twist_defined"] += int(np.isfinite(twist).sum()); acc["twist"] += int((np.nan_to_num(twist) > twist_tolerance).sum())
        for acc in cell["exceed"].values():
            acc["swing_fraction"] = acc["swing"] / max(acc["frames"], 1)
            acc["twist_fraction_of_defined"] = acc["twist"] / max(acc["twist_defined"], 1)
        out[name] = cell
    return out


def attribute(duration, peak_speed, alt_clear, ceiling):
    if duration < MIN_EPISODE_S or peak_speed > ceiling:
        return "mocap_artifact"
    if alt_clear is not None and alt_clear >= .5:
        return "skeleton_definition"
    return "gold_too_strict_candidate" if duration >= LONG_EPISODE_S else "unattributed"


def check(split_path, sweep_dir, config_path, output):
    import numpy as np
    from motiogen.evalkit.rom import gold, mocap
    split_cfg = json.loads(Path(split_path).read_text())
    config = json.loads(Path(config_path).read_text())
    summary_in, balls, intervals = load_gold(sweep_dir)
    tol = config["mapping"]["twist_tolerance_deg"]
    half_of = {("bvh", g): h for h in ("fit", "check") for g in split_cfg["bvh"][h]}
    half_of.update({("han", g): h for h in ("fit", "check") for g in split_cfg["han"][h]})
    rows, shoulders = [], []
    for group, keys in split_cfg["bvh"]["windows"].items():
        for key in keys:
            z = np.load(REFERENCES / f"{key}.npz", allow_pickle=True)
            features = mocap.bvh_features(z["positions"], z["names"])
            shoulders.append(("bvh", group, features))
            rows += collect("bvh", key, group, float(np.median(np.diff(z["times"]))), features,
                            frame_excess(features, balls, intervals, tol))
    spec = config["models"][config["targets"]["han_native"]["spec"]]
    han_models = {}
    for group, keys in split_cfg["han"]["trials"].items():
        for key in keys:
            folder = HAN_PREPARED / key
            model = folder / "native" / "kinematics.osim"
            rig = gold.Rig(gold.kinematic_copy(model, output / "kinematic_models" / key), spec)
            signs = {f: rig.anatomical_sign(f, f"{base}_r", "r") for f, base in spec["coordinate_features"].items()}
            han_models[key] = {"model": str(model), "sha256": sha(model), "anatomical_sign": signs}
            z = np.load(folder / "native_motion.npz", allow_pickle=True)
            features = mocap.native_features(rig, z["coordinate_names"], z["coordinates"], spec["coordinate_features"], signs)
            shoulders.append(("han", group, features))
            rows += collect("han", key, group, float(np.median(np.diff(z["times"]))), features,
                            frame_excess(features, balls, intervals, tol))
    for r in rows:
        r["half"] = half_of[(r["dataset"], r["group"])]
    episodes, table = [], {}
    for r in rows:
        mask = r["excess"] > 0
        cell = table.setdefault(f"{r['half']}/{r['dataset']}/{r['feature']}/{r['kind']}", {"frames": 0, "exceed": 0, "excess": []})
        cell["frames"] += int(np.isfinite(r["excess"]).sum()); cell["exceed"] += int(mask.sum()); cell["excess"].append(r["excess"][mask])
        if r["feature"] == "shoulder_alt":
            continue
        for start, stop in mocap.episodes(mask):
            duration = (stop - start) * r["dt"]
            lo, hi = max(start - 2, 0), min(stop + 2, len(r["speed"]))
            peak_speed = float(np.nanmax(r["speed"][lo:hi]))
            alt_clear = None if r["alt"] is None else float(np.mean(r["alt"][start:stop] <= 0))
            causes = {ceiling: attribute(duration, peak_speed, alt_clear, ceiling) for ceiling in (SPEED_CEILING_DEG_S,) + SPEED_SENSITIVITY}
            cause = causes[SPEED_CEILING_DEG_S]
            episodes.append({"half": r["half"], "dataset": r["dataset"], "key": r["key"], "group": r["group"], "side": r["side"],
                             "feature": r["feature"], "kind": r["kind"], "frames": [int(start), int(stop)],
                             "duration_s": float(duration), "max_excess_deg": float(np.max(r["excess"][start:stop])),
                             "peak_speed_deg_s": peak_speed,
                             "attribution_at_ceiling": {str(int(k)): v for k, v in causes.items()},
                             "alt_thorax_clear_fraction": alt_clear, "attribution": cause})
    for cell in table.values():
        x = np.concatenate(cell.pop("excess")) if cell["exceed"] else np.zeros(0)
        cell["exceed_fraction"] = cell["exceed"] / max(cell["frames"], 1)
        cell["excess_p50_p95_max_deg"] = [float(np.percentile(x, q)) for q in (50, 95, 100)] if len(x) else None
    by_cause = {}
    for e in episodes:
        k = f"{e['half']}/{e['dataset']}/{e['feature']}/{e['kind']}"
        by_cause.setdefault(k, {}).setdefault(e["attribution"], 0)
        by_cause[k][e["attribution"]] += 1
    candidates = shoulder_candidates(sweep_dir, summary_in, shoulders, half_of, tol)
    sensitivity = {}
    for e in episodes:
        for ceiling, cause in e["attribution_at_ceiling"].items():
            k = f"{e['half']}/{e['dataset']}/{e['feature']}/{e['kind']}@{ceiling}"
            sensitivity.setdefault(k, {}).setdefault(cause, 0)
            sensitivity[k][cause] += 1
    output.mkdir(parents=True, exist_ok=True)
    result = {"schema": "rom-mocap-check-v1", "split": str(split_path), "split_sha256": sha(split_path),
              "sweep_sets_sha256": summary_in["sets_sha256"], "config_sha256": sha(config_path),
              "code_sha256": {p: sha(ROOT / p) for p in ("utils/motiogen/evalkit/rom/mocap.py", "utils/motiogen/evalkit/rom/geometry.py",
                                                         "utils/motiogen/evalkit/rom/gold.py", "python/scripts/rom_mocap_check.py")},
              "conventions": {"min_episode_s": MIN_EPISODE_S, "long_episode_s": LONG_EPISODE_S, "speed_ceiling_deg_s": SPEED_CEILING_DEG_S, "speed_sensitivity_deg_s": list(SPEED_SENSITIVITY),
                              "twist_tolerance_deg": tol, "basis": "not derived; see module constants"},
              "sensitivity": sensitivity,
              "han_models": han_models, "shoulder_candidates": candidates, "frame_table": table, "episode_counts": by_cause, "episodes": len(episodes)}
    plain = lambda o: o.tolist() if hasattr(o, "tolist") else float(o)
    (output / "summary.json").write_text(json.dumps(result, indent=1, sort_keys=True, default=plain))
    (output / "episodes.json").write_text(json.dumps(episodes, indent=0, default=plain))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("split"); p.add_argument("--output", type=Path, default=ROOT / "config/evalkit_rom_v1/mocap_split.json")
    p = sub.add_parser("check"); p.add_argument("--split", type=Path, default=ROOT / "config/evalkit_rom_v1/mocap_split.json")
    p.add_argument("--sweep", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path, default=ROOT / "config/evalkit_rom_v1/gold.json")
    args = parser.parse_args()
    if args.command == "split":
        out = split(args.output)
        print(json.dumps({d: {h: out[d][h] for h in ("fit", "check")} for d in ("bvh", "han")}, indent=1))
    else:
        r = check(args.split, args.sweep, args.config, args.output)
        print(json.dumps({"episode_counts": r["episode_counts"]}, indent=1))


if __name__ == "__main__":
    raise SystemExit(main())
