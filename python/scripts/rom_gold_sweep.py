"""Gold range of motion from reference OpenSim models (K5 contract v2, S2).

  inspect MODEL...                         joint structure, coordinates, ranges, locks, constraints
  sweep --config C --output DIR [--samples N] [--seed S]
        per gold model and side: FK samples -> ball sets / hinge curves; union over models declared
        gold for that feature; neutral-pose checks; literature containment; summary.json + sets.npz
  map --sweep DIR --output DIR [--targets T...] [--step-deg S]
        union sets onto each target model's coordinates: in-set component box + signed distance field
        (ball joints), coordinate ranges (hinges, ankle/subtalar/mtp variants), self-consistency maps
  calibrate [--contracts C...] [--actor-indexes I...] --output DIR [--samples N]
        interpolated signed distance vs the exact set check on uniform in-box poses of each gold
        contract's target model -> the solver margin (constraint.SDF_MARGIN_DEG)

Run through scripts/run_capped.sh with the OpenSim Python.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "utils"), str(ROOT / "utils/motiogen")]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inspect(paths, scratch):
    import numpy as np
    import opensim as osim
    from motiogen.evalkit.rom.gold import kinematic_copy
    osim.Logger.setLevelString("error")
    out = {}
    for path in paths:
        model = osim.Model(str(kinematic_copy(path, scratch / sha(path)[:12]))); state = model.initSystem()
        cs, js, ks = model.getCoordinateSet(), model.getJointSet(), model.getConstraintSet()
        joints = {}
        for i in range(js.getSize()):
            j = js.get(i)
            joints[j.getName()] = {"type": j.getConcreteClassName(), "parent": j.getParentFrame().findBaseFrame().getName(),
                                   "child": j.getChildFrame().findBaseFrame().getName(),
                                   "coordinates": [j.get_coordinates(k).getName() for k in range(j.numCoordinates())]}
        coords = {cs.get(i).getName(): {"range_deg": np.degrees([cs.get(i).getRangeMin(), cs.get(i).getRangeMax()]).round(2).tolist()
                                        if cs.get(i).getMotionType() == 1 else [cs.get(i).getRangeMin(), cs.get(i).getRangeMax()],
                                        "locked": bool(cs.get(i).getDefaultLocked()), "clamped": bool(cs.get(i).getDefaultClamped()),
                                        "dependent": bool(cs.get(i).isDependent(state)),
                                        "default_deg": float(np.degrees(cs.get(i).getDefaultValue()))}
                  for i in range(cs.getSize())}
        constraints = [{"name": ks.get(i).getName(), "type": ks.get(i).getConcreteClassName(), "enforced": bool(ks.get(i).isEnforced(state))}
                       for i in range(ks.getSize())]
        out[str(path)] = {"sha256": sha(path), "joints": joints, "coordinates": coords, "constraints": constraints}
    return out


def sweep(config_path, output, samples, seed):
    import numpy as np
    from motiogen.model_resources import model_path
    from motiogen.evalkit.rom import gold, sets
    config = json.loads(Path(config_path).read_text())
    output.mkdir(parents=True, exist_ok=True)
    arrays, summary = {}, {"schema": "rom-gold-sweep-v1", "config": str(config_path), "config_sha256": sha(config_path),
                           "code_sha256": {p: sha(ROOT / p) for p in ("utils/motiogen/evalkit/rom/geometry.py",
                                                                      "utils/motiogen/evalkit/rom/sets.py",
                                                                      "utils/motiogen/evalkit/rom/gold.py",
                                                                      "python/scripts/rom_gold_sweep.py")},
                           "samples_per_side": samples, "seed": seed, "cells": sets.CELLS, "models": {}, "union": {}}
    balls = {f: [] for f in gold.BALL}; hinges = {f: [] for f in gold.HINGE}
    coordinates = {f: [] for f in ("ankle", "subtalar", "mtp")}
    for name, spec in config["models"].items():
        try:
            path = model_path(spec["registry"])
        except KeyError:
            path = None
        if path is None or not path.is_file() or "sides" not in spec:
            summary["models"][name] = {"status": spec.get("status", "missing"), "path": str(path), "download": spec.get("download")}
            continue
        digest = sha(path)
        if spec.get("sha256") and digest != spec["sha256"]:
            raise ValueError(f"{name}: model file changed ({digest})")
        rig = gold.Rig(gold.kinematic_copy(path, output / "kinematic_models" / name), spec)
        record = {"path": str(path), "sha256": digest, "assembled": rig.assemble, "gold_for": spec["gold_for"], "sides": {}}
        for side in spec["sides"]:
            entry = {"neutral": gold.neutral_features(rig, side)}
            for feature in gold.BALL:
                if feature not in spec["sides"][side]["drivers"]:
                    continue
                motion = gold.motion_drivers(spec, feature, path)
                s = gold.sample_ball(rig, feature, side, samples, seed, motion)
                ball = sets.BallSet.fit(s["theta"], s["phi"], s["psi"])
                arrays.update({f"{name}/{side}/{feature}/{k}": v for k, v in ball.to_arrays().items()})
                entry[feature] = {**ball.summary(), "locked_drivers": s["locked_drivers"], "twist_defined_fraction": float(np.isfinite(s["psi"]).mean()),
                                  "motion_drivers": None if motion is None else {"coordinates": motion["coordinates"], "frames": len(motion["frames"]),
                                                                                  "files": len(motion["files"])}}
                if spec["gold_for"].get(feature, {}).get("gold"):
                    balls[feature].append((f"{name}/{side}", ball))
            for feature in gold.HINGE:
                key = gold.BALL["shoulder" if feature == "elbow" else "hip"][4]
                if key not in spec["sides"][side]:
                    continue
                h = gold.sweep_hinge(rig, feature, side)
                interval = [float(h["flexion_deg"].min()), float(h["flexion_deg"].max())]
                monotonic = bool(np.all(np.diff(h["flexion_deg"]) >= -1e-6) or np.all(np.diff(h["flexion_deg"]) <= 1e-6))
                entry[feature] = {"coordinate": h["coordinate"], "coordinate_range_deg": [float(h["coordinate_deg"][0]), float(h["coordinate_deg"][-1])],
                                  "flexion_interval_deg": interval, "monotonic": monotonic, "locked": h["locked"]}
                if spec["gold_for"].get(feature, {}).get("gold"):
                    hinges[feature].append((f"{name}/{side}", interval))
            for feature, base in spec.get("coordinate_features", {}).items():
                c = rig.coords.get(f"{base}_{side}")
                lo, hi = np.degrees(rig.range(c))
                effect = rig.coordinate_effect(c.getName(), side)
                sign = 1 if effect[gold.ANATOMICAL_AXIS[feature]] > 0 else -1
                value = {"coordinate": c.getName(), "range_deg": [float(lo), float(hi)], "locked": bool(c.getDefaultLocked()),
                         "rotation_vector_for_plus_20_deg": effect, "anatomical_sign": sign,
                         "anatomical_range_deg": sorted([float(sign * lo), float(sign * hi)])}
                entry[feature] = value
                if spec["gold_for"].get(feature, {}).get("gold") and not value["locked"] and not spec["gold_for"][feature].get("placeholder"):
                    coordinates[feature].append((f"{name}/{side}", value["anatomical_range_deg"]))
            record["sides"][side] = entry
        summary["models"][name] = record
    for feature, members in balls.items():
        if not members:
            continue
        union = members[0][1]
        for _, ball in members[1:]:
            union = union.union(ball)
        arrays.update({f"union/{feature}/{k}": v for k, v in union.to_arrays().items()})
        summary["union"][feature] = {**union.summary(), "members": [m for m, _ in members],
                                     "pairwise_reachable_jaccard": {f"{a}|{b}": float((x.reachable & y.reachable).sum() / max((x.reachable | y.reachable).sum(), 1))
                                                                    for i, (a, x) in enumerate(members) for b, y in members[i + 1:]},
                                     "literature": literature_check(union, config["literature"].get(feature, []))}
    for feature, members in {**hinges, **coordinates}.items():
        literature = config["literature"].get(feature, [])
        gold_interval = None
        for _, other in members:
            gold_interval = other if gold_interval is None else sets.interval_union(gold_interval, other)
        with_literature = gold_interval
        for item in literature:
            with_literature = item["interval_deg"] if with_literature is None else sets.interval_union(with_literature, item["interval_deg"])
        summary["union"][feature] = {"gold_interval_deg": gold_interval, "with_literature_interval_deg": with_literature,
                                     "members": [m for m, _ in members], "per_member": dict(members), "literature": literature}
    np.savez_compressed(output / "sets.npz", **arrays)
    summary["sets_sha256"] = sha(output / "sets.npz")
    (output / "summary.json").write_text(sets.dumps(summary))
    return summary


def literature_check(ball, points):
    """Each literature pose (theta, phi[, psi]) with its swing and twist excess against the union set."""
    import numpy as np
    out = []
    for p in points:
        swing, twist = ball.excess(np.array([p["theta_deg"]]), np.array([p["phi_deg"]]), np.array([p.get("psi_deg", np.nan)]))
        out.append({**p, "swing_excess_deg": float(swing[0]), "twist_excess_deg": None if np.isnan(twist[0]) else float(twist[0])})
    return out


def target_model(target):
    contract = json.loads((ROOT / target["contract"]).read_text())
    provenance = contract["provenance"]
    path = Path(provenance.get("file") or provenance["representative_file"])
    digest = sha(path)
    if digest != (provenance.get("sha256") or provenance["representative_sha256"]):
        raise ValueError(f"{path}: model file changed ({digest})")
    return path, digest


def cached_grid(output, target, model_sha, rig, feature, side, step_deg, extent_deg):
    """Grid FK features are the slow part; cache them per target model, side, feature and grid."""
    import numpy as np
    from motiogen.evalkit.rom import mapping
    path = output / "grid_cache" / f"{target}_{side}_{feature}_{step_deg:g}_{extent_deg:g}_{model_sha[:12]}.npz"
    if path.is_file():
        z = np.load(path)
        return z["theta"], z["phi"], z["psi"]
    axes = [mapping.grid_axes(step_deg, extent_deg)] * 3
    theta, phi, psi = mapping.ball_features_on_grid(rig, feature, side, axes)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, theta=theta, phi=phi, psi=psi)
    return theta, phi, psi


def map_sets(config_path, sweep_dir, output, targets=None, step_deg=None):
    """Union sets (and self-consistency sets) onto each target model's coordinates."""
    import numpy as np
    from motiogen.evalkit.rom import gold, mapping, sets
    config = json.loads(Path(config_path).read_text())
    summary_in = json.loads((sweep_dir / "summary.json").read_text())
    z = np.load(sweep_dir / "sets.npz")
    load = lambda prefix: sets.BallSet.from_arrays({k: z[f"{prefix}/{k}"] for k in ("reachable", "twist_start", "twist_width", "counts")})
    m = dict(config["mapping"], **({"step_deg": step_deg, "step_override": True} if step_deg else {}))
    output.mkdir(parents=True, exist_ok=True)
    arrays, result = {}, {"schema": "rom-mapping-v1", "config_sha256": sha(config_path), "sweep_sets_sha256": summary_in["sets_sha256"],
                          "code_sha256": {p: sha(ROOT / p) for p in ("utils/motiogen/evalkit/rom/mapping.py", "utils/motiogen/evalkit/rom/gold.py",
                                                                     "python/scripts/rom_gold_sweep.py")},
                          "mapping": m, "targets": {}, "self_consistency": []}
    rigs = {}
    for name, target in config["targets"].items():
        if targets and name not in targets:
            continue
        path, digest = target_model(target)
        rigs[name] = rig = gold.Rig(gold.kinematic_copy(path, output / "kinematic_models" / name), config["models"][target["spec"]])
        record = {"model": str(path), "sha256": digest, "sides": {}}
        for side in rig.spec["sides"]:
            entry = {}
            for feature in gold.BALL:
                if f"union/{feature}/reachable" not in z:
                    continue
                grid = cached_grid(output, name, digest, rig, feature, side, m["step_deg"], m["extent_deg"])
                r = mapping.map_ball(rig, feature, side, load(f"union/{feature}"), m["twist_tolerance_deg"], m["step_deg"],
                                     m["extent_deg"], m["box_coverage"], grid, m["twist_bin_deg"], m.get("sdf_step_deg"))
                arrays[f"{name}/{side}/{feature}/sdf_deg"] = r.pop("sdf_deg").astype(np.float32)
                arrays[f"{name}/{side}/{feature}/axis_deg"] = r.pop("sdf_axis_deg")
                inside, component = r.pop("inside"), r.pop("component")
                r.pop("allowed")
                r.pop("axes_deg")
                r["inside_fraction"] = float(inside.mean()); r["component_fraction_of_grid"] = float(component.mean())
                entry[feature] = r
            for feature in gold.HINGE:
                u = summary_in["union"].get(feature)
                if u and u["gold_interval_deg"]:
                    entry[feature] = {k: mapping.map_hinge(rig, feature, side, u[k]) for k in ("gold_interval_deg", "with_literature_interval_deg")}
            for feature in ("ankle", "subtalar", "mtp"):
                u, c = summary_in["union"].get(feature), rig.coords.get(f"{config['models'][target['spec']]['coordinate_features'][feature]}_{side}")
                rec = summary_in["models"][target["spec"]]["sides"][side][feature]
                entry[feature] = {"coordinate": c.getName(), "anatomical_sign": rec["anatomical_sign"],
                                  "current_range_deg": list(np.degrees(rig.range(c))), "locked": bool(c.getDefaultLocked()),
                                  "variants": {k: mapping.map_coordinate(rec["anatomical_sign"], u[k]) for k in ("gold_interval_deg", "with_literature_interval_deg") if u[k]}}
                entry[feature]["variants"].update({f"literature: {l['pose']}": mapping.map_coordinate(rec["anatomical_sign"], l["interval_deg"]) for l in u["literature"]})
            record["sides"][side] = entry
        result["targets"][name] = record
    for model, side, feature, name in m["self_consistency"]:
        if name not in rigs:
            continue
        grid = cached_grid(output, name, result["targets"][name]["sha256"], rigs[name], feature, side, m["step_deg"], m["extent_deg"])
        r = mapping.map_ball(rigs[name], feature, side, load(f"{model}/{side}/{feature}"), m["twist_tolerance_deg"], m["step_deg"],
                             m["extent_deg"], m["box_coverage"], grid, m["twist_bin_deg"])
        component, axes = r.pop("allowed"), r.pop("axes_deg")
        own = np.ones(component.shape, bool)
        for k, (lo, hi) in enumerate(r["current_range_deg"]):
            shape = [1, 1, 1]; shape[k] = -1
            own &= ((axes[k] >= lo - 1e-9) & (axes[k] <= hi + 1e-9)).reshape(shape)
        result["self_consistency"].append({"set": f"{model}/{side}/{feature}", "target": name, "box_deg": r["box_deg"],
                                           "current_range_deg": r["current_range_deg"],
                                           "own_box_recall": float((component & own).sum() / own.sum()),
                                           "outside_own_box_fraction_of_allowed": float((component & ~own).sum() / component.sum()),
                                           "box_key_coverage": r["box_key_coverage"]})
    np.savez_compressed(output / "mapping.npz", **arrays)
    result["mapping_sha256"] = sha(output / "mapping.npz")
    (output / "summary.json").write_text(sets.dumps(result))
    return result


BAND_DEG = .5


def calibrate(contracts, output, samples, seed, actor_indexes=()):
    """Interpolated signed distance against the exact set check on uniform poses in each feature's box
    of each gold contract's target model (and of each actor model of ``actor_indexes``, whose geometry
    differs from the target the grid was built on); precision/recall of ``distance >= margin``."""
    import numpy as np
    from motiogen.evalkit.rom import gold
    from motiogen.evalkit.rom.constraint import RomConstraint
    from motiogen.evalkit.rom.sets import dumps, inside
    margins = np.arange(0., 10.01, .5)
    result = {"schema": "rom-sdf-calibration-v1", "samples": samples, "seed": seed, "margins_deg": margins.tolist(),
              "code_sha256": {p: sha(ROOT / p) for p in ("utils/motiogen/evalkit/rom/constraint.py", "python/scripts/rom_gold_sweep.py")},
              "contracts": {}}
    rng = np.random.default_rng(seed)
    jobs = []
    for path in contracts:
        contract = json.loads(Path(path).read_text())
        provenance = contract["provenance"]
        jobs.append((contract["name"], contract, gold.kinematic_copy(Path(provenance.get("file") or provenance["representative_file"]),
                                                                    output / "kinematic_models" / contract["name"])))
    for index_path in actor_indexes:
        index = json.loads(Path(index_path).read_text())
        contract = json.loads(Path(index["contract"]).read_text())
        for actor_id, actor in index["actors"].items():
            receipt = json.loads(Path(actor["receipt"]).read_text())
            jobs.append((f"{contract['name']}@{actor_id}", contract, Path(receipt["model"]["path"])))
    for label, contract, model in jobs:
        rom = RomConstraint(contract["rom"])
        record = {}
        for name, e in rom.features.items():
            box = np.array(e["box_deg"])
            q = rng.uniform(box[:, 0], box[:, 1], (samples, 3))
            distance, _ = rom.distance(name, q)
            theta, phi, psi = rom.feature_values(model, e["drivers"], q, only={name})[name]
            exact = inside(rom.balls[e["feature"]], theta, phi, psi, rom.tolerance)
            rows = []
            for m in margins:
                kept, band = distance >= m, (distance >= m) & (distance < m + BAND_DEG)
                rows.append({"margin_deg": float(m), "kept": int(kept.sum()),
                             "precision": float(exact[kept].mean()) if kept.any() else None,
                             "recall": float(kept[exact].mean()) if exact.any() else None,
                             "band": int(band.sum()), "band_inside": int(exact[band].sum())})
            ok = [r["margin_deg"] for r in rows if r["precision"] is not None and r["precision"] >= .999]
            record[name] = {"box_deg": e["box_deg"], "exact_inside_fraction": float(exact.mean()),
                            "sign_agreement": float(((distance >= 0) == exact).mean()), "rows": rows,
                            "smallest_margin_precision_999_deg": min(ok) if ok else None}
        result["contracts"][label] = record
    pooled = []
    for k, m in enumerate(margins):
        band = sum(r["rows"][k]["band"] for c in result["contracts"].values() for r in c.values())
        inside_band = sum(r["rows"][k]["band_inside"] for c in result["contracts"].values() for r in c.values())
        pooled.append({"margin_deg": float(m), "band": band, "band_precision": inside_band / band if band else None})
    result["pooled_band"] = pooled
    result["band_deg"] = BAND_DEG
    result["criterion"] = ("solutions pinned by the set sit at distance ~margin, so the margin is the smallest one whose pooled "
                           f"precision in [margin, margin + {BAND_DEG}) is >= 0.999 over all models and features")
    result["margin_deg"] = next((p["margin_deg"] for p in pooled if p["band_precision"] is not None and p["band_precision"] >= .999), None)
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(dumps(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("inspect"); p.add_argument("models", nargs="+", type=Path); p.add_argument("--output", type=Path)
    p = sub.add_parser("sweep"); p.add_argument("--config", type=Path, default=ROOT / "config/evalkit_rom_v1/gold.json")
    p.add_argument("--output", type=Path, required=True); p.add_argument("--samples", type=int, default=200000)
    p.add_argument("--seed", type=int, default=20261123)
    p = sub.add_parser("map"); p.add_argument("--config", type=Path, default=ROOT / "config/evalkit_rom_v1/gold.json")
    p.add_argument("--sweep", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
    p.add_argument("--targets", nargs="*"); p.add_argument("--step-deg", type=float, help="probe runs only; overrides config")
    p = sub.add_parser("calibrate"); p.add_argument("--contracts", nargs="+", type=Path, default=[
        ROOT / "config/evalkit_actor_prior_v1/contracts/rajagopal_gold_v1.json", ROOT / "config/evalkit_actor_prior_v1/contracts/han_gold_v1.json"])
    p.add_argument("--output", type=Path, required=True); p.add_argument("--samples", type=int, default=20000)
    p.add_argument("--seed", type=int, default=20261124)
    p.add_argument("--actor-indexes", nargs="*", type=Path, default=[], help="actor index.json files built under a gold contract")
    args = parser.parse_args()
    if args.command == "calibrate":
        r = calibrate(args.contracts, args.output, args.samples, args.seed, args.actor_indexes)
        print(json.dumps({"margin_deg": r["margin_deg"], **{c: {n: {k: v[k] for k in ("exact_inside_fraction", "sign_agreement", "smallest_margin_precision_999_deg")}
                                                                for n, v in rec.items()} for c, rec in r["contracts"].items()}}, indent=1))
        return 0
    if args.command == "inspect":
        out = inspect(args.models, (args.output.parent if args.output else Path.cwd()) / "kinematic_models")
        text = json.dumps(out, indent=1)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(text)
        else:
            print(text)
    elif args.command == "map":
        r = map_sets(args.config, args.sweep, args.output, args.targets, args.step_deg)
        print(json.dumps({"self_consistency": r["self_consistency"],
                          "boxes": {t: {side: {f: v.get("box_deg") for f, v in e.items() if isinstance(v, dict) and "box_deg" in v}
                                        for side, e in rec["sides"].items()} for t, rec in r["targets"].items()}}, indent=1))
    else:
        s = sweep(args.config, args.output, args.samples, args.seed)
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("max_elevation_deg", "reachable_sphere_fraction", "flexion_interval_deg", "members")}
                          for k, v in s["union"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
