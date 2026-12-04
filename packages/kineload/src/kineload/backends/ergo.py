"""Read-only Protocol D geometry and independent posture interval screening."""

from pathlib import Path
import numpy as np

from kineload.io import asset, read_json, read_ref, verify, write_json
from .ergo_rules import CLASSES, load_inputs, score_interval, frame_class


def geometry(fk, q):
    """Joint centers come from the actual M_K joint frames, never neck_c."""
    rotations, positions = fk.forward(q[:, [fk.index[n] for n in fk.free]])
    joints = {j["name"]: j for j in fk.joints}

    def center(name):
        joint = joints[name]
        return positions[joint["parent"]] + rotations[joint["parent"]] @ joint["tp"]

    upper = (center("acromial_l") + center("acromial_r")) / 2
    lower = (center("hip_l") + center("hip_r")) / 2
    axis = upper - lower
    forward = rotations["pelvis"][:, :, 0].copy()
    forward[:, 1] = 0
    norm = np.linalg.norm(forward, axis=1)
    good = (norm > 1e-8) & (np.linalg.norm(axis, axis=1) > 1e-8)
    forward = np.divide(
        forward,
        norm[:, None],
        out=np.full_like(forward, np.nan),
        where=norm[:, None] > 1e-8,
    )
    lateral = np.cross(forward, [0.0, 1.0, 0.0])
    trunk = np.degrees(
        np.column_stack(
            (
                np.arctan2(np.sum(axis * forward, axis=1), axis[:, 1]),
                np.arctan2(np.sum(axis * lateral, axis=1), axis[:, 1]),
            )
        )
    )
    return trunk, good, rotations, positions


def neck_angles(transforms, observed, has_head_rotation):
    n = len(transforms)
    angles = np.full((n, 3), np.nan)
    valid = observed[:, 1] & observed[:, 2] & bool(has_head_rotation)
    valid &= np.isfinite(transforms[:, [1, 2], :3, :3]).all((1, 2, 3))
    relative = (
        transforms[valid, 1, :3, :3].transpose(0, 2, 1) @ transforms[valid, 2, :3, :3]
    )
    # Canonical chart: +X anterior, +Y superior, +Z lateral. These are
    # calibrated segment-frame angles, not the old raw skeleton rest offset.
    up, forward = relative[:, :, 1], relative[:, :, 0]
    angles[valid] = np.degrees(
        np.column_stack(
            (
                np.arctan2(up[:, 0], up[:, 1]),
                np.arctan2(up[:, 2], up[:, 1]),
                np.arctan2(forward[:, 2], forward[:, 0]),
            )
        )
    )
    return angles, valid


def run(job):
    from motiogen.evalkit.alignment.core.target_kinematics import TargetFK
    from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES

    cfg = job["config"]
    prep = job["inputs"]["kinematics"]
    out = Path(job["stage_dir"])
    out.mkdir()
    spec = next(s for s in cfg["modules"] if s["module_id"] == job["plugin_id"])
    config_path = spec.get("config_path") or str(
        Path(cfg["runtime"]["akx_root"]) / "config/ergo_rula_reba_20261105.json"
    )
    rules = read_ref(
        {
            "path": config_path,
            "sha256": "c807553bc3a867af5fe3557c790f6b3acbbc75f53cc893b35e06c94f18c60cbd",
        }
    )
    conventions = rules["conventions_not_derived"]
    r3 = next(r["rules"] for r in rules["revisions"] if r.get("id") == "r3")
    frozen = read_ref(prep["freeze"])
    contract = read_ref(prep["model_contract"])
    fk = TargetFK(frozen["model"], contract)
    for key in ("k", "observations"):
        verify(prep[key])
    with np.load(prep["k"]["path"], allow_pickle=False) as z:
        k = {name: z[name] for name in z.files}
    with np.load(prep["observations"]["path"], allow_pickle=False) as z:
        observations = {name: z[name] for name in z.files}
    if not np.array_equal(k["time"], observations["time"]):
        raise ValueError("ERGO requires identical K and observation clocks")
    q = k["q"][:, [list(k["coordinate_names"]).index(name) for name in fk.names]]
    finite = np.isfinite(q).all(1)
    safe_q = np.where(finite[:, None], q, fk.defaults)
    trunk, geometric, rotations, positions = geometry(fk, safe_q)
    pos, rot = observations["position_valid"], observations["rotation_valid"]
    measurable = (
        k["observed"]
        & (k["solver_status"] > 0)
        & finite
        & geometric
        & pos[:, [0, 1]].all(1)
    )
    neck, neck_valid = neck_angles(
        k["target_transforms"], rot, cfg["motion"]["has_head_rotation"]
    )
    neck_valid &= measurable
    neck[~neck_valid] = np.nan
    manifest = read_json(cfg["actor"]["asset_manifest"])
    shoe_ref = manifest.get("shoe_geometry")
    contacts = np.zeros((len(q), 2), bool)
    contact_valid = np.zeros(len(q), bool)
    if shoe_ref:
        shoe = read_ref(shoe_ref)
        if "actors" in shoe:
            shoe = next(
                s for s in shoe["actors"] if s["actor_id"] == cfg["actor"]["actor_id"]
            )
        for j, side in enumerate(("l", "r")):
            cloud = (
                np.einsum(
                    "nij,vj->nvi",
                    rotations["calcn_" + side],
                    shoe["local_vertices_calcn"][side],
                )
                + positions["calcn_" + side][:, None]
            )
            contacts[:, j] = cloud[:, :, 1].min(1) <= 0.02
        contact_valid = (
            pos[:, [CANONICAL_BODIES.index(s + "Foot") for s in ("L", "R")]].all(1)
            & measurable
        )
    speed = np.full(len(q), np.nan)
    bounds = np.unique(np.r_[0, np.flatnonzero(k["source_break"]), len(q)])
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        if hi - lo >= 3:
            velocity = np.gradient(
                positions["pelvis"][lo:hi][:, [0, 2]], k["time"][lo:hi], axis=0
            )
            speed[lo:hi] = np.linalg.norm(velocity, axis=1)
    support = cfg["motion"]["resolved_support_regime"]
    loads, load_receipt = load_inputs(cfg["x"]["external_loads"], support)
    ground = support == "ground_only"
    col = fk.index
    degrees = np.degrees(safe_q)
    thresholds = {m: conventions["risk_threshold_" + m] for m in ("RULA", "REBA")}
    arrays = {m: np.full((len(q), 2), np.nan) for m in thresholds}
    classes = {m: [] for m in thresholds}
    frame_rows = []
    observed_arms = {side: 0 for side in ("l", "r")}
    observed_wrists = {side: 0 for side in ("l", "r")}
    for i in range(len(q)):
        side_rows = {}
        for side, canonical in (("l", "L"), ("r", "R")):
            arm_valid = (
                measurable[i]
                and pos[
                    i,
                    [
                        CANONICAL_BODIES.index(canonical + b)
                        for b in ("UpperArm", "Forearm", "Hand")
                    ],
                ].all()
            )
            observed_arms[side] += int(arm_valid)
            inp = {
                "trunk_flexion_deg": float(trunk[i, 0]),
                "trunk_side_bent": int(
                    abs(trunk[i, 1]) > conventions["twist_and_side_bend_threshold_deg"]
                ),
                "trunk_twisted": (
                    int(
                        abs(degrees[i, col["lumbar_rotation"]])
                        > conventions["twist_and_side_bend_threshold_deg"]
                    )
                    if rot[i, [0, 1]].all()
                    else None
                ),
                "upper_arm_flexion_deg": (
                    float(degrees[i, col["arm_flex_" + side]]) if arm_valid else None
                ),
                "arm_abducted_or_rotated": (
                    int(
                        -degrees[i, col["arm_add_" + side]]
                        > conventions["abduction_threshold_deg"]
                    )
                    if arm_valid
                    else None
                ),
                "elbow_flexion_deg": (
                    float(np.clip(degrees[i, col["elbow_flex_" + side]], 0, 180))
                    if arm_valid
                    else None
                ),
                "shoulder_raised": None,
                "arm_supported": 0 if ground else None,
                "seated": 0 if ground else None,
                "trunk_supported_seated": 0 if ground else None,
                "static_over_minute": 0 if k["time"][-1] - k["time"][0] < 60 else None,
                "repeated_small_range_over4_per_minute": 0,
                **loads,
            }
            if contact_valid[i]:
                flight = not contacts[i].any()
                legs = (
                    1
                    if contacts[i].all()
                    or flight
                    or speed[i] >= r3["locomotion_speed_m_s"]
                    else 2
                )
                inp.update(
                    legs_score=legs,
                    leg_support_score=legs,
                    rapid_change_or_unstable=int(flight),
                )
            knees = [
                s
                for j, s in enumerate(("l", "r"))
                if contact_valid[i] and contacts[i, j]
            ] or ["l", "r"]
            knee_valid = pos[
                i,
                [
                    CANONICAL_BODIES.index(s + b)
                    for s in ("L", "R")
                    for b in ("Thigh", "Shank", "Foot")
                ],
            ].all()
            inp["knee_flexion_deg"] = (
                float(max(degrees[i, col["knee_angle_" + s]] for s in knees))
                if knee_valid
                else None
            )
            if neck_valid[i]:
                flex = float(neck[i, 0])
                inp.update(
                    neck_flexion_deg=(
                        0.0 if -r3["neck_extension_tolerance_deg"] <= flex < 0 else flex
                    ),
                    neck_side_bent=int(
                        abs(neck[i, 1])
                        > conventions["twist_and_side_bend_threshold_deg"]
                    ),
                    neck_twisted=int(
                        abs(neck[i, 2])
                        > conventions["twist_and_side_bend_threshold_deg"]
                    ),
                )
            # Locked wrist coordinates and missing observations cannot be read as
            # observed neutral wrists. Unknown fields go into frozen score sets.
            wrist_observed = rot[
                i, [CANONICAL_BODIES.index(canonical + b) for b in ("Forearm", "Hand")]
            ].all()
            for coordinate, key in (
                ("wrist_flex_", "wrist_flexion_deg"),
                ("wrist_dev_", "wrist_deviated"),
            ):
                name = coordinate + side
                if (
                    measurable[i]
                    and wrist_observed
                    and not contract["coordinates"][name]["locked"]
                ):
                    value = float(degrees[i, col[name]])
                    inp[key] = (
                        value
                        if key.endswith("deg")
                        else int(
                            abs(value)
                            > conventions["twist_and_side_bend_threshold_deg"]
                        )
                    )
            observed_wrists[side] += int("wrist_flexion_deg" in inp)
            side_rows[side] = {"inputs": inp, "scores": {}}
            if measurable[i]:
                for method in thresholds:
                    interval, missing = score_interval(
                        inp, method, conventions["upper_arm_bound_deg"]
                    )
                    side_rows[side]["scores"][method] = {
                        "interval": interval,
                        "missing_inputs": missing,
                    }
        row = {
            "index": i,
            "time": float(k["time"][i]),
            "measurable": bool(measurable[i]),
            "sides": side_rows,
        }
        for method, threshold in thresholds.items():
            interval = (
                [
                    max(
                        side_rows[s]["scores"][method]["interval"][j]
                        for s in ("l", "r")
                    )
                    for j in (0, 1)
                ]
                if measurable[i]
                else [None, None]
            )
            label = frame_class(interval, measurable[i], threshold)
            classes[method].append(label)
            if measurable[i]:
                arrays[method][i] = interval
            row[method] = {"lower": interval[0], "upper": interval[1], "class": label}
        frame_rows.append(row)
    count = int(measurable.sum())
    metrics = {
        "total_frames": len(q),
        "measurable_frames": count,
        "valid_frame_coverage": float(measurable.mean()),
        "observability": {
            "neck_fraction": float(neck_valid.mean()),
            "left_arm_fraction": observed_arms["l"] / len(q),
            "right_arm_fraction": observed_arms["r"] / len(q),
            "left_wrist_flexion_fraction": observed_wrists["l"] / len(q),
            "right_wrist_flexion_fraction": observed_wrists["r"] / len(q),
            "wrist_twist_fraction": 0.0,
        },
    }
    for method in thresholds:
        metrics[method] = {
            "risk_threshold": thresholds[method],
            "class_counts": {c: classes[method].count(c) for c in CLASSES},
            "class_fractions": {c: classes[method].count(c) / len(q) for c in CLASSES},
            "score_interval": {
                name: {
                    "mean": (
                        float(np.mean(arrays[method][measurable, j])) if count else None
                    ),
                    "median": (
                        float(np.median(arrays[method][measurable, j]))
                        if count
                        else None
                    ),
                    "min": (
                        float(np.min(arrays[method][measurable, j])) if count else None
                    ),
                    "max": (
                        float(np.max(arrays[method][measurable, j])) if count else None
                    ),
                }
                for j, name in enumerate(("lower", "upper"))
            },
        }
    extensions = {
        "scope": "纯姿态人因对照层; rule screening only, no human validation",
        "revision": "r3",
        "sampling": "every native K frame; no X or muscle gate",
        "geometry": {
            "model": frozen["model"],
            "trunk_upper_reference": "acromial_l/r joint parent-frame midpoint",
            "trunk_lower_reference": "hip_l/r joint parent-frame midpoint",
            "neck_reference": "calibrated canonical Head relative to Thorax; +X anterior/+Y superior/+Z lateral",
            "neck_attachment": frozen["attachment"],
            "foot_proxy": shoe_ref,
            "contact_margin_m": 0.02,
        },
        "observability_policy": "missing neck/wrist remains unknown; locked wrists never read as observed neutral",
        "r3_departures": [
            "unknown neck/wrist instead of excluded-minimum scores",
            "every native frame instead of legacy stride/trim",
        ],
        "gate_semantics": "at least one observable posture frame; not a posture acceptability or dynamics gate",
        "load_assumptions": load_receipt,
        "configuration": asset(config_path),
    }
    series = out / "frame_intervals.npz"
    np.savez_compressed(
        series,
        time=k["time"],
        measurable=measurable,
        neck_observed=neck_valid,
        neck_angles_deg=neck,
        trunk_angles_deg=trunk,
        **{m.lower() + "_bounds": a for m, a in arrays.items()},
        **{m.lower() + "_class": np.asarray(c) for m, c in classes.items()}
    )
    frame_ref = write_json(
        out / "frames.json", {"extensions": extensions, "frames": frame_rows}
    )
    summary_ref = write_json(
        out / "result.json", {"metrics": metrics, "extensions": extensions}
    )
    from kineload.ledger import numeric_leaves

    units = {
        name: (
            "fraction"
            if "fraction" in name or "coverage" in name
            else "frames" if "frames" in name or "counts" in name else "ordinal_score"
        )
        for name, value in numeric_leaves(metrics)
    }
    return {
        "metrics": metrics,
        "metric_units": units,
        "extensions": extensions,
        "gate": {
            "gate_name": "ERGO-observation-coverage",
            "passed": count > 0,
            "criteria": {"observable_frame_present": count > 0},
        },
        "artifacts": {
            "frames": frame_ref,
            "series": asset(series),
            "summary": summary_ref,
        },
        "injected_channels": [],
    }
