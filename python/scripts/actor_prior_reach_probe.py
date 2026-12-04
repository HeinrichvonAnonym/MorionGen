#!/usr/bin/env python3
"""Offline in-contract reachability probe for one completed K5 fit.

Re-solves sampled native frames of ``fit/`` on its own frozen solve model with
declared refinement variants and reports per-target input residuals (D only;
no reference enters). Run with OSIM_PYTHON.

  actor_prior_reach_probe.py FIT_DIR CANDIDATE OUT.json [--stride N] [--variants a,b]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "utils"), str(ROOT / "utils/motiogen")]

EDGES = [(side, a, b) for side in ("left", "right")
         for a, b in [("hip", "knee"), ("knee", "ankle"), ("ankle", "foot"), ("shoulder", "elbow"), ("elbow", "wrist")]]
EDGE_NAMES = [f"{side}_{a}_{b}" for side, a, b in EDGES] + ["trunk", "shoulder_line", "pelvis_line"]

# Declared diagnostic variants. ``exclude`` masks one input point (partial-body
# observation policy) to bound what the remaining targets can reach.
VARIANTS = {
    "selected_per_frame": {},
    "exclude_right_foot": {"exclude": ["right_foot"]},
    "grouped_pseudo_huber": {"target_loss": "grouped_pseudo_huber"},
    "grouped_pseudo_huber_no_violation": {"target_loss": "grouped_pseudo_huber", "target_violation_weight": 0.0},
    "no_violation": {"target_violation_weight": 0.0},
    "feet_excluded_start": {"stage_start": ["left_foot", "right_foot"]},
    "feet_excluded_start_huber": {"stage_start": ["left_foot", "right_foot"], "target_loss": "grouped_pseudo_huber"},
    "secondary_feet": {"secondary_targets": ["left_foot", "right_foot"]},
    "secondary_distal_both": {"secondary_targets": ["left_foot", "right_foot", "left_ankle", "right_ankle"]},
    # Irreducible foot residual when every proximal target is met exactly: only the ankles move.
    "feet_excluded_then_ankles_only": {"stage_start": ["left_foot", "right_foot"],
                                       "active_coordinates": ["ankle_angle_l", "ankle_angle_r"]},
    # Gold contracts free the subtalar: feet as primary targets, and the irreducible residual with ankle + subtalar.
    "primary_feet": {"secondary_targets": []},
    "feet_excluded_then_ankle_subtalar_only": {"stage_start": ["left_foot", "right_foot"], "secondary_targets": [],
                                               "active_coordinates": ["ankle_angle_l", "ankle_angle_r",
                                                                      "subtalar_angle_l", "subtalar_angle_r"]},
    # Constructive reachability: feet primary, every target's excess above 0.8 of its scale dominating, long solves.
    "primary_feet_violation_dominant": {"secondary_targets": [], "target_violation_weight": 40.0, "max_nfev": 400},
    "primary_feet_violation_dominant_from_feet_free": {"stage_start": ["left_foot", "right_foot"], "secondary_targets": [],
                                                       "target_violation_weight": 40.0, "max_nfev": 400},
}
# Penalty continuation (feet primary, unchanged iteration budget): at a local optimum the squared hinge gives
# x - m = lambda / (2 w^2), so lambda = 2 w^2 (x - m) estimates the multiplier of x <= m along w.
for _w in (4, 8, 16, 32, 64):
    VARIANTS[f"hinge_w{_w}"] = {"secondary_targets": [], "target_violation_weight": float(_w), "target_margin_fraction": 0.8,
                                "joint_angle_weight": 1.0}


def read_trc(path):
    import opensim as osim
    import biomech
    table = osim.TimeSeriesTableVec3(str(path))
    labels = list(table.getColumnLabels())
    source = {**{n: biomech.MARKERS[n][2] for n in biomech.MARKERS}, **{n: biomech.AXIAL[n][1] for n in biomech.AXIAL}}
    points = np.array([[[table.getRowAtIndex(i)[k].get(j) for j in range(3)] for k in range(len(labels))]
                       for i in range(table.getNumRows())])
    return points, [source[n] for n in labels]


def residuals(model_path, labels, rows, goal_points, names):
    import opensim as osim
    import biomech
    from motiogen.evalkit.k.constraints import couplers, synchronize
    model = osim.Model(str(model_path)); state = model.initSystem(); bindings = couplers(model, state)
    joints = [model.getJointSet().get(j).getChildFrame() for j, _, _ in biomech.MARKERS.values()]
    sources = [s for _, _, s in biomech.MARKERS.values()]
    ni = {n: j for j, n in enumerate(sources)}
    index = {n: j for j, n in enumerate(names)}

    def vectors(p):
        v = [p[ni[f"{s}_{b}"]] - p[ni[f"{s}_{a}"]] for s, a, b in EDGES]
        hips = p[[ni["left_hip"], ni["right_hip"]]]; shoulders = p[[ni["left_shoulder"], ni["right_shoulder"]]]
        v += [shoulders.mean(0) - hips.mean(0), shoulders[1] - shoulders[0], hips[1] - hips[0]]
        return np.vstack(v)

    out = []
    for row, goal in zip(rows, goal_points):
        biomech._set(model, state, labels, row); synchronize(state, bindings); model.realizePosition(state)
        p = np.array([[j.getPositionInGround(state).get(k) for k in range(3)] for j in joints])
        g = goal[[index[n] for n in sources]]
        u, gu = vectors(p), vectors(g)
        cos = np.sum(u * gu, -1) / np.linalg.norm(u, axis=-1) / np.linalg.norm(gu, axis=-1)
        hip = [ni["left_hip"], ni["right_hip"]]
        pos = np.linalg.norm((p - p[hip].mean(0)) - (g - g[hip].mean(0)), axis=-1) * 100
        out.append({"direction_deg": dict(zip(EDGE_NAMES, np.rad2deg(np.arccos(np.clip(cos, -1, 1))).tolist())),
                    "position_cm": dict(zip(sources, pos.tolist()))})
    return out


def summarize(per_frame):
    keys = {"direction_deg": EDGE_NAMES, "position_cm": list(per_frame[0]["position_cm"])}
    return {kind: {k: {"median": float(np.median([f[kind][k] for f in per_frame])),
                       "p95": float(np.percentile([f[kind][k] for f in per_frame], 95)),
                       "max": float(np.max([f[kind][k] for f in per_frame]))} for k in names}
            for kind, names in keys.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fit", type=Path); parser.add_argument("candidate"); parser.add_argument("out", type=Path)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--pool", type=Path, default=ROOT / "config/evalkit_actor_prior_v1/k5_pool.json")
    parser.add_argument("--contract", type=Path, help="contract of the fit; with a rom block its sets enter every solve and are checked")
    args = parser.parse_args()
    import biomech
    from motiogen.evalkit.k.refinement import refine
    rom = None
    if args.contract is not None and json.loads(args.contract.read_text()).get("rom"):
        from motiogen.evalkit.rom.constraint import RomConstraint
        rom = RomConstraint(json.loads(args.contract.read_text())["rom"])
    fit = args.fit
    base = dict(json.loads(args.pool.read_text())["candidates"])[args.candidate.split("__")[0]]["refinement"]
    model = fit / "model.osim"
    _, labels, ik = biomech.read_storage(fit / "ik/ik.mot")
    points, names = read_trc(fit / "markers.trc")
    frames = np.arange(0, len(points), args.stride)
    record = {"fit": str(fit), "candidate": args.candidate, "frames": frames.tolist(), "variants": {},
              "scope": "Per-frame input residuals on the frozen solve model; temporal terms and knee restart off; D only"}
    for name in args.variants.split(","):
        spec = dict(VARIANTS[name]); exclude = spec.pop("exclude", []); stage = spec.pop("stage_start", [])
        settings = {**base, **spec, "direction_continuity_weight": 0.0, "direction_rate_violation_weight": 0.0,
                    "extra_start": "none", "continuity_weight": 0.0}
        settings.pop("leg_axial_transport", None)
        goal = points[frames].copy()
        if exclude:
            settings["observation_policy"] = "partial_body_v1"
            for n in exclude: goal[:, names.index(n)] = np.nan
        start = ik[frames]
        if stage:
            partial = goal.copy()
            for n in stage: partial[:, names.index(n)] = np.nan
            stage_settings = {**base, **{k: v for k, v in settings.items() if k != "active_coordinates"},
                              "observation_policy": "partial_body_v1"}
            if "active_coordinates" not in base: stage_settings.pop("active_coordinates", None)
            start, _ = refine(model, labels, start, partial, names, stage_settings, rom=rom)
        solved, receipt = refine(model, labels, start, goal, names, settings, rom=rom)
        per_frame = residuals(model, labels, solved, points[frames], names)
        outside = None if rom is None else {n: int((~f["inside"]).sum()) for n, f in rom.frames(model, labels, solved).items()}
        coords = {n: {"min": float(solved[:, labels.index(n)].min()), "max": float(solved[:, labels.index(n)].max())}
                  for n in ("pelvis_tilt", "pelvis_list", "hip_flexion_r", "hip_adduction_r", "hip_rotation_r",
                            "knee_angle_r", "ankle_angle_r")}
        record["variants"][name] = {"overrides": VARIANTS[name], "summary": summarize(per_frame), "per_frame": per_frame,
                                    "coordinates_deg": coords,
                                    "status": sorted({f["status"] for f in receipt["frames"]}), "rom_frames_outside": outside}
        s = record["variants"][name]["summary"]["direction_deg"]
        print(name, {k: round(s[k]["p95"], 2) for k in ("right_hip_knee", "right_knee_ankle", "right_ankle_foot",
                                                       "left_ankle_foot", "pelvis_line", "trunk")}, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
