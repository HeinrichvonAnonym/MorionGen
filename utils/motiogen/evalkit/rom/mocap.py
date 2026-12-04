"""ROM features of reference motion capture (secondary check of the gold sets, K5 S3).

BVH references carry joint centres only, so proximal frames are built from points:
  thorax  up = Neck - Hips (pelvis to neck), right = RightShoulder - LeftShoulder (sternal clavicle roots)
  pelvis  up = Spine - Hips, right = RightUpLeg - LeftUpLeg
and the alternative thorax frame (up = Neck - Spine3) is kept as a skeleton-definition sensitivity.
Hinges from points are unsigned (hyperextension reads as flexion); ankle, subtalar and mtp are not
defined from BVH points.  Han native motion is evaluated through its own OpenSim model with the gold
feature definitions, so every feature including the signed hinges and foot coordinates is available.
"""
from __future__ import annotations

import numpy as np

from .geometry import ball_features, frame_from_axes, hinge_flexion, mirror
from .gold import BALL, HINGE

BVH_SIDE = {"r": "Right", "l": "Left"}
BVH_BALL = {"shoulder": ("Arm", "ForeArm", "Hand"), "hip": ("UpLeg", "Leg", "Foot")}


def _point(P, names, name):
    return P[:, list(names).index(name)]


def bvh_frames(P, names):
    p = lambda n: _point(P, names, n)
    right_shoulder = p("RightShoulder") - p("LeftShoulder")
    return {"thorax": frame_from_axes(p("Neck") - p("Hips"), right_shoulder),
            "thorax_alt": frame_from_axes(p("Neck") - p("Spine3"), right_shoulder),
            "pelvis": frame_from_axes(p("Spine") - p("Hips"), p("RightUpLeg") - p("LeftUpLeg"))}


def bvh_features(P, names):
    """Per side: shoulder / hip (theta, phi, psi) in the point frames, shoulder also in the alternative
    thorax frame, unsigned elbow and knee flexion; all (T,) arrays in degrees."""
    P = np.asarray(P, float)
    frames = bvh_frames(P, names)
    out = {}
    for side, prefix in BVH_SIDE.items():
        p = lambda n: _point(P, names, prefix + n)
        entry = {}
        for feature, (a, b, c) in BVH_BALL.items():
            for key in (("thorax", "thorax_alt") if feature == "shoulder" else ("pelvis",)):
                F = frames[key]
                seg = mirror(np.einsum("tij,tj->ti", F, p(b) - p(a)), side)
                dist = mirror(np.einsum("tij,tj->ti", F, p(c) - p(b)), side)
                entry[feature if key != "thorax_alt" else "shoulder_alt"] = ball_features(seg, dist, feature)
        entry["elbow"] = hinge_flexion(p("Arm"), p("ForeArm"), p("Hand"))
        entry["knee"] = hinge_flexion(p("UpLeg"), p("Leg"), p("Foot"))
        out[side] = entry
    return out


def native_features(rig, coordinate_names, coordinates, coordinate_features, anatomical_sign):
    """Per side features of native coordinates (T, n; rad or m) through the rig's model."""
    names = [str(n) for n in coordinate_names]
    T = len(coordinates)
    out = {side: {f: np.full((T, 3), np.nan) for f in BALL if f in rig.spec["sides"][side]["drivers"]}
           for side in rig.spec["sides"]}
    for side in out:
        out[side].update({f: np.full(T, np.nan) for f in HINGE})
        out[side].update({f: np.full(T, np.nan) for f in coordinate_features})
        for feature in HINGE:
            rig.calibrate_hinge(feature, side)
    coords = [rig.coords.get(n) for n in names]
    for t in range(T):
        rig.neutral()
        for c, v in zip(coords, coordinates[t]):
            c.setValue(rig.state, float(v), False)
        rig.realize()
        for side, entry in out.items():
            for feature in BALL:
                if feature in entry:
                    entry[feature][t] = ball_features(*rig.ball(feature, side), feature)
            for feature in HINGE:
                entry[feature][t] = rig.hinge(feature, side)
    index = {n: i for i, n in enumerate(names)}
    for side, entry in out.items():
        for feature, base in coordinate_features.items():
            entry[feature] = anatomical_sign[feature] * np.degrees(coordinates[:, index[f"{base}_{side}"]])
        for feature in BALL:
            if feature in entry:
                entry[feature] = tuple(entry[feature].T)
    return out


def angular_speed(theta, phi, dt):
    """Direction speed (deg/s) of a ball feature's segment between consecutive frames, length T."""
    from .sets import direction
    d = direction(np.asarray(theta), np.asarray(phi))
    step = np.degrees(np.arccos(np.clip((d[1:] * d[:-1]).sum(-1), -1, 1))) / dt
    return np.concatenate([step[:1], step]) if len(step) else np.zeros(len(d))


def episodes(mask):
    """Contiguous True runs as (start, stop) frame indices, stop exclusive."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    edges = np.flatnonzero(np.diff(m.astype(int)))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))
