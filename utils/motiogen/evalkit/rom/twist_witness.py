"""Leg twist witness: reference frames that no in-contract pose of the actor model reproduces within e.

Per leg the scored directions thigh t = knee - hip, shank s = ankle - knee and foot f = foot - ankle are,
in the tibia frame, u(k), s0 and g(a, q) (knee k, ankle a, subtalar q; s0 fixed, checked).  Their pairwise
angles and the signed twist of the spherical triangle (t, s, f) at s do not depend on the tibia
orientation, so dropping every hip / pelvis constraint only enlarges the feasible set.  With all three
fitted directions within e of the reference:

* every pairwise angle is within 2e;
* returning s onto itself moves t and f by at most 2e each, so the twist changes by at most
  asin(sin 2e / sin|ts|) + asin(sin 2e / sin|sf|) (reference angles; no bound when 2e >= either angle).

A frame is infeasible when no point of the contract grid (``STEP_DEG``) meets these conditions, each
widened by the sum over the three axes of the largest neighbouring change of that descriptor (assumes
each descriptor is monotone within one grid step).  An infeasible frame has some direction error > e.
If more than ``UNION_FRACTION`` of the frames are infeasible, at least one of the three p95 values is
above e (each p95 <= e allows at most 5 % of frames above e per metric).
"""
from __future__ import annotations

import numpy as np

STEP_DEG = 0.5
UNION_FRACTION = 0.15
SIDES = (("left", "l"), ("right", "r"))


def angle(u, v):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=-1), np.sum(u * v, axis=-1)))


def twist(t, s, f):
    n1, n2 = np.cross(t, s), np.cross(s, f)
    unit = s / np.linalg.norm(s, axis=-1, keepdims=True)
    return np.degrees(np.arctan2(np.sum(np.cross(n1, n2) * unit, -1), np.sum(n1 * n2, -1)))


def wrap(x):
    return (np.asarray(x) + 180.0) % 360.0 - 180.0


def steps(grid):
    """Per grid point: sum over the three axes of the larger neighbouring change of a (K, A, Q) descriptor."""
    out = np.zeros_like(grid)
    for axis in range(3):
        d = np.abs(wrap(np.diff(grid, axis=axis)))
        before, after = [(0, 0)] * 3, [(0, 0)] * 3
        before[axis], after[axis] = (1, 0), (0, 1)
        out += np.maximum(np.pad(d, before), np.pad(d, after))
    return out


def descriptors(u, s0, g, drift_deg=0.0):
    """Grid descriptors and tolerances from u (K, 3), s0 (3,), g (A, Q, 3)."""
    K, A, Q = len(u), g.shape[0], g.shape[1]
    alpha = np.broadcast_to(angle(u, s0[None])[:, None, None], (K, A, Q))
    beta = np.broadcast_to(angle(s0[None, None], g)[None], (K, A, Q))
    gamma = angle(u[:, None, None], g[None])
    tw = twist(u[:, None, None], s0[None, None, None], g[None])
    tol = {n: steps(x) + drift_deg for n, x in (("a", alpha), ("b", beta), ("g", gamma), ("t", tw))}
    return {"alpha_k": alpha[:, 0, 0].copy(), "tol_a_k": tol["a"].max(axis=(1, 2)), "beta": beta, "gamma": gamma,
            "twist": tw, "tol": tol}


def infeasible(desc, t, s, f, e):
    """Per frame: True when no grid point meets the angle and twist conditions at error e."""
    ra, rb, rg, rt = angle(t, s), angle(s, f), angle(t, f), twist(t, s, f)
    out = []
    for a_, b_, g_, t_ in zip(ra, rb, rg, rt):
        rows = np.flatnonzero(np.abs(desc["alpha_k"] - a_) <= 2 * e + desc["tol_a_k"])
        ok = ((np.abs(desc["beta"][rows] - b_) <= 2 * e + desc["tol"]["b"][rows])
              & (np.abs(desc["gamma"][rows] - g_) <= 2 * e + desc["tol"]["g"][rows]))
        if 2 * e < min(a_, 180 - a_) and 2 * e < min(b_, 180 - b_):
            bound = np.degrees(np.arcsin(np.sin(np.radians(2 * e)) / np.sin(np.radians(a_)))
                               + np.arcsin(np.sin(np.radians(2 * e)) / np.sin(np.radians(b_))))
            ok &= np.abs(wrap(desc["twist"][rows] - t_)) <= bound + desc["tol"]["t"][rows]
        out.append(not ok.any())
    return np.array(out, dtype=bool)


def leg_tables(model_path, side):
    """u(k), s0, g(a, q) in the tibia frame over the model's coordinate ranges, and the shank drift."""
    import opensim as osim
    import biomech
    from ..k.constraints import couplers, synchronize
    osim.Logger.setLevelString("error")
    model = osim.Model(str(model_path)); state = model.initSystem(); bindings = couplers(model, state)
    cs = model.getCoordinateSet()
    tibia = model.getBodySet().get(f"tibia_{side}")
    joints = {p: biomech.MARKERS[f"{p}_{side}"][0] for p in ("hip", "knee", "ankle")}
    joints["foot"] = biomech.MARKERS[f"toe_{side}"][0]
    names = {"k": f"knee_angle_{side}", "a": f"ankle_angle_{side}", "q": f"subtalar_angle_{side}"}
    for n in names.values():
        if cs.get(n).getDefaultLocked():
            raise ValueError(f"Twist witness needs a free {n}")

    def local(values):
        for n, v in values.items():
            cs.get(names[n]).setValue(state, np.radians(v), False)
        synchronize(state, bindings); model.realizePosition(state)
        r = tibia.getTransformInGround(state).R()
        rot = np.array([[r.get(i, j) for j in range(3)] for i in range(3)])
        p = {n: biomech._child_origin(model, state, j) for n, j in joints.items()}
        return rot.T @ (p["knee"] - p["hip"]), rot.T @ (p["ankle"] - p["knee"]), rot.T @ (p["foot"] - p["ankle"])

    ranges = {n: np.degrees([cs.get(c).getRangeMin(), cs.get(c).getRangeMax()]) for n, c in names.items()}
    grid = {n: np.arange(lo, hi + 1e-9, STEP_DEG) for n, (lo, hi) in ranges.items()}
    knee = [local({"k": k, "a": 0.0, "q": 0.0}) for k in grid["k"]]
    u = np.array([x[0] for x in knee]); shanks = np.array([x[1] for x in knee])
    g = np.array([[local({"k": 0.0, "a": a, "q": q})[2] for q in grid["q"]] for a in grid["a"]])
    return {"u": u, "s0": shanks[0], "g": g, "drift_deg": float(angle(shanks, shanks[:1]).max()),
            "range_deg": {n: r.tolist() for n, r in ranges.items()}}


def witness(model_path, positions, names, e=5.0):
    """Per leg: infeasible frame count and fraction at error e, and whether it proves a p95 above e."""
    index = {n: i for i, n in enumerate(names)}
    positions = np.asarray(positions)
    out = {}
    for side, s in SIDES:
        points = [f"{side}_{p}" for p in ("hip", "knee", "ankle", "foot")]
        if not all(p in index for p in points):
            raise ValueError(f"Twist witness needs {points}")
        hip, knee, ankle, foot = (positions[:, index[p]] for p in points)
        valid = np.isfinite(np.concatenate([hip, knee, ankle, foot], axis=1)).all(axis=1)
        tables = leg_tables(model_path, s)
        desc = descriptors(tables["u"], tables["s0"], tables["g"], tables["drift_deg"])
        bad = infeasible(desc, (knee - hip)[valid], (ankle - knee)[valid], (foot - ankle)[valid], e)
        fraction = float(bad.mean()) if len(bad) else None
        out[side] = {"e_deg": e, "frames": int(len(bad)), "frames_infeasible": int(bad.sum()), "fraction": fraction,
                     "union_fraction": UNION_FRACTION, "proves_p95_above_e": bool(fraction is not None and fraction > UNION_FRACTION),
                     "infeasible_frames": np.flatnonzero(valid)[bad].tolist(), "grid_step_deg": STEP_DEG,
                     "shank_drift_deg": tables["drift_deg"], "range_deg": tables["range_deg"]}
    return out
