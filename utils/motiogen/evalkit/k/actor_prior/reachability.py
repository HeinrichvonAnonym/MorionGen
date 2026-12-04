"""Contract-range witnesses: input geometry that no pose of the fixed actor model can reproduce.

A hinge angle 180 - angle(a - b, c - b) of three joint centres depends on one
model coordinate only (checked numerically, not assumed).  Sweeping that
coordinate over its contract range gives the exact reachable interval, so a
frame whose input angle lies ``e`` outside it has a fitted error of at least
``e`` on that angle, whatever the solver does:

* knee (hip, knee, ankle): the scored ``joint_angles_deg/<side>_knee`` itself,
  so a p95 excess above the target proves the metric cannot pass;
* foot (knee, ankle, foot): only bounds foot-axis plus shank direction error per
  frame (spherical triangle inequality); reported as evidence, never a class.

A hinge whose angle also moves with other free coordinates (the foot once the
subtalar is free) has no exact interval: it is reported as such and not witnessed.
"""
from __future__ import annotations

import numpy as np

HINGES = {f"{side}_{name}": (tuple(f"{side}_{p}" for p in points), f"{coordinate}_{s}")
          for side, s in (("left", "l"), ("right", "r"))
          for name, points, coordinate in (("knee", ("hip", "knee", "ankle"), "knee_angle"),
                                           ("foot", ("knee", "ankle", "foot"), "ankle_angle"))}
SAMPLES = 1441
INVARIANCE_DEG = 1e-6


def flex(a, b, c):
    u, v = np.asarray(a) - b, np.asarray(c) - b
    return 180 - np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=-1), np.sum(u * v, axis=-1)))


def reachable(model_path, seed=0):
    """Per hinge: [min, max] over the coordinate range, with the sampling tolerance and invariance check."""
    import opensim as osim
    import biomech
    from ..constraints import couplers, synchronize
    osim.Logger.setLevelString("error")
    model = osim.Model(str(model_path)); state = model.initSystem(); bindings = couplers(model, state)
    cs = model.getCoordinateSet()
    joint = {source: j for j, _, source in biomech.MARKERS.values()}
    free = [cs.get(i) for i in range(cs.getSize()) if not cs.get(i).getDefaultLocked() and not cs.get(i).isDependent(state)]
    rng = np.random.default_rng(seed)
    out = {}
    for hinge, (points, name) in HINGES.items():
        if not cs.contains(name) or not all(model.getJointSet().contains(joint[p]) for p in points):
            continue
        coordinate = cs.get(name)
        def angle(value, others=None):
            for c in free:
                c.setValue(state, c.getDefaultValue() if others is None else others[c.getName()], False)
            coordinate.setValue(state, value, False); synchronize(state, bindings); model.realizePosition(state)
            return float(flex(*(biomech._child_origin(model, state, joint[p]) for p in points)))
        values = np.linspace(coordinate.getRangeMin(), coordinate.getRangeMax(), SAMPLES)
        curve = np.array([angle(v) for v in values])
        drift = 0.
        for _ in range(3):
            others = {c.getName(): rng.uniform(c.getRangeMin(), c.getRangeMax()) for c in free}
            probe = values[rng.integers(len(values))]
            drift = max(drift, abs(angle(probe, others) - angle(probe)))
        if drift > INVARIANCE_DEG:
            out[hinge] = {"coordinate": name, "not_single_coordinate": True, "invariance_drift_deg": drift}
            continue
        out[hinge] = {"coordinate": name, "range_deg": np.degrees([coordinate.getRangeMin(), coordinate.getRangeMax()]).tolist(),
                      "interval_deg": [float(curve.min()), float(curve.max())],
                      "sampling_tolerance_deg": float(np.abs(np.diff(curve)).max()), "invariance_drift_deg": drift}
    return out


def witnesses(model_path, positions, names):
    """Per hinge: p95 / max of the per-frame distance of input angles outside the reachable interval."""
    index = {n: i for i, n in enumerate(names)}
    out = {}
    for hinge, bound in reachable(model_path).items():
        points, _ = HINGES[hinge]
        if bound.get("not_single_coordinate"):
            out[hinge] = bound
            continue
        if not all(p in index for p in points):
            continue
        observed = flex(*(np.asarray(positions)[:, index[p]] for p in points))
        low, high = bound["interval_deg"]; tol = bound["sampling_tolerance_deg"]
        excess = np.maximum.reduce([low - tol - observed, observed - high - tol, np.zeros_like(observed)])
        excess = excess[np.isfinite(excess)]
        out[hinge] = {**bound, "frames": int(len(excess)), "frames_outside": int(np.sum(excess > 0)),
                      "excess_p95_deg": float(np.percentile(excess, 95)) if len(excess) else None,
                      "excess_max_deg": float(excess.max()) if len(excess) else None}
    return out


def input_witnesses(model_path, run, method, contract_path=None):
    """Hinge witnesses; for a contract with a ``rom`` block also the ball-set input witnesses
    (``rom.constraint.RomConstraint.input_witness``) and ``gold_contract``."""
    from ..motion import load
    motion = load(run, method)
    out = witnesses(model_path, motion.positions, list(motion.names))
    if contract_path is not None:
        from .contract import load as load_contract
        contract = load_contract(contract_path)
        out["gold_contract"] = bool(contract.get("rom"))
        if contract.get("rom"):
            from ...rom.constraint import RomConstraint
            out["rom_sets"] = RomConstraint(contract["rom"]).input_witness(model_path, contract, motion.positions, list(motion.names))
    return out
