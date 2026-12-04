"""Forward-kinematics sampling of reference OpenSim models into anatomical features.

A rig spec (``config/evalkit_rom_v1/gold.json``) names, per model and side, the proximal frame
bodies, the joints whose centres define segments, and the driver coordinates of each feature.
Coordinate couplers are applied with ``k.constraints``; models with other enforced constraints are
assembled per sample (slower, recorded in the result) unless the spec lists them in
``ignore_constraints`` (allowed only for constraints off the proximal-frame-to-distal chain).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .geometry import ball_features, mirror


def kinematic_copy(model_path, folder):
    """Copy of the model without its ForceSet (muscles are irrelevant to kinematics and some legacy
    names no longer load); returns the copy path."""
    import re
    from pathlib import Path
    text = Path(model_path).read_text(errors="ignore")
    stripped, n = re.subn(r"<ForceSet\b[^>]*>.*?</ForceSet>", "<ForceSet><objects /></ForceSet>", text, count=1, flags=re.S)
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    target = folder / Path(model_path).name
    target.write_text(stripped if n else text)
    return target


BALL = {"shoulder": ("thorax", "shoulder", "elbow", "wrist", "elbow_coordinate"),
        "hip": ("pelvis", "hip", "knee", "ankle", "knee_coordinate")}
HINGE = {"elbow": ("shoulder", "elbow", "wrist"), "knee": ("hip", "knee", "ankle")}
# Axis (proximal body frame, x anterior, y up, z lateral after mirroring) whose positive rotation is the
# anatomical positive direction: ankle dorsiflexion, subtalar inversion, mtp extension.
ANATOMICAL_AXIS = {"ankle": 2, "subtalar": 0, "mtp": 2}


class Rig:
    def __init__(self, model_path, spec):
        import opensim as osim
        from ..k.constraints import couplers
        osim.Logger.setLevelString("error")
        self.model = osim.Model(str(model_path))
        self.state = self.model.initSystem()
        self.spec = spec
        self.hinge_sign = {}
        self.coords = self.model.getCoordinateSet()
        constraints = self.model.getConstraintSet()
        for name in spec.get("ignore_constraints", []):
            constraints.get(name).setIsEnforced(self.state, False)
        for name in spec.get("unlock", []):
            self.coords.get(name).setLocked(self.state, False)
        try:
            self.bindings, self.assemble = couplers(self.model, self.state), False
        except ValueError:
            self.bindings, self.assemble = [], True
        self.free = [self.coords.get(i) for i in range(self.coords.getSize())
                     if not self.coords.get(i).isDependent(self.state)]

    def neutral(self):
        for c in self.free:
            c.setValue(self.state, c.getDefaultValue(), False)

    def set(self, values):
        for name, value in values.items():
            self.coords.get(name).setValue(self.state, value, False)
        self.realize()

    def realize(self):
        if self.assemble:
            self.model.assemble(self.state)
        else:
            from ..k.constraints import synchronize
            synchronize(self.state, self.bindings)
        self.model.realizePosition(self.state)

    def centre(self, joint):
        frame = self.model.getJointSet().get(joint).getChildFrame()
        p = frame.getPositionInGround(self.state)
        return np.array([p.get(k) for k in range(3)])

    def rotation(self, body):
        r = self.model.getBodySet().get(body).getTransformInGround(self.state).R()
        return np.array([[r.get(i, j) for j in range(3)] for i in range(3)])

    def ball(self, feature, side):
        s = self.spec["sides"][side]
        frame, a, b, c, _ = BALL[feature]
        R = self.rotation(s[frame])
        pa, pb, pc = (self.centre(s[k]) for k in (a, b, c))
        seg, dist = mirror(R.T @ (pb - pa), side), mirror(R.T @ (pc - pb), side)
        return seg, dist

    def hinge(self, feature, side):
        """Signed flexion in the sagittal (x-y) plane of the proximal body; the sign is fixed per model so
        that the declared flexed coordinate value is positive (set by ``calibrate_hinge``)."""
        s = self.spec["sides"][side]
        a, b, c = (self.centre(s[k]) for k in HINGE[feature])
        joint = self.model.getJointSet().get(s[HINGE[feature][1]])
        R = self.rotation(joint.getParentFrame().findBaseFrame().getName())
        t, d = R.T @ (b - a), R.T @ (c - b)
        angle = np.degrees(np.arctan2(t[0] * d[1] - t[1] * d[0], t[0] * d[0] + t[1] * d[1]))
        return float(self.hinge_sign.get((feature, side), 1.) * angle)

    def calibrate_hinge(self, feature, side):
        s = self.spec["sides"][side]
        c = self.coords.get(s[BALL["shoulder" if feature == "elbow" else "hip"][4]])
        self.hinge_sign[(feature, side)] = 1.
        self.neutral(); c.setValue(self.state, np.radians(s["flexed_deg"]["shoulder" if feature == "elbow" else "hip"]), False)
        self.realize()
        self.hinge_sign[(feature, side)] = 1. if self.hinge(feature, side) > 0 else -1.
        return self.hinge_sign[(feature, side)]

    def coordinate_effect(self, coordinate, side, delta_deg=20.):
        """Rotation vector (deg, proximal body frame, left side mirrored) of the child body when the
        coordinate moves by +delta from neutral; used to read sign conventions, not as a limit."""
        joint = self.coords.get(coordinate).getJoint()
        parent, child = joint.getParentFrame().findBaseFrame().getName(), joint.getChildFrame().findBaseFrame().getName()
        from scipy.spatial.transform import Rotation
        c, out = self.coords.get(coordinate), []
        locked = c.getLocked(self.state)
        c.setLocked(self.state, False)
        for value in (0., np.radians(delta_deg)):
            self.neutral(); c.setValue(self.state, value, False); self.realize()
            out.append(self.rotation(parent).T @ self.rotation(child))
        c.setLocked(self.state, locked)
        v = np.degrees(Rotation.from_matrix(out[1] @ out[0].T).as_rotvec())
        return [float(x) for x in mirror(v, side) * (-1 if side == "l" else 1)]

    def anatomical_sign(self, feature, coordinate, side):
        return 1 if self.coordinate_effect(coordinate, side)[ANATOMICAL_AXIS[feature]] > 0 else -1

    def range(self, c):
        override = self.spec.get("range_overrides_deg", {}).get(c.getName())
        return tuple(np.radians(override)) if override else (c.getRangeMin(), c.getRangeMax())


def coordinate_range(c, rig=None):
    return rig.range(c) if rig is not None else (c.getRangeMin(), c.getRangeMax())


def read_storage(path):
    """Column dict of an OpenSim .mot/.sto file; angles converted to radians when inDegrees=yes."""
    lines = Path(path).read_text().splitlines()
    end = next(i for i, line in enumerate(lines) if line.strip().lower() == "endheader")
    degrees = any(line.replace(" ", "").lower() == "indegrees=yes" for line in lines[:end])
    names = lines[end + 1].split()
    data = np.loadtxt(lines[end + 2:], ndmin=2)
    return {n: (np.radians(data[:, i]) if degrees and n != "time" else data[:, i]) for i, n in enumerate(names)}


def motion_drivers(spec, feature, model_path):
    """Frames (n, k) of coordinates sampled jointly from recorded motion, or None.  ``files`` are globs
    relative to the original model file's folder."""
    entry = spec.get("motion_drivers", {}).get(feature)
    if not entry:
        return None
    paths = sorted(p for pattern in entry["files"] for p in Path(model_path).parent.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no motion files for {entry['files']}")
    columns = [read_storage(p) for p in paths]
    frames = np.concatenate([np.stack([c[n] for n in entry["coordinates"]], axis=1) for c in columns])
    return {"coordinates": list(entry["coordinates"]), "frames": frames, "files": [str(p) for p in paths]}


def sample_ball(rig, feature, side, n, seed=0, motion=None):
    """Uniform samples over the feature's driver coordinates (each within its own range, locked ones held);
    coordinates in ``motion`` (from ``motion_drivers``) are instead drawn jointly from a random recorded
    frame.  The distal hinge is held at its declared flexed value so twist is defined."""
    s = rig.spec["sides"][side]
    drivers = [rig.coords.get(name) for name in s["drivers"][feature]]
    hinge_name, hinge_value = s[BALL[feature][4]], np.radians(s["flexed_deg"][feature])
    rng = np.random.default_rng(seed)
    rig.neutral()
    rig.coords.get(hinge_name).setValue(rig.state, hinge_value, False)
    segs, dists = np.empty((n, 3)), np.empty((n, 3))
    locked = [c.getName() for c in drivers if c.getDefaultLocked()]
    recorded = [rig.coords.get(name) for name in motion["coordinates"]] if motion else []
    for i in range(n):
        for c in drivers:
            if not c.getDefaultLocked():
                c.setValue(rig.state, rng.uniform(*coordinate_range(c, rig)), False)
        if recorded:
            for c, v in zip(recorded, motion["frames"][rng.integers(len(motion["frames"]))]):
                c.setValue(rig.state, float(v), False)
        rig.realize()
        segs[i], dists[i] = rig.ball(feature, side)
    theta, phi, psi = ball_features(segs, dists, feature)
    return {"theta": theta, "phi": phi, "psi": psi, "locked_drivers": locked, "assembled": rig.assemble}


def sweep_hinge(rig, feature, side, n=721):
    """Anatomical flexion over the hinge coordinate's own range, other coordinates neutral."""
    s = rig.spec["sides"][side]
    c = rig.coords.get(s[BALL["shoulder" if feature == "elbow" else "hip"][4]])
    sign = rig.calibrate_hinge(feature, side)
    rig.neutral()
    values = np.linspace(*coordinate_range(c, rig), n)
    curve = []
    for v in values:
        c.setValue(rig.state, v, False); rig.realize()
        curve.append(rig.hinge(feature, side))
    return {"coordinate": c.getName(), "coordinate_deg": np.degrees(values), "flexion_deg": np.array(curve),
            "locked": bool(c.getDefaultLocked()), "sign": sign}


def neutral_features(rig, side):
    s, out = rig.spec["sides"][side], {}
    for feature, keys in HINGE.items():
        if all(k in s for k in keys):
            rig.calibrate_hinge(feature, side)
    for feature, keys in BALL.items():
        if all(k in s for k in keys[:4]):
            rig.neutral(); rig.realize()
            theta, phi, _ = ball_features(*rig.ball(feature, side), feature)
            out[feature] = {"theta_deg": float(theta), "phi_deg": float(phi)}
            if keys[4] in s:
                rig.coords.get(s[keys[4]]).setValue(rig.state, np.radians(s["flexed_deg"][feature]), False); rig.realize()
                out[feature]["psi_flexed_deg"] = float(ball_features(*rig.ball(feature, side), feature)[2])
    rig.neutral(); rig.realize()
    for feature, keys in HINGE.items():
        if all(k in s for k in keys):
            out[feature] = {"flexion_deg": rig.hinge(feature, side)}
    return out
