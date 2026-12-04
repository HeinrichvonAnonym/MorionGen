"""Run-time use of a contract's ``rom`` block (K5 contract v2): solver distance, gate check, input witness.

* Solver: ``RomConstraint.distance`` is the trilinear interpolation of the target's signed distance
  grid (deg, positive inside) over a ball feature's three driver coordinates, with its gradient.  The
  solvers add ``weight * max(margin - distance, 0) / scale`` per frame and feature.  The grid distance
  only approximates the exact set boundary, so ``SDF_MARGIN_DEG`` keeps solutions inside it
  (calibrated by ``rom_gold_sweep.py calibrate``); the weight is a convention.
* Gate: ``RomConstraint.check`` evaluates the exact features of each frame by forward kinematics of the
  solve model (drivers from the frame, distal hinge at the set's flexed angle, everything else
  neutral, as in the mapping) and tests them with ``sets.inside``.
* Attribution: ``RomConstraint.input_witness`` asks whether the input joint centres demand a pose
  outside the set.  The proximal frames are not observable from joint centres alone: the shoulder
  (hip) line is rigid in the thorax (pelvis) frame, but the frame's tilt about that line relative to the
  trunk axis (pelvis midpoint to shoulder midpoint) depends on the lumbar coordinates.  The witness is
  the per-frame minimum of the set excess over every tilt the model reaches within its contract lumbar
  ranges, so it bounds the excess of any model pose that reproduces the input joint centres exactly.
"""
from __future__ import annotations

import hashlib
import itertools
from pathlib import Path

import numpy as np

from .geometry import ball_features, mirror, unit
from .gold import BALL
from .sets import BallSet, inside

# Calibrated with the 2.5 deg field on both targets and all 28 gold actor models (rom_gold_sweep.py
# calibrate, develop_logs/test_runs/20261123_rom/calibrate_actors): solutions pinned by the set sit at
# distance ~margin, so this is the smallest margin whose pooled precision in [margin, margin + 0.5) is
# >= 99.9% (99.95%); it keeps a median 87% (min 84%) of the in-box set volume.
SDF_MARGIN_DEG = 3.5
# Convention, not derived: a 5 deg excess costs ten 5 deg/5 cm target tolerances, so the set dominates
# every target residual of the K5 objectives.
SDF_WEIGHT = 10.
SDF_SCALE_DEG = 5.
# Sampling of the lumbar coordinates (per axis) and of the tilt interval; resolution conventions.
LUMBAR_SAMPLES = 7
TILT_STEP_DEG = 1.
LIMB = {"shoulder": ("shoulder", "elbow", "wrist"), "hip": ("hip", "knee", "ankle")}
LINE = {"shoulder": "shoulder", "hip": "hip"}
LUMBAR = ("lumbar_extension", "lumbar_bending", "lumbar_rotation")
# Scored metrics that a ball feature's witness speaks for (segments and points distal to the ball).
METRICS = {"shoulder": ("upper_arm", "forearm", "elbow", "wrist"), "hip": ("thigh", "shank", "knee", "ankle", "foot_axis", "foot")}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def implementation():
    """Digests of this package's sources, for cache identities of fits that use the constraint."""
    return {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}


class SetField:
    """Trilinear signed distance (deg) on a regular grid of three coordinates (deg), with gradient."""

    def __init__(self, sdf, axis_deg):
        self.sdf = np.asarray(sdf, float)
        self.axis = np.asarray(axis_deg, float)
        self.step = float(self.axis[1] - self.axis[0])
        if self.sdf.shape != (len(self.axis),) * 3 or not np.allclose(np.diff(self.axis), self.step):
            raise ValueError("signed distance grid must be a regular cube over its axis")

    def __call__(self, q_deg):
        q = np.atleast_2d(np.asarray(q_deg, float))
        u = np.clip((q - self.axis[0]) / self.step, 0., len(self.axis) - 1 - 1e-9)
        i = np.floor(u).astype(int)
        f = u - i
        value, gradient = np.zeros(len(q)), np.zeros((len(q), 3))
        for corner in itertools.product((0, 1), repeat=3):
            c = np.array(corner)
            w = np.where(c, f, 1 - f)
            v = self.sdf[i[:, 0] + c[0], i[:, 1] + c[1], i[:, 2] + c[2]]
            value += w.prod(1) * v
            for k in range(3):
                others = [j for j in range(3) if j != k]
                gradient[:, k] += w[:, others].prod(1) * (1. if c[k] else -1.) / self.step * v
        return value, gradient


class RomConstraint:
    def __init__(self, rom):
        if rom.get("schema") != "k5-rom-constraint-v1":
            raise ValueError("unknown rom constraint schema")
        path = Path(rom["npz"])
        if sha256(path) != rom["npz_sha256"]:
            raise ValueError(f"rom npz {path} differs from the contract digest")
        z = np.load(path)
        self.rom = rom
        self.spec = {"sides": rom["rig_spec"]}
        self.tolerance = float(rom["twist_tolerance_deg"])
        self.features = {name: e for name, e in rom["features"].items() if "sdf" in e}
        self.balls = {f: BallSet.from_arrays({k: z[f"{f}/set/{k}"] for k in ("reachable", "twist_start", "twist_width", "counts")})
                      for f in {e["feature"] for e in self.features.values()}}
        self.fields = {name: SetField(z[e["sdf"]], z[e["axis"]]) for name, e in self.features.items()}

    @classmethod
    def from_contract(cls, contract):
        return cls(contract["rom"]) if contract.get("rom") else None

    def distance(self, name, q_deg):
        return self.fields[name](q_deg)

    def residual_terms(self, lookup):
        """Per feature: (driver coordinate names, field); ``lookup`` maps names to solver columns."""
        return [(name, [lookup(d) for d in e["drivers"]], self.fields[name]) for name, e in self.features.items()]

    def feature_values(self, model_path, labels, coordinates_deg, only=None):
        from .gold import Rig
        rig = Rig(model_path, self.spec)
        index = {n: i for i, n in enumerate(labels)}
        q = np.asarray(coordinates_deg, float)
        out = {}
        for name, e in self.features.items():
            if only is not None and name not in only:
                continue
            s = self.spec["sides"][e["side"]]
            hinge = rig.coords.get(s[BALL[e["feature"]][4]])
            handles = [rig.coords.get(d) for d in e["drivers"]]
            segs, dists = [], []
            for row in q[:, [index[d] for d in e["drivers"]]]:
                rig.neutral()
                hinge.setValue(rig.state, np.radians(s["flexed_deg"][e["feature"]]), False)
                for h, v in zip(handles, row):
                    h.setValue(rig.state, np.radians(v), False)
                rig.realize()
                a, b = rig.ball(e["feature"], e["side"])
                segs.append(a); dists.append(b)
            out[name] = ball_features(np.array(segs), np.array(dists), e["feature"])
        return out

    def frames(self, model_path, labels, coordinates_deg):
        """Per feature, per frame: inside flag, swing excess, twist excess (0 where twist is undefined), twist defined."""
        out = {}
        for name, (theta, phi, psi) in self.feature_values(model_path, labels, coordinates_deg).items():
            ball = self.balls[self.features[name]["feature"]]
            swing, twist = ball.excess(theta, phi, psi)
            out[name] = {"inside": inside(ball, theta, phi, psi, self.tolerance), "swing_excess_deg": swing,
                         "twist_excess_deg": np.nan_to_num(twist, nan=0.), "twist_defined": ~np.isnan(psi)}
        return out

    def check(self, model_path, labels, coordinates_deg, first=10):
        features = {}
        for name, f in self.frames(model_path, labels, coordinates_deg).items():
            ok = f["inside"]
            features[name] = {"frames": int(len(ok)), "frames_outside": int((~ok).sum()),
                              "swing_excess_max_deg": float(f["swing_excess_deg"].max()) if len(ok) else 0.,
                              "twist_excess_max_deg": float(f["twist_excess_deg"].max()) if len(ok) else 0.,
                              "twist_undefined_frames": int((~f["twist_defined"]).sum()),
                              "first_outside_frames": np.flatnonzero(~ok)[:first].tolist()}
        return {"satisfied": all(f["frames_outside"] == 0 for f in features.values()), "features": features,
                "twist_tolerance_deg": self.tolerance,
                "swing_tolerance_deg": float(next(iter(self.balls.values())).swing_tolerance_deg),
                "scope": "Exact coordinate-free features by FK of the solve model; distal hinge at the set's flexed angle"}

    def tilt_intervals(self, model_path, contract):
        """Per (feature, side): reachable tilt (deg) of the proximal body frame about the shoulder/hip
        line relative to the trunk axis over the contract lumbar ranges, and the worst misalignment
        (deg) between that line and the body z axis."""
        from .gold import Rig
        rig = Rig(model_path, self.spec)
        grids = [np.radians(np.linspace(*contract["coordinates"][c]["range_deg"], LUMBAR_SAMPLES)) for c in LUMBAR]
        handles = [rig.coords.get(c) for c in LUMBAR]
        s = self.spec["sides"]
        out = {}
        for values in itertools.product(*grids):
            rig.neutral()
            for h, v in zip(handles, values):
                h.setValue(rig.state, v, False)
            rig.realize()
            centre = {k: {side: rig.centre(s[side][k]) for side in ("r", "l")} for k in ("shoulder", "hip")}
            trunk = (centre["shoulder"]["r"] + centre["shoulder"]["l"] - centre["hip"]["r"] - centre["hip"]["l"]) / 2
            for name, e in self.features.items():
                f = e["feature"]
                frame = line_frame(trunk, centre[LINE[f]]["r"] - centre[LINE[f]]["l"])
                M = rig.rotation(s[e["side"]][BALL[f][0]]).T @ frame.T
                tilt = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
                off = float(np.degrees(np.arccos(np.clip(M[2, 2], -1., 1.))))
                lo, hi, worst = out.get(name, (tilt, tilt, off))
                out[name] = (min(lo, tilt), max(hi, tilt), max(worst, off))
        return {name: {"tilt_deg": [lo, hi], "line_misalignment_deg": worst} for name, (lo, hi, worst) in out.items()}

    def input_witness(self, model_path, contract, positions, names):
        """Per ball feature: p95/max of the per-frame minimum set excess over the reachable tilts."""
        out = {}
        for name, (best, record) in self.witness_frames(model_path, contract, positions, names).items():
            best = best[np.isfinite(best)]
            out[name] = {**record, "frames": int(len(best)), "frames_outside": int((best > 0).sum()),
                         "excess_p95_deg": float(np.percentile(best, 95)) if len(best) else None,
                         "excess_max_deg": float(best.max()) if len(best) else None}
        return out

    def witness_frames(self, model_path, contract, positions, names):
        """Per ball feature: per-frame witness excess (deg; NaN where an input point is missing)."""
        index = {n: i for i, n in enumerate(names)}
        P = np.asarray(positions, float)
        need = [f"{side}_{p}" for side in ("left", "right") for p in ("hip", "shoulder", "elbow", "wrist", "knee", "ankle")]
        if not all(n in index for n in need):
            return {}
        get = lambda n: P[:, index[n]]
        trunk = (get("left_shoulder") + get("right_shoulder") - get("left_hip") - get("right_hip")) / 2
        tilts, out = self.tilt_intervals(model_path, contract), {}
        for name, e in self.features.items():
            f, side = e["feature"], "right" if e["side"] == "r" else "left"
            frame = line_frame(trunk, get(f"right_{LINE[f]}") - get(f"left_{LINE[f]}"))
            a, b, c = (get(f"{side}_{p}") for p in LIMB[f])
            seg, dist = np.einsum("nij,nj->ni", frame, b - a), np.einsum("nij,nj->ni", frame, c - b)
            lo, hi = tilts[name]["tilt_deg"]
            best = np.full(len(P), np.inf)
            for tilt in np.arange(lo, hi + TILT_STEP_DEG, TILT_STEP_DEG):
                R = rotation_z(min(tilt, hi))
                theta, phi, psi = ball_features(mirror(seg @ R.T, e["side"]), mirror(dist @ R.T, e["side"]), f)
                swing, twist = self.balls[f].excess(theta, phi, psi)
                excess = np.maximum(swing, np.maximum(np.nan_to_num(twist, nan=0.) - self.tolerance, 0.))
                best = np.minimum(best, excess)
            slack = tilts[name]["line_misalignment_deg"] + TILT_STEP_DEG / 2
            valid = np.isfinite(seg).all(-1) & np.isfinite(dist).all(-1)
            best = np.where(valid, np.maximum(best - slack, 0.), np.nan)
            out[name] = (best, {"feature": f, "side": e["side"], "tilt_deg": [lo, hi], "slack_deg": slack,
                                "metrics": [f"{side}_{m}" for m in METRICS[f]]})
        return out


def line_frame(up, right):
    """Rows (x anterior, y superior, z right) with z exactly along ``right`` and y the part of ``up``
    orthogonal to it; broadcasts over leading axes."""
    z = unit(right)
    y = unit(up - np.sum(up * z, axis=-1, keepdims=True) * z)
    return np.stack([np.cross(y, z), y, z], axis=-2)


def rotation_z(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
