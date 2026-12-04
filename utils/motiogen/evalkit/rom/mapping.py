"""Map coordinate-free ROM sets onto one target model's coordinates.

Ball joints: the target's three driver coordinates are swept on a regular grid (``STEP_DEG`` over
+-``EXTENT_DEG``) and each grid pose is scored against the set by forward kinematics.  Euler aliases make
the in-set poses connected far beyond any one branch, so the box is chosen by a greedy shrink that keeps
``BOX_COVERAGE`` of the reachable (sphere cell, ``TWIST_BIN_DEG`` twist bin) keys; the box (grown by one
grid step) becomes the coordinate range written to the model, and the signed distance field of the
in-set poses inside the box (deg, positive inside) is the solver's smooth set constraint, optionally on a
finer grid (``fine_field``).  The exact feature-space check stays with the gate.  All constants are
conventions, not derived.

Hinges: the anatomical interval is inverted through a sweep of the hinge coordinate.  Coordinate
features (ankle, subtalar, mtp) map through the per-model anatomical sign only.
"""
from __future__ import annotations

import itertools

import numpy as np

from .geometry import ball_features
from .gold import BALL

STEP_DEG = 5.
EXTENT_DEG = 180.
TWIST_BIN_DEG = 10.
BOX_COVERAGE = .99


def grid_axes(step_deg=STEP_DEG, extent_deg=EXTENT_DEG):
    return np.arange(-extent_deg, extent_deg + step_deg / 2, step_deg)


def ball_features_on_grid(rig, feature, side, axes):
    """theta, phi, psi (deg) over the product grid of the side's driver coordinates, hinge held flexed."""
    s = rig.spec["sides"][side]
    drivers = [rig.coords.get(n) for n in s["drivers"][feature]]
    shape = tuple(len(a) for a in axes)
    segs, dists = np.empty(shape + (3,)), np.empty(shape + (3,))
    rig.neutral()
    rig.coords.get(s[BALL[feature][4]]).setValue(rig.state, np.radians(s["flexed_deg"][feature]), False)
    for index in itertools.product(*(range(n) for n in shape)):
        for c, a, i in zip(drivers, axes, index):
            c.setValue(rig.state, np.radians(a[i]), False)
        rig.realize()
        segs[index], dists[index] = rig.ball(feature, side)
    theta, phi, psi = ball_features(segs.reshape(-1, 3), dists.reshape(-1, 3), feature)
    return theta.reshape(shape), phi.reshape(shape), psi.reshape(shape)


def ball_excess_on_grid(ball, theta, phi, psi):
    swing, twist = ball.excess(theta.ravel(), phi.ravel(), psi.ravel())
    return swing.reshape(theta.shape), twist.reshape(theta.shape)


def component_box(inside, axes, neutral_deg, step_deg=STEP_DEG):
    """Connected in-set component holding the neutral pose (nearest in-set grid point if neutral is
    outside), its bounding box grown by one step, and the signed distance field (deg, + inside)."""
    from scipy import ndimage
    labels, count = ndimage.label(inside)
    index = tuple(int(np.argmin(np.abs(a - v))) for a, v in zip(axes, neutral_deg))
    neutral_inside = bool(inside[index])
    if not neutral_inside:
        points = np.argwhere(inside)
        if not len(points):
            raise ValueError("set has no in-set grid pose")
        index = tuple(points[np.argmin(((points - np.array(index)) ** 2).sum(1))])
    component = labels == labels[index]
    where = np.argwhere(component)
    lo, hi = where.min(0), where.max(0)
    box = [[float(max(a[l] - step_deg, a[0])), float(min(a[h] + step_deg, a[-1]))] for a, l, h in zip(axes, lo, hi)]
    touches = [bool(l == 0 or h == len(a) - 1) for a, l, h in zip(axes, lo, hi)]
    sdf = (ndimage.distance_transform_edt(component, sampling=step_deg)
           - ndimage.distance_transform_edt(~component, sampling=step_deg))
    return {"component": component, "box_deg": box, "touches_grid_boundary": touches, "neutral_inside": neutral_inside,
            "components": int(count), "component_fraction_of_inside": float(component.sum() / max(inside.sum(), 1)),
            "sdf_deg": sdf}


def pose_keys(ball, theta, phi, psi, twist_bin_deg=TWIST_BIN_DEG):
    """(sphere cell, twist bin) key per pose; twist bin -1 where psi is undefined."""
    from .sets import direction
    _, cell = ball._tree.query(direction(np.ravel(theta), np.ravel(phi)))
    psi = np.ravel(psi)
    bins = np.where(np.isfinite(psi), np.floor(np.mod(np.nan_to_num(psi), 360.) / twist_bin_deg), -1).astype(int)
    return (cell * 1000 + bins + 1).reshape(np.shape(theta))


def minimal_box(inside, keys, axes, neutral_deg, coverage=BOX_COVERAGE, step_deg=STEP_DEG):
    """Greedy face-by-face shrink of the full grid box while the in-set poses inside it still reach
    ``coverage`` of the (cell, twist bin) keys reached by all in-set grid poses; the box always keeps the
    neutral pose, and ties go to the face farthest from it.  This picks the Euler branch: aliased representations are dropped when they are not
    needed for coverage.  Returns grid-index bounds and the box grown by one step (deg)."""
    total = np.unique(keys[inside]).size
    lo, hi = [0, 0, 0], [len(a) - 1 for a in axes]
    centre = [int(np.argmin(np.abs(a - v))) for a, v in zip(axes, neutral_deg)]

    def reach(l, h):
        view = tuple(slice(a, b + 1) for a, b in zip(l, h))
        return np.unique(keys[view][inside[view]]).size / max(total, 1)

    while True:
        best = None
        for k in range(3):
            for end in (0, 1):
                l, h = list(lo), list(hi)
                if end == 0 and l[k] < centre[k]:
                    l[k] += 1
                elif end == 1 and h[k] > centre[k]:
                    h[k] -= 1
                else:
                    continue
                r = reach(l, h)
                score = (r, (centre[k] - lo[k]) if end == 0 else (hi[k] - centre[k]))
                if r >= coverage and (best is None or score > best[0]):
                    best = (score, l, h)
        if best is None:
            break
        _, lo, hi = best
    box = [[float(max(a[l] - step_deg, a[0])), float(min(a[h] + step_deg, a[-1]))] for a, l, h in zip(axes, lo, hi)]
    return lo, hi, box, float(reach(lo, hi))


def feature_vectors(theta, phi, psi, feature):
    """Segment direction and the unit distal direction perpendicular to it, inverse of ``ball_features``."""
    from .geometry import TWIST_REFERENCE, swing_matrix
    from .sets import direction
    d = direction(theta, phi)
    reference = np.einsum("...ij,j->...i", swing_matrix(d), TWIST_REFERENCE[feature])
    p = np.radians(psi)[..., None]
    return d, np.cos(p) * reference + np.sin(p) * np.cross(d, reference)


def fine_field(ball, theta, phi, psi, axes, box_deg, feature, twist_tolerance_deg, fine_step_deg):
    """Signed distance (deg, + inside) of set-and-box poses on a finer grid.  Features at the fine nodes
    come from trilinear interpolation of the coarse grid's segment and distal direction vectors (smooth
    functions of the coordinates), so no further forward kinematics is needed."""
    from scipy import ndimage
    from scipy.interpolate import RegularGridInterpolator
    from .sets import inside as in_set
    if np.isnan(psi).any():
        raise ValueError("fine field needs a defined twist at every coarse node (distal hinge flexed)")
    fine = np.arange(axes[0][0], axes[0][-1] + fine_step_deg / 2, fine_step_deg)
    mesh = np.stack(np.meshgrid(fine, fine, fine, indexing="ij"), axis=-1).reshape(-1, 3)
    vectors = []
    for v in feature_vectors(theta, phi, psi, feature):
        f = np.stack([RegularGridInterpolator(axes, v[..., k])(mesh) for k in range(3)], axis=-1)
        vectors.append(f / np.linalg.norm(f, axis=-1, keepdims=True))
    t, p, s = ball_features(vectors[0], vectors[1], feature)
    shape = (len(fine),) * 3
    allowed = in_set(ball, t, p, s, twist_tolerance_deg).reshape(shape)
    for k, (lo, hi) in enumerate(box_deg):
        view = [None, None, None]; view[k] = slice(None)
        allowed &= ((fine >= lo - 1e-9) & (fine <= hi + 1e-9))[tuple(view)]
    sdf = ndimage.distance_transform_edt(allowed, sampling=fine_step_deg) - ndimage.distance_transform_edt(~allowed, sampling=fine_step_deg)
    return sdf, fine


def map_ball(rig, feature, side, ball, twist_tolerance_deg, step_deg=STEP_DEG, extent_deg=EXTENT_DEG, coverage=BOX_COVERAGE,
             grid=None, twist_bin_deg=TWIST_BIN_DEG, sdf_step_deg=None):
    """``grid`` optionally supplies precomputed (theta, phi, psi) from ``ball_features_on_grid``;
    ``sdf_step_deg`` computes the solver's signed distance on a finer grid restricted to the grown box."""
    from scipy import ndimage
    s = rig.spec["sides"][side]
    axes = [grid_axes(step_deg, extent_deg)] * 3
    theta, phi, psi = grid if grid is not None else ball_features_on_grid(rig, feature, side, axes)
    from .sets import inside as in_set
    inside = in_set(ball, theta, phi, psi, twist_tolerance_deg)
    neutral = [np.degrees(rig.coords.get(n).getDefaultValue()) for n in s["drivers"][feature]]
    out = component_box(inside, axes, neutral, step_deg)
    out["component_box_deg"] = out.pop("box_deg")
    keys = pose_keys(ball, theta, phi, psi, twist_bin_deg)
    lo, hi, box, reached = minimal_box(inside, keys, axes, neutral, coverage, step_deg)
    in_box = np.zeros(inside.shape, bool)
    in_box[tuple(slice(a, b + 1) for a, b in zip(lo, hi))] = True
    allowed = inside & in_box
    out.update({"allowed": allowed, "box_deg": box, "box_key_coverage": reached, "box_coverage_target": coverage,
                "touches_grid_boundary": [bool(l == 0 or h == len(a) - 1) for a, l, h in zip(axes, lo, hi)],
                "sdf_deg": ndimage.distance_transform_edt(allowed, sampling=step_deg)
                - ndimage.distance_transform_edt(~allowed, sampling=step_deg)})
    out["sdf_axis_deg"] = axes[0]
    if sdf_step_deg:
        out["sdf_deg"], out["sdf_axis_deg"] = fine_field(ball, theta, phi, psi, axes, box, feature, twist_tolerance_deg, sdf_step_deg)
    current = [list(np.degrees(rig.range(rig.coords.get(n)))) for n in s["drivers"][feature]]
    out.update({"drivers": list(s["drivers"][feature]), "axes_deg": axes, "inside": inside, "sdf_step_deg": sdf_step_deg or step_deg,
                "current_range_deg": current, "twist_tolerance_deg": twist_tolerance_deg,
                "step_deg": step_deg, "extent_deg": extent_deg})
    return out


def map_hinge(rig, feature, side, interval_deg, sweep_deg=(-60., 180.), n=961):
    """Coordinate range whose swept anatomical flexion covers the interval; requires monotonicity."""
    s = rig.spec["sides"][side]
    c = rig.coords.get(s[BALL["shoulder" if feature == "elbow" else "hip"][4]])
    rig.calibrate_hinge(feature, side)
    values = np.linspace(*sweep_deg, n)
    curve = []
    for v in values:
        rig.neutral(); c.setValue(rig.state, np.radians(v), False); rig.realize()
        curve.append(rig.hinge(feature, side))
    curve = np.array(curve)
    start = int(np.argmin(np.abs(values - np.degrees(c.getDefaultValue()))))
    direction = np.sign(curve[min(start + 1, n - 1)] - curve[max(start - 1, 0)])
    step = direction * np.diff(curve)
    hi_end = start + int(np.argmax(np.append(step[start:] <= 0, True)))
    lo_end = start - int(np.argmax(np.append(step[:start][::-1] <= 0, True)))
    run_v, run_c = values[lo_end:hi_end + 1], curve[lo_end:hi_end + 1]
    order = np.argsort(run_c)
    lo, hi = np.interp(interval_deg, run_c[order], run_v[order], left=np.nan, right=np.nan)
    return {"coordinate": c.getName(), "interval_deg": list(interval_deg), "range_deg": sorted([float(lo), float(hi)]),
            "monotonic_run_deg": [float(run_v[0]), float(run_v[-1])], "sweep_deg": list(sweep_deg),
            "covered": bool(np.isfinite(lo) and np.isfinite(hi)), "current_range_deg": list(np.degrees(rig.range(c)))}


def map_coordinate(sign, interval_deg):
    return sorted([float(sign * interval_deg[0]), float(sign * interval_deg[1])])
