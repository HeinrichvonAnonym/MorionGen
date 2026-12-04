"""Range-of-motion sets: ball joints as sphere cells with twist arcs, hinges as intervals.

A ball set partitions the sphere of segment directions (proximal frame, right-side convention) into
the Voronoi cells of a Fibonacci lattice.  A cell is reachable when any gold sample falls in it and
then carries the smallest circular arc covering the samples' twist.  ``CELLS`` (mean spacing about
3.2 deg) is a resolution convention, not derived; its half spacing is reported as the swing tolerance.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from .geometry import unit

CELLS = 4096


def lattice(n=CELLS):
    i = np.arange(n) + .5
    y = 1 - 2 * i / n
    r = np.sqrt(1 - y * y)
    a = np.pi * (1 + 5 ** .5) * i
    return np.stack([r * np.cos(a), y, r * np.sin(a)], axis=-1)


def direction(theta, phi):
    t, p = np.radians(theta), np.radians(phi)
    return np.stack([np.sin(t) * np.cos(p), -np.cos(t), np.sin(t) * np.sin(p)], axis=-1)


def arc(angles):
    """Smallest circular arc (start, width) in degrees covering all angles; width 360 when no gap > 0."""
    a = np.sort(np.mod(np.asarray(angles, float), 360.))
    if not len(a):
        return np.nan, np.nan
    gaps = np.diff(np.concatenate([a, a[:1] + 360.]))
    k = int(np.argmax(gaps))
    start = a[(k + 1) % len(a)]
    return float(start), float(360. - gaps[k])


def arc_excess(angle, start, width):
    """Circular distance (deg) of angle outside the arc [start, start + width]; 0 inside, NaN if unknown."""
    offset = np.mod(np.asarray(angle) - start, 360.)
    beyond = np.minimum(np.maximum(offset - width, 0.), 360. - offset)
    return np.where(offset <= width, 0., beyond)


def arc_union(a, b):
    """Smallest arc covering two arcs (over-approximates a disjoint union; reported by callers)."""
    if np.isnan(a[1]):
        return b
    if np.isnan(b[1]):
        return a
    if a[1] >= 360 or b[1] >= 360:
        return 0., 360.
    return arc(np.concatenate([np.linspace(s, s + w, max(2, int(w) + 2)) for s, w in (a, b)]))


class BallSet:
    def __init__(self, reachable, twist_start, twist_width, counts, cells=CELLS):
        self.cells = lattice(cells)
        self.reachable = np.asarray(reachable, bool)
        self.twist_start = np.asarray(twist_start, float)
        self.twist_width = np.asarray(twist_width, float)
        self.counts = np.asarray(counts, int)
        from scipy.spatial import cKDTree
        self._tree = cKDTree(self.cells)
        self._reach_tree = cKDTree(self.cells[self.reachable]) if self.reachable.any() else None
        self.swing_tolerance_deg = float(np.degrees(np.sqrt(4 * np.pi / len(self.cells))) / 2)

    @classmethod
    def fit(cls, theta, phi, psi, cells=CELLS):
        grid = lattice(cells)
        from scipy.spatial import cKDTree
        _, index = cKDTree(grid).query(direction(theta, phi))
        reachable = np.zeros(cells, bool); start = np.full(cells, np.nan); width = np.full(cells, np.nan)
        counts = np.bincount(index, minlength=cells)
        reachable[counts > 0] = True
        psi = np.asarray(psi, float)
        order = np.argsort(index, kind="stable")
        split = np.split(order, np.cumsum(np.bincount(index, minlength=cells))[:-1])
        for cell, members in enumerate(split):
            twist = psi[members]; twist = twist[np.isfinite(twist)]
            if len(twist):
                start[cell], width[cell] = arc(twist)
        return cls(reachable, start, width, counts, cells)

    def union(self, other):
        start, width = self.twist_start.copy(), self.twist_width.copy()
        for cell in np.flatnonzero(other.reachable):
            start[cell], width[cell] = arc_union((start[cell], width[cell]), (other.twist_start[cell], other.twist_width[cell]))
        return BallSet(self.reachable | other.reachable, start, width, self.counts + other.counts, len(self.cells))

    def excess(self, theta, phi, psi):
        """Per pose: (swing excess, twist excess) in degrees beyond the set; twist NaN when psi unknown."""
        d = direction(theta, phi)
        _, own = self._tree.query(d)
        if self._reach_tree is None:
            return np.full(len(d), 180.), np.full(len(d), np.nan)
        chord, near = self._reach_tree.query(d)
        gap = np.degrees(2 * np.arcsin(np.clip(chord / 2, 0, 1)))
        swing = np.where(self.reachable[own], 0., np.maximum(gap - self.swing_tolerance_deg, 0.))
        cell = np.flatnonzero(self.reachable)[near]
        cell = np.where(self.reachable[own], own, cell)
        twist = arc_excess(psi, self.twist_start[cell], self.twist_width[cell])
        twist = np.where(np.isfinite(psi) & np.isfinite(self.twist_width[cell]), twist, np.nan)
        return swing, twist

    def to_arrays(self):
        return {"reachable": self.reachable, "twist_start": self.twist_start, "twist_width": self.twist_width,
                "counts": self.counts}

    @classmethod
    def from_arrays(cls, z):
        return cls(z["reachable"], z["twist_start"], z["twist_width"], z["counts"], len(z["reachable"]))

    def summary(self):
        return {"cells": int(len(self.cells)), "reachable_cells": int(self.reachable.sum()),
                "reachable_sphere_fraction": float(self.reachable.mean()),
                "swing_tolerance_deg": self.swing_tolerance_deg,
                "max_elevation_deg": float(np.degrees(np.arccos(np.clip(-self.cells[self.reachable, 1], -1, 1))).max())
                if self.reachable.any() else None,
                "median_twist_width_deg": float(np.nanmedian(self.twist_width[self.reachable]))
                if self.reachable.any() else None,
                "sha256": digest(self.to_arrays())}


def inside(ball, theta, phi, psi, twist_tolerance_deg):
    """Exact set membership per pose: swing inside the reachable cells (up to the swing tolerance) and
    twist within ``twist_tolerance_deg`` of the cell's arc; twist is unchecked where psi is undefined."""
    swing, twist = ball.excess(np.ravel(theta), np.ravel(phi), np.ravel(psi))
    ok = (swing <= 0) & ~(np.nan_to_num(twist, nan=0.) > twist_tolerance_deg)
    return ok.reshape(np.shape(theta))


def digest(arrays):
    h = hashlib.sha256()
    for k in sorted(arrays):
        h.update(k.encode()); h.update(np.ascontiguousarray(arrays[k]).tobytes())
    return h.hexdigest()


def interval_union(a, b):
    return [min(a[0], b[0]), max(a[1], b[1])]


def interval_excess(value, interval):
    v = np.asarray(value, float)
    return np.maximum.reduce([interval[0] - v, v - interval[1], np.zeros_like(v)])


def dumps(obj):
    return json.dumps(obj, indent=1, sort_keys=True, default=float)
