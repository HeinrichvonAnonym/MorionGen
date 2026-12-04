#!/usr/bin/env python3
"""Lie-group hygiene audit of completed K4/K5 fits (no OpenSim, no reference).

For every ``three_axis_so3`` joint recorded in ``receipt.json`` it measures, on
the native knots of ``coordinates_refined_native.mot``:

* ``fallback_chart_error_deg``: geodesic angle between the linear-Euler
  midpoint (used on fallback intervals) and the SLERP midpoint;
* ``max_linear_euler_error_deg``: the same over all intervals, i.e. what a
  plain coordinate interpolation would cost;
* ``min_pole_margin_deg``: distance of the middle Euler angle to its gimbal pole;
* ``export_geodesic_error_deg``: exported rotations against SLERP of the native
  knots at the export clock, split into SO(3) and fallback intervals.

  actor_prior_lie_audit.py OUT.json FIT_DIR [FIT_DIR ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def mot(path):
    lines = Path(path).read_text().splitlines()
    end = next(i for i, l in enumerate(lines) if l.strip().lower() == "endheader")
    return lines[end + 1].split("\t"), np.loadtxt(lines[end + 2:], ndmin=2)


def audit(fit):
    fit = Path(fit)
    receipt = json.loads((fit / "receipt.json").read_text())
    resampling = receipt.get("rotation_resampling") or {}
    joints = resampling.get("audit", {}).get("joints", {})
    labels, native = mot(fit / "coordinates_refined_native.mot")
    times = native[:, 0]
    with np.load(fit / "fit.npz") as z:
        export_labels, export = [str(x) for x in z["labels"]], z["coordinates_pre_root"]
        export_times = z["times"] - float(receipt.get("clock_origin_s", 0.0))
    if np.abs(export_times[[0, -1]] - times[[0, -1]]).max() > 1e-6:
        raise ValueError("Native and export clocks do not share endpoints")
    rows = {}
    for name, joint in joints.items():
        if joint.get("classification") != "three_axis_so3": continue
        order, signs = joint["order"], np.asarray(joint["signs"])
        cols = [labels.index(n) for n in joint["rotation_coordinates"]]
        q = np.deg2rad(native[:, cols])
        rot = Rotation.from_euler(order, q * signs)
        mid_t = (times[:-1] + times[1:]) / 2
        geodesic = Slerp(times, rot)(mid_t)
        linear = Rotation.from_euler(order, (q[:-1] + q[1:]) / 2 * signs)
        chart = np.rad2deg((geodesic.inv() * linear).magnitude())
        fallback = sorted({f["interval"] for f in resampling.get("fallback_intervals", {}).get(name, [])})
        pole = np.rad2deg(np.pi / 2 - np.abs(np.arcsin(np.clip(np.sin(rot.as_euler(order)[:, 1]), -1, 1))))
        ecols = [export_labels.index(n) for n in joint["rotation_coordinates"]]
        t = np.clip(export_times, times[0], times[-1])
        exported = Rotation.from_euler(order, np.deg2rad(export[:, ecols]) * signs)
        export_error = np.rad2deg((Slerp(times, rot)(t).inv() * exported).magnitude())
        interval = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2)
        on_fallback = np.isin(interval, fallback)
        rows[name] = {
            "native_intervals": len(times) - 1, "fallback_intervals": len(fallback),
            "fallback_chart_error_deg": float(chart[fallback].max()) if fallback else 0.0,
            "max_linear_euler_error_deg": float(chart.max()),
            "min_pole_margin_deg": float(pole.min()),
            "max_native_step_deg": float(np.rad2deg((rot[:-1].inv() * rot[1:]).magnitude()).max()),
            "export_geodesic_error_deg": {
                "so3_intervals_max": float(export_error[~on_fallback].max()) if (~on_fallback).any() else 0.0,
                "fallback_intervals_max": float(export_error[on_fallback].max()) if on_fallback.any() else 0.0},
        }
    return {"fit": str(fit), "coordinated_path": receipt.get("coordinated_path") is not None, "joints": rows}


def main():
    out = Path(sys.argv[1]); records = []
    for fit in sys.argv[2:]:
        try: records.append(audit(fit))
        except (FileNotFoundError, KeyError, ValueError) as error: records.append({"fit": fit, "error": repr(error)})
    good = [r for r in records if "joints" in r]
    def worst(key, sub=None):
        values = [(j[key] if sub is None else j[key][sub]) for r in good for j in r["joints"].values()]
        return float(max(values)) if values else None
    summary = {"fits": len(records), "audited": len(good),
               "fallback_interval_fraction": (sum(j["fallback_intervals"] for r in good for j in r["joints"].values())
                                              / max(1, sum(j["native_intervals"] for r in good for j in r["joints"].values()))),
               "max_fallback_chart_error_deg": worst("fallback_chart_error_deg"),
               "max_linear_euler_error_deg": worst("max_linear_euler_error_deg"),
               "min_pole_margin_deg": min((j["min_pole_margin_deg"] for r in good for j in r["joints"].values()), default=None),
               "max_export_error_so3_deg": worst("export_geodesic_error_deg", "so3_intervals_max"),
               "max_export_error_fallback_deg": worst("export_geodesic_error_deg", "fallback_intervals_max")}
    by_joint = {}
    for r in good:
        kind = "coordinated" if r["coordinated_path"] else "plain"
        for name, j in r["joints"].items():
            row = by_joint.setdefault(f"{kind}/{name}", {"fits": 0, "fallback_intervals": 0, "native_intervals": 0,
                                                         "max_fallback_chart_error_deg": 0.0, "min_pole_margin_deg": 90.0,
                                                         "max_export_error_so3_deg": 0.0, "max_export_error_fallback_deg": 0.0,
                                                         "fits_with_native_step_over_45deg": 0})
            row["fits"] += 1; row["fallback_intervals"] += j["fallback_intervals"]; row["native_intervals"] += j["native_intervals"]
            row["max_fallback_chart_error_deg"] = max(row["max_fallback_chart_error_deg"], j["fallback_chart_error_deg"])
            row["min_pole_margin_deg"] = min(row["min_pole_margin_deg"], j["min_pole_margin_deg"])
            row["max_export_error_so3_deg"] = max(row["max_export_error_so3_deg"], j["export_geodesic_error_deg"]["so3_intervals_max"])
            row["max_export_error_fallback_deg"] = max(row["max_export_error_fallback_deg"], j["export_geodesic_error_deg"]["fallback_intervals_max"])
            row["fits_with_native_step_over_45deg"] += int(j["max_native_step_deg"] > 45)
    summary["by_kind_and_joint"] = dict(sorted(by_joint.items()))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "records": records}, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
