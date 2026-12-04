"""Read-only flags on X reference kinematics against the gold ROM contract.

Per frame of each X reference original:

* ``truncated``: a coordinate sits within ``pin_deg`` of its reference model's own limit at an end where
  the gold range extends further.  The reference solver was stopped by a narrower box than the gold contract
  allows; it does not prove that the true pose lay beyond the limit.
* ``outside``: a ball feature (shoulder, hip) lies outside the gold set (exact FK on the reference model).

Coordinates locked in the reference model but free in the gold contract are a structural mismatch
(no frames).  Distal-segment marker residuals in truncated frames, against frames near the same limit that
are not pinned, are evidence attached to each truncation and never a flag.
"""
from __future__ import annotations

import numpy as np


def model_box(model_path):
    """Rotational coordinates of an OpenSim model: name -> (lower_deg, upper_deg, locked)."""
    import opensim as osim
    model = osim.Model(str(model_path))
    state = model.initSystem()
    coords = model.getCoordinateSet()
    out = {}
    for i in range(coords.getSize()):
        c = coords.get(i)
        if c.getMotionType() == 1:
            out[c.getName()] = (float(np.degrees(c.getRangeMin())), float(np.degrees(c.getRangeMax())), bool(c.getLocked(state)))
    return out


def gold_range(contract, name):
    c = contract["coordinates"].get(name) or {}
    return None if c.get("range_deg") is None else (tuple(c["range_deg"]), bool(c.get("locked", False)))


def truncation(q_deg, labels, box, contract, pin_deg):
    """``{coordinate:end: mask}`` for limits narrower than gold; ``end`` is ``lower`` or ``upper``."""
    out = {}
    for j, name in enumerate(labels):
        if name not in box or gold_range(contract, name) is None:
            continue
        lo, hi, locked = box[name]
        (glo, ghi), _ = gold_range(contract, name)
        if locked:
            continue
        v = q_deg[:, j]
        if glo < lo - pin_deg:
            out[f"{name}:lower"] = v <= lo + pin_deg
        if ghi > hi + pin_deg:
            out[f"{name}:upper"] = v >= hi - pin_deg
    return out


def locked_mismatch(box, contract):
    return sorted(n for n, (_, _, locked) in box.items()
                  if locked and gold_range(contract, n) is not None and not gold_range(contract, n)[1])


def segments(mask, times):
    """Contiguous runs of a boolean mask as ``[start_s, end_s, frames]``."""
    m = np.asarray(mask, bool)
    if not m.any():
        return []
    edges = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
    return [[float(times[a]), float(times[b - 1]), int(b - a)] for a, b in zip(edges[::2], edges[1::2])]


def distal_columns(name, marker_names, groups):
    base, side = name.rsplit("_", 1)
    prefixes = groups.get(base)
    if prefixes is None or side not in ("l", "r"):
        return []
    return [i for i, m in enumerate(marker_names) if any(str(m).startswith(f"{side}_{p}") for p in prefixes)]


def residual_evidence(key, mask, q_deg, labels, box, marker_error_m, marker_valid, marker_names, groups, near_deg):
    """Median distal marker error (m) in pinned frames and in frames near the same limit but not pinned."""
    name, end = key.split(":")
    cols = distal_columns(name, marker_names, groups)
    if not cols:
        return {"markers": 0}
    lo, hi, _ = box[name]
    v = q_deg[:, labels.index(name)]
    near = ((v >= hi - near_deg) if end == "upper" else (v <= lo + near_deg)) & ~mask
    err = np.where(marker_valid[:, cols], marker_error_m[:, cols], np.nan)
    per_frame = np.nanmean(err, axis=1)
    med = lambda m: float(np.nanmedian(per_frame[m])) if m.any() and np.isfinite(per_frame[m]).any() else None
    return {"markers": len(cols), "pinned_frames": int(mask.sum()), "near_frames": int(near.sum()),
            "pinned_median_m": med(mask), "near_median_m": med(near)}


def audit(q_deg, labels, times, box, contract, rom, model_path, residual, config):
    """Summary and per-frame masks for one original; ``residual`` is the X optical reference audit (or None)."""
    trunc = truncation(q_deg, labels, box, contract, config["pin_deg"])
    sets = rom.frames(model_path, labels, q_deg)
    masks = {f"truncated/{k}": m for k, m in trunc.items()}
    masks.update({f"outside/{k}": ~f["inside"] for k, f in sets.items()})
    summary = {"frames": int(len(q_deg)), "locked_in_reference_free_in_gold": locked_mismatch(box, contract), "truncated": {}, "outside": {}}
    for key, m in trunc.items():
        if not m.any():
            continue
        entry = {"frames": int(m.sum()), "segments": segments(m, times)}
        if residual is not None:
            entry["residual"] = residual_evidence(key, m, q_deg, labels, box, residual["marker_error_m"], residual["marker_valid"],
                                                  list(residual["names"]), config["distal_markers"], config["near_deg"])
        summary["truncated"][key] = entry
    for name, f in sets.items():
        out = ~f["inside"]
        if out.any():
            summary["outside"][name] = {"frames": int(out.sum()), "segments": segments(out, times),
                                        "swing_excess_max_deg": float(f["swing_excess_deg"][out].max()),
                                        "twist_excess_max_deg": float(f["twist_excess_deg"][out].max())}
    any_flag = np.zeros(len(q_deg), bool)
    for m in masks.values():
        any_flag |= m
    summary["flagged_frames"] = int(any_flag.sum())
    return summary, masks
