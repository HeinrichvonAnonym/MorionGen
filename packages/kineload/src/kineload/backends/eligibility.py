"""Scoring support, separate from the full-duration frozen force computation."""

import numpy as np


def score_eligibility(support, segment_id, fps, edge_trim_seconds, upstream=None):
    support = np.asarray(support, bool)
    segment_id = np.asarray(segment_id)
    if support.ndim != 1 or segment_id.shape != support.shape:
        raise ValueError("eligibility and source segments must share one clock")
    support = support & (segment_id >= 0)
    eligible = support.copy()
    trim_frames = round(edge_trim_seconds * fps)
    segments = []
    if upstream is not None:
        upstream = np.asarray(upstream)
        if upstream.shape != support.shape or upstream.dtype != np.bool_:
            raise ValueError("upstream eligible must be a boolean mask on the X clock")
        eligible &= upstream
    else:
        # Missing observations and source breaks both start new filter segments.
        cuts = (
            np.flatnonzero(
                (support[1:] != support[:-1]) | (segment_id[1:] != segment_id[:-1])
            )
            + 1
        )
        bounds = np.r_[0, cuts, len(support)]
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            if hi == lo or not support[lo]:
                continue
            if trim_frames:
                eligible[lo : min(hi, lo + trim_frames)] = False
                eligible[max(lo, hi - trim_frames) : hi] = False
            segments.append({"start_frame": int(lo), "stop_frame_exclusive": int(hi)})
    return eligible, {
        "policy": (
            "upstream_eligible"
            if upstream is not None
            else "symmetric_segment_edge_trim"
        ),
        "edge_trim_seconds": float(edge_trim_seconds),
        "edge_trim_applied": upstream is None,
        "edge_trim_frames_per_side": trim_frames if upstream is None else 0,
        "fps": float(fps),
        "total_frames": len(support),
        "numerically_supported_frames": int(support.sum()),
        "eligible_frames": int(eligible.sum()),
        "excluded_supported_frames": int(np.sum(support & ~eligible)),
        "segments": segments,
        "external_load_fill": "frozen boundary_hold_fill_250hz in M1/M2; filled frames remain ineligible",
    }
