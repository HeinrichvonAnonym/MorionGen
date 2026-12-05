"""Input adaptation preserves observation masks; no head rotations are inferred."""

import numpy as np
from kineload.io import verify


def validate(record, motion):
    t = np.asarray(record["time"], float)
    f = np.asarray(record["frames"], float)
    if t.ndim != 1 or len(t) < 3 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("invalid motion clock")
    if f.shape != (len(t), 15, 4, 4):
        raise ValueError("canonical frames must be (N,15,4,4)")
    for k in ("position_valid", "rotation_valid"):
        record[k] = np.asarray(record[k], bool)
        if record[k].shape != (len(t), 15):
            raise ValueError("invalid " + k)
    if not motion["has_head_rotation"]:
        record["rotation_valid"][:, 2] = False
    pos = record["position_valid"]
    rot = record["rotation_valid"]
    if (
        not np.isfinite(f[:, :, :3, 3][pos]).all()
        or not np.isfinite(f[:, :, :3, :3][rot]).all()
    ):
        raise ValueError("nonfinite observed frames")
    R = f[:, :, :3, :3][rot]
    if len(R) and (
        not np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=1e-5)
        or not np.allclose(np.linalg.det(R), 1, atol=1e-5)
    ):
        raise ValueError("observed rotation is not SO(3)")
    record["time"] = t
    record["frames"] = f
    if "eligible" in record:
        eligible = np.asarray(record["eligible"])
        if eligible.shape != t.shape or not np.isin(eligible, [False, True]).all():
            raise ValueError("eligible must be a boolean mask on the motion clock")
        record["eligible"] = eligible.astype(bool)
    record.setdefault("source_break", np.r_[True, np.zeros(len(t) - 1, bool)])
    return record


def decode(motion, source=None):
    fmt = motion["source_format"]
    if fmt == "c3d":
        if source is None:
            raise ValueError("Han C3D requires certified source registration")
        row = source.access.rows[motion["motion_id"]]
        from kineload.io import read_ref, sha256

        meta = read_ref(row["record"])
        if (
            meta["source"]["path"] != motion["source_path"]
            or sha256(motion["source_path"]) != meta["source"]["sha256"]
        ):
            raise ValueError("C3D certificate binding mismatch")
        return validate(source.load(motion["motion_id"]), motion)
    if fmt == "canonical_npz":
        with np.load(motion["source_path"], allow_pickle=False) as z:
            record = {k: z[k] for k in z.files}
        if motion["up_axis"] == "Z":
            B = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
            record["frames"] = record["frames"].copy()
            record["frames"][:, :, :3, :3] = B @ record["frames"][:, :, :3, :3]
            record["frames"][:, :, :3, 3] = np.einsum(
                "ij,nbj->nbi", B, record["frames"][:, :, :3, 3]
            )
        return validate(record, motion)
    if fmt in ("rot6", "pos2"):
        from motiogen.evalkit.alignment.s7_formats import decode as frozen_decode
        from motiogen.evalkit.alignment.core.k2_fixed_actor import (
            ROTATION_METHODS,
            POSITION_METHODS,
        )

        meta = motion["extensions"]["input"]
        method = meta["adapter"]
        if method not in (ROTATION_METHODS if fmt == "rot6" else POSITION_METHODS):
            raise ValueError("representation/adapter mismatch")
        refs = meta["files"]
        if motion["source_path"] not in [r["path"] for r in refs]:
            raise ValueError("source_path must be in declared files")
        for ref in refs:
            verify(ref)
        if method == "primal" and motion["extensions"].get("paired_primal_clock"):
            from pathlib import Path
            from kineload.evaluation import pair_primal

            refs = [pair_primal(refs, Path.cwd())]
        record, _ = frozen_decode(method, refs)
        # Frozen S7 decoder already emits the canonical Y-up chart.
        return validate(record, motion)
    raise NotImplementedError("unsupported input adapter: " + fmt)
