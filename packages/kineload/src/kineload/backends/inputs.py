"""Input adaptation preserves observation masks; no head rotations are inferred."""

from pathlib import Path

import numpy as np
from kineload.io import read_ref, verify


def validate(record, motion):
    t = np.asarray(record["time"], float)
    f = np.asarray(record["frames"], float)
    if t.ndim != 1 or len(t) < 3 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("invalid motion clock")
    if f.shape != (len(t), 15, 4, 4):
        raise ValueError("canonical frames must be (N,15,4,4)")
    for k in ("position_valid", "rotation_valid"):
        values = np.asarray(record[k])
        if not np.isin(values, [False, True]).all():
            raise ValueError("invalid " + k)
        record[k] = values.astype(bool)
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


def rotation_rig(method, refs):
    """Bind the right-hand bases to the exact native rotation stream before decoding."""
    from motiogen.evalkit.alignment.s7_formats import HUMANML, PARENTS22, public_names

    def declared(name):
        hits = [r for r in refs if Path(r["path"]).name == name]
        if len(hits) != 1:
            raise ValueError(f"{method} requires exactly one declared {name}")
        return hits[0]

    ref = declared("input_rig.json")
    rig = read_ref(ref)
    version = rig.get("version")
    if version not in ("source-rest-rig-1", "source-rest-rig-2", "source-rest-rig-3"):
        raise ValueError("unsupported input rig version")
    if rig.get("units") != "m" or rig.get("axes") != "right-handed Y-up":
        raise ValueError("invalid rig coordinate contract")
    if rig.get("adapter", method) != method:
        raise ValueError("rig adapter mismatch")
    names = rig["names"]
    n = len(names)
    if not n or not all(isinstance(name, str) and name for name in names) or len(set(names)) != n:
        raise ValueError("invalid rig names")
    parents = rig["parents"]
    if (len(parents) != n or parents[0] != -1 or any(type(p) is not int for p in parents)
            or any(not 0 <= p < j for j, p in enumerate(parents[1:], 1))):
        raise ValueError("invalid rig parent tree")
    rest = np.asarray(rig["neutral_joints"], float)
    if rest.shape != (n, 3) or not np.isfinite(rest).all():
        raise ValueError("invalid rig rest geometry")
    mask = np.asarray(rig["observed_nodes"])
    if mask.dtype != bool or mask.shape != (n,):
        raise ValueError("invalid rig observation mask")
    bases = {"segment_frame_basis": [(n, 3, 3)], "decoded_native_right_basis": [(3, 3), (n, 3, 3)]}
    if version == "source-rest-rig-3":
        bases["canonical_basis"] = [(3, 3)]
    for field, shapes in bases.items():
        a = np.asarray(rig[field], float)
        if (a.shape not in shapes or not np.isfinite(a).all()
                or not np.allclose(a @ a.swapaxes(-1, -2), np.eye(3), atol=1e-7, rtol=0)
                or not np.allclose(np.linalg.det(a), 1, atol=1e-7, rtol=0)):
            raise ValueError("invalid rig " + field)
    if method in ("dart", "chois", "primal"):
        if public_names(names) != HUMANML or parents != PARENTS22:
            raise ValueError("rig differs from native 22-joint rotation order or topology")
    elif method in ("ardy", "closd"):
        file, key = ("native_physics.npz", "body_names") if method == "closd" else ("motion.npz", "joint_names")
        with np.load(declared(file)["path"], allow_pickle=False) as native:
            if public_names(native[key]) != public_names(names):
                raise ValueError("rig/native rotation order mismatch")
    if len(set(public_names(names))) != n:
        raise ValueError("ambiguous rig joint aliases")
    return ref


def validate_stream(method, refs):
    """Check native axes and masks before the frozen adapter can broadcast them."""
    files = {Path(item["path"]).name: item["path"] for item in refs}
    with np.load(files["reference.npz" if method == "primal" else "motion.npz"], allow_pickle=False) as z:
        if method == "primal":
            points, pose = z["joints"], z["pose"]
            if (points.ndim != 4 or points.shape[0] != 1 or points.shape[2] < 22
                    or points.shape[-1] != 3 or pose.shape != (1, points.shape[1], 69)
                    or not np.isfinite(pose).all()):
                raise ValueError("invalid native PRIMAL arrays")
            points = points[0, :, :22]
            count = 22
        else:
            points = z["posed_joints" if method == "kimodo" else "joints"]
            if points.ndim != 3 or points.shape[-1] != 3:
                raise ValueError("invalid native joint positions")
            if method != "kimodo" and len(z["joint_names"]) != points.shape[1]:
                raise ValueError("native joint order/position dimension mismatch")
            count = points.shape[1]
        frames = len(points)
        fps=np.asarray(z["fps"])
        if fps.size!=1 or not np.isfinite(fps).all() or fps.item()<=0:
            raise ValueError("invalid native frame rate")
        if "times" in z:
            t=z["times"]
            if t.shape!=(frames,) or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
                raise ValueError("invalid native motion clock")
        native_rotations=None
        position_mask=z.get("position_valid")
        if method == "closd":
            with np.load(files["native_physics.npz"],allow_pickle=False) as native:
                count = len(native["body_names"])
                if native["joints"].shape != (frames,count,3) or native["rotations_xyzw"].shape != (frames,count,4):
                    raise ValueError("invalid native CLoSD rigid-body arrays")
                q=native["rotations_xyzw"]
                if not np.isfinite(q).all() or np.any(np.linalg.norm(q,axis=-1)<1e-10):
                    raise ValueError("invalid native CLoSD quaternion")
                points=native["joints"]
                position_mask=native.get("position_valid",position_mask)
        rotations = 22 if method in ("chois","dart","primal") else count
        if method == "dart":
            with np.load(files["smplx_params.npz"],allow_pickle=False) as side:
                if side["global_orient"].shape != (frames,3,3) or side["body_pose"].shape != (frames,21,3,3):
                    raise ValueError("invalid native DART SMPL-X arrays")
                native_rotations=np.concatenate((side["global_orient"][:,None],side["body_pose"]),axis=1)
        elif method == "chois":
            with np.load(files["native_prediction.npz"],allow_pickle=False) as side:
                if side["global_rotations"].shape != (frames,22,3,3):
                    raise ValueError("invalid native CHOIS rotations")
                native_rotations=side["global_rotations"]
        elif method in ("ardy","kimodo"):
            rig = read_ref(next(r for r in refs if Path(r["path"]).name=="input_rig.json"))
            if len(rig["names"])!=count or z["global_rot_mats" if method=="kimodo" else "global_rotations"].shape != (frames,count,3,3):
                raise ValueError("invalid native rotation dimensions")
            native_rotations=z["global_rot_mats" if method=="kimodo" else "global_rotations"]
        for field,width in (("position_valid", len(z["joint_names"]) if method=="closd" else count),("rotation_valid", rotations)):
            if field in z:
                mask=z[field]
                if mask.shape!=(frames,width) or not np.isin(mask,[False,True]).all():
                    raise ValueError("invalid native "+field)
        if position_mask is not None:
            if position_mask.shape!=(frames,count) or not np.isin(position_mask,[False,True]).all():
                raise ValueError("invalid native position mask")
            points=points[position_mask.astype(bool)]
        if not np.isfinite(points).all():
            raise ValueError("nonfinite native joint positions")
        if native_rotations is not None:
            if "rotation_valid" in z:
                native_rotations=native_rotations[z["rotation_valid"].astype(bool)]
            if not np.isfinite(native_rotations).all():
                raise ValueError("nonfinite native rotations")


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
        rig = rotation_rig(method, refs) if fmt == "rot6" else None
        if method == "primal" and motion["extensions"].get("paired_primal_clock"):
            from kineload.evaluation import pair_primal

            refs = [pair_primal([r for r in refs if r != rig], Path.cwd()), rig]
        if fmt == "rot6":
            validate_stream(method, refs)
        record, _ = frozen_decode(method, refs)
        # Frozen S7 decoder already emits the canonical Y-up chart.
        return validate(record, motion)
    raise NotImplementedError("unsupported input adapter: " + fmt)
