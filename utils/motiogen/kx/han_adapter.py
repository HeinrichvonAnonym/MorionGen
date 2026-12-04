"""Han B3D to the 22-node K transport scaffold.

The virtual torso and collar nodes are explicitly labelled transport-only.
They are never promoted to native anatomy by this adapter.
"""
from __future__ import annotations

import numpy as np

PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
NAMES = [
    "Hips", "LeftUpLeg", "RightUpLeg", "Spine", "LeftLeg", "RightLeg", "Spine1",
    "LeftFoot", "RightFoot", "Spine3", "LeftToeBase", "RightToeBase", "Neck",
    "LeftShoulder", "RightShoulder", "Head", "LeftArm", "RightArm", "LeftForeArm",
    "RightForeArm", "LeftHand", "RightHand",
]
JOINTS = {
    "Hips": "ground_pelvis",
    "LeftUpLeg": "hip_l", "RightUpLeg": "hip_r",
    "LeftLeg": "walker_knee_l", "RightLeg": "walker_knee_r",
    "LeftFoot": "ankle_l", "RightFoot": "ankle_r",
    "LeftToeBase": "mtp_l", "RightToeBase": "mtp_r",
    "LeftArm": "acromial_l", "RightArm": "acromial_r",
    "LeftForeArm": "elbow_l", "RightForeArm": "elbow_r",
    "LeftHand": "radius_hand_l", "RightHand": "radius_hand_r",
}
BODY = {
    "Hips": "pelvis",
    "LeftUpLeg": "femur_l", "RightUpLeg": "femur_r",
    "LeftLeg": "tibia_l", "RightLeg": "tibia_r",
    "LeftFoot": "talus_l", "RightFoot": "talus_r",
    "LeftToeBase": "toes_l", "RightToeBase": "toes_r",
    "LeftArm": "humerus_l", "RightArm": "humerus_r",
    "LeftForeArm": "ulna_l", "RightForeArm": "ulna_r",
    "LeftHand": "hand_l", "RightHand": "hand_r",
}
HEAD_MARKERS = ("head_l_ant", "head_r_ant", "head_l_post", "head_r_post")
THORAX_MARKERS = ("trunk_c7", "trunk_t12", "trunk_manu", "trunk_xyph", "trunk_t8")


def valid_rotation(rotation: np.ndarray, tolerance: float = 2e-3) -> np.ndarray:
    finite = np.isfinite(rotation).all(axis=(-2, -1))
    safe = np.where(finite[..., None, None], rotation, np.eye(3))
    return finite & (
        np.max(np.abs(safe @ safe.swapaxes(-1, -2) - np.eye(3)), axis=(-2, -1)) < tolerance
    ) & (np.abs(np.linalg.det(safe) - 1.0) < tolerance)


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    return np.divide(vector, norm, out=np.full_like(vector, np.nan), where=norm > 1e-6)


def _frame(up: np.ndarray, right: np.ndarray) -> np.ndarray:
    y = _unit(up)
    x = _unit(right - (right * y).sum(-1, keepdims=True) * y)
    return np.stack([x, y, np.cross(x, y)], axis=-1)


def _marker_frames(marker: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    right = (marker["head_r_ant"] + marker["head_r_post"]
             - marker["head_l_ant"] - marker["head_l_post"]) / 2.0
    forward = (marker["head_l_ant"] + marker["head_r_ant"]
               - marker["head_l_post"] - marker["head_r_post"]) / 2.0
    up = (marker["trunk_c7"] + marker["trunk_manu"]
          - marker["trunk_t12"] - marker["trunk_xyph"]) / 2.0
    front = (marker["trunk_manu"] + marker["trunk_xyph"]
             - marker["trunk_c7"] - marker["trunk_t12"]) / 2.0
    return _frame(np.cross(right, forward), right), _frame(up, np.cross(front, up))


def _template_fit(points: np.ndarray, reference: np.ndarray, calibration_frames: int):
    valid = np.isfinite(points).all(-1)
    complete = valid.all(1) & valid_rotation(reference)
    ids = np.flatnonzero(complete)[:calibration_frames]
    output = np.full((len(points), 3, 3), np.nan)
    residual = np.full(len(points), np.nan)
    if len(ids) < 3:
        return output, residual, ids
    centered = points[ids] - points[ids].mean(1, keepdims=True)
    template = np.median(np.einsum("tji,tkj->tki", reference[ids], centered), 0)
    signatures = (valid * (1 << np.arange(points.shape[1]))).sum(1)
    for code in np.unique(signatures):
        mask = (code & (1 << np.arange(points.shape[1]))) != 0
        if mask.sum() < 3:
            continue
        source = template[mask] - template[mask].mean(0)
        if np.linalg.svd(source, compute_uv=False)[1] < 1e-5:
            continue
        indices = np.flatnonzero(signatures == code)
        observed = points[indices][:, mask]
        observed = observed - observed.mean(1, keepdims=True)
        covariance = np.einsum("ki,tkj->tij", source, observed)
        u, singular, vh = np.linalg.svd(covariance)
        correction = np.broadcast_to(np.eye(3), (len(indices), 3, 3)).copy()
        correction[:, 2, 2] = np.linalg.det(vh.swapaxes(1, 2) @ u.swapaxes(1, 2))
        rotation = vh.swapaxes(1, 2) @ correction @ u.swapaxes(1, 2)
        good = singular[:, 1] > 1e-10
        output[indices[good]] = rotation[good]
        residual[indices] = np.sqrt(np.mean(np.sum(
            (np.einsum("tij,kj->tki", rotation, source) - observed) ** 2, axis=-1
        ), axis=1))
    return output, residual, ids


def _rigid_frames(points: np.ndarray, direct: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recover a segment frame/origin from any >=3 observed template markers."""
    finite = np.isfinite(points).all(-1)
    complete = finite.all(1) & valid_rotation(direct)
    calibration = np.flatnonzero(complete)[:250]
    if len(calibration) < 3:
        raise ValueError("fewer than three complete marker-template calibration frames")
    centers = points[calibration].mean(1, keepdims=True)
    local = np.einsum(
        "tji,tkj->tki", direct[calibration], points[calibration] - centers
    )
    template = np.median(local, axis=0)
    recovered, residual, used = _template_fit(points, direct, 250)
    origins = np.full((len(points), 3), np.nan)
    for frame in range(len(points)):
        mask = finite[frame]
        if mask.sum() < 3 or not valid_rotation(recovered[frame]):
            continue
        observed = points[frame, mask]
        predicted = np.einsum("ij,kj->ki", recovered[frame], template[mask])
        origins[frame] = np.mean(observed - predicted, axis=0)
    return recovered, origins, np.asarray(residual)


def _rest_positions(positions: np.ndarray, rotations: np.ndarray) -> np.ndarray:
    rest = np.zeros((len(NAMES), 3))
    for child, parent in enumerate(PARENTS):
        if parent < 0:
            continue
        world = positions[:, child] - positions[:, parent]
        local = np.einsum("tji,tj->ti", rotations[:, parent], world)
        offset = np.median(local, axis=0)
        rest[child] = rest[parent] + offset
    return rest


def build_hybrid(
    joint_centers: np.ndarray,
    joint_names: list[str],
    body_rotations: np.ndarray,
    body_names: list[str],
    marker_points: np.ndarray,
    marker_names: list[str],
) -> dict:
    """Return finite 22-node positions/rotations and provenance labels."""
    joint = {name: joint_centers[:, index] for index, name in enumerate(joint_names)}
    body = {name: body_rotations[:, index] for index, name in enumerate(body_names)}
    marker = {name: marker_points[:, index] for index, name in enumerate(marker_names)}
    missing = sorted((set(JOINTS.values()) - set(joint)) | (set(BODY.values()) - set(body)))
    missing += sorted((set(HEAD_MARKERS + THORAX_MARKERS) - set(marker)))
    if missing:
        raise ValueError(f"missing Han inputs: {missing}")

    head_points = np.stack([marker[name] for name in HEAD_MARKERS], axis=1)
    thorax_points = np.stack([marker[name] for name in THORAX_MARKERS], axis=1)
    head_direct, thorax_direct = _marker_frames(marker)
    head_rotation, head_origin, head_residual = _rigid_frames(head_points, head_direct)
    thorax_rotation, _, thorax_residual = _rigid_frames(thorax_points, thorax_direct)

    position = {name: joint[source] for name, source in JOINTS.items()}
    rotation = {name: body[source] for name, source in BODY.items()}
    back = joint["back"]
    acromial_l, acromial_r = joint["acromial_l"], joint["acromial_r"]
    acromial_mid = (acromial_l + acromial_r) / 2.0
    position.update({
        "Spine": back,
        "Spine1": back + (acromial_mid - back) / 3.0,
        "Spine3": back + 2.0 * (acromial_mid - back) / 3.0,
        "Neck": acromial_mid,
        "LeftShoulder": (back + 2.0 * (acromial_mid - back) / 3.0 + acromial_l) / 2.0,
        "RightShoulder": (back + 2.0 * (acromial_mid - back) / 3.0 + acromial_r) / 2.0,
        "Head": head_origin,
    })
    rotation.update({name: thorax_rotation for name in (
        "Spine", "Spine1", "Spine3", "Neck", "LeftShoulder", "RightShoulder"
    )})
    rotation["Head"] = head_rotation
    positions = np.stack([position[name] for name in NAMES], axis=1)
    rotations = np.stack([rotation[name] for name in NAMES], axis=1)
    if not np.isfinite(positions).all() or not np.isfinite(rotations).all():
        raise ValueError("fixed window cannot form a complete Han transport input")
    if not valid_rotation(rotations).all():
        raise ValueError("Han transport contains a non-SO(3) rotation")
    labels = {
        name: (
            "marker_observed" if name == "Head"
            else "derived_scaffold" if name in {
                "Spine", "Spine1", "Spine3", "Neck", "LeftShoulder", "RightShoulder"
            }
            else "native"
        )
        for name in NAMES
    }
    return {
        "positions": positions,
        "rotations": rotations,
        "names": NAMES,
        "parents": list(PARENTS),
        "rest_positions": _rest_positions(positions, rotations),
        "labels": labels,
        "marker_template": {
            "head_calibration_complete_frames": int(np.isfinite(head_points).all((1, 2)).sum()),
            "thorax_calibration_complete_frames": int(np.isfinite(thorax_points).all((1, 2)).sum()),
            "head_residual_m_median": float(np.nanmedian(head_residual)),
            "thorax_residual_m_median": float(np.nanmedian(thorax_residual)),
            "rule": "same-trial rigid template; >=3 observed non-collinear markers; no temporal interpolation",
        },
    }
