"""Position-only target attachments for a frozen static actor, with free neck rotation."""
import numpy as np
from motiogen.evalkit.alignment.protocol_d_v2.capability import AnatomicalFixedActorSolver


def head_point(neck_position, observed_head, length, fallback_direction):
    vector = observed_head - neck_position
    distance = np.linalg.norm(vector, axis=1)
    direction = np.divide(vector, distance[:, None], out=fallback_direction.copy(),
                          where=distance[:, None] > 1e-12)
    return neck_position + length * direction, distance, direction


class PositionReadouts:
    def __init__(self, projector):
        self.base = projector
        self.fk = projector.fk
        self.freeze = projector.freeze

    def initialize(self, record):
        return self.base.initialize(record)

    def canonical(self, *args, **kwargs):
        return self.base.canonical(*args, **kwargs)

    def residual(self, x, record, jacobian=False):
        # All other target attachment rows retain the frozen objective. A free
        # unobserved head orientation leaves a measurable neck-to-head radius.
        result = self.base.residual(x, record, jacobian)
        mask = record["position_valid"][:, 2]
        if not mask.any():
            return result
        p = self.base.p
        rs, ps, *der = p.fk.canonical(x, {"Thorax": p.segments["Thorax"]}, jacobian)
        offset = rs[:, 0] @ p.neck
        neck = ps[:, 0] + offset
        _, distance, unit = head_point(neck, record["frames"][:, 2, :3, 3], np.linalg.norm(p.head), rs[:, 0, :, 1])
        error = result[0] if jacobian else result
        # Exactly the squared distance to the sphere; no source mask is changed.
        error[mask, 6] = distance[mask] - np.linalg.norm(p.head)
        if jacobian:
            angular, linear = der
            jneck = linear[:, 0] + np.cross(angular[:, 0], offset[:, None])
            result[1][mask, 6] = -np.einsum("ni,ndi->nd", unit[mask], jneck[mask])
        return result


class StaticPositionSolver(AnatomicalFixedActorSolver):
    def __init__(self, capability, method):
        super().__init__(capability, method)
        readouts = PositionReadouts(self.solver.p)
        self.solver.p = readouts
        self.solver.base.p = readouts

    def step(self, window_ids, current):
        result = super().step(window_ids, current)
        target = result["target_transforms"]
        chest = target[:, 1]
        neck = chest[:, :3, 3] + chest[:, :3, :3] @ self.projector.neck
        point, _, _ = head_point(neck, current["frames"][:, 2, :3, 3], np.linalg.norm(self.projector.head), chest[:, :3, 1])
        mask = current["position_valid"][:, 2]
        target[mask, 2, :3, 3] = point[mask]
        return result
