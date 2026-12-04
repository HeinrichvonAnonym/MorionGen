"""Preregistered implementation probes; never a biological ROM or motion prior."""
import numpy as np
from scipy.spatial.transform import Rotation


def known_states(joints, *, seed, mixed_frames, perturbation_rad):
    """Identity, each signed joint-axis response, then mixed articulated poses.

    The native asset supplies geometry. No probe is used to calibrate geometry;
    random mixed states and explicit microperturbations test the frozen map.
    """
    if joints < 2 or mixed_frames < 2 or not 0 < perturbation_rad < .01:
        raise ValueError('Invalid preregistered probe coverage')
    q = [np.zeros((joints, 3))]; labels = ['identity']; parents = [-1]
    for joint in range(joints):
        for axis in range(3):
            for sign in (-1, 1):
                a = np.zeros((joints, 3)); a[joint, axis] = sign * perturbation_rad
                q.append(a); labels.append(f'micro/{joint}/{axis}/{sign:+}'); parents.append(0)
    rng = np.random.default_rng(seed)
    for frame in range(mixed_frames):
        q.append(rng.uniform(-1., 1., (joints, 3)))
        labels.append('mixed/' + str(frame)); parents.append(-1)
    q = np.asarray(q)
    root = np.zeros((len(q), 3)); root[len(q) - mixed_frames:] = rng.uniform(-2., 2., (mixed_frames, 3))
    return {'angles_rad': q, 'root_m': root, 'labels': labels, 'response_parent': parents,
            'local_rotations': Rotation.from_euler('XYZ', q.reshape(-1, 3)).as_matrix().reshape(-1, joints, 3, 3)}


def local_rotations(global_rotations, parents):
    """Coordinate conversion only; does not fit geometry or infer missing frames."""
    r = np.asarray(global_rotations)
    result = r.copy()
    for i, parent in enumerate(parents):
        if parent >= 0:
            result[:, i] = r[:, parent].swapaxes(-1, -2) @ r[:, i]
    return result
