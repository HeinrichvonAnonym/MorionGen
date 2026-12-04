"""Retain native HumanML features without calling gauge rotations body rotations."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import numpy as np


def as_numpy(value):
    if hasattr(value, 'detach'):
        return value.detach().cpu().numpy().copy()
    return np.asarray(value).copy()


class FeatureCapture:
    """Last decoder call, checked against the actual returned motion.

    Upstream can call its decoder during noise optimization. Retain only the
    latest tensors, and transfer to CPU after generation. A reference-motion
    decode or changed upstream ordering cannot silently become the output.
    """
    def __init__(self, decoder):
        self.decoder = decoder
        self.features = self.points = None

    def __call__(self, features):
        points = self.decoder(features)
        self.features = features.detach() if hasattr(features, 'detach') else features
        self.points = points.detach() if hasattr(points, 'detach') else points
        return points

    def matched(self, returned_points):
        if self.features is None:
            raise ValueError('Native output decoder did not expose its features')
        points = as_numpy(self.points)
        features = as_numpy(self.features)
        returned = as_numpy(returned_points)
        n = len(returned)
        if (features.ndim != 3 or features.shape[0] != 1 or features.shape[2] != 263
                or len(features[0]) < n or points.shape != (1, features.shape[1], 22, 3)
                or not np.array_equal(points[0, :n], returned)):
            raise ValueError('Captured features are not the returned native motion')
        return features[0, :n].copy()


@contextmanager
def capture_output(model):
    original = model.feats2joints
    capture = FeatureCapture(original)
    model.feats2joints = capture
    try:
        yield capture
    finally:
        model.feats2joints = original


def save_features(path, normalized, denormalized, points, mean, std, fps, metadata):
    """One original decoder output, in native Y-up; never a stitched trajectory."""
    f, d, p, m, s = map(as_numpy, (normalized, denormalized, points, mean, std))
    if (f.ndim != 2 or f.shape[1] != 263 or not len(f) or d.shape != f.shape
            or p.shape != (len(f), 22, 3) or m.shape != (263,) or s.shape != (263,)):
        raise ValueError('Complete paired HumanML263 fields, points and normalization required')
    if any(not np.isfinite(a).all() for a in (f, d, p, m, s)) or np.any(s <= 0):
        raise ValueError('Invalid native feature or normalization values')
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid original native sampling clock')
    info = dict(metadata, schema='humanml-native-features-v1', axes='Y-up', units='m',
        feature_dimension=263, full_anatomical_rotations=False,
        rotation_channel_semantics='Native bone gauges; independent anatomical axial twist is not established',
        actor_geometry_qualified=False, A_passed=False, k2_0_allowed=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # New artifacts must not replace historical native observations.
    with path.open('xb') as stream:
        np.savez_compressed(stream, normalized_features=f, denormalized_features=d,
            native_points_m=p, mean=m, std=s, fps=np.array(float(fps)),
            times_s=np.arange(len(f), dtype=float)/fps,
            metadata_json=np.array(json.dumps(info, ensure_ascii=False)))
    return path
