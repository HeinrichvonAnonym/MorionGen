"""Low-capacity physical-wrench ridge prior. Prediction never takes measured loads."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .common import ROOT, save_json, sha256
from .derivatives import differentiate
from .solver import quadrature
from .wrench import required_wrench, shift_moment

BODY_NAMES = sorted(['pelvis','femur_r','tibia_r','patella_r','talus_r','calcn_r','toes_r',
                     'femur_l','tibia_l','patella_l','talus_l','calcn_l','toes_l','torso',
                     'humerus_r','ulna_r','radius_r','hand_r','humerus_l','ulna_l','radius_l','hand_l'])


def features(kinematics, contacts, bw, height, indices=None):
    """Full-original derivatives, proper-frame invariant features (no Euler angles)."""
    k = kinematics
    if len(contacts) != 2 or [c.description['id'] for c in contacts] != ['foot_l', 'foot_r']:
        raise ValueError('This learned control requires ordered bilateral foot inputs')
    times = k['times']
    body_names = list(k['body_names'])
    if sorted(body_names) != BODY_NAMES:
        raise ValueError('Learned feature schema requires the registered 22-body Han model tree')
    body_order = [body_names.index(name) for name in BODY_NAMES]
    rotation = k['rotations'][:, list(k['body_names']).index('pelvis')]
    inverse = rotation.swapaxes(-1, -2)
    def local(value):
        return np.einsum('tij,t...j->t...i', inverse, value)
    force, moment, com = required_wrench(**{n: k[n] for n in ['times', 'centers', 'rotations', 'masses', 'inertias_body', 'gravity']})
    g = np.linalg.norm(k['gravity'])
    if bw <= 0 or height <= 0 or g <= 0:
        raise ValueError('Independent positive normalization required')
    n = len(times)
    columns = [local(np.broadcast_to(k['gravity'], (n, 3)))/g,
               local(k['centers'][:,body_order]-com[:, None]).reshape(n, -1)/height,
               np.einsum('tij,tbjk->tbik', inverse, k['rotations'][:,body_order]).reshape(n, -1),
               local(differentiate(com, times))/np.sqrt(g*height),
               local(differentiate(com, times, 2))/g,
               local(force)/bw, local(moment)/(bw*height)]
    for c in contacts:
        if c.reference.shape != (n, 3) or c.active.shape != (n,) or c.vertices is None:
            raise ValueError('Complete full-reference contact geometry required')
        offsets = local(c.vertices-c.reference[:, None])/height
        columns.extend([local(c.reference-com)/height,
                        local(c.basis[:, :, 2]),
                        np.einsum('tvi,tvj->tij', offsets, offsets).reshape(n, 9)/offsets.shape[1],
                        c.active[:, None].astype(float)])
    selected = np.arange(n) if indices is None else np.asarray(indices, int)
    result = np.column_stack(columns)[selected]
    if not np.isfinite(result).all():
        raise ValueError('Missing reference/contact features are pipeline failures')
    return result, rotation[selected], force[selected], moment[selected], com[selected]


def targets(force, moment, old_reference, given_reference, pelvis_rotation, bw, height):
    """Physical point shift precedes pelvis-axis normalization; left then right."""
    shifted = shift_moment(force, moment, old_reference, given_reference)
    inverse = pelvis_rotation.swapaxes(-1, -2)
    f = np.einsum('tij,tcj->tci', inverse, force)/bw
    m = np.einsum('tij,tcj->tci', inverse, shifted)/(bw*height)
    return np.concatenate([f, m], axis=-1).reshape(len(force), 12)


def world_loads(values, pelvis_rotation, bw, height):
    a = np.asarray(values).reshape(-1, 2, 6)
    f = bw*np.einsum('tij,tcj->tci', pelvis_rotation, a[:, :, :3])
    m = bw*height*np.einsum('tij,tcj->tci', pelvis_rotation, a[:, :, 3:])
    return f, m


def record_weights(intervals):
    """Intervals share one original's weight, irrespective of count or duration."""
    if any(np.asarray(a)[-1] > np.asarray(b)[0] for a, b in zip(intervals[:-1], intervals[1:])):
        raise ValueError('Overlapping exports/windows cannot duplicate original observation weight')
    weights = [quadrature(np.asarray(t)) for t in intervals]
    total = sum(w.sum() for w in weights)
    if total <= 0:
        raise ValueError('Positive observed original duration required')
    return [w/total for w in weights]


@dataclass
class RidgePrior:
    mean: np.ndarray
    scale: np.ndarray
    intercept: np.ndarray
    coefficients: np.ndarray
    whitener: np.ndarray
    metadata: dict

    def predict(self, x):
        x = np.asarray(x, float)
        if x.ndim != 2 or x.shape[1] != len(self.mean) or not np.isfinite(x).all():
            raise ValueError('Features do not match fitted prior')
        return (x-self.mean)/self.scale @ self.coefficients+self.intercept

    def save(self, path):
        path = Path(path)
        np.savez_compressed(path, mean=self.mean, scale=self.scale, intercept=self.intercept,
                            coefficients=self.coefficients, whitener=self.whitener)
        save_json(path.with_suffix('.json'), dict(self.metadata, arrays_sha256=sha256(path)))

    @classmethod
    def load(cls, path):
        path = Path(path)
        meta = json.loads(path.with_suffix('.json').read_text())
        if meta['arrays_sha256'] != sha256(path):
            raise ValueError('Fitted prior artifact changed')
        with np.load(path) as z:
            return cls(**{key: z[key] for key in ['mean', 'scale', 'intercept', 'coefficients', 'whitener']}, metadata=meta)


def fit(records, ridge, forbidden_subjects=()):
    """Records already collapse export aliases; no held-out scaler/covariance fit."""
    if not records or ridge not in (.01, .1, 1.):
        raise ValueError('Use the registered ridge grid and nonempty training fold')
    aliases = json.loads((ROOT/'config/evalkit_x_20261122/han_original_aliases_v2.json').read_text())['aliases']
    ids = [aliases.get(r['original_id'], r['original_id']) for r in records]
    subjects = sorted({r['subject'] for r in records})
    if len(set(ids)) != len(ids) or set(subjects) & set(forbidden_subjects):
        raise ValueError('Duplicate original or held-out subject in fitting')
    if any(r['dataset'] != 'han' for r in records):
        raise ValueError('Only Han may train this prior')
    x = np.concatenate([r['features'] for r in records])
    y = np.concatenate([r['targets'] for r in records])
    weights = []
    for r in records:
        w = np.asarray(r['weights'], float)
        if len(w) != len(r['features']) or np.any(w <= 0) or not np.isclose(w.sum(), 1):
            raise ValueError('Each source original must have total quadrature weight one')
        weights.append(w/len(records))
    w = np.concatenate(weights)
    if y.shape != (len(x), 12) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Finite complete bilateral 6D labels required')
    mean = w @ x
    scale = np.sqrt(w @ ((x-mean)**2))
    scale[scale < 1e-10] = 1
    z = (x-mean)/scale
    intercept = w @ y
    yc = y-intercept
    coefficients = np.linalg.solve(z.T@(w[:, None]*z)+ridge*np.eye(z.shape[1]), z.T@(w[:, None]*yc))
    cov = yc.T@(w[:, None]*yc)
    cov = .9*cov+.1*np.diag(np.diag(cov))
    floor = max(float(np.trace(cov)/12)*1e-6, np.finfo(float).eps)
    values, vectors = np.linalg.eigh(cov+floor*np.eye(12))
    whitener = (vectors/np.sqrt(values)).T
    return RidgePrior(mean, scale, intercept, coefficients, whitener,
                      dict(version='han-ridge-wrench-prior-v1', ridge=ridge, training_subjects=subjects,
                           training_original_ids=ids, forbidden_subjects=list(forbidden_subjects),
                           metric='training-target dispersion; not predictive uncertainty', covariance_floor=floor,
                           feature_body_order=BODY_NAMES,
                           external_prediction_locked=True, formal_qualification=False))


def grid():
    return [dict(id=f'ridge_{ridge:g}_{mode}_{weight:g}', ridge=ridge, mode=mode, weight=weight)
            for ridge in [.01, .1, 1.]
            for mode, weight in [('projection_only', 1.), ('soft_balance', .01), ('soft_balance', .1), ('soft_balance', 1.)]]
