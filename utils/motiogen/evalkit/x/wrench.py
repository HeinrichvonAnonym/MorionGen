"""SI, right-handed world wrenches with explicit points and observability masks."""
from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np

from .common import save_json, sha256


def clock(times):
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('Physical times must be finite, strictly increasing and contain at least two samples')
    return times


def shift_moment(force, moment, old_point, new_point):
    return np.asarray(moment) + np.cross(np.asarray(old_point)-np.asarray(new_point), force)


def rigid_transform(force, moment, point, rotation, translation):
    rotation = np.asarray(rotation)
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9) or not np.isclose(np.linalg.det(rotation), 1):
        raise ValueError('Transform must be a proper right-handed rotation')
    return force @ rotation.T, moment @ rotation.T, point @ rotation.T + translation


def foot_components(force, moment, reference, plane_point, normal, valid, minimum_normal_force):
    """COP and residual free moment only where supported by a measured full wrench."""
    n = np.asarray(normal, dtype=float)
    if not np.allclose(np.linalg.norm(n, axis=-1), 1):
        raise ValueError('Plane normal must be unit length')
    fn = np.sum(force*n, axis=-1)
    usable = np.asarray(valid, bool) & (fn >= minimum_normal_force)
    cop = np.full_like(force, np.nan); free = np.full_like(force, np.nan)
    about_plane = shift_moment(force, moment, reference, plane_point)
    candidate = plane_point + np.cross(n, about_plane) / np.where(usable, fn, np.nan)[..., None]
    cop[usable] = candidate[usable]
    candidate_free = shift_moment(force, moment, reference, candidate)
    free[usable] = candidate_free[usable]
    return cop, free, usable


@dataclass
class WrenchSeries:
    times: np.ndarray
    force: np.ndarray
    moment: np.ndarray
    reference: np.ndarray
    force_valid: np.ndarray
    moment_valid: np.ndarray
    contacts: list
    metadata: dict = field(default_factory=dict)
    cop: np.ndarray | None = None
    free_moment: np.ndarray | None = None
    cop_valid: np.ndarray | None = None
    free_valid: np.ndarray | None = None

    def validate(self):
        self.times = clock(self.times)
        shape = (len(self.times), len(self.contacts), 3)
        for name in ('force', 'moment', 'reference'):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != shape:
                raise ValueError(f'{name}: expected {shape}')
            setattr(self, name, value)
        for name in ('force', 'moment'):
            mask = np.asarray(getattr(self, name+'_valid'), bool)
            if mask.shape != shape[:2]:
                raise ValueError('Validity mask shape mismatch')
            if not np.isfinite(getattr(self, name)[mask]).all():
                raise ValueError('Valid measurement contains missing/non-finite values')
            setattr(self, name+'_valid', mask)
        if not np.isfinite(self.reference[self.moment_valid]).all():
            raise ValueError('A usable moment must declare its reference point; a force-only source may leave it unknown')
        for value_name, valid_name in (('cop', 'cop_valid'), ('free_moment', 'free_valid')):
            value, valid = getattr(self, value_name), getattr(self, valid_name)
            if value is None:
                if valid is not None and np.any(valid):
                    raise ValueError('Absent modality cannot be valid')
                setattr(self, valid_name, np.zeros(shape[:2], bool))
            else:
                value = np.asarray(value, float); valid = np.asarray(valid, bool)
                if value.shape != shape or valid.shape != shape[:2] or not np.isfinite(value[valid]).all():
                    raise ValueError('Invalid optional modality')
                setattr(self, value_name, value); setattr(self, valid_name, valid)
        ids = [c['id'] for c in self.contacts]
        if len(set(ids)) != len(ids):
            raise ValueError('Contact IDs must be unique')
        for c in self.contacts:
            for key in ('body', 'support', 'kind', 'assignment_evidence'):
                if not c.get(key):
                    raise ValueError(f'Contact must declare {key}')
            if c['kind'] not in ('foot', 'hand', 'other', 'unassigned_plate'):
                raise ValueError('Unknown contact kind')
        return self

    def about(self, points):
        self.validate()
        return shift_moment(self.force, self.moment, self.reference, points)

    def save(self, path):
        self.validate(); path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {n: getattr(self, n) for n in ('times', 'force', 'moment', 'reference', 'force_valid',
                  'moment_valid', 'cop', 'free_moment', 'cop_valid', 'free_valid') if getattr(self, n) is not None}
        with path.open('wb') as handle:
            np.savez_compressed(handle, **arrays)
        save_json(path.with_suffix('.json'), dict(schema='x-canonical-v1', units='SI', frame='right_handed_world',
                  contacts=self.contacts, metadata=self.metadata, arrays_sha256=sha256(path)))

    @classmethod
    def load(cls, path):
        path = Path(path); meta = json.loads(path.with_suffix('.json').read_text())
        if meta['schema'] != 'x-canonical-v1' or meta['units'] != 'SI' or meta['frame'] != 'right_handed_world':
            raise ValueError('Unsupported canonical convention')
        if sha256(path) != meta['arrays_sha256']:
            raise ValueError('Canonical arrays checksum mismatch')
        with np.load(path, allow_pickle=False) as data:
            return cls(**{k: data[k] for k in data.files}, contacts=meta['contacts'], metadata=meta['metadata']).validate()


def body_demands(times, centers, rotations, masses, inertias_body, gravity, differentiation='five_point_polynomial'):
    """Per-body inertial-minus-gravity force and spin-moment demand at COM.

    The same differentiation is used by whole-body closure and joint subtree
    balance, so they cannot silently use different acceleration conventions.
    """
    """Independent Newton–Euler total about the instantaneous whole-body COM.

    Uses physical timestamps, full body inertia and world angular momentum.
    Differentiation edge samples must be disclosed by the reference adapter.
    """
    times = clock(times)
    centers = np.asarray(centers); rotations = np.asarray(rotations); masses = np.asarray(masses)
    if len(times) < 5 or centers.shape != (len(times), len(masses), 3):
        raise ValueError('Insufficient or inconsistent reference kinematics')
    if np.any(masses < 0) or masses.sum() <= 0 or not np.isfinite(centers).all() or not np.isfinite(rotations).all():
        raise ValueError('Invalid fixed reference')
    inertias_body = np.asarray(inertias_body)
    if rotations.shape != (len(times),len(masses),3,3) or inertias_body.shape != (len(masses),3,3):
        raise ValueError('Rotation/inertia dimensions mismatch')
    if not np.allclose(inertias_body,np.swapaxes(inertias_body,-1,-2)) or np.any(np.linalg.eigvalsh(inertias_body)<-1e-12):
        raise ValueError('Inertia must be symmetric positive semidefinite')
    if not np.allclose(np.swapaxes(rotations,-1,-2)@rotations,np.eye(3),atol=1e-6) or not np.allclose(np.linalg.det(rotations),1.,atol=1e-6):
        raise ValueError('Reference orientations must be proper rotations')
    if differentiation=='legacy_gradient2':
        def derivative(x):return np.gradient(x,times,axis=0,edge_order=2)
        acceleration=derivative(derivative(centers))
    elif differentiation=='five_point_polynomial':
        from .derivatives import differentiate
        def derivative(x):return differentiate(x,times,1)
        acceleration=differentiate(centers,times,2)
    else:raise ValueError('Unregistered physical-time differentiation operator')
    rdot = derivative(rotations)
    omega_matrix = rdot @ np.swapaxes(rotations, -1, -2)
    omega_matrix = .5 * (omega_matrix - np.swapaxes(omega_matrix, -1, -2))
    omega = np.stack((omega_matrix[..., 2, 1], omega_matrix[..., 0, 2], omega_matrix[..., 1, 0]), axis=-1)
    inertia_world = rotations @ np.asarray(inertias_body) @ np.swapaxes(rotations, -1, -2)
    angular_momentum = np.einsum('tbij,tbj->tbi', inertia_world, omega)
    gravity = np.asarray(gravity, float)
    if gravity.shape != (3,) or not np.isfinite(gravity).all() or not np.isfinite(inertias_body).all() or not np.isfinite(masses).all():
        raise ValueError('Missing inertial model or gravity')
    return masses[None, :, None] * (acceleration-gravity), derivative(angular_momentum)


def required_wrench(times, centers, rotations, masses, inertias_body, gravity, differentiation='five_point_polynomial'):
    force, spin = body_demands(times, centers, rotations, masses, inertias_body, gravity,differentiation)
    com = np.einsum('tbi,b->ti', centers, masses) / np.sum(masses)
    return force.sum(axis=1), (np.cross(centers-com[:, None], force)+spin).sum(axis=1), com
