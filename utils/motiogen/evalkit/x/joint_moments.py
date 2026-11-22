"""Physical three-dimensional net moments from fixed-reference subtree balance.

For an internal joint's child subtree S and its child-frame origin p:
  tau = sum_S [dH_com/dt + (c-p) x m(a-g)]
        - sum_contacts_in_S [M_reference + (reference-p) x F].
Moments are the proximal-on-distal resultant at that declared point in world
axes. All declared non-ground joints are included, including constrained/welded
joints; ground attachments are residual diagnostics, never effort terms. This
is a model-tree resultant prior, not muscle effort or joint contact loading.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .common import save_json, sha256
from .solver import cross_matrix
from .wrench import body_demands, shift_moment

DEFINITION = 'three_dimensional_net_joint_moment_child_subtree'


def descendants(parents):
    parents = np.asarray(parents)
    if parents.ndim != 1 or not np.issubdtype(parents.dtype, np.integer):
        raise ValueError('Each body must declare one integer tree parent (-1 for ground)')
    n = len(parents)
    if np.any(parents < -1) or np.any(parents >= n):
        raise ValueError('Tree parent out of range')
    membership = np.zeros((n, n), bool)
    for child in range(n):
        node = child; seen = set()
        while node != -1:
            if node in seen: raise ValueError('Closed/cyclic body graph is not a tree')
            seen.add(node); membership[node, child] = True; node = int(parents[node])
    return membership


@dataclass
class JointMomentMap:
    times: np.ndarray
    mapping: np.ndarray   # T,3J,6C; inputs per contact [F/BW,M/(BW*h)]
    offset: np.ndarray    # T,3J normalized by BW*h
    joint_names: list
    contact_ids: list
    contact_references: np.ndarray
    bw: float
    height: float
    metadata: dict

    def evaluate(self, series):
        series.validate()
        if not np.array_equal(self.times, series.times) or self.contact_ids != [c['id'] for c in series.contacts]:
            raise ValueError('Joint map contact identity or clock mismatch')
        if not (series.force_valid.all() and series.moment_valid.all()):
            raise ValueError('Missing contact wrench cannot become a zero joint moment')
        moment = shift_moment(series.force, series.moment, series.reference, self.contact_references)
        x = np.concatenate((series.force/self.bw, moment/(self.bw*self.height)), axis=2).reshape(len(self.times), -1)
        normalized = self.offset+np.einsum('tjk,tk->tj', self.mapping, x)
        return normalized.reshape(len(self.times), len(self.joint_names), 3)*self.bw*self.height

    def save(self, path):
        path = Path(path)
        if path.exists() or path.with_suffix('.json').exists():
            raise FileExistsError('Preserve joint map versions')
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, times=self.times, map=self.mapping, offset=self.offset,
            contact_references=self.contact_references, joint_names=np.array(self.joint_names),
            contact_ids=np.array(self.contact_ids), bw_N=self.bw, height_m=self.height)
        save_json(path.with_suffix('.json'), dict(schema='x-physical-joint-map-v1', definition=DEFINITION,
            metadata=self.metadata, arrays_sha256=sha256(path)))

    @classmethod
    def load(cls, path, reference_path, contact_path, bw, height):
        path = Path(path); meta = json.loads(path.with_suffix('.json').read_text())
        if meta.get('schema') != 'x-physical-joint-map-v1' or meta.get('definition') != DEFINITION or meta.get('arrays_sha256') != sha256(path):
            raise ValueError('Unverified physical joint map')
        for key, source in [('reference', reference_path), ('contacts', contact_path)]:
            if meta['metadata'].get(key+'_sha256') != sha256(source) or meta['metadata'].get(key+'_metadata_sha256') != sha256(Path(source).with_suffix('.json')):
                raise ValueError('Joint map source/reference binding mismatch')
        with np.load(path, allow_pickle=False) as data:
            if not np.isclose(data['bw_N'], bw, rtol=0, atol=1e-10) or not np.isclose(data['height_m'], height, rtol=0, atol=1e-10):
                raise ValueError('Joint map physical normalization mismatch')
            count=len(data['times']); nj=len(data['joint_names']); nc=len(data['contact_ids'])
            if data['map'].shape!=(count,3*nj,6*nc) or data['offset'].shape!=(count,3*nj) or data['contact_references'].shape!=(count,nc,3):
                raise ValueError('Physical joint map dimensions mismatch')
            if not all(np.isfinite(data[key]).all() for key in ('times','map','offset','contact_references')):
                raise ValueError('Physical joint map contains nonfinite values')
            return cls(data['times'], data['map'], data['offset'], data['joint_names'].tolist(),
                       data['contact_ids'].tolist(), data['contact_references'], bw, height, meta['metadata'])


def build(reference, contacts, bw, height, metadata=None, fixed_body_demands=None):
    if not np.isfinite([bw, height]).all() or min(bw, height) <= 0:
        raise ValueError('Independent positive BW and stature required')
    names = reference['body_names'].tolist(); n = len(names)
    parents = np.asarray(reference['body_parents']); subtree = descendants(parents)
    if len(parents) != n or len(set(names)) != n:
        raise ValueError('Body tree names mismatch')
    joint_names = reference['joint_names'].tolist()
    if len(joint_names) != n or len(set(joint_names)) != n:
        raise ValueError('One uniquely named joint per model body required')
    selected = np.flatnonzero(parents >= 0)
    if len(selected) == 0: raise ValueError('No internal joints for a joint-moment prior')
    times = reference['times']; count = len(times)
    points = reference['joint_child_points']
    if points.shape != (count,n,3) or not np.isfinite(points).all():
        raise ValueError('Every joint must declare its physical child-frame origin')
    if fixed_body_demands is None:
        body_force, spin = body_demands(**{k:reference[k] for k in ('times','centers','rotations','masses','inertias_body','gravity')})
    else:
        body_force,spin=map(np.asarray,fixed_body_demands)
        if body_force.shape!=(count,n,3) or spin.shape!=body_force.shape or not np.isfinite(body_force).all() or not np.isfinite(spin).all():
            raise ValueError('Full-record-derived body demands do not match this fixed reference interval')
    nc = len(contacts); mapping = np.zeros((count,3*len(selected),6*nc)); offset = np.empty((count,3*len(selected)))
    body_index = {name:i for i,name in enumerate(names)}
    for ci,c in enumerate(contacts):
        if c.description['body'] not in body_index: raise ValueError('Contact body absent from fixed model: '+c.description['body'])
        if c.reference.shape != (count,3) or not np.isfinite(c.reference).all():
            raise ValueError('Contact reference point missing')
    for ji,child in enumerate(selected):
        members = subtree[child]; p = points[:,child]
        moment = (spin[:,members]+np.cross(reference['centers'][:,members]-p[:,None],body_force[:,members])).sum(axis=1)
        offset[:,3*ji:3*ji+3] = moment/(bw*height)
        for ci,c in enumerate(contacts):
            if not members[body_index[c.description['body']]]: continue
            mapping[:,3*ji:3*ji+3,6*ci:6*ci+3] = -np.array([cross_matrix(v) for v in (c.reference-p)/height])
            mapping[:,3*ji:3*ji+3,6*ci+3:6*ci+6] = -np.eye(3)
    return JointMomentMap(times,mapping,offset,[joint_names[i] for i in selected],
        [c.description['id'] for c in contacts],np.stack([c.reference for c in contacts],axis=1),bw,height,
        dict(metadata or {}, definition=DEFINITION, point='child joint socket frame origin', axes='world',
             sign='proximal resultant on distal subtree', normalization='each Cartesian moment/(BW*height)',
             included_joints='all declared non-ground model-tree joints, including constrained/welded joints',
             excluded_root_joints=[joint_names[i] for i in np.flatnonzero(parents<0)],
             constraints='resultant across model subtree; no muscle/constraint-force decomposition',
             differentiation='shared body_demands; five-point polynomial differences at physical timestamps; no GT input'))
