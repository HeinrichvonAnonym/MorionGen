"""Fixed articulated representation models, calibrated across recording families.

These models preserve declared source kinematics, including shoulder girdle and
axial chains. Native coordinate charts are explicitly NOT physiological ROM.
Anatomical/ROM qualification is a separate mandatory actor-certificate field.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from .artifacts import asset, identity, verify_asset, write_new
from .transforms import errors, numerical_precision


@dataclass(frozen=True)
class FixedSkeleton:
    names: tuple[str, ...]
    parents: tuple[int, ...]
    offsets_m: np.ndarray
    orders: tuple[str, ...]

    def __post_init__(self):
        n = len(self.names)
        if n < 2 or len(set(self.names)) != n or len(self.parents) != n or len(self.orders) != n:
            raise ValueError('A named, unique, paired skeleton is required')
        if self.parents[0] != -1 or any(not 0 <= p < i for i, p in enumerate(self.parents[1:], 1)):
            raise ValueError('Exactly one root and a parent-before-child tree are required')
        if any(not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', s) for s in self.names):
            raise ValueError('Names must have unambiguous OpenSim component paths')
        offsets = np.array(self.offsets_m, dtype=float, copy=True)
        if offsets.shape != (n, 3) or not np.isfinite(offsets).all():
            raise ValueError('Finite fixed offsets are required')
        if not np.array_equal(offsets[0], np.zeros(3)):
            raise ValueError('Scene placement belongs to root coordinates, not frozen root geometry')
        if any(sorted(o) != ['X', 'Y', 'Z'] for o in self.orders):
            raise ValueError('Each source joint needs three distinct intrinsic rotation axes')
        offsets.flags.writeable = False
        object.__setattr__(self, 'offsets_m', offsets)

    def as_dict(self):
        return {'names': list(self.names), 'parents': list(self.parents),
                'offsets_m': self.offsets_m.tolist(), 'intrinsic_orders': list(self.orders)}

    @classmethod
    def from_dict(cls, value):
        return cls(tuple(value['names']), tuple(value['parents']), np.asarray(value['offsets_m']),
                   tuple(value['intrinsic_orders']))


def shared_geometry(recordings, position_bound_m):
    """Estimate one geometry from all calibration actions, giving actions equal weight.

    Full parent frames make local offsets directly observable. The inputs are
    native local translations, not positions obtained from a K pose fit. Report
    failure when one fixed offset cannot explain any recording; never silently
    split an actor into several identities or discard the discrepant recording.
    """
    if len(recordings) < 2 or len({r['family'] for r in recordings}) != len(recordings):
        raise ValueError('At least two distinct calibration recording families are required')
    if not np.isfinite(position_bound_m) or position_bound_m <= 0:
        raise ValueError('A preregistered finite positive precision bound is required')
    first = recordings[0]
    structure = (first['names'], first['parents'], first['orders'])
    arrays = []
    for row in recordings:
        if (row['names'], row['parents'], row['orders']) != structure:
            raise ValueError('One actor model cannot silently merge incompatible native topologies')
        local = np.array(row['local_positions_m'], dtype=float, copy=True)
        if local.ndim != 3 or local.shape[1:] != (len(first['names']), 3) or not len(local) or not np.isfinite(local).all():
            raise ValueError('Finite paired native local offsets required')
        local[:, 0] = 0  # Root translation is allowed scene placement, never a bone parameter.
        arrays.append(local)
    per_recording = np.stack([a.mean(0) for a in arrays])
    fixed = per_recording.mean(0)
    rows = []
    for record, values in zip(recordings, arrays):
        deviation = np.linalg.norm(values - fixed, axis=-1)
        rows.append({'recording_family': record['family'], 'frames': len(values),
                     'maximum_local_offset_error_m': float(deviation.max()),
                     'failed_parts': [n for n, error in zip(first['names'], deviation.max(0)) if error > position_bound_m],
                     'per_part_maximum_m': dict(zip(first['names'], deviation.max(0).tolist()))})
    skeleton = FixedSkeleton(tuple(first['names']), tuple(first['parents']), fixed, tuple(first['orders']))
    return skeleton, {'status': 'passed' if all(not r['failed_parts'] for r in rows) else 'failed',
                      'recordings': rows, 'position_bound_m': position_bound_m,
                      'weighting': 'equal recording families, then equal frames within each recording',
                      'identifiability': 'local offsets observed in declared complete native parent frames; no anatomical claim',
                      'reference_origin': 'native_serialized_local_translations', 'k_fit_used': False}


def compile_osim(skeleton, output, *, actor_id, geometry_evidence, diagnostic_candidate=False, world_up=None, offset_frame='parent', landmarks=None):
    """Compile actual fixed geometry into native OSIM bodies/joints, not an external FK."""
    import opensim as osim
    if offset_frame not in ('parent','child'):
        raise ValueError('A frozen parent- or child-frame offset convention is required')
    if not actor_id or (geometry_evidence['status'] != 'passed' and not diagnostic_candidate):
        raise ValueError('Actor identity and successful shared-geometry evidence are required')
    supplied = geometry_evidence.get('reference_origin') == 'frozen_native_asset'
    if supplied:
        if not actor_id.startswith('virtual/') or not geometry_evidence.get('assets'):
            raise ValueError('Supplied template geometry requires an explicit virtual actor and asset identity')
        for ref in geometry_evidence['assets']:
            verify_asset(ref)
    output = Path(output)
    if output.exists() or output.with_suffix('.actor.json').exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    osim.Logger.setLevelString('error')
    model = osim.Model(); model.setName('declared_actor_' + identity(actor_id)[:12])
    if world_up is not None:
        if world_up not in ('X','Y','Z'):raise ValueError('World up must be explicitly X, Y or Z')
        gravity=-9.80665*np.eye(3)['XYZ'.index(world_up)]
        model.setGravity(osim.Vec3(*gravity))
    bodies, coordinate_names = [], []
    for i, name in enumerate(skeleton.names):
        # Inertial placeholders make a valid kinematic OSIM system, but no load
        # or mass qualification is granted by a representation conversion.
        body = osim.Body(name, 1., osim.Vec3(0), osim.Inertia(1.))
        parent = model.getGround() if i == 0 else bodies[skeleton.parents[i]]
        st = osim.SpatialTransform()
        labels = []
        for k, axis_name in enumerate(skeleton.orders[i]):
            axis = st.updTransformAxis(k)
            axis.setAxis(osim.Vec3(*np.eye(3)['XYZ'.index(axis_name)]))
            label = f'{name}_r{k}'; names = osim.ArrayStr(); names.append(label)
            axis.setCoordinateNames(names); axis.set_function(osim.LinearFunction(1., 0.)); labels.append(label)
        for k, axis_name in enumerate('XYZ'):
            axis = st.updTransformAxis(k + 3); axis.setAxis(osim.Vec3(*np.eye(3)[k]))
            if i == 0:
                label = f'{name}_t{axis_name.lower()}'; names = osim.ArrayStr(); names.append(label)
                axis.setCoordinateNames(names); axis.set_function(osim.LinearFunction(1., 0.)); labels.append(label)
            else:
                axis.set_function(osim.Constant(0.))
        # HumanML rotates each incoming bone before adding it at its positional
        # parent. Its origin offset therefore belongs to the child frame. This
        # is a fixed source convention, never a pose-dependent body adjustment.
        parent_location=skeleton.offsets_m[i] if offset_frame=='parent' else np.zeros(3)
        child_location=np.zeros(3) if offset_frame=='parent' else -skeleton.offsets_m[i]
        joint = osim.CustomJoint('joint_' + name, parent, osim.Vec3(*parent_location), osim.Vec3(0),
                                 body, osim.Vec3(*child_location), osim.Vec3(0), st)
        model.addBody(body); model.addJoint(joint); bodies.append(body)
        coordinate_names.append(labels)
    landmark_bindings = {}
    for body_name, points in (landmarks or {}).items():
        if body_name not in skeleton.names:
            raise ValueError('A source landmark names an absent original body')
        body = bodies[skeleton.names.index(body_name)]
        for source_name, local in points.items():
            local = np.asarray(local, float)
            marker_name = body_name + '__' + source_name
            if (local.shape != (3,) or not np.isfinite(local).all() or not source_name
                    or marker_name in landmark_bindings):
                raise ValueError('Source landmark identities/coordinates must be finite and unambiguous')
            model.addMarker(osim.Marker(marker_name, body, osim.Vec3(*local)))
            landmark_bindings[marker_name] = {'body': body_name, 'source_name': source_name,
                                              'local_position_m': local.tolist()}
    model.finalizeConnections(); state = model.initSystem()
    for i in range(model.getCoordinateSet().getSize()):
        c = model.updCoordinateSet().get(i)
        # These are only finite numerical charts. Physical limits must be bound
        # separately before this model can be used by K or obtain actor A status.
        c.setRangeMin(-np.pi if int(c.getMotionType()) == 1 else -100.)
        c.setRangeMax(np.pi if int(c.getMotionType()) == 1 else 100.)
        c.setDefaultClamped(False); c.setDefaultLocked(False)
    model.printToXML(str(output))
    receipt = {'schema': 'osim-declared-articulated-actor-v1', 'actor_id': actor_id,
               'model': asset(output), 'geometry': skeleton.as_dict(), 'geometry_identity': identity(skeleton.as_dict()),
               'geometry_evidence': geometry_evidence, 'coordinates': coordinate_names,
               'diagnostic_candidate': diagnostic_candidate,
               'world_up':world_up,
               'world_up_provenance':'explicit source mapping contract' if world_up else 'not qualified by this receipt',
               'parameters': {'geometry': ('frozen native asset' if supplied else
                                            'shared serialized header declarations' if geometry_evidence.get('reference_origin') == 'shared_serialized_header_declarations'
                                            else 'shared source calibration'),
                              'joint_axes': 'source convention',
                              'inertial': 'placeholder; no load validity', 'physiological_ROM': 'pending',
                              'anatomical_centres': 'unverified; source node semantics only'},
               'kinematics_inside_OSIM': True, 'external_head_or_shoulder_FK': False,
               'actor_A_qualified': False, 'K_allowed': False}
    if landmarks is not None:
        receipt['landmarks'] = landmark_bindings
        receipt['landmark_scope'] = 'Literal source local points retained inside OSIM; no anatomical or load accuracy inferred'
    if offset_frame=='child':
        receipt['geometry']['offset_frame']='child'
        receipt['geometry_identity']=identity(receipt['geometry'])
    write_new(output.with_suffix('.actor.json'), receipt)
    return receipt


class NativeOSIM:
    """Evaluate serialized source coordinates in a frozen OSIM model; no optimization."""
    def __init__(self, receipt):
        import opensim as osim
        from .artifacts import verify_asset
        verify_asset(receipt['model'])
        self.receipt = receipt
        self.model = osim.Model(receipt['model']['path']); self.state = self.model.initSystem()
        self.names = list(receipt['geometry']['names'])
        self.cs = self.model.getCoordinateSet()
        self.rotations = [[self.cs.get(n) for n in labels[:3]] for labels in receipt['coordinates']]
        self.translations = [self.cs.get(n) for n in receipt['coordinates'][0][3:]]
        self.bodies = [self.model.getBodySet().get(n) for n in self.names]

    def evaluate(self, rotations_rad, root_translation_m, *, body_names=None):
        angles, root = np.asarray(rotations_rad), np.asarray(root_translation_m)
        if angles.ndim != 3 or angles.shape[1:] != (len(self.names), 3) or root.shape != (len(angles), 3):
            raise ValueError('Native rotation and root-translation clocks must match the frozen model')
        if not np.isfinite(angles).all() or not np.isfinite(root).all():
            raise ValueError('No filling missing source coordinates')
        selected = self.names if body_names is None else list(body_names)
        if not selected or len(set(selected)) != len(selected) or any(n not in self.names for n in selected):
            raise ValueError('Select distinct existing bodies; this does not change the model or its coordinates')
        bodies = [self.bodies[self.names.index(n)] for n in selected]
        result = np.tile(np.eye(4), (len(angles), len(bodies), 1, 1))
        for t, (q, p) in enumerate(zip(angles, root)):
            for coordinates, values in zip(self.rotations, q):
                for c, value in zip(coordinates, values): c.setValue(self.state, float(value), False)
            for c, value in zip(self.translations, p): c.setValue(self.state, float(value), False)
            self.model.realizePosition(self.state)
            for j, body in enumerate(bodies):
                frame = body.getTransformInGround(self.state)
                result[t, j, :3, :3] = [[frame.R().get(a, b) for b in range(3)] for a in range(3)]
                result[t, j, :3, 3] = [frame.p().get(a) for a in range(3)]
        return result


def assess_transfer(prediction, reference, names, precision):
    p, r = errors(prediction, reference, precision)
    return {'status': 'passed' if np.all(p <= precision.translation_m) and np.all(r <= precision.rotation_rad) else 'failed',
            'frames': len(p), 'translation_max_m': float(p.max()), 'rotation_max_rad': float(r.max()),
            'parts': {name: {'translation_max_m': float(p[:, i].max()), 'rotation_max_rad': float(r[:, i].max()),
                             'failed_frame_indices': np.flatnonzero((p[:, i] > precision.translation_m) | (r[:, i] > precision.rotation_rad)).tolist()}
                      for i, name in enumerate(names)}, 'precision': vars(precision),
            'claim': 'Representation kinematics only; common actor anatomical and ROM qualifications remain separate'}
