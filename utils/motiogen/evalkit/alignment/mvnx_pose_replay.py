"""Lossless native body-pose replay, separate from the fixed actor K model.

MVNX exports a position and orientation for every body. Their relative
translations are observed source state, not fitted actor geometry. This replay
keeps them explicit and does not certify physiological joint laxity or ROM.
"""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import numpy as np
from .artifacts import asset, verify_asset, write_new
from .articulated import NativeOSIM


def observed_translations(definition, rotations, positions):
    tree = definition['tree']; r = np.asarray(rotations, float); p = np.asarray(positions, float)
    if p.ndim != 3 or p.shape[1:] != (len(tree['names']), 3) or r.shape != p.shape[:2]+(3, 3):
        raise ValueError('Complete original body poses on the same clock required')
    if not np.isfinite(p).all() or not np.isfinite(r).all():
        raise ValueError('No source pose filling is permitted')
    if np.any(np.asarray(tree['child_connector_m']) != 0):
        raise ValueError('This replay requires the registered proximal source origins')
    offsets = np.asarray(tree['parent_connector_m']); result = np.empty_like(p)
    for i, parent in enumerate(tree['parents']):
        result[:, i] = p[:, i] if parent < 0 else (
            np.einsum('tji,tj->ti', r[:, parent], p[:, i]-p[:, parent])-offsets[i])
    return result


def compile_pose_replay(fixed_receipt, output):
    """Clone a frozen structure into a separately identified source replay OSIM."""
    import opensim as osim
    verify_asset(fixed_receipt['model'])
    if fixed_receipt.get('world_up') != 'Z' or fixed_receipt['geometry'].get('offset_frame', 'parent') != 'parent':
        raise ValueError('Explicit native Z-up parent-frame source convention required')
    if fixed_receipt.get('K_allowed'):
        raise ValueError('Do not modify a K-qualified model through a source replay API')
    output = Path(output)
    if output.exists() or output.with_suffix('.source.json').exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model = osim.Model(fixed_receipt['model']['path'])
    model.setName('native_source_pose_replay')
    geometry = fixed_receipt['geometry']; labels = deepcopy(fixed_receipt['coordinates'])
    joints = model.updJointSet()
    if joints.getSize() != len(geometry['names']):
        raise ValueError('Unexpected source tree')
    for i, name in enumerate(geometry['names']):
        if i == 0:
            continue
        joint = osim.CustomJoint.safeDownCast(joints.get(i))
        if joint is None:
            raise ValueError('Expected the registered native custom joint')
        transform = joint.updSpatialTransform()
        for k, axis in enumerate('xyz'):
            axis_label = name+'_observed_t'+axis
            names = osim.ArrayStr(); names.append(axis_label)
            component = transform.updTransformAxis(k+3)
            component.setCoordinateNames(names); component.set_function(osim.LinearFunction(1., 0.))
            labels[i].append(axis_label)
    model.finalizeFromProperties(); model.finalizeConnections(); model.initSystem()
    for i in range(model.getCoordinateSet().getSize()):
        c = model.updCoordinateSet().get(i)
        c.setDefaultClamped(False); c.setDefaultLocked(False)
    model.printToXML(str(output))
    receipt = deepcopy(fixed_receipt)
    receipt.update(schema='osim-native-observed-pose-replay-v1', model=asset(output), coordinates=labels,
        original_fixed_model=fixed_receipt['model'], source_replay_only=True,
        translation_provenance='Direct original body positions, expressed relative to frozen native parent frames; no optimization',
        physiological_translation_limits='unqualified; no bound inferred from motion extrema',
        source_joint_translation_is_actor_geometry=False,
        actor_A_qualified=False, K_allowed=False, K_used=False)
    write_new(output.with_suffix('.source.json'), receipt)
    return receipt


class ObservedPoseReplay(NativeOSIM):
    def __init__(self, receipt):
        if not receipt.get('source_replay_only') or receipt.get('K_allowed'):
            raise ValueError('This evaluator only accepts a source observation replay')
        super().__init__(receipt)
        self.observed = [[self.cs.get(n) for n in labels[3:]] for labels in receipt['coordinates']]
        if any(len(row) != 3 for row in self.observed):
            raise ValueError('Each original source body needs three observed position coordinates')

    def evaluate_observed(self, rotations_rad, translations_m):
        q, t = np.asarray(rotations_rad), np.asarray(translations_m)
        if q.shape != t.shape or q.ndim != 3 or q.shape[1:] != (len(self.names), 3):
            raise ValueError('Full original pose clocks must match')
        if not np.isfinite(t).all():
            raise ValueError('No source position filling')
        result = np.empty((len(q), len(self.names), 4, 4))
        for i in range(len(q)):
            for coordinates, values in zip(self.observed[1:], t[i, 1:]):
                for c, value in zip(coordinates, values):
                    c.setValue(self.state, float(value), False)
            result[i] = super().evaluate(q[i:i+1], t[i:i+1, 0])[0]
        return result
