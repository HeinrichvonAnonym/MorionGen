"""Source-neutral public feature construction, probes and masked readout.

Source adapters explicitly supply named segments and local directions. The
frozen public evaluator/ROM formulas are reused; no observed motion chooses
axes, zeros, ROM limits or anatomical identities.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from ..fixed_skeleton_features import long_basis, unit
from ..fixed_feature_validation import validate, prescribed_states
from ..fixed_tree_ik import forward, local_rotations, euler
from . import certification as cert
from . import osim_compiler as compiler


def build_mapping(skeleton, model, semantics):
    ids = {n: i for i, n in enumerate(skeleton.names)}
    nodes = semantics['segments']
    off = lambda n: skeleton.offsets_m[ids[n]]
    axial = np.asarray(semantics['axial_basis'], float)
    if not np.allclose(axial.T@axial, np.eye(3), atol=1e-12) or np.linalg.det(axial) < 0:
        raise ValueError('A declared right-handed orthonormal anatomical chart is required')
    features = {}
    for s, side in [('L', 'l'), ('R', 'r')]:
        arm, fore, hand, thigh, shank, foot = [nodes[s+n] for n in
            ('UpperArm', 'Forearm', 'Hand', 'Thigh', 'Shank', 'Foot')]
        for kind, chain, prox in [('shoulder', [arm, fore, hand], nodes['Thorax']),
                                  ('hip', [thigh, shank, foot], nodes['Pelvis'])]:
            features[kind+'_'+side] = dict(kind='ball', feature=kind, centres=chain,
                proximal=prox, basis=axial.tolist(), side=side, approved_range=kind)
        for kind, chain, sign in [('knee', [thigh, shank, foot], -1),
                                   ('elbow', [arm, fore, hand], 1)]:
            features[kind+'_'+side] = dict(kind='signed_hinge', centres=chain,
                proximal=chain[0], basis=long_basis(-off(chain[1]), axial[:, 0]).tolist(),
                sign=sign, zero='collinear long axes', approved_range='knee' if kind == 'knee' else None)
        features['ankle_'+side] = dict(kind='foot_pitch', proximal=shank, distal=foot,
            basis=long_basis(-off(foot), axial[:, 0]).tolist(),
            direction=unit(semantics['foot_forward'][s]).tolist(), approved_range='ankle',
            scope='single-foot compound tracking pitch, not independent subtalar or MTP')
        if s in semantics['hand_down']:
            features['wrist_'+side] = dict(kind='wrist_direction', proximal=fore, distal=hand,
                basis=long_basis(-off(hand), axial[:, 0]).tolist(),
                direction=unit(semantics['hand_down'][s]).tolist(), radial_sign=-1 if side == 'l' else 1,
                approved_range=None)
    features['head_thorax'] = dict(kind='relative_frame', proximal=nodes['Thorax'], distal=nodes['Head'],
        basis=axial.tolist(), distal_basis=axial.tolist(), approved_range=None)
    return {'schema': 'fixed-skeleton-public-features-v1', 'model': model,
            'family': semantics['family'], 'features': features,
            'canonical_segments': nodes, 'source_basis': semantics['basis_provenance'],
            'unobservable': ['independent subtalar', 'independent first MTP'],
            'axis_source': 'frozen source rest geometry; never fitted motion',
            'anatomical_bone_truth': False}


def validate_mapping(sk, mapping, receipt):
    if receipt['geometry'].get('offset_frame', 'parent') == 'parent':
        return validate(sk, mapping, receipt)
    # The frozen formula probes assume parent-offset trees. For a declared
    # child-offset tree, the same analytical vector construction must drive the
    # child frame of each edge instead. Do not substitute a parent-offset actor.
    local, cases = prescribed_states(sk, mapping)
    world, _ = forward(sk, local, np.zeros((len(local), 3)))
    ids = {n: i for i, n in enumerate(sk.names)}
    for i, case in enumerate(cases):
        spec = mapping['features'][case['feature']]
        if spec['kind'] in ('ball', 'signed_hinge'):
            a, b, c = [ids[n] for n in spec['centres']]
            upper, lower = world[i, a].copy(), world[i, b].copy()
            world[i, a] = np.eye(3)
            world[i, b], world[i, c] = upper, lower
    local = local_rotations(sk, world)
    q = euler(sk, local); root = np.tile([.25, 1.2, -.35], (len(q), 1))
    fk = compiler.check_native_fk(receipt, q, root)
    T = compiler.evaluate_native(receipt, q, root)
    values = cert.evaluate(sk, T, mapping)
    G = Rotation.from_rotvec([.3, -.4, .2]).as_matrix()
    moved = T.copy(); moved[..., :3, :3] = G@T[..., :3, :3]
    moved[..., :3, 3] = np.einsum('ij,tkj->tki', G, T[..., :3, 3])+[4., -2., 3.]
    other = cert.evaluate(sk, moved, mapping)
    rows = []
    for i, case in enumerate(cases):
        v = values[case['feature']][i]
        delta = (v-case['expected_deg']+180)%360-180
        rows.append(dict(case, actual_deg=v.tolist(), error_max_deg=float(np.max(abs(delta)))))
    err = max(r['error_max_deg'] for r in rows)
    invariant = max(float(np.max(abs((other[c['feature']][i]-values[c['feature']][i]+180)%360-180)))
                    for i, c in enumerate(cases))
    return {'status': 'passed' if max(err, invariant) <= 1e-8 and fk['status'] == 'passed' else 'failed',
            'cases': rows, 'case_count': len(rows), 'formula_max_error_deg': err,
            'world_invariance_max_deg': invariant, 'native_FK_position_max_m': fk['native_FK_position_max_m'],
            'native_FK_matrix_max': fk['native_FK_matrix_max'], 'offset_frame': 'child',
            'out_of_ROM_states_are_intentional': True, 'K_fit_used': False}


def masked_features(values, observability):
    """Return values AND masks; unobservable/codec-only DOFs cannot score zero."""
    result = {}
    for name, spec in observability['features'].items():
        if name not in values:
            if any(s == 'observable' for s in spec['components']):
                raise ValueError('Promised feature absent: '+name)
            result[name] = {'values': None, 'valid': None, 'status': spec['components']}
            continue
        raw = np.asarray(values[name], float)
        visible = np.asarray([s == 'observable' for s in spec['components']])
        if raw.ndim != 2 or raw.shape[1] != len(visible):
            raise ValueError('Explicit per-DOF feature mask shape mismatch')
        valid = np.isfinite(raw) & visible
        result[name] = {'values': np.where(valid, raw, np.nan), 'valid': valid,
                        'status': spec['components']}
    return result
