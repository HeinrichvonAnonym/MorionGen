"""Eight frozen native representations -> scoped public features (source adapter).

SDK arrays are existing independent evidence, verified by content. No generator,
historical runner, IK, model calibration or K fitting is imported or executed.
"""
from pathlib import Path
import numpy as np

from .core import osim_compiler as compiler, certification as cert, canonical_features as features
from .core._io import asset, read, verify_asset, write_new, DENIALS
from .humanml_actor import coordinates, bone_fk
from .humanml_rotations import decode_local, compose_bone_frames, native_roundoff_bound
from .point_sources import decode_humanml_ric

FALSE_FLAGS = dict(DENIALS, dynamics_model_derived=False, full_SE3_qualified=False,
                   all_motion_frames_ROM_qualified=False, natural_actor_compatibility_qualified=False)


def arrays(ref):
    verify_asset(ref)
    with np.load(ref['path'], allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def semantics(method, sk):
    """Named source correspondences; extra template nodes never become evidence."""
    nodes = {}; toes = {}; hands = {}
    if method in ('ardy', 'kimodo'):
        nodes.update(Pelvis='Hips', Thorax='Spine3' if method == 'ardy' else 'Chest', Head='Head')
        spine = 'Spine' if method == 'ardy' else 'Spine1'
        for s, side in [('L', 'Left'), ('R', 'Right')]:
            for part, suffix in [('UpperArm', 'Arm'), ('Forearm', 'ForeArm'), ('Hand', 'Hand'),
                                 ('Thigh', 'UpLeg' if method == 'ardy' else 'Leg'),
                                 ('Shank', 'Leg' if method == 'ardy' else 'Shin'), ('Foot', 'Foot')]:
                nodes[s+part] = side+suffix
            toes[s] = side+'ToeBase'
            hands[s] = side+('HandEnd' if method == 'ardy' else 'HandMiddle1')
    elif method == 'closd':
        nodes.update(Pelvis='Pelvis', Thorax='Chest', Head='Head'); spine = 'Torso'
        for s in ('L', 'R'):
            for part, suffix in [('UpperArm', 'Shoulder'), ('Forearm', 'Elbow'), ('Hand', 'Wrist'),
                                 ('Thigh', 'Hip'), ('Shank', 'Knee'), ('Foot', 'Ankle')]:
                nodes[s+part] = s+'_'+suffix
            toes[s], hands[s] = s+'_Toe', s+'_Hand'
    else:
        nodes.update(Pelvis='pelvis', Thorax='spine3', Head='head'); spine = 'spine1'
        for s, side in [('L', 'left'), ('R', 'right')]:
            for part, suffix in [('UpperArm', 'shoulder'), ('Forearm', 'elbow'), ('Hand', 'wrist'),
                                 ('Thigh', 'hip'), ('Shank', 'knee'), ('Foot', 'ankle')]:
                nodes[s+part] = side+'_'+suffix
            toes[s] = side+'_foot'
            if side+'_middle1' in sk.names:
                hands[s] = side+'_middle1'
    off = lambda n: sk.offsets_m[sk.names.index(n)]
    up = off(spine); up = up/np.linalg.norm(up)
    right = off(nodes['RThigh'])-off(nodes['LThigh'])
    anterior = np.cross(up, right); anterior /= np.linalg.norm(anterior)
    # Columns are anterior, superior, right, as in the frozen public charts.
    axial = np.column_stack((anterior, up, np.cross(anterior, up)))
    return dict(family=method, segments=nodes, axial_basis=axial.tolist(),
                foot_forward={s: off(n).tolist() for s, n in toes.items()},
                hand_down={s: off(n).tolist() for s, n in hands.items()},
                basis_provenance='declared local rest spine and hip sidedness; '+method,
                auxiliary_nodes=[n for n in sk.names if n not in nodes.values()])


def observability(method, semantic, mapping, position_names, rotation_names):
    humanml = method in ('motionlcm', 'omnicontrol')
    bodies = {}
    for name, source in semantic['segments'].items():
        bodies[name] = {'source_node': source, 'dofs':
            {**{k: 'observable' if source in position_names else 'unobservable' for k in ('tx', 'ty', 'tz')},
             **{k: 'observable' if source in rotation_names and not humanml else 'unobservable'
                for k in ('rx', 'ry', 'rz')}},
            'anatomical_bone_truth': False}
    feature_masks = {}
    for name, spec in mapping['features'].items():
        count = 3 if spec['kind'] in ('ball', 'relative_frame') else 2 if spec['kind'] == 'wrist_direction' else 1
        feature_masks[name] = {'components': ['derived_convention' if humanml else 'observable']*count,
            'approved_range': spec['approved_range'],
            'meaning': 'codec gauge formula only; no anatomical ROM classification' if humanml
                       else 'declared source tracking feature; not internal bone truth'}
    for name in ('wrist_l', 'wrist_r'):
        feature_masks.setdefault(name, {'components': ['unobservable']*2, 'approved_range': None,
                                        'meaning': 'no independent hand direction'})
    return {'schema': 'canonical-observability-v1', 'method': method, 'bodies': bodies,
        'features': feature_masks, 'missing_is_zero': False,
        'independent_subtalar': 'unobservable', 'independent_MTP': 'unobservable',
        'reference_points': {'pelvis': 'observed source origin, not measured bone centre',
                             'left_sole': 'unobservable', 'right_sole': 'unobservable'},
        'auxiliary_nodes': {n: {'independent_anatomical_observation': False,
                               'scope': 'source auxiliary/template node; no canonical grant'}
                            for n in semantic['auxiliary_nodes']},
        'rotation_6d': 'codec gauge only; terminal/axial/neck/wrist truth unobservable' if humanml else 'not_applicable',
        'scope': 'RIC positions and independent codec rotation feature channel, separately' if humanml
                 else 'native parameter FK and declared public feature/ROM formulas',
        'ROM_binding_scope': 'formula binding on codec frames only; anatomical components unobservable' if humanml
                             else 'approved shoulder/hip/knee/compound-ankle tracking feature binding',
        'grants': ['RIC_position_readout', 'rotation_6D_codec_operator', 'public_formula_binding_only'] if humanml
                  else ['native_parameter_FK', 'declared_public_features', 'available_ROM_binding'],
        **FALSE_FLAGS}


def _publish(out, method, cfg, registration, receipt_ref, semantic, mapping, obs, probes, replay,
             values, evidence, disclosures):
    model = read(receipt_ref)['model']
    sem_ref = write_new(out/'semantics.json', semantic)
    mapping_ref = write_new(out/'public_features.json', mapping)
    obs_ref = write_new(out/'observability.json', obs)
    probe_ref = write_new(out/'formula_probes.json', probes)
    replay_ref = write_new(out/'native_replay.json', replay)
    masked = features.masked_features(values, obs)
    coverage = {k: {'components': v['status'],
                    'valid_counts': None if v['valid'] is None else v['valid'].sum(0).tolist(),
                    'frames': len(next(iter(values.values())))} for k, v in masked.items()}
    coverage_ref = write_new(out/'readout_coverage.json', coverage)
    rom = read(cfg['ROM_contract'])
    rom_ref = {'path': rom['rom']['npz'], 'sha256': rom['rom']['npz_sha256']}
    verify_asset(rom_ref)
    if method in ('motionlcm', 'omnicontrol'):
        rom_result = {'status': 'scoped_formula_binding_only', 'features': coverage,
            'approved_sets': rom_ref, 'motion_ROM_classification': 'unobservable',
            'point_channel_replaced_by_rotation_FK': False, **FALSE_FLAGS}
    else:
        rom_result = cert.rom_report(values, mapping, rom)
    rom_result_ref = write_new(out/'rom_readout.json', rom_result)
    binding = {'method': method, 'acceptance_contract': cfg['acceptance_contract'],
        'model': model, 'actor_receipt': receipt_ref, 'semantics': sem_ref,
        'public_features': mapping_ref, 'observability': obs_ref, 'ROM_contract': cfg['ROM_contract'],
        'ROM_sets': rom_ref, 'implementation_registration': registration}
    checks = {'content_identity': True, 'source_native_fk': replay['passed'],
        'public_formula_probes': probes['status'] == 'passed'
             and max(probes['formula_max_error_deg'], probes['world_invariance_max_deg']) <= 1e-8,
        'explicit_observability': set(obs['bodies']) == set(semantic['segments'])
             and all(set(v['dofs']) == {'tx', 'ty', 'tz', 'rx', 'ry', 'rz'} for v in obs['bodies'].values()),
        'approved_ROM_binding': {k for k, v in mapping['features'].items() if v['approved_range']} ==
            {'shoulder_l', 'shoulder_r', 'hip_l', 'hip_r', 'knee_l', 'knee_r', 'ankle_l', 'ankle_r'}}
    check_evidence = {'content_identity': [registration, receipt_ref, *evidence],
        'source_native_fk': [replay_ref, *evidence], 'public_formula_probes': [probe_ref, mapping_ref],
        'explicit_observability': [obs_ref, coverage_ref],
        'approved_ROM_binding': [mapping_ref, cfg['ROM_contract'], rom_ref, rom_result_ref]}
    return cert.issue_representation(out, binding, dict(checks=checks, check_evidence=check_evidence, disclosures=disclosures,
        evidence=[probe_ref, replay_ref, coverage_ref, rom_result_ref, *evidence], **FALSE_FLAGS))


def run_rotational(method, cfg, registration, output):
    obj = next(o for o in read(cfg['world_registration'])['objects'] if o['method'] == method)
    old = read(cfg['world_results'][method]); receipt_ref = old['actor']; receipt = read(receipt_ref)
    sk = compiler.FixedSkeleton.from_dict(receipt['geometry'])
    semantic = semantics(method, sk); mapping = features.build_mapping(sk, receipt['model'], semantic)
    obs = observability(method, semantic, mapping, obj['position_names'], obj['rotation_names'])
    world = compiler.WorldMapping(obj['world']['source_up'], 'Y', np.asarray(obj['world']['world_basis_change']))
    checks = []; values = {}; evidence = [cfg['world_registration'], cfg['world_results'][method]]
    for fixture_ref in obj['fixtures']:
        fixture = read(fixture_ref); a = arrays(fixture['fixture'])
        for ref in fixture.get('loaded_sdk', []):
            verify_asset(ref)
        q, root = world.coordinates(a['angles_rad'], a['root_m'], sk.orders[0])
        if not np.array_equal(q[:, 1:], a['angles_rad'][:, 1:]):
            raise ValueError('World conversion changed local rotations')
        internal = compiler.check_native_fk(receipt, q, root)
        pred = compiler.evaluate_native(receipt, q, root)
        reference = np.tile(np.eye(4), pred.shape[:2]+(1, 1))
        reference[..., :3, :3] = a.get('native_rotations', a.get('rotations'))
        reference[..., :3, 3] = a.get('native_positions_m', a.get('positions_m'))
        reference = world.frames(reference)
        numeric = cfg['precision'][fixture['native']['dtype']]
        check = compiler.compare_native(pred, reference, sk.names, numeric)
        check.update(fixture=fixture_ref, compiler_fk=internal, dtype=fixture['native']['dtype'])
        if 'native_positions_m' in a:
            check['separate_point_channel_max_m'] = float(np.linalg.norm(
                reference[..., :3, 3][:, a['point_indices']]-world.points(a['positions_m']), axis=-1).max())
            values = cert.evaluate(sk, pred, mapping)
        checks.append(check); evidence.extend([fixture_ref, fixture['fixture'], *fixture.get('loaded_sdk', [])])
    probes = features.validate_mapping(sk, mapping, receipt)
    passed = all(c['status'] == 'passed' and c['compiler_fk']['status'] == 'passed' for c in checks)
    discrepancy = max(c.get('separate_point_channel_max_m', 0.) for c in checks)
    replay = {'passed': passed, 'checks': checks, 'world': world.as_dict(),
        'SDK_reference_mode': 'hash-verified frozen independent SDK arrays; SDK not rerun',
        'position_rotation_same_physical_frame_qualified': False}
    disclosures = {'separate_point_channel_max_m': discrepancy,
        'DART_dual_channel': method == 'dart',
        'point_channel_replaced_by_FK': False,
        'extra_nodes': 'template/auxiliary nodes confer no independent anatomical observation',
        'natural_actor_compatibility': 'not established', 'world': world.as_dict()}
    return _publish(output, method, cfg, registration, receipt_ref, semantic, mapping, obs,
                    probes, replay, values, evidence, disclosures)


def run_humanml(method, cfg, registration, output):
    index_ref = cfg['humanml_native'][method]; native = read(index_ref)
    for ref in native['native_implementation'].values():
        verify_asset(ref)
    old = read(cfg['humanml_model']); receipt_ref = old['actor']; receipt = read(receipt_ref)
    sk = compiler.FixedSkeleton.from_dict(receipt['geometry'])
    semantic = semantics(method, sk); mapping = features.build_mapping(sk, receipt['model'], semantic)
    obs = observability(method, semantic, mapping, sk.names, [])
    rows = []; all_values = {}; evidence = [index_ref, cfg['humanml_model'], *native['native_implementation'].values()]
    for row in native['rows']:
        a = arrays(row['fixture']); f = a['features']; evidence.append(row['fixture'])
        for name in ('raw', 'motion'):
            if name in row:
                verify_asset(row[name]); evidence.append(row[name])
        local = decode_local(f); frames = compose_bone_frames(local, native['orientation_parents'])
        local_bound, world_bound = native_roundoff_bound(f, native['orientation_parents'])
        dl = np.max(abs(local-a['native_local']), axis=(-1, -2))
        dw = np.max(abs(frames-a['native_bone_frames']), axis=(-1, -2))
        ric = decode_humanml_ric(f)
        # SDK RIC root integration is float32; reuse the registered input-derived bound.
        point_error = float(np.max(np.linalg.norm(ric-a['native_ric'], axis=-1)))
        numeric = cfg['precision']['float32']
        point_limit = compiler.numerical_precision(**numeric).translation_m
        q, root, bone_frames = coordinates(f, native['chains'])
        fk = compiler.check_native_fk(receipt, q, root)
        pred = compiler.evaluate_native(receipt, q, root)
        expected_points = bone_fk(bone_frames, root, sk.offsets_m, list(sk.parents))
        operator_error = float(np.max(abs(pred[..., :3, 3]-expected_points)))
        matrix_error = float(np.max(abs(pred[..., :3, :3]-bone_frames)))
        vals = cert.evaluate(sk, pred, mapping)
        for k, v in vals.items():
            all_values.setdefault(k, []).append(v)
        rows.append({'id': row['id'], 'frames': len(f),
            'passed': bool(np.all(dl <= local_bound) and np.all(dw <= world_bound)
                           and point_error <= point_limit and fk['status'] == 'passed'
                           and max(operator_error, matrix_error) <= 1e-10),
            'native_local_matrix_max': float(dl.max()), 'native_world_matrix_max': float(dw.max()),
            'maximum_native_bound_ratio': float(max((dl/local_bound).max(), (dw/world_bound).max())),
            'RIC_decoder_max_m': point_error, 'RIC_decoder_limit_m': point_limit,
            'native_FK': fk, 'operator_position_max_m': operator_error, 'operator_matrix_max': matrix_error,
            'RIC_vs_rotation_FK_max_m': float(np.max(np.linalg.norm(ric-pred[..., :3, 3], axis=-1))),
            'channels_merged': False})
    actual = [r for r in rows if r['id'] != 'known_numeric_states']
    if len(actual) != cfg['humanml_record_counts'][method]:
        raise ValueError('HumanML registered record denominator changed')
    values = {k: np.concatenate(v) for k, v in all_values.items()}
    probes = features.validate_mapping(sk, mapping, receipt)
    replay = {'passed': all(r['passed'] for r in rows), 'rows': rows,
        'actual_records': len(actual), 'known_state_records': len(rows)-len(actual),
        'world': {'source_up': 'Y', 'OSIM_up': 'Y', 'gravity_direction': [0, -1, 0]},
        'SDK_reference_mode': 'frozen independently generated SDK arrays, hashes checked',
        'rotation_reference': native['rotation_reference'], 'RIC_replaced_by_rotation_FK': False}
    disclosures = {'independent_anatomical_rotation': False, 'full_SE3_qualified': False,
        'rotation_reference': native['rotation_reference'],
        'neck_wrist_axial': 'unobservable anatomical rotations; codec gauges reported separately',
        'ROM': 'approved formulas bound to codec conventions only; no observed anatomical ROM claim',
        'point_only_legacy_demo': 'retains position-only scope; no rotation restoration',
        'RIC_vs_rotation_FK_max_m': max(r['RIC_vs_rotation_FK_max_m'] for r in actual),
        'actual_records': len(actual), 'point_channel_replaced_by_FK': False}
    return _publish(output, method, cfg, registration, receipt_ref, semantic, mapping, obs,
                    probes, replay, values, evidence, disclosures)


def run(config_ref, registration_ref, output):
    cfg = read(config_ref); output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for method in cfg['methods']:
        folder = output/method
        fn = run_humanml if method in ('motionlcm', 'omnicontrol') else run_rotational
        result = fn(method, cfg, registration_ref, folder)
        results.append(result)
        print(method, 'PASS' if result['passed'] else 'FAIL', flush=True)
    return write_new(output/'index.json', {'schema': 'baseline-scoped-bindings-index-v1',
        'methods': results, 'all_passed': all(r['passed'] for r in results),
        'registration': registration_ref, **FALSE_FLAGS})
