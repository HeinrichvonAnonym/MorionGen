#!/usr/bin/env python
"""Register and validate the bounded A-to-K handoff; never run actor fitting."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'utils'))
from motiogen.evalkit.alignment.core._io import asset, read, verify_asset, write_new
from motiogen.evalkit.alignment.core.handoff_contract import (
    FLAGS, CACHE_FIELDS, CANONICAL_BODIES, authorize_source, load_actor, HandoffRejected)
from motiogen.evalkit.alignment import baseline_binding

SOURCE = Path('/home/heinrich/MorionGen-k5-actor-prior')
CFG = ROOT/'config/evalkit_osim_alignment_v1'
OUT = ROOT/'develop_logs/test_runs/20261127_a_to_k_contract_and_baselines'
METHODS = ['ardy', 'chois', 'closd', 'dart', 'kimodo', 'primal', 'motionlcm', 'omnicontrol']


def environment():
    import numpy, scipy, opensim
    return {'python': sys.executable, 'python_version': sys.version,
            'platform': platform.platform(), 'opensim': opensim.GetVersionAndDate(),
            'numpy': numpy.__version__, 'scipy': scipy.__version__, 'device': 'CPU',
            'thread_limit': 1, 'environment_identity_preserved': True}


def preservation():
    frozen = json.loads((SOURCE/'develop_logs/test_runs/20261127_k5_core_consolidation/frozen_inputs.json').read_text())
    failures = []
    for ref in frozen['assets']:
        try:
            verify_asset(ref)
        except (OSError, ValueError):
            failures.append(ref)
    result = {'assets': len(frozen['assets']), 'unchanged': len(frozen['assets'])-len(failures),
              'failures': failures, 'reference': asset(SOURCE/'develop_logs/test_runs/20261127_k5_core_consolidation/frozen_inputs.json')}
    if failures:
        raise ValueError(result)
    return result


def register():
    OUT.mkdir(parents=True, exist_ok=False)
    os.chdir(OUT)
    expected = json.loads((SOURCE/'develop_logs/test_runs/20261127_k5_core_consolidation/environment.json').read_text())
    actual = environment()
    if expected != actual:
        raise ValueError({'expected': expected, 'actual': actual})
    write_new(OUT/'environment.json', actual)
    write_new(OUT/'preservation_before.json', preservation())
    protected = [Path('/home/heinrich/MorionGen')/p for p in
                 ['develop_rules.md', 'report_rules.md', 'plans/ActorPriorSubPlan.md', 'plans/KXAlignSubPlan.md']]
    write_new(OUT/'protected_workspace.json', {'documents': [asset(p) for p in protected],
        'source_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=SOURCE, text=True).strip(),
        'main_status': subprocess.check_output(['git', 'status', '--porcelain'], cwd=protected[0].parent, text=True),
        'main_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=protected[0].parent, text=True).strip(),
        'baseline_commit': '5dc2d3ffd4244d4d968911ac424bea76e621799a',
        'user_decisions': ['frozen originals preserved; dashboard evolves only in isolated worktree',
                           'source admission and frozen target readiness are separate gates']})
    allowed = []
    for source, path in [('collaborate_bvh', SOURCE/'develop_logs/test_runs/20261127_andy_bvh_closure/bvh_certificates_v1/index.json'),
                         ('andy_optical', SOURCE/'develop_logs/test_runs/20261127_andy_optical_certificates/index.json')]:
        index = read(asset(path))
        for row in index['actors']:
            if not row['passed']:
                continue
            c = read(row['certificate'])
            motions = (c['retained_motions'] if source == 'andy_optical' else
                       [r['member'] for r in read(c['binding']['source_validation'])['recordings']])
            allowed.append({'source_id': source, 'actor_id': row['actor_id'],
                'certificate': row['certificate'], 'gate': row['gate'], 'motions': motions,
                'quarantined_motions': c.get('quarantined_motions', [])})
    if len(allowed) != 25:
        raise ValueError('Expected exactly 25 certified source actors')
    registry = write_new(CFG/'k_actor_registry_v1.json', {'schema': 'a-to-k-target-registry-v1',
        'actors': [], 'state': 'not_projected', 'actor_projection_performed': False,
        'rule': 'One content-pinned receipt per source/actor/version; updates require a new reviewed contract identity'})
    base_contract = SOURCE/'config/evalkit_actor_prior_v1/contracts/rajagopal_base.json'
    base = read(asset(base_contract))['provenance']
    contract = {
        'schema': 'a-to-k-skeleton-contract-v1', 'baseline_commit': '5dc2d3f',
        'M_A_native': {'role': 'permanent independent source-native kinematic reference',
            'families': {'collaborate_bvh': '65-node zero-coupler tree', 'andy_optical': '17-segment PiG zero-coupler tree'},
            'future_native_trees': ['Han', 'OpenCap'], 'future_trees_currently_admitted': False,
            'read_only': True, 'K_outputs_as_A_reference': False},
        'target_family': 'RajagopalLaiUhlrich2023',
        'base_model': {'path': base['file'], 'sha256': base['sha256']},
        'model_contract': asset(base_contract), 'target_registry': registry,
        'target_definition': {'base_bodies': 22, 'base_coordinates': 39, 'head_neck': 'separate fixed hashed attachment',
            'MASI_36_body_32_coupler_forbidden': True, 'subtalar_and_MTP_locked': True,
            'knee_coupling': 'registered base only; no high-flexion extension'},
        'lifecycle': {'unit': 'source/actor/version', 'models_per_unit': 1,
            'calibration': 'registered calibration only, never each motion or representation',
            'immutable': ['bone lengths', 'joint centres', 'joint frames', 'ROM', 'locks', 'couplings', 'head/neck attachment'],
            'X_derivation': 'directly from the same frozen M_K_actor; no second retargeting',
            'in_place_model_overwrite': False, 'projection_executed_this_round': False},
        'canonical_bodies': list(CANONICAL_BODIES),
        'feature_policy': asset(SOURCE/'config/evalkit_osim_alignment_v1/fixed_skeleton_public_features_v1.json'),
        'canonical_readout': {'core_count_without_head': 14, 'with_head': 15,
            'approved_features': ['shoulder swing-twist', 'hip swing-twist', 'signed knee', 'single-foot compound ankle'],
            'report_only': ['elbow', 'head-thorax', 'wrist'],
            'reference_points': ['pelvis reference origin', 'left sole contact reference', 'right sole contact reference'],
            'reference_point_rule': 'explicit body/local point and provenance; unavailable points are unobservable',
            'mask': 'explicit per-channel per-DOF observability plus frame validity; never fill or score missing as zero',
            'physical_ROM_and_target_coordinate_limits': 'distinct content-pinned contracts'},
        'error_accounts': {
            'projection_background': {'route': 'undegraded A reference -> frozen M_K_actor',
                'status': 'not_run', 'causes': ['single torso', 'shoulder girdle simplification', 'knee coupling', 'locked subtalar'],
                'claim': 'empirical projection baseline; not a certified mathematical optimum/lower bound'},
            'representation_and_solver': {'route': 'R -> D(eight baselines) -> the same M_K_actor', 'status': 'not_run'},
            'pairing': ['source actor', 'original motion', 'same timestamps', 'same world/root convention',
                        'common observable DOFs and points', 'same frozen target'],
            'metrics': ['point Euclidean error', 'observable SO(3) error', 'public feature error',
                        'sole ground-height error', 'pelvis reference-point error'],
            'accounting': 'retain paired per-frame records and masks; report distributions separately; no subtraction of quantiles as attribution'},
        'world': {'up': 'Y', 'gravity_direction': [0, -1, 0], 'handedness': 'right', 'basis_change': 'root_left_multiply_only'},
        'cache_fields': list(CACHE_FIELDS),
        'gate_semantics': {'k2_0_scoped_allowed': 'source admission only, never target readiness or fit success',
            'target_model_ready': 'all target receipt/model/attachment/mapping/calibration/validation hashes checked',
            'all_unknown_sources': 'reject', 'ROM_frame_legality': 'separate from representation certificate'},
        'disposition': asset(SOURCE/'config/evalkit_osim_alignment_v1/andy_optical_disposition_v1.json'),
        'allowlist': allowed,
        'denied_actors': [{'source_id': 'andy_optical', 'actor_id': 'andy/'+a,
                          'reason': 'retained_A_FAIL' if a == '5124' else 'source_excluded'}
                         for a in ['5124', '909', '2193', '8524']],
        **FLAGS}
    contract_ref = write_new(CFG/'a_to_k_skeleton_contract_v1.json', contract)
    acceptance = write_new(CFG/'baseline_public_binding_acceptance_v1.json', {
        'schema': 'baseline-scoped-acceptance-v1', 'methods': METHODS,
        'required_binding_assets': ['model', 'actor_receipt', 'semantics', 'public_features', 'observability',
                                    'ROM_contract', 'ROM_sets', 'implementation_registration'],
        'checks': ['content_identity', 'source_native_fk', 'public_formula_probes', 'explicit_observability', 'approved_ROM_binding'],
        'formula_precision_deg': 1e-8, 'compiler_float64_position_and_matrix_limit': 1e-10,
        'required_false_flags': list(baseline_binding.FALSE_FLAGS),
        'scope': 'representation/channel bindings only; no natural actor correspondence or dynamics',
        'failure_policy': 'retain failed evaluation, issue no certificate',
        'numerical_precision': 'per-channel registered SDK dtype budgets; never residual-derived',
        'humanml': 'RIC and 6D codec gauges separate; unobservable anatomy is not zero error'})
    world = read(asset(SOURCE/'config/evalkit_osim_alignment_v1/world_v1.json'))
    cfg = {'methods': METHODS, 'precision': world['precision'], 'acceptance_contract': acceptance,
        'ROM_contract': asset(SOURCE/'config/evalkit_actor_prior_v1/contracts/rajagopal_gold_v1.json'),
        'world_registration': asset(SOURCE/'develop_logs/test_runs/20261125_osim_world/registration_v2.json'),
        'world_results': {m: asset(SOURCE/f'develop_logs/test_runs/20261125_osim_world/validation_v2/{m}/result.json') for m in METHODS},
        'humanml_native': {m: asset(SOURCE/f'develop_logs/test_runs/20261125_osim_humanml_rotations/native_v3_{m}/index.json')
                           for m in ['motionlcm', 'omnicontrol']},
        'humanml_model': asset(SOURCE/'develop_logs/test_runs/20261125_osim_humanml_target_source/model_v1/index.json'),
        'humanml_record_counts': {'motionlcm': 16, 'omnicontrol': 1}, 'no_regeneration': True}
    config_ref = write_new(CFG/'baseline_public_bindings_v1.json', cfg)
    write_new(OUT/'inputs.json', {'contract': contract_ref, 'baseline_config': config_ref,
                                 'original_frozen_assets': preservation()['reference']})
    print('Registered 25 source admissions and eight representations; target registry empty', flush=True)


def validate(run_name):
    folder = OUT/run_name
    folder.mkdir(exist_ok=False)
    os.chdir(folder)
    if environment() != read(asset(OUT/'environment.json')):
        raise ValueError('Registered Python/OpenSim environment changed')
    inputs = read(asset(OUT/'inputs.json'))
    paths = [*ROOT.joinpath('utils/motiogen/evalkit/alignment/core').glob('*.py'),
             ROOT/'utils/motiogen/evalkit/alignment/baseline_binding.py', Path(__file__),
             CFG/'active_architecture_v1.json']
    refs = []
    for p in paths:
        dest = folder/'implementation'/p.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, dest)
        refs.append({'source': asset(p), 'snapshot': asset(dest)})
    registration = write_new(folder/'registration.json', {'inputs': inputs, 'implementation': refs,
        'environment': asset(OUT/'environment.json'), 'IK_run': False, 'actor_projection_run': False,
        'baseline_generation_run': False, 'SDK_arrays_replayed': True, **FLAGS})
    baseline_index = baseline_binding.run(inputs['baseline_config'], registration, folder/'baselines')
    source = []; contract = read(inputs['contract'])
    for row in contract['allowlist']:
        a = authorize_source(inputs['contract'], row['source_id'], row['actor_id'], row['motions'][0])
        reason = None
        try:
            load_actor(a, actor_version='v1', solver_config=registration)
        except HandoffRejected as exc:
            reason = exc.reason
        if reason != 'target_not_ready':
            raise ValueError('No target model may be advertised as ready')
        source.append({'source_id': row['source_id'], 'actor_id': row['actor_id'],
                       'motions': row['motions'], 'quarantined_motions': row['quarantined_motions'],
                       'k2_0_scoped_allowed': True, 'target_model_ready': False, 'target_reason': reason})
    for pair in refs:
        verify_asset(pair['source'])
    summary = write_new(folder/'summary.json', {'registration': registration,
        'contract': inputs['contract'], 'baselines': baseline_index,
        'source_admissions': source, 'source_admitted_count': len(source), 'ready_target_count': 0,
        'denied_actors': contract['denied_actors'], 'preservation': preservation(), **FLAGS})
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=['register', 'validate'])
    p.add_argument('--run-name', default='validation_v1')
    args = p.parse_args()
    if args.phase == 'register':
        register()
    else:
        if Path(args.run_name).name != args.run_name:
            p.error('run-name must be a single directory name')
        validate(args.run_name)
