"""Content-bound KX1 metadata validation; no scientific pipeline imports."""
import hashlib
import json
import re
from pathlib import Path, PurePosixPath

STAGES = ('A_BVH', 'A_Andy', 'A_OpenCap', 'A_Han', 'A_GC', 'S6_16dev',
          'S7_v2', 'S8_prep', 'S8_stress', 'X3', 'X4_1', 'X4_v2', 'X4_v3', 'X4_2', 'X5')
SHA = re.compile(r'^[0-9a-f]{64}$')
COMMIT = re.compile(r'^[0-9a-f]{40}$')
LOAD_CLAIM = '基于标准 Rajagopal2023 模型的 evalkit 代理测得量'
DEV = frozenset(['bvh/AirplaneRiveting/S01','bvh/AirplaneRiveting/S02',
    *['bvh/LAB/'+s for s in ('S2','S4','S5','S6','S9','S10')],
    'bvh/MasticCultivation/S01','bvh/MasticCultivation/S02','bvh/SlikWeaving/S01',
    *['andy/'+s for s in ('2274','3327','5319','5521','8410')]])
HAN = frozenset('han/'+s for s in ('s001','s002','s004','s006'))
CONFIRMATION = frozenset(['opencap/subject'+s for s in ('3','4','5','9','10','11')]
    + ['grand_challenge/'+s for s in ('1','3','4','5','6')] + ['metadata/X5'])
METHODS = {'ardy','chois','closd','dart','kimodo','primal','motionlcm','omnicontrol'}
HELDOUT = frozenset(['bvh/Television_AssemblyPackaging/Packaging/'+s for s in ('S01','S02','S03')]
    + ['bvh/Television_AssemblyPackaging/Television_Assembly/'+s for s in ('S01','S02')]
    + ['andy/'+s for s in ('541','5535','9266','9875')])


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical_digest(value):
    return digest(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode())


def checked_bytes(ref, reader):
    if not SHA.fullmatch(ref.get('sha256', '')):
        raise ValueError('invalid_SHA256')
    raw = reader(ref)
    if digest(raw) != ref['sha256']:
        raise ValueError('frozen_content_changed: ' + ref.get('path', ref.get('repo_path', '?')))
    return raw


def validate_protocol(p):
    if p.get('schema') != 'kx2-blind-unsealing-protocol-v1':
        raise ValueError('protocol_schema')
    if p['status'] != 'SEALED_PENDING_USER_SIGNATURE' or p['execution_authorized'] is not False:
        raise ValueError('KX1_cannot_authorize_KX2')
    if p['approval']['required'] is not True or p['approval']['signature'] is not None:
        raise ValueError('unsigned_protocol_required')
    a, b = p['tracks']['A'], p['tracks']['B']
    if len(a['actors']) != 9 or set(a['actors']) != HELDOUT:
        raise ValueError('nine_K_actors_required')
    if sum(x.startswith('bvh/Television_AssemblyPackaging/') for x in a['actors']) != 5:
        raise ValueError('five_TV_actors_required')
    if {x for x in a['actors'] if x.startswith('andy/')} != {'andy/541', 'andy/5535', 'andy/9266', 'andy/9875'}:
        raise ValueError('four_Andy_actors_required')
    if b['actors'] != ['han/s003', 'han/s005', 'han/s007']:
        raise ValueError('three_Han_actors_required')
    if a['arms'] != ['B_fixed_template', 'C_frozen_actor'] or len(a['degradation_methods']) != 8 or set(a['degradation_methods']) != METHODS:
        raise ValueError('frozen_B_C_eight_degradations_required')
    required_a = {'F_minus_RK_RMS', 'standing_sole_height_RMS_P95', 'native_and_PCHIP_10kN_alert', 'OSIM_FK_roundtrip', 'convergence_and_failure_denominators'}
    required_b = {'MK_and_single_hop_MX', 'five_force_gates_fourway_ledger', 'RK_Xgold_closure_v2', 'frozen_J_and_L', 'FK_three_chains', 'floating_penetration_discrimination'}
    if set(a['outputs']) != required_a or set(b['steps']) != required_b:
        raise ValueError('blind_track_fields_incomplete')
    if p['preserved_seals']['benchmark_eight_baseline_task_rows'] != 'SEALED_AFTER_KX2':
        raise ValueError('Benchmark_must_remain_sealed')
    if p['single_attempt']['retune_from_blind_feedback'] is not False or p['single_attempt']['replace_failed_samples'] is not False:
        raise ValueError('no_blind_retuning_or_replacement')
    if p['single_attempt']['honest_FAIL_preserved'] is not True:
        raise ValueError('FAIL_ledger_required')
    if b['kernels'] != {'J': {'family': 'minimum_joint_moment_temporal', 'weight': 0.0001}, 'L': {'family': 'legacy', 'weight': 0.0}}:
        raise ValueError('frozen_J_L_mismatch')
    if p['scientific_invariants']['parameter_changes_after_unsealing'] is not False:
        raise ValueError('parameters_locked')
    inv=p['scientific_invariants']
    if (inv['knee_max_degrees'],inv['subtalar'],inv['f_floor_BW'],inv['mu'],inv['tau0_s']) != (140,'locked',.005,.8,.02):
        raise ValueError('scientific_invariants_changed')
    if inv['force_eligible'] is not False or inv['X_qualified'] is not False:
        raise ValueError('no_protocol_qualification_promotion')
    if b['defects_cm'] != [2,3,5] or b['residual_thresholds_BW'] != [.06,.42,.50] or b['geometry_penetration_threshold_m'] != .025:
        raise ValueError('defect_rules_changed')
    if len(b['force_gates']) != 5 or len(b['ledger']) != 4 or len(b['chains']) != 4:
        raise ValueError('Track_B_denominators_incomplete')
    if not p['frozen_dependencies'] or not all(SHA.fullmatch(r['sha256']) for r in p['frozen_dependencies']):
        raise ValueError('protocol_dependencies_not_bound')
    return True


def validate_manifest(m):
    if m.get('schema') != 'kx1-full-chain-freeze-manifest-v1':
        raise ValueError('freeze_schema')
    if tuple(r['id'] for r in m['stages']) != STAGES:
        raise ValueError('full_chain_stages_incomplete')
    if any(not COMMIT.fullmatch(r['commit']) for r in m['stages']):
        raise ValueError('full_commit_required')
    if m['state']['KX2'] != 'SEALED_PENDING_USER_SIGNATURE' or m['state']['heldout_reads'] != 0:
        raise ValueError('sealed_state_required')
    if m['state']['force_eligible'] is not False or m['state']['X_qualified'] is not False:
        raise ValueError('qualification_not_promoted')
    if m['claims']['load']['wording'] != LOAD_CLAIM:
        raise ValueError('load_proxy_wording_locked')
    if m['claims']['physics']['PHC_UHC']['status'] != 'REMOVED_AS_HUMAN_PHYSICS_JUDGE':
        raise ValueError('simulation_judge_not_removed')
    if m['kernels']['primary'] != {'id': 'J', 'family': 'minimum_joint_moment_temporal', 'weight': 0.0001}:
        raise ValueError('J_primary_required')
    if m['kernels']['control'] != {'id': 'L', 'family': 'legacy', 'weight': 0.0}:
        raise ValueError('L_control_required')
    if (m['kernels']['f_floor_BW'], m['kernels']['mu'], m['kernels']['tau0_s'], m['kernels']['output_postfilter_passes']) != (0.005, 0.8, 0.02, 0):
        raise ValueError('kernel_constants_changed')
    for group, count in (('M_K_dev', 16), ('M_K_Han_dev', 4), ('M_X_Han_dev', 4)):
        if len(m['models'][group]) != count or {r['actor'] for r in m['models'][group]} != (DEV if group=='M_K_dev' else HAN):
            raise ValueError('frozen_model_denominator: ' + group)
    refs = m['assets']
    ids = [r['id'] for r in refs]
    if len(ids) != len(set(ids)) or not refs:
        raise ValueError('unique_asset_ids_required')
    for r in refs:
        if not SHA.fullmatch(r['sha256']):
            raise ValueError('invalid_asset_digest')
        if r['kind'] == 'git':
            p = PurePosixPath(r['repo_path'])
            if p.is_absolute() or '..' in p.parts or not COMMIT.fullmatch(r['commit']):
                raise ValueError('invalid_git_binding')
        elif r['kind'] != 'frozen_asset' or Path(r['path']).suffix.lower() not in ('.json', '.md', '.osim'):
            raise ValueError('no_raw_payload_in_freeze')
        elif r.get('actor') not in DEV | HAN | CONFIRMATION:
            raise ValueError('actor_before_path_required')
    if not SHA.fullmatch(m['KX2_protocol']['sha256']):
        raise ValueError('protocol_SHA_required')
    for stage in m['stages']:
        if not {stage['accepted_evidence'],stage['display_evidence']} <= set(ids):
            raise ValueError('stage_evidence_missing')
    return True


def verify_manifest(m, reader, git_reader):
    """Rehash every listed asset; never follow references inside its contents."""
    validate_manifest(m)
    for ref in m['assets']:
        checked_bytes(ref, reader)
        if ref['kind'] == 'git' and digest(git_reader(ref['commit'], ref['repo_path'])) != ref['sha256']:
            raise ValueError('Git_commit_content_mismatch: ' + ref['id'])
    return {'verified_assets': len(m['assets']), 'asset_set_sha256': canonical_digest(m['assets']), 'raw_payloads_followed': 0}


def pointer(value, path):
    for key in path:
        value = value[key]
    return value


def verified_metrics(m, summaries):
    """A display value must equal the exact pointer in its hashed summary."""
    rows = []
    for r in m['metrics']:
        actual = pointer(summaries[r['source']], r['pointer'])
        if actual != r['value']:
            raise ValueError('metric_binding_changed: ' + r['id'])
        rows.append(dict(r))
    return rows
