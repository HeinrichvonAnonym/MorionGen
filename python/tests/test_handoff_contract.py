"""A source admission is not target readiness; exercise actual frozen evidence."""
import copy
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

import pytest

from motiogen.evalkit.alignment.core._io import asset, read, write_new
from motiogen.evalkit.alignment.core import handoff_contract as handoff

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT/'config/evalkit_osim_alignment_v1/a_to_k_skeleton_contract_v1.json'
DOC = json.loads(CONTRACT.read_text())


@pytest.mark.parametrize('row', DOC['allowlist'], ids=lambda r: r['actor_id'])
def test_all_25_certified_actors_admitted_but_no_target_model(row):
    a = handoff.authorize_source(asset(CONTRACT), row['source_id'], row['actor_id'], row['motions'][0])
    assert a.k2_0_scoped_allowed
    with pytest.raises(handoff.HandoffRejected, match='target_not_ready'):
        handoff.load_actor(a, actor_version='v1', solver_config=asset(CONTRACT))


@pytest.mark.parametrize('row', DOC['allowlist'], ids=lambda r: r['actor_id'])
def test_every_registered_motion_and_unknown_identity(row):
    ref = asset(CONTRACT)
    assert len(row['motions']) == len(set(row['motions']))
    for motion in row['motions']:
        assert handoff.authorize_source(ref, row['source_id'], row['actor_id'], motion).k2_0_scoped_allowed
    for source, actor, motion in [(row['source_id'], 'unknown', row['motions'][0]),
                                 (row['source_id'], row['actor_id'], 'unregistered'),
                                 ('andy_optical' if row['source_id'] == 'collaborate_bvh' else 'collaborate_bvh',
                                  row['actor_id'], row['motions'][0])]:
        with pytest.raises(handoff.HandoffRejected):
            handoff.authorize_source(ref, source, actor, motion)


def test_cache_identity_binds_actor_and_version():
    hashes = dict.fromkeys(handoff.CACHE_FIELDS, 'a'*64)
    keys = {handoff.cache_key(actor_id=a, actor_version=v, **hashes)
            for a, v in [('andy/2274','v1'), ('andy/3327','v1'), ('andy/2274','v2')]}
    assert len(keys) == 3


@pytest.mark.parametrize('actor,reason', [('5124', 'retained_A_FAIL'), ('909', 'source_excluded'),
                                        ('2193', 'source_excluded'), ('8524', 'source_excluded')])
def test_retained_fail_and_source_exclusion_cannot_inherit_qualification(actor, reason):
    with pytest.raises(handoff.HandoffRejected, match=reason):
        handoff.authorize_source(asset(CONTRACT), 'andy_optical', 'andy/'+actor, 'S1T1')


@pytest.mark.parametrize('source', ['han_optical', 'han_native_osim', 'opencap_optical',
                                  'opencap_osim', 'grouvel_optical', 'laas_optical', 'andy_xsens', 'unknown'])
def test_every_uncertified_source_fails_closed(source):
    with pytest.raises(handoff.HandoffRejected, match='uncertified_source_or_actor'):
        handoff.authorize_source(asset(CONTRACT), source, 'andy/2274', 'S1T1')


def test_5319_only_fourteen_enumerated_motions():
    row = next(r for r in DOC['allowlist'] if r['actor_id'] == 'andy/5319')
    assert len(row['motions']) == 14
    for motion in row['motions']:
        assert handoff.authorize_source(asset(CONTRACT), 'andy_optical', 'andy/5319', motion).k2_0_scoped_allowed
    for motion, reason in [('S2T2', 'quarantined_motion'), ('S99T1', 'unregistered_motion'),
                           ('../S2T1', 'unregistered_motion'), ('', 'unregistered_motion')]:
        with pytest.raises(handoff.HandoffRejected, match=reason):
            handoff.authorize_source(asset(CONTRACT), 'andy_optical', 'andy/5319', motion)


@pytest.mark.parametrize('field', handoff.CACHE_FIELDS)
def test_each_required_hash_invalidates_cache(field):
    hashes = dict.fromkeys(handoff.CACHE_FIELDS, 'a'*64)
    before = handoff.cache_key(actor_id='andy/2274', actor_version='v1', **hashes)
    hashes[field] = 'b'*64
    assert before != handoff.cache_key(actor_id='andy/2274', actor_version='v1', **hashes)
    del hashes[field]
    with pytest.raises(handoff.HandoffRejected, match='incomplete_cache_identity'):
        handoff.cache_key(actor_id='andy/2274', actor_version='v1', **hashes)


def test_contract_pin_cannot_be_replaced_by_self_asserted_boolean(tmp_path):
    doc = copy.deepcopy(DOC)
    p = tmp_path/'contract.json'; p.write_text(json.dumps(doc)); ref = asset(p)
    doc['allowlist'].append(dict(doc['allowlist'][0], actor_id='andy/5124'))
    p.write_text(json.dumps(doc))
    with pytest.raises(handoff.HandoffRejected, match='contract_identity_or_schema'):
        handoff.load_contract(ref)


@pytest.mark.parametrize('field', ['certificate', 'gate'])
def test_mutated_source_files_are_rejected(tmp_path, field):
    doc = copy.deepcopy(DOC); row = doc['allowlist'][0]
    original = Path(row[field]['path'])
    p = tmp_path/original.name; p.write_bytes(original.read_bytes()); row[field] = asset(p)
    cref = write_new(tmp_path/'contract.json', doc)
    p.write_bytes(p.read_bytes()+b' ')
    with pytest.raises(handoff.HandoffRejected, match='source_evidence_invalid'):
        handoff.authorize_source(cref, row['source_id'], row['actor_id'], row['motions'][0])


@pytest.mark.parametrize('source', ['collaborate_bvh', 'andy_optical'])
@pytest.mark.parametrize('missing', [False, True])
def test_nested_frozen_probe_reference_is_checked_before_admission(tmp_path, source, missing):
    doc = copy.deepcopy(DOC); row = next(r for r in doc['allowlist'] if r['source_id'] == source)
    certificate = read(row['certificate'])
    proof = read(next(iter(certificate['checks'].values()))['asset'])
    probe = tmp_path/'probes.json'; probe.write_bytes(Path(proof['feature_probes']['path']).read_bytes())
    proof['feature_probes'] = asset(probe)
    proof_ref = write_new(tmp_path/'proof.json', proof)
    for check in certificate['checks'].values(): check['asset'] = proof_ref
    row['certificate'] = write_new(tmp_path/'certificate.json', certificate)
    gate = read(row['gate']); gate['certificate'] = row['certificate']
    row['gate'] = write_new(tmp_path/'gate.json', gate)
    cref = write_new(tmp_path/'contract.json', doc)
    assert handoff.authorize_source(cref, source, row['actor_id'], row['motions'][0]).k2_0_scoped_allowed
    if missing: probe.unlink()
    else: probe.write_bytes(probe.read_bytes()+b' ')
    with pytest.raises(handoff.HandoffRejected, match='source_evidence_invalid'):
        handoff.authorize_source(cref, source, row['actor_id'], row['motions'][0])


def target_fixture(tmp_path, *, mutation=None):
    """Synthetic receipt mechanics, explicitly NOT a calibrated actor asset."""
    doc = copy.deepcopy(DOC)
    row = next(r for r in doc['allowlist'] if r['actor_id'] == 'andy/2274')
    c = read(row['certificate']); base = read(doc['model_contract'])
    tree = ET.parse(doc['base_model']['path'])
    for coordinate in tree.getroot().iter('Coordinate'):
        spec = base['coordinates'][coordinate.get('name')]
        for key in ('range', 'locked', 'clamped', 'prescribed', 'default_value'):
            v = spec[key]; element = coordinate.find(key)
            if element is None:
                element = ET.SubElement(coordinate, key)
            element.text = ' '.join(map(str, v)) if isinstance(v, list) else str(v).lower()
    model_path = tmp_path/'synthetic_model.osim'; tree.write(model_path)
    model = asset(model_path)
    evidence = write_new(tmp_path/'synthetic_evidence.json', {'fixture_only': True})
    attachment = write_new(tmp_path/'attachment.json', {'schema': 'head-neck-attachment-v1', 'actor_id': row['actor_id'], 'version': 'test-v1',
        'm_k_actor': model, 'fixed': True, 'estimated_per_motion': False,
        'parameters': {'thorax_to_neck': np.eye(4).tolist(), 'neck_to_head': np.eye(4).tolist()},
        'provenance': 'synthetic test fixture only'})
    body_map = {'Pelvis': 'pelvis', 'Thorax': 'torso', 'Head': 'attachment:head'}
    for s, side in [('L','l'), ('R','r')]:
        body_map.update({s+k: v+'_'+side for k,v in [('UpperArm','humerus'),('Forearm','radius'),
            ('Hand','hand'),('Thigh','femur'),('Shank','tibia'),('Foot','calcn')]})
    mapping = write_new(tmp_path/'mapping.json', {'schema': 'canonical-target-mapping-v1', 'actor_id': row['actor_id'], 'm_k_actor': model,
        'canonical_bodies': list(handoff.CANONICAL_BODIES),
        'segments': {b: {'body': body_map[b], 'local_frame': np.eye(4).tolist()} for b in handoff.CANONICAL_BODIES},
        'dof_observability': {b: {d: 'unobservable' for d in ('tx', 'ty', 'tz', 'rx', 'ry', 'rz')}
                              for b in handoff.CANONICAL_BODIES},
        'reference_points': {'pelvis': {'body': 'pelvis', 'local_m': [0, 0, 0], 'provenance': 'synthetic'},
                             'left_sole': {'status': 'unobservable'}, 'right_sole': {'status': 'unobservable'}}})
    receipt = {'schema': 'a-to-k-frozen-actor-v1', 'source_id': row['source_id'], 'actor_id': row['actor_id'],
        'version': 'test-v1', 'target_family': doc['target_family'], 'base_model': doc['base_model'],
        'model_contract': doc['model_contract'], 'actor_certificate': row['certificate'],
        'm_a_native': c['binding']['model'], 'm_k_actor': model, 'head_neck_attachment': attachment,
        'mapping': mapping, 'calibration_only': True, 'frozen': True,
        'calibration_evidence': [evidence], 'independent_validation': [evidence],
        'fixed_configuration_sha256': handoff.target_fingerprint(model_path), **handoff.FLAGS}
    if mutation:
        mutation(receipt, model_path)
    ref = write_new(tmp_path/'target.json', receipt)
    doc['target_registry'] = write_new(tmp_path/'registry.json', {'actors': [{'source_id': row['source_id'],
        'actor_id': row['actor_id'], 'version': 'test-v1', 'receipt': ref}]})
    cref = write_new(tmp_path/'contract.json', doc)
    a = handoff.authorize_source(cref, row['source_id'], row['actor_id'], row['motions'][0])
    return a, evidence, model_path


def test_valid_synthetic_target_readonly_handle_and_output_aliases(tmp_path):
    a, solver, path = target_fixture(tmp_path)
    target = handoff.load_actor(a, actor_version='test-v1', solver_config=solver)
    with handoff.readonly_actor(target, output_paths=[tmp_path/'new_coordinates.mot']):
        assert target.model.sha256 == asset(path)['sha256']
    symbolic = tmp_path/'symbolic.osim'; symbolic.symlink_to(path)
    hard = tmp_path/'hard.osim'; os.link(path, hard)
    for alias in [path, symbolic, hard]:
        with pytest.raises(handoff.HandoffRejected, match='immutable_output_alias'):
            with handoff.readonly_actor(target, output_paths=[alias]):
                pytest.fail('No write may begin')
    with pytest.raises(ValueError, match='Frozen asset identity changed'):
        with handoff.readonly_actor(target):
            path.write_bytes(path.read_bytes()+b' ')


@pytest.mark.parametrize('change', ['attachment', 'actor', 'family', 'force', 'calibration', 'range', 'coupler', 'geometry'])
def test_target_and_attachment_cannot_be_silently_substituted(tmp_path, change):
    def mutate(r, path):
        if change == 'attachment':
            del r['head_neck_attachment']
        elif change == 'actor':
            r['actor_id'] = 'andy/5124'
        elif change == 'family':
            r['target_family'] = 'MASI_36_body'
        elif change == 'force':
            r['force_eligible'] = True
        elif change == 'calibration':
            r['calibration_evidence'] = []
        else:
            tree = ET.parse(path)
            if change == 'range':
                tree.find('.//Coordinate[@name="subtalar_angle_l"]/locked').text = 'false'
            elif change == 'coupler':
                tree.find('.//CoordinateCouplerConstraint//coefficients').text = '2 0'
            else:
                tree.find('.//PhysicalOffsetFrame/translation').text = '0 1 0'
            tree.write(path)  # The pre-existing registration remains pinned.
    a, solver, _ = target_fixture(tmp_path, mutation=mutate)
    with pytest.raises(handoff.HandoffRejected):
        handoff.load_actor(a, actor_version='test-v1', solver_config=solver)


@pytest.mark.parametrize('change', ['locked', 'coupler', 'attachment_frame', 'mapping_identity', 'DOF_mask'])
def test_rehashed_assets_still_require_the_registered_domain_and_mapping(tmp_path, change):
    def mutate(r, path):
        if change in ('locked', 'coupler'):
            tree = ET.parse(path)
            if change == 'locked':
                tree.find('.//Coordinate[@name="subtalar_angle_l"]/locked').text = 'false'
            else:
                tree.find('.//CoordinateCouplerConstraint//coefficients').text = '2 0'
            tree.write(path)
            r['m_k_actor'] = asset(path)
            r['fixed_configuration_sha256'] = handoff.target_fingerprint(path)
        for field in ('head_neck_attachment', 'mapping'):
            value = read(r[field]); value['m_k_actor'] = r['m_k_actor']
            if field == 'head_neck_attachment' and change == 'attachment_frame':
                value['parameters']['neck_to_head'][0][0] = 2.
            if field == 'mapping' and change == 'mapping_identity':
                value['m_k_actor'] = r['m_a_native']
            if field == 'mapping' and change == 'DOF_mask':
                del value['dof_observability']['Head']['rz']
            p = Path(r[field]['path']); p.write_text(json.dumps(value)); r[field] = asset(p)
    a, solver, _ = target_fixture(tmp_path, mutation=mutate)
    with pytest.raises(handoff.HandoffRejected):
        handoff.load_actor(a, actor_version='test-v1', solver_config=solver)
