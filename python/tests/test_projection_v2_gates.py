"""Versioned live gates: no held-out actor files are opened by these tests."""
import copy
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import pytest
from motiogen.evalkit.alignment.core import handoff_contract as h
from motiogen.evalkit.alignment.core._io import read,asset,write_new

ROOT=Path(__file__).resolve().parents[2]
CFG=ROOT/'config/evalkit_osim_alignment_v1'
OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_dev_actor_projection_pilot_v2')
ROWS=json.loads((CFG/'a_to_k_skeleton_contract_v1.json').read_text())['allowlist']
PILOTS=('bvh/AirplaneRiveting/S01','andy/2274')


@pytest.mark.parametrize('row',[r for r in ROWS if r['actor_id'] not in PILOTS],ids=lambda r:r['actor_id'])
def test_v2_rejects_other_development_and_heldout_before_actor_io(row,monkeypatch):
    monkeypatch.setattr(h,'authorize_source',lambda *a:pytest.fail('Actor evidence opened before scope decision'))
    reason='heldout_test_sealed' if row['partition']=='heldout_test' else 'target_not_ready'
    with pytest.raises(h.HandoffRejected,match=reason):
        h.request_actor(asset(CFG/'a_to_k_skeleton_contract_v2.json'),row['source_id'],row['actor_id'],row['motions'][0],actor_version='v2',solver_config=asset(OUT/'registration_v2.json'))


@pytest.mark.parametrize('actor',PILOTS)
def test_v1_stays_loadable_and_v2_has_independent_seven_hash_identity(actor,tmp_path):
    row=next(r for r in ROWS if r['actor_id']==actor)
    old=h.request_actor(asset(CFG/'a_to_k_skeleton_contract_v1.json'),row['source_id'],actor,row['motions'][0],actor_version='v1',
                        solver_config=asset(ROOT/'develop_logs/test_runs/20261128_dev_actor_projection_pilot/registration.json'))
    new=h.request_actor(asset(CFG/'a_to_k_skeleton_contract_v2.json'),row['source_id'],actor,row['motions'][-1],actor_version='v2',solver_config=asset(OUT/'registration_v2.json'))
    assert new.model.sha256==old.model.sha256
    assert new.mapping.sha256!=old.mapping.sha256 and new.cache_identity!=old.cache_identity
    assert new.actor_version=='v2' and new.admission.k2_0_scoped_allowed
    hashes=dict(zip(h.CACHE_FIELDS,[new.admission.actor_certificate.sha256,new.admission.m_a_native.sha256,new.model.sha256,new.attachment.sha256,new.mapping.sha256,new.admission.contract.sha256,new.solver_config.sha256]))
    assert new.cache_identity==h.cache_key(actor_id=actor,actor_version='v2',**hashes)
    for kind in ('symlink','hardlink'):
        alias=tmp_path/(kind+'.osim')
        if kind=='symlink':alias.symlink_to(new.model.path)
        else:alias.hardlink_to(new.model.path)
        with pytest.raises(h.HandoffRejected,match='immutable_output_alias'):new.check_output(alias)


def clone_target(tmp_path,change=None):
    contract=read(asset(CFG/'a_to_k_skeleton_contract_v2.json'));registry=read(contract['target_registry'])
    entry=next(r for r in registry['actors'] if r['actor_id']=='andy/2274');receipt=read(entry['receipt'])
    model=tmp_path/'model.osim';model.write_bytes(Path(receipt['m_k_actor']['path']).read_bytes())
    if change in ('unlock_subtalar','expand_domain','coupling'):
        tree=ET.parse(model)
        if change=='unlock_subtalar':tree.find('.//Coordinate[@name="subtalar_angle_l"]/locked').text='false'
        elif change=='expand_domain':tree.find('.//Coordinate[@name="knee_angle_l"]/range').text='0 3.14'
        else:tree.find('.//CoordinateCouplerConstraint').find('.//coefficients').text='2 0'
        tree.write(model,encoding='utf-8',xml_declaration=True)
    receipt['m_k_actor']=asset(model)
    for key in ('head_neck_attachment','mapping'):
        doc=read(receipt[key]);doc['m_k_actor']=receipt['m_k_actor'];receipt[key]=write_new(tmp_path/(key+'.json'),doc)
    entry['receipt']=write_new(tmp_path/'receipt.json',receipt)
    contract['target_registry']=write_new(tmp_path/'registry.json',registry)
    cref=write_new(tmp_path/'contract.json',contract)
    if change=='tamper_model':model.write_bytes(model.read_bytes()+b' ')
    if change=='tamper_head':Path(receipt['head_neck_attachment']['path']).write_text('{}')
    if change=='missing_mapping':Path(receipt['mapping']['path']).unlink()
    return cref


@pytest.mark.parametrize('change',['tamper_model','unlock_subtalar','expand_domain','coupling','tamper_head','missing_mapping'])
def test_v2_tampered_or_rehashed_forbidden_configuration_fails_closed(change,tmp_path):
    cref=clone_target(tmp_path,change);row=next(r for r in ROWS if r['actor_id']=='andy/2274')
    with pytest.raises(h.HandoffRejected):
        h.request_actor(cref,row['source_id'],row['actor_id'],row['motions'][0],actor_version='v2',solver_config=asset(OUT/'registration_v2.json'))


def test_disposable_clone_control_is_valid(tmp_path):
    cref=clone_target(tmp_path);row=next(r for r in ROWS if r['actor_id']=='andy/2274')
    assert h.request_actor(cref,row['source_id'],row['actor_id'],row['motions'][0],actor_version='v2',solver_config=asset(OUT/'registration_v2.json')).actor_version=='v2'


def test_task_denominators_are_unavailable_not_zero_exceedance():
    d=read(asset(OUT/'task_domain_screen_v2.json'));assert len(d['rows'])==6 and d['actual_task_files_read']==0
    for row in d['rows']:
        assert row['eligible_development_fixture_count']==0
        assert row['clips'] is None and row['frames'] is None and row['knee_over_140_fraction'] is None
