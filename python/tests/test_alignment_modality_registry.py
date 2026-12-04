from copy import deepcopy
import json
from pathlib import Path
import pytest
from motiogen.evalkit.alignment.artifacts import asset,write_new
from motiogen.evalkit.alignment.modality_registry import build,checked,contract
from motiogen.evalkit.alignment.round_gate import round_qualification_gate


def fixture(tmp_path,monkeypatch):
    root=Path(__file__).resolve().parents[2];policy=asset(root/'config/evalkit_osim_alignment_v1/modality_policy_v1.json')
    previous={'actor:andy/0':{'object_kind':'actor','actor_id':'andy/0','sources':['andy_optical','andy_xsens'],'model':None},
        'gold:andy_xsens':{'object_kind':'gold_aggregate','source':'andy_xsens'},
        'gold:orthoload':{'object_kind':'gold_aggregate','source':'orthoload'},
        'actor_catalog:orthoload':{'object_kind':'source_inventory','source':'orthoload'},
        'baseline:motionlcm':{'object_kind':'baseline_mapping','method':'motionlcm'}}
    monkeypatch.setattr('motiogen.evalkit.alignment.requirements.checked_requirements',lambda _:deepcopy(previous))
    records=[{'actor_id':'andy/'+str(a),'member':f'{a}/{m}'} for a in range(13) for m in range(15)]
    inputs={'previous_requirements':write_new(tmp_path/'old.json',{}),'policy':policy,
        'original_optical_inventory':write_new(tmp_path/'roster.json',{'records':records}),
        'protocol':write_new(tmp_path/'protocol.json',{'version':'v5'}),'optical_candidate_indexes':[]}
    return root,inputs


def test_split_reopens_complete_optical_roster_without_granting_old_IMU_model(tmp_path,monkeypatch):
    _,inputs=fixture(tmp_path,monkeypatch);value=build(inputs,tmp_path/'new');objects=checked(value)
    assert len([k for k in objects if k.startswith('actor:andy/') and k.endswith(':optical')])==13
    assert objects['actor:andy/0:imu']['participation']=='optional'
    assert objects['actor:andy/0:optical']['model'] is None
    assert objects['baseline:motionlcm']['participation']=='mandatory'
    assert not value['A_passed']
    wrong=deepcopy(value);del wrong['required_objects']['actor:andy/0:optical']
    with pytest.raises(ValueError):checked(wrong)


def test_optical_candidate_must_be_modality_independent(tmp_path,monkeypatch):
    _,inputs=fixture(tmp_path,monkeypatch);model=tmp_path/'model.osim';model.write_text('optical-only fixture')
    model=asset(model)
    for i,(modality,uses_imu) in enumerate([('imu',False),('optical',True)]):
        candidate=write_new(tmp_path/f'candidate{i}.json',{'natural_actor_id':'andy/0','modality':modality,
            'uses_IMU':uses_imu,'model':model})
        inputs['optical_candidate_indexes']=[write_new(tmp_path/f'index{i}.json',{'actors':[{'result':candidate}]})]
        with pytest.raises(ValueError):build(inputs,tmp_path/f'bad{i}')


def test_optional_IMU_does_not_remove_optical_or_baseline_obligations(tmp_path,monkeypatch):
    root,inputs=fixture(tmp_path,monkeypatch);objects=build(inputs,tmp_path/'new')['required_objects']
    scope=json.loads((root/'config/evalkit_osim_alignment_v1/round_scope_v1.json').read_text())
    scope['modality_policy']=inputs['policy'];scope['acceptance_threshold_changes']=True
    ref=write_new(tmp_path/'scope.json',scope);gate=round_qualification_gate(objects,{},ref)
    assert 'actor:andy/0:imu' in gate['optional_objects']
    assert 'actor:andy/0:optical' in gate['current_round_gate']['rows']
    assert 'baseline:motionlcm' in gate['current_round_gate']['rows']
    assert not gate['k2_0_allowed']
    objects['actor:andy/0:optical']['participation']='optional'
    with pytest.raises(ValueError):round_qualification_gate(objects,{},ref)


def test_optical_engineering_target_does_not_relax_deterministic_precision():
    rule={'reference_class':'deterministic','reference_origins':['known_state'],
          'rule':'Frozen floating and serialization bounds only'}
    binding={'object_kind':'baseline_mapping','object_id':'baseline:example','version':'frozen','source_precision_rule':rule}
    value=contract(binding,{'engineering_acceptance':{'position_p95_m':.005,'rotation_geodesic_p95_deg':1.}})
    assert value['engineering_acceptance'] is None
    assert value['checks']['source_precision_basis']==rule


def test_articulated_scope_has_no_cluster_gate_and_cannot_pass_pending_thresholds(tmp_path,monkeypatch):
    from motiogen.evalkit.alignment.certificates import certificate_issues
    root,inputs=fixture(tmp_path,monkeypatch)
    inputs['optical_workflow_policy']=asset(root/'config/evalkit_osim_alignment_v1/optical_articulated_policy_v1.json')
    value=build(inputs,tmp_path/'articulated');objects=checked(value)
    b=objects['actor:andy/0:optical'];c=json.loads(Path(b['acceptance_contract']['path']).read_text())
    assert c['engineering_acceptance'] is None
    assert c['rules']['global_articulated_OSIM_IK_required']
    assert not c['rules']['per_segment_independent_holdout_required']
    assert 'engineering_thresholds_not_user_confirmed' in certificate_issues(b,{
        'schema':'osim-alignment-certificate-v1','binding':b,'status':'passed','independent_validation':True})
    assert 'optical_workflow_policy' not in objects['baseline:motionlcm']


def test_stopped_cluster_candidates_cannot_be_reused_as_global_ik(tmp_path,monkeypatch):
    root,inputs=fixture(tmp_path,monkeypatch)
    inputs['optical_workflow_policy']=asset(root/'config/evalkit_osim_alignment_v1/optical_articulated_policy_v1.json')
    c=write_new(tmp_path/'cluster.json',{'natural_actor_id':'andy/0','modality':'optical','uses_IMU':False})
    inputs['optical_candidate_indexes']=[write_new(tmp_path/'clusters.json',{'actors':[{'result':c}]})]
    with pytest.raises(ValueError,match='Stopped cluster'):build(inputs,tmp_path/'bad')


def test_stopped_composite_model_cannot_bind_pig_policy(tmp_path,monkeypatch):
    root,inputs=fixture(tmp_path,monkeypatch)
    inputs['optical_workflow_policy']=asset(root/'config/evalkit_osim_alignment_v1/optical_articulated_policy_v2.json')
    c=write_new(tmp_path/'composite.json',{'natural_actor_id':'andy/0','modality':'optical','uses_IMU':False,
        'pose_solver':'global_articulated_OSIM_IK'})
    inputs['optical_candidate_indexes']=[write_new(tmp_path/'index.json',{'actors':[{'result':c}]})]
    with pytest.raises(ValueError,match='Stopped model family'):build(inputs,tmp_path/'bad')
