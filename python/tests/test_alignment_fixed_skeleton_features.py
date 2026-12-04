import copy
import json
from pathlib import Path
import numpy as np
import pytest
from motiogen.evalkit.alignment.articulated import FixedSkeleton
from motiogen.evalkit.alignment.fixed_skeleton_features import build_mapping, evaluate, rom_report
from motiogen.evalkit.alignment.fixed_feature_validation import validate, prescribed_states
from motiogen.evalkit.alignment.fixed_tree_ik import forward

ROOT=Path(__file__).resolve().parents[2]


def fixture(family):
    if family=='pig17':
        p=ROOT/'develop_logs/test_runs/20261127_andy_pig_kinematic/actor_2274_v3/andy_2274/calibration/calibration.json'
        c=json.loads(p.read_text());r=json.loads(Path(c['actor_receipt']['path']).read_text());sites=c['local_sites_m']
    else:
        i=json.loads((ROOT/'develop_logs/test_runs/20261125_osim_admitted_actors/models_v3/index.json').read_text())
        r=json.loads(Path(i['actors'][0]['receipt']['path']).read_text());sites=None
    sk=FixedSkeleton.from_dict(r['geometry']);return sk,build_mapping(sk,r['model'],family,sites),r


@pytest.mark.parametrize('family',['pig17','bvh65'])
def test_signed_zero_perturbations_and_native_fk(family):
    sk,m,r=fixture(family);result=validate(sk,m,r)
    assert result['status']=='passed',result
    assert result['case_count']>=60


@pytest.mark.parametrize('family',['pig17','bvh65'])
def test_axis_and_zero_corruption_is_detected(family):
    sk,m,r=fixture(family);local,cases=prescribed_states(sk,m)
    R,P=forward(sk,local,np.zeros((len(cases),3)))
    T=np.broadcast_to(np.eye(4),(*P.shape[:2],4,4)).copy();T[...,:3,:3]=R;T[...,:3,3]=P
    bad=copy.deepcopy(m);bad['features']['knee_l']['sign']*= -1
    values=evaluate(sk,T,bad)
    idx=next(i for i,c in enumerate(cases) if c['feature']=='knee_l' and c['expected_deg']==[30.])
    assert abs(values['knee_l'][idx,0]-30)>50
    bad=copy.deepcopy(m);bad['features']['ankle_r']['direction']=(-np.array(bad['features']['ankle_r']['direction'])).tolist()
    idx=next(i for i,c in enumerate(cases) if c['feature']=='ankle_r' and c['expected_deg']==[0.])
    assert abs(evaluate(sk,T,bad)['ankle_r'][idx,0])>179


def test_missing_ranges_and_subjoints_are_not_fabricated():
    sk,m,_=fixture('pig17');local,cases=prescribed_states(sk,m);R,P=forward(sk,local,np.zeros((len(cases),3)))
    T=np.broadcast_to(np.eye(4),(*P.shape[:2],4,4)).copy();T[...,:3,:3]=R;T[...,:3,3]=P
    c=json.loads((ROOT/'config/evalkit_actor_prior_v1/contracts/rajagopal_gold_v1.json').read_text())
    report=rom_report(evaluate(sk,T,m),m,c)
    assert report['features']['knee_l']['interval_deg']==c['rom']['features']['knee_l']['anatomical_interval_deg']
    for name in ('elbow_l','wrist_r','head_thorax'):
        assert report['features'][name]['status']=='reported_no_approved_range'
    assert len(m['unobservable'])==2
    for name in ('inertia_verified','force_eligible','anatomical_bone_truth','k2_0_allowed'):assert m[name] is False
