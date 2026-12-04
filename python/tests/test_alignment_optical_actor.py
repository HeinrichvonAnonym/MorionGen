import json
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment.artifacts import asset,write_new
from motiogen.evalkit.alignment.optical_actor import freeze_actor,evaluate_record,implementation_probe,check_distribution,make_adapter,part_status,update_gauges


def fixture(tmp_path):
    names=['a','b','c','d','e','f','g','h'];local=np.array([[0,0,0],[.2,0,0],[0,.25,0],[.1,.12,.03]])
    t=np.arange(90)/120.;rows=[]
    for i in range(3):
        r=Rotation.from_euler('XYZ',np.column_stack([np.linspace(-1.2,1.2,90),np.sin(t*9)*.6,t*.3])).as_matrix()
        p=local[None]@r.transpose(0,2,1)+np.array([1.,2.,3.])
        c=Rotation.from_euler('XYZ',np.column_stack([t*2,t*.2,np.sin(t*4)])).as_matrix()
        origin=np.array([1.,2.,3.])+r@np.array([0,.5,0])-c@np.array([0,.1,0])
        p=np.concatenate([p,local[None]@c.transpose(0,2,1)+origin[:,None]],axis=1)
        f=tmp_path/f'raw{i}.npz';np.savez(f,points=p,times=t,names=names)
        q=tmp_path/f'mask{i}.npz';np.savez(q,reasons=np.zeros((90,8),np.uint8))
        member=f'action{i}.csv';role='calibration' if i<2 else 'development_validation'
        ref=write_new(tmp_path/f'row{i}.json',{'actor_id':'test/one','member':member,'role':role,'decoded':asset(f),'quality':asset(q),'counts':{}})
        rows.append({'member':member,'role':role,'frames':90,'result':ref})
    cfg={'parents':{'Root':None,'Child':'Root'},'groups':{'Root':names[:4],'Child':names[4:]},
         'frame_supports':{'Root':names[:3],'Child':names[4:7]},'auxiliary_calibration_frames':{'Root':names[:3],'Child':names[4:7]},
         'unobserved_frame_gauges':{},'world_up':'Z','probe_seed':42,'position_p95_m':.005,'rotation_p95_deg':1.,
         'numerical_budget':{'dtype':'float64','operations':4096,'coordinate_scale_m':100.}}
    actor={'natural_actor_id':'test/one','records':rows};out=tmp_path/'candidate';out.mkdir()
    candidate=freeze_actor(actor,cfg,out)
    return candidate,json.loads(Path(candidate['mapping']['path']).read_text()),rows,cfg


def test_optical_calibration_osim_and_heldout_validation_are_independent(tmp_path):
    candidate,mapping,rows,cfg=fixture(tmp_path)
    assert implementation_probe(candidate,cfg)['passed']
    assert not mapping['uses_IMU'] and mapping['natural_actor_id']=='test/one'
    adapter=make_adapter(candidate,cfg);before=evaluate_record(rows[2],mapping,cfg,adapter)
    for body,marker in [('Root','d'),('Child','h')]:
        part=before['parts'][body]
        assert part['point_checks'][marker]['quantiles'][2]<1e-12
        assert not part['point_checks'][marker]['used_for_placement']
    ref=rows[2]['result'];data=json.loads(Path(ref['path']).read_text())
    with np.load(data['decoded']['path']) as z:p,t,names=z['points'],z['times'],z['names']
    p[:,3]+=[.03,.02,-.01]
    changed=tmp_path/'changed.npz';np.savez(changed,points=p,times=t,names=names)
    data['decoded']=asset(changed);row={**rows[2],'result':write_new(tmp_path/'changed.json',data)}
    after=evaluate_record(row,mapping,cfg,adapter)
    assert after['parts']['Root']['status']=='failed'
    assert after['parts']['Root']['point_checks']['d']['quantiles'][2]>.03
    assert candidate['model']==mapping['model']


def test_pose_absent_from_motion_is_distinct_from_missing_validation_reference():
    groups=np.r_[np.zeros(5,int),np.ones(5,int)]
    valid=np.r_[np.ones(5,bool),np.zeros(5,bool)]
    q=check_distribution(np.zeros(10),valid,.005,groups,np.ones(10,bool))
    assert q['quantiles'][2]==0 and q['status']=='insufficient_pose_coverage'
    assert q['by_pose_group']['1']['status']=='insufficient_observations'
    assert q['by_pose_group']['2']['status']=='not_observed_in_motion'
    full=check_distribution(np.zeros(10),np.ones(10,bool),.005,np.zeros(10,int),np.ones(10,bool))
    assert full['status']=='passed'
    assert full['by_pose_group']['1']['source_pose_frames']==0


def test_repaired_values_never_enter_independent_reference(tmp_path):
    candidate,mapping,rows,cfg=fixture(tmp_path)
    data=json.loads(Path(rows[2]['result']['path']).read_text())
    reasons=np.zeros((90,8),np.uint8);reasons[2:7,3]=1
    mask=tmp_path/'repaired.npz';np.savez(mask,reasons=reasons,position_repair_indices=[[2,3]],position_repair_values=[[99.,99.,99.]])
    data['quality']=asset(mask);row={**rows[2],'result':write_new(tmp_path/'repair_row.json',data)}
    value=evaluate_record(row,mapping,cfg,make_adapter(candidate,cfg))
    assert value['parts']['Root']['point_checks']['d']['valid_frames']==85
    assert value['parts']['Root']['repaired_samples_in_acceptance']==0


def test_wrong_actor_clock_and_local_binding_are_rejected(tmp_path):
    candidate,mapping,rows,cfg=fixture(tmp_path);adapter=make_adapter(candidate,cfg)
    data=json.loads(Path(rows[2]['result']['path']).read_text());data['actor_id']='test/another'
    row={**rows[2],'result':write_new(tmp_path/'wrong_actor.json',data)}
    with pytest.raises(ValueError,match='another natural actor'):evaluate_record(row,mapping,cfg,adapter)
    data['actor_id']=mapping['natural_actor_id']
    with np.load(data['decoded']['path']) as z:p,t,names=z['points'],z['times'],z['names']
    t[3]=t[2];clock=tmp_path/'wrong_clock.npz';np.savez(clock,points=p,times=t,names=names)
    data['decoded']=asset(clock);row={**rows[2],'result':write_new(tmp_path/'wrong_clock.json',data)}
    with pytest.raises(ValueError,match='clock'):evaluate_record(row,mapping,cfg,adapter)
    mapping['local_sites_m']['d'][0]+=.01
    altered=write_new(tmp_path/'wrong_mapping.json',mapping)
    bundle=json.loads(Path(candidate['observation_bundle']['path']).read_text());bundle['optical_mapping']=altered
    changed={**candidate,'mapping':altered,'observation_bundle':write_new(tmp_path/'wrong_bundle.json',bundle)}
    with pytest.raises(ValueError,match='local site'):make_adapter(changed,cfg)


def test_support_reconstruction_failure_cannot_be_hidden_by_a_good_withheld_point():
    checks={'a':{'status':'failed','used_for_placement':True},'d':{'status':'passed','used_for_placement':False}}
    assert part_status(checks,{'reference':{'status':'passed'}})=='failed'
    assert part_status({'a':{'status':'passed','used_for_placement':True}}, {})=='insufficient_independent_validation'


def test_partial_spinal_point_gauge_is_not_a_measured_rotation():
    frames={'Thorax':np.tile(np.eye(4),(3,1,1))};points=np.ones((3,1,3))
    update_gauges(frames,points,['C7'],{'Neck':{'orientation_from':'Thorax','origin_marker':'C7'}})
    np.testing.assert_array_equal(frames['Neck'][:,:3,3],points[:,0])
    np.testing.assert_array_equal(frames['Neck'][:,:3,:3],frames['Thorax'][:,:3,:3])
