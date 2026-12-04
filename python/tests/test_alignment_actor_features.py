import copy
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from motiogen.evalkit.alignment.actor_features import ActorFeatureMap, known_state_check, source_chain_checks
from motiogen.evalkit.alignment.articulated import FixedSkeleton, compile_osim
from motiogen.evalkit.alignment.artifacts import asset
from motiogen.evalkit.alignment.mvnx_anatomical import AXES, declared_basis


def fixture(tmp_path):
    names=('root','upper','lower','hand')
    skeleton=FixedSkeleton(names,(-1,0,1,2),np.array([[0,0,0],[.2,.1,0],[0,-.3,0],[.1,-.2,0]]),('XYZ',)*4)
    model=compile_osim(skeleton,tmp_path/'actor.osim',actor_id='a',geometry_evidence={'status':'candidate'},diagnostic_candidate=True,world_up='Z')['model']
    # Deliberately nonzero child attachment: body origin is NOT joint centre.
    tree=ET.parse(model['path'])
    joint=tree.getroot().find('.//CustomJoint[@name="joint_lower"]')
    child=joint.findtext('socket_child_frame')
    joint.find(f'frames/PhysicalOffsetFrame[@name="{child}"]/translation').text='.037 -.021 .014'
    changed=tmp_path/'offset.osim';tree.write(changed);model=asset(changed)
    binding={'actor_id':'a','model':model,'body_to_anatomical_frame':{n:np.eye(4).tolist() for n in names},
        'ball_features':{'shoulder_r':{'feature':'shoulder','side':'r','proximal':'root',
            'joint_centres':['joint_upper','joint_lower','joint_hand']}},
        'rotation_chains':{'arm':{'bodies':['root','upper','lower'],'joints':['a','b']}}}
    return model,binding


def test_native_joint_centres_not_source_body_origins_and_scene_gauge(tmp_path):
    model,binding=fixture(tmp_path);adapter=ActorFeatureMap(model,binding)
    config={'seed':9,'known_states':8,'perturbation_coordinates':['upper_r0','lower_r2'],
        'perturbation_rad':.0001,'numerical_budget':{'dtype':'float64','operations':4096,'coordinate_scale_m':100}}
    result=known_state_check(adapter,config)
    assert result['passed'] and result['known_states']==24
    index,local=adapter.centres['joint_lower'];adapter.centres['joint_lower']=(index,np.zeros(3))
    assert not known_state_check(adapter,config)['passed']
    wrong=copy.deepcopy(binding);wrong['actor_id']='b'
    with pytest.raises(ValueError):ActorFeatureMap(model,wrong)


def test_direction_retained_without_distal_and_no_invented_twist(tmp_path):
    model,binding=fixture(tmp_path);adapter=ActorFeatureMap(model,binding)
    frames=np.tile(np.eye(4),(3,4,1,1))
    frames[:,1,:3,3]=[0,0,0]
    frames[:,2,:3,3]=[0,-1,0]-adapter.centres['joint_lower'][1]
    frames[:,3,:3,3]=[0,-2,0]
    frames[1,3]=np.nan
    frames[2,2]=np.nan
    actual=adapter.evaluate(frames)['features']['shoulder_r']
    np.testing.assert_array_equal(actual['direction_observed'],[True,True,False])
    assert not actual['twist_observed'].any()
    assert np.isfinite(actual['angles_deg'][:2,:2]).all()


def chain_fixture():
    count=3;tokens=['1.000000','0.000000','0.000000','0.000000']*count
    pose={'orientation_tokens':tokens,'position_tokens':['0.000000']*(3*count)}
    d={'segments':[{}]*count,'poses':{'tpose':pose,'tpose-isb':pose},'tree':{'names':['a','b','c']},
       'joints':[{'name':'ab','parent':'a/p','child':'b/p'},{'name':'bc','parent':'b/p','child':'c/p'}]}
    basis,radius=declared_basis(d);rng=np.random.default_rng(3)
    rotations=Rotation.from_euler('ZXY',rng.uniform(-50,50,(34,3)),degrees=True).as_matrix().reshape(17,2,3,3)
    global_frames=np.tile(np.eye(3),(17,3,1,1));global_frames[:,1]=rotations[:,0];global_frames[:,2]=rotations[:,0]@rotations[:,1]
    body=global_frames@basis.swapaxes(-1,-2)
    q=Rotation.from_matrix(body.reshape(-1,3,3)).as_quat().reshape(17,3,4)[...,[3,0,1,2]]
    fields={}
    for field,(seq,order) in AXES.items():
        values=np.empty((17,2,3));values[...,order]=Rotation.from_matrix(rotations.reshape(-1,3,3)).as_euler(seq.upper(),degrees=True).reshape(17,2,3)
        fields[field]=values
    anatomical={'source_body_to_joint_basis':basis,'header_angular_radius_rad':radius,'clinical_xyz_polarity':np.ones((2,3))}
    return d,q,fields,anatomical,{'rotation_chains':{'chain':global_frames[:,2]}},{'chain':{'bodies':['a','b','c'],'joints':['ab','bc']}}


def test_complete_chain_checks_detect_time_axis_units_zero_and_topology():
    args=chain_fixture()
    def failures(values):return sum(c['failed_frames'] for f in source_chain_checks(*values).values() for c in f.values())
    assert failures(args)==0
    for kind in ('time','axis','units','zero'):
        values=list(copy.deepcopy(args));fields=values[2]
        if kind=='time':fields['jointAngle']=fields['jointAngle'][::-1]
        elif kind=='axis':fields['jointAngle']=fields['jointAngle'][...,[1,0,2]]
        elif kind=='units':fields['jointAngle']*=np.pi/180
        else:fields['jointAngle'][...,0]+=1
        assert failures(values)>0
    values=list(copy.deepcopy(args));values[-1]['chain']['joints'].reverse()
    with pytest.raises(ValueError):source_chain_checks(*values)
