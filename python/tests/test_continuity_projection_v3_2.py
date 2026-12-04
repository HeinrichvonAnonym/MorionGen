"""Only pelvis/whole-person mask loss resets the unchanged G1 state machine."""
import copy
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment.core import continuity_projection_v3_2 as v32
from motiogen.evalkit.alignment.core import continuity_projection_v3_1 as v31
from motiogen.evalkit.alignment.core._io import read,asset,write_new
from test_continuity_projection_v3_1 import native,record,ROOT

CONFIG=asset(ROOT/'config/evalkit_osim_alignment_v1/s6_projection_v3_2.json')

def run(p,r):
    solver=v32.ContinuityProjector(p,CONFIG);rows=[]
    for i in range(len(r['time'])):rows.append(solver.step(['a'],{k:v[i:i+1] for k,v in r.items()}))
    return {k:np.concatenate([v[k] for v in rows]) for k in rows[0]}

@pytest.mark.parametrize('kind,index',[('position_valid',i) for i in (3,4,5,7,8,9,11,12,13,14)]+[('rotation_valid',5),('rotation_valid',13)])
def test_peripheral_flicker_retains_history_and_segment(native,kind,index):
    r=record(native,3);r[kind][1,index]=False;r['frames'][1:,0,0,3]+=.001
    z=run(native,r);assert z['solver_status'][0]==1 and z['warm_start'][1] and not z['source_break'].any()
    assert z['source_segment_id'].tolist()==[0,0,0];assert z['temporal_objective'][1]>0
    b=copy.deepcopy(r)
    if kind=='position_valid':b['frames'][1,index,:3,3]=np.nan
    else:b['frames'][1,index,:3,:3]=np.inf
    p=run(native,b)
    for key in z:np.testing.assert_array_equal(z[key],p[key])

@pytest.mark.parametrize('kind',['position_valid','rotation_valid'])
def test_root_loss_and_reentry_reset_with_other_channels_present(native,kind):
    r=record(native,3);r[kind][1,0]=False;z=run(native,r)
    assert z['source_break'].tolist()==[False,True,True];assert not z['warm_start'].any();assert not z['temporal_objective'].any()

def test_all_person_loss_and_reentry_when_root_permanently_absent(native):
    r=record(native,5);r['position_valid'][:,0]=False;r['rotation_valid'][:,0]=False
    r['position_valid'][1:4]=False;r['rotation_valid'][1:4]=False;r['frames'][1:4]=np.nan
    z=run(native,r);assert z['source_break'].tolist()==[False,True,False,False,True]
    assert z['solver_status'][1:4].tolist()==[-1,-1,-1];assert z['initializations'][1:4].sum()==0
    np.testing.assert_array_equal(z['q'][1:4],np.tile(z['q'][0],(3,1)))

def test_status_zero_fallback_is_not_a_source_break(native):
    r=record(native,2);solver=v32.ContinuityProjector(native,CONFIG);solver.step(['a'],{k:v[:1] for k,v in r.items()});solver.base.history['a']['status']=0
    z=solver.step(['a'],{k:v[1:] for k,v in r.items()});assert not z['source_break'][0] and not z['warm_start'][0] and z['temporal_objective'][0]==0

def test_future_and_other_motion_cannot_change_present(native):
    r=record(native,4);b=copy.deepcopy(r);b['position_valid'][3]=False;b['rotation_valid'][3]=False;b['frames'][3]=np.nan
    a,z=run(native,r),run(native,b)
    for k in a:np.testing.assert_array_equal(a[k][:3],z[k][:3])
    s=v32.ContinuityProjector(native,CONFIG);s.step(['a'],{k:v[:1] for k,v in r.items()});other=s.step(['b'],{k:v[1:2] for k,v in r.items()})
    assert not other['warm_start'][0]

def test_vectorized_events_equal_current_only_detector_and_kinematic_bits_unchanged(native):
    r=record(native,80);rng=np.random.default_rng(3201)
    r['position_valid']=rng.random((80,15))>.15;r['rotation_valid']=rng.random((80,15))>.2
    r['frames'][...,:3,:3]=Rotation.random(80*15,random_state=rng).as_matrix().reshape(80,15,3,3)
    r['frames'][...,:3,3]+=rng.normal(size=(80,15,3))
    r['frames'][...,:3,3][~r['position_valid']]=np.nan;r['frames'][...,:3,:3][~r['rotation_valid']]=np.inf
    z=v32.source_events(r);safe=v31.safe_observation(r)
    for i in range(1,len(r['time'])):
        pair=[{k:v[j] for k,v in safe.items()} for j in (i-1,i)]
        assert z['source_break_reasons'][i]==v32.source_break(*pair)
        assert (v32.source_break(*pair)&~1)==(v31.source_break(*pair)&~1)

@pytest.mark.parametrize('field',['causal_protocol','source_break','initialization','unobserved','dynamics','domain','standing'])
def test_any_change_outside_mask_rule_rejected(field,tmp_path):
    c=read(CONFIG);c[field]={};ref=write_new(tmp_path/'changed.json',c)
    with pytest.raises(PermissionError,match='only_mask_rule'):v32.validate_protocol(ref)

def test_g1_mask_initialization_and_derivatives_are_same_implementation():
    assert v32.ContinuityProjector.step is v31.ContinuityProjector.step
    assert v32.ContinuityProjector.__init__ is v31.ContinuityProjector.__init__
    c=v32.validate_protocol(CONFIG);old=read(c['v3_1_protocol'])
    for field in ('source_break','initialization','unobserved','differentiation','dynamics','causal_protocol'):assert c[field]==old[field]
