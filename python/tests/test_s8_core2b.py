"""X4.2 frozen confirmation contract, independent synthetic gates and native ID."""
import hashlib
from pathlib import Path
import numpy as np
import pytest
from motiogen.evalkit.alignment.core.s8_core2b_frozen import CONFIGURATIONS,validate_manifest,MANIFEST_SHA256,predict
from motiogen.evalkit.alignment.s8_core2b_source import SourceArchive,clock,table
from motiogen.evalkit.alignment.s8_core2b_observation import chair_window,tristate,anti_alias
from motiogen.evalkit.alignment.core.s8_core2a_v3_predict import solve
from motiogen.evalkit.alignment.core.s8_core2a_v2_inputs import audit
from motiogen.evalkit.alignment.core.s8_core2a_math import lowpass
from motiogen.evalkit.alignment.s8_core2b_access import ROOT,OUT,require_subject,sealed,read,verify


def polygon():
    return np.array([[[-.12,0,-.16],[.2,0,-.16],[.12,0,-.04]],[[-.12,0,.16],[.2,0,.16],[.12,0,.04]]])


def test_real_manifest_is_exact_user_signed_predata_hash():
    p=ROOT/'config/evalkit_osim_alignment_v1/s8_core2b_xpred_frozen_manifest_v1.json'
    assert hashlib.sha256(p.read_bytes()).hexdigest()==MANIFEST_SHA256
    validate_manifest(p)


def test_manifest_mutation_rejected_before_solver(tmp_path):
    p=tmp_path/'synthetic.json';p.write_text('{}')
    with pytest.raises(ValueError,match='immutable'):validate_manifest(p)


@pytest.mark.parametrize('subject',[2,6,7,8,1,12])
def test_formal_cohort_is_closed(subject):
    with pytest.raises(PermissionError):require_subject(subject)


def test_subject2_only_historical_regression_exception():
    assert require_subject(2,regression=True)==2


@pytest.mark.parametrize('suffix',['subject6/ForceData/walking1_forces.mot','subject4/ForceData/STSweakLegs1_forces.mot','subject11/ForceData/squatsAsym1_forces.mot','subject3/MarkerData/Mocap/static1.trc','subject3/OpenSimData/Mocap/ID/squats1.sto','subject3/../subject6/sessionMetadata.yaml'])
def test_member_denial_before_any_zip_read(suffix):
    s=SourceArchive.__new__(SourceArchive);s.allowed={('subject3','squats1')}
    with pytest.raises(PermissionError):s.authorize('LabValidation_withoutVideos/'+suffix)


@pytest.mark.parametrize('token',['han/s003','han/s005','han/s007','grand_challenge/subject1','grouvel/data','laas/data','orthoload/data','andy/5124/a','Benchmark/heldout/a'])
def test_sealed_denials_are_lexical_no_real_payload_probe(token):
    assert sealed('/synthetic/'+token)


def test_source_clock_never_zeroed_and_quantization_reported():
    t=1.14+np.arange(100)/100
    assert clock(t)['start']==1.14 and not clock(t)['quantized']
    t[::2]+=1e-5
    assert clock(t)['quantized']


def test_native_table_preserves_nonzero_clock_and_units():
    n,v,h=table(b'inDegrees=yes\nendheader\ntime pelvis_ty knee\n1.14 .9 35\n1.15 .91 36\n')
    assert v[0,0]==1.14 and v[0,1]==.9 and 'inDegrees=yes' in h


def test_zero_third_channel_cannot_release_seated_frames():
    y=np.array([.5,.7,.86,.9]);knees=np.array([[90,90],[60,60],[20,20],[10,10]])
    f=np.ones((4,2))*300
    assert chair_window(y,.9,knees,f,600).tolist()==[False,False,True,True]
    f[3]=0
    assert not chair_window(y,.9,knees,f,600)[3]


def test_near_ground_zero_is_unknown_air_zero_is_conditional():
    w=np.zeros((3,2,6));w[2,:,1]=100
    c=tristate(w,np.array([[0,0],[.1,.1],[.01,.01]]),np.ones(3,bool))
    assert c.tolist()==[[-1,-1],[0,0],[1,1]]


def test_missing_optical_never_becomes_contact_or_zero():
    w=np.ones((3,2,6))*100
    assert (tristate(w,np.zeros((3,2)),np.zeros(3,bool))==-1).all()


@pytest.mark.parametrize('family,weight',CONFIGURATIONS)
@pytest.mark.parametrize('active',[[True,False],[True,True],[False,False]])
def test_frozen_configurations_have_zero_constraint_violation(family,weight,active):
    p=polygon();mass=60.;bw=mass*9.80665;active=np.array(active)
    req=np.array([25.,bw,-15.,-10.,2.,10.]);out,_=solve(req,np.array([0,.9,0]),p,active,np.zeros((1,3)),np.zeros((1,3)),np.ones((1,2),bool),mass,1.7,family,weight)
    a=audit(out[None],p[None],active[None],np.ones(1,bool))
    assert a['numerical_zero_at_1e_9']
    if not active.any():assert np.array_equal(out,np.zeros((2,6)))


@pytest.mark.parametrize('family,weight',CONFIGURATIONS)
def test_nonpositive_requirement_safety_preserved(family,weight):
    req=np.array([0.,-1.,0.,0.,0.,0.])
    out,_=solve(req,np.zeros(3),polygon(),np.ones(2,bool),np.zeros((1,3)),np.zeros((1,3)),np.ones((1,2),bool),60,1.7,family,weight)
    assert np.array_equal(out,np.zeros((2,6)))


def test_no_confirmation_configuration_changes():
    with pytest.raises(ValueError,match='user_frozen'):predict({},60,1.7,configurations=(('legacy',0.),))


def test_gold_cannot_enter_prediction():
    with pytest.raises(ValueError,match='nonwhitelisted'):predict({'gold':np.zeros(1)},60,1.7)


def test_gap_filter_does_not_mix_chair_or_unknown_samples():
    valid=np.r_[np.ones(30,bool),np.zeros(4,bool),np.ones(30,bool)]
    data=np.r_[np.ones(30),np.full(4,1e9),np.ones(30)*3]
    out,_=lowpass(data,valid)
    np.testing.assert_allclose(out[:30],1);np.testing.assert_allclose(out[-30:],3)
    assert np.isnan(out[30:34]).all()


def test_antialias_keeps_unknown_gap_nan():
    tf=2+np.arange(2000)/2000;t=2+np.arange(250)/250;w=np.ones((2000,2,6));good=np.ones(250,bool);good[80:150]=False
    a,edge=anti_alias(tf,w,t,good)
    assert np.isnan(a[80:150]).all();np.testing.assert_allclose(a[good],1)


def test_three_plane_moment_transport_keeps_source_point_height():
    f=np.array([10,600,20]);p=np.array([.1,.006,.2]);w=np.r_[f,np.cross(p,f)]
    np.testing.assert_allclose(w[3:],[-119.88,0,59.94])


@pytest.mark.parametrize('subject',[3,4,5,9,10,11])
def test_source_model_mass_inertia_and_native_static_balance(subject):
    from motiogen.evalkit.alignment.core.s8_core2a_native import NativeDemand
    reg=read(OUT/'registration.json');m=next(m for m in reg['models'] if m['actor_id']=='opencap/subject'+str(subject));verify(m['model'])
    r=next(r for r in reg['records'] if r['actor_id']==m['actor_id'] and r['motion']=='squats1')
    names,v,_=table(Path(r['sources']['ik']['path']).read_bytes());e=NativeDemand(m['model']['path'],names[1:]);q=v[0,1:].copy()
    q[np.array([int(c.getMotionType()) for c in e.coords])==1]*=np.pi/180
    d=e.demand(q,q*0,q*0,check_id=True)
    assert abs(e.mass.sum()-m['mass_kg'])<1e-6
    assert (np.linalg.eigvalsh(e.inertia)>0).all()
    np.testing.assert_allclose(d['required'][:3],[0,m['mass_kg']*9.80665,0],atol=1e-8)
    assert d['native_balance_identity_error']<1e-7


def test_prior_original_quality_flags_remove_pelvis_evidence():
    from motiogen.evalkit.alignment.s8_core2b_observation import apply_quality
    o={'names':['pelvis','foot'],'times':np.arange(3.),'points':np.ones((3,2,3)),'valid':np.ones((3,2),bool)}
    apply_quality(o,np.array([[0,0],[2,0],[0,0]]),['pelvis','foot'],np.arange(3.))
    assert np.isnan(o['points'][1,0]).all() and np.isfinite(o['points'][:,1]).all()
    with pytest.raises(ValueError,match='clock_identity'):apply_quality(o,np.zeros((3,2)),['pelvis','foot'],np.arange(3.)+.001)
