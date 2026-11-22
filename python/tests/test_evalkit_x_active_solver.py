"""Known-zero elimination preserves all four physical candidate objectives."""
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.x.solver import Contact,solve as original,quadrature
from motiogen.evalkit.x.solver_active import solve
from motiogen.evalkit.x.joint_moments import build
from motiogen.evalkit.x.wrench import required_wrench


def fixture():
    t=np.linspace(0,.1,11);n=len(t)
    k=dict(times=t,centers=np.tile([[0.,1.,0.],[-.2,.1,0.],[.2,.1,0.]],(n,1,1)),rotations=np.tile(np.eye(3),(n,3,1,1)),masses=np.array([20.,1.,1.]),inertias_body=np.tile(np.eye(3)*.1,(3,1,1)),gravity=np.array([0.,-10.,0.]),body_names=np.array(['pelvis','foot_l','foot_r']),body_parents=np.array([-1,0,0]),joint_names=np.array(['root','hip_l','hip_r']),joint_child_points=np.tile([[0.,0.,0.],[-.1,.9,0.],[.1,.9,0.]],(n,1,1)))
    contacts=[]
    for side,x in [('l',-.2),('r',.2)]:
        ref=np.tile([x,0.,0.],(n,1));v=ref[:,None]+np.array([[-.1,0.,-.08],[-.1,0.,.08],[.1,0.,.08],[.1,0.,-.08]])
        desc=dict(id=side,body='foot_'+side,kind='foot',support='ground',assignment_evidence='analytic source',contact_type='unilateral_region')
        contacts.append(Contact(desc,np.ones(n,bool),ref,np.tile([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]],(n,1,1)),v))
    f,m,com=required_wrench(**{key:k[key] for key in ['times','centers','rotations','masses','inertias_body','gravity']})
    return k,contacts,f,m,com,build(k,contacts,220.,1.7)


def objective(w,rf,rm,family,mapping):
    t=w.times;bw=220.;height=1.7;weights=quadrature(t)/(t[-1]-t[0])
    balance=np.sum(weights[:,None]*((rf/bw)**2+(rm/(bw*height))**2))
    if family.startswith('minimum_joint'):p=mapping.evaluate(w).reshape(len(t),-1)/(bw*height)
    else:p=np.concatenate([np.concatenate([w.force[:,i]/bw,w.moment[:,i]/(bw*height)],axis=1) for i in range(2)],axis=1)
    prior=np.sum(weights[:,None]*p*p)
    if family.endswith('_temporal'):prior+=np.sum(np.diff(p,axis=0)**2/(np.diff(t)*(t[-1]-t[0]))[:,None])
    return balance+.1*prior


@pytest.mark.parametrize('family',['minimum_contact_wrench','minimum_contact_wrench_temporal','minimum_joint_moment','minimum_joint_moment_temporal'])
def test_all_registered_objectives_match_without_requiring_unique_contact_split(family):
    k,cs,f,m,com,j=fixture();args=(k['times'],f,m,com,cs,220.,1.7,family,.1,j.mapping if family.startswith('minimum_joint') else None,j.offset if family.startswith('minimum_joint') else None)
    p,pf,pm=original(*args);q,qf,qm=solve(*args)
    assert abs(objective(p,pf,pm,family,j)-objective(q,qf,qm,family,j))<1e-8
    assert q.metadata['objective_and_physical_constraints_unchanged']


def test_active_elimination_produces_exact_inactive_zeros_with_temporal_prior():
    k,cs,f,m,com,_=fixture();cs[0].active[3:6]=False;cs[1].active[5:9]=False
    p,rf,_=solve(k['times'],f,m,com,cs,220.,1.7,'minimum_contact_wrench_temporal',.1)
    for i,c in enumerate(cs):np.testing.assert_array_equal(p.force[~c.active,i],0.)
    flight=~(cs[0].active|cs[1].active);np.testing.assert_array_equal(rf[flight],f[flight])


def test_fully_inactive_record_keeps_nonzero_reference_residual():
    k,cs,f,m,com,_=fixture()
    for c in cs:c.active[:]=False
    p,rf,rm=solve(k['times'],f,m,com,cs,220.,1.7,'minimum_contact_wrench',.1)
    np.testing.assert_array_equal(p.force,0.);np.testing.assert_array_equal(rf,f);np.testing.assert_array_equal(rm,m)


def test_grasp_caps_and_inactive_moments_are_preserved_without_strength_claim():
    t=np.linspace(0,.1,5);c=Contact(dict(id='hand',body='hand',support='bar',kind='hand',contact_type='grasp',assignment_evidence='analytic'),np.array([1,1,0,1,1],bool),np.zeros((5,3)),np.tile(np.eye(3),(5,1,1)),max_force_N=100.,max_moment_Nm=10.)
    p,_,_=solve(t,np.tile([500.,200.,-40.],(5,1)),np.tile([20.,0.,0.],(5,1)),np.zeros((5,3)),[c],500.,1.7,'minimum_contact_wrench',.1)
    assert np.max(np.linalg.norm(p.force,axis=-1))<=100.+1e-6
    assert np.max(np.linalg.norm(p.moment,axis=-1))<=10.+1e-6
    np.testing.assert_array_equal(p.force[2],0.);np.testing.assert_array_equal(p.moment[2],0.)
    assert p.metadata['grasp_capacity_verified'] is False
