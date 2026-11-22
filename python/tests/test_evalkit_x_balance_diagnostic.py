"""Exact physics factorization: same minimum, known inactive zeros, no prior."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.x.solver import Contact,solve as global_solve
from motiogen.evalkit.x.balance_diagnostic import solve


def contacts(t,offset=.2):
    result=[]
    for side,x in [('l',-offset),('r',offset)]:
        ref=np.tile([x,0.,0.],(len(t),1));vertices=ref[:,None]+np.array([[-.1,0.,-.08],[-.1,0.,.08],[.1,0.,.08],[.1,0.,-.08]])
        desc=dict(id=side,body='foot_'+side,kind='foot',support='ground',assignment_evidence='analytic fixture',contact_type='unilateral_region')
        result.append(Contact(desc,np.ones(len(t),bool),ref,np.tile([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]],(len(t),1,1)),vertices))
    return result


def test_separable_physics_has_same_balance_minimum_without_assuming_same_split():
    t=np.linspace(0,.1,11);cs=contacts(t);com=np.tile([0.,1.,0.],(len(t),1));f=np.tile([50.,700.,-30.],(len(t),1));m=np.tile([1.,4.,3.],(len(t),1))
    _,gf,gm=global_solve(t,f,m,com,cs,700.,1.7)
    result,rf,rm=solve(t,f,m,com,cs,700.,1.7)
    assert np.max(np.abs(rf))<1e-4 and np.max(np.abs(rm))<1e-4
    np.testing.assert_allclose(rf,gf,atol=1e-4);np.testing.assert_allclose(rm,gm,atol=1e-4)
    assert result.metadata['no_behavior_prior'] and result.metadata['contact_constraints_unchanged']


def test_inactive_contacts_are_exact_known_zeros_and_inconsistent_flight_residual_is_kept():
    t=np.linspace(0,.1,11);cs=contacts(t,offset=0.)
    cs[0].active[:]=[1,1,0,0,1,0,0,0,1,1,0];cs[1].active[:]=[1,0,1,0,0,1,0,0,1,0,1]
    f=np.tile([0.,700.,0.],(len(t),1));m=np.zeros_like(f);com=np.tile([0.,1.,0.],(len(t),1))
    result,rf,_=solve(t,f,m,com,cs,700.,1.7)
    for c in range(2):
        np.testing.assert_array_equal(result.force[~cs[c].active,c],0.)
        np.testing.assert_array_equal(result.moment[~cs[c].active,c],0.)
    flight=~(cs[0].active|cs[1].active)
    np.testing.assert_array_equal(rf[flight],f[flight])
    assert result.force_valid.all()
