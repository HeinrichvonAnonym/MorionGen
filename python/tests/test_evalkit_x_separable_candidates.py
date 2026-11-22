"""Exact per-frame factorization of physical priors, including flight constants."""
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.x.balance_diagnostic import solve
from motiogen.evalkit.x.solver_active import solve as coupled
from motiogen.evalkit.x.solver import Contact


def fixture():
    times=np.array([0.,.012,.028,.04,.061,.08,.103]);n=len(times);com=np.tile([0.,1.,0.],(n,1))
    target=np.tile([15.,600.,-5.],(n,1));moment=np.tile([4.,-2.,8.],(n,1));contacts=[]
    for side in [-1,1]:
        ref=np.tile([0.,0.,side*.15],(n,1));vertices=np.tile([[-.15,0.,-.06],[.15,0.,-.06],[.15,0.,.06],[-.15,0.,.06]],(n,1,1))+ref[:,None]
        active=np.ones(n,bool);active[3]=False
        contacts.append(Contact(dict(id=str(side),kind='foot',body='foot',support='floor',contact_type='unilateral_region',assignment_evidence='Analytical exact-contact fixture'),active,ref,np.tile([[1.,0,0],[0,0,1],[0,-1,0]],(n,1,1)),vertices))
    rng=np.random.default_rng(13);mapping=np.tile(rng.normal(size=(15,12))*.1,(n,1,1));offset=rng.normal(size=(n,15))*.04
    return times,target,moment,com,contacts,600.,1.7,mapping,offset


@pytest.mark.parametrize('candidate',['minimum_contact_wrench','minimum_joint_moment'])
def test_separable_prior_matches_global_objective_and_loads(candidate):
    t,f,m,com,contacts,bw,h,mapping,offset=fixture()
    args=(t,f,m,com,contacts,bw,h,candidate,.1,mapping,offset)
    a,_,_=solve(*args);b,_,_=coupled(*args)
    np.testing.assert_allclose(a.metadata['objective_cost'],b.metadata['objective_cost'],atol=2e-8,rtol=2e-7)
    if candidate=='minimum_contact_wrench':np.testing.assert_allclose(a.force,b.force,atol=.005,rtol=1e-5)
    assert np.array_equal(a.force[3],np.zeros((2,3)))
    assert a.metadata['maximum_normalized_constraint_violation']<=1e-8


def test_temporal_prior_cannot_be_silently_factored():
    t,f,m,com,contacts,bw,h,_,_=fixture()
    with pytest.raises(ValueError,match='time-separable'):solve(t,f,m,com,contacts,bw,h,'minimum_contact_wrench_temporal',.1)
