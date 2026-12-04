"""Analytical causal controls, future mutation veto and native frozen checks."""
import copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from motiogen.evalkit.alignment.core._io import read,asset
from motiogen.evalkit.alignment.core.causal_projection import CausalProjector
from motiogen.evalkit.alignment.core.subtalar_experiment import load_experiment
from motiogen.evalkit.alignment.projection_sources_temporal import ArrivalCursor,current_batch

ROOT=Path(__file__).resolve().parents[2]
OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_pilot_temporal_and_subtalar_final')
CONFIG=asset(ROOT/'config/evalkit_osim_alignment_v1/causal_temporal_pilot_v1.json')


class LinearProjector:
    def __init__(self):
        names=['pelvis_tx','subtalar_angle_l','subtalar_angle_r'];self.initialized=[]
        self.fk=SimpleNamespace(free=names,fi={n:i for i,n in enumerate(names)},lo=np.array([-3,-.61,-.61]),hi=np.array([3,.61,.61]),full_coordinates=lambda x:x.copy())
        self.freeze={'variant':'subtalar_unlocked_native_domain'}
    def initialize(self,r):self.initialized.extend(r['time'].tolist());return np.clip(r['frames'][:,0,:3,3],self.fk.lo,self.fk.hi)
    def residual(self,x,r,jacobian=False):
        e=x-r['frames'][:,0,:3,3]
        return (e,np.tile(np.eye(3),(len(x),1,1))) if jacobian else e
    def canonical(self,x,head):return np.tile(np.eye(3),(len(x),15,1,1)),np.tile(x[:,None,:],(1,15,1))


def record(times):
    t=np.array(times,float);T=np.tile(np.eye(4),(len(t),15,1,1));T[:,0,:3,3]=np.column_stack((t,.3+t*.1,-.2+t*.1))
    return dict(time=t,frames=T,position_valid=np.ones((len(t),15),bool),rotation_valid=np.ones((len(t),15),bool),motion_id='motion',role='calibration')


@pytest.mark.parametrize('group',['g2_unlocked_causal','g3_unlocked_causal_neutral'])
def test_exact_regularized_solution_and_no_unused_analytic_candidate(group):
    p=LinearProjector();s=CausalProjector(p,CONFIG,group);r=record([0,.01]);first=s.step(['a'],s.subset(r,[0]));old=first['q'][0].copy()
    second=s.step(['a'],s.subset(r,[1]));target=r['frames'][1,0,:3,3]
    weights=np.array([4.,.04,.04]);prior=np.array([0,.0025,.0025]) if group.endswith('neutral') else np.zeros(3)
    expected=(target+weights*old)/(1+weights+prior)
    assert np.max(abs(second['q'][0]-expected))<1e-6
    assert p.initialized==[0.] and second['warm_start'][0]
    assert second['initializations'][0]==1 and second['solver_iterations'][0]<=120


@pytest.mark.parametrize('previous_status,dt,warm',[(1,.1,True),(1,.100001,False),(0,.01,False),(-1,.01,False)])
def test_only_immediate_converged_bounded_history(previous_status,dt,warm):
    p=LinearProjector();s=CausalProjector(p,CONFIG,'g2_unlocked_causal');r=record([0,dt]);s.step(['a'],s.subset(r,[0]));s.history['a']['status']=previous_status
    result=s.step(['a'],s.subset(r,[1]));assert bool(result['warm_start'][0])==warm
    assert len(p.initialized)==(1 if warm else 2)
    if not warm:assert result['temporal_objective'][0]==0


def test_future_mutation_cannot_change_any_committed_output():
    a=record(np.arange(8)*.01);b=copy.deepcopy(a);b['frames'][5:,0,:3,3]=[-2,.5,.5]
    outputs=[]
    for r in (a,b):
        s=CausalProjector(LinearProjector(),CONFIG,'g3_unlocked_causal_neutral');c=ArrivalCursor(r,{})
        values=[]
        for i in range(c.count):
            _,current=current_batch([c],i);values.append(s.step(['a'],current))
        outputs.append(values)
    for i in range(5):
        for key in outputs[0][i]:np.testing.assert_array_equal(outputs[0][i][key],outputs[1][i][key])
    assert not np.array_equal(outputs[0][5]['q'],outputs[1][5]['q'])


def test_cursor_denies_future_and_whole_record_before_last_arrival():
    r=record([0,.01]);c=ArrivalCursor(r,{})
    with pytest.raises(PermissionError,match='future'):c.current(1)
    with pytest.raises(PermissionError,match='whole_motion'):c.completed()
    frame=c.current(0);assert all(v.base is None for v in frame.values())
    r['frames'][1]=99;assert frame['frames'][0,0,0,0]==1
    with pytest.raises(PermissionError,match='repeated'):c.current(0)
    c.current(1);assert c.completed()[0] is r


def test_independent_sequences_cannot_seed_each_other_or_revisit_clock():
    p=LinearProjector();s=CausalProjector(p,CONFIG,'g2_unlocked_causal');r=record([0,.01])
    s.step(['a'],s.subset(r,[0]));z=s.step(['b'],s.subset(r,[1]));assert not z['warm_start'][0]
    with pytest.raises(PermissionError,match='Noncausal'):s.step(['a'],s.subset(r,[0]))


@pytest.mark.parametrize('group',['g1_locked_causal','g2_unlocked_causal','g3_unlocked_causal_neutral'])
def test_native_future_invariance_and_bounds(group):
    reg=read(asset(OUT/'registration.json'));cfg=read(CONFIG);row=reg['actors'][0];variant=cfg['groups'][group]['variant']
    local=copy.deepcopy(reg);local['model_contract']=reg['variants'][variant];freeze=row['c9_groups'][variant]['freeze']
    p=load_experiment(freeze,local,read(reg['model_contract']));fk=p.fk
    x=np.tile([fk.defaults[fk.index[n]] for n in fk.free],(4,1))
    x[:,fk.fi['knee_angle_l']]=.4+np.arange(4)*.001;x[:,fk.fi['knee_angle_r']]=.4
    R,P=p.canonical(x,np.tile(np.eye(3),(4,1,1)));r=record(np.arange(4)*.01);r['frames'][...,:3,:3]=R;r['frames'][...,:3,3]=P
    changed=copy.deepcopy(r);changed['frames'][3,:,:3,3]+=[.2,0,0];results=[]
    for observations in (r,changed):
        s=CausalProjector(p,CONFIG,group);result=[]
        for i in range(4):result.append(s.step(['a'],s.subset(observations,[i])))
        results.append(result)
    for i in range(3):np.testing.assert_array_equal(results[0][i]['q'],results[1][i]['q'])
    q=np.concatenate([r['q'] for r in results[0]]);xx=q[:,[fk.index[n] for n in fk.free]]
    _,dp,dr=p.verify_native(xx);assert max(dp,dr)<=1e-10
    assert np.all(xx>=fk.lo) and np.all(xx<=fk.hi)
