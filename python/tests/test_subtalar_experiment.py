import copy
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pytest
from motiogen.evalkit.alignment.core._io import read,asset
from motiogen.evalkit.alignment.core.subtalar_experiment import (VARIANTS,SUBTALAR,experiment_contract,validate_family,
    validate_model_delta,load_experiment,boundary_groups,jitter_trace)
from motiogen.evalkit.alignment.core.handoff_contract import verify_model
from motiogen.evalkit.alignment.projection_sources_v2 import FrozenPilotSourceV2

OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_pilot_subtalar_and_task_domain')
ACTORS=('bvh/AirplaneRiveting/S01','andy/2274')


@pytest.fixture(scope='module',params=[(a,v) for a in ACTORS for v in VARIANTS])
def pilot(request):
    actor,variant=request.param;reg=read(asset(OUT/'registration.json'));base=read(reg['model_contract'])
    f=read(asset(OUT/actor.replace('/','__')/('selected_'+variant+'.json')))
    local=copy.deepcopy(reg);local['model_contract']=reg['variants'][variant]
    p=load_experiment(f,local,base)
    return actor,variant,p,reg,base,f


def test_only_registered_unlock_and_foot_rollback(pilot):
    actor,variant,p,reg,base,_=pilot;row=next(r for r in reg['actors'] if r['actor_id']==actor)
    v1=read(read(row['v1_freeze'])['mapping']);v2=read(read(row['v2_freeze'])['mapping'])
    for n,s in p.mapping['segments'].items():assert s==(v1 if n.endswith('Foot') else v2)['segments'][n]
    assert len(p.fk.names)==39 and len(p.native.bodies)==22
    assert len(p.fk.free)==(31 if variant==VARIANTS[1] else 29)
    for n,c in p.domain['coordinates'].items():
        assert c['range']==base['coordinates'][n]['range'] and c['clamped']==base['coordinates'][n]['clamped']
    old_issues=verify_model(p.freeze['model']['path'],base)
    assert {(i['item'],i.get('coordinate')) for i in old_issues}==({('locked',n) for n in SUBTALAR} if variant==VARIANTS[1] else set())


def test_native_fk_and_new_subtalar_jacobian(pilot):
    _,variant,p,_,_,_=pilot;fk=p.fk
    x=np.tile([fk.defaults[fk.index[n]] for n in fk.free],(3,1))
    if variant==VARIANTS[1]:
        for n in SUBTALAR:x[:,fk.fi[n]]=np.deg2rad([-30,0,30])
    q,dp,dr=p.verify_native(x);assert max(dp,dr)<=1e-10
    R,P,W,J=p.canonical(x,np.tile(np.eye(3),(3,1,1)),True)
    for n in (SUBTALAR if variant==VARIANTS[1] else ('ankle_angle_l','ankle_angle_r')):
        j=fk.fi[n];a=x.copy();b=x.copy();a[:,j]+=1e-6;b[:,j]-=1e-6
        pa=p.canonical(a,np.tile(np.eye(3),(3,1,1)))[1];pb=p.canonical(b,np.tile(np.eye(3),(3,1,1)))[1]
        assert np.max(abs((pa-pb)/2e-6-J[:,:,j]))<2e-8
    for n,c in p.domain['coordinates'].items():
        if c['locked']:assert np.all(q[:,fk.index[n]]==c['default_value'])


def test_boundary_partition_and_both_knee_ends(pilot):
    _,_,p,_,_,_=pilot;fk=p.fk;x=np.tile((fk.lo+fk.hi)/2,(5,1))
    x[1,fk.fi['knee_angle_l']]=fk.hi[fk.fi['knee_angle_l']]
    x[2,fk.fi['knee_angle_r']]=0
    x[3,fk.fi['hip_rotation_l']]=fk.hi[fk.fi['hip_rotation_l']]
    x[4,fk.fi['pro_sup_l']]=fk.lo[fk.fi['pro_sup_l']]
    inc,exc=boundary_groups(fk.full_coordinates(x),fk)
    assert np.all(np.sum(list(exc.values()),axis=0)==1)
    for i,key in enumerate(('In-Domain','deep_knee_upper','straight_knee_lower','other_lower_boundary','upper_only')):assert exc[key][i]


@pytest.mark.parametrize('change',['range','other_unlock','clamp','coupler'])
def test_family_rejects_all_unregistered_changes(change):
    r=read(asset(OUT/'registration.json'));b=read(r['model_contract']);c=experiment_contract(b,True)
    if change=='range':c['coordinates']['subtalar_angle_l']['range'][0]-=.01
    elif change=='other_unlock':c['coordinates']['mtp_angle_l']['locked']=False
    elif change=='clamp':c['coordinates']['subtalar_angle_r']['clamped']=False
    else:next(iter(c['couplers'].values()))['scale_factor']=2
    with pytest.raises(ValueError,match='Only registered'):validate_family(b,c,VARIANTS[1])


def test_model_rejects_inherited_path_or_mass_change(tmp_path):
    r=read(asset(OUT/'registration.json'));f=read(read(asset(OUT/'andy__2274'/('selected_'+VARIANTS[1]+'.json'))))
    tree=ET.parse(f['model']['path']);tree.find('.//Body/mass').text='999'
    p=tmp_path/'mutated.osim';tree.write(p)
    with pytest.raises(ValueError,match='Unregistered model edit'):validate_model_delta(f['original_model'],asset(p),VARIANTS[1])


def test_jitter_flags_detect_high_frequency_and_preserve_denominator():
    t=np.arange(1000)/100;q=10*np.sin(2*np.pi*20*t);status=np.ones(1000,int)
    s=jitter_trace(t,q,status);assert s['angle_deg']['n']==1000 and s['engineering_jitter_flag']
    assert s['high_frequency_above_10Hz_power_fraction']>.99 and not s['physiological_validity_proved']
    assert not jitter_trace(t,np.zeros(1000),status)['engineering_jitter_flag']
