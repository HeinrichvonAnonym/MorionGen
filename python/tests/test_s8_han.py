from pathlib import Path
import ast
import numpy as np
import pytest
from motiogen.evalkit.alignment.core._io import asset,read,verify_asset
from motiogen.evalkit.alignment.core.han_kxdev_access import ACTORS,HanAccess,require_actor,forbidden_path
from motiogen.evalkit.alignment.core import han_actor_projection as h

ROOT=Path(__file__).resolve().parents[2]
OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261129_s8_prep_han_kxdev_and_k2_stress')

@pytest.mark.parametrize('actor',['han/s003','han/s005','han/s007',*['bvh/Television_AssemblyPackaging/S0'+str(i) for i in range(1,6)],*['andy/'+s for s in ('541','5535','9266','9875','5124','909','2193','8524')],'unknown'])
def test_actor_denied_before_path_resolution(actor,monkeypatch):
    import motiogen.evalkit.alignment.core.han_kxdev_access as module
    monkeypatch.setattr(module,'read',lambda *a:pytest.fail('read before actor refusal'))
    monkeypatch.setattr(Path,'resolve',lambda *a:pytest.fail('resolve before actor refusal'))
    with pytest.raises(PermissionError):HanAccess({'path':'nonexistent','sha256':'x'},actor,'unused')

@pytest.mark.parametrize('actor',ACTORS)
def test_han_three_calibration_roles_and_validation_closed(actor):
    access=HanAccess(asset(OUT/'registration.json'),actor,OUT/'tests'/actor.replace('/','_')/'access.jsonl')
    assert len([r for r in access.rows.values() if r['role']=='calibration'])==3
    m=next(m for m,r in access.rows.items() if r['role']=='validation')
    with pytest.raises(PermissionError,match='validation_before'):access.check(m)

def test_new_geometry_equations_only_three_action_normalization():
    from motiogen.evalkit.alignment.core import actor_projection,development_projection_v3
    import inspect
    actual=inspect.getsource(h.calibrate)
    expected=inspect.getsource(actor_projection.calibrate).replace('Exactly two registered','Exactly three registered').replace('len(records)!=2','len(records)!=3').replace('/len(A)/2','/len(A)/len(records)')
    assert ast.dump(ast.parse(actual))==ast.dump(ast.parse(expected))
    expected=inspect.getsource(development_projection_v3.calibrate_nonfoot_frames).replace('len(records)!=2','len(records)!=3').replace('len(set(expected))!=2','len(set(expected))!=3').replace('exact_two_calibration_motions_required','exact_three_calibration_motions_required').replace('counts=[0,0]','counts=[0,0,0]').replace('.mean(0)/2','.mean(0)/len(records)').replace('motion_weights=[.5,.5]','motion_weights=[1/len(records)]*len(records)')
    assert ast.dump(ast.parse(inspect.getsource(h.calibrate_nonfoot_frames)))==ast.dump(ast.parse(expected))

def test_s7_implementation_byte_frozen():
    for ref in read(asset(OUT/'registration.json'))['s7_implementation']:verify_asset(ref)

@pytest.mark.parametrize('path',['/raw/s003/a.c3d','/han_s005/actor.osim','/han/s007/states.npz','/andy__9875/model.osim','/andy/5319/S2T2/states.npz','/Television_AssemblyPackaging.zip'])
def test_sealed_path_patterns(path):assert forbidden_path(path)

def test_three_action_nonfoot_mean_and_foot_identity():
    from scipy.spatial.transform import Rotation
    from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES
    records=[];expected=['a','b','c']
    for m in expected:
        A=np.tile(np.eye(4),(2,15,1,1));K=A.copy();A[:,:,:3,:3]=Rotation.from_euler('Y',20,degrees=True).as_matrix()
        records.append(dict(motion_id=m,role='calibration',frames=A,v1_target=K,rotation_valid=np.ones((2,15),bool)))
    result=h.calibrate_nonfoot_frames(records,expected)
    assert result['motion_weights']==[1/3]*3
    for name in ('LFoot','RFoot'):np.testing.assert_array_equal(result['segments'][name]['rotation'],np.eye(3))
    np.testing.assert_allclose(result['segments']['LHand']['rotation'],A[0,0,:3,:3],atol=1e-14)
    records[0]['role']='validation'
    with pytest.raises(PermissionError):h.calibrate_nonfoot_frames(records,expected)

@pytest.mark.parametrize('actor',ACTORS)
def test_han17_public_source_cache_has_true_observability(actor):
    from motiogen.evalkit.alignment.han_projection_source import HanProjectionSource
    source=HanProjectionSource(asset(OUT/'registration.json'),actor,OUT/'tests'/actor.replace('/','_')/'source.jsonl')
    m=next(m for m,r in source.access.rows.items() if r['role']=='calibration');r=source.load(m)
    assert r['frames'].shape[1:]==(15,4,4) and r['feature_reexpression_max']<=1e-8
    assert np.all(r['rotation_valid']<=r['direction_valid']) and np.all(r['direction_valid']<=r['position_valid'])
    assert source.proxy['marker_radius_m'] is None and source.proxy['actual_contact_observed'] is False
    source.verify_inputs()

def test_scope_entry_worker_and_evaluator_numerics_identical():
    def functions(p):
        s=p.read_text();return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)}
    for old,new,names in [('s7_fit_worker.py','s8_han_fit_worker.py',['execute']),('s7_evaluate.py','s8_han_evaluate.py',['head_at','evaluate'])]:
        a,b=functions(ROOT/'python/scripts'/old),functions(ROOT/'python/scripts'/new)
        assert all(a[n]==b[n] for n in names)

def test_registered_panel_is_independent_label_only_and_short_walk_exception():
    panel=read(asset(ROOT/'config/evalkit_osim_alignment_v1/s8_prep_han_stress_panel_v1.json'))
    assert len(panel['windows'])==16 and panel['D_routes']==128 and panel['fit_routes']==256
    reg=read(asset(OUT/'registration.json'))
    for actor in ACTORS:
        a=next(a for a in reg['actors'] if a['actor_id']==actor);cal={m['motion_id'] for m in a['motions'] if m['role']=='calibration'}
        rows=[r for r in panel['windows'] if r['actor_id']==actor];assert len(rows)==4 and len({r['family'] for r in rows})==4
        for w in rows:
            assert w['motion_id'] not in cal and w['role']=='validation'
            if w['family']=='walk':assert 0<w['duration_s']<5 and w['short_walk_exception']
            else:assert abs(w['duration_s']-5)<1e-12

@pytest.mark.parametrize('actor',ACTORS)
@pytest.mark.parametrize('arm',['B','C'])
def test_han_seven_hash_ready_capability(actor,arm):
    from motiogen.evalkit.alignment.core.han_fixed_actor import load_capability
    caps=read(asset(OUT/'capabilities.json'));item=next(r for r in caps['entries'] if (r['actor_id'],r['arm'])==(actor,arm));row=read(item['capability']);w=row['validation_windows'][0]
    c=load_capability(item['capability'],actor_id=actor,window_id=w,method='ardy',protocol_ref=caps['protocol'])
    assert c.actor_id==actor and c.position_initialization=='current_D_geometry_v2';c.verify()
    assert len(row['frozen_cache_receipt']['cache_fields'])==7

@pytest.mark.parametrize('field',['actor_cert_sha256','m_a_native_sha256','m_k_actor_sha256','head_neck_attachment_sha256','mapping_sha256','contract_sha256','solver_config_sha256'])
def test_every_cache_hash_tamper_rejected(field,tmp_path):
    from motiogen.evalkit.alignment.core.han_fixed_actor import load_capability
    from motiogen.evalkit.alignment.core._io import write_new
    caps=read(asset(OUT/'capabilities.json'));item=next(r for r in caps['entries'] if r['arm']=='C');row=read(item['capability']);row['frozen_cache_receipt']['cache_fields'][field]='0'*64
    ref=write_new(tmp_path/'changed.json',row)
    with pytest.raises(ValueError):load_capability(ref,actor_id=item['actor_id'],window_id=row['validation_windows'][0],method='ardy',protocol_ref=caps['protocol'])

@pytest.mark.parametrize('method',['motionlcm','ardy'])
def test_han_D_only_runtime_causality_and_read_seal(tmp_path,method):
    from motiogen.evalkit.alignment.core.han_fixed_actor import load_capability,FixedActorSolver
    from motiogen.evalkit.alignment.core.k2_fixed_actor import RuntimeReadSeal
    caps=read(asset(OUT/'capabilities.json'));item=next(r for r in caps['entries'] if r['arm']=='C');row=read(item['capability']);w=row['validation_windows'][0]
    c=load_capability(item['capability'],actor_id=item['actor_id'],window_id=w,method=method,protocol_ref=caps['protocol'])
    a=FixedActorSolver(c,method);b=FixedActorSolver(c,method);fk=a.projector.fk
    x=np.array([[fk.defaults[fk.index[n]] for n in fk.free]]);R,P=a.projector.canonical(x,np.eye(3)[None]);T=np.tile(np.eye(4),(1,15,1,1));T[...,:3,:3]=R;T[...,:3,3]=P
    current=dict(time=np.array([0.]),frames=T,position_valid=np.ones((1,15),bool),rotation_valid=np.full((1,15),method=='ardy'))
    original={k:np.repeat(v,3,axis=0) for k,v in current.items()};original['time']=np.array([0.,.05,.1])
    changed={k:v.copy() for k,v in original.items()};changed['frames'][2,:,:3,3]+=[.3,0,0]
    for i in range(3):
        left=a.step([w],{k:v[i:i+1].copy() for k,v in original.items()});right=b.step([w],{k:v[i:i+1].copy() for k,v in changed.items()})
        if i<2:
            for key in left:np.testing.assert_array_equal(left[key],right[key])
        else:assert not np.allclose(left['q'],right['q'],atol=1e-8,rtol=0)
    with pytest.raises(ValueError):a.step([w],dict(current,reference=T))
    fake=tmp_path/'R.npz';np.savez(fake,reference=T)
    with RuntimeReadSeal([]):
        with pytest.raises(PermissionError):np.load(fake)

def test_failed_conversion_never_creates_fit_plan():
    import importlib.util
    spec=importlib.util.spec_from_file_location('s8_launcher',ROOT/'python/scripts/s8_han_stress_run.py')
    # Script imports use the same explicit repository script directory as CLI.
    import sys
    sys.path.insert(0,str(ROOT/'python/scripts'))
    try:
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        gate=read(asset(OUT/'conversion_gate.json'));assert not gate['accepted'] and len(gate['records'])==128
        with pytest.raises(AssertionError):module.prepare()
        assert not (OUT/'fit_execution_plan.json').exists() and not (OUT/'fits').exists()
    finally:sys.path.remove(str(ROOT/'python/scripts'))

def test_rejected_conversion_loss_is_separate_from_native_roundtrip():
    d=read(asset(OUT/'conversion_diagnosis.json'))
    assert len(d['records'])==128 and d['native_rotation_routes']==96 and d['position_routes']==32
    assert d['native_FK_max_m']<=1e-10 and d['formula_max_deg']<=1e-8
    assert all(r['D_minus_R_A']['rms']>20 for r in d['records'])
    for r in d['records']:
        assert r['arm_squared_error_fraction']>.99999
        if r['method']=='primal':
            assert all(r['sides'][s]['equation_error_m']<1e-10 for s in ('L','R'))
