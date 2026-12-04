"""S7-1 synthetic actor controls; no reference motion payloads are opened."""
import copy
import json
from pathlib import Path
import numpy as np
import pytest
from motiogen.evalkit.alignment.core._io import asset,read,write_new
from motiogen.evalkit.alignment.core.handoff_contract import CACHE_FIELDS,cache_key,HandoffRejected
from motiogen.evalkit.alignment.core.development_projection_v3 import DEV_ACTORS
from motiogen.evalkit.alignment.core.k2_fixed_actor import (load_capability,FixedActorSolver,
    validate_settings,FORBIDDEN,architecture_channels,domain_diagnostic,RuntimeReadSeal,require_development)

ROOT=Path(__file__).resolve().parents[2]
PROTOCOL=asset(ROOT/'config/evalkit_osim_alignment_v1/s7_k2_fixed_actor_v1.json')
OUT=Path(read(PROTOCOL)['output_root'])
CAPS=read(asset(OUT/'capabilities_verified.json'))['entries']
PANEL=read(asset(ROOT/'config/evalkit_osim_alignment_v1/s7_development_panel_v1.json'))


def cap(actor=DEV_ACTORS[0],arm='C'):
    row=next(r for r in CAPS if r['actor_id']==actor and r['arm']==arm)
    window=next(w['window_id'] for w in PANEL['windows'] if w['actor_id']==actor)
    return load_capability(row['capability'],actor_id=actor,window_id=window,method='ardy',protocol_ref=PROTOCOL),window


@pytest.mark.parametrize('actor',DEV_ACTORS)
def test_all_development_actors_fixed_model_ready(actor):
    c,_=cap(actor);f=read(c.freeze);assert f['actor_id']==actor and f['version']=='v3'
    assert c.identity and len(c.allowed_windows)==2;c.verify()


@pytest.mark.parametrize('actor',['bvh/Television_AssemblyPackaging/S01','bvh/Television_AssemblyPackaging/S02',
    'bvh/Television_AssemblyPackaging/S03','bvh/Television_AssemblyPackaging/S04','bvh/Television_AssemblyPackaging/S05',
    'andy/541','andy/5535','andy/9266','andy/9875','andy/5124','andy/909','andy/2193','andy/8524','han/s003','han/s005','han/s007','unknown'])
def test_sealed_rejected_before_any_file_access(actor):
    with RuntimeReadSeal() as seal:
        with pytest.raises(HandoffRejected):require_development(actor)
    assert not seal.opens and not seal.denials


@pytest.mark.parametrize('field',CACHE_FIELDS)
def test_each_of_seven_hashes_invalidates_cache(field):
    c,_=cap();r=read(next(x['capability'] for x in CAPS if x['actor_id']==c.actor_id and x['arm']=='C'))['frozen_cache_receipt']
    h=dict(r['cache_fields']);h[field]='a'*64
    assert cache_key(actor_id=c.actor_id,actor_version=r['version'],**h)!=r['cache_key']


@pytest.mark.parametrize('key',FORBIDDEN+('unlock','range_extension','reference','multi_start'))
def test_per_clip_overrides_and_reference_hints_forbidden(key):
    with pytest.raises(ValueError):validate_settings({key:True})
    with pytest.raises(ValueError):validate_settings({'nested':{key:True}})


def synthetic(p):
    fk=p.fk;x=np.tile([fk.defaults[fk.index[n]] for n in fk.free],(4,1))
    for side in ('l','r'):x[:,fk.fi['knee_angle_'+side]]=.4
    x[:,fk.fi['pelvis_ty']]=1
    R,P=p.canonical(x,np.tile(np.eye(3),(4,1,1)))
    T=np.tile(np.eye(4),(4,15,1,1));T[...,:3,:3]=R;T[...,:3,3]=P
    return dict(time=np.arange(4)/20,frames=T,position_valid=np.ones((4,15),bool),rotation_valid=np.ones((4,15),bool))


def run(s,w,r):
    rows=[]
    with RuntimeReadSeal() as guard:
        for i in range(len(r['time'])):rows.append(s.step([w],{k:v[i:i+1].copy() for k,v in r.items()}))
    assert not guard.opens
    return {k:np.concatenate([row[k] for row in rows]) for k in rows[0]}


def test_synthetic_known_geometry_causality_and_native_readback():
    c,w=cap();s=FixedActorSolver(c,'ardy');r=synthetic(s.projector);changed=copy.deepcopy(r)
    changed['frames'][3,:,:3,3]+=[.2,0,.1]
    a=run(s,w,r);b=run(FixedActorSolver(c,'ardy'),w,changed)
    for k in a:np.testing.assert_array_equal(a[k][:3],b[k][:3])
    assert np.all(a['solver_status']==1)
    assert np.max(abs(a['target_transforms']-r['frames']))<1e-4
    fk=s.projector.fk;x=a['q'][:,[fk.index[n] for n in fk.free]]
    _,dp,dr=s.projector.verify_native(x);assert max(dp,dr)<=1e-10
    assert np.all(x>=fk.lo) and np.all(x<=fk.hi)
    for side in ('l','r'):assert np.all(a['q'][:,fk.index['subtalar_angle_'+side]]==0)
    s.close()


@pytest.mark.parametrize('method',['motionlcm','omnicontrol'])
def test_positions_do_not_acquire_axial_observations(method):
    c,w=cap();s=FixedActorSolver(c,method);r=synthetic(s.projector)
    with pytest.raises(HandoffRejected,match='position_only'):s.step([w],{k:v[:1] for k,v in r.items()})
    r['rotation_valid'][:]=False
    a=run(s,w,r);assert np.isfinite(a['q']).all()
    with pytest.raises(HandoffRejected,match='D_only'):s.step([w],{**{k:v[:1] for k,v in r.items()},'reference':r})


def test_dual_channels_keep_native_deep_knee_and_flag_mechanical_domain():
    T=np.tile(np.eye(4),(1,15,1,1));T[0,9,:3,3]=[0,1,0];T[0,11,:3,3]=[0,0,0]
    T[0,13,:3,3]=[.5,np.sqrt(3)/2,0]
    r=dict(time=np.array([0.]),frames=T,position_valid=np.ones((1,15),bool),rotation_valid=np.ones((1,15),bool))
    d=domain_diagnostic(r);assert d['input_geometric_knee_deg'][0,0]==pytest.approx(150)
    assert d['outside_musculoskeletal_domain'][0]
    for m in ('ardy','chois','closd','dart','kimodo','primal'):
        a=architecture_channels(m);assert a['native_kinematics'] and not a['native_knee_clipped'] and a['mechanical_projection']


def test_reference_open_and_aliases_denied(tmp_path):
    p=tmp_path/'R.npz';p.write_bytes(b'sealed');alias=tmp_path/'alias';alias.symlink_to(p)
    with RuntimeReadSeal():
        with pytest.raises(PermissionError):p.read_bytes()
        with pytest.raises(PermissionError):alias.read_bytes()
    c,_=cap();f=read(c.freeze)
    with pytest.raises(HandoffRejected):c.check_output(f['model']['path'])


def test_all_panel_rows_are_validation_and_exclude_isolated_motion():
    assert len(PANEL['windows'])==32 and len({w['actor_id'] for w in PANEL['windows']})==16
    for w in PANEL['windows']:
        a=next(a for a in PANEL['actors'] if a['actor_id']==w['actor_id'])
        assert w['role']=='validation' and w['motion_id'] in a['validation_motions']
        assert w['motion_id'] not in a['calibration_motion_ids']
        assert not (w['actor_id']=='andy/5319' and w['motion_id']=='S2T2')


def test_mixed_format_batch_has_independent_histories():
    c,w=cap();s=FixedActorSolver(c,'ardy');r=synthetic(s.projector)
    current={k:np.repeat(v[:1],2,axis=0) for k,v in r.items()};current['rotation_valid'][1]=False
    batch=s.step_routes(['rotation','points'],[w,w],['ardy','motionlcm'],current)
    a=FixedActorSolver(c,'ardy').step([w],{k:v[:1] for k,v in current.items()})
    b=FixedActorSolver(c,'motionlcm').step([w],{k:v[1:] for k,v in current.items()})
    np.testing.assert_allclose(batch['q'],np.concatenate([a['q'],b['q']]),rtol=0,atol=1e-12)
    with pytest.raises(HandoffRejected,match='route_identity'):
        s.step_routes(['rotation','points'],[w,w],['motionlcm','ardy'],{**current,'rotation_valid':np.zeros((2,15),bool)})


@pytest.mark.parametrize('change',['range','locked','coupling'])
def test_native_domain_lock_and_coupler_mutations_detected(tmp_path,change):
    import xml.etree.ElementTree as ET
    from motiogen.evalkit.alignment.core.handoff_contract import verify_model
    c,_=cap();f=read(c.freeze);tree=ET.parse(f['model']['path'])
    if change=='range':tree.getroot().find('.//Coordinate[@name="knee_angle_l"]/range').text='0 3.141592653589793'
    elif change=='locked':tree.getroot().find('.//Coordinate[@name="subtalar_angle_l"]/locked').text='false'
    else:tree.getroot().find('.//CoordinateCouplerConstraint/coupled_coordinates_function/LinearFunction/coefficients').text='2 0'
    p=tmp_path/'tampered.osim';tree.write(p)
    assert verify_model(p,read(c.model_contract))


def test_declared_closd_right_basis_is_not_transposed():
    from motiogen.evalkit.alignment.s7_formats import decode
    row=next(w for w in PANEL['windows'] if w['k4_window_key'])['k4_routes']['closd']
    _,m=decode('closd',row['inputs']);rig=m['rig'];rest=np.array(rig['neutral_joints']);parents=rig['parents']
    P=m['native_positions'];R=m['fk_rotations'];fk=np.empty_like(P);fk[:,0]=P[:,0]
    for j,p in enumerate(parents[1:],1):fk[:,j]=fk[:,p]+R[:,p]@(rest[j]-rest[p])
    assert np.max(abs(fk-P))<=1e-10


def test_all_256_conversions_have_independent_native_acceptance():
    report=read(asset(OUT/'independent_conversion_acceptance_v3.json'))
    assert report['accepted'] and report['passed']==report['routes']==256 and not report['failures']
    for ref in report['records']:
        row=read(ref);assert row['status']=='passed' and row['no_K_fit_used']
        if isinstance(row['native_fk'],dict):
            assert row['native_fk']['native_FK_position_max_m']<=1e-10 and row['world_formula_max_error_deg']<=1e-8


def test_template_canonical_layout_and_independent_native_fk(tmp_path):
    from motiogen.evalkit.alignment.core.s7_metrics import native_readback
    c,w=cap(arm='B');s=FixedActorSolver(c,'ardy');r=synthetic(s.projector);ledger=run(s,w,r)
    ledger.update(time=r['time'],coordinate_names=np.array(s.projector.fk.names))
    check=native_readback(s.projector,ledger,tmp_path)
    assert check['canonical_position_max_m']<=1e-10


def test_previous_template_layout_rejected_before_solving():
    old=read(asset(OUT/'capabilities.json'))['entries'];row=next(r for r in old if r['arm']=='B')
    w=next(w['window_id'] for w in PANEL['windows'] if w['actor_id']==row['actor_id'])
    with pytest.raises(HandoffRejected,match='canonical_segment_order'):
        load_capability(row['capability'],actor_id=row['actor_id'],window_id=w,method='ardy',protocol_ref=PROTOCOL)


def test_complete_native_schemas_and_no_extra_observations():
    index=read(asset(OUT/'format_completion/conversion_acceptance.json'))
    from motiogen.evalkit.alignment.s7_formats import arrays,decode,Y_TO_Z
    from motiogen.evalkit.alignment.point_sources import decode_humanml_ric
    assert index['conversion_gate_passed'] and len(index['changed_routes'])==14
    for ref in index['records']:
        row=read(ref)
        if 'format_completion' not in row:continue
        refs=row['native_inputs'];find=lambda suffix:next(r for r in refs if r['path'].endswith(suffix))
        d,_=decode(row['method'],refs)
        if row['method']=='chois':
            z=arrays(find('/motion.npz'));assert z['joints'].shape[1]==24 and not z['position_valid'][:,-2:].any()
            assert arrays(find('/raw/native_prediction.npz'))['global_rotations'].shape[1]==22
        elif row['method']=='closd':
            assert arrays(find('/motion.npz'))['joints'].shape[1]==22
            assert arrays(find('/native_physics.npz'))['joints'].shape[1]==24
        elif row['method']=='primal':
            context=arrays(find('/initial_history.npz'));assert context['pose'].shape==(1,2,69)
            assert max(context['times'])<d['time'][0]
        else:
            z=arrays(find('/raw/features.npz'));f=z['features'][0,0]
            assert f.shape==(len(d['time']),263) and np.isfinite(f).all()
            assert not d['rotation_valid'].any() and not z['rotation_6d_observed']
            decoded=decode_humanml_ric(f);decoded[:,:,[0,2]]+=z['world_origin_xz']
            points=arrays(find('/motion.npz'))['joints']@Y_TO_Z
            np.testing.assert_allclose(decoded,points,atol=1e-12,rtol=0)


def test_humanml_encoder_directions_are_derived_not_full_body_rotation():
    from motiogen.evalkit.alignment.s7_humanml_codec import encode,CHAINS,AXES
    from motiogen.evalkit.alignment.humanml_observations import observe,point_directions,position_parents
    from motiogen.evalkit.alignment.s7_formats import arrays,Y_TO_Z
    index=read(asset(OUT/'format_completion/conversion_acceptance.json'))
    ref=next(read(r) for r in index['records'] if read(r)['method']=='omnicontrol' and 'format_completion' in read(r))
    f=arrays(next(r for r in ref['native_inputs'] if r['path'].endswith('/raw/features.npz')))['features'][0,0]
    # Exercise a nonsingular fixed heading. On real heading sign crossings,
    # the publisher's arcsin quaternion delta has a separately reported loss;
    # it is not legal to assert full directions survive that codec boundary.
    first=observe(f,CHAINS,AXES)['points_m'][0]
    obs=observe(encode(np.repeat(first[None],10,axis=0)),CHAINS,AXES)
    np.testing.assert_allclose(obs['encoded_bone_directions'],point_directions(obs['points_m'],position_parents(CHAINS)),atol=1e-10,rtol=0)
    probe=read(asset(OUT/'format_completion/publisher_equations_probe.json'))
    assert probe['passed'] and len(probe['routes'])==14
    assert max(r['encoder_equations_max_abs'] for r in probe['routes'])<=1e-10


@pytest.mark.parametrize('method',['ardy','chois','closd','dart','kimodo','primal','motionlcm','omnicontrol'])
def test_declared_input_rig_preserves_canonical_semantic_identity(method):
    from motiogen.evalkit.alignment.s7_degradation import build_rig,source_rest,retarget
    from motiogen.evalkit.alignment.s7_formats import public_names,SEGMENTS
    from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES
    actor=PANEL['actors'][0];rig=build_rig(actor,method,ROOT);rest,B=source_rest(actor);names=public_names(rig['names'])
    T=np.tile(np.eye(4),(3,15,1,1));T[...,:3,3]=rest;T[...,:3,:3]=B
    record=dict(time=np.arange(3)/30,frames=T,position_valid=np.ones((3,15),bool),rotation_valid=np.ones((3,15),bool))
    P,_,_,_=retarget(record,rig)
    for i,body in enumerate(CANONICAL_BODIES):
        j=names.index(SEGMENTS[body]);assert rig['source_nodes'][j]==body
        np.testing.assert_array_equal(rig['neutral_joints'][j],rest[i])
        np.testing.assert_allclose(P[:,j],np.broadcast_to(rest[i],(3,3)),atol=1e-10,rtol=0)


@pytest.mark.parametrize('method',['primal','omnicontrol'])
def test_fresh_export_preserves_past_context_and_codec_clock(method,tmp_path):
    import importlib.util
    from motiogen.evalkit.alignment.s7_degradation import build_rig,source_rest
    from motiogen.evalkit.alignment.s7_formats import decode,public_names,SEGMENTS
    from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES
    spec=importlib.util.spec_from_file_location('s7_export_fresh',ROOT/'python/scripts/s7_export_panel.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    actor=PANEL['actors'][0];rig=build_rig(actor,method,ROOT);rest,B=source_rest(actor)
    T=np.tile(np.eye(4),(20,15,1,1));T[...,:3,3]=rest;T[...,:3,:3]=B
    r=dict(time=np.arange(20)/30,frames=T,position_valid=np.ones((20,15),bool),rotation_valid=np.ones((20,15),bool))
    refs,encoded=module.export_sample(method,r,r['time'][4:15],rig,tmp_path/method)
    d,_=decode(method,refs);P=encoded[0];names=public_names(rig['names']);ids=[names.index(SEGMENTS[b]) for b in CANONICAL_BODIES]
    np.testing.assert_allclose(d['frames'][...,:3,3][d['position_valid']],P[:,ids][d['position_valid']],atol=1e-10,rtol=0)
    assert len(d['time'])==(10 if method=='omnicontrol' else 11)
