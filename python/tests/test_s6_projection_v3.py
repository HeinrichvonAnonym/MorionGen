"""Live v3 scope/identity gates and calibration/causality regression controls."""
import ast
import copy
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET
import numpy as np
import pytest
from motiogen.evalkit.alignment.core import development_projection_v3 as v3
from motiogen.evalkit.alignment.core import handoff_contract as h
from motiogen.evalkit.alignment.core._io import read,asset,write_new
from motiogen.evalkit.alignment.core.actor_projection import Projector
from motiogen.evalkit.alignment.core.causal_projection import CausalProjector
from test_handoff_architecture import dependencies
ROOT=Path(__file__).resolve().parents[2];CFG=ROOT/'config/evalkit_osim_alignment_v1'
OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_16dev_actor_projection')
ROWS=json.loads((CFG/'a_to_k_skeleton_contract_v2.json').read_text())['allowlist']


def request(row,cref=None):
    return v3.request_v3_actor(cref or asset(CFG/'a_to_k_skeleton_contract_v3.json'),row['source_id'],row['actor_id'],row['motions'][0],asset(CFG/'s6_projection_v3.json'))


@pytest.mark.parametrize('actor',v3.DEV_ACTORS)
def test_all_sixteen_v3_targets_and_detached_seven_hash_receipts(actor):
    row=next(r for r in ROWS if r['actor_id']==actor);target=request(row)
    assert target.actor_version=='v3';target.verify_unchanged()
    final=v3.verify_final_receipt(target,asset(OUT/actor.replace('/','__')/'frozen_actor_receipt_v3.json'))
    assert set(final['cache_fields'])==set(h.CACHE_FIELDS) and final['cache_key']==target.cache_identity
    assert not any(read(target.receipt.as_dict())[k] for k in h.FLAGS)


@pytest.mark.parametrize('row',[r for r in ROWS if r['partition']=='heldout_test'],ids=lambda r:r['actor_id'])
def test_heldout_refused_before_actor_evidence_open(row,monkeypatch):
    monkeypatch.setattr(h,'authorize_source',lambda *a:pytest.fail('Sealed actor evidence accessed'))
    with pytest.raises(h.HandoffRejected,match='heldout_test_sealed'):request(row)
    def forbidden(*a,**kw):pytest.fail('Registration I/O before excluded actor scope check')
    monkeypatch.setattr(v3,'read',forbidden)
    with pytest.raises(PermissionError,match='sixteen_development_only'):v3.DevelopmentAccess({},row['actor_id'],OUT/'unused.log')


@pytest.mark.parametrize('aid,motion,reason',[(f'andy/{a}','S1T1',r) for a,r in [('5124','retained_A_FAIL'),('909','source_excluded'),('2193','source_excluded'),('8524','source_excluded')]]+[
    ('andy/5319','S2T2','quarantined_motion'),('andy/5319','unknown','unregistered_motion'),('andy/unknown','S1T1','uncertified_source_or_actor')])
def test_denied_source_actor_and_motion_before_certificate(aid,motion,reason,monkeypatch):
    monkeypatch.setattr(h,'validate_a_certificate',lambda *a:pytest.fail('Denied source certificate opened'))
    with pytest.raises(h.HandoffRejected,match=reason):h.authorize_source(asset(CFG/'a_to_k_skeleton_contract_v3.json'),'andy_optical',aid,motion)


def test_source_capability_validation_is_unavailable_until_target_frozen(tmp_path):
    a=v3.DevelopmentAccess(asset(OUT/'registration.json'),'andy/5319',tmp_path/'access.jsonl')
    assert len(a.rows)==14 and 'S2T2' not in a.rows
    validation=next(m for m,r in a.rows.items() if r['role']=='validation')
    with pytest.raises(PermissionError,match='validation_before_target_freeze'):a.check(validation)
    with pytest.raises(PermissionError,match='unregistered'):a.check('S2T2')
    a.enable_evaluation(read(asset(OUT/'andy__5319/selected_freeze_v3.json')));assert a.check(validation)['role']=='validation'


@pytest.mark.parametrize('field',h.CACHE_FIELDS)
def test_every_hash_invalidates_v3_cache(field):
    d=read(asset(OUT/'andy__2274/frozen_actor_receipt_v3.json'));hashes=d['cache_fields'].copy();hashes[field]='0'*64
    assert h.cache_key(actor_id=d['actor_id'],actor_version='v3',**hashes)!=d['cache_key']


def clone(tmp_path,change):
    c=read(asset(CFG/'a_to_k_skeleton_contract_v3.json'));reg=read(c['target_registry']);e=next(r for r in reg['actors'] if r['actor_id']=='andy/2274');r=read(e['receipt'])
    p=tmp_path/'model.osim';p.write_bytes(Path(r['m_k_actor']['path']).read_bytes())
    if change in ('unlock','range','coupling'):
        tree=ET.parse(p)
        if change=='unlock':tree.find('.//Coordinate[@name="subtalar_angle_l"]/locked').text='false'
        elif change=='range':tree.find('.//Coordinate[@name="knee_angle_l"]/range').text='0 3.14'
        else:tree.find('.//CoordinateCouplerConstraint').find('.//coefficients').text='2 0'
        tree.write(p,encoding='utf-8',xml_declaration=True)
    r['m_k_actor']=asset(p)
    for key in ('head_neck_attachment','mapping'):
        d=read(r[key]);d['m_k_actor']=r['m_k_actor'];r[key]=write_new(tmp_path/(key+'.json'),d)
    e['receipt']=write_new(tmp_path/'receipt.json',r);c['target_registry']=write_new(tmp_path/'registry.json',reg)
    cref=write_new(tmp_path/'contract.json',c)
    if change=='model_hash':p.write_bytes(p.read_bytes()+b' ')
    if change=='head_hash':Path(r['head_neck_attachment']['path']).write_text('{}')
    if change=='mapping_missing':Path(r['mapping']['path']).unlink()
    return cref


@pytest.mark.parametrize('change',['unlock','range','coupling','model_hash','head_hash','mapping_missing'])
def test_v3_tampering_and_rehashed_unauthorized_changes_fail_closed(change,tmp_path):
    row=next(r for r in ROWS if r['actor_id']=='andy/2274')
    with pytest.raises(h.HandoffRejected):request(row,clone(tmp_path,change))


def test_clone_control_and_final_receipt_contract_identity(tmp_path):
    row=next(r for r in ROWS if r['actor_id']=='andy/2274');target=request(row,clone(tmp_path,None))
    assert target.actor_version=='v3'
    with pytest.raises(h.HandoffRejected,match='v3_cache_receipt_identity'):
        v3.verify_final_receipt(target,asset(OUT/'andy__2274/frozen_actor_receipt_v3.json'))


@pytest.mark.parametrize('actor',v3.DEV_ACTORS)
def test_all_actor_native_g1_future_mutation_and_motion_reset(actor):
    reg=read(asset(OUT/'registration.json'));p=Projector(read(asset(OUT/actor.replace('/','__')/'selected_freeze_v3.json')),reg);fk=p.fk
    x=np.tile([fk.defaults[fk.index[n]] for n in fk.free],(4,1));x[:,fk.fi['knee_angle_l']]=.4+np.arange(4)*.001;x[:,fk.fi['knee_angle_r']]=.4
    R,P=p.canonical(x,np.tile(np.eye(3),(4,1,1)));T=np.tile(np.eye(4),(4,15,1,1));T[...,:3,:3]=R;T[...,:3,3]=P
    r=dict(time=np.arange(4)*.01,frames=T,position_valid=np.ones((4,15),bool),rotation_valid=np.ones((4,15),bool))
    changed=copy.deepcopy(r);changed['frames'][3,:,:3,3]+=[.2,0,0];outputs=[]
    for data in (r,changed):
        s=CausalProjector(p,read(reg['protocol'])['causal_protocol'],'g1_locked_causal');z=[]
        for i in range(4):z.append(s.step(['a'],s.subset(data,[i])))
        reset=s.step(['new-motion'],s.subset(data,[0]));assert not reset['warm_start'][0];outputs.append(z)
    for i in range(3):
        for key in outputs[0][i]:np.testing.assert_array_equal(outputs[0][i][key],outputs[1][i][key])
    q=np.concatenate([z['q'] for z in outputs[0]])
    assert not q[:,[fk.index['subtalar_angle_l'],fk.index['subtalar_angle_r']]].any()


def test_nonfoot_calibration_cannot_use_validation_and_keeps_v1_feet():
    eye=np.tile(np.eye(4),(3,15,1,1));records=[dict(motion_id=str(i),role='calibration',rotation_valid=np.ones((3,15),bool),frames=eye,v1_target=eye) for i in range(2)]
    c=v3.calibrate_nonfoot_frames(records,['0','1']);assert c['validation_frames_used']==0
    for name in ('LFoot','RFoot'):assert c['segments'][name]['status']=='inherited_v1_foot';np.testing.assert_array_equal(c['segments'][name]['rotation'],np.eye(3))
    records[1]['role']='validation'
    with pytest.raises(PermissionError):v3.calibrate_nonfoot_frames(records,['0','1'])


def test_v3_architecture_direct_and_transitive_dependencies(tmp_path):
    manifest=json.loads((CFG/'active_architecture_v1.json').read_text());old=json.loads(subprocess.check_output(['git','-C',str(ROOT),'show','1ef04b55:config/evalkit_osim_alignment_v1/active_architecture_v1.json'],text=True))
    rows={r['path']:r for r in manifest['entries']};assert all(rows[r['path']]==r for r in old['entries']);prefix='motiogen.evalkit.alignment.';graph={}
    for name in ('osim_s6_projection.py','osim_s6_publication.py','osim_s6_regression.py','osim_s6_http_check.py','osim_s6_reporting.py'):
        path=ROOT/'python/scripts'/name;assert str(path.relative_to(ROOT)) in manifest['pilot_entrypoints']
        for n in ast.walk(ast.parse(path.read_text())):
            if isinstance(n,ast.ImportFrom) and n.module and n.module.startswith('motiogen.'):
                assert n.module.startswith(prefix+'core.') or n.module in {prefix+'projection_sources_v3',prefix+'projection_sources_temporal'}
    for entry in ('core.development_projection_v3','projection_sources_v3'):
        pending=[prefix+entry];seen=set()
        while pending:
            module=pending.pop()
            if module in seen:continue
            seen.add(module);path,imports=dependencies(module)
            if path is None:continue
            if module=='motiogen.degradation.reference':
                # Existing registered symbol-level native BVH exception, not
                # permission to execute its lazy historical K entrypoints.
                assert entry=='projection_sources_v3'
                assert any(r.get('module')==module and r['symbols']==['read_bvh_native'] for r in manifest['pilot_external_read_only_primitives'])
                tree=ast.parse(path.read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='read_bvh_native')
                assert not any(isinstance(n,(ast.Import,ast.ImportFrom)) for n in ast.walk(fn))
                calls={n.func.id for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)}
                assert calls<= {'parse_bvh','len','range','enumerate','NativeBVHReference','list'}
                assert not any(isinstance(n,ast.ImportFrom) and n.module and '.k.' in n.module for n in tree.body)
                imports=[]
            if module==prefix.rstrip('.') or module.startswith(prefix):assert rows[str(path.relative_to(ROOT))]['class'] in ({'active_core'} if entry.startswith('core.') else {'active_core','source_adapter'})
            else:assert module in {'motiogen.evalkit.k.actor_prior.contract','motiogen.evalkit.rom.geometry','motiogen.evalkit.rom.sets','motiogen.degradation.reference'}
            graph[module]=imports;pending.extend(imports)
    (tmp_path/'s6_dependency_graph.json').write_text(json.dumps(graph,indent=2)+'\n')


def test_v3_all_original_denominators_native_constraints_and_role_seal():
    reg=read(asset(OUT/'registration.json'));total=0;motions=0
    for a in reg['actors']:
        assert a['actor_id'] in v3.DEV_ACTORS and a['partition']=='development'
        assert sum(m['role']=='calibration' for m in a['motions'])==2
        if a['source_id']=='collaborate_bvh':assert [m['motion_id'] for m in a['motions'] if m['role']=='calibration']==sorted(m['motion_id'] for m in a['motions'])[:2]
        audit=read(asset(OUT/a['actor_id'].replace('/','__')/'audit/result.json'))
        assert audit['frames']==sum(m['expected_frames'] for m in a['motions']);total+=audit['frames'];motions+=len(a['motions'])
        for role,scopes in audit['scopes'].items():
            assert scopes['all']['frames']==scopes['domain']['knee_below_140']['frames']+scopes['domain']['knee_at_140']['frames']
        for n in audit['native_audits']:
            assert n['constraint_satisfaction_fraction']==1 and max(n['locked_coordinate_movement_rad'].values())==0
            assert n['coupling_max_error_rad']<=1e-12
            assert max(n[k] for k in ('native_export_position_max_m','native_export_matrix_max','canonical_position_max_m','canonical_matrix_max'))<=1e-10
        assert audit['causality_future_reads']==audit['noncalibration_parameter_updates']==0
    assert (total,motions)==(1720965,929)


def test_v3_frozen_output_aliases_rejected(tmp_path):
    target=request(next(r for r in ROWS if r['actor_id']=='andy/2274'))
    for mode in ('same','symlink','hardlink'):
        p=Path(target.model.path) if mode=='same' else tmp_path/(mode+'.osim')
        if mode=='symlink':p.symlink_to(target.model.path)
        if mode=='hardlink':p.hardlink_to(target.model.path)
        with pytest.raises(h.HandoffRejected,match='immutable_output_alias'):target.check_output(p)


@pytest.mark.parametrize('actor',['bvh/LAB/S2','andy/5319'])
def test_rehashed_registration_cannot_swap_calibration_and_validation(actor,tmp_path):
    r=read(asset(OUT/'registration.json'));a=next(a for a in r['actors'] if a['actor_id']==actor)
    c=next(m for m in a['motions'] if m['role']=='calibration');v=next(m for m in a['motions'] if m['role']=='validation')
    c['role'],v['role']='validation','calibration';ref=write_new(tmp_path/'changed_registration.json',r)
    with pytest.raises(PermissionError,match='registered_calibration_roles_changed'):v3.DevelopmentAccess(ref,actor,tmp_path/'unused_access.jsonl')


@pytest.mark.parametrize('actor',['andy/3327','andy/5319','andy/5521','andy/8410'])
def test_full_sweep_radius_omission_uses_pinned_source_semantics(actor,tmp_path):
    from motiogen.evalkit.alignment.projection_sources_v3 import DevelopmentSource
    source=DevelopmentSource(asset(OUT/'registration.json'),actor,tmp_path/'proxy_access.jsonl')
    proxy=source.proxy;assert proxy['marker_radius_m']==.00625
    assert read(proxy['radius_source'])['marker_radius_m']==.00625
    assert not proxy['actual_contact_observed'] and not proxy['dynamic_qualification']
    metadata=read(source.actor['source_mapping'])
    for side in ('L','R'):
        midpoint=(np.array(metadata['local_sites_m'][side+'HEE'])+metadata['local_sites_m'][side+'TOE'])/2
        expected=source.native.basis.T@(midpoint-np.array([0,.00625,0]))
        np.testing.assert_array_equal(proxy['points'][side+'Foot']['local_canonical_m'],expected)
    assert not source.access.data_refs


def test_freeze_rejects_old_output_root_and_foreign_geometry_before_write(tmp_path):
    reg=asset(OUT/'registration.json');geometry=read(asset(OUT/'andy__2274/selected_freeze_v3.json'))
    with pytest.raises(PermissionError,match='v3_external_output'):
        v3.freeze_readout(ROOT/'develop_logs/test_runs/forbidden_v3_output','andy/2274',geometry,None,reg,reuse=True)
    target=tmp_path/'foreign'
    with pytest.raises(PermissionError,match='v3_geometry_calibration_identity'):
        v3.freeze_readout(target,'andy/3327',geometry,None,reg,reuse=True)
    assert not target.exists()
