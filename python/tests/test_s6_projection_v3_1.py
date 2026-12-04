"""Full-population v3.1 receipts, immutable geometry and sealed held-out gates."""
import copy
import json
import subprocess
from pathlib import Path
import numpy as np
import pytest
from motiogen.evalkit.alignment.core import handoff_contract as h
from motiogen.evalkit.alignment.core import continuity_projection_v3_1 as v31
from motiogen.evalkit.alignment.core.development_projection_v3 import DEV_ACTORS
from motiogen.evalkit.alignment.core._io import read,asset,write_new
from motiogen.evalkit.alignment.core.actor_projection import Projector
from motiogen.evalkit.alignment import projection_sources_v3_1 as sources
from test_handoff_architecture import dependencies
from test_continuity_projection_v3_1 import record,run
ROOT=Path(__file__).resolve().parents[2];CFG=ROOT/'config/evalkit_osim_alignment_v1'
OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_v3_1_continuity_refresh')
ROWS=json.loads((CFG/'a_to_k_skeleton_contract_v3.json').read_text())['allowlist']

def request(row,ref=None):
    return v31.request_v3_1_actor(ref or asset(CFG/'a_to_k_skeleton_contract_v3_1.json'),row['source_id'],row['actor_id'],row['motions'][0],asset(CFG/'s6_projection_v3_1.json'))

@pytest.mark.parametrize('actor',DEV_ACTORS)
def test_ready_v3_1_reuses_exact_frozen_v3_geometry_and_seven_hashes(actor):
    target=request(next(r for r in ROWS if r['actor_id']==actor));target.verify_unchanged()
    r=read(target.receipt.as_dict());old=read(r['v3_geometry_evidence'])
    for key in ('m_k_actor','head_neck_attachment','mapping'):assert r[key]==old[key]
    assert read(r['head_neck_attachment'])['version']=='v3'
    receipt=v31.verify_final_receipt(target,asset(OUT/actor.replace('/','__')/'frozen_actor_receipt_v3_1.json'))
    assert set(receipt['cache_fields'])==set(h.CACHE_FIELDS)
    assert receipt['version']=='v3.1' and receipt['geometry_version']=='v3'

@pytest.mark.parametrize('row',[r for r in ROWS if r['partition']=='heldout_test'],ids=lambda r:r['actor_id'])
def test_sealed_actor_never_opens_actor_evidence(row,monkeypatch):
    monkeypatch.setattr(h,'authorize_source',lambda *args:pytest.fail('Heldout actor evidence read'))
    with pytest.raises(h.HandoffRejected,match='heldout_test_sealed'):request(row)
    monkeypatch.setattr(sources,'read',lambda *args:pytest.fail('Excluded source read'))
    with pytest.raises(PermissionError,match='sixteen_development_only'):sources.ContinuitySource({},row['actor_id'],OUT/'unused.log')

@pytest.mark.parametrize('aid,motion,reason',[(f'andy/{a}','S1T1',r) for a,r in [('5124','retained_A_FAIL'),('909','source_excluded'),('2193','source_excluded'),('8524','source_excluded')]]+[
    ('andy/5319','S2T2','quarantined_motion'),('andy/5319','unknown','unregistered_motion'),('andy/unknown','S1T1','uncertified_source_or_actor')])
def test_denied_before_certificate(aid,motion,reason,monkeypatch):
    monkeypatch.setattr(h,'validate_a_certificate',lambda *a:pytest.fail('Denied source certificate read'))
    with pytest.raises(h.HandoffRejected,match=reason):h.authorize_source(asset(CFG/'a_to_k_skeleton_contract_v3_1.json'),'andy_optical',aid,motion)

@pytest.mark.parametrize('field',h.CACHE_FIELDS)
def test_every_hash_invalidates_v3_1_cache(field):
    r=read(asset(OUT/'andy__2274/frozen_actor_receipt_v3_1.json'));hashes=r['cache_fields'].copy();hashes[field]='0'*64
    assert h.cache_key(actor_id=r['actor_id'],actor_version='v3.1',**hashes)!=r['cache_key']

def clone(tmp_path,change):
    c=read(asset(CFG/'a_to_k_skeleton_contract_v3_1.json'));reg=read(c['target_registry']);e=next(r for r in reg['actors'] if r['actor_id']=='andy/2274');r=read(e['receipt'])
    if change in ('m_k_actor','head_neck_attachment','mapping'):
        original=r[change];p=tmp_path/Path(original['path']).name;p.write_bytes(Path(original['path']).read_bytes());r[change]=asset(p)
    elif change=='version':r['geometry_version']='v2';c['geometry_version']='v2'
    elif change=='prior_receipt':r['v3_geometry_evidence']=next(a['receipt'] for a in read(read(c['reused_geometry_contract'])['target_registry'])['actors'] if a['actor_id']=='andy/3327')
    e['receipt']=write_new(tmp_path/'receipt.json',r);c['target_registry']=write_new(tmp_path/'registry.json',reg);return write_new(tmp_path/'contract.json',c)

@pytest.mark.parametrize('field',['m_k_actor','head_neck_attachment','mapping','version','prior_receipt'])
def test_rehashed_geometry_replacement_and_foreign_version_refused(field,tmp_path):
    with pytest.raises(h.HandoffRejected,match='v3_1_geometry_reuse_identity'):request(next(r for r in ROWS if r['actor_id']=='andy/2274'),clone(tmp_path,field))

def test_cloned_contract_control_and_final_receipt_binding(tmp_path):
    t=request(next(r for r in ROWS if r['actor_id']=='andy/2274'),clone(tmp_path,None))
    with pytest.raises(h.HandoffRejected,match='v3_1_cache_receipt_identity'):v31.verify_final_receipt(t,asset(OUT/'andy__2274/frozen_actor_receipt_v3_1.json'))
    with pytest.raises(h.HandoffRejected,match='immutable_output_alias'):t.check_output(t.model.path)

@pytest.mark.parametrize('actor',DEV_ACTORS)
def test_each_actor_current_only_native_solver_future_invariance(actor):
    reg=read(asset(OUT/'registration.json'));p=Projector(read(asset(OUT/actor.replace('/','__')/'selected_freeze_v3_1.json')),reg)
    r=record(p,4);b=copy.deepcopy(r);b['position_valid'][3]=False;b['rotation_valid'][3]=False;b['frames'][3]=np.nan
    a,z=run(p,r),run(p,b)
    for k in a:np.testing.assert_array_equal(a[k][:3],z[k][:3])
    q=a['q'];fk=p.fk;_,dp,dr=p.verify_native(q[:,[fk.index[n] for n in fk.free]]);assert max(dp,dr)<=1e-10
    assert not q[:,[fk.index['subtalar_angle_l'],fk.index['subtalar_angle_r']]].any()

def test_every_original_frame_and_source_cut_retained_native_readback():
    reg=read(asset(OUT/'registration.json'));total=motions=undefined=0
    for a in reg['actors']:
        result=read(asset(OUT/a['actor_id'].replace('/','__')/'audit/result.json'));total+=result['frames'];motions+=len(result['records'])
        assert result['model_hashes_unchanged'] and result['input_hashes_unchanged'] and result['all_original_frames_retained']
        for role,s in result['scopes'].items():
            assert s['all']['frames']==s['domain']['knee_below_140']['frames']+s['domain']['knee_at_140']['frames']
            assert s['all']['frames']==s['domain']['fixed_v3_knee_below_140']['frames']+s['domain']['fixed_v3_knee_at_140']['frames']
        for ref in result['records']:
            r=read(ref);d=r['dynamics'];n=r['native_audit'];undefined+=d['undefined_frames']
            assert r['source_audit']['all_events_identical'] and r['history']['future_reads']==0
            assert r['frames']==d['defined_frames']+d['undefined_frames']
            assert d['undefined_frames']==d['short_observed_segment_frames']+d['no_observation_frames']
            assert max(n[k] for k in ('native_export_position_max_m','native_export_matrix_max','canonical_position_max_m','canonical_matrix_max'))<=1e-10
            assert n['constraint_satisfaction_fraction']==1 and max(n['locked_coordinate_movement_rad'].values())==0 and n['coupling_max_error_rad']<=1e-12
    assert (motions,total,undefined)==(929,1720965,6796)

def test_only_new_modules_registered_no_historical_or_offline_solver_dependency(tmp_path):
    current=json.loads((CFG/'active_architecture_v1.json').read_text());old=json.loads(subprocess.check_output(['git','-C',str(ROOT),'show','4c9a187a:config/evalkit_osim_alignment_v1/active_architecture_v1.json'],text=True))
    rows={r['path']:r for r in current['entries']};assert all(rows[r['path']]==r for r in old['entries']);graph={};prefix='motiogen.evalkit.alignment.'
    for entry in ('core.continuity_projection_v3_1','core.continuity_audit_v3_1','projection_sources_v3_1'):
        pending=[prefix+entry];seen=set()
        while pending:
            module=pending.pop()
            if module in seen:continue
            seen.add(module);path,imports=dependencies(module)
            if path is None:continue
            if module.startswith(prefix):assert rows[str(path.relative_to(ROOT))]['class'] in ({'active_core'} if entry.startswith('core.') else {'active_core','source_adapter'})
            else:assert module in {'motiogen.evalkit.k.actor_prior.contract','motiogen.evalkit.rom.geometry','motiogen.evalkit.rom.sets'}
            graph[module]=imports;pending.extend(imports)
        if entry=='core.continuity_projection_v3_1':assert prefix+'core.continuity_audit_v3_1' not in seen
    (tmp_path/'v3_1_dependency_graph.json').write_text(json.dumps(graph,indent=2)+'\n')
