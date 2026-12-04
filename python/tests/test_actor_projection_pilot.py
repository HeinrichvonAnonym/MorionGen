"""Development isolation and real frozen pilot acceptance; no held-out data IO."""
import ast
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import shutil
from dataclasses import replace
import xml.etree.ElementTree as ET
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment.core import handoff_contract as h
from motiogen.evalkit.alignment.core._io import read, asset, write_new
from motiogen.evalkit.alignment.core.pilot_access import PilotAccess
from motiogen.evalkit.alignment.core.actor_projection import Projector, errors, feature_masks
from motiogen.evalkit.alignment.core import certification
from motiogen.evalkit.alignment.core.actor_projection_audit import foot_proxy_errors
from motiogen.evalkit.alignment.core.partitions import PILOT_ACTORS
from test_handoff_architecture import dependencies

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'develop_logs/test_runs/20261128_dev_actor_projection_pilot'
CFG=ROOT/'config/evalkit_osim_alignment_v1'
REG=asset(Path(os.environ.get('PILOT_REGISTRATION_PATH',str(OUT/'registration.json'))))
CONTRACT=CFG/'a_to_k_skeleton_contract_v1.json'
ROWS=json.loads(CONTRACT.read_text())['allowlist']


@pytest.mark.parametrize('row',[r for r in ROWS if r['actor_id'] not in PILOT_ACTORS],ids=lambda r:r['actor_id'])
def test_unready_and_heldout_reject_before_actor_io(row,monkeypatch):
    def forbidden(*a,**kw):raise AssertionError('Actor evidence must not be opened')
    monkeypatch.setattr(h,'authorize_source',forbidden)
    reason='heldout_test_sealed' if row['partition']=='heldout_test' else 'target_not_ready'
    with pytest.raises(h.HandoffRejected,match=reason):
        h.request_actor(asset(CONTRACT),row['source_id'],row['actor_id'],row['motions'][0],actor_version='v1',solver_config=REG)


@pytest.mark.parametrize('row',[r for r in ROWS if r['partition']=='heldout_test'],ids=lambda r:r['actor_id'])
def test_seal_cannot_be_bypassed_via_source_admission(row,monkeypatch):
    monkeypatch.setattr(h,'validate_a_certificate',lambda *a:pytest.fail('Sealed actor certificate read'))
    with pytest.raises(h.HandoffRejected,match='heldout_test_sealed'):
        h.authorize_source(asset(CONTRACT),row['source_id'],row['actor_id'],row['motions'][0])


@pytest.mark.parametrize('actor',PILOT_ACTORS)
def test_noncalibration_is_inaccessible_before_one_way_freeze(actor,tmp_path):
    a=PilotAccess(REG,actor,tmp_path/'access.jsonl')
    with pytest.raises(AttributeError):a.phase='evaluation'
    for motion,row in a.rows.items():
        if row['role']=='calibration':assert a.check(motion)==row
        else:
            with pytest.raises(PermissionError,match='validation_before_target_freeze'):a.check(motion)
    with pytest.raises(PermissionError,match='unregistered_pilot_motion'):a.check('unknown')
    a.enable_evaluation(json.loads((OUT/actor.replace('/','__')/'selected_freeze.json').read_text()))
    with pytest.raises(PermissionError,match='evaluation_already_frozen'):
        a.enable_evaluation(json.loads((OUT/actor.replace('/','__')/'selected_freeze.json').read_text()))
    for motion in a.rows:a.check(motion)
    with pytest.raises(PermissionError,match='unregistered_motion_asset'):
        a.array(next(iter(a.rows)),REG)


@pytest.mark.parametrize('actor',[r['actor_id'] for r in ROWS if r['actor_id'] not in PILOT_ACTORS])
def test_only_two_actor_capabilities_can_be_constructed(actor,tmp_path):
    with pytest.raises(PermissionError,match='pilot_scope_only'):PilotAccess(REG,actor,tmp_path/'audit')


@pytest.mark.parametrize('actor',PILOT_ACTORS)
def test_native_jacobian_and_known_state_recovery(actor):
    f=json.loads((OUT/actor.replace('/','__')/'selected_freeze.json').read_text());p=Projector(f,read(REG));fk=p.fk
    rng=np.random.default_rng(6);x=np.array([[fk.defaults[fk.index[n]] for n in fk.free]]*3)
    x+=rng.uniform(-.01,.01,x.shape);x=np.clip(x,fk.lo,fk.hi)
    r,pos=p.canonical(x,np.tile(np.eye(3),(3,1,1)));T=np.tile(np.eye(4),(3,15,1,1));T[...,:3,:3]=r;T[...,:3,3]=pos
    rec={'frames':T,'position_valid':np.ones((3,15),bool),'rotation_valid':np.ones((3,15),bool)}
    residual,J=p.residual(x,rec,True);assert np.max(abs(residual))==0
    for i in range(len(fk.free)):
        plus=x.copy();minus=x.copy();plus[:,i]+=1e-6;minus[:,i]-=1e-6
        assert np.max(abs((p.residual(plus,rec)-p.residual(minus,rec))/2e-6-J[:,:,i]))<1e-8
    q,pe,re=p.verify_native(x);assert max(pe,re)<1e-10
    fitted,target,status,_,pg=p.solve(rec)
    assert (status==1).all() and pg.max()<=1e-6
    assert np.linalg.norm(target[...,:3,3]-T[...,:3,3],axis=-1).max()<1e-4
    # Missing rotations never become zero-error observations.
    rec['rotation_valid'][:]=False
    _,jr=p.residual(x,rec,True)
    assert not np.any(jr[:,45:])


@pytest.mark.parametrize('change',['unlock_subtalar','expand_ROM','coupling','MASI_body'])
def test_rehashed_mutated_model_still_rejected_by_registered_family(change,tmp_path):
    f=read(json.loads((OUT/'bvh__AirplaneRiveting__S01/selected_freeze.json').read_text()))
    tree=ET.parse(f['model']['path']);m=tree.getroot().find('Model')
    if change=='unlock_subtalar':m.find('.//Coordinate[@name="subtalar_angle_l"]/locked').text='false'
    elif change=='expand_ROM':m.find('.//Coordinate[@name="ankle_angle_l"]/range').text='-10 10'
    elif change=='coupling':m.find('.//CoordinateCouplerConstraint/coupled_coordinates_function/LinearFunction/coefficients').text='2 0'
    else:ET.SubElement(m.find('BodySet/objects'),'Body',{'name':'MASI_neck'})
    path=tmp_path/'modified.osim';tree.write(path)
    with pytest.raises(h.HandoffRejected,match='target_configuration_changed'):
        h._audit_target(asset(path),h.load_contract(asset(CONTRACT)),{'fixed_configuration_sha256':h.target_fingerprint(path)})


@pytest.mark.parametrize('actor',PILOT_ACTORS)
def test_final_two_layer_readiness_and_immutable_aliases(actor,tmp_path):
    row=next(r for r in ROWS if r['actor_id']==actor)
    target=h.request_actor(asset(CONTRACT),row['source_id'],actor,row['motions'][0],actor_version='v1',solver_config=REG)
    assert len(target.cache_identity)==64
    last=h.request_actor(asset(CONTRACT),row['source_id'],actor,row['motions'][-1],actor_version='v1',solver_config=REG)
    assert last.model==target.model and last.attachment==target.attachment and last.cache_identity==target.cache_identity
    for mode in ['same','hardlink','symlink']:
        alias=Path(target.model.path) if mode=='same' else tmp_path/(mode+'.osim')
        guarded=target
        if mode=='hardlink':
            # A system-disk v1 model cannot be hardlinked across filesystems.
            # Exercise the identical guard against a pinned disposable copy on
            # the output filesystem; the real v1 model remains read-only.
            fixture=tmp_path/'pinned_hardlink_fixture.osim'
            shutil.copyfile(target.model.path,fixture)
            ref=h.AssetRef.checked(asset(fixture))
            guarded=replace(target,protected_assets=target.protected_assets+(ref,))
            os.link(fixture,alias)
        if mode=='symlink':alias.symlink_to(target.model.path)
        with pytest.raises(h.HandoffRejected,match='immutable_output_alias'):guarded.check_output(alias)
    target.verify_unchanged()


def test_partition_cannot_be_relabelled_or_unsealed(tmp_path):
    for key,value in [('phase','final'),('heldout_access','allowed'),('final_unseal_protocol',{'enabled':True})]:
        d=json.loads(CONTRACT.read_text());d['partition_policy'][key]=value
        ref=write_new(tmp_path/(key+'.json'),d)
        with pytest.raises(h.HandoffRejected):h.load_contract(ref)
    d=json.loads(CONTRACT.read_text());next(r for r in d['allowlist'] if r['partition']=='heldout_test')['partition']='development'
    with pytest.raises(h.HandoffRejected):h.load_contract(write_new(tmp_path/'partition.json',d))


def test_seal_rejects_file_descriptor_symlink_and_hardlink_without_reading_heldout(tmp_path):
    # Synthetic bytes, not a held-out asset. The audit hook runs in a disposable
    # process and must deny every alias before opening even these fixture bytes.
    sealed=tmp_path/'andy_541';sealed.mkdir();p=sealed/'states.npz';p.write_bytes(b'synthetic')
    alias=tmp_path/'hardlink.npz';os.link(p,alias);sym=tmp_path/'symlink.npz';sym.symlink_to(p)
    code="""
import os,json,sys
from motiogen.evalkit.alignment.core.pilot_access import install_heldout_read_seal
contract=json.load(open(sys.argv[1])); fd=os.open(sys.argv[2],os.O_RDONLY)
events=install_heldout_read_seal(contract,None,[{'path':sys.argv[2]}])
for path in [*sys.argv[2:],fd]:
 try:open(path,'rb')
 except PermissionError:pass
 else:raise AssertionError(path)
assert len(events)==4
"""
    subprocess.run([sys.executable,'-B','-c',code,str(CONTRACT),str(p),str(alias),str(sym)],check=True)


def test_new_pilot_transitive_dependencies_have_no_historical_imports(tmp_path):
    catalog=json.loads((CFG/'active_architecture_v1.json').read_text());classes={e['path']:e['class'] for e in catalog['entries']}
    prefix='motiogen.evalkit.alignment.';graph={}
    for entry in ['core.actor_projection','core.actor_projection_audit','core.target_kinematics','core.pilot_access','core.partitions','projection_sources']:
        pending=[prefix+entry];seen=set()
        while pending:
            mod=pending.pop()
            if mod in seen:continue
            seen.add(mod);path,imports=dependencies(mod)
            if path is None:continue
            if mod=='motiogen.degradation.reference':
                # This existing source adapter calls ONLY read_bvh_native. Its
                # legacy read_bvh/sample functions have lazy K imports that are
                # neither imported nor reachable from that named primitive.
                tree=ast.parse(path.read_text())
                fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='read_bvh_native')
                assert not any(isinstance(n,(ast.Import,ast.ImportFrom)) for n in ast.walk(fn))
                calls={n.func.id for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)}
                assert calls<= {'parse_bvh','len','range','enumerate','NativeBVHReference','list'}
                assert not any(isinstance(n,ast.ImportFrom) and n.module and '.k.' in n.module for n in tree.body)
                imports=[]
            graph[mod]=imports
            if mod==prefix.rstrip('.') or mod.startswith(prefix):
                assert classes[str(path.relative_to(ROOT))] in ({'active_core'} if entry.startswith('core.') else {'active_core','source_adapter'})
            else:
                assert mod in {'motiogen.evalkit.k.actor_prior.contract','motiogen.evalkit.rom.sets','motiogen.evalkit.rom.geometry',
                               'motiogen.degradation.reference'},mod
            pending+=imports
    (tmp_path/'pilot_dependencies.json').write_text(json.dumps(graph,indent=2)+'\n')


@pytest.mark.parametrize('field',h.CACHE_FIELDS)
def test_each_seven_cache_hashes_invalidates(field):
    fields={k:'0'*64 for k in h.CACHE_FIELDS};initial=h.cache_key(actor_id='andy/2274',actor_version='v1',**fields)
    fields[field]='1'*64
    assert initial!=h.cache_key(actor_id='andy/2274',actor_version='v1',**fields)


def test_public_readout_world_basis_invariance_and_missing_singular_channels():
    f=json.loads((OUT/'bvh__AirplaneRiveting__S01/selected_freeze.json').read_text());p=Projector(f,read(REG));fk=p.fk
    x=np.array([[fk.defaults[fk.index[n]] for n in fk.free]])
    x[:,fk.fi['knee_angle_r']]=.6;x[:,fk.fi['knee_angle_l']]=.3
    R,P=p.canonical(x,np.eye(3)[None]);T=np.tile(np.eye(4),(1,15,1,1));T[...,:3,:3]=R;T[...,:3,3]=P
    view=type('Names',(),{'names':h.CANONICAL_BODIES})();mapping=p.mapping['public_features']
    v=certification.evaluate(view,T,mapping)
    G=np.eye(4);G[:3,:3]=Rotation.from_rotvec([.2,-.4,.3]).as_matrix();G[:3,3]=[.3,.4,-.2]
    changed=certification.evaluate(view,G@T,mapping)
    for k in v:
        assert np.array_equal(np.isfinite(v[k]),np.isfinite(changed[k]))
        assert np.max(abs((v[k]-changed[k])[np.isfinite(v[k])]),initial=0)<=1e-8
    rec={'frames':T,'position_valid':np.zeros((1,15),bool),'rotation_valid':np.zeros((1,15),bool),'features':v}
    pe,re,fe,geo=errors(rec,T,mapping)
    assert np.isnan(pe).all() and np.isnan(re).all() and all(np.isnan(a).all() for a in fe.values())
    assert all(np.isnan(a).all() for a in geo.values())
    rec['rotation_valid'][:]=True
    v['head_thorax'][0]=[10,90,0]
    v['hip_l'][0]=[0,0,np.nan]
    mask=feature_masks(rec,mapping,v)
    assert mask['head_thorax'].tolist()==[[False,True,False]]
    assert mask['head_thorax_matrix'].all()
    assert not mask['hip_l'][0,1] and not mask['hip_l'][0,2]
    proxy={'points':{'LFoot':{'local_canonical_m':[.1,-.05,0]}}}
    assert all(np.isnan(a).all() for a in foot_proxy_errors(rec,T,proxy).values())


def test_source_adapter_native_primitive_does_not_import_K_or_historical_modules():
    code="""
import sys
from motiogen.evalkit.alignment import bvh_source
payload=b'HIERARCHY\\nROOT Hips\\n{\\nOFFSET 0 0 0\\nCHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\\nEnd Site\\n{\\nOFFSET 0 1 0\\n}\\n}\\nMOTION\\nFrames: 2\\nFrame Time: 0.01\\n0 0 0 0 0 0\\n0 0 0 0 0 0\\n'
bvh_source.read(payload,'synthetic')
assert 'motiogen.evalkit.k.motion' not in sys.modules
assert not any('frozen_historical' in n for n in sys.modules)
"""
    subprocess.run([sys.executable,'-B','-c',code],check=True)
