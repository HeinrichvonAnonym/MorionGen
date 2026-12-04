"""Frozen metadata tests; no heldout path is probed, even in rejection cases."""
import copy
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import threading
import pytest
from motiogen.evalkit.alignment.kx1_access import ROOT,OUT,read,sealed,raw_payload
from motiogen.evalkit.alignment.core.kx1_freeze import (
    validate_manifest,validate_protocol,verify_manifest,digest,checked_bytes,verified_metrics)
from motiogen.evalkit.alignment.dashboard_closure_v2 import FreezeDashboard

CFG=ROOT/'config/evalkit_osim_alignment_v1'


@pytest.fixture
def manifest():
    return read(CFG/'kx1_full_chain_freeze_manifest_v1.json')


@pytest.fixture
def protocol():
    return read(CFG/'kx2_blind_unsealing_protocol_v1.json')


def script(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'python/scripts'/('kx1_'+name+'.py'))
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod


def test_entire_frozen_manifest_hashes_and_commit_blobs(manifest):
    mod=script('freeze');r=verify_manifest(manifest,mod.reader,mod.git_bytes)
    assert r['verified_assets']==len(manifest['assets']) and r['verified_assets']>=900
    assert r['raw_payloads_followed']==0


@pytest.mark.parametrize('field,value',[
    ('force_eligible',True),('X_qualified',True),('heldout_reads',1),('KX2','UNSEALED')])
def test_manifest_rejects_qualification_or_opening(manifest,field,value):
    manifest['state'][field]=value
    with pytest.raises(ValueError):validate_manifest(manifest)


@pytest.mark.parametrize('mutation',range(8))
def test_manifest_completeness_and_semantics(manifest,mutation):
    if mutation==0:manifest['stages'].pop()
    if mutation==1:manifest['stages'][0]['commit']='short'
    if mutation==2:manifest['models']['M_K_dev'][0]=manifest['models']['M_K_dev'][1]
    if mutation==3:manifest['kernels']['primary']['weight']=1.
    if mutation==4:manifest['kernels']['output_postfilter_passes']=1
    if mutation==5:manifest['claims']['load']['wording']='真实负荷'
    if mutation==6:manifest['claims']['physics']['PHC_UHC']['status']='JUDGE'
    if mutation==7:manifest['assets'][0]['repo_path']='../../sealed.json'
    with pytest.raises(ValueError):validate_manifest(manifest)


def test_corrupt_asset_sha_fails(manifest):
    ref=manifest['assets'][0]
    with pytest.raises(ValueError,match='frozen_content_changed'):
        checked_bytes(ref,lambda _:b'corrupt')


def test_unauthorized_model_actor_fails_before_any_io(manifest):
    r=next(x for x in manifest['assets'] if x['kind']=='frozen_asset')
    r.update(actor='han/s003',path='/synthetic/han/s003/receipt.json')
    def forbidden(*_):pytest.fail('reader must not be called')
    with pytest.raises(ValueError,match='actor_before_path'):
        verify_manifest(manifest,forbidden,forbidden)


def test_protocol_pending_and_exact_track_denominators(protocol):
    assert validate_protocol(protocol)
    assert len(protocol['tracks']['A']['actors'])==9
    assert protocol['approval']['signature'] is None


@pytest.mark.parametrize('mutation',range(12))
def test_protocol_mutations_are_rejected(protocol,mutation):
    if mutation==0:protocol['execution_authorized']=True
    if mutation==1:protocol['approval']['signature']='auto'
    if mutation==2:protocol['tracks']['A']['actors'].pop()
    if mutation==3:protocol['tracks']['A']['degradation_methods'][0]='retuned'
    if mutation==4:protocol['tracks']['B']['steps'].pop()
    if mutation==5:protocol['preserved_seals']['benchmark_eight_baseline_task_rows']='OPEN'
    if mutation==6:protocol['single_attempt']['retune_from_blind_feedback']=True
    if mutation==7:protocol['single_attempt']['honest_FAIL_preserved']=False
    if mutation==8:protocol['tracks']['B']['kernels']['J']['weight']=1.
    if mutation==9:protocol['scientific_invariants']['mu']=1.2
    if mutation==10:protocol['tracks']['B']['geometry_penetration_threshold_m']=.1
    if mutation==11:protocol['frozen_dependencies'][0]['sha256']='wrong'
    with pytest.raises(ValueError):validate_protocol(protocol)


@pytest.fixture
def dashboard_fixture(tmp_path):
    config=read(CFG/'dashboard_closure_v2.json')
    # A synthetic fixture uses a neutral alias for the committed aggregate
    # summary; it is not a new directory bearing a sealed actor identity.
    old=config['summaries']['A_Han']['repo_path']
    alias='develop_logs/notes/historical_han_phase_a_summary.json'
    config['summaries']['A_Han']['repo_path']=alias
    manifest=read(ROOT/config['manifest']['repo_path'])
    for ref in manifest['assets']:
        if ref.get('repo_path')==old:ref['repo_path']=alias
    manifest_raw=json.dumps(manifest).encode()
    config['manifest']['sha256']=digest(manifest_raw)
    acceptance_raw=None
    if config.get('acceptance'):
        acceptance=read(ROOT/config['acceptance']['repo_path'])
        acceptance['freeze_manifest_sha256']=digest(manifest_raw)
        acceptance_raw=json.dumps(acceptance).encode()
        config['acceptance']['sha256']=digest(acceptance_raw)
    refs=[config['manifest'],config['protocol'],*config['summaries'].values()]
    if config.get('acceptance'):refs.append(config['acceptance'])
    for ref in refs:
        p=tmp_path/ref['repo_path'];p.parent.mkdir(parents=True,exist_ok=True)
        if ref is config['manifest']:p.write_bytes(manifest_raw)
        elif ref is config.get('acceptance'):p.write_bytes(acceptance_raw)
        else:p.write_bytes((ROOT/(old if ref['repo_path']==alias else ref['repo_path'])).read_bytes())
    p=tmp_path/'config/evalkit_osim_alignment_v1/dashboard_closure_v2.json'
    raw=json.dumps(config).encode();p.write_bytes(raw)
    return FreezeDashboard(tmp_path,p,digest(raw)),config,tmp_path


def test_dashboard_metadata_only_snapshot_and_exact_metric_binding(dashboard_fixture):
    d,cfg,root=dashboard_fixture
    s=d.snapshot();f=s['full_chain_freeze']
    assert f['verified'] and f['metadata_only'] and f['raw_payload_reads']==0
    assert f['KX2']=='SEALED · 0 READS' and not f['execution_authorized']
    assert f['kernels']['primary']['id']=='J' and not f['X_qualified']
    # This miniature root has no .osim, .npz or actor payloads at all.
    assert not list(root.rglob('*.osim'))
    rows={r['id']:r for r in f['metrics']}
    assert rows['S8_C_rotation_sole_height']['value']==pytest.approx(3.9338136010542573)
    assert rows['S8_C_rotation_F_minus_RK']['value']==pytest.approx(8.32794760119804)


@pytest.mark.parametrize('target',['config','manifest','protocol','summary'])
def test_dashboard_same_size_mtime_tamper_fails_and_recovers(dashboard_fixture,target):
    d,cfg,root=dashboard_fixture;s=d.snapshot()
    refs={'config':d.config_ref,'manifest':cfg['manifest'],'protocol':cfg['protocol'],'summary':next(iter(cfg['summaries'].values()))}
    p=root/refs[target]['repo_path'];raw=p.read_bytes();st=p.stat()
    p.write_bytes(raw[:-1]+bytes([raw[-1]^1]));os.utime(p,ns=(st.st_atime_ns,st.st_mtime_ns))
    with pytest.raises(ValueError,match='frozen_content_changed'):d.snapshot()
    assert d.links=={}
    with pytest.raises(ValueError):d.evidence(s['full_chain_freeze']['evidence'][0]['url'].split('/')[-1])
    p.write_bytes(raw);os.utime(p,ns=(st.st_atime_ns,st.st_mtime_ns))
    assert d.snapshot()['full_chain_freeze']['verified']


def test_dashboard_rejects_path_and_symlink_before_target(dashboard_fixture):
    d,cfg,root=dashboard_fixture
    for p in ('/synthetic/han/s003/file.json','../../sealed.json','develop_logs/test_runs/a.json'):
        with pytest.raises(ValueError,match='allowlist'):d._bytes(dict(repo_path=p))
    p=root/cfg['manifest']['repo_path'];p.unlink();p.symlink_to('/synthetic/han/s003/sealed.json')
    with pytest.raises((ValueError,PermissionError)):d.snapshot()
    p.unlink()


def test_dashboard_metric_value_not_just_summary_digest(dashboard_fixture):
    d,cfg,root=dashboard_fixture
    m=json.loads((root/cfg['manifest']['repo_path']).read_text())
    summaries={k:json.loads((root/v['repo_path']).read_text()) for k,v in cfg['summaries'].items()}
    m['metrics'][0]['value']+=1
    with pytest.raises(ValueError,match='metric_binding_changed'):verified_metrics(m,summaries)


def test_dashboard_shared_failure_then_new_refresh(dashboard_fixture):
    d,_,_=dashboard_fixture;entered=threading.Event();release=threading.Event();calls=[]
    original=d._read_snapshot
    def fail():
        calls.append(1);entered.set();assert release.wait(5);raise ValueError('shared_failure')
    d._read_snapshot=fail
    with ThreadPoolExecutor(2) as ex:
        a=ex.submit(d.snapshot);assert entered.wait(5)
        # Explicitly join the current Future, exercising the unchanged shared
        # failure path without scheduling/timing-dependent sleeps.
        future=d._refresh_future;b=ex.submit(future.result);release.set()
        for f in (a,b):
            with pytest.raises(ValueError,match='shared_failure'):f.result()
    assert len(calls)==1 and d._refresh_future is None
    d._read_snapshot=original
    assert d.snapshot()['full_chain_freeze']['verified']


@pytest.mark.parametrize('name',['han/s003','han/s005','han/s007','andy/541','andy/5535','andy/9266','andy/9875','bvh/Television_AssemblyPackaging/Packaging/S01','grouvel','laas','Benchmark/heldout/row'])
def test_synthetic_sealed_rejection_before_os_call(name):
    p='/synthetic/'+name+'/payload.npz'
    assert sealed(p)
    with pytest.raises(PermissionError):os.stat(p)


def test_output_guard_rejects_before_open_and_production_forbids_raw(monkeypatch):
    with pytest.raises(PermissionError):open('/synthetic/unauthorized-output.log','w')
    monkeypatch.setenv('KX1_MODE','production')
    assert sealed('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/synthetic/allowed.npz')


def test_audit_distinguishes_production_regression_and_zero_output_policy():
    import sys
    sys.path.insert(0,str(ROOT/'python/scripts'));mod=script('access_audit')
    p='/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/synthetic/allowed.npz'
    assert mod.classify('production','openat',p,False)[0]==('production raw payload probed',)
    assert mod.classify('regression','openat',p,False)[0]==()
    assert 'write outside task output' in mod.classify('regression','openat','/opt/opensim.log',True)[0]
    assert mod.classify('production','openat',str(OUT/'tmp/result.json'),True)[0]==()
