"""V2 HTTP checks on external-disk disposable copies; no baseline-task reads."""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen
from urllib.error import HTTPError,URLError
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.core._io import read,asset,write_new


def main():
    version=sys.argv[1] if len(sys.argv)>1 else 'v1'
    if not version.isalnum():raise ValueError('One alphanumeric run version required')
    out=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_dev_actor_projection_pilot_v2')/('http_check_'+version);out.mkdir(exist_ok=False)
    cfg=json.loads((ROOT/'config/evalkit_osim_alignment_v1/dashboard_closure_v1.json').read_text())
    contract=read(cfg['handoff']['contract']);registry=read(contract['target_registry'])
    entry=next(r for r in registry['actors'] if r['actor_id']=='andy/2274');receipt=read(entry['receipt'])
    model=out/'model.osim';model.write_bytes(Path(receipt['m_k_actor']['path']).read_bytes());receipt['m_k_actor']=asset(model)
    for field,filename in [('head_neck_attachment','attachment.json'),('mapping','mapping.json')]:
        d=read(receipt[field]);d['m_k_actor']=receipt['m_k_actor'];receipt[field]=write_new(out/filename,d)
    entry['receipt']=write_new(out/'receipt.json',receipt)
    contract['target_registry']=write_new(out/'registry.json',registry)
    cfg['handoff']['contract']=write_new(out/'contract.json',contract)
    index=read(cfg['development_pilot']['index']);index['actors']['andy/2274']['receipt']=entry['receipt']
    cfg['development_pilot']['index']=write_new(out/'index.json',index)
    config=write_new(out/'dashboard.json',cfg)
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    base='http://127.0.0.1:'+str(port)
    with (out/'server.log').open('x') as log:
        proc=subprocess.Popen(['bash',str(ROOT/'scripts/run_k2_handoff.sh'),str(ROOT/'python/scripts/osim_alignment_dashboard_closure.py'),
            '--config',config['path'],'--port',str(port)],cwd=out,stdout=log,stderr=subprocess.STDOUT)
        def get(path):
            with urlopen(base+path,timeout=90) as r:return r.status,r.read()
        try:
            deadline=time.monotonic()+100
            while True:
                try:status,data=get('/api/status');break
                except URLError:
                    if proc.poll() is not None or time.monotonic()>deadline:raise
                    time.sleep(.2)
            snapshot=json.loads(data);h=snapshot['handoff'];assert h['actor_version']=='v2'
            assert (h['development_count'],h['heldout_sealed_count'],h['target_ready_count'])==(16,9,2)
            assert sum(a['target_reason']=='heldout_test_sealed' for a in h['actors'])==9
            assert sum(a['target_reason']=='target_not_ready' for a in h['actors'])==14
            assert not snapshot['A_qualified'] and not snapshot['k2_0_allowed']
            (out/'snapshot.json').write_bytes(data);status,html=get('/');assert status==200;(out/'served.html').write_bytes(html)
            links={}
            def visit(v):
                if isinstance(v,dict):
                    if str(v.get('url','')).startswith('/evidence/'):links[v['url']]=v['sha256']
                    for x in v.values():visit(x)
                elif isinstance(v,list):
                    for x in v:visit(x)
            visit(snapshot);checked=[]
            for url,digest in links.items():
                status,payload=get(url);assert status==200 and hashlib.sha256(payload).hexdigest()==digest
                checked.append({'url':url,'sha256':digest,'status':status})
            cases=[]
            for key in ['development_pilot','handoff']:
                altered=dict(cfg);del altered[key];Path(config['path']).write_text(json.dumps(altered))
                try:get('/api/status');raise AssertionError('Historical roster fallback opened')
                except HTTPError as e:assert e.code==503;cases.append({'asset':'dashboard_config','change':'missing_'+key,'status':e.code})
                Path(config['path']).write_text(json.dumps(cfg,indent=2,ensure_ascii=False)+'\n')
                assert json.loads(get('/api/status')[1])['handoff']['target_ready_count']==2
            for path in [out/'contract.json',model,out/'attachment.json']:
                raw=path.read_bytes()
                for change in ['tampered','missing']:
                    if change=='tampered':path.write_bytes(raw+b' ')
                    else:path.unlink()
                    try:get('/api/status');raise AssertionError('Admission persisted after evidence loss')
                    except HTTPError as e:assert e.code==503;cases.append({'asset':path.name,'change':change,'status':e.code})
                    path.write_bytes(raw)
                    assert json.loads(get('/api/status')[1])['handoff']['target_ready_count']==2
            env=dict(os.environ,DASHBOARD_HTML=str(out/'served.html'),DASHBOARD_SNAPSHOT=str(out/'snapshot.json'))
            with (out/'page_tests.log').open('x') as node_log:
                node=subprocess.run(['node','--test',str(ROOT/'python/tests/test_alignment_dashboard_refresh.cjs')],cwd=out,env=env,stdout=node_log,stderr=subprocess.STDOUT)
            assert node.returncode==0
            write_new(out/'result.json',{'http_status':200,'evidence_links':checked,'fail_closed':cases,
                'recovery_target_ready':2,'page_script_exit_code':0,'refresh_interval_ms':30000,
                'only_disposable_copies_mutated':True,'frozen_models_mutated':False,'actor_version':'v2','baseline_task_assets_read':False,'browser_screenshot_performed':False})
        finally:proc.terminate();proc.wait(timeout=10)


if __name__=='__main__':main()
