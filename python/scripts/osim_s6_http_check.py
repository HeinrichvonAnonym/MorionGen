"""Real HTTP fail-closed and served-page tests on disposable v3 identities."""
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
from motiogen.evalkit.alignment.core.handoff_contract import cache_key
from motiogen.evalkit.alignment.core.pilot_access import install_heldout_read_seal
OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_16dev_actor_projection')


def main():
    suffix=sys.argv[1] if len(sys.argv)>1 else 'v1'
    if not suffix.isalnum():raise ValueError('Alphanumeric run suffix required')
    out=OUT/('http_check_'+suffix);out.mkdir(exist_ok=False)
    cfg=json.loads((ROOT/'config/evalkit_osim_alignment_v1/dashboard_closure_v1.json').read_text());contract=read(cfg['handoff']['contract'])
    denied=install_heldout_read_seal(contract,out/'denied.jsonl');registry=read(contract['target_registry'])
    entry=next(r for r in registry['actors'] if r['actor_id']=='andy/2274');receipt=read(entry['receipt'])
    model=out/'model.osim';model.write_bytes(Path(receipt['m_k_actor']['path']).read_bytes());receipt['m_k_actor']=asset(model)
    for field,filename in [('head_neck_attachment','attachment.json'),('mapping','mapping.json')]:
        d=read(receipt[field]);d['m_k_actor']=receipt['m_k_actor'];receipt[field]=write_new(out/filename,d)
    index=read(cfg['development_pilot']['index']);old_summary=index['actors']['andy/2274']['evaluation'];new_summary=write_new(out/'summary.json',read(old_summary))
    receipt['independent_validation']=[new_summary if r==old_summary else r for r in receipt['independent_validation']]
    entry['receipt']=write_new(out/'receipt.json',receipt);contract['target_registry']=write_new(out/'registry.json',registry)
    cfg['handoff']['contract']=write_new(out/'contract.json',contract);index['contract']=cfg['handoff']['contract'];index['actors']['andy/2274'].update(receipt=entry['receipt'],evaluation=new_summary)
    for aid,row in index['actors'].items():
        r=read(row['final_receipt']);r['target_evidence']=row['receipt'];r['contract']=cfg['handoff']['contract'];r['cache_fields']['contract_sha256']=r['contract']['sha256']
        if aid=='andy/2274':
            r['model']=receipt['m_k_actor'];r['attachment']=receipt['head_neck_attachment'];r['cache_fields'].update(m_k_actor_sha256=receipt['m_k_actor']['sha256'],head_neck_attachment_sha256=receipt['head_neck_attachment']['sha256'],mapping_sha256=receipt['mapping']['sha256'])
        r['cache_key']=cache_key(actor_id=aid,actor_version='v3',**r['cache_fields']);row['final_receipt']=write_new(out/(aid.replace('/','__')+'_final.json'),r)
    cfg['development_pilot']['index']=write_new(out/'index.json',index);config=write_new(out/'dashboard.json',cfg)
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    base='http://127.0.0.1:'+str(port)
    bootstrap="""import sys,runpy
from pathlib import Path
sys.path.insert(0,sys.argv[1]+'/utils')
from motiogen.evalkit.alignment.core._io import read,asset
from motiogen.evalkit.alignment.core.pilot_access import install_heldout_read_seal
cfg=read(asset(sys.argv[2]));contract=read(cfg['handoff']['contract'])
install_heldout_read_seal(contract,Path.cwd()/'server_denied.jsonl')
script=sys.argv[1]+'/python/scripts/osim_alignment_dashboard_closure.py'
sys.path.insert(0,str(Path(script).parent));sys.argv=[script,'--config',sys.argv[2],'--port',sys.argv[3]]
runpy.run_path(script,run_name='__main__')
"""
    with (out/'server.log').open('x') as log:
        proc=subprocess.Popen(['bash',str(ROOT/'scripts/run_k2_handoff.sh'),'-c',bootstrap,str(ROOT),config['path'],str(port)],cwd=out,stdout=log,stderr=subprocess.STDOUT)
        def get(path):
            start=time.monotonic()
            with urlopen(base+path,timeout=180) as r:return r.status,r.read(),time.monotonic()-start
        try:
            deadline=time.monotonic()+180
            while True:
                try:status,data,seconds=get('/api/status');break
                except HTTPError:raise
                except URLError:
                    if proc.poll() is not None or time.monotonic()>deadline:raise
                    time.sleep(.2)
            assert seconds<60,'Full evidence verification exceeded the served page timeout'
            snapshot=json.loads(data);h=snapshot['handoff'];assert h['actor_version']=='v3';assert (h['development_count'],h['heldout_sealed_count'],h['target_ready_count'])==(16,9,16)
            assert sum(a['target_reason']=='heldout_test_sealed' for a in h['actors'])==9
            assert not snapshot['A_qualified'] and not snapshot['k2_0_allowed']
            (out/'snapshot.json').write_bytes(data);status,html,_=get('/');assert status==200;(out/'served.html').write_bytes(html)
            links={}
            def visit(v):
                if isinstance(v,dict):
                    if str(v.get('url','')).startswith('/evidence/'):links[v['url']]=v['sha256']
                    for x in v.values():visit(x)
                elif isinstance(v,list):
                    for x in v:visit(x)
            visit(snapshot);checked=[]
            for url,digest in links.items():
                status,payload,_=get(url);assert status==200 and hashlib.sha256(payload).hexdigest()==digest;checked.append(dict(url=url,sha256=digest,status=status))
            cases=[]
            for key in ('development_pilot','handoff'):
                altered=dict(cfg);del altered[key];Path(config['path']).write_text(json.dumps(altered))
                try:get('/api/status');raise AssertionError('Historical roster fallback opened')
                except HTTPError as e:assert e.code==503;cases.append(dict(asset='dashboard',change='missing_'+key,status=e.code))
                Path(config['path']).write_text(json.dumps(cfg,indent=2,ensure_ascii=False)+'\n')
            for path in [out/'contract.json',model,out/'attachment.json',out/'summary.json',out/'andy__2274_final.json']:
                raw=path.read_bytes()
                for change in ('tampered','missing'):
                    if change=='tampered':path.write_bytes(raw+b' ')
                    else:path.unlink()
                    try:get('/api/status');raise AssertionError('Admission persisted after evidence loss')
                    except HTTPError as e:assert e.code==503;cases.append(dict(asset=path.name,change=change,status=e.code))
                    path.write_bytes(raw)
            restored=json.loads(get('/api/status')[1]);assert restored['handoff']['target_ready_count']==16
            env=dict(os.environ,DASHBOARD_HTML=str(out/'served.html'),DASHBOARD_SNAPSHOT=str(out/'snapshot.json'))
            with (out/'page_tests.log').open('x') as node_log:
                node=subprocess.run(['node','--test',str(ROOT/'python/tests/test_alignment_dashboard_refresh.cjs')],cwd=out,env=env,stdout=node_log,stderr=subprocess.STDOUT)
            assert node.returncode==0
            if (out/'server_denied.jsonl').exists():assert not (out/'server_denied.jsonl').read_text().strip()
            write_new(out/'result.json',dict(http_status=200,initial_status_seconds=seconds,evidence_links=checked,fail_closed=cases,recovery_target_ready=16,page_script_exit_code=0,
                refresh_interval_ms=30000,request_timeout_ms=60000,overlapping_auto_refresh=False,only_disposable_copies_mutated=True,actor_version='v3',baseline_task_assets_read=False,browser_screenshot_performed=False,heldout_denials=denied))
        finally:proc.terminate();proc.wait(timeout=10)


if __name__=='__main__':main()
