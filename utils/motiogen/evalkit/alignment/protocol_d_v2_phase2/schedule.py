import concurrent.futures,os,subprocess,sys,time
from . import ROOT,read,asset,write_new
from .access import require_actor


def batch(run,stage):
    reg=read(asset(run/'registration.json'));stamp=str(time.time_ns())
    def one(row):
        actor=row['actor_id'];folder=require_actor(actor);path=run/'logs'/f'batch_{stage}_{folder}_{stamp}.log';start=time.monotonic()
        stages=['models'] if stage=='models' else ['native','stress','forces','closure','propagation','xtip'] if actor.startswith('han/') else ['native','stress','proxy']
        completed=[];skipped=[];exit_code=0
        with path.open('x') as log:
            for substage in stages:
                receipt=run/folder/(('model_audit' if substage=='models' else 'qualified_closure' if substage=='closure' else substage)+'_result.json')
                if stage=='resume' and receipt.exists():
                    d=read(asset(receipt))
                    if d.get('actor_id')!=actor or not d.get('complete',d.get('completed',False)):raise ValueError('invalid_resume_receipt')
                    skipped.append(substage);continue
                cmd=[sys.executable,'-B',str(ROOT/'python/scripts/protocol_d_v2_phase2.py'),substage,'--run',str(run),'--actor',actor]
                result=subprocess.run(cmd,cwd=run,env=dict(os.environ,PDV2_RUN=str(run)),stdout=log,stderr=subprocess.STDOUT)
                exit_code=result.returncode
                if exit_code:break
                completed.append(substage)
        doc=dict(actor_id=actor,stage=stage,exit_code=exit_code,stages_completed=completed,skipped=skipped,log=asset(path),seconds=time.monotonic()-start)
        write_new(run/'execution'/f'{stage}_{folder}_{stamp}.json',doc);print(doc,flush=True);return doc
    workers=int(os.environ.get('PDV2_WORKERS','2' if stage=='models' else '1'))
    if workers not in (1,2):raise ValueError('at_most_two_workers')
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:rows=list(pool.map(one,reg['actors']))
    write_new(run/'execution'/f'{stage}_batch_{stamp}.json',dict(workers=workers,results=rows,completed=True))
    if any(r['exit_code'] for r in rows):raise RuntimeError('stage_failures_retained')
