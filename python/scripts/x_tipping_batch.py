"""Bounded single-thread native workers; retain failures, never replace a route."""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from x_tipping_access import *

def one(i):
    p=OUT/'logs'/('final_route_%03d.log'%i)
    with p.open('x') as f:
        ret=subprocess.run([sys.executable,'-B',str(ROOT/'python/scripts/x_tipping_run.py'),'--index',str(i)],stdout=f,stderr=subprocess.STDOUT)
    return dict(index=i,exit_code=ret.returncode,log=asset(p))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--continuing',type=int,nargs='*',default=[]);a=p.parse_args()
    if not 1<=a.workers<=4:raise ValueError('bounded_worker_count')
    for r in read(OUT/'injection_implementation_v2.json')['code']:verify(r)
    reg=read(OUT/'registration.json');pending=[];prior=[]
    for i,r in enumerate(reg['routes']):
        require_actor(r['actor_id']);p=OUT/'final_runs'/r['window_id']/r['label']/'complete.json'
        if p.exists():prior.append(dict(index=i,prior_completed=asset(p)))
        elif i in a.continuing:prior.append(dict(index=i,continuing_under_previous_trace=True))
        else:pending.append(i)
    result=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        tasks={pool.submit(one,i):i for i in pending}
        for f in as_completed(tasks):
            v=f.result();result.append(v);print('ROUTE',v['index'],'EXIT',v['exit_code'],'DONE',len(result),'/',len(pending),flush=True)
    write(OUT/'batch.json',dict(prior=prior,results=result,planned=len(reg['routes']),workers=a.workers))
