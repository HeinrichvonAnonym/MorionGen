"""Wait for the immutable batch, then build external evidence and reviewer."""
import subprocess
import sys
import time
from x_tipping_access import *

def run(name,*args):
    command=[sys.executable,'-B',str(ROOT/'python/scripts'/name),*args]
    result=subprocess.run(command)
    print('FINISH STEP',name,'EXIT',result.returncode,flush=True)
    return dict(step=name,exit_code=result.returncode)

if __name__=='__main__':
    reg=read(OUT/'registration.json');last=-1
    while True:
        done=[i for i,r in enumerate(reg['routes']) if (OUT/'final_runs'/r['window_id']/r['label']/'complete.json').exists()]
        if len(done)!=last:print('COMPLETE ROUTES',len(done),'/108',flush=True);last=len(done)
        if (OUT/'batch.json').exists() and all(i in done for i in (0,4)):break
        time.sleep(30)
    steps=[run('x_tipping_analyze.py'),run('x_tipping_acceptance.py'),run('x_tipping_review.py'),run('x_tipping_frontend.py')]
    env=dict(os.environ,NODE_OPTIONS='--require='+str(ROOT/'scripts/x_tipping_node_guard.cjs'))
    r=subprocess.run(['node',str(ROOT/'scripts/x_tipping_html_check.cjs'),str(OUT/'tipping_review3d.html')],env=env,capture_output=True,text=True)
    write(OUT/'tests/html_final_check.json',dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr,script=asset(ROOT/'scripts/x_tipping_html_check.cjs'),artifact=asset(OUT/'tipping_review3d.html')))
    write(OUT/'finish_steps.json',dict(steps=steps,html_exit_code=r.returncode,completed_routes=len(done)))
    print('EVIDENCE FINISHED',steps,r.stdout,r.stderr,flush=True)
