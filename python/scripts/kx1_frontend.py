"""Run the approved 21 frontend assertions plus four KX1 checks; no HTTP snapshots or new server."""
import os
import re
import subprocess
import time
from motiogen.evalkit.alignment.kx1_access import ROOT, OUT, install_guard, write, asset


if __name__=='__main__':
    install_guard(); env=dict(os.environ)
    env['NODE_OPTIONS']='--require='+str(ROOT/'scripts/kx1_node_guard.cjs')
    env.pop('DASHBOARD_SNAPSHOT',None);env.pop('DASHBOARD_HTML',None)
    paths=[ROOT/'python/tests/test_alignment_dashboard_refresh.cjs',ROOT/'utils/motiogen/evalkit/alignment/dashboard.html',ROOT/'scripts/kx1_node_guard.cjs']
    for p in paths:
        if p.resolve()!=p:raise ValueError('unregistered_frontend_symlink')
    r=subprocess.run(['node','--test','--test-reporter=tap',str(paths[0])],env=env,cwd=OUT,capture_output=True,text=True)
    (OUT/'tests').mkdir(exist_ok=True)
    path=OUT/'tests/frontend.tap'
    if path.exists():path.rename(path.with_name('frontend_earlier_'+str(time.time_ns())+'.log'))
    path.write_text(r.stdout+r.stderr)
    counts={k:int(re.search(r'^# '+k+r' (\d+)$',r.stdout,re.M).group(1)) for k in ('tests','pass','fail','skipped')}
    prior=OUT/'tests/frontend_result.json'
    if prior.exists():prior.rename(prior.with_name('frontend_result_earlier_'+str(time.time_ns())+'.json'))
    write(OUT/'tests/frontend_result.json',dict(exit_code=r.returncode,counts=counts,receipt=asset(path),inputs=[asset(p) for p in paths]))
    print(counts,flush=True)
    if r.returncode or counts['pass']!=25 or counts['fail']!=0:raise SystemExit(1)
