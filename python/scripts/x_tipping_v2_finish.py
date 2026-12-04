"""Build evidence after the complete deterministic batch; never overwrite outputs."""
import os
import sys
import subprocess
from x_tipping_v2_access import *

def main():
    batch=read(OUT/'batch.json')
    if any(r['exit_code'] for r in batch['results']):raise RuntimeError('batch_failures_require_explicit_ledger')
    for name in ('x_tipping_v2_analyze.py','x_tipping_v2_review.py'):
        subprocess.run([sys.executable,'-B',str(ROOT/'python/scripts'/name)],check=True)
    env=dict(os.environ,NODE_OPTIONS='--require='+str(ROOT/'scripts/x_tipping_v2_node_guard.cjs'))
    r=subprocess.run(['node',str(ROOT/'scripts/x_tipping_v2_html_check.cjs'),str(OUT/'tipping_v2_review3d.html')],capture_output=True,text=True,env=env)
    write(OUT/'tests/html_check.json',dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr,artifact=asset(OUT/'tipping_v2_review3d.html'),checker=asset(ROOT/'scripts/x_tipping_v2_html_check.cjs')))
    print(r.stdout,r.stderr,flush=True)
    if r.returncode:raise SystemExit(r.returncode)
if __name__=='__main__':main()
