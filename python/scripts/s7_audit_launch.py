"""Two offline audit processes alongside at most four D-only fit workers."""
import concurrent.futures
from pathlib import Path
import json
import subprocess
import time
import argparse
from motiogen.evalkit.alignment.core._io import read,asset,write_new

ROOT=Path(__file__).resolve().parents[2]


def main(verified_template=False,codec=False,rig=False):
    cfg=read(asset(ROOT/'config/evalkit_osim_alignment_v1/s7_k2_fixed_actor_v1.json'));out=Path(cfg['output_root'])
    if verified_template:out=out/'verified_B'
    if codec:out=out/'codec_fits'
    if rig:out=out/'rig_fits'
    logs=out/'evaluation_logs';logs.mkdir(exist_ok=True)
    def one(item):
        actor,arm=item;name=actor.replace('/','__')+'_'+arm
        result=out/'evaluation_groups'/f'{name}.json'
        if result.exists():return dict(actor_id=actor,arm=arm,status='existing_complete',result=asset(result))
        while not (out/'fit_groups'/f'{name}.json').exists():
            failed=out/('fit_execution_result.json' if (verified_template or codec or rig) else 'fit_execution_result_runtime2.json')
            if failed.exists():return dict(actor_id=actor,arm=arm,status='fit_unavailable')
            time.sleep(2)
        args=['bash',str(ROOT/'scripts/run_k2_handoff.sh'),str(ROOT/'python/scripts/s7_evaluate.py'),'--actor',actor,'--arm',arm]
        if verified_template or codec or rig:args+=['--artifact-root',str(out)]
        with (logs/(name+'.log')).open('x') as h:p=subprocess.run(args,cwd=out,stdout=h,stderr=subprocess.STDOUT)
        record=dict(actor_id=actor,arm=arm,status='completed' if p.returncode==0 else 'failed',exit_code=p.returncode,
            log=asset(logs/(name+'.log')),result=asset(result) if result.exists() else None)
        write_new(logs/(name+'.receipt.json'),record);print(json.dumps(record),flush=True);return record
    arms=('B',) if verified_template else ('B','C')
    items=[(a,arm) for a in cfg['actors'] for arm in arms]
    if codec or rig:items=[(g['actor_id'],g['arm']) for g in read(asset(out/'fit_execution_plan.json'))['groups']]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(one,items))
    write_new(out/'evaluation_execution_result.json',dict(groups=rows,workers=2,all_completed=all(r['status'] in ('completed','existing_complete') for r in rows)))


if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group();g.add_argument('--verified-template',action='store_true');g.add_argument('--codec',action='store_true');g.add_argument('--rig',action='store_true');a=p.parse_args();main(a.verified_template,a.codec,a.rig)
