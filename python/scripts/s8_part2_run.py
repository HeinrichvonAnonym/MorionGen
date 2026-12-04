"""Strict conversion/test gate, four D-only workers, two offline audit workers."""
import argparse,concurrent.futures,subprocess
import xml.etree.ElementTree as ET
from motiogen.evalkit.alignment.core._io import asset,read,write_new,verify_asset
from motiogen.evalkit.alignment.core.han_kxdev_access import ACTORS
from s8_part2_prepare import ROOT,OUT

def prepare():
    conversion=read(asset(OUT/'conversion_gate.json'));assert conversion['accepted'] and not conversion['failures'] and len(conversion['records'])==128
    tests=ET.parse(OUT/'tests/unit_pre_stress.xml');assert not tests.findall('.//failure') and not tests.findall('.//error') and not tests.findall('.//skipped')
    reg=read(asset(OUT/'registration.json'))
    for ref in reg['s7_implementation']:verify_asset(ref)
    caps=read(asset(OUT/'capabilities.json'));groups=[]
    gate=write_new(OUT/'stage1_gate.json',dict(accepted=True,conversion=asset(OUT/'conversion_gate.json'),tests=asset(OUT/'tests/unit_pre_stress.xml'),
        runtime_implementation=reg['s7_implementation']+[asset(ROOT/'utils/motiogen/evalkit/alignment/core'/n) for n in ('han_fixed_actor.py','han_kxdev_access.py')]+[asset(ROOT/'utils/motiogen/evalkit/alignment/han_degradation_v1.py'),asset(ROOT/'config/evalkit_osim_alignment_v1/han17_auxiliary_nodes_v1.json')],
        all_S7_v2_bytes_unchanged=True,model_updates=0))
    for actor in ACTORS:
        for arm in ('B','C'):
            cap=next(r['capability'] for r in caps['entries'] if r['actor_id']==actor and r['arm']==arm);jobs=[]
            for ref in conversion['records']:
                row=read(ref)
                if row['actor_id']!=actor:continue
                jobs.append(write_new(OUT/'jobs'/(arm+'_'+row['route']+'.json'),dict(schema='s7-D-only-job-v1',route=row['route'],actor_id=actor,
                    window_id=row['window_id'],method=row['method'],arm=arm,D=row['D'],capability=cap,protocol=caps['protocol'],output=str(OUT/'fits'/arm/row['route']))))
            assert len(jobs)==32;groups.append(dict(actor_id=actor,arm=arm,jobs=jobs))
    write_new(OUT/'fit_execution_plan.json',dict(schema='s7-D-only-execution-v1',stage1_gate=gate,protocol=caps['protocol'],output_root=str(OUT),workers=4,groups=groups))

def run(phase):
    plan=read(asset(OUT/'fit_execution_plan.json'));caps=read(asset(OUT/'capabilities.json'))
    if phase=='audit':assert read(asset(OUT/'stress_fit_execution.json'))['all_completed']
    logs=OUT/('stress_'+phase+'_logs');logs.mkdir(exist_ok=False)
    def one(group):
        actor,arm=group['actor_id'],group['arm'];name=actor.replace('/','__')+'_'+arm
        if phase=='fit':
            args=[str(ROOT/'python/scripts/s8_han_fit_worker.py'),'--plan',str(OUT/'fit_execution_plan.json'),'--actor',actor,'--arm',arm]
        else:
            args=[str(ROOT/'python/scripts/s8_han_evaluate.py'),'--actor',actor,'--arm',arm,'--protocol',caps['protocol']['path'],'--panel',caps['panel']['path']]
        log=logs/(name+'.log');trace=logs/(name+'.opens.log')
        with log.open('x') as f:r=subprocess.run(['strace','-f','-e','trace=open,openat,creat','-o',str(trace),'bash',str(ROOT/'scripts/run_k2_handoff.sh'),*args],cwd=OUT,stdout=f,stderr=subprocess.STDOUT)
        result=dict(actor_id=actor,arm=arm,exit_code=r.returncode,log=asset(log),trace=asset(trace));print(name,r.returncode,flush=True);return result
    with concurrent.futures.ThreadPoolExecutor(max_workers=4 if phase=='fit' else 2) as pool:rows=list(pool.map(one,plan['groups']))
    write_new(OUT/('stress_'+phase+'_execution.json'),dict(records=rows,all_completed=all(r['exit_code']==0 for r in rows)))
    if not all(r['exit_code']==0 for r in rows):raise SystemExit('Stress phase failed; retain failed routes')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','fit','audit']);a=p.parse_args();prepare() if a.phase=='prepare' else run(a.phase)
