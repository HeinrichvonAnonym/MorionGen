"""Open S7-2 only after S7-1 acceptance; four single-thread process workers."""
from pathlib import Path
import argparse
import concurrent.futures
import subprocess
import time
import json
import xml.etree.ElementTree as ET
from motiogen.evalkit.alignment.core._io import read,asset,write_new

ROOT=Path(__file__).resolve().parents[2];CFG=ROOT/'config/evalkit_osim_alignment_v1'


def freeze_execution_plan(attempt=1):
    pref=asset(CFG/'s7_k2_fixed_actor_v1.json');cfg=read(pref);out=Path(cfg['output_root'])
    converted=read(asset(out/'conversion_acceptance_v2.json'));native=read(asset(out/'independent_conversion_acceptance_v3.json'))
    tests=ET.parse(out/'stage1_tests_v2.xml').getroot()
    assert converted['conversion_gate_passed'] and native['accepted'] and native['passed']==256
    assert all(int(s.get(k,'0'))==0 for s in tests.iter('testsuite') for k in ('errors','failures','skipped'))
    implementations=[ROOT/'python/scripts/s7_fit_worker.py',ROOT/'utils/motiogen/evalkit/k/actor_prior/fixed_settings.py',
        ROOT/'utils/motiogen/evalkit/k/actor_prior/contract.py']
    implementations+=list((ROOT/'utils/motiogen/evalkit/alignment/core').glob('*.py'))
    suffix='' if attempt==1 else f'_runtime{attempt}'
    gate=write_new(out/f'stage1_gate{suffix}.json',dict(stage='S7-1',accepted=True,conversion=asset(out/'conversion_acceptance_v2.json'),
        independent_native_acceptance=asset(out/'independent_conversion_acceptance_v3.json'),tests=asset(out/'stage1_tests_v2.xml'),
        tests_passed=sum(int(s.get('tests','0')) for s in tests.iter('testsuite')),runtime_implementation=[asset(p) for p in implementations],
        fit_routes_started=0,parameters_retuned=False))
    groups=[]
    for actor in cfg['actors']:
        for arm in ('B','C'):
            refs=[r for r in converted['jobs'] if (lambda j:j['actor_id']==actor and j['arm']==arm)(read(r))]
            assert len(refs)==16
            groups.append(dict(actor_id=actor,arm=arm,jobs=refs))
    return write_new(out/f'fit_execution_plan{suffix}.json',dict(schema='s7-D-only-execution-v1',stage1_gate=gate,protocol=pref,
        output_root=str(out),workers=4,groups=groups,attempt=attempt))


def launch(plan_ref):
    plan=read(plan_ref);out=Path(plan['output_root']);attempt=plan.get('attempt',1);suffix='' if attempt==1 else f'_runtime{attempt}'
    logs=out/('fit_logs'+suffix);logs.mkdir(exist_ok=True)
    def one(group):
        name=group['actor_id'].replace('/','__')+'_'+group['arm'];result=out/'fit_groups'/f'{name}.json'
        if result.exists():return dict(group=name,status='existing_complete',result=asset(result))
        args=['strace','-f','-e','trace=open,openat,creat','-o',str(logs/(name+'.opens.log')),
            'bash',str(ROOT/'scripts/run_k2_handoff.sh'),str(ROOT/'python/scripts/s7_fit_worker.py'),
            '--plan',plan_ref['path'],'--actor',group['actor_id'],'--arm',group['arm']]
        started=time.monotonic()
        with (logs/(name+'.log')).open('x') as handle:
            p=subprocess.run(args,cwd=out,stdout=handle,stderr=subprocess.STDOUT)
        record=dict(group=name,status='completed' if p.returncode==0 else 'failed',exit_code=p.returncode,seconds=time.monotonic()-started,
            log=asset(logs/(name+'.log')),file_access_trace=asset(logs/(name+'.opens.log')),result=asset(result) if result.exists() else None)
        write_new(logs/(name+'.receipt.json'),record);print(json.dumps(record),flush=True);return record
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:rows=list(executor.map(one,plan['groups']))
    write_new(out/f'fit_execution_result{suffix}.json',dict(groups=rows,workers=4,all_completed=all(r['status']!='failed' for r in rows)))


def corrected_template_plan():
    """Retain invalid layout trial; rerun B only with the verified row order."""
    pref=asset(CFG/'s7_k2_fixed_actor_v1.json');cfg=read(pref);out=Path(cfg['output_root']);dest=out/'verified_B'
    dest.mkdir(exist_ok=False)
    tests=ET.parse(out/'stage1_tests_v3.xml').getroot()
    assert all(int(s.get(k,'0'))==0 for s in tests.iter('testsuite') for k in ('errors','failures','skipped'))
    prior=read(asset(out/'stage1_gate_runtime2.json'))
    gate=write_new(dest/'stage1_gate.json',dict(prior,tests=asset(out/'stage1_tests_v3.xml'),tests_passed=84,
        runtime_implementation=[asset(r['path']) for r in prior['runtime_implementation']],
        correction='template canonical row ordering only; no geometry, solver or panel change'))
    caps=read(asset(out/'capabilities_verified.json'));groups=[]
    converted=read(asset(out/'conversion_acceptance_v2.json'))
    for actor in cfg['actors']:
        cap=next(r['capability'] for r in caps['entries'] if r['actor_id']==actor and r['arm']=='B');refs=[]
        for old in converted['jobs']:
            job=read(old)
            if job['actor_id']!=actor or job['arm']!='B':continue
            job.update(capability=cap,output=str(dest/'fits'/'B'/job['route']))
            refs.append(write_new(dest/'jobs'/('B_'+job['route']+'.json'),job))
        assert len(refs)==16
        groups.append(dict(actor_id=actor,arm='B',jobs=refs))
    return write_new(dest/'fit_execution_plan.json',dict(schema='s7-D-only-execution-v1',stage1_gate=gate,protocol=pref,
        output_root=str(dest),workers=4,groups=groups,attempt=1))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare-only',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--attempt',type=int,default=1);p.add_argument('--corrected-template',action='store_true');a=p.parse_args()
    if a.corrected_template:ref=corrected_template_plan()
    elif a.resume:
        cfg=read(asset(CFG/'s7_k2_fixed_actor_v1.json'));suffix='' if a.attempt==1 else f'_runtime{a.attempt}'
        ref=asset(Path(cfg['output_root'])/f'fit_execution_plan{suffix}.json')
    else:ref=freeze_execution_plan(a.attempt)
    if not a.prepare_only:launch(ref)
