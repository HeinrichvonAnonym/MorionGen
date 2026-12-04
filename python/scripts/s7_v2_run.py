"""Gated S7-v2 scheduling: 296 fits, 216 immutable rotation trajectory reuses."""
import argparse
import concurrent.futures
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from motiogen.evalkit.alignment.core._io import asset,read,write_new,verify_asset
from s7_launch import launch
ROOT=Path(__file__).resolve().parents[2];CFG=ROOT/'config/evalkit_osim_alignment_v1'

def prepare():
    pref=asset(CFG/'s7_k2_fixed_actor_v2.json');cfg=read(pref);out=Path(cfg['output_root']);old=Path(read(cfg['parent_protocol'])['output_root'])
    conversion=read(asset(out/'conversion_gate.json'));assert conversion['accepted'] and not conversion['failures']
    tests=ET.parse(out/'unit_tests3.xml');assert not tests.findall('.//failure') and not tests.findall('.//error')
    preserved=['actor_projection.py','target_kinematics.py','causal_projection.py','continuity_projection_v3_1.py','continuity_projection_v3_2.py','continuity_projection_v3_3.py']
    for name in preserved:
        p='utils/motiogen/evalkit/alignment/core/'+name
        assert (ROOT/p).read_bytes()==subprocess.check_output(['git','show','0605998f:'+p],cwd=ROOT)
    code=[ROOT/'python/scripts/s7_fit_worker.py',ROOT/'utils/motiogen/evalkit/k/actor_prior/fixed_settings.py',*list((ROOT/'utils/motiogen/evalkit/alignment/core').glob('*.py'))]
    gate=write_new(out/'stage1_gate.json',dict(accepted=True,conversion=asset(out/'conversion_gate.json'),tests=asset(out/'unit_tests3.xml'),
        runtime_implementation=[asset(p) for p in code],rotation_solver_modules_byte_identical=preserved,models_updated=0))
    oldrows=[read(r) for r in read(asset(old/'authoritative_routes.json'))['records']];lookup={(r['arm'],r['route']):r for r in oldrows}
    caps=read(asset(out/'capabilities.json'))['entries'];groups=[];reused=[]
    for actor in cfg['actors']:
        for arm in ('B','C'):
            cap=next(r['capability'] for r in caps if r['actor_id']==actor and r['arm']==arm);jobs=[];refs=[]
            for conversion_ref in conversion['records']:
                row=read(conversion_ref)
                if row['actor_id']!=actor:continue
                if row['historical_exact_input'] and row['method'] not in ('motionlcm','omnicontrol'):
                    original=lookup[(arm,row['route'])]['fit'];fit=read(original);assert fit['input']==row['D'];verify_asset(fit['trajectory'])
                    prior=read(fit['capability']);current=read(cap);assert prior['freeze']==current['freeze']
                    refs.append(write_new(out/'reused_fits'/arm/(row['route']+'.json'),dict(fit,reused_from=original,
                        v2_capability=cap,reuse_rule='unchanged D / frozen geometry / rotation initialization / G1; evaluation-only PCHIP change',new_solver_calls=0)))
                else:
                    job=dict(schema='s7-D-only-job-v1',route=row['route'],actor_id=actor,window_id=row['window_id'],method=row['method'],arm=arm,
                        D=row['D'],capability=cap,protocol=pref,output=str(out/'fits'/arm/row['route']))
                    jobs.append(write_new(out/'jobs'/(arm+'_'+row['route']+'.json'),job))
            groups.append(dict(actor_id=actor,arm=arm,jobs=jobs));reused+=refs
            write_new(out/'reuse_groups'/f'{actor.replace("/","__")}_{arm}.json',dict(records=refs))
    assert len(reused)==216 and sum(len(g['jobs']) for g in groups)==296
    write_new(out/'reuse_manifest.json',dict(records=reused,geometry_updates=0,new_native_solves=0))
    return write_new(out/'fit_execution_plan.json',dict(schema='s7-D-only-execution-v1',stage1_gate=gate,protocol=pref,output_root=str(out),workers=4,groups=groups))

def audit():
    cfg=read(asset(CFG/'s7_k2_fixed_actor_v2.json'));out=Path(cfg['output_root']);result=read(asset(out/'fit_execution_result.json'));assert result['all_completed']
    def one(pair):
        actor,arm=pair;name=actor.replace('/','__')+'_'+arm
        refs=read(asset(out/'fit_groups'/(name+'.json')))['records']+read(asset(out/'reuse_groups'/(name+'.json')))['records'];assert len(refs)==16
        # Separate aggregation root avoids overwriting worker receipts.
        work=out/'all_routes';group=work/'fit_groups'/(name+'.json')
        if not group.exists():write_new(group,dict(actor_id=actor,arm=arm,records=sorted(refs,key=lambda r:read(r)['route'])))
        dest=work/'evaluation_groups'/(name+'.json')
        if dest.exists():return asset(dest)
        log=out/'audit_logs'/(name+'.log');log.parent.mkdir(exist_ok=True)
        args=['bash',str(ROOT/'scripts/run_k2_handoff.sh'),str(ROOT/'python/scripts/s7_evaluate.py'),'--actor',actor,'--arm',arm,'--artifact-root',str(work),
            '--protocol',str(CFG/'s7_k2_fixed_actor_v2.json'),'--panel',str(CFG/'s7_development_panel_v2.json')]
        with log.open('x') as f:p=subprocess.run(args,cwd=out,stdout=f,stderr=subprocess.STDOUT)
        if p.returncode:raise RuntimeError('Audit failed: '+str(log))
        print(name,'audited',flush=True);return asset(dest)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(one,[(a,s) for a in cfg['actors'] for s in ('B','C')]))
    write_new(out/'audit_execution.json',dict(records=rows,completed=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','fit','audit']);a=p.parse_args()
    if a.phase=='prepare':prepare()
    elif a.phase=='fit':launch(asset(Path(read(asset(CFG/'s7_k2_fixed_actor_v2.json'))['output_root'])/'fit_execution_plan.json'))
    else:audit()
