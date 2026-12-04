"""Signed heldout orchestration around byte-identical S7 numerical entry points."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import xml.etree.ElementTree as ET
from motiogen.evalkit.alignment.kx2a_access import ROOT,OUT,ACTORS,read,write,asset,require_actor
from motiogen.evalkit.alignment.core.kx2a_protocol import scoped_function,validate_route_exception
from motiogen.evalkit.alignment.kx2a_capability import load_capability


EXCEPTION_SHA='80e2c616d974f544bc20646d473c1596b49d474660f4fd19e98b7123cdc43df2'


def prepare(authorized_route_exception=False):
    conversion=read(OUT/'conversion_gate.json')
    exception=None;excluded=[]
    if not conversion['accepted']:
        if not authorized_route_exception:raise PermissionError('conversion_gate_failed')
        exception=dict(path=str(ROOT/'config/evalkit_osim_alignment_v1/kx2a_route_gate_exception_authorization_v1.json'),sha256=EXCEPTION_SHA)
        auth=read(exception)
        if auth['original_conversion_gate']!=asset(OUT/'conversion_gate.json'):raise PermissionError('exception_gate_hash_changed')
        validate_route_exception(conversion,auth,list(map(read,conversion['records'])),list(map(read,conversion['native_audits'])))
        excluded=[dict(actor_id=f['actor_id'],route=f['route'],arm=arm,method=f['method'],reason=f['reason'],status='failed_export_before_K2') for f in conversion['failures'] for arm in ('B','C')]
    elif authorized_route_exception:raise PermissionError('exception_only_for_registered_failure')
    testpath=OUT/'tests/route_exception_units.xml' if exception else OUT/'tests/final_units.xml'
    tests=ET.parse(testpath)
    if tests.findall('.//failure') or tests.findall('.//error'):raise PermissionError('boundary_unit_tests_failed')
    pref=asset(OUT/'runtime_protocol.json');caps=read(OUT/'capabilities.json')['entries']
    files=[ROOT/'python/scripts/s7_fit_worker.py',ROOT/'python/scripts/kx2a_k2.py',
        ROOT/'python/kx2a_bootstrap/sitecustomize.py',ROOT/'utils/motiogen/evalkit/alignment/kx2a_access.py',
        ROOT/'utils/motiogen/evalkit/alignment/kx2a_capability.py',ROOT/'utils/motiogen/evalkit/k/actor_prior/fixed_settings.py',
        *sorted((ROOT/'utils/motiogen/evalkit/alignment/core').glob('*.py'))]
    if exception:files.append(ROOT/'config/evalkit_osim_alignment_v1/kx2a_route_gate_exception_authorization_v1.json')
    gate=write(OUT/'stage1_gate.json',dict(accepted=True,conversion=asset(OUT/'conversion_gate.json'),tests=asset(testpath),
        original_whole_panel_conversion_accepted=conversion['accepted'],route_exception_authorization=exception,
        acceptance_scope='143 successfully converted routes only; original 144-route gate remains FAIL' if exception else 'whole panel',
        expected_B_C_routes=288,executable_B_C_routes=288-len(excluded),excluded_routes=excluded,
        runtime_implementation=[asset(p) for p in files],models_updated=0))
    groups=[]
    for actor in ACTORS:
        require_actor(actor)
        for arm in ('B','C'):
            cap=next(c['capability'] for c in caps if c['actor_id']==actor and c['arm']==arm);jobs=[]
            for r in conversion['records']:
                row=read(r)
                if row['actor_id']!=actor:continue
                jobs.append(write(OUT/'jobs'/(arm+'_'+row['route']+'.json'),dict(schema='s7-D-only-job-v1',route=row['route'],actor_id=actor,
                    window_id=row['window_id'],method=row['method'],arm=arm,D=row['D'],capability=cap,protocol=pref,output=str(OUT/'fits'/arm/row['route']))))
            expected=16-sum(e['actor_id']==actor and e['arm']==arm for e in excluded)
            if len(jobs)!=expected:raise ValueError('registered_routes_per_actor_arm')
            groups.append(dict(actor_id=actor,arm=arm,jobs=jobs))
    write(OUT/'fit_execution_plan.json',dict(schema='s7-D-only-execution-v1',stage1_gate=gate,protocol=pref,output_root=str(OUT),workers=2,groups=groups))
    write(OUT/'K2_denominator_ledger.json',dict(planned_routes=288,executable_routes=sum(len(g['jobs']) for g in groups),excluded_routes=excluded,
        authorization=exception,original_conversion_gate=asset(OUT/'conversion_gate.json'),original_gate_rewritten=False,window_replacements=0))


def worker(actor,arm):
    require_actor(actor)
    from s7_fit_worker import execute
    scoped_function(execute,{'require_development':require_actor,'load_capability':load_capability})(asset(OUT/'fit_execution_plan.json'),actor,arm)


def evaluate(actor,arm):
    require_actor(actor)
    from s7_evaluate import evaluate as frozen
    scoped_function(frozen,{'DEV_ACTORS':ACTORS})(actor,arm,None,asset(OUT/'runtime_protocol.json'),asset(OUT/'panel.json'))


def schedule(phase):
    def one(pair):
        actor,arm=pair;require_actor(actor);log=OUT/'logs'/f'K2_{phase}_{actor.replace("/","__")}_{arm}.log'
        with log.open('x') as f:code=subprocess.run([sys.executable,'-B',__file__,phase,'--actor',actor,'--arm',arm],stdout=f,stderr=subprocess.STDOUT).returncode
        print(phase,actor,arm,'exit',code,flush=True)
        return dict(actor_id=actor,arm=arm,exit_code=code,log=str(log))
    with ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(one,[(a,s) for a in ACTORS for s in ('B','C')]))
    write(OUT/(phase+'_execution.json'),dict(rows=rows,workers=2,all_completed=all(r['exit_code']==0 for r in rows),failed_groups=sum(r['exit_code']!=0 for r in rows)))
    if any(r['exit_code'] for r in rows):raise SystemExit('Failures retained; no automatic reruns or replacement')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['prepare','worker','evaluate','fit_all','evaluate_all']);ap.add_argument('--actor');ap.add_argument('--arm');ap.add_argument('--authorized-route-exception',action='store_true');args=ap.parse_args()
    if args.authorized_route_exception and args.phase!='prepare':raise PermissionError('exception_preparation_only')
    if args.phase=='prepare':prepare(args.authorized_route_exception)
    elif args.phase in ('worker','evaluate'):{'worker':worker,'evaluate':evaluate}[args.phase](args.actor,args.arm)
    else:schedule('worker' if args.phase=='fit_all' else 'evaluate')
