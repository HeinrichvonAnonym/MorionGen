"""Signed heldout orchestration around byte-identical S7 numerical entry points."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
from motiogen.evalkit.alignment.kx2b_access import ROOT,OUT,ACTORS,SIGNED,AUTH_SHA,read,write,asset,require_actor
from motiogen.evalkit.alignment.core.kx2b_protocol import scoped
from motiogen.evalkit.alignment.kx2b_capability import load_capability


WINDOW_EXCEPTION_SHA='d3da10703912640d1d346a1b862d07a010e828d6578b77d8ec7be6802acd1031'


def validate_routes(conversion,rows,audits,authority):
    failed={f['route'] for f in conversion['failures']}
    successful={r['route'] for r in rows}
    if conversion['expected_routes']!=96 or conversion['attempted_routes']+conversion['unattempted_missing_window_routes']!=96 or len(rows)+len(failed)!=96 or len(successful)!=len(rows) or failed&successful:raise ValueError('96_route_denominator')
    missing=[f for f in conversion['failures'] if f['reason']=='no_frozen_validation_window']
    if missing:
        if authority is None or authority.get('approved') is not True:raise PermissionError('missing_window_approval_required')
        windows={w['window_id']:w for w in authority['missing_windows']}
        methods={'ardy','chois','closd','dart','kimodo','primal','motionlcm','omnicontrol'}
        if {f['route'] for f in missing}!={w+'_'+m for w in windows for m in methods} or len(missing)!=authority['unattempted_exports']:raise ValueError('authorized_missing_window_denominator')
        for f in missing:
            if f['actor_id']!=windows[f['window_id']]['actor_id'] or f['family']!=windows[f['window_id']]['family'] or f['attempted'] is not False:raise ValueError('missing_window_identity')
    for f in conversion['failures']:
        if f in missing:continue
        if f['method']!='primal' or f['reason']!="ValueError('Insufficient strictly past PRIMAL context')":raise PermissionError('unauthorized_export_failure')
    if any(r['D_minus_R_A']['position_mm']['rms']>20 or r['route'] in failed for r in rows):raise PermissionError('conversion_quality_gate_failed')
    if len(audits)!=len(rows) or any(r['status']!='passed' for r in audits):raise ValueError('native_export_audit_denominator')


def prepare(authorized_route_exception=False):
    conversion=read(OUT/'conversion_gate.json');rows=list(map(read,conversion['records']));audits=list(map(read,conversion['native_audits']))
    authorization=None;authority=None
    if conversion['unattempted_missing_window_routes']:
        if not authorized_route_exception:raise PermissionError('explicit_exception_receipt_required')
        authorization=asset(ROOT/'config/evalkit_osim_alignment_v1/kx2b_window_exception_authorization_v1.json')
        if authorization['sha256']!=WINDOW_EXCEPTION_SHA:raise PermissionError('window_exception_authorization_changed')
        authority=read(authorization)
        if authority['original_signed_hashes']!=SIGNED or authority['track_B_authorization_sha256']!=AUTH_SHA or authority['authorized_track']!='B' or authority['frozen_code_or_parameters_changed'] or authority['window_replacements']:raise PermissionError('window_exception_scope')
        if authority['selection']!=asset(OUT/'selected_panel.json') or authority['planned_exports']!=96 or authority['planned_B_C_routes']!=192:raise PermissionError('window_exception_selection_identity')
    validate_routes(conversion,rows,audits,authority)
    testpath=OUT/'tests/final_acceptance_routes.json';tests=read(testpath)
    if tests['historical_passed']!=1301 or len(tests['restored_Han_tests'])!=3 or tests['skipped'] or tests['frontend_passed']!=25:raise PermissionError('regression_gate_failed')
    pref=asset(OUT/'runtime_protocol.json');caps=read(OUT/'capabilities.json')['entries']
    excluded=[dict(actor_id=f['actor_id'],route=f['route'],arm=arm,method=f['method'],reason=f['reason'],status='failed_export_before_K2') for f in conversion['failures'] for arm in ('B','C')]
    files=[ROOT/'python/scripts/s8_han_fit_worker.py',ROOT/'python/scripts/kx2b_k2.py',ROOT/'utils/motiogen/evalkit/alignment/kx2b_capability.py',*sorted((ROOT/'utils/motiogen/evalkit/alignment/core').glob('*.py'))]
    gate=write(OUT/'stage1_gate.json',dict(accepted=True,conversion=asset(OUT/'conversion_gate.json'),tests=asset(testpath),authorization=authorization,original_whole_panel_conversion_accepted=conversion['accepted'],expected_B_C_routes=192,executable_B_C_routes=192-len(excluded),excluded_routes=excluded,runtime_implementation=[asset(p) for p in files],models_updated=0))
    groups=[]
    for actor in ACTORS:
        for arm in ('B','C'):
            cap=next(c['capability'] for c in caps if c['actor_id']==actor and c['arm']==arm);jobs=[]
            for row in rows:
                if row['actor_id']!=actor:continue
                jobs.append(write(OUT/'jobs'/(arm+'_'+row['route']+'.json'),dict(schema='s7-D-only-job-v1',route=row['route'],actor_id=actor,window_id=row['window_id'],method=row['method'],arm=arm,D=row['D'],capability=cap,protocol=pref,output=str(OUT/'fits'/arm/row['route']))))
            if len(jobs)!=32-sum(e['actor_id']==actor and e['arm']==arm for e in excluded):raise ValueError('actor_route_denominator')
            groups.append(dict(actor_id=actor,arm=arm,jobs=jobs))
    write(OUT/'fit_execution_plan.json',dict(schema='s7-D-only-execution-v1',stage1_gate=gate,protocol=pref,output_root=str(OUT),workers=2,groups=groups))
    write(OUT/'K2_denominator_ledger.json',dict(planned_routes=192,executable_routes=sum(len(g['jobs']) for g in groups),excluded_routes=excluded,authorization=authorization,original_gate_rewritten=False,window_replacements=0))


def worker(actor,arm):
    require_actor(actor)
    from s8_han_fit_worker import execute
    scoped(execute,{'require_development':require_actor,'load_capability':load_capability})(asset(OUT/'fit_execution_plan.json'),actor,arm)


def evaluate(actor,arm):
    require_actor(actor)
    from s8_han_evaluate import evaluate as frozen
    scoped(frozen,{'DEV_ACTORS':ACTORS})(actor,arm,None,asset(OUT/'runtime_protocol.json'),asset(OUT/'panel.json'))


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
