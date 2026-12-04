"""Isolated Gate 1 pilot runner; full Dev requires a passing r3 gate receipt."""
import argparse
import json
from pathlib import Path
import time

from motiogen.evalkit.alignment.protocol_d_v2.access import ROOT, OUT, PILOTS, require_actor, install_guard
from motiogen.evalkit.alignment.artifacts import asset, write_new
from motiogen.evalkit.alignment.core._io import read

HISTORY=OUT.parent


def prepare(run):
    protocol=asset(ROOT/'config/evalkit_osim_alignment_v1/protocol_d_v2.json')
    manifest=read(asset(ROOT/'config/evalkit_osim_alignment_v1/kx1_full_chain_freeze_manifest_v1.json'))
    refs={r['id']:{k:r[k] for k in ('path','sha256')} for r in manifest['assets'] if r['kind']=='frozen_asset'}
    registrations={}
    for kind,folder in [('dev','20261128_s6_16dev_actor_projection'),('han','20261129_s8_prep_han_kxdev_and_k2_stress')]:
        original=asset(HISTORY/folder/'registration.json');reg=read(original)
        reg['actors']=[r for r in reg['actors'] if r['actor_id'] in PILOTS]
        reg['protocol_d_v2_registration']=dict(protocol=protocol,source_registration=original)
        registrations[kind]=write_new(run/(kind+'_registration.json'),reg)
    actors=[]
    for actor in PILOTS:
        kind='han' if actor.startswith('han/') else 'dev';reg=read(registrations[kind]);a=next(a for a in reg['actors'] if a['actor_id']==actor)
        rows=sorted([r for r in a['motions'] if r['role']=='validation'],key=lambda r:r['motion_id'])
        if kind=='han':
            selected=[next((r for r in rows if r.get('action')==action),None) for action in ('static','walk','jumpingjack')]
            selected=[r for r in selected if r is not None]
        else:selected=rows[:1]
        mr=next(r for group in ('M_K_dev','M_K_Han_dev') for r in manifest['models'][group] if r['actor']==actor)
        old=refs[mr['assets']['m_k_actor']]
        old_freeze=asset(Path(old['path']).parent/'freeze.json')
        oldmx=asset(HISTORY/'20261129_s8_core1_han_force_audit_and_closure/han__s006/model/receipt.json') if actor=='han/s006' else None
        actors.append(dict(old_mx_receipt=oldmx,actor_id=actor,registration=registrations[kind],old_model=old,old_freeze=old_freeze,
            calibration_motions=sorted(r['motion_id'] for r in a['motions'] if r['role']=='calibration'),
            validation_motions=[r['motion_id'] for r in selected],validation_frames=sum(r['expected_frames'] for r in selected)))
    implementation=[asset(p) for p in sorted((ROOT/'utils/motiogen/evalkit/alignment/protocol_d_v2').glob('*.py'))]
    implementation += [asset(ROOT/'python/scripts/protocol_d_v2.py'),asset(ROOT/'scripts/run_protocol_d_v2.sh'),asset(ROOT/'scripts/run_protocol_d_v2_review.sh')]
    result=write_new(run/'registration.json',dict(schema='protocol-d-v2-phase0-registration',protocol=protocol,actors=actors,
        implementation=implementation,phase1_authorized=False,phase1_conditionally_authorized=True,heldout_authorized=False,validation_frames_used_for_calibration=0))
    print(json.dumps(dict(registration=result,actors=[(a['actor_id'],a['validation_frames']) for a in actors]),ensure_ascii=False),flush=True)


def source_for(row,run):
    actor=row['actor_id'];dest=run/require_actor(actor)
    dest.mkdir(exist_ok=True)
    if actor.startswith('han/'):
        from motiogen.evalkit.alignment.han_projection_source import HanProjectionSource
        return HanProjectionSource(row['registration'],actor,dest/'source_access.jsonl')
    from motiogen.evalkit.alignment.projection_sources_v3 import DevelopmentSource
    return DevelopmentSource(row['registration'],actor,dest/'source_access.jsonl')


def calibrate_actor(row,run,registration):
    from motiogen.evalkit.alignment.protocol_d_v2.calibration import calibrate,derive_mx
    actor=row['actor_id'];source=source_for(row,run)
    records=[source.load(m) for m in row['calibration_motions']]
    print(actor,'calibration_frames',sum(len(r['time']) for r in records),flush=True)
    dest=run/require_actor(actor)
    frozen=calibrate(source,records,dest/'target',registration['protocol'])
    # Independent mass is applied only AFTER geometry has been frozen. Stature
    # never crosses the calibration API boundary.
    mass=48.99 if actor=='han/s006' else None
    mx=derive_mx(frozen,dest/'model_x',mass)
    source.verify_inputs()
    write_new(dest/'calibration_result.json',dict(actor_id=actor,freeze=frozen,mx=mx,
        calibration_frames=sum(len(r['time']) for r in records),validation_frames_used=0,status='MODEL_FROZEN'))
    print(actor,'MODEL_FROZEN',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','calibrate','evaluate','report']);p.add_argument('--run',required=True);p.add_argument('--actor',choices=PILOTS)
    args=p.parse_args();run=Path(args.run)
    if not run.is_relative_to(OUT) or not run.name.startswith('phase0_'):raise PermissionError('task_run_required')
    if args.actor:require_actor(args.actor)
    from motiogen.evalkit.alignment.protocol_d_v2.sandbox import install_write_sandbox
    install_write_sandbox(OUT)
    guard=install_guard(run/'logs'/('python_'+args.stage+'_'+str(time.time_ns())+'.jsonl'))
    from motiogen.evalkit.alignment.protocol_d_v2.calibration import osim
    osim()
    if args.stage=='prepare':prepare(run)
    elif args.stage=='report':
        from motiogen.evalkit.alignment.protocol_d_v2.reporting import report
        report(run)
    else:
        if not args.actor:raise ValueError('--actor required')
        reg=read(asset(run/'registration.json'));row=next(r for r in reg['actors'] if r['actor_id']==args.actor)
        from motiogen.evalkit.alignment.artifacts import verify_asset
        for ref in reg['implementation']:verify_asset(ref)
        dest=run/require_actor(args.actor);dest.mkdir(exist_ok=True)
        try:
            if args.stage=='calibrate':calibrate_actor(row,run,reg)
            else:
                from motiogen.evalkit.alignment.protocol_d_v2.evaluation import evaluate
                evaluate(source_for(row,run),row,run)
        except Exception as exc:
            write_new(dest/(args.stage+'_failure_'+str(time.time_ns())+'.json'),dict(actor_id=args.actor,type=type(exc).__name__,error=str(exc),stage=args.stage))
            raise
    if guard['denied']:raise PermissionError('unexpected_denied_access')


if __name__=='__main__':main()
