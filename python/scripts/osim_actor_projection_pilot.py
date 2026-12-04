"""Explicitly registered two-development-actor pilot, using public core APIs."""
import argparse
import json
import os
from pathlib import Path
import time
import sys
import shutil
# A sibling CLI named motion_retarget.py must not shadow the installed local
# source adapter package. This changes module search order, not the environment.
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
import numpy as np
from motiogen.evalkit.alignment.core._io import read, write_new, verify_asset
from motiogen.evalkit.alignment.artifacts import asset
from motiogen.evalkit.alignment.core.pilot_access import PilotAccess, install_heldout_read_seal
from motiogen.evalkit.alignment.core.actor_projection import calibrate, Projector, errors, distributions
from motiogen.evalkit.alignment.core.actor_projection_audit import NativeAudit, foot_proxy_errors, proxy_summary
from motiogen.evalkit.alignment.projection_sources import ProjectionSource


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['calibrate','evaluate','audit','geometry']);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--actor',required=True);p.add_argument('--attempt',default='v1');p.add_argument('--resume-from',type=Path);args=p.parse_args()
    root=args.root.resolve();os.chdir(root)
    regref=asset(root/'registration.json');reg=read(regref)
    contract=read(reg['contract_at_registration'])
    inventory=json.loads(Path('/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_k5_core_consolidation/frozen_inputs.json').read_text())['assets']
    denied=install_heldout_read_seal(contract,root/'access_denials.jsonl',inventory)
    actor_dir=root/args.actor.replace('/','__');actor_dir.mkdir(exist_ok=True)
    access=PilotAccess(regref,args.actor,actor_dir/'access.jsonl');source=ProjectionSource(access)
    attempt=actor_dir/(args.phase+'_'+args.attempt);attempt.mkdir(exist_ok=False)
    impl=attempt/'implementation';impl.mkdir()
    for f in [Path(__file__),*Path(__file__).parents[2].joinpath('utils/motiogen/evalkit/alignment/core').glob('*.py'),
              Path(__file__).parents[2]/'utils/motiogen/evalkit/alignment/projection_sources.py']:
        shutil.copyfile(f,impl/f.name)
    write_new(attempt/'run.json',{'phase':args.phase,'actor':args.actor,'registration':regref,
        'started_unix':time.time(),'implementation':[asset(f) for f in sorted(impl.iterdir())]})
    resume=None
    if args.resume_from:
        resume=args.resume_from.resolve()
        if args.phase!='evaluate' or not resume.is_relative_to(actor_dir):raise ValueError('Invalid resume scope')
        oldrun=json.loads((resume/'run.json').read_text())
        if oldrun['actor']!=args.actor or oldrun['registration']!=regref or oldrun['phase']!='evaluate':raise ValueError('Resume identity changed')
        for ref in oldrun['implementation']:verify_asset(ref)
        write_new(attempt/'resume.json',{'prior_run':asset(resume/'run.json'),'reason':'resume after ENOSPC; complete pinned records only'})
    print(json.dumps({'phase':args.phase,'actor':args.actor,'event':'started'}),flush=True)
    if args.phase=='calibrate':
        records=[]
        for row in access.rows.values():
            if row['role']!='calibration':continue
            print('loading calibration '+row['motion_id'],flush=True);r=source.load(row['motion_id']);records.append(r)
            print('loaded '+str(r['original_frames']),flush=True)
        freeze=calibrate(access,source,records,attempt/'target')
        access.verify_inputs();write_new(attempt/'result.json',{'freeze':freeze,'denied_access':denied})
        write_new(actor_dir/'selected_freeze.json',freeze)
        print(json.dumps({'event':'frozen','freeze':freeze}),flush=True);return
    freeze=json.loads((actor_dir/'selected_freeze.json').read_text());access.enable_evaluation(freeze)
    projector=Projector(freeze,reg);records=[];pooled={'calibration':[],'validation':[]};native_p=native_r=0.
    if args.phase=='geometry':
        definition=source.foot_proxy_definition();definition['target_model']=read(freeze)['model'];definition['target_mapping']=read(freeze)['mapping']
        definition_ref=write_new(attempt/'foot_proxy_definition.json',definition)
        evaluation_ref=json.loads((actor_dir/'selected_evaluation.json').read_text());evaluation=read(evaluation_ref)
        for i,ref in enumerate(evaluation['records']):
            old=read(ref);verify_asset(old['states']);r=source.load(old['motion_id'])
            with np.load(old['states']['path'],allow_pickle=False) as z:target=z['target_transforms']
            values=foot_proxy_errors(r,target,definition);directory=attempt/('record_'+str(i).zfill(2));directory.mkdir()
            np.savez_compressed(directory/'geometry_errors.npz',time=r['time'],**values)
            records.append(write_new(directory/'result.json',{'motion_id':old['motion_id'],'role':old['role'],
                'frames':len(r['time']),'errors':asset(directory/'geometry_errors.npz'),'metrics':proxy_summary(values)}))
            pooled[old['role']].append(values);print(json.dumps({'event':'geometry','motion':old['motion_id'],'frames':len(r['time'])}),flush=True)
        scopes={key:proxy_summary({k:np.concatenate([v[k] for v in rows]) for k in rows[0]}) for key,rows in pooled.items()}
        access.verify_inputs()
        for ref in read(freeze)['immutable_assets']:verify_asset(ref)
        result=write_new(attempt/'result.json',{'actor_id':args.actor,'definition':definition_ref,'records':records,'scopes':scopes,
            'source_evaluation':evaluation_ref,'true_sole_contact_observed':False,'model_updates':0,'input_hashes_unchanged':True})
        write_new(actor_dir/'selected_geometry.json',result);print(json.dumps({'event':'geometry_complete','result':result}),flush=True);return
    if args.phase=='audit':
        evaluation_ref=json.loads((actor_dir/'selected_evaluation.json').read_text());evaluation=read(evaluation_ref)
        auditor=NativeAudit(projector,attempt);audits=[]
        for i,ref in enumerate(evaluation['records']):
            old=read(ref);verify_asset(old['states']);r=source.load(old['motion_id'])
            with np.load(old['states']['path'],allow_pickle=False) as z:ledger={k:z[k] for k in z.files}
            a=auditor.record(r,ledger);directory=attempt/('record_'+str(i).zfill(2));directory.mkdir()
            np.savez_compressed(directory/'audited_errors.npz',time=r['time'],position_error_mm=a['position_error_mm'],
                relative_rotation_error_deg=a['relative_rotation_error_deg'],solver_status=a['solver_status'],
                target_met=a['target_met'],head_relative_rotation_matrix=a['head_relative_rotation_matrix'],
                **{'feature_'+k:v for k,v in a['features'].items()},**a['geometry'])
            summary=dict(a['summary'],motion_id=old['motion_id'],role=old['role'],source_evaluation=ref,
                states=asset(directory/'audited_errors.npz'),native_audit=a['audit'])
            records.append(write_new(directory/'result.json',summary));audits.append(a['audit'])
            pooled[old['role']].append((a['position_error_mm'],a['relative_rotation_error_deg'],a['features'],a['geometry'],a['solver_status'],a['target_met']))
            print(json.dumps({'event':'audited','motion':old['motion_id'],'frames':len(r['time']),
                'native_export_position_max_m':a['audit']['native_export_position_max_m']}),flush=True)
        scopes={}
        for scope,items in pooled.items():
            feats={k:np.concatenate([a[2][k] for a in items]) for k in items[0][2]}
            geo={k:np.concatenate([a[3][k] for a in items]) for k in items[0][3]}
            scopes[scope]=distributions(np.concatenate([a[0] for a in items]),np.concatenate([a[1] for a in items]),
                feats,geo,np.concatenate([a[4] for a in items]),np.concatenate([a[5] for a in items]))
            scopes[scope]['motions']=len(items)
        access.verify_inputs()
        for ref in read(freeze)['immutable_assets']:verify_asset(ref)
        result=write_new(attempt/'result.json',{'actor_id':args.actor,'freeze':freeze,'registration':regref,
            'source_evaluation':evaluation_ref,'scopes':scopes,'records':records,'all_original_frames':sum(a['frames'] for a in audits),
            'all_frame_native_body_count':22,'native_export_position_max_m':max(a['native_export_position_max_m'] for a in audits),
            'native_export_matrix_max':max(a['native_export_matrix_max'] for a in audits),
            'canonical_position_max_m':max(a['canonical_position_max_m'] for a in audits),
            'canonical_matrix_max':max(a['canonical_matrix_max'] for a in audits),
            'noncalibration_parameter_updates':0,'input_hashes_unchanged':True,'model_hashes_unchanged':True,
            'heldout_motion_reads':0,'denied_access':denied,'readout_singularities_excluded':True})
        selector='selected_audit.json' if args.attempt=='v1' else 'selected_audit_'+args.attempt+'.json'
        write_new(actor_dir/selector,result);print(json.dumps({'event':'audit_complete','result':result}),flush=True);return
    for number,row in enumerate(access.rows.values()):
        previous=resume/('record_'+str(number).zfill(2))/'result.json' if resume else None
        if previous and previous.exists():
            old=read(asset(previous));verify_asset(old['states'])
            if old['motion_id']!=row['motion_id'] or old['role']!=row['role']:raise ValueError('Resume record identity changed')
            with np.load(old['states']['path'],allow_pickle=False) as z:
                pe=z['position_error_mm'];re=z['relative_rotation_error_deg'];status=z['solver_status'];met=z['target_met']
                fe={k.removeprefix('feature_'):z[k] for k in z.files if k.startswith('feature_')}
                geometry={k:z[k] for k in z.files if k.endswith('_position_mm') or k.endswith('_height_signed_mm')}
            if len(status)!=old['frames']:raise ValueError('Resume frame count changed')
            records.append(asset(previous));pooled[row['role']].append((pe,re,fe,geometry,status,met))
            native_p=max(native_p,old['native_position_max_m']);native_r=max(native_r,old['native_matrix_max'])
            print(json.dumps({'event':'reused_verified_record','motion':row['motion_id'],'frames':len(status)}),flush=True);continue
        print('loading evaluation '+row['motion_id'],flush=True);r=source.load(row['motion_id']);n=len(r['time'])
        xs=[];ts=[];statuses=[];its=[];pgs=[];qs=[];npmax=nrmax=0.;start=time.time()
        for a in range(0,n,reg['solver']['batch_frames']):
            b=min(a+reg['solver']['batch_frames'],n)
            part={k:v[a:b] if isinstance(v,np.ndarray) and len(v)==n else v for k,v in r.items()}
            x,t,status,it,pg=projector.solve(part);q,pe,re=projector.verify_native(x)
            xs.append(x);ts.append(t);statuses.append(status);its.append(it);pgs.append(pg);qs.append(q)
            npmax=max(npmax,pe);nrmax=max(nrmax,re)
            if a%4096==0:print(json.dumps({'motion':row['motion_id'],'frames':b,'total':n,'elapsed_s':time.time()-start}),flush=True)
        T=np.concatenate(ts);status=np.concatenate(statuses);q=np.concatenate(qs)
        pe,re,fe,geometry=errors(r,T,source.mapping)
        with np.errstate(invalid='ignore'):
            pr=np.sqrt(np.nanmean(pe**2,axis=1))/1000;rr=np.sqrt(np.nanmean(re**2,axis=1))
        met=(pr<=reg['solver']['position_RMS_target_m'])&(rr<=reg['solver']['observable_rotation_RMS_target_deg'])
        summary=distributions(pe,re,fe,geometry,status,met)
        record_dir=attempt/('record_'+str(number).zfill(2));record_dir.mkdir()
        np.savez_compressed(record_dir/'states_and_errors.npz',time=r['time'],q=q,coordinate_names=projector.fk.names,
            target_transforms=T,source_position_valid=r['position_valid'],source_rotation_valid=r['rotation_valid'],
            position_error_mm=pe,relative_rotation_error_deg=re,solver_status=status,
            solver_iterations=np.concatenate(its),projected_gradient=np.concatenate(pgs),target_met=met,
            **{'feature_'+k:v for k,v in fe.items()},**geometry)
        summary.update(motion_id=row['motion_id'],role=row['role'],states=asset(record_dir/'states_and_errors.npz'),
            native_position_max_m=npmax,native_matrix_max=nrmax,all_frame_native_count=n)
        ref=write_new(record_dir/'result.json',summary);records.append(ref)
        pooled[row['role']].append((pe,re,fe,geometry,status,met))
        native_p=max(native_p,npmax);native_r=max(native_r,nrmax)
        print(json.dumps({'event':'record_done','motion':row['motion_id'],'frames':n,
            'position_rms_mm':summary['pooled_position_mm']['rms'],'convergence':summary['convergence_fraction']}),flush=True)
    scopes={}
    for scope,items in pooled.items():
        feats={k:np.concatenate([a[2][k] for a in items]) for k in items[0][2]}
        geo={k:np.concatenate([a[3][k] for a in items]) for k in items[0][3]}
        scopes[scope]=distributions(np.concatenate([a[0] for a in items]),np.concatenate([a[1] for a in items]),
            feats,geo,np.concatenate([a[4] for a in items]),np.concatenate([a[5] for a in items]))
        scopes[scope]['motions']=len(items)
    access.verify_inputs()
    for ref in read(freeze)['immutable_assets']:verify_asset(ref)
    result=write_new(attempt/'result.json',{'actor_id':args.actor,'freeze':freeze,'registration':regref,'scopes':scopes,
        'records':records,'all_original_frames':sum(read(ref)['frames'] for ref in records),
        'native_position_max_m':native_p,'native_matrix_max':native_r,'noncalibration_parameter_updates':0,
        'input_hashes_unchanged':True,'model_hashes_unchanged':True,'heldout_motion_reads':0,'denied_access':denied})
    write_new(actor_dir/'selected_evaluation.json',result)
    print(json.dumps({'event':'actor_complete','result':result}),flush=True)


if __name__=='__main__':main()
