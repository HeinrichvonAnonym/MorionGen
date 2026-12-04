"""Resume uncompleted motions after a logging-only correction.

Models, masks, and successful record artifacts are reused by verified hash.
The previous directory and its archived implementation remain immutable.
"""
import json
import multiprocessing
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from .artifacts import asset,verify_asset,write_new
from .optical_pipeline import read,progress
from .optical_full_roster import evaluate_record,pool_results
from .fixed_skeleton_features import DENIALS


def run(prior,output,root):
    from osim_alignment import environment
    output.mkdir(parents=True,exist_ok=False);reg_ref=asset(prior/'registration.json');old=read(reg_ref);cfg=old['config']
    prepared_ref=asset(prior/'prepared_index.json');prepared=read(prepared_ref)['actors']
    if len(prepared)!=13:raise ValueError('All frozen models required')
    # This continuation allows exactly one runtime edit, at the JSON boundary.
    relative=Path('utils/motiogen/evalkit/alignment/optical_full_roster.py')
    archived=prior/'implementation'/relative;current=root/relative
    before=archived.read_text();expected=before.replace("'frames_done':n,", "'frames_done':int(n),")
    if before==expected or current.read_text()!=expected:raise ValueError('Continuation is not the declared logging-only fix')
    refs=[reg_ref,prepared_ref];old_code=[]
    for ref in old['identities']:
        p=Path(ref['path'])
        if p.is_relative_to(root) and (prior/'implementation'/p.relative_to(root)).exists():
            snapshot=asset(prior/'implementation'/p.relative_to(root))
            if snapshot['sha256']!=ref['sha256']:raise ValueError('Prior implementation snapshot changed')
            old_code.append({'original':ref,'preserved_snapshot':snapshot});refs.append(snapshot)
        else:verify_asset(ref);refs.append(ref)
    paths=list((root/'utils/motiogen/evalkit/alignment').glob('*.py'))+list((root/'utils/motiogen/evalkit/rom').glob('*.py'))
    paths += [root/'python/scripts/osim_optical_full_roster_resume.py',root/'python/scripts/osim_alignment.py']
    for p in paths:
        refs.append(asset(p));target=output/'implementation'/p.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    completed=[];missing=[]
    for actor in prepared:
        a=actor['actor_id'];prep=read(actor['prepared']);refs.append(actor['prepared']);refs.append(prep['calibration'])
        for i,row in enumerate(prep['records']):
            prior_result=prior/a.replace('/','_')/f'record_{i:02d}'/'result.json'
            label=(a,row['member'],row['role'])
            if prior_result.exists():
                ref=asset(prior_result);r=read(ref)
                if r['calibration']!=prep['calibration'] or r['source_mask']!=row['mask_result'] or r['member']!=row['member']:raise ValueError('Completed record binding differs')
                for key in ('states','iterations','ROM'):verify_asset(r[key]);refs.append(r[key])
                completed.append((label,ref));refs.append(ref)
            else:missing.append((label,row,actor['prepared'],output/a.replace('/','_')/f'record_{i:02d}'))
    if len(completed)+len(missing)!=195:raise ValueError('Roster extent changed')
    env=environment()
    if env!=old['environment']:raise ValueError('Registered environment changed')
    registration=write_new(output/'registration.json',{'config':cfg,'identities':refs,'environment':env,
        'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
        'prior_registration':reg_ref,'prior_implementation_snapshots':old_code,
        'logging_only_change':{'before':asset(archived),'after':asset(current),'change':"frames_done: numpy integer -> Python int at JSON output"},
        'completed_records_reused':len(completed),'remaining_records':len(missing),
        'models_recalibrated':False,'masks_recomputed':False,'solver_configuration_changed':False,
        'A_qualified':False,**DENIALS})
    write_new(output/'prepared_index.json',{'actors':prepared,'registration':registration,'reused_frozen_preparation':prepared_ref})
    started=time.monotonic()
    try:
        with ProcessPoolExecutor(max_workers=cfg['validation_workers'],mp_context=multiprocessing.get_context('spawn')) as pool:
            pending={pool.submit(evaluate_record,row,prep,cfg,folder):label for label,row,prep,folder in missing}
            new=pool_results(pool,pending,output,len(missing),'remaining_motion_IK',started)
        all_rows=completed+new;actors=[]
        for a in prepared:
            actor=a['actor_id'];records=[{'member':l[1],'role':l[2],'result':r} for l,r in all_rows if l[0]==actor]
            ref=write_new(output/actor.replace('/','_')/'result.json',{'actor_id':actor,'prepared':a['prepared'],
                'records':sorted(records,key=lambda r:r['member']),'A_qualified':False,**DENIALS})
            actors.append({'actor_id':actor,'result':ref})
        for ref in refs:verify_asset(ref)
        write_new(output/'index.json',{'actors':actors,'registration':registration,'elapsed_s':time.monotonic()-started,
            'completed_prior_records':len(completed),'newly_completed_records':len(new),'identity_preservation_passed':True,
            'A_qualified':False,**DENIALS})
        progress(output/'progress.json',{'state':'completed','actors':13,'motions':195,'elapsed_s':time.monotonic()-started})
    except BaseException as exc:
        progress(output/'progress.json',{'state':'failed','error':repr(exc),'elapsed_s':time.monotonic()-started});raise
