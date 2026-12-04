"""Recompute native R_K and D-only K with unchanged causal route state."""
import time
from pathlib import Path
import numpy as np
from . import ROOT,read,asset,write_new,verify_asset,require_actor
from .models import context,source_for
from ..core.actor_projection import Projector
from ..core.continuity_projection_v3_3 import ContinuityProjector
from ..core.k2_fixed_actor import FixedCapability,FixedActorSolver,CONTINUITY_SHA,METHODS
from ..protocol_d_v2.calibration import AnatomicalProjector
from ..protocol_d_v2.capability import AnatomicalFixedActorSolver
from ..protocol_d_v2.evaluation import metrics
from ..artifacts import identity
from ..core.handoff_contract import CACHE_FIELDS,cache_key,FLAGS
from ..protocol_d_v2 import VERSION


def capability(run,row,cal,windows,path):
    """Explicit Dev authorization, same seven-hash identity, separate schema."""
    reg,_,_=context(run,row['actor_id'])
    f=read(cal['freeze']);s=read(row['registration'])
    a=next(a for a in s['actors'] if a['actor_id']==row['actor_id'])
    solver=asset(ROOT/'config/evalkit_osim_alignment_v1/s6_projection_v3_3.json')
    if solver['sha256']!=CONTINUITY_SHA or f['version']!=VERSION or f['protocol']!=reg['protocol'] or not f['frozen']:
        raise ValueError('frozen_r3_identity_required')
    hashes=dict(zip(CACHE_FIELDS,[a['certificate']['sha256'],a['model']['sha256'],f['model']['sha256'],f['attachment']['sha256'],f['mapping']['sha256'],reg['protocol']['sha256'],solver['sha256']]))
    doc=dict(schema=VERSION+'-phase1-capability',actor_id=row['actor_id'],version=VERSION,
        authorization=reg['authorization'],freeze=cal['freeze'],source_registration=row['registration'],protocol=reg['protocol'],
        solver=solver,model_contract=s['model_contract'],cache_fields=hashes,allowed_windows=list(windows),
        cache_key=cache_key(actor_id=row['actor_id'],actor_version=VERSION,**hashes))
    ref=write_new(path,doc)
    protected=(ref,reg['authorization'],cal['freeze'],row['registration'],reg['protocol'],solver,s['model_contract'],*f['immutable_assets'])
    cap=FixedCapability(row['actor_id'],'C',cal['freeze'],s['model_contract'],solver,identity(hashes),protected,tuple(windows))
    cap.verify()
    return cap,ref


def solve_routes(solver,records,keys,methods=None,window_ids=None,actor='',label=''):
    """Batch independent sequences at equal tick, identical per-route history."""
    outputs={};started=time.monotonic();keys=list(keys)
    if len(set(keys))!=len(keys):raise ValueError('route_key_collision')
    for tick in range(max(len(r['time']) for r in records)):
        active=[i for i,r in enumerate(records) if tick<len(r['time'])]
        current={k:np.stack([records[i][k][tick] for i in active]) for k in ('time','frames','position_valid','rotation_valid')}
        if methods is None:
            batch=solver.step([keys[i] for i in active],current)
        else:
            batch=solver.step_routes([keys[i] for i in active],[window_ids[i] for i in active],[methods[i] for i in active],current)
        for j,i in enumerate(active):
            if i not in outputs:outputs[i]={k:np.empty((len(records[i]['time']),)+v.shape[1:],dtype=v.dtype) for k,v in batch.items()}
            for k,v in batch.items():outputs[i][k][tick]=v[j]
        if tick%500==0:print(actor,label,'tick',tick,'active',len(active),'s',round(time.monotonic()-started,1),flush=True)
    for i,r in enumerate(records):outputs[i]['time']=r['time']
    return [outputs[i] for i in range(len(records))]


def save_native(record,arrays,projector,path):
    x=arrays['q'][:,[projector.fk.index[n] for n in projector.fk.free]]
    _,pe,re=projector.verify_native(x)
    arrays['coordinate_names']=np.asarray(projector.fk.names)
    with path.open('xb') as h:np.savez_compressed(h,**arrays)
    summary=metrics(record,arrays['target_transforms'],arrays['solver_status'])
    summary.update(native_position_max_m=pe,native_rotation_matrix_max=re,arrays=asset(path),
        solver='unchanged r3 native-input causal continuity; independent batched sequence state')
    summary['joint_angles_deg']={n:dict(min=float(np.min(np.degrees(arrays['q'][:,projector.fk.index[n]]))),
        median=float(np.median(np.degrees(arrays['q'][:,projector.fk.index[n]]))),max=float(np.max(np.degrees(arrays['q'][:,projector.fk.index[n]]))))
        for n in ('pelvis_tilt','pelvis_list','lumbar_extension','lumbar_bending')}
    return summary


def native_actor(run,actor):
    reg,row,dest=context(run,actor)
    cal=read(asset(dest/'calibration_result.json'));frozen=read(cal['freeze']);source=source_for(row,dest)
    source.enable_evaluation(cal['freeze']);sr=source.access.registration
    directory=dest/'native';directory.mkdir(exist_ok=False)
    motions_all=(row['calibration_motions'] if actor.startswith('han/') else [])+row['validation_motions']
    cap,capref=capability(run,row,cal,motions_all,directory/'capability.json')
    new=AnatomicalProjector(cal['freeze'],sr);old=Projector(row['old_freeze'],sr)
    solver_ref=cap.protocol;results=[]
    total_frames=0
    for start in range(0,len(motions_all),32):
        motions=motions_all[start:start+32]
        records=[source.load(m) for m in motions]
        # Reference generation is a separate offline stage. Streaming API still
        # receives current D only; no future frame or reference reaches fit.
        newsolver=AnatomicalFixedActorSolver(cap,'ardy')
        newarrays=solve_routes(newsolver,records,motions,actor=actor,label='new R_K')
        newsolver.close()
        oldsolver=ContinuityProjector(old,solver_ref)
        oldarrays=solve_routes(oldsolver,records,motions,actor=actor,label='old R_K')
        for index,(record,n,o) in enumerate(zip(records,newarrays,oldarrays),start):
            md=directory/f'record_{index:04d}';md.mkdir(exist_ok=False)
            ns=save_native(record,n,new,md/'new_K.npz');os=save_native(record,o,old,md/'old_K.npz')
            total_frames+=len(record['time'])
            result=write_new(md/'result.json',dict(actor_id=actor,motion_id=record['motion_id'],role=record['role'],
                new_K=ns,old_K=os,original_frames=len(record['time']),reference_recomputed=True,**FLAGS))
            results.append(result)
        del records,newarrays,oldarrays
    source.verify_inputs()
    write_new(dest/'native_result.json',dict(actor_id=actor,records=results,capability=capref,
        original_frames=total_frames,validation_frames=row['validation_frames'],postfreeze_Han_calibration_motion_evaluation=actor.startswith('han/'),
        completed=len(results)==len(motions_all),qualification_promoted=False))
    print(actor,'FULL_NATIVE_COMPLETE',row['validation_frames'],'frames',flush=True)
