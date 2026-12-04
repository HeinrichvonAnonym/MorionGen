"""Match demands before solving, preserve feasible output without post-filtering."""
import argparse,time
import numpy as np
from motiogen.evalkit.alignment.s8_core2a_v3_access import *
from motiogen.evalkit.alignment.core.s8_core2a_v3_predict import GRID,predict_arrays,key
from motiogen.evalkit.alignment.core.s8_core2a_v2_inputs import inputs,audit
from motiogen.evalkit.alignment.core.s8_core2a_math import residual_metrics
from motiogen.evalkit.alignment.core.s8_core2a_metrics import score


def load_array(actor,ref):
    require_actor(actor);verify(ref)
    with np.load(ref['path'],allow_pickle=False) as a:return {k:a[k] for k in a.files}


def paired_change(w,previous,z,mass,height):
    """Fixed paired support; no assumption that only zero-load frames change."""
    bw=mass*9.80665;mask=z['eligible']&np.isfinite(w).all((1,2))&np.isfinite(previous).all((1,2))
    active=z['optical_contact']&mask[:,None];count=z['optical_contact'].sum(1)
    floor=np.minimum(.005*bw,np.maximum(0.,.25*z['required_lp10'][:,1]/np.maximum(1,count)))
    positive=mask&(count>0)&(z['required_lp10'][:,1]>0)
    delta=w[mask]-previous[mask];force=np.linalg.norm(delta[:,:,:3],axis=-1)/bw
    normalized=delta/np.r_[np.full(3,bw),np.full(3,bw*height)]
    def balance(pred):
        diff=z['required_lp10'][mask]-pred[mask].sum(1)
        force=diff[:,:3]/bw;moment=(diff[:,3:]-np.cross(z['COM'][mask],diff[:,:3]))/(bw*height)
        return dict(force_rms_bw=float(np.sqrt(np.mean(np.sum(force**2,axis=1)))),
                    balance_objective_rms=float(np.sqrt(np.mean(np.sum(force**2,axis=1)+np.sum(moment**2,axis=1)))))
    return dict(frames=int(mask.sum()),active_foot_frames=int(active.sum()),
        v2_active_zero_load_foot_frames=int(np.sum(active&(previous[:,:,1]<=1e-10))),
        v2_below_base_foot_frames=int(np.sum(active&positive[:,None]&(previous[:,:,1]<floor[:,None]-1e-9))),
        base_binding_foot_frames=int(np.sum(active&positive[:,None]&(abs(w[:,:,1]-floor[:,None])<=1e-9))),
        changed_frames_above_1e_9_normalized=int(np.sum(np.max(abs(normalized),axis=(1,2))>1e-9)),
        foot_force_change_rms_bw=float(np.sqrt(np.mean(force**2))),
        foot_force_change_p50_bw=float(np.percentile(force,50)),foot_force_change_p95_bw=float(np.percentile(force,95)),
        foot_force_change_max_bw=float(force.max()),v2=balance(previous),v3=balance(w),
        nonpositive_demand_frames=int(np.sum(mask&(z['required_lp10'][:,1]<=0))),
        nonpositive_demand_reference_loaded_foot_frames=int(np.sum(mask[:,None]&(z['required_lp10'][:,1,None]<=0)&(z['gold_lp10'][:,:,1]>.05*bw))))


def run(row):
    sid=require_actor(row['actor_id']);dest=OUT/('han__'+sid)/'prediction'/row['motion_id'];dest.mkdir(parents=True,exist_ok=True)
    if (dest/'result.json').exists():return read(dest/'result.json')
    started=time.monotonic();z=load_array(row['actor_id'],row['native_arrays']);mass,height=ANTHRO[row['actor_id']]
    matched=inputs(z);outputs,diag=predict_arrays(matched,mass,height,[('physics',0.),*GRID])
    raw,rawdiag=predict_arrays(inputs(z,False),mass,height,[('physics',0.)])
    previous=load_array(row['actor_id'],row['v2_prediction_arrays'])
    scores={};checks={};paired={};arrays={'time':z['time'],'eligible':z['eligible'],'joint_moments_lp10':matched['joint_moments']}
    support_count=np.sum(z['gold_tristate']==2,axis=1)
    for name,w in outputs.items():
        arrays[name+'_lp10']=w
        scores[name]={'lp10':{kind:score(w,z['gold_lp10'],z['time'],z['eligible'],mass,height,row['events'],mask)
            for kind,mask in [('all',None),('single',support_count==1),('double',support_count==2)]}}
        checks[name]=audit(w,z['polygons'],z['optical_contact'],z['eligible'])
        paired[name]=paired_change(w,previous[name+'_lp10'],z,mass,height)
    arrays['physics_raw']=raw['physics_0']
    file=dest/'predictions.npz';np.savez_compressed(file,**arrays)
    result=dict(actor_id=row['actor_id'],motion_id=row['motion_id'],original_group=row['original_group'],family=row['family'],
        source_frames=len(z['time']),evaluation_frames=int(z['eligible'].sum()),arrays=asset(file),source=row['native_receipt'],
        scores=scores,events=row['events'],event_source=row['event_receipt'],prediction_diagnostics=diag,raw_physics_diagnostics=rawdiag,
        constraints=checks,output_filter_passes=0,paired_v2_change=paired,paired_v2_source=row['v2_prediction'],
        physics_matched=residual_metrics(z['required_lp10'],outputs['physics_0'],z['eligible']&np.isfinite(outputs['physics_0']).all((1,2)),mass,height),
        physics_raw=residual_metrics(z['required'],raw['physics_0'],z['eligible']&np.isfinite(raw['physics_0']).all((1,2)),mass,height),
        elapsed_seconds=time.monotonic()-started,**FLAGS)
    write(dest/'result.json',result);print(row['motion_id'],result['evaluation_frames'],round(result['elapsed_seconds'],2),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--actor',required=True);p.add_argument('--motions',nargs='*');a=p.parse_args()
    require_actor(a.actor);install_guard();reg=read(OUT/'registration.json');selected=a.motions or reg['prediction_motions']
    for row in reg['records']:
        if row['actor_id']==a.actor and row['motion_id'] in selected:run(row)
