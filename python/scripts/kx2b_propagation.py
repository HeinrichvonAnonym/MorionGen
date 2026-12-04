"""Frozen native-clock demands, matched J/L chains and rigid signed defects."""
import argparse
import time
import numpy as np
from motiogen.evalkit.alignment.kx2b_access import OUT,ACTORS,ANTHRO,read,write,asset,verify,require_actor
from motiogen.evalkit.alignment.kx2b_runtime import DYNAMICS,FLAGS
from motiogen.evalkit.alignment.core.s8_core2a_native import NativeDemand
from motiogen.evalkit.alignment.core.s8_core2a_propagation import native_trajectory,shoe_geometry,resample
from motiogen.evalkit.alignment.core.s8_core2a_math import lowpass,interpolate_segments,residual_metrics
from motiogen.evalkit.alignment.core.s8_core2a_v3_predict import predict_arrays,key
from motiogen.evalkit.alignment.core.s8_core2a_v2_inputs import audit
from s8_core2a_v2_propagation import transform
from kx2b_predict import arrays

KERNELS=[('minimum_joint_moment_temporal',.0001),('legacy',0.)]
DELTAS=(0.,.02,.03,.05,-.02,-.03,-.05)

def projected(z,values,target):
    valid=np.isfinite(values).reshape(len(values),-1).all(1)
    return resample(z['time'],values,valid,z.get('source_break',np.zeros(len(values),bool)),target)

def attachments():
    reg=read(DYNAMICS/'registration.json');actors=[]
    for actor in ACTORS:
        options=sorted((r for r in reg['records'] if r['actor_id']==actor and r['action'] in ('static','idling') and r['states']),key=lambda r:(r['action']!='static',r['motion_id']))
        for row in options:
            ref=asset(DYNAMICS/actor.replace('/','__')/'native'/row['motion_id']/'result.json');z=arrays(read(ref)['arrays'])
            with np.load(row['arrays']['path'],allow_pickle=False) as raw:quiet=raw['quiet']
            valid=quiet&z['optical_valid']&np.isfinite(z['foot_origin']).all((1,2))&np.isfinite(z['polygons']).all((1,2,3))
            if not valid.any():continue
            i=int(np.flatnonzero(valid)[0]);local={s:((z['polygons'][i,k//2]-z['foot_origin'][i,k])@z['foot_rotation'][i,k]).tolist() for k,s in ((0,'l'),(2,'r'))}
            actors.append(dict(actor_id=actor,source_motion=row['motion_id'],source_frame=i,time_s=float(z['time'][i]),native_receipt=ref,source_optical=row['arrays'],local_vertices_calcn=local,force_used=False,policy='unchanged X4.1 first static then idling quiet frame; no scale or floor fit'))
            break
        else:raise ValueError('no_independent_shoe_attachment:'+actor)
    write(DYNAMICS/'rigid_shoe_attachments.json',dict(actors=actors,model_changes=0,defect_or_prediction_error_used=False))

def evaluate(actor,window,label,z,reference,local,dest):
    if (dest/'result.json').exists():return asset(dest/'result.json')
    start=time.monotonic();mass,height=ANTHRO[actor];bw=mass*9.80665;t=reference['time'];mask=reference['eligible'];dest.mkdir(parents=True,exist_ok=True)
    payload=dict(time=t,support=mask);cases={key(f,w):[] for f,w in KERNELS};checks={};chains={};force_error={}
    if mask.any():
        req=lowpass(projected(z,z['required'],t),mask,10)[0]
        joint=lowpass(projected(z,z['joint_moments'],t),mask,10)[0]
        ref=lowpass(reference['required'],mask,10)[0];gold=lowpass(reference['gold_raw'],mask,10)[0]
        base=dict(time=t,required=req,COM=projected(z,z['COM'],t),joint_moments=joint,joint_points=projected(z,z['joint_points'],t),foot_subtree=z['foot_subtree'],optical_valid=mask,evaluation_support=mask)
        conditioned={**base,'polygons':reference['polygons'],'optical_contact':reference['optical_contact']}
        predicted,diag=predict_arrays(conditioned,mass,height,KERNELS)
        common=mask.copy()
        for name,w in predicted.items():common&=np.isfinite(w).all((1,2))
        chains={'R_K_X_gold':residual_metrics(ref,gold,common,mass,height),'F_K_X_gold':residual_metrics(req,gold,common,mass,height)}
        components=[np.linalg.norm(ref[:,:3]-gold[:,:,:3].sum(1),axis=1)/bw,np.linalg.norm(req[:,:3]-gold[:,:,:3].sum(1),axis=1)/bw]
        for name,w in predicted.items():
            chains['F_K_X_pred_'+name]=residual_metrics(req,w,common,mass,height)
            payload['conditional_'+name]=w;checks['conditional_'+name]=audit(w,reference['polygons'],reference['optical_contact'],mask)
            components.append(np.linalg.norm(req[:,:3]-w[:,:,:3].sum(1),axis=1)/bw)
            force_error[name]=float(np.sqrt(np.mean(np.sum((w[common,:,:3]-gold[common,:,:3])**2,axis=2)))/bw) if common.any() else None
        payload.update(chain_support=common,chain_force_bw=np.column_stack(components),required_matched=req,reference_matched=ref,gold_matched=gold)
        poly,_,native_height=shoe_geometry(z['foot_origin'],z['foot_rotation'],local)
        poly=projected(z,poly,t);heights=projected(z,native_height,t)
        business={**base,'polygons':poly,'optical_contact':heights<=.02}
        for delta in DELTAS:
            shifted=transform(business,heights,delta);outputs,diagnostics=predict_arrays(shifted,mass,height,KERNELS)
            down=heights+delta<=.02;changes=np.r_[False,np.any(down[1:]!=down[:-1],axis=1)];event=np.zeros(len(t),bool)
            for i in np.flatnonzero(changes):event|=abs(t-t[i])<=.04
            tau=np.where(event,.42,np.where(down.any(1),.06,.5));penetration=(heights+delta).min(1)<-.025
            case='control' if delta==0 else ('up_' if delta>0 else 'down_')+str(round(abs(delta)*100))+'cm'
            for name,w in outputs.items():
                valid=mask&np.isfinite(w).all((1,2));residual=np.linalg.norm(shifted['required'][:,:3]-w[:,:,:3].sum(1),axis=1)/bw
                residual_bad=residual>tau;combined=residual_bad|penetration;prefix=name+'__'+case
                payload.update({prefix+'_prediction':w,prefix+'_residual_bw':residual,prefix+'_valid':valid,prefix+'_minimum_elevation_m':(heights+delta).min(1),prefix+'_combined_judge':combined})
                checks[prefix]=audit(w,shifted['polygons'],shifted['optical_contact'],mask)
                cases[name].append(dict(case=case,delta_m=delta,frames=int(valid.sum()),failed_frames=int(np.sum(mask&~valid)),residual_force_rms_bw=float(np.sqrt(np.mean(residual[valid]**2))) if valid.any() else None,residual_force_p95_bw=float(np.percentile(residual[valid],95)) if valid.any() else None,
                    geometry_positive_frames=int(np.sum(penetration&valid)),residual_only_positive_frames=int(np.sum(residual_bad&~penetration&valid)),both_positive_frames=int(np.sum(residual_bad&penetration&valid)),combined_positive_frames=int(np.sum(combined&valid)),prediction_diagnostics=diagnostics))
    else:
        for name in cases:
            cases[name]=[dict(case='control' if d==0 else ('up_' if d>0 else 'down_')+str(round(abs(d)*100))+'cm',delta_m=d,frames=0,failed_frames=0,residual_force_rms_bw=None,residual_force_p95_bw=None,geometry_positive_frames=0,residual_only_positive_frames=0,both_positive_frames=0,combined_positive_frames=0) for d in DELTAS]
    file=dest/'propagation.npz';np.savez_compressed(file,**payload)
    result=dict(actor_id=actor,label=label,window_id=window['window_id'],motion_id=window['motion_id'],family=window['family'],native_frames=len(z['time']),native_hz=float(1/np.median(np.diff(z['time']))),common_kinematic_frames=int(mask.sum()),source_eligible_frames=reference['original_eligible_frames'],arrays=asset(file),chains=chains,cases=cases,constraints=checks,predicted_foot_force_rmse_bw=force_error,output_filter_passes=0,
        unscored_reason=None if mask.any() else 'unmeasured_chair_support' if window['action']=='chair' else 'no_complete_common_support',elapsed_seconds=time.monotonic()-start,**FLAGS)
    ref=write(dest/'result.json',result);print(actor,window['window_id'],label,int(mask.sum()),round(result['elapsed_seconds'],2),flush=True);return ref

def main(actor):
    require_actor(actor);reg=read(DYNAMICS/'registration.json');panel=read(OUT/'panel.json');plan=read(OUT/'fit_execution_plan.json')
    attachment=next(a for a in read(DYNAMICS/'rigid_shoe_attachments.json')['actors'] if a['actor_id']==actor);local={k:np.array(v) for k,v in attachment['local_vertices_calcn'].items()}
    model=next(m for m in reg['models'] if m['actor_id']==actor);engine=NativeDemand(model['model']['path'],read(model['receipt'])['coordinate_names'])
    group=next(g for g in plan['groups'] if g['actor_id']==actor and g['arm']=='C');jobs=list(map(read,group['jobs']));outputs=[]
    for window in [w for w in panel['windows'] if w['actor_id']==actor]:
        whole=arrays(read(DYNAMICS/actor.replace('/','__')/'native'/window['motion_id']/'result.json')['arrays'])
        sel=(whole['time']>=window['bounds_s'][0]-1e-9)&(whole['time']<=window['bounds_s'][1]+1e-9)
        reference={k:whole[k][sel] for k in ('time','required','COM','joint_moments','joint_points','foot_origin','foot_rotation','polygons','optical_valid','optical_contact','eligible','gold_raw')};reference['foot_subtree']=whole['foot_subtree']
        parent=DYNAMICS/actor.replace('/','__')/'propagation'/window['window_id'];prepared=[];common=reference['eligible'].copy()
        for job in [j for j in jobs if j['window_id']==window['window_id']]:
            fit=read(Path(job['output'])/'result.json');dest=parent/job['method'];dest.mkdir(parents=True,exist_ok=True);receipt=dest/'native_receipt.json'
            if receipt.exists():z=arrays(read(receipt)['arrays'])
            else:
                tr=arrays(fit['trajectory'])
                if tr['coordinate_names'].tolist()!=engine.names:raise ValueError('native_coordinate_order')
                valid=np.isfinite(tr['q']).all(1)&tr['observed']&(tr['solver_status']>0)
                z,fail=native_trajectory(engine,tr['q'],tr['time'],valid,tr['source_break'])
                file=dest/'native_demand.npz';np.savez_compressed(file,**z)
                write(receipt,dict(source=fit['trajectory'],arrays=asset(file),model=model['model'],failures=fail,input_domain_warning_frames_retained=int(tr['outside_musculoskeletal_domain'].sum()),K_reruns=0,model_mutations=0))
            demand=projected(z,z['required'],reference['time'])
            pol=interpolate_segments(reference['time'],reference['polygons'],reference['optical_valid'],z['time'])
            valid=np.isfinite(pol).all((1,2,3))&np.isfinite(z['required']).all(1)
            coverage=resample(z['time'],np.ones((len(z['time']),1)),valid,z['source_break'],reference['time'])
            common&=np.isfinite(demand).all(1)&np.isfinite(coverage[:,0]);prepared.append((job,z,dest))
        reference['original_eligible_frames']=int(reference['eligible'].sum());reference['eligible']=common
        for job,z,dest in prepared:outputs.append(evaluate(actor,window,job['method'],z,reference,local,dest))
    write(DYNAMICS/actor.replace('/','__')/'propagation/index.json',dict(actor_id=actor,records=outputs,**FLAGS))

if __name__=='__main__':
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('--actor');p.add_argument('--attachments',action='store_true');a=p.parse_args()
    attachments() if a.attachments else main(a.actor)
