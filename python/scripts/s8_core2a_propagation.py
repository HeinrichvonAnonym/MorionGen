"""Three fixed-model chains and six signed whole-window vertical defects."""
import argparse,time
import numpy as np
from motiogen.evalkit.alignment.s8_core2a_access import *
from motiogen.evalkit.alignment.core.s8_core2a_native import NativeDemand
from motiogen.evalkit.alignment.core.s8_core2a_propagation import native_trajectory,shoe_geometry,translate_inputs,resample
from motiogen.evalkit.alignment.core.s8_core2a_math import lowpass,interpolate_segments,residual_metrics
from s8_core2a_predict import predict_arrays,key

DELTAS=(0.,.02,.03,.05,-.02,-.03,-.05)


def inference_inputs(z,polygons,active):
    valid=np.isfinite(z['required']).all(1)&np.isfinite(polygons).all((1,2,3))
    return {k:z[k] for k in ('time','required','COM','joint_moments','joint_points','foot_subtree')}|dict(
        polygons=polygons,optical_contact=active,optical_valid=valid,evaluation_support=valid)


def projected(z,w,breaks,target):
    valid=np.isfinite(w).reshape(len(w),-1).all(1)
    return resample(z['time'],w,valid,breaks,target)


def evaluate(label,actor,window,z,reference,local,family,weight,dest,conditional=True):
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'result.json').exists():return read(dest/'result.json')
    start=time.monotonic();mass,height=ANTHRO[actor];bw=mass*9.80665
    t=reference['time'];source_valid=reference['eligible'];breaks=z.get('source_break',np.zeros(len(z['time']),bool))
    req=projected(z,z['required'],breaks,t);base_valid=source_valid&np.isfinite(req).all(1)
    arrays=dict(time=t,source_eligible=source_valid,common_kinematic_support=base_valid,required_native=z['required'],native_time=z['time'],
        required_common_grid=req,reference_required=reference['required'],gold_raw=reference['gold_raw'])
    chains={};force_error={};condition_diag=None
    if conditional:
        pol=interpolate_segments(t,reference['polygons'],reference['optical_valid'],z['time'])
        active=pol[:,:,:,1].min(2)<=.02
        inputs=inference_inputs(z,pol,active)
        out,condition_diag=predict_arrays(inputs,mass,height,[(family,weight)])
        pred=projected(z,out[key(family,weight)],breaks,t)
        common=base_valid&np.isfinite(pred).all((1,2))
        for band,cutoff in [('raw',None),('lp10',10.)]:
            r,_=lowpass(reference['required'],common,cutoff);f,_=lowpass(req,common,cutoff)
            g,_=lowpass(reference['gold_raw'],common,cutoff);p,_=lowpass(pred,common,cutoff)
            chains[band]={'R_K_X_gold':residual_metrics(r,g,common,mass,height),
                'F_K_X_gold':residual_metrics(f,g,common,mass,height),'F_K_X_pred':residual_metrics(f,p,common,mass,height)}
            force_error[band]=float(np.sqrt(np.mean(np.sum((p[common,:,:3]-g[common,:,:3])**2,axis=2)))/bw) if common.any() else None
            arrays['conditional_prediction_'+band]=p
        arrays['three_chain_support']=common
    poly,active,clearance=shoe_geometry(z['foot_origin'],z['foot_rotation'],local)
    inputs=inference_inputs(z,poly,active);cases=[];case_failed=0
    for delta in DELTAS:
        case=translate_inputs(inputs,delta);predicted,diag=predict_arrays(case,mass,height,[(family,weight)])
        p=projected(z,predicted[key(family,weight)],breaks,t)
        demanded=projected(z,case['required'],breaks,t)
        valid=base_valid&np.isfinite(p).all((1,2))&np.isfinite(demanded).all(1)
        f,_=lowpass(demanded,valid,10);w,_=lowpass(p,valid,10)
        residual=np.linalg.norm(f[:,:3]-w[:,:,:3].sum(1),axis=1)/bw
        heights=projected(z,case['polygons'][:,:,:,1].min(2),breaks,t)
        down=heights<=.02;changes=np.r_[False,np.any(down[1:]!=down[:-1],axis=1)]
        event=np.zeros(len(t),bool)
        for i in np.flatnonzero(changes):event|=abs(t-t[i])<=.04
        tau=np.where(event,.42,np.where(down.any(1),.06,.5))
        penetration=heights.min(1)<-.025;combined=(residual>tau)|penetration
        name='control' if delta==0 else ('up_' if delta>0 else 'down_')+str(round(abs(delta)*100))+'cm'
        arrays[name+'_residual_bw']=residual;arrays[name+'_valid']=valid
        arrays[name+'_prediction']=w;arrays[name+'_minimum_elevation_m']=heights.min(1)
        arrays[name+'_combined_judge']=combined
        failed=int(np.sum(base_valid&~valid));case_failed+=failed
        cases.append(dict(case=name,delta_m=delta,frames=int(valid.sum()),failed_frames=failed,
            residual_force_rms_bw=float(np.sqrt(np.mean(residual[valid]**2))) if valid.any() else None,
            residual_force_p95_bw=float(np.percentile(residual[valid],95)) if valid.any() else None,
            geometry_positive_frames=int(np.sum(penetration&valid)),combined_positive_frames=int(np.sum(combined&valid)),
            prediction_diagnostics=diag))
    file=dest/'propagation.npz';np.savez_compressed(file,**arrays)
    result=dict(label=label,actor_id=actor,window_id=window['window_id'],motion_id=window['motion_id'],
        family=window['family'],native_frames=len(z['time']),native_hz=float(1/np.median(np.diff(z['time']))),
        native_nyquist_hz=float(.5/np.median(np.diff(z['time']))),common_grid_hz=250,
        source_eligible_frames=int(reference.get('original_eligible_frames',source_valid.sum())),common_kinematic_frames=int(base_valid.sum()),
        three_chain_frames=int(arrays['three_chain_support'].sum()) if conditional else None,
        chains=chains,predicted_foot_force_rmse_bw=force_error,cases=cases,
        candidate=dict(family=family,weight=weight),conditional_contact='independent source optical geometry, no measured force values',
        defect_contact='fixed per-actor optical shoe attachment transported by evaluated model; height-only rule, floor unchanged; no per-frame R_K oracle',
        deficit_frames_all_cases=case_failed,arrays=asset(file),elapsed_seconds=time.monotonic()-start,
        clock_limitation='Native dynamics computed before interpolation; resampling cannot restore information above native Nyquist; 10Hz on common grid is not new high-frequency evidence.',**FLAGS)
    write(dest/'result.json',result);print(label,window['window_id'],result['common_kinematic_frames'],round(result['elapsed_seconds'],2),flush=True)
    return result


def main(actor):
    sid=require_actor(actor);install_guard();reg=read(OUT/'registration.json');cv=read(OUT/'cross_validation.json')
    family,weight=cv['recommended_family'],cv['final_development_weight']
    attachment=next(a for a in read(OUT/'rigid_shoe_attachments.json')['actors'] if a['actor_id']==actor)
    local={k:np.array(v) for k,v in attachment['local_vertices_calcn'].items()}
    model=next(m for m in reg['models'] if m['actor_id']==actor);details=read(model['receipt']);engine=NativeDemand(model['model']['path'],details['coordinate_names'])
    windows=[w for w in read(reg['propagation_panel'])['windows'] if w['actor_id']==actor];outputs=[]
    for window in windows:
        source=read(OUT/('han__'+sid)/'native'/window['motion_id']/'result.json')
        with np.load(source['arrays']['path'],allow_pickle=False) as a:
            sel=(a['time']>=window['bounds_s'][0]-1e-9)&(a['time']<=window['bounds_s'][1]+1e-9)
            reference={k:a[k][sel] for k in ('time','required','COM','joint_moments','joint_points','foot_origin','foot_rotation','polygons','optical_valid','optical_contact','eligible','gold_raw')}
            reference['foot_subtree']=a['foot_subtree']
        dest=OUT/('han__'+sid)/'propagation'/window['window_id']
        prepared=[];common=reference['eligible'].copy()
        for job in [j for j in reg['jobs'] if j['actor_id']==actor and j['window_id']==window['window_id']]:
            path=dest/job['method'];path.mkdir(parents=True,exist_ok=True)
            demand=path/'native_demand.npz';receipt=path/'native_receipt.json'
            if receipt.exists():
                r=read(receipt);verify(r['arrays'])
                with np.load(demand,allow_pickle=False) as a:z={k:a[k] for k in a.files}
            else:
                verify(job['trajectory'])
                with np.load(job['trajectory']['path'],allow_pickle=False) as a:
                    assert a['coordinate_names'].tolist()==engine.names
                    q=a['q'];t=a['time'];valid=np.isfinite(q).all(1)&a['observed']&(a['solver_status']>0)
                    # This is an INPUT knee-geometry warning, not a failed or
                    # illegal F_K output. Retain it without silently dropping q.
                    input_domain_warnings=int(a['outside_musculoskeletal_domain'].sum())
                    z,fail=native_trajectory(engine,q,t,valid,a['source_break'])
                np.savez_compressed(demand,**z)
                write(receipt,dict(source=job['trajectory'],arrays=asset(demand),model=model['model'],failures=fail,
                    input_domain_warning_frames_retained=input_domain_warnings,model_mutations=0,K_reruns=0))
            required_on_grid=projected(z,z['required'],z['source_break'],reference['time'])
            pol=interpolate_segments(reference['time'],reference['polygons'],reference['optical_valid'],z['time'])
            optical_native=np.isfinite(pol).all((1,2,3))&np.isfinite(z['required']).all(1)
            coverage=resample(z['time'],np.ones((len(z['time']),1)),optical_native,z['source_break'],reference['time'])
            common &= np.isfinite(required_on_grid).all(1)&np.isfinite(coverage[:,0])
            prepared.append((job,z,path))
        reference['original_eligible_frames']=int(reference['eligible'].sum());reference['eligible']=common
        evaluate('R_K',actor,window,reference,reference,local,family,weight,dest/'R_K',conditional=False)
        outputs.append(asset(dest/'R_K/result.json'))
        for job,z,path in prepared:
            evaluate(job['method'],actor,window,z,reference,local,family,weight,path)
            outputs.append(asset(path/'result.json'))
    write(OUT/('han__'+sid)/'propagation/index.json',dict(actor_id=actor,records=outputs,**FLAGS))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--actor',required=True);a=p.parse_args();main(a.actor)
