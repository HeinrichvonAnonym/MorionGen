"""Cached native demands only; match on the frozen common grid before QP."""
import argparse,time
import numpy as np
from motiogen.evalkit.alignment.s8_core2a_v3_access import *
from motiogen.evalkit.alignment.core.s8_core2a_propagation import shoe_geometry,resample
from motiogen.evalkit.alignment.core.s8_core2a_math import lowpass,residual_metrics
from motiogen.evalkit.alignment.core.s8_core2a_v3_predict import predict_arrays,key
from motiogen.evalkit.alignment.core.s8_core2a_v2_inputs import audit
from s8_core2a_v3_predict import load_array

DELTAS=(0.,.02,.03,.05,-.02,-.03,-.05)


def transform(inputs,heights,delta):
    """One label-blind rigid vertical translation; no acceleration injection."""
    shift=np.array([0.,delta,0.]);r=dict(inputs);r['required']=inputs['required'].copy()
    r['required'][:,3:]+=np.cross(shift,inputs['required'][:,:3])
    for name in ('COM','joint_points','polygons'):r[name]=inputs[name]+shift
    r['optical_contact']=heights+delta<=.02
    return r


def projected(z,values,target):
    valid=np.isfinite(values).reshape(len(values),-1).all(1)
    return resample(z['time'],values,valid,z.get('source_break',np.zeros(len(values),bool)),target)


def evaluate(route,reg,local,family,weight):
    actor=route['actor_id'];sid=require_actor(actor);label=route['label']
    dest=OUT/('han__'+sid)/'propagation'/route['window_id']/label;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'result.json').exists():return asset(dest/'result.json')
    start=time.monotonic();prior=read(route['prior_receipt']);a=load_array(actor,route['prior_arrays'])
    t=a['time'];mask=a['common_kinematic_support'];mass,height=ANTHRO[actor];bw=mass*9.80665
    arrays=dict(time=t,support=mask);cases=[];chains={};constraints={}
    if mask.any():
        if label=='R_K':
            source=next(r for r in reg['records'] if r['motion_id']==route['motion_id'] and r['actor_id']==actor)
            assert source['native_scored_frames']>0
            whole=load_array(actor,source['native_arrays']);ix=np.searchsorted(whole['time'],t)
            np.testing.assert_array_equal(whole['time'][ix],t)
            z={k:whole[k][ix] for k in ('time','required','COM','joint_moments','joint_points','foot_origin','foot_rotation')};z['foot_subtree']=whole['foot_subtree']
        else:
            z=load_array(actor,route['native_arrays'])
            np.testing.assert_array_equal(mask,a['three_chain_support'])
        demand=a['required_common_grid'];matched=lowpass(demand,mask,10)[0]
        joint=lowpass(projected(z,z['joint_moments'],t),mask,10)[0]
        reference=lowpass(a['reference_required'],mask,10)[0];gold=lowpass(a['gold_raw'],mask,10)[0]
        com=projected(z,z['COM'],t);points=projected(z,z['joint_points'],t)
        arrays.update(required_matched=matched,reference_matched=reference,gold_matched=gold)
        base=dict(time=t,required=matched,COM=com,joint_moments=joint,joint_points=points,foot_subtree=z['foot_subtree'],
                  optical_valid=mask,evaluation_support=mask)
        if label!='R_K':
            source=next(r for r in reg['records'] if r['motion_id']==route['motion_id'] and r['actor_id']==actor)
            reference_geometry=load_array(actor,source['native_arrays']);ix=np.searchsorted(reference_geometry['time'],t)
            np.testing.assert_array_equal(reference_geometry['time'][ix],t)
            poly=reference_geometry['polygons'][ix];active=reference_geometry['optical_contact'][ix]
            conditioned={**base,'polygons':poly,'optical_contact':active}
            output,diag=predict_arrays(conditioned,mass,height,[(family,weight)]);pred=output[key(family,weight)]
            valid=mask&np.isfinite(pred).all((1,2));arrays.update(conditional_prediction=pred,chain_support=valid)
            constraints['conditional']=audit(pred,poly,active,mask)
            chains={'R_K_X_gold':residual_metrics(reference,gold,valid,mass,height),
                    'F_K_X_gold':residual_metrics(matched,gold,valid,mass,height),
                    'F_K_X_pred':residual_metrics(matched,pred,valid,mass,height)}
            arrays['chain_force_bw']=np.column_stack([np.linalg.norm((req[:,:3]-ext[:,:,:3].sum(1)),axis=1)/bw
                for req,ext in ((reference,gold),(matched,gold),(matched,pred))])
            for name in ('R_K_X_gold','F_K_X_gold'):
                assert chains[name]['frames']==prior['chains']['lp10'][name]['frames']
                assert abs(chains[name]['force']['rms']-prior['chains']['lp10'][name]['force']['rms'])<1e-12
            force_error=float(np.sqrt(np.mean(np.sum((pred[valid,:,:3]-gold[valid,:,:3])**2,axis=2)))/bw) if valid.any() else None
        native_poly,_,native_height=shoe_geometry(z['foot_origin'],z['foot_rotation'],local)
        poly=projected(z,native_poly,t);heights=projected(z,native_height,t)
        business={**base,'polygons':poly,'optical_contact':heights<=.02}
        for delta in DELTAS:
            shifted=transform(business,heights,delta);out,diag=predict_arrays(shifted,mass,height,[(family,weight)]);w=out[key(family,weight)]
            valid=mask&np.isfinite(w).all((1,2));residual=np.linalg.norm(shifted['required'][:,:3]-w[:,:,:3].sum(1),axis=1)/bw
            down=heights+delta<=.02;changes=np.r_[False,np.any(down[1:]!=down[:-1],axis=1)];event=np.zeros(len(t),bool)
            for i in np.flatnonzero(changes):event|=abs(t-t[i])<=.04
            tau=np.where(event,.42,np.where(down.any(1),.06,.5));penetration=(heights+delta).min(1)<-.025
            combined=(residual>tau)|penetration
            name='control' if delta==0 else ('up_' if delta>0 else 'down_')+str(round(abs(delta)*100))+'cm'
            arrays[name+'_prediction']=w;arrays[name+'_residual_bw']=residual;arrays[name+'_valid']=valid
            arrays[name+'_minimum_elevation_m']=(heights+delta).min(1);arrays[name+'_combined_judge']=combined
            # The existing physical-height judge is preserved exactly.
            np.testing.assert_allclose(arrays[name+'_minimum_elevation_m'],a[name+'_minimum_elevation_m'],atol=1e-12,rtol=0,equal_nan=True)
            constraints[name]=audit(w,shifted['polygons'],shifted['optical_contact'],mask)
            cases.append(dict(case=name,delta_m=delta,frames=int(valid.sum()),failed_frames=int(np.sum(mask&~valid)),
                residual_force_rms_bw=float(np.sqrt(np.mean(residual[valid]**2))) if valid.any() else None,
                residual_force_p95_bw=float(np.percentile(residual[valid],95)) if valid.any() else None,
                geometry_positive_frames=int(np.sum(penetration&valid)),combined_positive_frames=int(np.sum(combined&valid)),
                prediction_diagnostics=diag))
    else:
        cases=[{**c,'prediction_diagnostics':{'not_run':'unmeasured_chair_support'},'frames':0,'failed_frames':0,
                'residual_force_rms_bw':None,'residual_force_p95_bw':None,'geometry_positive_frames':0,'combined_positive_frames':0} for c in prior['cases']]
    path=dest/'propagation.npz';np.savez_compressed(path,**arrays)
    result=dict(**{k:route[k] for k in ('actor_id','label','window_id','motion_id','family','native_hz','source_eligible_frames','common_kinematic_frames')},
        arrays=asset(path),source=route['prior_receipt'],chains=chains,cases=cases,constraints=constraints,
        predicted_foot_force_rmse_bw=force_error if mask.any() and label!='R_K' else None,
        retained_windows=16,output_filter_passes=0,source_ID_calls=0,K2_calls=0,
        unscored_reason=None if mask.any() else 'unmeasured_chair_support',elapsed_seconds=time.monotonic()-start,**FLAGS)
    ref=write(dest/'result.json',result);print(label,route['window_id'],int(mask.sum()),round(result['elapsed_seconds'],2),flush=True)
    return ref


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--actor',required=True);a=p.parse_args();require_actor(a.actor);install_guard()
    reg=read(OUT/'registration.json');cv=read(OUT/'cross_validation.json')
    assert cv['recommended_family'] is not None, 'no_finite_official_winner_downstream_not_authorized'
    attachment=next(r for r in read(V1/'rigid_shoe_attachments.json')['actors'] if r['actor_id']==a.actor)
    local={k:np.array(v) for k,v in attachment['local_vertices_calcn'].items()}
    refs=[evaluate(r,reg,local,cv['recommended_family'],cv['final_development_weight']) for r in reg['routes'] if r['actor_id']==a.actor]
    write(OUT/a.actor.replace('/','__')/'propagation/index.json',dict(records=refs))
