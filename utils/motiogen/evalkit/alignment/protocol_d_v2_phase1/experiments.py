"""Fresh paired X4.1 and X-Tip on the original Dev windows; no retuning."""
import time
import numpy as np
from . import HISTORY,read,asset,write_new
from .models import context
from .stress import arrays
from .forces import CONFIGS,save_arrays
from ..core.target_kinematics import TargetFK
from ..core.s8_core2a_native import NativeDemand
from ..core.s8_core2a_propagation import native_trajectory,shoe_geometry,resample,translate_inputs
from ..core.s8_core2a_math import lowpass,residual_metrics
from ..core.s8_core2a_v3_predict import predict_arrays,key
from ..core.s8_core2a_v2_inputs import audit
from ..core.s8_core1_math import describe
from x_tipping_v2_geometry import CASES,inject,segments,signed_distance,residuals
from x_tipping_run import demand_grid,native
from x_tipping_v2_run import matched_predict


def attachment(force_records,label,path):
    options=[]
    for r in force_records:
        d=read(r['branches'][label]['X4_1'])
        if d['action'] in ('static','idling') and r['branches'][label]['kinematics_available']:
            options.append((d['action']!='static',r['motion_id'],r,d))
    for _,motion,r,d in sorted(options,key=lambda x:x[:2]):
        z=arrays(d['arrays']);raw=arrays(read(r['branches'][label]['source_audit'])['arrays'])
        valid=raw['quiet']&z['optical_valid']&np.isfinite(z['foot_origin']).all((1,2))&np.isfinite(z['polygons']).all((1,2,3))
        if not valid.any():continue
        i=int(np.flatnonzero(valid)[0]);local={s:((z['polygons'][i,k//2]-z['foot_origin'][i,k])@z['foot_rotation'][i,k]) for k,s in ((0,'l'),(2,'r'))}
        write_new(path,dict(source_motion=motion,source_frame=i,time_s=float(z['time'][i]),
            local_vertices_calcn={k:v.tolist() for k,v in local.items()},source=d['arrays'],force_used=False,
            model_changes=0,policy='frozen first lexical static then idling optical quiet row; recomputed attachment on each model; no scale or floor shift'))
        return local
    raise ValueError('no_registered_rigid_optical_shoe_attachment')


def experiment_context(run,actor):
    if not actor.startswith('han/'):raise PermissionError('Han_experiment_only')
    reg,row,dest=context(run,actor);cal=read(asset(dest/'calibration_result.json'))
    models={'new':read(cal['mx']),'old':read(row['old_mx_receipt'])}
    domain=read(read(row['registration'])['model_contract'])
    force_records=list(map(read,read(asset(dest/'forces_result.json'))['records']))
    forces={r['motion_id']:r for r in force_records}
    native_rows={r['motion_id']:r for r in map(read,read(asset(dest/'native_result.json'))['records'])}
    stress=list(map(read,read(asset(dest/'stress_result.json'))['records']))
    panel=next(a for a in read(asset(run/'panel.json'))['actors'] if a['actor_id']==actor)
    meta=read(asset(dest/'independent_acceptance_metadata.json'))
    return row,dest,models,domain,force_records,forces,native_rows,stress,panel,meta


def sliced(z,bounds):
    keep=(z['time']>=bounds[0]-1e-8)&(z['time']<=bounds[1]+1e-8)
    out={k:z[k][keep] for k in ('time','q','observed','source_break','target_transforms','solver_status')}
    if len(out['time']):out['source_break']=out['source_break'].copy();out['source_break'][0]=True
    return out


def xtip_actor(run,actor):
    from .closure import ensure_qualified_closure
    ensure_qualified_closure(run,actor)
    row,dest,models,domain,force_records,forces,native_rows,stress,panel,meta=experiment_context(run,actor)
    prior_ref=asset(HISTORY/'20261201_x_tipping_v2_rigid_dev/registration.json');prior=read(prior_ref)
    routes=[r for r in prior['routes'] if r['actor_id']==actor]
    if len(routes)!=27:raise ValueError('original_XTip_27_routes_per_actor_required')
    root=dest/'X_Tip';root.mkdir(exist_ok=False);receipts=[]
    for variant,model in models.items():
        vd=root/variant;vd.mkdir();local=attachment(force_records,variant,vd/'shoe_attachment.json')
        fk=TargetFK(model['model'],domain);engine=NativeDemand(model['model']['path'],fk.names)
        fi=[engine.bi[n] for n in ('calcn_l','toes_l','calcn_r','toes_r')]
        for ri,r in enumerate(routes):
            md=vd/f'route_{ri:03d}';md.mkdir();label=r['label'];started=time.monotonic()
            if label=='R_K':ref=native_rows[r['motion_id']][variant+'_K']['arrays']
            else:ref=next(s['trajectory'] for s in stress if s['arm']=='C_'+variant and s['method']==label and s['window_id']==r['window_id'])
            s=sliced(arrays(ref),r['bounds_s']);q,t=s['q'],s['time'];valid=s['observed']&np.isfinite(q).all(1);br=s['source_break']
            base=None;cases=[]
            for name,kind,amplitude in CASES:
                cd=md/name;cd.mkdir();diag={}
                try:
                    qnew,diag,geo=inject(fk,q,t,valid,br,local,kind,amplitude,alignment='exact_global_min')
                    if diag['XML_excess']>1e-10 or not diag['target_reached'] or diag['internal_change_max']!=0:
                        raise ValueError('rigid_injection_gate')
                    factor=amplitude if kind=='compression' else 1.;tn=t[0]+(t-t[0])/factor
                    z,edge,failures,identity=native(engine,qnew,tn,valid,br)
                    pol,active,_=shoe_geometry(z['origin'][:,fi],z['rotation'][:,fi],local)
                    if base is None:base=dict(pol=pol.copy(),origin=z['origin'].copy(),rotation=z['rotation'].copy())
                    analyticR,analyticP=fk.forward(qnew[:,[fk.index[n] for n in fk.free]])
                    # forward() also returns its world-frame seed, "ground";
                    # that frame is not an OpenSim BodySet member.
                    fkerror=max(float(np.nanmax(abs(analyticP[b]-z['origin'][:,engine.bi[b]]))) for b in fk.bodies)
                    fkrotation=max(float(np.nanmax(abs(analyticR[b]-z['rotation'][:,engine.bi[b]]))) for b in fk.bodies)
                    if max(fkerror,fkrotation)>1e-10:raise ValueError('native_FK_precision_gate')
                    pi=engine.bi['pelvis']
                    rigiderror=max(float(np.nanmax(abs(z['origin'][:,engine.bi[b]]-(z['origin'][:,pi]+
                        np.einsum('nij,nj->ni',geo['delta'],base['origin'][:,engine.bi[b]]-base['origin'][:,pi]))))) for b in engine.body_names)
                    grid=tn[0]+np.arange(int(np.floor((tn[-1]-tn[0])/.004+1e-8))+1)*.004
                    nv=valid&np.isfinite(z['required']).all(1)&np.isfinite(z['joint_moments']).all((1,2))
                    g={k:(demand_grid if k in ('required','joint_moments') else resample)(tn,z[k],nv,br,grid) for k in ('required','joint_moments','joint_points','COM')}
                    polygons=resample(tn,pol,nv,br,grid);g['polygons']=polygons
                    g['optical_contact']=polygons[:,:,:,1].min(2)<=.02;g['optical_valid']=np.isfinite(polygons).all((1,2,3))
                    support=g['optical_valid']&np.isfinite(g['required']).all(1)&np.isfinite(g['joint_moments']).all((1,2));sid=np.full(len(grid),-1,int)
                    for j,(a,b) in enumerate(segments(nv,br)):sid[(grid>=tn[a]-1e-10)&(grid<=tn[b-1]+1e-10)]=j
                    support&=sid>=0;raw=g['required'].copy();g.update(time=grid,foot_subtree=engine.foot_subtree,evaluation_support=support)
                    predictions,filter_edge,diagnostics=matched_predict(g,sid,actor)
                    outside=np.full(len(grid),np.nan)
                    for i in np.flatnonzero(support&g['optical_contact'].any(1)):
                        pts=polygons[i,g['optical_contact'][i]][:,:,[0,2]].reshape(-1,2);outside[i]=signed_distance(pts,g['COM'][i,[0,2]])
                    minimum=pol[:,:,:,1].min((1,2));indices=np.argmin(pol[:,:,:,1].reshape(len(pol),-1),axis=1)
                    current=pol.reshape(len(pol),-1,3)[np.arange(len(pol)),indices]
                    original=base['pol'].reshape(len(pol),-1,3)[np.arange(len(pol)),indices]
                    slip=np.linalg.norm((current-original)[:,[0,2]],axis=1)
                    geometry=np.maximum.reduce((np.maximum(0.,minimum-.02),np.maximum(0.,-.025-minimum),slip))
                    output=dict(time=grid,phase_time=t[0]+(grid-t[0])*factor,eligible=support,COM=g['COM'],polygons=polygons,active=g['optical_contact'],
                        required_lp10=g['required'],required_raw=raw,outside=outside,geometry=resample(tn,geometry,nv,br,grid),
                        minimum=resample(tn,pol[:,:,:,1].min(2),nv,br,grid),slip=resample(tn,slip,nv,br,grid),
                        ground_shift=resample(tn,geo['shift'],nv,br,grid),filter_edge=filter_edge,native_derivative_edge=edge,segment_id=sid)
                    metrics={};constraints={}
                    for kernel,config in zip(('J','L'),CONFIGS):
                        w=predictions[key(*config)];output[kernel+'_wrench']=w
                        scores=residuals(g['required'],w,g['COM'],meta['mass_kg'],meta['height_m'])
                        output.update({kernel+'_'+k:v for k,v in scores.items()})
                        metrics[kernel]={k:describe(v[support]) for k,v in scores.items()}
                        constraints[kernel]=audit(w,polygons,g['optical_contact'],support)
                    result=dict(status='COMPUTED',arrays=save_arrays(cd/'arrays.npz',**output),metrics=metrics,constraints=constraints,
                        native_failures=failures,native_balance_identity_max=identity,native_fk_max_m=fkerror,native_fk_rotation_matrix_max=fkrotation,
                        native_all22_rigid_error_m=rigiderror,
                        minimum_sole_match_max_m=float(np.nanmax(abs(minimum-base['pol'][:,:,:,1].min((1,2))))),
                        native_derivative_edge_frames=int(edge.sum()),filter_edge_frames=int(filter_edge.sum()),
                        solver=diagnostics,native_frames=len(t),
                        grid_frames=len(grid),eligible_frames=int(support.sum()),unavailable_frames=int((~support).sum()),
                        COM_outside_frames=int(np.sum(support&(outside>0))),hover_frames=int(np.sum(minimum>.02)),penetration_frames=int(np.sum(minimum<-.025)))
                except Exception as exc:
                    result=dict(status='FAIL_RETAINED',error=type(exc).__name__+': '+str(exc),native_frames=len(t),eligible_frames=0,
                        error_kind='injection_domain_or_target' if str(exc)=='rigid_injection_gate' else 'engineering_or_unresolved')
                cases.append(write_new(cd/'result.json',dict(actor_id=actor,variant=variant,window_id=r['window_id'],label=label,family=r['family'],
                    case=name,kind=kind,amplitude=amplitude,geometry=diag,**result)))
            receipts.append(write_new(md/'result.json',dict(actor_id=actor,variant=variant,route={k:r[k] for k in ('window_id','motion_id','label','family','bounds_s')},
                new_trajectory=ref,cases=cases,force_eligibility_used=False,source_registration=prior_ref)))
            print(actor,'X_TIP',variant,ri+1,'/',len(routes),'s',round(time.monotonic()-started),flush=True)
    write_new(dest/'xtip_result.json',dict(actor_id=actor,records=receipts,variants=2,routes_per_variant=27,cases_per_route=9,
        complete=len(receipts)==54,qualification_promoted=False))


def project_values(z,value,target):
    valid=np.isfinite(value).reshape(len(value),-1).all(1)
    return resample(z['time'],value,valid,z.get('source_break',np.zeros(len(value),bool)),target)


def propagation_actor(run,actor):
    from .closure import ensure_qualified_closure
    ensure_qualified_closure(run,actor)
    row,dest,models,domain,force_records,forces,native_rows,stress,panel,meta=experiment_context(run,actor)
    root=dest/'X4_1_propagation';root.mkdir(exist_ok=False);results=[]
    mass,height=meta['mass_kg'],meta['height_m'];bw=mass*9.80665
    for variant,model in models.items():
        vd=root/variant;vd.mkdir();local=attachment(force_records,variant,vd/'shoe_attachment.json')
        fk=TargetFK(model['model'],domain);engine=NativeDemand(model['model']['path'],fk.names)
        for wi,window in enumerate(panel['windows']):
            wd=vd/f'window_{wi:02d}';wd.mkdir();fr=read(forces[window['motion_id']]['branches'][variant]['X4_1'])
            whole=arrays(fr['arrays']);sel=(whole['time']>=window['bounds_s'][0]-1e-9)&(whole['time']<=window['bounds_s'][1]+1e-9)
            reference={k:(v if k=='foot_subtree' else v[sel]) for k,v in whole.items() if k in ('time','required','COM','joint_moments','joint_points','foot_origin','foot_rotation','polygons','optical_valid','optical_contact','eligible','gold_raw','foot_subtree','source_break')}
            t=reference['time'];common=reference['eligible'].copy();routes=[]
            for k in [s for s in stress if s['arm']=='C_'+variant and s['window_id']==window['window_id']]:
                kd=wd/k['method'];kd.mkdir();a=arrays(k['trajectory'])
                valid=np.isfinite(a['q']).all(1)&a['observed']&(a['solver_status']>0)
                z,fail=native_trajectory(engine,a['q'],a['time'],valid,a['source_break'])
                native_ref=save_arrays(kd/'native_demand.npz',**z)
                req=project_values(z,z['required'],t)
                poly=resample(t,reference['polygons'],reference['optical_valid'],reference['source_break'],z['time'])
                optical_native=np.isfinite(poly).all((1,2,3))&np.isfinite(z['required']).all(1)
                coverage=resample(z['time'],np.ones((len(z['time']),1)),optical_native,z['source_break'],t)
                common&=np.isfinite(req).all(1)&np.isfinite(coverage[:,0])
                routes.append((k['method'],z,kd,native_ref,fail))
            rd=wd/'R_K';rd.mkdir();routes.insert(0,('R_K',reference,rd,fr['arrays'],[]))
            for label,z,md,native_ref,failures in routes:
                req=lowpass(project_values(z,z['required'],t),common,10.)[0]
                jm=lowpass(project_values(z,z['joint_moments'],t),common,10.)[0]
                com=project_values(z,z['COM'],t);jp=project_values(z,z['joint_points'],t)
                gold=lowpass(reference['gold_raw'],common,10.)[0];rk=lowpass(reference['required'],common,10.)[0]
                base=dict(time=t,required=req,COM=com,joint_moments=jm,joint_points=jp,foot_subtree=engine.foot_subtree,optical_valid=common,evaluation_support=common)
                conditioned=dict(base,polygons=reference['polygons'],optical_contact=reference['optical_contact'])
                predictions,diag=predict_arrays(conditioned,mass,height,CONFIGS)
                out=dict(time=t,common_kinematic_support=common,source_eligible=reference['eligible'],required_lp10=req,reference_lp10=rk,gold_lp10=gold)
                chains={};constraints={}
                for kernel,config in zip(('J','L'),CONFIGS):
                    pred=predictions[key(*config)];valid=common&np.isfinite(pred).all((1,2));out[kernel+'_conditional_prediction']=pred
                    chains[kernel]=dict(R_K_X_gold=residual_metrics(rk,gold,valid,mass,height),F_K_X_gold=residual_metrics(req,gold,valid,mass,height),
                        F_K_X_pred=residual_metrics(req,pred,valid,mass,height))
                    constraints[kernel+'_conditional']=audit(pred,reference['polygons'],reference['optical_contact'],common)
                native_poly,_,heights=shoe_geometry(z['foot_origin'],z['foot_rotation'],local)
                poly=project_values(z,native_poly,t);height_grid=project_values(z,heights,t)
                business=dict(base,polygons=poly,optical_contact=height_grid<=.02);cases=[]
                for delta in (0.,.02,.03,.05,-.02,-.03,-.05):
                    shifted=translate_inputs(business,delta);predicted,pdiag=predict_arrays(shifted,mass,height,CONFIGS)
                    down=height_grid+delta<=.02;changes=np.r_[False,np.any(down[1:]!=down[:-1],axis=1)];event=np.zeros(len(t),bool)
                    for i in np.flatnonzero(changes):event|=abs(t-t[i])<=.04
                    tau=np.where(event,.42,np.where(down.any(1),.06,.5));penetration=(height_grid+delta).min(1)<-.025
                    name='control' if delta==0 else ('up_' if delta>0 else 'down_')+str(round(abs(delta)*100))+'cm'
                    item=dict(case=name,delta_m=delta,kernels={},prediction_diagnostics=pdiag)
                    for kernel,config in zip(('J','L'),CONFIGS):
                        w=predicted[key(*config)];valid=common&np.isfinite(w).all((1,2))
                        residual=np.linalg.norm(shifted['required'][:,:3]-w[:,:,:3].sum(1),axis=1)/bw;judge=(residual>tau)|penetration
                        out[name+'_'+kernel+'_residual_bw']=residual;out[name+'_'+kernel+'_valid']=valid;out[name+'_'+kernel+'_combined_judge']=judge
                        item['kernels'][kernel]=dict(frames=int(valid.sum()),failed_frames=int(np.sum(common&~valid)),force=describe(residual[valid]),
                            geometry_positive_frames=int(np.sum(penetration&valid)),combined_positive_frames=int(np.sum(judge&valid)))
                        constraints[name+'_'+kernel]=audit(w,shifted['polygons'],shifted['optical_contact'],common)
                    cases.append(item)
                result=write_new(md/'result.json',dict(actor_id=actor,variant=variant,window_id=window['window_id'],motion_id=window['motion_id'],family=window.get('family'),label=label,
                    native_demand=native_ref,native_failure_records=failures,native_frames=len(z['time']),source_eligible_frames=int(reference['eligible'].sum()),
                    common_kinematic_frames=int(common.sum()),original_reference_frames=len(t),arrays=save_arrays(md/'propagation.npz',**out),
                    chains=chains,cases=cases,constraints=constraints,prediction_diagnostics=diag,output_filter_passes=0,
                    unscored_reason=None if common.any() else ('nonflat_or_unmeasured_support' if fr['nonflat'] else 'no_common_observable_support')))
                results.append(result)
            print(actor,'X4_1_PROPAGATION',variant,wi+1,'/',len(panel['windows']),int(common.sum()),flush=True)
    write_new(dest/'propagation_result.json',dict(actor_id=actor,records=results,variants=2,windows_per_variant=4,routes_per_window=9,
        signed_defect_cases=7,kernels=['J','L'],complete=len(results)==72,qualification_promoted=False))
