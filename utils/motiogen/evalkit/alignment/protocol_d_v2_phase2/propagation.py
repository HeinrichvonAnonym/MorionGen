"""Identical propagation body; only the local closure import and receipt counts differ."""
from ..protocol_d_v2_phase1.experiments import *
from ..protocol_d_v2_phase1.experiments import experiment_context as original_context
from .models import context
from .access import clone
from . import write_new as original_write

experiment_context=clone(original_context,context=context)

def write_new(path,value):
    if path.name=='propagation_result.json':
        panel=read(asset(path.parent.parent/'panel.json'))
        group=next(a for a in panel['actors'] if a['actor_id']==value['actor_id'])
        expected=2*(len(group['windows'])+len(group['routes']))
        value=dict(value,windows_per_variant=len(group['windows']),planned_windows_per_variant=4,
            planned_routes=72,executable_routes=expected,complete=len(value['records'])==expected,
            original_missing_windows_preserved=4-len(group['windows']))
    return original_write(path,value)

def propagation_actor(run,actor):
    from .forces import ensure_qualified_closure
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
