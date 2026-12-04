"""Frozen rigid X-Tip numerical loop with separately authorized regression metadata."""
from ..protocol_d_v2_phase1.experiments import *
from ..protocol_d_v2_phase1.experiments import experiment_context as original_context
from x_tipping_v2_run import matched_predict as original_matched
from .models import context
from .access import clone
from . import write_new as original_write,LABEL

experiment_context=clone(original_context,context=context)

def write_new(path,value):
    if path.name=='xtip_result.json':
        reg=read(asset(path.parent.parent/'xtip_registration.json'));actor=value['actor_id']
        n=reg['available_routes_per_actor'][actor];planned=reg['planned_routes_per_actor'][actor]
        value=dict(value,routes_per_variant=n,planned_routes_per_variant=planned,
            missing_original_routes_per_variant=planned-n,complete=len(value['records'])==2*n,label=LABEL)
    return original_write(path,value)

def xtip_actor(run,actor):
    import fcntl
    from .xtip_statistics import scoring_registration
    with (run/'execution'/'xtip_scoring.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (run/'xtip_frozen_scoring_registration.json').exists():scoring_registration(run)
    from .forces import ensure_qualified_closure
    ensure_qualified_closure(run,actor)
    row,dest,models,domain,force_records,forces,native_rows,stress,panel,meta=experiment_context(run,actor)
    prior_ref=asset(run/'xtip_registration.json');prior=read(prior_ref)
    matched_predict=clone(original_matched,ANTHRO={actor:(meta['mass_kg'],meta['height_m'])})
    routes=[r for r in prior['routes'] if r['actor_id']==actor]
    if len(routes)!=prior['available_routes_per_actor'][actor]:raise ValueError('registered_XTip_routes_required')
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
