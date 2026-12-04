"""Post-freeze Phase 0 K and X diagnostics; all results use new trajectories."""
from pathlib import Path
import time
import numpy as np
from scipy.spatial.transform import Rotation

from ..artifacts import asset, write_new
from ..core._io import read
from ..core.actor_projection import Projector
from ..core.continuity_projection_v3_3 import ContinuityProjector, source_events
from ..core.continuity_projection_v3_1 import segmented_derivatives
from ..core.s8_core1_native import NativeClosure
from ..core.s8_core1_math import describe, antialias_native, matched, derivatives, closure_statistics
from ..core.handoff_contract import FLAGS
from .access import require_actor,ROOT,OUT
from .calibration import AnatomicalProjector
from .anatomy import inspect_model, scaling_audit, native_agreement, render_neutral, render_motion
from .capability import publish,load,AnatomicalFixedActorSolver
from .render_full import neutral as render_neutral, animation as full_animation


def metrics(record,T,status):
    pm=record['position_valid'].copy();pm[:,2]&=record['rotation_valid'][:,2]
    rm=record['rotation_valid'].copy();rm[:,2]=False
    position=np.linalg.norm(T[...,:3,3]-record['frames'][...,:3,3],axis=-1)
    rel=T[...,:3,:3].transpose(0,1,3,2)@record['frames'][...,:3,:3]
    angles=np.degrees(Rotation.from_matrix(rel.reshape(-1,3,3)).magnitude()).reshape(rm.shape)
    return dict(position_m=describe(position[pm]),rotation_deg=describe(angles[rm]),
        total_frames=len(T),solver_converged_frames=int(np.sum(status==1)),solver_failed_frames=int(np.sum(status==0)),unobserved_frames=int(np.sum(status==-1)),
        thresholds=dict(position_RMS_m=.02,rotation_RMS_deg=5.,basis='existing engineering diagnostic; no automatic anatomical qualification'))


def project(record,projector,solver_ref,path,stream_solver=None):
    solver=stream_solver or ContinuityProjector(projector,solver_ref)
    output={};start=time.monotonic()
    for i in range(len(record['time'])):
        current={k:record[k][i:i+1] for k in ('time','frames','position_valid','rotation_valid')}
        result=solver.step([record['motion_id']],current)
        for k,v in result.items():output.setdefault(k,[]).append(v[0])
        if i%250==0:print(record['actor_id'],Path(path).stem,i,'/',len(record['time']),round(time.monotonic()-start,1),'s',flush=True)
    arrays={k:np.asarray(v) for k,v in output.items()};arrays['time']=record['time']
    q=arrays['q'];x=q[:,[projector.fk.index[n] for n in projector.fk.free]]
    _,pe,re=projector.verify_native(x)
    with Path(path).open('xb') as h:np.savez_compressed(h,**arrays)
    summary=metrics(record,arrays['target_transforms'],arrays['solver_status'])
    summary['joint_angles_deg']={n:dict(min=float(np.min(np.degrees(q[:,projector.fk.index[n]]))),median=float(np.median(np.degrees(q[:,projector.fk.index[n]]))),max=float(np.max(np.degrees(q[:,projector.fk.index[n]])))) for n in ('pelvis_tilt','pelvis_list','lumbar_extension','lumbar_bending')}
    summary.update(native_position_max_m=pe,native_rotation_matrix_max=re,elapsed_seconds=time.monotonic()-start,arrays=asset(path),
        solver='unchanged frozen v3.3 causal continuity solver; native current-frame source pilot input; no representation degradation')
    return arrays,summary


def proxy_dynamics(model_ref,fk,arrays,mass,path):
    q,t=arrays['q'],arrays['time'];observed=arrays['observed'];cut=arrays['source_break'][1:]
    qd,qdd,labels=segmented_derivatives(q,t,cut,observed)
    finite=np.isfinite(qdd).all(1);candidates=np.flatnonzero(finite)
    ids=set(np.linspace(0,len(t)-1,21,dtype=int).tolist()+list(range(min(2,len(t))))+list(range(max(0,len(t)-2),len(t))))
    if len(candidates):ids.update(candidates[np.argsort(np.linalg.norm(qdd[candidates],axis=1))[-10:]].tolist())
    jumps=np.linalg.norm(np.diff(q,axis=0),axis=1)
    for i in np.argsort(jumps)[-10:]:ids.update([int(i),int(i+1)])
    ids=sorted(ids);engine=NativeClosure(model_ref['path'],fk.names);rows=[]
    for i in ids:
        if not finite[i]:rows.append(dict(frame=i,status='derivative_unavailable'));continue
        try:
            generalized,F,M=engine.solve(q[i],qd[i],qdd[i],np.zeros((2,6)),t[i]);com,_=engine.geometry(q[i])
            rows.append(dict(frame=i,status='computed',force_N=F.tolist(),force_BW=(F/(mass*9.80665)).tolist(),moment_Nm=M.tolist(),COM_m=com.tolist(),
                linear_10kN_alert=bool(np.linalg.norm(F)>10000)))
        except Exception as exc:rows.append(dict(frame=i,status='native_failure',error=str(exc)))
    result=dict(model=model_ref,source_frames=len(t),samples=len(rows),rows=rows,
        computed=sum(r['status']=='computed' for r in rows),failures=sum(r['status']=='native_failure' for r in rows),
        derivative_unavailable=sum(r['status']=='derivative_unavailable' for r in rows),
        interpretation='zero external wrench yields required residual demand, NOT a measured-load closure or a fall verdict',
        actual_contact_truth=False,measured_force_truth=False,mass_kg=mass,**FLAGS)
    return write_new(path,result)


def measured_han_closure(record,arrays,model_ref,fk,mass,height,dest):
    """Same source gates/filter operators as X3, no old R_K input."""
    from ..s8_core1_c3d import decode
    from ..s8_core1_source import association,template_from_optics
    oldreg=read(asset(OUT.parent/'20261129_s8_core1_han_force_audit_and_closure/registration.json'))
    row=next(r for r in oldreg['records'] if r['actor_id']==record['actor_id'] and r['motion_id']==record['motion_id'])
    # This routine can only be entered after the caller's target freeze.
    d=decode(row['source']['path']);np.testing.assert_array_equal(d['time'],record['time'])
    static=next((r for r in oldreg['records'] if r['actor_id']==record['actor_id'] and r['action']=='static'),None)
    template=None;template_error=None
    if static:
        try:template=template_from_optics(static['source']['path'])
        except ValueError as exc:template_error=str(exc)
    evidence=association(d,template,row['action']);eligible=evidence['complete_cell']
    w,valid=antialias_native(evidence['native_foot_wrench'],eligible)
    free=[fk.index[n] for n in fk.free];branches={};engine=NativeClosure(model_ref['path'],fk.names)
    for label,cutoff in [('unfiltered_antialias',None),('lp6',6.),('lp10',10.),('lp15',15.)]:
        qfree,wrench,support=matched(arrays['q'][:,free],w,valid,cutoff)
        q=fk.full_coordinates(qfree);qd,qdd=derivatives(q,record['time'],np.isfinite(q).all(1))
        F=np.full((len(q),3),np.nan);M=np.full_like(F,np.nan);status=np.zeros(len(q),np.uint8)
        for i in np.flatnonzero(support):
            if any(q[i,j]<fk.contract['coordinates'][n]['range'][0]-1e-10 or q[i,j]>fk.contract['coordinates'][n]['range'][1]+1e-10 for j,n in enumerate(fk.names)):
                status[i]=2;continue
            try:_,F[i],M[i]=engine.solve(q[i],qd[i],qdd[i],wrench[i],record['time'][i]);status[i]=1
            except Exception:status[i]=3
        path=dest/(label+'.npz')
        with path.open('xb') as h:np.savez_compressed(h,time=record['time'],q=q,qd=qd,qdd=qdd,wrench=wrench,F=F,M=M,status=status,source_eligible=eligible)
        branches[label]=dict(arrays=asset(path),valid_frames=int(np.sum(status==1)),domain_overshoot_frames=int(np.sum(status==2)),native_failure_frames=int(np.sum(status==3)),
            metrics=closure_statistics(F,M,status==1,mass,height))
    return write_new(dest/'result.json',dict(actor_id=record['actor_id'],motion_id=record['motion_id'],source=row['source'],
        source_eligible_frames=int(eligible.sum()),source_frames=len(eligible),source_template_error=template_error,branches=branches,**FLAGS))


def evaluate(source,row,run):
    actor=row['actor_id'];dest=run/require_actor(actor);cal=read(asset(dest/'calibration_result.json'))
    frozen=read(cal['freeze']);mx=read(cal['mx']);reg=source.access.registration;domain=read(reg['model_contract'])
    source.enable_evaluation(cal['freeze'])
    audit_dir=dest/'audit';audit_dir.mkdir(exist_ok=False)
    template_ref=asset(dest/'target/registered_base.osim')
    anatomy={'template':inspect_model(template_ref,domain),'old':inspect_model(row['old_model'],domain),
        'new':inspect_model(frozen['model'],domain),'MX':inspect_model(mx['model'],domain)}
    known_height=1.53 if actor=='han/s006' else None
    height=anatomy['new']['mesh_height_m']
    anatomy['height_acceptance']=dict(measured_m=height,true_m=known_height,
        signed_relative_error=None if known_height is None else height/known_height-1,
        status='NOT_AVAILABLE' if known_height is None else ('PASS' if abs(height/known_height-1)<=.05 else 'FAIL'),used_in_fit=False)
    p=read(frozen['provenance']);scaling=scaling_audit(asset(dest/'target/registered_base.osim'),frozen['model'],p['scales'])
    agreement=native_agreement(frozen['model'],mx['model'],domain)
    anatomy['native_agreement']=agreement;anatomy['scaling_audit']=write_new(audit_dir/'scaling.json',scaling)
    anatomy_ref=write_new(audit_dir/'anatomy.json',anatomy)
    views=render_neutral(audit_dir,[('Template',template_ref),('Old Protocol D',row['old_model']),('Protocol D v2',frozen['model'])],domain)
    solver_ref=asset(ROOT/'config/evalkit_osim_alignment_v1/s6_projection_v3_3.json')
    protocol=read(asset(run/'registration.json'))['protocol']
    capref=publish(dest/'capability.json',actor=actor,freeze=cal['freeze'],source_registration=row['registration'],protocol=protocol,solver=solver_ref,windows=row['validation_motions'])
    results=[]
    for i,motion in enumerate(row['validation_motions']):
        record=source.load(motion);md=dest/('validation_%03d'%i);md.mkdir(exist_ok=False)
        new=AnatomicalProjector(cal['freeze'],reg);old=Projector(row['old_freeze'],reg)
        cap=load(capref,actor=actor,freeze=cal['freeze'],protocol=protocol,source_registration=row['registration'],method='ardy',window=motion)
        fixed=AnatomicalFixedActorSolver(cap,'ardy')
        newarrays,newstats=project(record,new,solver_ref,md/'new_K.npz',fixed)
        oldarrays,oldstats=project(record,old,solver_ref,md/'old_K.npz')
        xnew=proxy_dynamics(mx['model'],new.fk,newarrays,mx['target_mass_kg'],md/'new_X_proxy.json')
        xold=proxy_dynamics(row['old_model'],old.fk,oldarrays,anatomy['old']['total_mass_kg'],md/'old_X_proxy.json')
        animation=full_animation(md,[('Old v1 geometry / v3 readout',row['old_model']),('Protocol D v2 r2',frozen['model'])],domain,oldarrays['q'],newarrays['q'],record['time']) if i==0 else None
        closure=None
        if actor.startswith('han/'):
            cd=md/'closure';cd.mkdir();nd=cd/'new';nd.mkdir();od=cd/'old';od.mkdir()
            oldmx=read(row['old_mx_receipt'])
            newclosure=measured_han_closure(record,newarrays,mx['model'],new.fk,mx['target_mass_kg'],known_height,nd)
            oldclosure=measured_han_closure(record,oldarrays,oldmx['model'],old.fk,oldmx['target_mass_kg'],known_height,od)
            closure=dict(new=newclosure,old=oldclosure,old_MX_receipt=row['old_mx_receipt'],
                identical_source_force_gates=True,independent_height_for_load_normalization_m=known_height)
        result=write_new(md/'result.json',dict(actor_id=actor,motion_id=motion,new_K=newstats,old_K=oldstats,new_X_proxy=xnew,old_X_proxy=xold,animation=animation,measured_closure=closure))
        results.append(result)
    source.verify_inputs()
    write_new(dest/'evaluation_result.json',dict(actor_id=actor,anatomy=anatomy_ref,views=views,records=results,capability=capref,
        status='PHASE0_DIAGNOSTICS_COMPLETE',qualification_promoted=False))
