"""Full Han source ledger, paired X3 closure and frozen J/L X4.1 demand."""
import time
import warnings
from pathlib import Path
import numpy as np
from . import HISTORY,read,asset,write_new,verify_asset
from .models import context
from .stress import arrays
from ..core.target_kinematics import TargetFK
from ..core.s8_core1_native import NativeClosure
from ..core.s8_core2a_native import NativeDemand
from ..core.s8_core2a_math import differentiate,antialias,lowpass,residual_metrics
from ..core.s8_core2a_v3_predict import predict_arrays,key
from ..core.s8_core2a_v2_inputs import inputs,audit
from ..core.s8_core2a_metrics import events,score
from ..s8_core2a_source import prediction_geometry,nonflat
from ..s8_core1_models import mesh_vertices
from ..protocol_d_v2.evaluation import measured_han_closure
from ..core.handoff_contract import FLAGS
from s8_core1_audit import audit_record
from ..s8_core1_source import template_from_optics

CONFIGS=[('minimum_joint_moment_temporal',.0001),('legacy',0.)]


def optical_template(actor,rows,dest):
    """Unchanged X3 candidate order/operator, with this task's new writer.

    The historical template() combines this calculation with an output-root
    restriction to its own frozen run. Do not change that historical writer.
    """
    candidates=sorted([r for r in rows if r['action'] in ('static','idling')],
        key=lambda r:(r['action']!='static',r['motion_id']))
    failures=[]
    for row in candidates:
        try:
            verify_asset(row['source']);value=template_from_optics(row['source']['path'])
            value.update(actor_id=actor,source=row['source'],earlier_candidates=failures)
            write_new(dest/'optical_template.json',value)
            return value
        except ValueError as exc:failures.append(dict(motion_id=row['motion_id'],reason=str(exc)))
    value=dict(actor_id=actor,feet={},status='no_certified_optical_template',earlier_candidates=failures)
    write_new(dest/'optical_template.json',value)
    return value


def save_arrays(path,**data):
    with path.open('xb') as h:np.savez_compressed(h,**data)
    return asset(path)


def demand_record(row,source_audit,trajectory,model,engine,tpl,height,dest):
    z=arrays(source_audit['arrays']);t=z['time'];n=len(t)
    valid=z['q_valid'];eligible=z['eligible']&~np.full(n,nonflat(row['action']))
    j=len(engine.joints)
    out={k:np.full((n,)+shape,np.nan) for k,shape in dict(required=(6,),joint_moments=(j,3),joint_points=(j,3),
        COM=(3,),generalized=(len(engine.coords),),foot_origin=(4,3),foot_rotation=(4,3,3)).items()}
    fi=[engine.bi[k] for k in ('calcn_l','toes_l','calcn_r','toes_r')];failures=[];identity=0.;edge=np.zeros(n,bool)
    if trajectory is not None:
        q=trajectory['q'];np.testing.assert_array_equal(t,trajectory['time'])
        d,dd,edge=differentiate(q,t,valid)
        ids=np.flatnonzero(valid&np.isfinite(dd).all(1));checks=set(ids[[0,len(ids)//2,-1]].tolist()) if len(ids) else set()
        for i in ids:
            try:
                r=engine.demand(q[i],d[i],dd[i],t[i],check_id=i in checks)
                for k in ('required','joint_moments','joint_points','COM','generalized'):out[k][i]=r[k]
                out['foot_origin'][i]=r['origin'][fi];out['foot_rotation'][i]=r['rotation'][fi]
                identity=max(identity,r['native_balance_identity_error'])
            except Exception as exc:failures.append(dict(frame=int(i),error=str(exc)))
    try:geo=prediction_geometry(z['foot_points'],tpl);geo_error=None
    except (ValueError,KeyError) as exc:
        geo=dict(polygons=np.full((n,2,4,3),np.nan),active=np.zeros((n,2),bool),valid=np.zeros(n,bool),clearance=np.full((n,2),np.nan));geo_error=str(exc)
    usable=eligible&np.isfinite(out['required']).all(1)
    aa,aaedge=antialias(z['native_foot_wrench'],usable)
    out.update(time=t,foot_subtree=engine.foot_subtree,polygons=geo['polygons'],optical_contact=geo['active'],optical_valid=geo['valid'],
        optical_clearance=geo['clearance'],eligible=usable,source_eligible=eligible,gold_tristate=z['contact_code'],derivative_edges=edge,
        antialias_edges=aaedge,source_q_valid=valid,source_break=trajectory['source_break'] if trajectory is not None else np.zeros(n,bool))
    branches={};mass=model['target_mass_kg']
    for name,cutoff in [('raw',None),('lp6',6.),('lp10',10.),('lp15',15.)]:
        req,guard=lowpass(out['required'],usable,cutoff);gold,_=lowpass(aa,usable,cutoff)
        out['required_'+name]=req;out['gold_'+name]=gold;out['filter_edges_'+name]=guard
        branches[name]=residual_metrics(req,gold,usable,mass,height)
    native_ref=save_arrays(dest/'demand.npz',**out)
    matched=inputs(out);pred,diag=predict_arrays(matched,mass,height,CONFIGS,mu=.8,f_floor=.005)
    ev=events(geo['active'],geo['valid'],z['quiet'],row['family'])
    scores={};constraints={};predarrays=dict(time=t,eligible=usable)
    for label,config in zip(('J','L'),CONFIGS):
        w=pred[key(*config)];predarrays[label]=w
        scores[label]=score(w,out['gold_lp10'],t,usable,mass,height,ev)
        constraints[label]=audit(w,geo['polygons'],geo['active'],usable)
    prediction_ref=save_arrays(dest/'prediction.npz',**predarrays)
    return write_new(dest/'result.json',dict(actor_id=row['actor_id'],motion_id=row['motion_id'],family=row['family'],action=row['action'],
        arrays=native_ref,predictions=prediction_ref,source_frames=n,source_eligible_frames=int(eligible.sum()),scored_frames=int(usable.sum()),
        native_failure_frames=len(failures),native_failures=failures,native_balance_identity_error_max=identity,nonflat=nonflat(row['action']),
        geometry_error=geo_error,branches=branches,scores=scores,constraints=constraints,prediction_diagnostics=diag,events=ev,
        kernels=dict(J=1e-4,L=0,mu=.8,f_floor=.005,tau0=.02),output_filter_passes=0,**FLAGS))


def forces_actor(run,actor):
    if not actor.startswith('han/'):raise PermissionError('Han_measured_force_only')
    reg,row,dest=context(run,actor);cal=read(asset(dest/'calibration_result.json'))
    nr=read(asset(dest/'native_result.json'));klookup={r['motion_id']:r for r in map(read,nr['records'])}
    source_registration=read(asset(HISTORY/'20261129_s8_core1_han_force_audit_and_closure/registration.json'))
    source_rows=[r for r in source_registration['records'] if r['actor_id']==actor]
    domain=read(read(row['registration'])['model_contract']);mx=read(cal['mx']);oldmx=read(row['old_mx_receipt'])
    newfk=TargetFK(mx['model'],domain);oldfk=TargetFK(oldmx['model'],domain)
    models={'new':dict(mx,coordinate_names=newfk.names),'old':oldmx};fks={'new':newfk,'old':oldfk}
    meta=read(asset(dest/'independent_acceptance_metadata.json'));height=meta['height_m']
    root=dest/'forces'
    if root.exists():root=dest/('forces_retry_'+str(time.time_ns()))
    root.mkdir(exist_ok=False)
    tpl=optical_template(actor,source_rows,root)
    receipts=[];started=time.monotonic()
    engines={label:NativeClosure(m['model']['path'],m['coordinate_names']) for label,m in models.items()}
    demands={label:NativeDemand(m['model']['path'],m['coordinate_names']) for label,m in models.items()}
    meshes={label:mesh_vertices(m['model']['path']) for label,m in models.items()}
    for index,original in enumerate(source_rows):
        motion=original['motion_id'];md=root/f'record_{index:04d}';md.mkdir(exist_ok=False);paired={}
        for label,model in models.items():
            ld=md/label;ld.mkdir();ad=ld/'source_audit';ad.mkdir();xd=ld/'X4_1';xd.mkdir()
            kr=klookup.get(motion);source=dict(original)
            source['states']=kr[label+'_K']['arrays'] if kr else None
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                audit_result=audit_record(source,model,engines[label],meshes[label],tpl,ad)
            audit_ref=write_new(ad/'result.json',audit_result)
            trajectory=arrays(source['states']) if source['states'] else None
            closure=None
            if trajectory is not None:
                cd=ld/'X3_closure';cd.mkdir()
                record=dict(actor_id=actor,motion_id=motion,time=trajectory['time'])
                closure=measured_han_closure(record,trajectory,model['model'],fks[label],model['target_mass_kg'],height,cd)
            x4=demand_record(source,audit_result,trajectory,model,demands[label],tpl,height,xd)
            paired[label]=dict(source_audit=audit_ref,X3_closure=closure,X4_1=x4,kinematics_available=trajectory is not None)
        receipts.append(write_new(md/'result.json',dict(actor_id=actor,motion_id=motion,original_source=original['source'],
            source_frames=audit_result['frames'],k_disposition=original['k_disposition'],branches=paired)))
        print(actor,'SOURCE_X',index+1,'/',len(source_rows),motion,'s',round(time.monotonic()-started),flush=True)
    write_new(dest/'forces_result.json',dict(actor_id=actor,records=receipts,source_count=len(source_rows),complete=True,
        mass_kg=meta['mass_kg'],height_m=height,calibration_or_validation_used_to_tune=False,qualification_promoted=False))
