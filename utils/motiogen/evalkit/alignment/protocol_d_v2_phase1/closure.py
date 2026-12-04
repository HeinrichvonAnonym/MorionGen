"""Full frozen X3 branches on the authoritative re-audited source ledger.

The Round 3 pilot helper selected only a static foot template. The original
full-Dev X3 audit also permits its declared idling fallback and excludes invalid
kinematics. Preserve both ledgers; this one follows s8_core1_closure.run_record's
original source eligibility and five branch operators without retuning.
"""
import time
import numpy as np
from . import read,asset,write_new
from .models import context
from .stress import arrays
from .forces import save_arrays
from ..core.target_kinematics import TargetFK
from ..core.s8_core1_native import NativeClosure
from ..core.s8_core1_math import antialias_native,matched,derivatives,closure_statistics
from s8_core1_closure import BRANCHES


def close_record(audit_ref,model,fk,engine,height,dest):
    row=read(audit_ref);z=arrays(row['arrays']);t=z['time'];n=len(t)
    if row['states'] is None:
        return write_new(dest/'result.json',dict(actor_id=row['actor_id'],motion_id=row['motion_id'],source_frames=n,
            source_audit=audit_ref,status='NO_K_UNVERIFIABLE',source_eligible_frames=0,branches={},qualification_promoted=False))
    trajectory=arrays(row['states']);q=trajectory['q'];np.testing.assert_array_equal(t,trajectory['time'])
    eligible=z['eligible'];aa,aa_valid=antialias_native(z['native_foot_wrench'],eligible)
    free=[fk.index[k] for k in fk.free];branches={};saved={};common=np.ones(n,bool)
    for name,cutoff in BRANCHES.items():
        w0=z['native_foot_wrench'][::8] if name=='raw_native_sample' else aa
        qfree,w,support=matched(q[:,free],w0,aa_valid,cutoff)
        qfull=fk.full_coordinates(qfree);qd,qdd=derivatives(qfull,t,np.isfinite(qfull).all(1))
        F=np.full((n,3),np.nan);M=F.copy();generalized=np.full((n,6),np.nan);status=np.zeros(n,np.uint8)
        domain=np.ones(n,bool);errors=[]
        for i,c in enumerate(fk.names):
            low,high=fk.contract['coordinates'][c]['range']
            domain&=(qfull[:,i]>=low-1e-10)&(qfull[:,i]<=high+1e-10)
        status[support&~domain]=2
        for i in np.flatnonzero(support&domain):
            try:
                g,F[i],M[i]=engine.solve(qfull[i],qd[i],qdd[i],w[i],t[i]);generalized[i]=g[engine.root_indices]
                if not np.isfinite(F[i]).all() or not np.isfinite(M[i]).all():raise ValueError('nonfinite_native_ID')
                status[i]=1
            except Exception as exc:
                F[i]=np.nan;M[i]=np.nan;status[i]=3
                if len(errors)<20:errors.append(dict(frame=int(i),error=type(exc).__name__+': '+str(exc)))
        valid=status==1;common&=valid;saved[name]=(F,M,valid)
        branches[name]=dict(arrays=save_arrays(dest/(name+'.npz'),time=t,q=qfull,qd=qd,qdd=qdd,wrench=w,F=F,M=M,
                generalized_root=generalized,status=status,source_eligible=eligible,antialias_context_valid=aa_valid,comparison_support=support),
            valid_frames=int(valid.sum()),comparison_support_frames=int(support.sum()),domain_overshoot_frames=int(np.sum(status==2)),
            native_failure_frames=int(np.sum(status==3)),errors=errors,metrics=closure_statistics(F,M,valid,model['target_mass_kg'],height))
    for name,(F,M,valid) in saved.items():
        branches[name]['paired_metrics']=closure_statistics(F,M,common,model['target_mass_kg'],height)
    return write_new(dest/'result.json',dict(actor_id=row['actor_id'],motion_id=row['motion_id'],status='COMPUTED',source_frames=n,
        source_audit=audit_ref,states=row['states'],model=model['model'],source_eligible_frames=int(eligible.sum()),
        paired_frames=int(common.sum()),paired_support=save_arrays(dest/'paired_support.npz',time=t,paired_support=common),branches=branches,
        source_policy='frozen full-Dev X3 audit eligibility, including original static/idling optical template policy and q validity',
        numerical_operator='unchanged s8_core1_closure: raw native sample, antialias, lp6, lp10, lp15; no domain clipping',
        qualification_promoted=False))


def ensure_qualified_closure(run,actor):
    reg,row,dest=context(run,actor);result_path=dest/'qualified_closure_result.json'
    if result_path.exists():
        doc=read(asset(result_path))
        if not doc['complete']:raise ValueError('incomplete_qualified_closure')
        return
    root=dest/'qualified_X3_closure';root.mkdir(exist_ok=False)
    cal=read(asset(dest/'calibration_result.json'));models={'new':read(cal['mx']),'old':read(row['old_mx_receipt'])}
    domain=read(read(row['registration'])['model_contract']);meta=read(asset(dest/'independent_acceptance_metadata.json'))
    fks={v:TargetFK(m['model'],domain) for v,m in models.items()}
    engines={v:NativeClosure(m['model']['path'],fks[v].names) for v,m in models.items()}
    source=read(asset(dest/'forces_result.json'));results=[];started=time.monotonic()
    for i,record in enumerate(map(read,source['records'])):
        md=root/f'record_{i:04d}';md.mkdir();branches={}
        for variant,model in models.items():
            vd=md/variant;vd.mkdir()
            branches[variant]=close_record(record['branches'][variant]['source_audit'],model,fks[variant],engines[variant],meta['height_m'],vd)
        results.append(write_new(md/'result.json',dict(actor_id=actor,motion_id=record['motion_id'],branches=branches,
            round3_compatibility={v:record['branches'][v]['X3_closure'] for v in models})))
        if i%10==0 or i+1==len(source['records']):print(actor,'QUALIFIED_X3',i+1,'/',len(source['records']),'s',round(time.monotonic()-started),flush=True)
    write_new(result_path,dict(actor_id=actor,records=results,complete=len(results)==len(source['records']),
        source_count=len(source['records']),round3_compatibility_preserved=True,qualification_promoted=False))
