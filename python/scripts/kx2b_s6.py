"""One-shot heldout calibration/projection using unchanged S6 numerical code."""
import argparse
import copy
import json
import time
from pathlib import Path
import numpy as np
from motiogen.evalkit.alignment.kx2b_access import ROOT,OUT,ACTORS,read,write,asset,verify,require_actor
from motiogen.evalkit.alignment.kx2b_sources import BlindSource
from motiogen.evalkit.alignment.core.actor_projection import Projector
from motiogen.evalkit.alignment.core.han_actor_projection import calibrate,calibrate_nonfoot_frames,freeze_readout
from motiogen.evalkit.alignment.core.continuity_projection_v3_3 import ContinuityProjector,source_events,REASONS
from motiogen.evalkit.alignment.core.continuity_projection_v3_1 import audit_history,native_audit_source,segmented_derivatives
from motiogen.evalkit.alignment.core.actor_projection_audit import NativeAudit
from motiogen.evalkit.alignment.core.actor_projection_v2 import measure,summary
from motiogen.evalkit.alignment.core.subtalar_dynamics import NativeDynamicsProbe
from motiogen.evalkit.alignment.core.kx2b_protocol import scoped
from motiogen.evalkit.alignment.projection_sources_temporal import ArrivalCursor,current_batch


def context(actor,phase):
    require_actor(actor);regref=asset(OUT/'registration.json');reg=read(regref)
    parent=OUT/actor.replace('/','__');parent.mkdir(exist_ok=True)
    source=BlindSource(regref,actor,parent/(phase+'_access.jsonl'))
    return regref,reg,parent,source


def calibrate_actor(actor):
    regref,reg,parent,source=context(actor,'calibration')
    if (parent/'selected_freeze.json').exists():raise RuntimeError('actor_already_frozen')
    expected=[m['motion_id'] for m in source.actor['motions'] if m['role']=='calibration']
    records=[source.load(m) for m in expected]
    geometry=calibrate(source.access,source,records,parent/'calibration_geometry')
    template=copy.deepcopy(reg);template['solver']['maximum_iterations']=24
    p=Projector(geometry,template)
    for index,r in enumerate(records):
        values=[]
        for lo in range(0,len(r['time']),256):
            part={k:v[lo:lo+256] if isinstance(v,np.ndarray) and len(v)==len(r['time']) else v for k,v in r.items()}
            _,T,_,_,_=p.solve(part);values.append(T)
        r['v1_target']=np.concatenate(values)
        np.savez_compressed(parent/f'calibration_template_{index}.npz',time=r['time'],target_transforms=r['v1_target'])
    conventions=calibrate_nonfoot_frames(records,expected)
    freeze=scoped(freeze_readout,{'ACTORS':ACTORS})(parent/'target_v3',actor,geometry,conventions,regref)
    source.verify_inputs();write(parent/'selected_freeze.json',freeze);write(parent/'foot_proxy_definition.json',source.proxy);write(parent/'canonical_source_features.json',source.mapping)
    print(json.dumps(dict(event='frozen_once',actor=actor,calibration=expected,freeze=freeze)),flush=True)


def solve(actor):
    regref,reg,parent,source=context(actor,'solve');freeze=read(parent/'selected_freeze.json');source.enable_evaluation(freeze)
    dest=parent/'solve';dest.mkdir(exist_ok=False)
    p=Projector(freeze,reg);solver=ContinuityProjector(p,reg['protocol'])
    cursors=[]
    for row in source.actor['motions']:
        data=source.load(row['motion_id'])
        if len(data['time'])!=row['expected_frames']:raise ValueError('source_frame_denominator_changed')
        cursors.append(ArrivalCursor(data,{}))
        print(json.dumps(dict(event='source_loaded',actor=actor,motion=row['motion_id'],frames=len(data['time']))),flush=True)
    buffers={};started=time.monotonic();count=0
    total=sum(c.count for c in cursors)
    for tick in range(max(c.count for c in cursors)):
        active,current=current_batch(cursors,tick);batch=solver.step([c.motion_id for c in active],current)
        for i,c in enumerate(active):
            if c.motion_id not in buffers:buffers[c.motion_id]={k:np.empty((c.count,)+v.shape[1:],dtype=v.dtype) for k,v in batch.items()}
            for k,v in batch.items():buffers[c.motion_id][k][tick]=v[i]
        count+=len(active)
        if tick%256==0:print(json.dumps(dict(event='causal_projection',actor=actor,tick=tick,frames=count,total=total,seconds=time.monotonic()-started)),flush=True)
    records=[]
    for index,c in enumerate(cursors):
        r,_=c.completed();ledger=buffers[c.motion_id];ledger.update(time=r['time'],coordinate_names=np.array(p.fk.names))
        independent=source_events(r)
        for key,value in independent.items():np.testing.assert_array_equal(ledger[key],value)
        path=dest/f'record_{index:03d}.npz';np.savez_compressed(path,**ledger)
        records.append(write(dest/f'record_{index:03d}.json',dict(actor_id=actor,motion_id=c.motion_id,role=c.role,
            frames=c.count,states=asset(path),history=audit_history(ledger),source_support_s=[float(r['time'][0]),float(r['time'][-1])],
            source_breaks=int(ledger['source_break'].sum()),source_break_reasons={k:int(np.sum((ledger['source_break_reasons']&(1<<i))!=0)) for i,k in enumerate(REASONS)})))
    source.verify_inputs()
    for ref in read(freeze)['immutable_assets']:verify(ref)
    write(dest/'result.json',dict(actor_id=actor,freeze=freeze,records=records,frames=count,motions=len(records),models_updated=0,
        candidates=1,maximum_iterations=120,elapsed_seconds=time.monotonic()-started,all_original_frames_retained=True))


def full_projection_ID(probe,ledger,path):
    """Audit coverage only: all defined frames, unchanged segmented derivatives.

    This adds coverage to the historical sampled audit, never changes q or the
    ID operator. The S7 comparison still uses its frozen sampling protocol.
    """
    q,t=ledger['q'],ledger['time'];names=ledger['coordinate_names'].tolist()
    qd,qdd,segments=segmented_derivatives(q,t,ledger['source_break'][1:],ledger['observed'])
    defined=np.isfinite(qdd).all(1);indices=np.flatnonzero(defined)
    forces=np.full_like(q,np.nan);failures=[]
    for i in indices:
        try:
            value=probe.inverse_dynamics(q[i],qd[i],qdd[i])
            if not np.isfinite(value).all():raise ValueError('nonfinite_native_ID')
            forces[i]=value
        except Exception as exc:failures.append(dict(frame=int(i),reason=repr(exc)))
    linear=[names.index(k) for k in ('pelvis_tx','pelvis_ty','pelvis_tz')]
    finite=np.isfinite(forces).all(1);peak=float(abs(forces[finite][:,linear]).max()) if finite.any() else None
    alarm=finite&np.any(abs(forces[:,linear])>=10000,axis=1)
    np.savez_compressed(path,time=t,qd=qd,qdd=qdd,defined=defined,forces=forces,source_segment=segments,alarm_10kN=alarm)
    return dict(arrays=asset(path),total_frames=len(q),defined_frames=int(defined.sum()),native_ID_frames=int(finite.sum()),
        undefined_frames=int((~defined).sum()),failed_frames=len(failures),failures=failures,root_force_peak_N=peak,
        alarm_frames=int(alarm.sum()),alarm_indices=np.flatnonzero(alarm).tolist(),alarm_10kN=bool(alarm.any()),
        derivative_operator='frozen continuity_projection_v3_1.segmented_derivatives',sampling='all source-defined frames; coverage-only extension',force_eligible=False)


def audit(actor):
    regref,reg,parent,source=context(actor,'audit');freeze=read(parent/'selected_freeze.json');source.enable_evaluation(freeze)
    p=Projector(freeze,reg);dest=parent/'audit';dest.mkdir(exist_ok=False);native=NativeAudit(p,dest)
    dyn=NativeDynamicsProbe(p.freeze['model'],p.fk.names);run=read(parent/'solve/result.json')
    refs=[];parts=[];roles=[]
    for index,ref in enumerate(run['records']):
        row=read(ref);r=source.load(row['motion_id']);verify(row['states'])
        with np.load(row['states']['path'],allow_pickle=False) as z:ledger={k:z[k] for k in z.files}
        try:
            na=native.record(native_audit_source(r,ledger),ledger)
            native_result=dict(status='passed',**na['audit'])
        except Exception as exc:
            # A failed audit remains a failed row; later original records must
            # still be audited. Never alter q, the gate, or the source masks.
            native_result=dict(status='failed',frames=len(r['time']),reason=repr(exc))
        values=measure(r,ledger,p,source.proxy);parts.append(values);roles.extend([r['role']]*len(r['time']))
        errorpath=dest/f'errors_{index:03d}.npz';np.savez_compressed(errorpath,time=r['time'],**values)
        dynamics=full_projection_ID(dyn,ledger,dest/f'ID_{index:03d}.npz')
        status=ledger['solver_status'];q=ledger['q'];knees=[p.fk.index['knee_angle_'+s] for s in ('l','r')]
        evidence=write(dest/f'record_{index:03d}.json',dict(actor_id=actor,motion_id=row['motion_id'],role=row['role'],frames=row['frames'],
            states=row['states'],errors=asset(errorpath),native_audit=native_result,history=row['history'],source_breaks=row['source_breaks'],
            source_break_reasons=row['source_break_reasons'],converged=int((status==1).sum()),unconverged=int((status==0).sum()),
            no_observation=int((status==-1).sum()),over_140deg_frames=int(np.any(q[:,knees]>np.deg2rad(140)+1e-12,axis=1).sum()),
            unresolved_indices=np.flatnonzero(status==0).tolist(),dynamics=dynamics))
        refs.append(evidence)
        print(json.dumps(dict(event='audited',actor=actor,motion=row['motion_id'],frames=row['frames'],unresolved=int((status==0).sum()),ID_peak_N=dynamics['root_force_peak_N'])),flush=True)
    data={k:np.concatenate([v[k] for v in parts]) for k in parts[0]};roles=np.array(roles)
    scopes={role:summary(data,roles==role) for role in ('calibration','validation')};scopes['all']=summary(data,np.ones(len(roles),bool))
    source.verify_inputs()
    for ref in read(freeze)['immutable_assets']:verify(ref)
    write(dest/'result.json',dict(actor_id=actor,frames=len(roles),motions=len(refs),records=refs,scopes=scopes,
        geometry_updates_after_freeze=0,noncalibration_parameter_updates=0,all_original_frames_retained=True))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=('calibrate','solve','audit'));ap.add_argument('--actor',required=True);a=ap.parse_args()
    require_actor(a.actor)
    {'calibrate':calibrate_actor,'solve':solve,'audit':audit}[a.phase](a.actor)
