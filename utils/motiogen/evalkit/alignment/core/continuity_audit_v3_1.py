"""Offline, immutable-trajectory checks. Never imported by the online solver."""
from pathlib import Path
import numpy as np
from ._io import asset,read,verify_asset
from .continuity_projection_v3_1 import segmented_derivatives,REASONS
from .temporal_audit import rotation_steps
from .handoff_contract import CANONICAL_BODIES


def paired_source_audit(ledger,source,old_edges_ref):
    verify_asset(old_edges_ref)
    with np.load(old_edges_ref['path'],allow_pickle=False) as z:
        np.testing.assert_array_equal(ledger['source_break'][1:],z['draft_cut'])
        np.testing.assert_array_equal(ledger['observed'],z['any_observation'])
        for i,key in enumerate(REASONS):np.testing.assert_array_equal((ledger['source_break_reasons'][1:]&(1<<i))!=0,z['draft_'+key])
    np.testing.assert_array_equal(ledger['time'],source['time'])
    return dict(frozen_forensics_edges=old_edges_ref,all_events_identical=True,source_breaks=int(ledger['source_break'].sum()),
        reasons={key:int(np.sum((ledger['source_break_reasons']&(1<<i))!=0)) for i,key in enumerate(REASONS)})


def jumps(ledger):
    names=ledger['coordinate_names'].tolist();cols=[i for i,n in enumerate(names) if n not in ('pelvis_tx','pelvis_ty','pelvis_tz')]
    steps=abs(np.degrees(np.diff(ledger['q'][:,cols],axis=0)));valid=~ledger['source_break'][1:]&ledger['observed'][:-1]&ledger['observed'][1:]
    def table(mask):
        return dict(adjacent_pairs=int(mask.sum()),any_coordinate_over_5deg_pairs=int(np.any(steps[mask]>5,axis=1).sum()),
            maximum_coordinate_jump_deg=float(steps[mask].max()) if mask.any() else None,
            body_world={body:dict(over_5deg_pairs=int((rotation_steps(ledger['target_transforms'][:,j,:3,:3])[mask]>5).sum()),
                max_deg=float(rotation_steps(ledger['target_transforms'][:,j,:3,:3])[mask].max()) if mask.any() else None) for j,body in enumerate(CANONICAL_BODIES)})
    return dict(all_original_pairs=table(np.ones(len(steps),bool)),source_continuous_pairs=table(valid),break_or_unobserved_pairs=table(~valid))


def dynamics_audit(probe,ledger,old_dynamics_ref,output):
    """Preregistered sampling strictly within defined source segments.

    Undefined rows remain explicit NaNs in the full-length derivative artifact.
    Source segments do not depend on convergence, errors or force outcomes.
    """
    q,t=ledger['q'],ledger['time'];names=ledger['coordinate_names'].tolist();n=len(t)
    qd,qdd,labels=segmented_derivatives(q,t,ledger['source_break'][1:],ledger['observed'])
    defined=np.isfinite(qdd).all(1);linear=np.array([k in ('pelvis_tx','pelvis_ty','pelvis_tz') for k in names]);scale=np.where(linear,1.,.1)
    verify_asset(old_dynamics_ref)
    with np.load(old_dynamics_ref['path'],allow_pickle=False) as z:old_indices=z['indices'].copy();oldforces=z['raw_ID'].copy()
    ids=np.flatnonzero(defined);accel=np.linalg.norm(qdd[ids]*scale,axis=1);large=ids[np.argsort(-accel,kind='stable')[:10]]
    endpoints=[]
    starts=np.r_[0,np.flatnonzero(np.diff(labels))+1]
    for lo,hi in zip(starts,np.r_[starts[1:],n]):
        if defined[lo]:endpoints.extend((lo,lo+1,hi-2,hi-1))
    continuous=~ledger['source_break'][1:]&ledger['observed'][:-1]&ledger['observed'][1:]
    steps=np.max(abs(np.degrees(np.diff(q[:,~linear],axis=0))),axis=1);good=np.flatnonzero(continuous);js=good[np.argsort(-steps[good],kind='stable')[:10]]
    unresolved=np.flatnonzero(ledger['solver_status']==0);neighbours=np.concatenate([np.arange(max(0,i-2),min(n,i+3)) for i in unresolved]) if len(unresolved) else np.array([],int)
    requested=np.unique(np.r_[old_indices,np.linspace(0,n-1,min(n,21),dtype=int),endpoints,large,js,js+1,neighbours]).astype(int)
    indices=requested[defined[requested]];forces=np.array([probe.inverse_dynamics(q[i],qd[i],qdd[i]) for i in indices]).reshape(-1,len(names))
    if not np.isfinite(forces).all():raise ValueError('Nonfinite native residual force')
    # Retain an explicit row for every original frame. Missing applicability
    # and merely unsampled ID are distinct, and neither is a zero force.
    full_id=np.full_like(q,np.nan);full_id[indices]=forces
    id_status=np.where(defined,0,-1).astype(np.int8);id_status[indices]=1
    derivatives=Path(str(output)+'_derivatives.npz');np.savez_compressed(derivatives,time=t,qd=qd,qdd=qdd,defined=defined,source_derivative_segment=labels,
        residual_ID=full_id,ID_status=id_status)
    path=Path(str(output)+'.npz');np.savez_compressed(path,indices=indices,time=t[indices],q=q[indices],qd=qd[indices],qdd=qdd[indices],raw_ID=forces,
        old_v3_indices=old_indices,old_v3_raw_ID=oldforces,undefined_requested_indices=requested[~defined[requested]],coordinate_names=np.array(names))
    peak=float(abs(forces[:,linear]).max()) if len(indices) else None
    alarm=bool(peak>=10000) if peak is not None else None
    alarmrows=[]
    for j in np.flatnonzero(np.max(abs(forces[:,linear]),axis=1)>=10000):
        i=int(indices[j]);alarmrows.append(dict(frame=i,time=float(t[i]),linear_peak_N=float(abs(forces[j,linear]).max()),rotation_peak_Nm=float(abs(forces[j,~linear]).max()),
            source_segment=int(labels[i]),status=int(ledger['solver_status'][i]),source_break=bool(ledger['source_break'][i]),previous_status=None if i==0 else int(ledger['solver_status'][i-1])))
    return dict(samples=len(indices),arrays=asset(path),derivatives=asset(derivatives),linear_peak_N=peak,rotation_peak_Nm=float(abs(forces[:,~linear]).max()) if len(indices) else None,
        linear_spike_alarm=alarm,alarm_samples=alarmrows,finite=True,force_eligible=False,total_frames=n,defined_frames=int(defined.sum()),undefined_frames=int((~defined).sum()),
        no_observation_frames=int((~ledger['observed']).sum()),short_observed_segment_frames=int((ledger['observed']&~defined).sum()),
        ID_status_legend={'-1':'undefined_source_segment','0':'source_defined_but_not_sampled','1':'native_ID_sampled'},
        undefined_requested_samples=int((~defined[requested]).sum()),original_v3_sample_count=len(old_indices),original_v3_samples_defined=int(defined[old_indices].sum()),
        old_v3_raw_peak_N=float(abs(oldforces[:,linear]).max()),
        old_v3_raw_alarm=bool(abs(oldforces[:,linear]).max()>=10000),new_unsegmented_derivatives_computed=False)
