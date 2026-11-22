"""Evidence-supplied sensor assignment, without proximity or residual heuristics."""
import numpy as np

from .wrench import WrenchSeries,foot_components,shift_moment


def assign(native,owners,contacts,active,coverage,references,bw,evidence):
    """owners[T,S]: body index, -1 known unloaded, -2 ambiguous/unknown.

    A sensor is never split between bodies. Multiple sensors can sum onto one
    body. Known no-contact zeros are explicitly distinguished from measurements.
    Unresolved combined support keeps the native total, not invented per-foot GT.
    """
    native.validate();owners=np.asarray(owners);active=np.asarray(active,bool);coverage=np.asarray(coverage,bool)
    t,s=native.force_valid.shape;c=len(contacts);references=np.asarray(references)
    if not evidence or owners.shape!=(t,s) or active.shape!=(t,c) or coverage.shape!=(t,) or references.shape!=(t,c,3):
        raise ValueError('Explicit sensor assignment, contact states, coverage, reference points and evidence required')
    if not np.issubdtype(owners.dtype,np.integer) or np.any(owners<-2) or np.any(owners>=c):raise ValueError('Invalid sensor owner')
    force=np.full((t,c,3),np.nan);moment=np.full_like(force,np.nan);fv=np.zeros((t,c),bool);mv=np.zeros_like(fv)
    measured=np.zeros_like(fv);known_zero=np.zeros_like(fv)
    complete=coverage & ~np.any(owners==-2,axis=1)
    origin_moment=native.about(np.zeros_like(native.reference))
    for i in range(c):
        owned=owners==i;has_sensor=owned.any(axis=1)
        if np.any(has_sensor & ~active[:,i]):raise ValueError('A sensor assigned to a body conflicts with supplied no-contact evidence')
        observable=(has_sensor|~active[:,i])&complete
        fv[:,i]=observable&np.all(~owned|native.force_valid,axis=1)
        mv[:,i]=fv[:,i]&np.all(~owned|native.moment_valid,axis=1)
        f=np.sum(np.where(owned[:,:,None],native.force,0.),axis=1)
        m0=np.sum(np.where(owned[:,:,None],origin_moment,0.),axis=1)
        force[fv[:,i],i]=f[fv[:,i]]
        shifted=shift_moment(f,m0,np.zeros_like(f),references[:,i]);moment[mv[:,i],i]=shifted[mv[:,i]]
        measured[:,i]=has_sensor&fv[:,i];known_zero[:,i]=~active[:,i]&fv[:,i]
    cop=np.full_like(force,np.nan);free=np.full_like(force,np.nan);valid=np.zeros_like(fv)
    for i,desc in enumerate(contacts):
        if desc['kind']=='foot':
            cop[:,i],free[:,i],valid[:,i]=foot_components(force[:,i],moment[:,i],references[:,i],np.asarray(desc['plane_point_m']),
                np.asarray(desc['plane_normal']),fv[:,i]&mv[:,i],.05*bw)
    return WrenchSeries(native.times,force,moment,references,fv,mv,contacts,
        dict(layer='explicit_native_sensor_assignment',assignment_evidence=evidence,source=native.metadata,
             measured_body_wrench_mask=measured.tolist(),known_no_contact_zero_mask=known_zero.tolist(),
             complete_observation_mask=(complete & fv.all(axis=1) & mv.all(axis=1)).tolist(),
             unresolved_combined_support='Native total retained; no per-body split',qualification='pending_source_qualification'),
        cop,free,valid,valid).validate()
