"""Preregistered seven-body Grand Challenge optical tracking adapter.

Only core surface points and frozen source masks enter fitting. Source-frame
origins are distinct from fitted joint origins; no supplied virtual joint,
bone geometry, force, or provider IK participates in initialization.
"""
from pathlib import Path
import numpy as np
from . import grand_challenge_lowerlimb as ll
from .c3d_points import IntelFloatPoints
from .native_optical_tracking import (unit, frame_yz, basis, functional_frame_anchor,
    read, observability, native_markers)
from .core import optical_prescreen as pre
from .core import osim_compiler as compiler
from .core import certification as cert
from .core.fixed_tree_solver import DEFAULT_IK, ReviewedFixedTreeIK, causal_analytic_initial
from .core.optical_prescreen import require_prescreen

UNOBSERVABLE=['thorax','shoulders','elbows','head_thorax','hands','wrists','independent subtalar','independent first MTP']


def profile(collection):
    groups=ll.core_groups(collection);names=[n for ms in groups.values() for n in ms]
    return dict(collection=str(collection),names=list(ll.BODIES),parents=list(ll.PARENTS),
        intrinsic_orders=['ZXY']*7,markers={n:dict(body=b,region=b) for b,ms in groups.items() for n in ms},
        marker_names=names,child_frame_offset=[0,0,0],couplers=0,world_up='Y')


def load_motion(row,cfg):
    cert.verify_asset(row['source']);cert.verify_asset(row['source_mask'])
    if row.get('native_C3D'):
        d=IntelFloatPoints(Path(row['source']['path']).read_bytes())
        ns=[ll.normalized(n) for n in d.names];points=d.points;times=d.times;valid=d.valid
    else:
        cert.verify_asset(row['decoded'])
        with np.load(row['decoded']['path']) as z:
            ns=z['names'].tolist();points=z['points'].copy();times=z['times'].copy();valid=z['valid'].copy()
            assert np.array_equal(points,z['source_values']*.001,equal_nan=True)
            assert np.array_equal(times,z['source_times'])
    names=cfg['marker_names'];ix=[ns.index(n) for n in names]
    original=points[:,ix].copy()
    with np.load(row['source_mask']['path']) as z:
        mi=[z['names'].tolist().index(n) for n in names];reasons=z['reasons'][:,mi].copy()
        assert np.array_equal(times,z['times'])
    if np.any((reasons==0)&(~valid[:,ix]|~np.isfinite(original).all(-1)|np.all(original==0,-1))):
        raise ValueError('Frozen mask would admit a missing source observation')
    # Invalid native coordinates remain stored in the source; NaNs are an analysis view.
    original[~valid[:,ix]]=np.nan
    basis_matrix=np.eye(3) if row['world_basis']=='Y_up' else ll.Z_TO_Y
    points=ll.to_y_up(original,row['world_basis'])
    assert np.array_equal(points@basis_matrix,original,equal_nan=True)
    return pre.RawMotion(row['actor_id'],row['trial'],row['role'],tuple(names),points,times,reasons,
        dict(source=row['source'],source_mask=row['source_mask'],world_basis=row['world_basis'],
            basis_matrix=basis_matrix.tolist(),basis_roundtrip_max_m=0.,original_clock_preserved=True,
            native_C3D=bool(row.get('native_C3D')),absolute_acquisition_clock_verified=False,repaired_points_used=0))


def source_frames(raw,cfg):
    """Current-frame native surface gauges; invalid/degenerate gauges stay NaN."""
    p={n:raw.original_only()[:,i] for i,n in enumerate(raw.names)}
    asis=(p['rasis']+p['lasis'])/2
    back=p['sacral'] if cfg['collection'] in ('1','2') else (p['rpsis']+p['lpsis'])/2
    z=unit(p['rasis']-p['lasis']);x=unit(asis-back-np.sum((asis-back)*z,axis=1)[:,None]*z)
    frames={'Pelvis':np.stack([x,np.cross(z,x),z],axis=-1)};origins={'Pelvis':asis}
    for side,prefix,sign in [('L','l',-1),('R','r',1)]:
        for part in ('thigh','shank'):
            sup,inf,lat=[p[prefix+part+n] for n in ('superior','inferior','lateral')]
            body=side+part.capitalize();frames[body]=frame_yz(sup-inf,sign*(lat-(sup+inf)/2))
            origins[body]=(sup+inf+lat)/3
        heel,toe,lat=[p[prefix+n] for n in ('heel','toe','midfootlateral')]
        fx=unit(toe-heel);fz=sign*(lat-(heel+toe)/2);fz=unit(fz-np.sum(fz*fx,axis=1)[:,None]*fx)
        frames[side+'Foot']=np.stack([fx,np.cross(fz,fx),fz],axis=-1)
        origins[side+'Foot']=np.mean([p[prefix+n] for n in ('heel','midfootsuperior','midfootlateral','toe')],axis=0)
    return np.stack([frames[b] for b in cfg['names']],1),np.stack([origins[b] for b in cfg['names']],1)


def seed(calibration,cfg):
    """Equal-action source functional pivots; no single-pose empirical hip formula.

    Each parent/child pivot is estimated relative to its own observed surface
    gauge. The child's marker template is translated to that pivot BEFORE the
    strict zero-child-offset tree is constructed. Rank/closure are disclosed;
    rank alone does not establish an anatomical centre.
    """
    analytic=[source_frames(raw,cfg) for raw in calibration]
    origins=[o.copy() for _,o in analytic];evidence={}
    for j,parent in enumerate(cfg['parents'][1:],1):
        records=[(R[:,parent],S[:,parent],R[:,j],S[:,j]) for R,S in analytic]
        prior=[]
        for R,S in analytic:
            delta=S[:,j]-S[:,parent];point=(S[:,parent]+S[:,j])/2
            prior.append(np.r_[np.nanmean(np.einsum('tji,tj->ti',R[:,parent],point-S[:,parent]),axis=0),
                np.nanmean(np.einsum('tji,tj->ti',R[:,j],point-S[:,j]),axis=0)])
        value,ev=functional_frame_anchor(records,np.mean(prior,axis=0));evidence[cfg['names'][j]]=ev
        for k,(R,S) in enumerate(analytic):origins[k][:,j]=S[:,j]+np.einsum('tij,j->ti',R[:,j],value[3:])
    names=cfg['marker_names'];owners=np.array([cfg['names'].index(cfg['markers'][n]['body']) for n in names])
    offsets=[];sites=[];coverage=[]
    for raw,(R,S),O in zip(calibration,analytic,origins):
        delta=np.zeros((7,3))
        for j,parent in enumerate(cfg['parents'][1:],1):delta[j]=np.nanmean(np.einsum('tji,tj->ti',R[:,parent],O[:,j]-O[:,parent]),axis=0)
        local=np.einsum('tmji,tmj->tmi',R[:,owners],raw.original_only()-O[:,owners])
        count=np.isfinite(local).all(-1).sum(0)
        if np.any(count==0):raise ValueError('Missing calibration support; no replacement or imputation')
        sites.append(np.nanmean(local,axis=0));offsets.append(delta);coverage.append(count.tolist())
    offsets=np.mean(offsets,axis=0);sites=np.mean(sites,axis=0)
    if not np.isfinite(offsets).all() or not np.isfinite(sites).all():raise ValueError('Nonfinite native seed')
    sk=compiler.FixedSkeleton(tuple(cfg['names']),tuple(cfg['parents']),offsets,tuple(cfg['intrinsic_orders']))
    return sk,owners,sites,[r[0] for r in analytic],dict(functional_anchors=evidence,original_reliable_seed_counts=coverage,
        inferred_joint_centres_are_not_observed_markers=True,validation_records_used=0,repaired_samples_used=0)


def current_surface_rotations(raw,cal,cfg):
    """Only current reliable core markers; no future values or provider states."""
    p=raw.original_only();sites=np.array([cal['local_sites_m'][n] for n in raw.names])
    frames=np.full((len(p),len(cfg['names']),3,3),np.nan)
    for j,body in enumerate(cfg['names']):
        ix=[i for i,n in enumerate(raw.names) if cfg['markers'][n]['body']==body]
        q=p[:,ix];X=np.broadcast_to(sites[ix],q.shape);valid=np.isfinite(q).all(-1);count=valid.sum(1)
        cx=np.where(valid[...,None],X,0).sum(1)/np.maximum(count,1)[:,None]
        cy=np.where(valid[...,None],q,0).sum(1)/np.maximum(count,1)[:,None]
        xx=np.where(valid[...,None],X-cx[:,None],0);yy=np.where(valid[...,None],q-cy[:,None],0)
        U,s,Vh=np.linalg.svd(xx.swapaxes(1,2)@yy);D=np.broadcast_to(np.eye(3),U.shape).copy()
        D[:,2,2]=np.linalg.det(Vh.swapaxes(1,2)@U.swapaxes(1,2));R=Vh.swapaxes(1,2)@D@U.swapaxes(1,2)
        good=(count>=3)&(s[:,1]>s[:,0]*max(3,len(ix))*np.finfo(float).eps);frames[good,j]=R[good]
    return frames


def public_features(sk,model,sites):
    ids={n:i for i,n in enumerate(sk.names)};off=lambda n:sk.offsets_m[ids[n]];features={};axial=np.eye(3)
    for s,prefix in [('L','l'),('R','r')]:
        chain=[s+'Thigh',s+'Shank',s+'Foot']
        features['hip_'+prefix]=dict(kind='ball',feature='hip',centres=chain,proximal='Pelvis',basis=axial.tolist(),side=prefix,approved_range='hip')
        features['knee_'+prefix]=dict(kind='signed_hinge',centres=chain,proximal=s+'Thigh',basis=basis(-off(s+'Shank'),axial[:,0]).tolist(),
            sign=-1,zero='collinear proximal and distal long axes',positive='posterior flexion',approved_range='knee')
        features['ankle_'+prefix]=dict(kind='foot_pitch',proximal=s+'Shank',distal=s+'Foot',basis=basis(-off(s+'Foot'),axial[:,0]).tolist(),
            direction=unit(np.array(sites[prefix+'toe'])-sites[prefix+'heel']).tolist(),approved_range='ankle',
            zero='foot anterior direction perpendicular to shank long axis',scope='compound single-foot pitch; no independent subtalar/MTP')
    return dict(schema='fixed-skeleton-public-features-v1',model=model,family='grand_challenge_lowerlimb7',features=features,
        source_basis='surface tracking: pelvis anterior x, superior y, right z; native limb cluster gauges and calibrated joint-origin long axes',
        axis_source='original calibration surface geometry and registered marker semantics; never motion extrema',
        frame_origin_rule='fixed parent offsets, zero child joint offsets; inferred tracking anchors, not observed anatomical centres',
        unobservable=list(UNOBSERVABLE),reported_without_approved_range=[],qualification_scope='lower-limb seven-body surface kinematics only',
        A_qualified=False,k2_0_allowed=False,inertia_verified=False,force_eligible=False,anatomical_bone_truth=False)


# Existing core calibration loop, generalized only in action count/weight.
def calibrate_actions(skeleton, marker_names, owners, sites, calibration, prescreen, *,
              analytic_world_rotations, settings=None, interval_s=.5,
              maximum_iterations=100, geometry_stop_m=.0001,
              geometry_objective=None, history_max_age_s=.1, progress=None):
    """Additive public entry for the existing equal-action geometry calibration.

    Source adapters provide explicit tracking seeds, not a fitted reference.
    The previous generic geometry least-squares and reviewed pose solver are
    reused unchanged. A time-only grid is an optimization quadrature; all
    original calibration frames remain in the later full IK/acceptance scope.
    No validation record, repaired observation or future analytic seed enters.
    """
    from .core.selected_anchor_calibration import selected_anchor_geometry as calibrate_geometry
    from .core.osim_compiler import FixedSkeleton
    if (len(calibration)<2 or len(analytic_world_rotations)!=len(calibration)
            or any(r.role!='calibration' for r in calibration)
            or len({r.actor for r in calibration})!=1
            or not 0<=history_max_age_s<=.1 or interval_s<=0
            or maximum_iterations<1 or geometry_stop_m<=0):
        raise ValueError('Multiple preregistered calibration actions and fixed positive policy required')
    settings=dict(DEFAULT_IK if settings is None else settings)
    objective=dict(geometry_objective or dict(marker_scale_m=.01,
        offset_prior_m=.02,local_attachment_prior_m=.03))
    initial_offsets=skeleton.offsets_m.copy();initial_sites=np.array(sites,copy=True)
    ik=ReviewedFixedTreeIK(skeleton,owners,sites)
    selected=[];observations=[];locals_=[];roots=[];weights=[];seed_sources=[]
    for raw,frames in zip(calibration,analytic_world_rotations):
        require_prescreen(prescreen,raw)
        p=raw.original_only()[:,[raw.names.index(n) for n in marker_names]]
        frames=np.asarray(frames,float)
        if frames.shape!=(len(p),len(skeleton.names),3,3):
            raise ValueError('One current-frame analytic rotation per original clock row required')
        # Initialize on the FULL original clock before selecting the time grid.
        good=np.isfinite(p).all(-1).any(1);q=np.broadcast_to(np.eye(3),frames.shape).copy()
        root=np.zeros((len(p),3));source=np.full((len(p),len(skeleton.names)),-1,int)
        edges=np.flatnonzero(np.diff(np.r_[False,good,False].astype(int)))
        for start,stop in edges.reshape(-1,2):
            q[start:stop],root[start:stop],s=causal_analytic_initial(
                ik,frames[start:stop],p[start:stop],raw.times[start:stop],history_max_age_s)
            source[start:stop]=np.where(s>=0,s+start,-1)
        target=np.arange(raw.times[0],raw.times[-1]+1e-12,interval_s)
        ix=np.unique(np.minimum(np.searchsorted(raw.times,target),len(p)-1))
        if not good[ix].any():raise ValueError('No original observations on fixed calibration quadrature')
        selected.append(ix);observations.append(p[ix]);locals_.append(q[ix]);roots.append(root[ix])
        weights.append(np.full(len(ix),1/(len(calibration)*len(ix))));seed_sources.append(source[ix])
    p=np.concatenate(observations);local=np.concatenate(locals_);root=np.concatenate(roots)
    weight=np.concatenate(weights);history=[];stable=False
    for iteration in range(maximum_iterations):
        ik=ReviewedFixedTreeIK(skeleton,owners,sites)
        status=np.empty(len(p),np.int8);prediction=np.empty_like(p)
        for start in range(0,len(p),settings['chunk_frames']):
            sl=slice(start,start+settings['chunk_frames'])
            result=ik.solve_diagnosed_batch(p[sl],local[sl],root[sl],settings,final_gradient_check=True)
            local[sl],root[sl],prediction[sl],status[sl]=result[:4]
        offsets,new_sites=calibrate_geometry(skeleton,owners,local,root,p,weight,
            initial_offsets,initial_sites,objective)
        change=max(float(np.linalg.norm(offsets-skeleton.offsets_m,axis=1).max()),
                   float(np.linalg.norm(new_sites-sites,axis=1).max()))
        error=np.linalg.norm(prediction-p,axis=-1);finite=error[np.isfinite(error)]
        history.append({'iteration':iteration+1,'geometry_change_max_m':change,
            'pose_failure_frames':int((status<=0).sum()),
            'before_geometry_update_RMS_m':float(np.sqrt(np.mean(finite**2)))})
        skeleton=FixedSkeleton(skeleton.names,skeleton.parents,offsets,skeleton.orders)
        sites=new_sites;stable=change<=geometry_stop_m
        if progress:progress(history[-1])
        if stable:break
    return skeleton,sites,{'history':history,'geometry_stable':stable,
        'original_calibration_frames':[len(r.times) for r in calibration],
        'calibration_frame_indices':[ix.tolist() for ix in selected],
        'initial_analytic_source':[s.tolist() for s in seed_sources],
        'calibration_interval_s':interval_s,'calibration_max_iterations':maximum_iterations,
        'geometry_stop_m':geometry_stop_m,'geometry_objective':objective,
        'equal_action_weighting':True,'action_weight_sums':[float(w.sum()) for w in weights],'repaired_samples_used':0,'validation_records_used':0,
        'time_grid_does_not_reduce_full_IK_or_acceptance_denominator':True,
        'initial_offsets_m':initial_offsets.tolist(),'initial_sites_m':initial_sites.tolist(),
        'anatomical_accuracy_claim':False,'k2_0_allowed':False}
