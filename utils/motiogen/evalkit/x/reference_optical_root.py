"""Optical rigid pelvis observation + remaining-coordinate full-marker IK."""
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .common import ROOT,identity,save_json,sha256
from .reference_ik import CONFIG as BASE_CONFIG,initialize_root,marker_table,read_optical,solver_for
from .storage import write_motion

CONFIG=ROOT/'config/evalkit_x_20261122/reference_optical_root.json'
ROOT_NAMES=['pelvis_tilt','pelvis_list','pelvis_rotation','pelvis_tx','pelvis_ty','pelvis_tz']


def equivalent_euler_near(angles,previous):
    angles=np.asarray(angles,float)
    if previous is None:return angles.copy()
    previous=np.asarray(previous,float);target=Rotation.from_euler('ZXY',angles).as_matrix();candidates=[]
    for values in (angles,angles+np.array([np.pi,np.pi-2*angles[1],np.pi])):
        values=values+2*np.pi*np.rint((previous-values)/(2*np.pi))
        if not np.allclose(Rotation.from_euler('ZXY',values).as_matrix(),target,atol=1e-10,rtol=0):raise ValueError('Unverified root Euler equivalence')
        candidates.append(values)
    return min(candidates,key=lambda a:float(np.sum((a-previous)**2))).copy()


def transform(body,state):
    t=body.getTransformInGround(state)
    return np.array([[t.R().get(i,j) for j in range(3)] for i in range(3)]),np.array([t.p()[i] for i in range(3)])


def fit(calibration,source_c3d,output,marker_identity=None):
    import opensim as osim
    from motiogen.evalkit.k.constraints import couplers,synchronize
    osim.Logger.removeFileSink()
    calibration,source_c3d,output=map(Path,(calibration,source_c3d,output))
    if output.exists():raise FileExistsError('Preserve free-root and optical-root reference versions')
    output.mkdir(parents=True);tick=time.monotonic();config=json.loads(CONFIG.read_text());meta=json.loads((calibration/'calibration.json').read_text())
    model_path=calibration/'calibrated_model.osim'
    if sha256(model_path)!=meta['model_sha256'] or meta['config_sha256']!=sha256(BASE_CONFIG):raise ValueError('Original static calibration changed')
    optical=read_optical(source_c3d,marker_identity);names=optical['names'];positions=optical['positions'];times=optical['times'];validity=optical['valid']
    if marker_identity is not None and json.loads(Path(marker_identity).read_text())['calibration_sha256']!=sha256(calibration/'calibration.json'):
        raise ValueError('Source marker identity was audited against a different static calibration')
    model=osim.Model(str(model_path));state=model.initSystem();coords=model.getCoordinateSet();markers=model.getMarkerSet();pelvis=model.getBodySet().get('pelvis')
    bindings=couplers(model,state)
    if any(not markers.contains(n) for n in names):raise ValueError('Optical marker not covered by static calibration')
    if any(coords.get(n).getLocked(state) for n in ROOT_NAMES):raise ValueError('Source model root is not free; cannot reinterpret its mechanics')
    with np.load(calibration/'static_calibration.npz') as d:
        for name,value in zip(d['coordinate_names'],d['coordinates_rad_m']):coords.get(str(name)).setValue(state,float(value),False)
    labels=[coords.get(i).getName() for i in range(coords.getSize())];pelvis_ids=[i for i,n in enumerate(names) if n.startswith('pelvis_')]
    q=np.full((len(times),len(labels)),np.nan);errors=np.full((len(times),len(names)),np.nan)
    cluster_errors=np.full((len(times),len(pelvis_ids)),np.nan);singular=np.full((len(times),3),np.nan);root_values=np.empty((len(times),6));previous=None
    for frame,t in enumerate(times):
        state.setTime(float(t))
        for name in ROOT_NAMES:coords.get(name).setLocked(state,False)
        synchronize(state,bindings)
        observed_ids=[i for i in pelvis_ids if validity[frame,i]]
        if len(observed_ids)<3:raise ValueError(f'Unobservable optical pelvis at source frame {frame}: fewer than three points')
        points=positions[frame,observed_ids];s=np.linalg.svd(points-points.mean(axis=0),compute_uv=False);singular[frame,:len(s)]=s
        if s[1]<=config['cluster_second_singular_relative_minimum']*s[0]:raise ValueError(f'Degenerate optical pelvis at source frame {frame}')
        initialize_root(model,state,names,positions[frame]);model.realizePosition(state);rotation,origin=transform(pelvis,state)
        canonical_angles=np.array([coords.get(n).getValue(state) for n in ROOT_NAMES[:3]])
        angles=equivalent_euler_near(canonical_angles,previous)
        for name,value in zip(ROOT_NAMES[:3],angles):coords.get(name).setValue(state,float(value),False)
        model.realizePosition(state);check_r,check_p=transform(pelvis,state)
        if not np.allclose(check_r,rotation,rtol=0,atol=config['FK_equivalence_tolerance']) or not np.allclose(check_p,origin,rtol=0,atol=config['FK_equivalence_tolerance']):raise ValueError('OpenSim root chart change is not physically equivalent')
        # Source yaw is clamped to its canonical [-pi, pi] chart. An equivalent
        # continuous export angle can lie outside that numerical chart. Keep
        # the source canonical representation during IK; unwrap only the output
        # after the physical FK equivalence above has been verified.
        for name,value in zip(ROOT_NAMES[:3],canonical_angles):coords.get(name).setValue(state,float(value),False)
        model.realizePosition(state)
        root_values[frame]=[coords.get(n).getValue(state) for n in ROOT_NAMES];previous=angles
        for k,i in enumerate(pelvis_ids):
            if validity[frame,i]:
                p=markers.get(names[i]).getLocationInGround(state);cluster_errors[frame,k]=np.linalg.norm(np.array([p[j] for j in range(3)])-positions[frame,i])
        for name in ROOT_NAMES:coords.get(name).setLocked(state,True)
        synchronize(state,bindings)
        table=marker_table([t],names,positions[frame:frame+1]);solver,keepalive=solver_for(model,table,names,validity[frame])
        try:solver.assemble(state)
        except Exception as exc:
            save_json(output/'assembly_failure.json',dict(frame=frame,time_s=float(t),root_values=root_values[frame].tolist(),
                coordinate_values={n:coords.get(n).getValue(state) for n in labels},
                coupled_coordinate_errors={dep.getName():float(dep.getValue(state)-function.calcValue(osim.Vector([v.getValue(state) for v in independents]))) for dep,independents,function in bindings},
                error=type(exc).__name__+': '+str(exc)))
            raise RuntimeError(f'Optical-root IK assembly failed at source frame {frame}: {exc}') from exc
        if not np.allclose(root_values[frame],[coords.get(n).getValue(state) for n in ROOT_NAMES],atol=config['FK_equivalence_tolerance'],rtol=0):raise ValueError('IK changed a supplied optical root observation')
        q[frame]=[coords.get(n).getValue(state) for n in labels]
        for name,value in zip(ROOT_NAMES[:3],angles):q[frame,labels.index(name)]=value
        for i in np.flatnonzero(validity[frame]):errors[frame,i]=solver.computeCurrentMarkerError(names[i])
        if frame%100==0:save_json(output/'progress.json',dict(completed_frames=frame+1,total_frames=len(times),elapsed_s=time.monotonic()-tick,reference_qualification=False,no_force_channels_used=True,root_policy='optical_cluster'))
    write_motion(output/'kinematics_raw.mot',times,labels,q)
    np.savez_compressed(output/'optical_reference_audit.npz',times=times,names=np.array(names),observed=positions,marker_valid=validity,marker_error_m=errors,coordinate_names=np.array(labels),coordinates_rad_m=q)
    np.savez_compressed(output/'optical_root_audit.npz',times=times,root_coordinate_names=np.array(ROOT_NAMES),root_coordinates_rad_m=root_values,
        exported_root_coordinates_rad_m=q[:,[labels.index(n) for n in ROOT_NAMES]],
        pelvis_marker_names=np.array([names[i] for i in pelvis_ids]),cluster_error_m=cluster_errors,cluster_singular_values_m=singular)
    head=np.array([n in json.loads(BASE_CONFIG.read_text())['head_optical_markers'] for n in names])
    def rms(mask):return float(np.sqrt(np.nanmean(errors[:,mask]**2)))
    result=dict(status='optical_root_independent_ik_diagnostic_not_qualified',source=optical['source'],source_sha256=optical['source_sha256'],calibration=str(calibration),
        calibration_sha256=sha256(calibration/'calibration.json'),model_sha256=sha256(model_path),motion_sha256=sha256(output/'kinematics_raw.mot'),frames=len(times),optical_markers=len(names),auxiliary_midpoints=optical['auxiliary'],
        physical_clock=dict(first_frame_index=optical['first_frame_index'],rate_hz=optical['rate_hz'],origin='source acquisition frame counter'),
        all_marker_rms_m=rms(np.ones(len(names),bool)),body_marker_rms_m=rms(~head),head_in_torso_marker_rms_m=rms(head),maximum_marker_error_m=float(np.nanmax(errors)),missing_marker_samples=int((~validity).sum()),
        root_pose_policy='optical_cluster',root_cluster_rms_m=float(np.sqrt(np.nanmean(cluster_errors**2))),root_cluster_audit_sha256=sha256(output/'optical_root_audit.npz'),
        solver='Optical rigid-pelvis observation held for one-frame full-valid-marker IK assembly; previous remaining-joint pose only initial guess; equal original marker weights',
        filtering='raw optical-root IK; existing 30 Hz reference process is a separate step',head_in_torso=True,no_force_read=True,no_K_fit=True,no_inertial_or_scale_fit=True,
        temporary_root_locks_not_exported=True,mechanical_model_unchanged=True,formal_qualification=False,config_sha256=sha256(CONFIG),base_calibration_config_sha256=sha256(BASE_CONFIG),identity=identity(),elapsed_s=time.monotonic()-tick)
    if optical.get('marker_identity_correction'):result['marker_identity_correction']=optical['marker_identity_correction']
    save_json(output/'reference.json',result);return result
