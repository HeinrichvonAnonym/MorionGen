"""Export an optical root-only counterfactual before remaining-joint refitting."""
import json
from pathlib import Path
import time
import numpy as np
from scipy.spatial.transform import Rotation

from .common import ROOT,save_json,sha256,stamp,identity
from .reference_optical_root import ROOT_NAMES,equivalent_euler_near,transform
from .storage import read_text,write_motion
from .temporal_fk import OpticalModel


def verify_refit(input_root,refit,output):
    """Verify stage separation and publish a correctly labelled child receipt.

    Raw optimizer receipts remain untouched. Inherited root-only provenance must
    not imply that remaining coordinates stayed fixed after their refitting.
    """
    import shutil
    input_root,refit,output=map(Path,(input_root,refit,output))
    if output.exists():raise FileExistsError('Preserve reference-stage verification versions')
    source=json.loads((input_root/'reference.json').read_text());meta=json.loads((refit/'reference.json').read_text());reg=json.loads((refit/'registration.json').read_text())
    if reg['input_reference_receipt_sha256']!=sha256(input_root/'reference.json')or source['source_sha256']!=meta['source_sha256']or source['model_sha256']!=meta['model_sha256']:raise ValueError('Root construction and remaining-joint refit identity differs')
    if not meta['optimizer_success']:raise ValueError('Remaining-joint refit has not reached its registered stopping condition')
    if meta['root_pose_policy']!='optical_uncertainty_trajectory_temporal_remaining_joints':raise ValueError('Unregistered root/refit stage')
    with np.load(input_root/'optical_reference_audit.npz')as a,np.load(refit/'optical_reference_audit.npz')as b:
        if not np.array_equal(a['times'],b['times'])or not np.array_equal(a['names'],b['names'])or not np.array_equal(a['observed'],b['observed'],equal_nan=True)or not np.array_equal(a['coordinate_names'],b['coordinate_names']):raise ValueError('Remaining-joint refit changed source observations or physical clock')
        labels=a['coordinate_names'].tolist();root=[labels.index(n)for n in ROOT_NAMES];other=[i for i in range(len(labels))if i not in root]
        if not np.allclose(a['coordinates_rad_m'][:,root],b['coordinates_rad_m'][:,root],atol=1e-12,rtol=0):raise ValueError('Remaining-joint IK altered the independently selected root')
        delta=float(np.max(abs(a['coordinates_rad_m'][:,other]-b['coordinates_rad_m'][:,other])))
    output.mkdir(parents=True)
    for p in refit.iterdir():
        if p.is_file()and p.name!='reference.json':shutil.copy2(p,output/p.name)
    corrected=dict(meta);corrected.pop('root_only_remaining_coordinates_unchanged',None)
    corrected.update(status='optical_root_and_remaining_joint_refit_diagnostic_not_qualified',remaining_joint_refit_performed=True,
        root_trajectory_held_unchanged_during_joint_refit=True,remaining_coordinate_maximum_change_rad_m=delta,
        verified_refit_source=str(refit),verified_refit_source_receipt_sha256=sha256(refit/'reference.json'),formal_qualification=False)
    save_json(output/'reference.json',corrected)
    receipt=dict(time=stamp(),input_root_receipt_sha256=sha256(input_root/'reference.json'),refit_receipt_sha256=sha256(refit/'reference.json'),
        no_physical_motion_or_model_changed_by_verification=True,root_held_exact=True,all_source_observations_preserved=True,
        inherited_root_only_label_removed=True,remaining_coordinate_maximum_change_rad_m=delta,implementation_sha256=sha256(Path(__file__)),formal_qualification=False)
    save_json(output/'refit_stage_verification.json',receipt);return receipt


def export(input_ik,optical_fit,output):
    import opensim as osim
    osim.Logger.removeFileSink();input_ik,optical_fit,output=map(Path,(input_ik,optical_fit,output));tick=time.monotonic()
    if output.exists():raise FileExistsError('Preserve fixed-root references and root-only controls')
    meta=json.loads((input_ik/'reference.json').read_text());cv=json.loads((optical_fit/'optical_cv.json').read_text());reg=json.loads((optical_fit/'registration.json').read_text())
    if reg['input_receipt_sha256']!=sha256(input_ik/'reference.json')or reg['optical_arrays_sha256']!=sha256(input_ik/'optical_reference_audit.npz')or cv['arrays_sha256']!=sha256(optical_fit/'root_optical_fit.npz'):raise ValueError('Selected optical root inputs changed')
    if not cv['final_uncertainty_budget_pass']:raise ValueError('Selected optical trajectory failed full-marker uncertainty budget; do not silently choose a different tau')
    calibration=Path(meta['calibration']);model_path=calibration/'calibrated_model.osim'
    if sha256(model_path)!=meta['model_sha256']:raise ValueError('Original model changed')
    times,labels,q,header=read_text((input_ik/'kinematics_raw.mot').read_text())
    if header.get('inDegrees')!='no':raise ValueError('Root control requires SI coordinates')
    with np.load(optical_fit/'root_optical_fit.npz')as d:
        if not np.array_equal(times,d['times']):raise ValueError('Root trajectory cannot change the physical clock')
        desired_r=d['rotations'];desired_p=d['origins'];root_names=d['marker_names'].tolist()
    with np.load(input_ik/'optical_reference_audit.npz')as d:names=d['names'].tolist();observed=d['observed']
    model=OpticalModel(model_path,names,['pelvis'],labels,q.copy());coords=model.coords;state=model.state;pelvis=model.model.getBodySet().get('pelvis')
    for name in ROOT_NAMES:coords.get(name).setValue(state,0.,False)
    model.model.realizePosition(state);zero_r,zero_p=transform(pelvis,state)
    if not np.allclose(zero_r,np.eye(3),atol=1e-10,rtol=0):raise ValueError('Unregistered root rotation offset; no guessed Euler convention')
    for axis,name in enumerate(ROOT_NAMES[3:]):
        coords.get(name).setValue(state,1.,False);model.model.realizePosition(state);r,p=transform(pelvis,state)
        if not np.allclose(p-zero_p,np.eye(3)[axis],atol=1e-10,rtol=0):raise ValueError('Unregistered root translation axes')
        coords.get(name).setValue(state,0.,False)
    columns=[labels.index(n)for n in ROOT_NAMES];nonroot=[i for i in range(len(labels))if i not in columns];old_q=q.copy();previous=q[0,columns[:3]]
    canonical=Rotation.from_matrix(desired_r).as_euler('ZXY')
    for i,angles in enumerate(canonical):
        angles=equivalent_euler_near(angles,previous);q[i,columns[:3]]=angles;q[i,columns[3:]]=desired_p[i]-zero_p;previous=angles
    model.seed=q.copy();errors=[];all_rotations=[]
    for i in range(len(times)):
        r,p=model.full_body_values(i,q[i,model.cols]);b=model.body_names.index('pelvis')
        if not np.allclose(r[b],desired_r[i],rtol=0,atol=1e-8)or not np.allclose(p[b],desired_p[i],rtol=0,atol=1e-8):raise ValueError('Root pose export failed original-model FK verification')
        positions=np.einsum('mij,mj->mi',r[model.marker_bodies],model.marker_points)+p[model.marker_bodies]
        errors.append(np.linalg.norm(positions-observed[i],axis=1));all_rotations.append(r)
        q[i]=[coords.get(n).getValue(state)for n in labels]
    if not np.allclose(q[:,nonroot],old_q[:,nonroot],atol=1e-12,rtol=0):raise ValueError('Root-only attribution unexpectedly changed remaining coordinates')
    errors=np.array(errors);all_rotations=np.array(all_rotations);head=np.array([n.startswith('head_')for n in names]);root_ids=[names.index(n)for n in root_names]
    output.mkdir(parents=True);write_motion(output/'kinematics_raw.mot',times,labels,q)
    np.savez_compressed(output/'optical_reference_audit.npz',times=times,names=np.array(names),observed=observed,marker_valid=np.isfinite(observed).all(-1),marker_error_m=errors,coordinate_names=np.array(labels),coordinates_rad_m=q)
    with np.load(input_ik/'optical_root_audit.npz')as d:
        root_data={k:d[k]for k in d.files}
    root_data.update(raw_observed_root_coordinates_rad_m=root_data['exported_root_coordinates_rad_m'].copy(),raw_observed_cluster_error_m=root_data['cluster_error_m'].copy(),
        root_coordinates_rad_m=q[:,columns],exported_root_coordinates_rad_m=q[:,columns],cluster_error_m=errors[:,root_ids])
    np.savez_compressed(output/'optical_root_audit.npz',**root_data)
    np.savez_compressed(output/'root_counterfactual_body_rotations.npz',times=times,body_names=np.array(model.body_names),rotations=all_rotations)
    remove={'nfev','njev','optimality','initial_costs','final_costs','temporal_registration_sha256','temporal_config_sha256','maximum_observed_body_rotation_step_rad'}
    retained={k:v for k,v in meta.items()if k not in remove and not k.startswith('optimizer_')}
    steps=np.arccos(np.clip((np.trace(np.swapaxes(all_rotations[:-1],-1,-2)@all_rotations[1:],axis1=-2,axis2=-1)-1)/2,-1,1))
    result=dict(retained,status='optical_root_only_attribution_control_not_qualified',root_pose_policy='optical_uncertainty_trajectory',
        source_previous_ik=str(input_ik),source_previous_receipt_sha256=sha256(input_ik/'reference.json'),motion_sha256=sha256(output/'kinematics_raw.mot'),
        root_trajectory_fit=str(optical_fit),root_trajectory_cv_sha256=sha256(optical_fit/'optical_cv.json'),root_trajectory_config_sha256=reg['config_sha256'],
        root_trajectory_selected_tau_s=cv['selected_tau_s'],root_only_remaining_coordinates_unchanged=True,original_model_root_FK_verified_all_frames=True,
        config_sha256=reg['config_sha256'],source_previous_config_sha256=meta['config_sha256'],maximum_all_body_rotation_step_rad=float(steps.max()),all_body_rotation_count=len(model.body_names),
        solver='Optical whole-marker-held-out root curve; remaining coordinates retained solely as a root-only attribution control',
        filtering='Root curve from optical CV; no change to separate 30 Hz reference or common force processing',
        all_marker_rms_m=float(np.sqrt(np.nanmean(errors**2))),body_marker_rms_m=float(np.sqrt(np.nanmean(errors[:,~head]**2))),
        head_in_torso_marker_rms_m=float(np.sqrt(np.nanmean(errors[:,head]**2))),maximum_marker_error_m=float(np.nanmax(errors)),
        root_cluster_rms_m=float(np.sqrt(np.nanmean(errors[:,root_ids]**2))),root_cluster_audit_sha256=sha256(output/'optical_root_audit.npz'),
        no_force_read=True,no_K_fit=True,no_inertial_or_scale_fit=True,mechanical_model_unchanged=True,formal_qualification=False,elapsed_s=time.monotonic()-tick,
        identity=identity(),source_previous_identity=meta.get('identity'))
    save_json(output/'reference.json',result);save_json(output/'root_export_registration.json',dict(time=stamp(),input_receipt_sha256=sha256(input_ik/'reference.json'),
        optical_cv_sha256=sha256(optical_fit/'optical_cv.json'),implementation_sha256=sha256(Path(__file__)),original_model_sha256=meta['model_sha256'],no_force_or_X_error_read=True))
    return result
