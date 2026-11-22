"""Auditable fixed-model reference processing before any X prediction score."""
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter,sosfiltfilt

from .common import ROOT,identity,save_json,sha256
from .opensim_io import reference_kinematics
from .storage import read_text,write_motion

CONFIG=ROOT/'config/evalkit_x_20261122/reference_processing.json'


def process(reference_ik,output):
    import opensim as osim
    osim.Logger.removeFileSink()
    reference_ik,output=map(Path,(reference_ik,output))
    if output.exists():raise FileExistsError('Preserve reference processing versions')
    output.mkdir(parents=True);source=json.loads((reference_ik/'reference.json').read_text());calibration=Path(source['calibration'])
    model_path=calibration/'calibrated_model.osim';motion=reference_ik/'kinematics_raw.mot'
    if source['motion_sha256']!=sha256(motion) or source['model_sha256']!=sha256(model_path):raise ValueError('Fixed reference inputs changed')
    config=json.loads(CONFIG.read_text());times,labels,q,header=read_text(motion.read_text())
    if header['inDegrees']!='no':raise ValueError('Independent IK must be SI radians/metres')
    dt=np.diff(times);rate=1/np.median(dt)
    if not np.allclose(dt,dt[0],rtol=1e-7,atol=1e-10):raise ValueError('Explicit resampling protocol required for a nonuniform reference clock')
    model=osim.Model(str(model_path));state=model.initSystem();coords=model.getCoordinateSet()
    dependencies=set()
    for i in range(model.getConstraintSet().getSize()):
        constraint=osim.CoordinateCouplerConstraint.safeDownCast(model.getConstraintSet().get(i))
        if constraint is None:raise ValueError('Only declared source coordinate couplers are supported')
        dependencies.add(constraint.getDependentCoordinateName())
    sos=butter(config['order'],config['cutoff_hz'],fs=rate,output='sos');processed=q.copy();filtered=[]
    for i,name in enumerate(labels):
        coordinate=coords.get(name)
        if coordinate.getLocked(state) or name in dependencies:continue
        if coordinate.getMotionType()==1 and np.max(np.abs(np.diff(q[:,i])))>np.pi:
            raise ValueError('Reference rotational branch requires a separately verified FK-equivalent unwrap: '+name)
        processed[:,i]=sosfiltfilt(sos,q[:,i],padtype='odd');filtered.append(name)
    intermediate=output/'independent_coordinates_filtered.mot';write_motion(intermediate,times,labels,processed)
    # Recompute dependent coordinates from the model couplers after filtering;
    # independently filtering a polynomially coupled coordinate is inconsistent.
    k=reference_kinematics(model_path,intermediate)
    resolved=output/'kinematics.mot';write_motion(resolved,times,k['coordinate_names'].tolist(),k['resolved_coordinates_rad_m'])
    np.savez_compressed(output/'reference_kinematics.npz',**k)
    stem=Path(source['source']).stem;subject,original=stem.split('_',1)
    anthro_path=ROOT/'config/evalkit_x_20261122/han_anthropometry.json';anthro=json.loads(anthro_path.read_text())
    if subject not in anthro['subjects']:raise ValueError('Independent recorded anthropometry missing')
    values=anthro['subjects'][subject];original_id=subject+':'+original
    # All 27 verified source export variants share original-record identity.
    # Prior receipts retain their historical seven-alias map unchanged.
    alias_path=ROOT/'config/evalkit_x_20261122/han_original_aliases_v2.json'
    aliases=json.loads(alias_path.read_text())['aliases']
    model_mass=float(k['masses'].sum());bw=values['mass_kg']*9.80665
    result=dict(qualification='diagnostic_only_pending_reference_contact_and_bandwidth_qualification',dataset='han',subject=subject,
        segment_id='reconstructed:'+original_id,original_id=aliases.get(original_id,original_id),source_original_id=original_id,
        identity_aliases_sha256=sha256(alias_path),
        source=source['source'],source_sha256=source['source_sha256'],model=str(model_path),model_sha256=sha256(model_path),
        reference_ik=str(reference_ik),reference_ik_receipt_sha256=sha256(reference_ik/'reference.json'),
        arrays_sha256=sha256(output/'reference_kinematics.npz'),motion_sha256=sha256(resolved),
        physical_clock_evidence=source['physical_clock'],processing_history=[source['solver'],config],
        height_m=values['height_m'],subject_mass_kg=values['mass_kg'],bw_N=bw,bw_evidence=anthro['source'],anthropometry_sha256=sha256(anthro_path),
        model_mass_kg=model_mass,model_mass_is_not_bw_normalizer=True,filtered_independent_coordinates=filtered,
        dependent_coordinates_recomputed=sorted(dependencies),no_time_shift_search=True,no_force_or_inertial_fit=True,
        common_score_bandwidth_status='not frozen; reference smoothing is not a selected scoring cutoff',head_in_torso=True,
        source_body_marker_rms_m=source['body_marker_rms_m'],source_head_marker_rms_m=source['head_in_torso_marker_rms_m'],
        config_sha256=sha256(CONFIG),identity=identity())
    result['root_pose_policy']=source.get('root_pose_policy','free_full_marker_ik')
    if source.get('root_cluster_audit_sha256'):
        result.update(root_cluster_audit_sha256=source['root_cluster_audit_sha256'],raw_root_cluster_rms_m=source['root_cluster_rms_m'],temporary_root_locks_not_exported=True)
    save_json(output/'reference_kinematics.json',result);return result
