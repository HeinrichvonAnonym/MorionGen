"""AddBiomechanics source export, run in the existing Nimble environment.

    Only provided kinematic passes are exported. No K, IK or force optimization.
    B3D original-clock placeholders are preserved and explicitly block qualification.
"""
import re
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np

from .common import ROOT, save_json, sha256
from .wrench import WrenchSeries
from .storage import write_motion


def export_model(path,destination):
    """Provided pre-dynamics model only; no motion/force fitting or force read."""
    import nimblephysics as nimble
    path,destination=map(Path,(path,destination))
    if destination.exists():raise FileExistsError('Preserve provided model exports')
    destination.mkdir(parents=True);source=nimble.biomechanics.SubjectOnDisk(str(path))
    if str(source.getProcessingPassType(0)).split('.')[-1]!='KINEMATICS':
        raise ValueError('Expected a primary source KINEMATICS model')
    target=destination/'provided_kinematic_model.osim';target.write_text(source.getOpensimFileText(0))
    result=dict(source=str(path),source_sha256=sha256(path),pass_index=0,pass_type='KINEMATICS',
        model=str(target),model_sha256=sha256(target),no_force_read_or_fit=True,no_K_fit=True)
    save_json(destination/'provided_model.json',result);return result


def inventory(root, destination):
    import nimblephysics as nimble
    root = Path(root); rows = []; files = []
    aliases_path = ROOT/'config/evalkit_x_20261122/han_original_aliases.json'
    aliases = json.loads(aliases_path.read_text())['aliases']
    for path in sorted(root.glob('**/With_Arm/Han2023_Formatted_With_Arm/**/*.b3d')):
        subject = re.search(r'(s\d{3})_split', str(path)).group(1)
        record = dict(path=str(path.relative_to(root)), bytes=path.stat().st_size, sha256=sha256(path))
        if not path.stat().st_size:
            record['status'] = 'empty_source_file'; files.append(record); continue
        source = nimble.biomechanics.SubjectOnDisk(str(path))
        for trial in range(source.getNumTrials()):
            name = source.getTrialName(trial); original = source.getTrialOriginalName(trial)
            action = re.sub(r'^\d+_', '', original); action = re.sub(r'_\d+(?:_full)?$', '', action)
            source_id = subject+':'+original
            rows.append(dict(segment_id=subject+':'+name, original_id=aliases.get(source_id, source_id), source_original_id=source_id, dataset='han',
                subject=subject, action=action, condition='source_condition_pending_audit', file=record['path'], trial=trial,
                frames=source.getTrialLength(trial), supplied_dt=source.getTrialTimestep(trial),
                eligibility='pending_source_audit', reason='clock, per-body assignment and contact coverage not certified'))
        record['trials'] = source.getNumTrials(); files.append(record)
    result = dict(dataset='Han2023', role='development', files=files, inventory=rows,
                  original_records=len(set(r['original_id'] for r in rows)), segments=len(rows),
                  identity_aliases_sha256=sha256(aliases_path), source_original_name_count=len(set(r['source_original_id'] for r in rows)),
                  history='All seven subjects exposed in previous experiments; no blind holdout claim')
    save_json(destination, result); return result


def raw_inventory(root,b3d_inventory,destination):
    """Full raw candidate universe, including records missing a provided reference."""
    from .c3d_audit import audit
    root=Path(root);destination=Path(destination)
    source=audit(root,destination.with_name(destination.stem+'_sensor_audit.json'),'han_raw')
    aliases=json.loads((ROOT/'config/evalkit_x_20261122/han_original_aliases.json').read_text())['aliases']
    converted=json.loads(Path(b3d_inventory).read_text());references={}
    for row in converted['inventory']:references.setdefault(row['original_id'],[]).append(row['segment_id'])
    rows=[]
    for raw in source['records']:
        subject,name=raw['original_id'].split('_',1);source_id=subject+':'+name;original=aliases.get(source_id,source_id)
        action=re.sub(r'^\d+_','',name);action=re.sub(r'_\d+(?:_full)?$','',action)
        rows.append(dict(dataset='han',subject=subject,original_id=original,source_original_id=source_id,
            segment_id='raw:'+raw['original_id'],source_file=raw['file'],source_sha256=raw['sha256'],
            action=action,condition='source_condition_pending_audit',eligibility='pending_source_gt_qualification',
            reason='All active contacts and per-body GT coverage need source evidence; reference availability is not an exclusion criterion',
            provided_reference_segments=references.get(original,[]),
            reference_state='provided_reference_candidate' if original in references else 'independent_reference_construction_required',
            source_measurement_status=raw.get('source_measurement_status','source_read_failure')))
    originals=set(r['original_id'] for r in rows)
    result=dict(dataset='han',source_c3d_files=len(rows),original_candidates=len(originals),
        provided_b3d_reference_originals=len(originals & references.keys()),
        missing_provided_reference_originals=sorted(originals-references.keys()),
        formal_denominator_status='not_frozen; source-qualified records with reference/export/solve failures must remain in the denominator',inventory=rows)
    save_json(destination,result);return result


def export_trial(path, trial, destination, pass_index=0, processing_audit=None):
    import nimblephysics as nimble
    started = time.monotonic(); path = Path(path); destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):raise FileExistsError('Preserve source export versions; choose a new directory')
    destination.mkdir(parents=True, exist_ok=True)
    source = nimble.biomechanics.SubjectOnDisk(str(path))
    pass_type=str(source.getProcessingPassType(pass_index)).split('.')[-1]
    if pass_type not in ('KINEMATICS','LOW_PASS_FILTER'):
        raise ValueError('Primary baseline cannot use dynamics-optimized passes')
    history=None
    if pass_type=='LOW_PASS_FILTER':
        if processing_audit is None:raise ValueError('Filtered reference needs the source processing header audit')
        history=json.loads(Path(processing_audit).read_text())
        if history['source_sha256']!=sha256(path):raise ValueError('Processing receipt/source mismatch')
        p=history['trials'][trial]['passes'][pass_index]
        if p.get('type')!=2 or not 0<p.get('lowpass_cutoff_frequency',0)<.5/source.getTrialTimestep(trial) or not 0<p.get('lowpass_filter_order',0)<=12:
            raise ValueError('Invalid or missing source filter metadata')
    frames = source.readFrames(trial, 0, source.getTrialLength(trial), includeSensorData=True, includeProcessingPasses=True)
    dt = source.getTrialTimestep(trial); times = np.arange(len(frames)) * dt
    model = destination/'source_kinematic_model.osim'; model.write_text(source.getOpensimFileText(pass_index))
    skeleton = source.readSkel(pass_index, ignoreGeometry=True)
    poses = np.stack([f.processingPasses[pass_index].pos for f in frames], axis=1)
    # saveMot uses C++ stream default precision (6 significant digits). The source
    # implementation writes the same named DOF values; preserve all double digits.
    write_motion(destination/'source_kinematics.mot', times,
                 [skeleton.getDofByIndex(i).getName().strip() for i in range(skeleton.getNumDofs())], poses.T)
    names = [skeleton.getBodyNode(i).getName() for i in range(skeleton.getNumBodyNodes())]
    coms = []; origins = []; rotations = []
    for pose in poses.T:
        skeleton.setPositions(pose)
        coms.append([skeleton.getBodyNode(n).getCOM() for n in names])
        origins.append([skeleton.getBodyNode(n).getWorldTransform().translation() for n in names])
        rotations.append([skeleton.getBodyNode(n).getWorldTransform().rotation() for n in names])
    np.savez_compressed(destination/'source_fk.npz', centers=np.asarray(coms), origins=np.asarray(origins),
                        rotations=np.asarray(rotations), body_names=np.asarray(names), times=times)
    # Keep raw plates separately. These may not be assigned to a single foot.
    np.savez_compressed(destination/'raw_plates.npz', times=times,
        force=np.array([f.rawForcePlateForces for f in frames]), cop=np.array([f.rawForcePlateCenterOfPressures for f in frames]),
        torque=np.array([f.rawForcePlateTorques for f in frames]))
    observations=[dict(f.markerObservations) for f in frames]
    marker_names=sorted(set().union(*(o.keys() for o in observations)))
    markers=np.array([[o.get(n,np.full(3,np.nan)) for n in marker_names] for o in observations])
    np.savez_compressed(destination/'source_markers.npz', times=times, names=np.array(marker_names), positions=markers)
    bodies = source.getGroundForceBodies(); nf = len(bodies)
    force = np.stack([f.processingPasses[pass_index].groundContactForce for f in frames]).reshape(len(frames), nf, 3)
    cop = np.stack([f.processingPasses[pass_index].groundContactCenterOfPressure for f in frames]).reshape(len(frames), nf, 3)
    torque = np.stack([f.processingPasses[pass_index].groundContactTorque for f in frames]).reshape(len(frames), nf, 3)
    contacts = [dict(id=b, body=b, support='source_force_plates', kind='foot',
                     assignment_evidence='upstream AddBiomechanics per-body assignment; not independently certified',
                     plane_point_m=[0.,0.,0.], plane_normal=[0.,1.,0.]) for b in bodies]
    measured = np.ones((len(times), nf), bool)
    loaded = force[..., 1] >= .05*source.getMassKg()*9.80665
    # These values remain explicitly upstream-processed, not raw per-foot GT.
    series = WrenchSeries(times, force, torque, cop, measured, measured, contacts,
             dict(layer='upstream_processed_per_body', qualification='diagnostic_only_pending_raw_source_audit',
                  body_gt_certified=False,
                  validity_semantics='availability of the numeric upstream allocation, not independently certified per-body measurement coverage',
                  source_model_pass=pass_index, time_basis='B3D supplied local segment dt; original offset unresolved'),
             cop.copy(), torque.copy(), loaded, loaded)
    series.save(destination/'upstream_body_loads.npz')
    trial_header = source.getHeaderProto().getTrials()[trial]
    missing = [str(f.missingGRFReason) for f in frames]
    receipt = dict(source=str(path), source_sha256=sha256(path), trial=trial, name=source.getTrialName(trial),
        original_name=source.getTrialOriginalName(trial), supplied_dt=dt, times_scope='local segment only',
        original_start_frame=trial_header.getOriginalTrialStartFrame(), original_end_frame=trial_header.getOriginalTrialEndFrame(),
        original_start_time=trial_header.getOriginalTrialStartTime(), original_end_time=trial_header.getOriginalTrialEndTime(),
        zero_provenance_is_placeholder=True, source_missing_grf_reasons=missing, header_mass_kg=source.getMassKg(),
        model_body_mass_kg=sum(float(b.findtext('mass')) for b in ET.fromstring(model.read_text()).findall('.//BodySet/objects/Body')),
        pass_types=[str(source.getProcessingPassType(i)) for i in range(source.getNumProcessingPasses())],
        coordinate_export_precision='17 significant digits, unchanged named source DOFs in radians/metres',
        reference_processing_pass=pass_index,reference_processing_type=pass_type,
        source_processing_metadata=history['trials'][trial]['passes'][pass_index] if history else None,
        formal_qualification=False, blockers=['original physical clock not recovered', 'raw foot/plate assignment not certified',
            'source processing bandwidth not fully audited', 'supplied contact support regions not yet certified'],
        elapsed_s=time.monotonic()-started)
    save_json(destination/'source.receipt.json', receipt); return receipt
