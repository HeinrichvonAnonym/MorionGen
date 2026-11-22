"""Source optical markers -> static placement -> fixed-model IK, without K/X.

Only optical points enter the reconstruction; force-platform extraction is off.
Segment dimensions, inertia, joints, coordinate
ranges and constraints remain those of the provided pre-dynamics model.
"""
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import ezc3d
import numpy as np
from scipy.spatial.transform import Rotation

from .common import ROOT,identity,save_json,sha256
from .storage import write_motion

CONFIG=ROOT/'config/evalkit_x_20261122/reference_ik.json'


def read_point_measurements(path):
    """Point channels before virtual-marker interpretation; no force extraction."""
    path=Path(path);c=ezc3d.c3d(str(path));point=c['parameters']['POINT'];units=point['UNITS']['value'][0].lower()
    if units not in ('mm','m'):raise ValueError('Optical units must be declared')
    names=[n.removeprefix('QTMMod_') for n in point['LABELS']['value']]
    if len(set(names))!=len(names) or len(names)<3:raise ValueError('Missing or duplicate source marker identities')
    positions=c['data']['points'][:3].transpose(2,1,0)*(.001 if units=='mm' else 1.)
    valid=(c['data']['points'][3].T>=0)&np.isfinite(positions).all(axis=2);positions[~valid]=np.nan
    config=json.loads(CONFIG.read_text());rotation=np.array(config['lab_to_model_rotation'])
    positions=positions@rotation.T
    rate=float(point['RATE']['value'][0]);first=int(c['header']['points']['first_frame'])
    times=(first+np.arange(len(positions)))/rate
    return dict(times=times,positions=positions,valid=valid,names=names,source_sha256=sha256(path),source=str(path),
                rate_hz=rate,first_frame_index=first,frame='source lab transformed by declared proper rotation; no load alignment')


def read_optical(path,marker_identity=None):
    """Read optical points, with an optional source-audited whole-record mapping."""
    raw=read_point_measurements(path);names=raw['names'];positions=raw['positions'];valid=raw['valid'];config=json.loads(CONFIG.read_text());correction=None
    if marker_identity is not None:
        correction=json.loads(Path(marker_identity).read_text())
        if correction.get('status')!='constant_head_permutation_verified' or correction['source_sha256']!=raw['source_sha256'] or correction.get('no_force_or_prediction_read')is not True:
            raise ValueError('Only independently verified, source-bound whole-record identity correction is allowed')
        from .marker_identity import apply_mapping
        positions,valid=apply_mapping(names,positions,valid,correction['source_name_for_reference_name'])
    auxiliary=[]
    for name,parents in config['derived_midpoint_markers'].items():
        if name not in names:continue
        if not all(p in names for p in parents):raise ValueError('Cannot verify source auxiliary marker: '+name)
        index=names.index(name);parent_indices=[names.index(p) for p in parents]
        usable=valid[:,index]&valid[:,parent_indices].all(axis=1)
        if not usable.any():raise ValueError('No optical evidence for auxiliary marker identity: '+name)
        error=np.linalg.norm(positions[usable,index]-positions[usable][:,parent_indices].mean(axis=1),axis=1)
        if error.max()>config['midpoint_identity_tolerance_m']:raise ValueError('Expected source midpoint identity changed: '+name)
        auxiliary.append(dict(name=name,parents=parents,max_identity_error_m=float(error.max())))
    optical=[i for i,n in enumerate(names) if n not in {a['name'] for a in auxiliary}]
    result=dict(raw,positions=positions[:,optical],valid=valid[:,optical],names=[names[i] for i in optical],auxiliary=auxiliary)
    if correction is not None:result['marker_identity_correction']=dict(path=str(marker_identity),sha256=sha256(marker_identity),mapping=correction['source_name_for_reference_name'])
    return result


def marker_table(times,names,positions):
    import opensim as osim
    table=osim.TimeSeriesTableVec3();table.setColumnLabels(names)
    for t,p in zip(times,positions):
        row=osim.RowVectorVec3(len(names))
        for i,value in enumerate(p):row[i]=osim.Vec3(*value)
        table.appendRow(float(t),row)
    table.addTableMetaDataString('Units','m')
    return table


def invariant_model_parameters(path):
    """Marker placement may change only MarkerSet, not the mechanical model."""
    root=ET.parse(path).find('Model');fields={}
    for name in ['BodySet','JointSet','ConstraintSet','ForceSet','gravity']:
        node=root.find(name)
        if node is not None:
            def semantic(n):return (n.tag,tuple(sorted(n.attrib.items())),(n.text or '').strip(),tuple(semantic(c) for c in n))
            fields[name]=semantic(node)
    return fields


def canonicalize_markers(model):
    config=json.loads(CONFIG.read_text());markers=model.updMarkerSet()
    for old,new in config['source_marker_aliases'].items():
        if markers.contains(old):
            if markers.contains(new):raise ValueError('Source marker alias collides: '+new)
            markers.get(old).setName(new)
    model.finalizeConnections()


def initialize_root(model,state,names,observed):
    """Rigid pelvis-marker alignment is an optical-only initial guess for IK."""
    import opensim as osim
    markers=model.getMarkerSet();coords=model.getCoordinateSet()
    pelvis=[n for n in names if n.startswith('pelvis_') and markers.contains(n) and np.isfinite(observed[names.index(n)]).all()]
    if len(pelvis)<3:raise ValueError('Need at least three observed pelvis markers to initialize the fixed model')
    model.realizePosition(state)
    a=np.array([[markers.get(n).getLocationInGround(state)[i] for i in range(3)] for n in pelvis])
    b=np.array([observed[names.index(n)] for n in pelvis]);u,_,vt=np.linalg.svd((a-a.mean(0)).T@(b-b.mean(0)));q=vt.T@u.T
    if np.linalg.det(q)<0:vt[-1]*=-1;q=vt.T@u.T
    body=model.getBodySet().get('pelvis');transform=body.getTransformInGround(state)
    previous=np.array([[transform.R().get(i,j) for j in range(3)] for i in range(3)])
    desired=q@previous;angles=Rotation.from_matrix(desired).as_euler('ZXY')
    required=['pelvis_tilt','pelvis_list','pelvis_rotation','pelvis_tx','pelvis_ty','pelvis_tz']
    if not all(coords.contains(n) for n in required):raise ValueError('Undeclared source root parameterization')
    for name,value in zip(required[:3],angles):coords.get(name).setValue(state,float(value),False)
    model.realizePosition(state);current=body.getTransformInGround(state).R()
    if not np.allclose([[current.get(i,j) for j in range(3)] for i in range(3)],desired,atol=1e-6):
        raise ValueError('Source pelvis rotation convention differs from registered intrinsic ZXY')
    current=np.array([[markers.get(n).getLocationInGround(state)[i] for i in range(3)] for n in pelvis])
    shift=(b-current).mean(axis=0)
    for name,value in zip(required[3:],shift):
        coordinate=coords.get(name);coordinate.setValue(state,coordinate.getValue(state)+float(value),False)


def solver_for(model,table,names,initial_valid=None):
    import opensim as osim
    config=json.loads(CONFIG.read_text());weights=osim.SetMarkerWeights()
    if initial_valid is None:initial_valid=np.ones(len(names),bool)
    for name,valid in zip(names,initial_valid):weights.cloneAndAppend(osim.MarkerWeight(name,float(valid)))
    reference=osim.MarkersReference(table,weights,osim.Units('m'));coordinates=osim.SimTKArrayCoordinateReference()
    solver=osim.InverseKinematicsSolver(model,reference,coordinates,float('inf'));solver.setAccuracy(config['ik_accuracy'])
    return solver,(table,weights,reference,coordinates)


def calibrate(model_path,static_c3d,output,window_evidence=None):
    import opensim as osim
    osim.Logger.removeFileSink()
    output=Path(output)
    if output.exists():raise FileExistsError('Use a new static-calibration version')
    output.mkdir(parents=True);started=time.monotonic();config=json.loads(CONFIG.read_text());optical=read_optical(static_c3d)
    n=len(optical['times']);duration=config['static_window_s'];middle=(optical['times'][0]+optical['times'][-1])/2
    selection=np.abs(optical['times']-middle)<=duration/2
    evidence=None
    if window_evidence is not None:
        evidence=json.loads(Path(window_evidence).read_text())
        if evidence.get('status')!='user_approved_optical_quiet_static' or evidence.get('source_sha256')!=optical['source_sha256'] or not evidence.get('no_force_or_prediction_based_selection'):
            raise ValueError('Quiet calibration interval lacks approved optical source evidence')
        first,last=evidence['start_frame_index'],evidence['end_frame_index']
        if not isinstance(first,int) or not isinstance(last,int) or not 0<=first<last<n:
            raise ValueError('Quiet calibration frame indices are invalid')
        if abs((last-first+1)/optical['rate_hz']-duration)>1/optical['rate_hz']:
            raise ValueError('Approved quiet interval differs from the registered static duration')
        selection=np.zeros(n,bool);selection[first:last+1]=True
        middle=float((optical['times'][first]+optical['times'][last])/2)
    if selection.sum()<5:raise ValueError('Static calibration window too short')
    measured=optical['positions'][selection];counts=np.isfinite(measured).all(axis=2).sum(axis=0)
    if np.any(counts==0):raise ValueError('A full optical marker has no static calibration observations')
    average=np.nanmean(measured,axis=0);names=optical['names']
    model=osim.Model(str(model_path));canonicalize_markers(model);state=model.initSystem();markers=model.getMarkerSet()
    roundtrip=output/'provided_model_roundtrip.osim';model.printToXML(str(roundtrip))
    unknown=[name for name in names if not markers.contains(name) and name not in config['head_optical_markers']]
    if unknown:raise ValueError('Unmapped full optical markers: '+', '.join(unknown))
    base=[name for name in names if markers.contains(name)]
    initialize_root(model,state,names,average);state.setTime(float(middle))
    table=marker_table([middle],base,average[[names.index(name) for name in base]][None])
    solver,keepalive=solver_for(model,table,base);solver.assemble(state);model.realizePosition(state)
    pre={name:float(solver.computeCurrentMarkerError(name)) for name in base}
    coordinates=model.getCoordinateSet();q=np.array([coordinates.get(i).getValue(state) for i in range(coordinates.getSize())])
    local={};bodies={};spread={}
    for i,name in enumerate(names):
        body=markers.get(name).getParentFrame() if markers.contains(name) else model.getBodySet().get('torso')
        local_point=model.getGround().findStationLocationInAnotherFrame(state,osim.Vec3(*average[i]),body)
        point=np.array([local_point[j] for j in range(3)]);local[name]=point.tolist();bodies[name]=body.getName()
        spread[name]=float(np.sqrt(np.nanmean(np.sum((measured[:,i]-average[i])**2,axis=1))))
    # Structural edits invalidate the OpenSim System. Obtain every body-frame
    # point first, then edit/add the marker set after the last state query.
    for name in names:
        if markers.contains(name):markers.get(name).set_location(osim.Vec3(*local[name]))
        else:model.addMarker(osim.Marker(name,model.getBodySet().get('torso'),osim.Vec3(*local[name])))
    model.finalizeConnections();target=output/'calibrated_model.osim';model.printToXML(str(target))
    if invariant_model_parameters(roundtrip)!=invariant_model_parameters(target):
        raise ValueError('Static placement changed fixed mechanics; calibration rejected')
    np.savez_compressed(output/'static_calibration.npz',times=optical['times'][selection],observations=measured,
        names=np.array(names),average=average,coordinate_names=np.array([coordinates.get(i).getName() for i in range(coordinates.getSize())]),coordinates_rad_m=q)
    result=dict(status='static_marker_calibrated_not_formally_qualified',source_model=str(model_path),source_model_sha256=sha256(model_path),
        static_source=optical['source'],static_sha256=optical['source_sha256'],model_sha256=sha256(target),
        mechanical_invariance_against='unchanged source model serialized by the same OpenSim runtime',roundtrip_model_sha256=sha256(roundtrip),
        source_clock='C3D acquisition frame counter / point rate',window_start_s=float(optical['times'][selection][0]),window_end_s=float(optical['times'][selection][-1]),
        calibration_source_kind='optically_verified_quiet_idling' if evidence else 'source_labelled_static',
        window_evidence=evidence,window_evidence_sha256=sha256(window_evidence) if window_evidence else None,
        selected_frames=int(selection.sum()),optical_markers=len(names),auxiliary_midpoints=optical['auxiliary'],marker_bodies=bodies,
        marker_locations_body_m=local,initial_source_marker_error_m=pre,static_spread_m=spread,
        equal_marker_weights=True,head_in_torso=True,head_error_report_separate=True,mechanics_unchanged=True,
        no_force_read=True,no_K_fit=True,no_inertial_or_scale_fit=True,config_sha256=sha256(CONFIG),identity=identity(),elapsed_s=time.monotonic()-started)
    save_json(output/'calibration.json',result);return result


def fit(calibration,source_c3d,output):
    import opensim as osim
    osim.Logger.removeFileSink()
    calibration,output=map(Path,(calibration,output))
    if output.exists():raise FileExistsError('Use a new independent-reference version')
    output.mkdir(parents=True);started=time.monotonic();meta=json.loads((calibration/'calibration.json').read_text())
    if meta['model_sha256']!=sha256(calibration/'calibrated_model.osim') or meta['config_sha256']!=sha256(CONFIG):raise ValueError('Static model or registered reference method changed')
    optical=read_optical(source_c3d);names=optical['names'];positions=optical['positions'];times=optical['times']
    model=osim.Model(str(calibration/'calibrated_model.osim'));state=model.initSystem();markers=model.getMarkerSet();coords=model.getCoordinateSet()
    unknown=[n for n in names if not markers.contains(n)]
    if unknown:raise ValueError('Optical marker missing from static calibration: '+','.join(unknown))
    with np.load(calibration/'static_calibration.npz') as data:
        for name,value in zip(data['coordinate_names'],data['coordinates_rad_m']):coords.get(str(name)).setValue(state,float(value),False)
    initialize_root(model,state,names,positions[0]);state.setTime(float(times[0]))
    # updateMarkerWeight() accesses an assembly condition that does not exist
    # until the first assemble(). Initial missing markers must therefore enter
    # the constructor's weight set rather than a pre-assemble weight update.
    table=marker_table(times,names,positions);solver,keepalive=solver_for(model,table,names,optical['valid'][0])
    q=np.full((len(times),coords.getSize()),np.nan);errors=np.full((len(times),len(names)),np.nan)
    current=optical['valid'][0].copy()
    reassemblies=0
    for i,t in enumerate(times):
        state.setTime(float(t));valid=optical['valid'][i]
        changed=bool(np.any(valid!=current))
        for j in np.flatnonzero(valid!=current):solver.updateMarkerWeight(names[j],float(valid[j]))
        current=valid.copy()
        if i==0 or changed:
            solver.assemble(state);reassemblies+=int(i>0)
        else:solver.track(state)
        q[i]=[coords.get(j).getValue(state) for j in range(coords.getSize())]
        for j in np.flatnonzero(valid):errors[i,j]=solver.computeCurrentMarkerError(names[j])
        if i%100==0:
            save_json(output/'progress.json',dict(completed_frames=i+1,total_frames=len(times),elapsed_s=time.monotonic()-started,
                reference_qualification=False,no_force_channels_used=True))
    coordinate_names=[coords.get(i).getName() for i in range(coords.getSize())]
    write_motion(output/'kinematics_raw.mot',times,coordinate_names,q)
    np.savez_compressed(output/'optical_reference_audit.npz',times=times,names=np.array(names),observed=positions,
        marker_valid=optical['valid'],marker_error_m=errors,coordinate_names=np.array(coordinate_names),coordinates_rad_m=q)
    head=np.array([n in json.loads(CONFIG.read_text())['head_optical_markers'] for n in names]);body=~head
    def rms(mask):
        values=errors[:,mask];return float(np.sqrt(np.nanmean(values**2))) if np.isfinite(values).any() else None
    result=dict(status='independent_ik_diagnostic_not_qualified',source=optical['source'],source_sha256=optical['source_sha256'],
        calibration=str(calibration),calibration_sha256=sha256(calibration/'calibration.json'),model_sha256=meta['model_sha256'],
        motion_sha256=sha256(output/'kinematics_raw.mot'),frames=len(times),optical_markers=len(names),auxiliary_midpoints=optical['auxiliary'],
        physical_clock=dict(first_frame_index=optical['first_frame_index'],rate_hz=optical['rate_hz'],origin='source acquisition frame counter'),
        all_marker_rms_m=rms(np.ones(len(names),bool)),body_marker_rms_m=rms(body),head_in_torso_marker_rms_m=rms(head),
        maximum_marker_error_m=float(np.nanmax(errors)),missing_marker_samples=int((~optical['valid']).sum()),
        solver='OpenSim IK assemble first frame, then warm-start track; equal optical marker weights; no temporal penalty',
        missing_mask_reassemblies=reassemblies,missing_mask_policy='zero weight only for source-invalid markers; reassemble from previous pose when marker availability changes',
        filtering='raw IK only; bandwidth/reference processing not yet qualified',head_in_torso=True,no_force_read=True,no_K_fit=True,
        no_inertial_or_scale_fit=True,formal_qualification=False,config_sha256=sha256(CONFIG),identity=identity(),elapsed_s=time.monotonic()-started)
    save_json(output/'reference.json',result);return result
