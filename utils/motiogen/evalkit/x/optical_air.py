"""Independent raw-optical/full-3D-geometry no-contact candidates, no force reads."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull

from .common import ROOT,save_json,sha256,stamp
from .reference_ik import read_point_measurements
from .temporal_optics import rigid_rotations

CONFIG=ROOT/'config/evalkit_x_20261122/optical_no_contact_v1.json'


def static_geometry(calibration,side):
    import opensim as osim
    osim.Logger.removeFileSink();calibration=Path(calibration)
    path=calibration/'calibrated_model.osim';receipt=json.loads((calibration/'calibration.json').read_text())
    if sha256(path)!=receipt['model_sha256']:raise ValueError('Static calibrated model changed')
    model=osim.Model(str(path));state=model.initSystem();coords=model.getCoordinateSet()
    with np.load(calibration/'static_calibration.npz')as z:
        for name,value in zip(z['coordinate_names'],z['coordinates_rad_m']):coords.get(str(name)).setValue(state,float(value),False)
        names=z['names'].tolist();average=z['average'];observations=z['observations']
    model.realizePosition(state)
    def transform(name):
        t=model.getBodySet().get(name).getTransformInGround(state)
        return np.array([[t.R().get(i,j)for j in range(3)]for i in range(3)]),np.array([t.p()[i]for i in range(3)])
    r0,p0=transform('calcn_'+side);root=ET.parse(path)
    cfg=json.loads((ROOT/'config/evalkit_x_20261122/sole_geometry.json').read_text());points=[];sources=[]
    for part in ['calcn','toes']:
        r,p=transform(part+'_'+side)
        for mesh in root.findall('.//Body[@name="'+part+'_'+side+'"]//Mesh'):
            if mesh.findtext('socket_frame')!='..':raise ValueError('Unmapped source mesh frame')
            src=Path(cfg['geometry_root'])/mesh.findtext('mesh_file');scale=np.fromstring(mesh.findtext('scale_factors'),sep=' ')
            array=ET.parse(src).find('.//Points/DataArray')
            if array.attrib.get('format')!='ascii':raise ValueError('Unregistered mesh encoding')
            v=np.fromstring(array.text,sep=' ').reshape(-1,3)*scale
            points.append(((v@r.T+p)-p0)@r0);sources.append(dict(path=str(src),sha256=sha256(src),scale=scale.tolist()))
    vertices=np.concatenate(points);vertices=vertices[ConvexHull(vertices).vertices]
    minimum=float((vertices@r0.T+p0)[:,1].min());correction=r0.T@np.array([0.,-minimum,0.])
    vertices=vertices+correction
    ids=[i for i,n in enumerate(names)if n.startswith(side+'_foot_')]
    if len(ids)!=8:raise ValueError('All eight static foot markers required')
    local=(average[ids]-p0)@r0
    _,valid,error=rigid_rotations(local,observations[:,ids],.001)
    if not valid.any():raise ValueError('Unobservable static foot orientation')
    noise=float(np.sqrt(np.nanmean(error[valid]**2)))
    return vertices,local,[names[i]for i in ids],noise,dict(side=side,geometry_sources=sources,model_sha256=sha256(path),
           calibration_sha256=sha256(calibration/'calibration.json'),full_3D_hull_vertices=len(vertices),
           source_static_mesh_minimum_world_Y_m=minimum,geometry_only_local_floor_translation_m=correction.tolist(),
           static_rotation_world_from_local=r0.tolist(),static_origin_world_m=p0.tolist(),
           optical_ground_projection_points_local_m=((np.column_stack([average[ids,0],np.zeros(len(ids)),average[ids,2]])-p0)@r0).tolist(),
           static_cluster_rms_m=noise,measured_individual_sole_error_bound_available=False)


def candidates(times,rotations,origins,vertices,valid,cluster_rms,static_rms,config):
    height=np.min(np.einsum('ti,vi->tv',rotations[:,1,:],vertices),axis=1)+origins[:,1]
    margin=config['geometry_floor_margin_m']+config['marker_residual_multiplier']*np.maximum(static_rms,cluster_rms)
    usable=np.asarray(valid,bool)&np.isfinite(height)&np.isfinite(margin)
    raw=usable&(height>margin);edges=np.flatnonzero(np.diff(np.r_[False,raw,False]));accepted=np.zeros(len(times),bool);intervals=[]
    for a,b in zip(edges[::2],edges[1::2]):
        duration=float(times[b-1]-times[a])
        if duration<config['minimum_candidate_duration_s']:continue
        accepted[a:b]=True;intervals.append(dict(first_frame=int(a),last_frame=int(b-1),time_start_s=float(times[a]),time_end_s=float(times[b-1]),
             duration_s=duration,minimum_mesh_clearance_m=float(np.min(height[a:b])),maximum_margin_m=float(np.max(margin[a:b]))))
    return accepted,height,margin,intervals


def run(source,calibration,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    source,calibration,output=map(Path,(source,calibration,output))
    if output.exists():raise FileExistsError('Preserve source-only contact candidates')
    config=json.loads(CONFIG.read_text());optical=read_point_measurements(source);times=optical['times'];observed=optical['positions'];names=optical['names']
    arrays=dict(times=times);feet=[];geometries=[];tracks=[]
    for side in ['l','r']:
        vertices,local,foot_names,static_rms,geometry=static_geometry(calibration,side)
        ids=[names.index(n)for n in foot_names];points=observed[:,ids]
        rotation,valid,error=rigid_rotations(local,points,config['cluster_second_singular_relative_minimum'])
        valid=valid&np.isfinite(points).all(axis=(1,2));origin=np.full((len(times),3),np.nan)
        origin[valid]=points[valid].mean(axis=1)-np.einsum('tij,j->ti',rotation[valid],local.mean(axis=0))
        mask,height,margin,intervals=candidates(times,rotation,origin,vertices,valid,error,static_rms,config)
        arrays.update({f'air_candidate_{side}':mask,f'clearance_{side}':height,f'margin_{side}':margin,f'cluster_rms_{side}':error,
                       f'optical_valid_{side}':valid,f'rotations_{side}':rotation,f'origins_{side}':origin,f'local_mesh_{side}':vertices})
        feet.append(dict(side=side,candidate_optical_samples=int(mask.sum()),candidate_intervals=intervals,geometry=geometry))
        geometries.append(vertices);tracks.append((rotation,origin,points))
    output.mkdir(parents=True);np.savez_compressed(output/'optical_air.npz',**arrays)
    fig,axes=plt.subplots(2,1,figsize=(12,6),sharex=True,layout='constrained')
    for ax,side in zip(axes,['l','r']):
        ax.plot(times,100*arrays['clearance_'+side],label='Full 3D mesh minimum height')
        ax.plot(times,100*arrays['margin_'+side],label='Source-only conservative candidate margin')
        ax.axhline(0,color='#333333',lw=.7);ax.fill_between(times,0,1,where=arrays['air_candidate_'+side],transform=ax.get_xaxis_transform(),alpha=.12,color='#168064')
        ax.set_ylabel(side+' clearance (cm)');ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[1].set_xlabel('Source acquisition time (s)');fig.suptitle(source.stem+' / raw optics + static geometry only; no force read')
    fig.savefig(output/'clearance.png',dpi=140);fig.savefig(output/'clearance.svg');plt.close(fig)
    selected=[]
    for c,foot in enumerate(feet):
        for interval in foot['candidate_intervals']:
            for frame in [interval['first_frame'],(interval['first_frame']+interval['last_frame'])//2,interval['last_frame']]:selected.append((c,frame))
    pose_files=[]
    for c,foot in enumerate(feet):
        for j,interval in enumerate(foot['candidate_intervals']):
            fig,axes=plt.subplots(3,2,figsize=(10,8),layout='constrained')
            frames=[interval['first_frame'],(interval['first_frame']+interval['last_frame'])//2,interval['last_frame']]
            for row,frame in enumerate(frames):
                r,p,points=tracks[c];world=geometries[c]@r[frame].T+p[frame]
                for col,axis in enumerate([0,2]):
                    ax=axes[row,col];v=world[:,[axis,1]];hull=ConvexHull(v);v=v[np.r_[hull.vertices,hull.vertices[0]]]
                    ax.plot(v[:,0],v[:,1],color='#4663d6');ax.scatter(points[frame,:,axis],points[frame,:,1],s=12,color='#d98222');ax.axhline(0,color='#333333')
                    ax.set_aspect('equal');ax.set_ylim(-.03,max(.25,float(world[:,1].max()+.03)));ax.grid(alpha=.2)
                    ax.set_title(f'{["L","R"][c]} / {times[frame]:.3f}s / '+['X-Y','Z-Y'][col],fontsize=9)
            name=f'foot_{foot["side"]}_interval_{j:02d}.png';fig.savefig(output/name,dpi=120);plt.close(fig);pose_files.append(name)
    result=dict(status='source_only_air_candidates_pending_manual_review',time=stamp(),source=str(source),source_sha256=sha256(source),
                calibration=str(calibration),config_sha256=sha256(CONFIG),arrays_sha256=sha256(output/'optical_air.npz'),feet=feet,
                candidate_display_frames=[dict(foot=c,frame=f)for c,f in selected],no_force_COP_or_prediction_read=True,
                candidate_pose_files=pose_files,
                known_no_contact_labels_created=False,reference_motion_and_model_unchanged=True,formal_qualification=False)
    save_json(output/'receipt.json',result);return result


def freeze_review(candidates_directory,output,review_evidence):
    """Freeze explicit absence labels; every other optical state stays unknown."""
    candidates_directory,output=Path(candidates_directory),Path(output)
    if output.exists():raise FileExistsError('Preserve source no-contact annotations and subsequent feedback')
    receipt=json.loads((candidates_directory/'receipt.json').read_text())
    if receipt.get('no_force_COP_or_prediction_read')is not True or not review_evidence:
        raise ValueError('Source-only optical and geometry review required')
    if sha256(candidates_directory/'optical_air.npz')!=receipt['arrays_sha256']:raise ValueError('Optical candidates changed')
    with np.load(candidates_directory/'optical_air.npz')as z:
        times=z['times'];labels=np.stack([z['air_candidate_'+s]for s in ['l','r']],axis=1)
        for i,side in enumerate(['l','r']):
            if np.any(labels[:,i]&(~z['optical_valid_'+side]|~np.isfinite(z['clearance_'+side])|(z['clearance_'+side]<=z['margin_'+side]))):
                raise ValueError('No-contact label lacks its registered full-geometry clearance certificate')
    states=np.full(labels.shape,-1,np.int8);states[labels]=0
    output.mkdir(parents=True);np.savez_compressed(output/'known_no_contact.npz',times=times,no_contact_confirmed=labels,contact_state_code=states)
    result=dict(status='source_optical_no_contact_labels_frozen',source=receipt['source'],source_sha256=receipt['source_sha256'],
                calibration=receipt['calibration'],config_sha256=receipt['config_sha256'],parent_receipt_sha256=sha256(candidates_directory/'receipt.json'),
                arrays_sha256=sha256(output/'known_no_contact.npz'),review_evidence=review_evidence,reviewed_intervals=sum(len(f['candidate_intervals'])for f in receipt['feet']),
                label_codes={'-1':'unknown, not contact and not zero force','0':'optically reviewed no-contact under the approved independent geometry approximation'},
                known_zero_is_not_sensor_measurement=True,raw_sensor_channels_unchanged=True,no_force_or_prediction_read=True,
                individual_sole_geometry_error_not_certified=True,formal_source_qualification=False,user_final_visual_signoff='pending',time=stamp())
    save_json(output/'labels.json',result);return result
