"""Native-rate C3D sensor layer, separate from any foot/hand assignment.

    ezc3d type-2/4 moments are about the mean plate corners after its declared
    origin correction. Preserve analog channels and calibration metadata too.
    Hand sensor moments stay at a fixed sensor point; no COP is defined for them.
"""
from pathlib import Path

import ezc3d
import numpy as np

from .common import save_json, sha256
from .wrench import WrenchSeries, rigid_transform, shift_moment


def export(path,directory,roles,rotation,translation,convention_evidence,grasp_conventions=None):
    path=Path(path);directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    c=ezc3d.c3d(str(path),extract_forceplat_data=True)
    platforms=c['data'].get('platform',[]);types=np.asarray(c['parameters']['FORCE_PLATFORM']['TYPE']['value']).ravel()
    if len(roles)!=len(platforms) or any(int(x) not in (2,4) for x in types):
        raise ValueError('This native adapter currently certifies type-2/4 sensor layout only; declare every sensor role')
    analog_rate=float(c['parameters']['ANALOG']['RATE']['value'][0]);point_rate=float(c['parameters']['POINT']['RATE']['value'][0])
    first=int(c['header']['points']['first_frame'])/point_rate
    count=platforms[0]['force'].shape[1];times=first+np.arange(count)/analog_rate
    force=[];moment=[];points=[];descriptions=[];checks=[];local_grasp={}
    for i,(p,role) in enumerate(zip(platforms,roles)):
        if p['unit_force']!='N' or p['unit_moment'] not in ('Nmm','Nm') or p['unit_position'] not in ('mm','m'):
            raise ValueError('Unregistered native C3D units')
        ps=.001 if p['unit_position']=='mm' else 1.;ms=.001 if p['unit_moment']=='Nmm' else 1.
        f=p['force'].T;m=p['moment'].T*ms;center=np.broadcast_to(np.mean(p['corners'],axis=1)*ps,f.shape)
        reference_note='mean C3D platform corners, transformed to declared world'
        if role=='grasp':
            if not grasp_conventions or i+1 not in grasp_conventions:
                raise ValueError('Grasp sensors require a source-specific calibration; generic force-platform corners do not establish their axes or reference point')
            rule=grasp_conventions[i+1];labels=c['parameters']['ANALOG']['LABELS']['value'];units=c['parameters']['ANALOG']['UNITS']['value']
            ids=[]
            for name in rule['channel_names']:
                aliases=[name,('Force.' if name.startswith('F') else 'Moment.')+name]
                found=[labels.index(a) for a in aliases if a in labels]
                if len(found)!=1:raise ValueError('Missing or ambiguous source grasp channel: '+name)
                ids.append(found[0])
            if [units[j] for j in ids]!=['N','N','N','Nmm','Nmm','Nmm'] or int(types[i])!=2:
                raise ValueError('Source-specific grasp layout/units changed')
            raw=c['data']['analogs'][0,ids].T;local_f=raw[:,:3];local_m=raw[:,3:]*.001
            sensor_rotation=np.asarray(rule['rotation_lab_from_sensor'])
            f,m,_=rigid_transform(local_f,local_m,np.zeros_like(local_f),sensor_rotation,np.zeros(3))
            checks.append(dict(sensor=i+1,source_specific_axes=True,
                generic_force_platform_discrepancy_max_N=float(np.max(np.linalg.norm(f-p['force'].T,axis=1))),
                reference_point_world_certified=rule.get('reference_point_lab_m') is not None))
            if rule.get('reference_point_lab_m') is None:
                center=np.full_like(f,np.nan);reference_note='sensor-local origin measured; its world position is not calibrated'
            else:center=np.broadcast_to(np.asarray(rule['reference_point_lab_m']),f.shape)
            local_grasp[f'sensor_{i+1}_force_N']=local_f;local_grasp[f'sensor_{i+1}_moment_Nm']=local_m
            local_grasp[f'sensor_{i+1}_rotation_lab_from_sensor']=sensor_rotation
        f,m,center=rigid_transform(f,m,center,np.asarray(rotation),np.asarray(translation))
        if role=='grasp' and not np.isfinite(center).all():m[:]=np.nan
        force.append(f);moment.append(m);points.append(center)
        if role=='floor':
            # Check an independently defined moment change against the library's
            # COP/free-moment representation. Never use these fields for grasp.
            native_cop=p['center_of_pressure'].T*ps
            native_free=p['Tz'].T*ms
            cf,cm,cp=rigid_transform(p['force'].T,native_free,native_cop,np.asarray(rotation),np.asarray(translation))
            valid=(np.linalg.norm(f,axis=1)>20)&np.isfinite(cp).all(-1)&np.isfinite(cm).all(-1)
            error=shift_moment(f[valid],m[valid],center[valid],cp[valid])-cm[valid]
            maximum=float(np.max(np.linalg.norm(error,axis=1))) if valid.any() else None
            if maximum is not None and maximum>1e-6:raise ValueError('Native sensor moment reference does not match the documented C3D convention')
            checks.append(dict(sensor=i+1,cop_wrench_identity_max_error_Nm=maximum))
        descriptions.append(dict(id=f'sensor_{i+1}',body='unassigned',kind='unassigned_plate',support=f'source_sensor_{i+1}',
            sensor_role=role,assignment_evidence='not yet assigned; native channel layer only',reference_point=reference_note,
            convention_evidence=convention_evidence))
    f=np.stack(force,axis=1);m=np.stack(moment,axis=1);reference=np.stack(points,axis=1)
    series=WrenchSeries(times,f,m,reference,np.isfinite(f).all(-1),np.isfinite(m).all(-1),descriptions,
        dict(source=str(path),source_sha256=sha256(path),decoder='ezc3d '+ezc3d.__version__,layer='native_c3d_sensor_wrenches',
             physical_clock='C3D acquisition frame counter and native analog rate',native_analog_rate_hz=analog_rate,
             source_marker_rate_hz=point_rate,rotation=np.asarray(rotation).tolist(),translation_m=np.asarray(translation).tolist(),
             no_new_filter=True,no_new_zeroing=True,body_assignment_certified=False,full_record_contact_coverage_certified=False)).validate()
    series.save(directory/'native_sensors.npz')
    np.savez_compressed(directory/'native_analog.npz',values=c['data']['analogs'],
        labels=np.array(c['parameters']['ANALOG']['LABELS']['value']),units=np.array(c['parameters']['ANALOG']['UNITS']['value']))
    if local_grasp:np.savez_compressed(directory/'grasp_sensor_local_wrenches.npz',**local_grasp)
    save_json(directory/'native_sensor_audit.json',dict(source_sha256=sha256(path),native_frames=count,roles=roles,
        native_wrench_checks=checks,force_platform_type=np.asarray(types).tolist(),
        source_origins=np.asarray(c['parameters']['FORCE_PLATFORM']['ORIGIN']['value']).tolist(),
        source_corners=np.asarray(c['parameters']['FORCE_PLATFORM']['CORNERS']['value']).tolist(),
        source_channel_map=np.asarray(c['parameters']['FORCE_PLATFORM']['CHANNEL']['value']).tolist(),
        hand_cop_not_defined=True,no_body_gt_claim=True,
        grasp_conventions=grasp_conventions,
        limitations=['Sensor-local moments cannot be used as world-point moments until the sensor origin position is independently established']))
    return series
