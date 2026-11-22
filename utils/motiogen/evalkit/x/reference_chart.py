"""FK-verified export charts; never changes physical poses or source mechanics."""
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET
import numpy as np

from .common import save_json,sha256,identity
from .reference_optical_root import ROOT_NAMES
from .storage import read_text,write_motion


def rotation_groups(model_path,labels):
    root=ET.parse(model_path);groups=[]
    for joint in root.findall('.//JointSet/objects/*'):
        if joint.tag=='PinJoint':
            names=[c.get('name')for c in joint.findall('./coordinates/Coordinate')]
            if len(names)==1 and names[0]in labels and names[0]not in ROOT_NAMES:groups.append(dict(names=names,slopes=np.ones(1),offsets=np.zeros(1),joint=joint.get('name')))
            continue
        if joint.tag!='CustomJoint':continue
        axes=joint.findall('./SpatialTransform/TransformAxis');rot=[];used_elsewhere=set()
        for axis in axes:
            names=axis.findtext('coordinates','').split();linear=axis.find('LinearFunction')
            if axis.get('name','').startswith('rotation')and len(names)==1 and linear is not None:
                coefficients=np.fromstring(linear.findtext('coefficients',''),sep=' ')
                if len(coefficients)==2 and coefficients[0]!=0:rot.append((names[0],coefficients,np.fromstring(axis.findtext('axis',''),sep=' ')));continue
            used_elsewhere.update(names)
        rot=[r for r in rot if r[0]not in used_elsewhere and r[0]in labels and r[0]not in ROOT_NAMES]
        names=[r[0]for r in rot]
        if len(rot)==3 and len(set(names))==3:
            directions=np.array([r[2]for r in rot])
            if directions.shape!=(3,3)or not np.allclose(directions@directions.T,np.eye(3),atol=1e-8):continue
            groups.append(dict(names=names,slopes=np.array([r[1][0]for r in rot]),offsets=np.array([r[1][1]for r in rot]),joint=joint.get('name')))
        elif len(rot)==1:groups.append(dict(names=names,slopes=np.array([rot[0][1][0]]),offsets=np.array([rot[0][1][1]]),joint=joint.get('name')))
    return groups


def rechart(model_path,labels,values,tolerance=1e-8):
    import opensim as o
    from motiogen.evalkit.k.constraints import couplers,synchronize
    model=o.Model(str(model_path));state=model.initSystem();cs=model.getCoordinateSet();bindings=couplers(model,state);bodies=model.getBodySet();groups=rotation_groups(model_path,labels);q=np.asarray(values,float);out=q.copy();changed=[]
    def pose(row):
        for name,value in zip(labels,row):cs.get(name).setValue(state,float(value),False)
        synchronize(state,bindings);model.realizePosition(state);r=[];p=[]
        for i in range(bodies.getSize()):
            t=bodies.get(i).getTransformInGround(state);r.append([[t.R().get(a,b)for b in range(3)]for a in range(3)]);p.append([t.p()[a]for a in range(3)])
        return np.array(r),np.array(p)
    for frame,row in enumerate(q):
        before_r,before_p=pose(row);candidate=row.copy()
        if frame:
            for group in groups:
                cols=[labels.index(n)for n in group['names']];slope=group['slopes'];offset=group['offsets'];angles=slope*row[cols]+offset;previous=slope*out[frame-1,cols]+offset
                candidates=[angles]
                if len(cols)==3:candidates.append(angles+np.array([np.pi,np.pi-2*angles[1],np.pi]))
                candidates=[(a+2*np.pi*np.rint((previous-a)/(2*np.pi))-offset)/slope for a in candidates]
                candidate[cols]=min(candidates,key=lambda a:float(np.sum((a-out[frame-1,cols])**2)))
        after_r,after_p=pose(candidate)
        if not np.allclose(before_r,after_r,atol=tolerance,rtol=0)or not np.allclose(before_p,after_p,atol=tolerance,rtol=0):raise ValueError(f'Export chart is not FK-equivalent at source row {frame}; no fallback to an invented pose')
        out[frame]=[cs.get(n).getValue(state)for n in labels]
        if not np.allclose(out[frame,[labels.index(n)for n in ROOT_NAMES if n in labels]],row[[labels.index(n)for n in ROOT_NAMES if n in labels]],atol=0,rtol=0):raise ValueError('Export rechart altered the optical root')
        if np.any(abs(out[frame]-row)>1e-8):changed.append(frame)
    return out,dict(role='equivalent numerical export chart, not motion reconstruction',changed_rows=changed,groups=[dict(joint=g['joint'],coordinates=g['names'])for g in groups],all_body_rotation_and_origin_FK_verified=True,tolerance=tolerance,source_limits_and_model_unchanged=True)


def export(input_ik,output):
    import opensim as o
    o.Logger.removeFileSink();input_ik,output=map(Path,(input_ik,output))
    if output.exists():raise FileExistsError('Preserve raw temporal coordinates and chart failures')
    meta=json.loads((input_ik/'reference.json').read_text());model=Path(meta['calibration'])/'calibrated_model.osim';motion=input_ik/'kinematics_raw.mot'
    if sha256(model)!=meta['model_sha256']or sha256(motion)!=meta['motion_sha256']:raise ValueError('Fixed reference input changed')
    times,labels,q,_=read_text(motion.read_text());output.mkdir(parents=True);result,audit=rechart(model,labels,q);write_motion(output/'kinematics_raw.mot',times,labels,result)
    with np.load(input_ik/'optical_reference_audit.npz')as d:arrays={key:d[key]for key in d.files}
    arrays['coordinates_rad_m']=result;np.savez_compressed(output/'optical_reference_audit.npz',**arrays)
    for name in ['optical_root_audit.npz','temporal_rotation_audit.npz']:
        if (input_ik/name).exists():shutil.copyfile(input_ik/name,output/name)
    save_json(output/'chart_audit.json',dict(audit,source_reference_receipt_sha256=sha256(input_ik/'reference.json'),source_motion_sha256=sha256(motion),output_motion_sha256=sha256(output/'kinematics_raw.mot'),no_force_or_X_read=True,identity=identity()))
    save_json(output/'reference.json',dict(meta,motion_sha256=sha256(output/'kinematics_raw.mot'),export_chart_audit_sha256=sha256(output/'chart_audit.json'),source_uncharted_reference=str(input_ik),identity=identity()))
    return audit
