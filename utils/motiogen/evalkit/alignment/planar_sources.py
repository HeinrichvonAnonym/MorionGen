"""Original 2D observations and planar probes; no invented third coordinate."""
from __future__ import annotations
import csv
import io
import re
import numpy as np


def trajectory_table(payload):
    rows=list(csv.reader(io.StringIO(payload.decode('utf-8-sig'))))
    names=rows[0]
    if names[-1]=='':names=names[:-1]  # The publisher's header alone has a trailing comma.
    if len(set(names))!=len(names) or not all(re.fullmatch(r'P\d+_T\d+',n) for n in names):
        raise ValueError('Ambiguous original participant/trial identifiers')
    if any(len(row)!=len(names) for row in rows[1:]):raise ValueError('Original trajectory column count differs')
    data=np.array([[float(v) if v.strip() else np.nan for v in row] for row in rows[1:]],float)
    if not len(data) or np.isinf(data).any():raise ValueError('Invalid trajectory values')
    return names,data


def planar_frames(points):
    p=np.asarray(points,float)
    if p.ndim!=3 or p.shape[1:]!=(3,2):raise ValueError('Three named planar markers required')
    delta=p[:,1]-p[:,0];length=np.linalg.norm(delta,axis=-1)
    valid=np.isfinite(p[:,:2]).all((1,2))&(length>0)
    rotation=np.full((len(p),2,2),np.nan);x=delta[valid]/length[valid,None]
    rotation[valid]=np.stack([x,np.c_[-x[:,1],x[:,0]]],axis=-1)
    return rotation,p[:,0],valid


def calibrate_planar(records):
    if len(records)<2 or len({r['id'] for r in records})!=len(records):
        raise ValueError('Distinct original calibration records required')
    averages=[]
    for record in records:
        p=np.asarray(record['points'],float);r,t,valid=planar_frames(p)
        valid &= np.isfinite(p).all((1,2))
        if not valid.any():raise ValueError('No complete planar calibration observations')
        local=np.einsum('tji,tkj->tki',r[valid],p[valid]-t[valid,None])
        sign=record.get('view_sign',1)
        if sign not in (-1,1):raise ValueError('A frozen planar view sign is required')
        local[:,:,1]*=sign
        averages.append(local.mean(0))
    return {'template_m':np.mean(averages,axis=0).tolist(),'support_markers':[0,1],
        'withheld_marker':2,'calibration_records':[r['id'] for r in records],
        'weighting':'equal original recordings, all complete source frames',
        'position_dimension':2,'depth_qualified':False,'full_SE3':False,
        'independent_measurement_uncertainty':None,'A_passed':False}


def project_template(points,calibration,view_sign=1):
    r,t,valid=planar_frames(points);template=np.asarray(calibration['template_m'])
    if view_sign not in (-1,1):raise ValueError('Unknown planar view sign')
    template=template.copy();template[:,1]*=view_sign
    prediction=np.einsum('tij,kj->tki',r,template)+t[:,None]
    return prediction,r,t,valid


def compile_planar_probe(calibration,path):
    import opensim as osim
    model=osim.Model();model.setName('planar_marker_geometry_probe_NOT_qualified_actor')
    model.setGravity(osim.Vec3(0,9.80665,0))
    body=osim.Body('marker_plate',1.,osim.Vec3(0),osim.Inertia(1.))
    joint=osim.FreeJoint('camera_plane_placement',model.getGround(),body)
    model.addBody(body);model.addJoint(joint)
    for i,p in enumerate(calibration['template_m']):
        model.addMarker(osim.Marker('source_marker_'+str(i+1),body,osim.Vec3(p[0],p[1],0)))
    model.finalizeConnections();model.initSystem();model.printToXML(str(path))


def evaluate_planar_probe(path,rotation,translation,depth=0.,view_sign=1):
    import opensim as osim
    model=osim.Model(str(path));state=model.initSystem();c=model.getCoordinateSet()
    angle=np.arctan2(rotation[:,1,0],rotation[:,0,0]);out=np.empty((len(angle),3,2))
    if view_sign not in (-1,1):raise ValueError('Unknown planar view sign')
    for i,(a,t) in enumerate(zip(angle,translation)):
        # Rx(pi) Rz(-a) = Rz(a) Rx(pi): opposite plate faces are
        # represented by a proper 3D rotation, not a reflected body frame.
        roll=0. if view_sign==1 else np.pi
        for k,value in enumerate((roll,0,a*view_sign,t[0],t[1],depth)):c.get(k).setValue(state,float(value),False)
        model.realizePosition(state)
        for k in range(3):
            p=model.getMarkerSet().get(k).getLocationInGround(state)
            out[i,k]=[p.get(0),p.get(1)]
    return out
