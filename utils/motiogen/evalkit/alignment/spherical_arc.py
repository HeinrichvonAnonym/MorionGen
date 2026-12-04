"""One frozen moving-marker arc; a structural hypothesis, never anatomical truth."""
from __future__ import annotations
import numpy as np


def calibrate_arc(recordings):
    if len(recordings)<2 or len({r['recording_id'] for r in recordings})!=len(recordings):
        raise ValueError('Distinct predeclared calibration actions required')
    arrays=[];weights=[]
    for r in recordings:
        p=np.asarray(r['points'],float)
        if p.ndim!=2 or p.shape[1]!=3 or len(p)<4 or not np.isfinite(p).all():
            raise ValueError('Finite paired calibration points required; no implicit filling')
        arrays.append(p);weights.extend([1/(len(recordings)*len(p))]*len(p))
    p=np.concatenate(arrays);w=np.asarray(weights);origin=np.sum(p*w[:,None],axis=0)
    centered=p-origin;scale=float(np.sqrt(np.sum(w*np.sum(centered**2,axis=-1))))
    if scale==0:return {'status':'unidentifiable','reason':'no_source_motion','anatomical_truth':False,'K_used':False}
    z=centered/scale;matrix=np.c_[2*z,np.ones(len(p))]*np.sqrt(w[:,None])
    target=np.sum(z*z,axis=-1)*np.sqrt(w)
    u,s,vh=np.linalg.svd(matrix,full_matrices=False);rank=int(np.count_nonzero(s>max(matrix.shape)*np.finfo(float).eps*s[0]))
    result={'rank':rank,'singular_values':s.tolist(),'calibration_recordings':[r['recording_id'] for r in recordings],
            'weighting':'equal recording families; every original calibration frame retained',
            'anatomical_truth':False,'measurement_uncertainty':'unavailable','K_used':False}
    if rank!=4:return result|{'status':'unidentifiable','reason':'point_arc_does_not_identify_unique_centre'}
    solution=vh.T@((u.T@target)/s);square=solution[3]+solution[:3]@solution[:3]
    if square<=0:raise ValueError('Invalid positive-radius source arc')
    centre=origin+scale*solution[:3];radius=float(scale*np.sqrt(square))
    error=abs(np.linalg.norm(p-centre,axis=-1)-radius)
    return result|{'status':'candidate','centre_m':centre.tolist(),'radius_m':radius,
                   'maximum_calibration_radial_error_m':float(error.max()),
                   'numerical_identifiability_is_not_measurement_accuracy':True}


def arc_coordinates(points,definition):
    """Analytic two-axis direction only; radial discrepancy is never corrected."""
    p=np.asarray(points,float);delta=p-np.asarray(definition['centre_m']);length=np.linalg.norm(delta,axis=-1)
    if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all() or np.any(length==0):
        raise ValueError('Finite nonzero shoulder direction required')
    d=delta/length[:,None]
    # Rz(azimuth) Rx(elevation) [0,1,0] = [-sin(a)cos(b),cos(a)cos(b),sin(b)].
    q=np.c_[np.arctan2(-d[:,0],d[:,1]),np.arctan2(d[:,2],np.hypot(d[:,0],d[:,1]))]
    prediction=np.asarray(definition['centre_m'])+definition['radius_m']*d
    return q,prediction,abs(length-definition['radius_m'])


def compile_surface_girdle(definitions,path):
    """OSIM realization of the two frozen point arcs, not a full actor model."""
    import opensim as osim
    model=osim.Model();model.setName('source_surface_girdle_hypothesis_NOT_full_actor')
    model.setGravity(osim.Vec3(0,-9.80665,0));root=osim.Body('thorax',1.,osim.Vec3(0),osim.Inertia(1.))
    st=osim.SpatialTransform();coordinates=[]
    for k in range(6):
        axis=st.updTransformAxis(k);axis.setAxis(osim.Vec3(*np.eye(3)[k%3]));label=f'thorax_{k}'
        names=osim.ArrayStr();names.append(label);axis.setCoordinateNames(names);axis.set_function(osim.LinearFunction(1,0));coordinates.append(label)
    model.addBody(root);model.addJoint(osim.CustomJoint('thorax_placement',model.getGround(),osim.Vec3(0),osim.Vec3(0),root,osim.Vec3(0),osim.Vec3(0),st))
    for name,definition in definitions.items():
        if definition['status']!='candidate':raise ValueError('Unidentifiable source arc cannot become an OSIM joint')
        body=osim.Body(name,1.,osim.Vec3(0),osim.Inertia(1.));st=osim.SpatialTransform()
        for k in range(6):
            axis=st.updTransformAxis(k);axis.setAxis(osim.Vec3(*np.eye(3)[[2,0,1,0,1,2][k]]))
            if k<2:
                names=osim.ArrayStr();names.append(f'{name}_{k}');axis.setCoordinateNames(names);axis.set_function(osim.LinearFunction(1,0))
            else:axis.set_function(osim.Constant(0))
        joint=osim.CustomJoint('girdle_'+name,root,osim.Vec3(*definition['centre_m']),osim.Vec3(0),body,osim.Vec3(0),osim.Vec3(0),st)
        model.addBody(body);model.addJoint(joint)
        model.addMarker(osim.Marker(name+'_surface',body,osim.Vec3(0,definition['radius_m'],0)))
    model.finalizeConnections();model.initSystem();model.printToXML(str(path))
    return {'root_coordinates':coordinates,'sides':list(definitions),
            'scope':'Frozen source surface-point arc hypothesis; centres are not identified anatomical sternoclavicular/glenohumeral joints; inertia and ROM unqualified'}


def evaluate_surface_girdle(path,frames,angles):
    import opensim as osim
    from scipy.spatial.transform import Rotation
    model=osim.Model(str(path));state=model.initSystem();cs=model.getCoordinateSet()
    root=[cs.get(f'thorax_{k}') for k in range(6)];q=Rotation.from_matrix(frames[:,:3,:3]).as_euler('XYZ')
    coords={n:[cs.get(f'{n}_{k}') for k in range(2)] for n in angles}
    markers={n:model.getMarkerSet().get(n+'_surface') for n in angles}
    out={n:np.empty((len(frames),3)) for n in angles}
    for i,frame in enumerate(frames):
        for c,v in zip(root,np.r_[q[i],frame[:3,3]]):c.setValue(state,float(v),False)
        for name,values in angles.items():
            for c,v in zip(coords[name],values[i]):c.setValue(state,float(v),False)
        model.realizePosition(state)
        for name,marker in markers.items():
            p=marker.getLocationInGround(state);out[name][i]=[p.get(k) for k in range(3)]
    return out
