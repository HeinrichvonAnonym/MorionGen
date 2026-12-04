"""Declared MASI articulated prior and native OpenSim marker IK.

No segment has an independently fitted world transform. Model scaling and marker
locations are calibration parameters; poses are coordinates of the connected
native joint tree, including its thirty coordinate couplers.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from ..k.constraints import couplers, synchronize
from ..k.fixed_geometry import scale_bodies
from ..rom.gold import kinematic_copy


def vector(v):
    return np.array([v.get(i) for i in range(3)])


def transform(frame,state):
    t=frame.getTransformInGround(state)
    return np.array([[t.R().get(i,j) for j in range(3)] for i in range(3)]),vector(t.p())


def prepare(template,folder,cfg):
    import opensim as osim
    osim.Logger.setLevelString('error')
    path=kinematic_copy(template,folder)
    m=osim.Model(str(path));state=m.initSystem();coords=m.updCoordinateSet()
    dependent={c.getName() for c,_,_ in couplers(m,state)}
    for i in range(coords.getSize()):
        c=coords.get(i)
        if c.getName() in dependent:continue
        c.setDefaultValue(0.)
        if c.getName() in cfg['coordinate_ranges_deg']:
            lo,hi=np.radians(cfg['coordinate_ranges_deg'][c.getName()])
            # Frozen approved/native intersection, not an empirical expansion.
            c.setRangeMin(float(lo));c.setRangeMax(float(hi));c.setDefaultLocked(False)
        c.setDefaultClamped(c.getName() not in cfg['root_coordinates'])
    m.finalizeConnections();state=m.initSystem();bindings=couplers(m,state);synchronize(state,bindings);m.realizePosition(state)
    for c,_,_ in bindings:c.setDefaultValue(c.getValue(state))
    old=m.getMarkerSet();sites={}
    for name,spec in cfg['markers'].items():
        body=m.getBodySet().get(spec['body'])
        if 'native_marker' in spec:
            world=old.get(spec['native_marker']).getLocationInGround(state)
            local=vector(m.getGround().findStationLocationInAnotherFrame(state,world,body))
        else:local=np.asarray(spec['initial_local_m'],float)
        sites[name]=local
    m.updMarkerSet().clearAndDestroy()
    for name,spec in cfg['markers'].items():
        m.addMarker(osim.Marker(name,m.updBodySet().get(spec['body']),osim.Vec3(*sites[name])))
    m.finalizeConnections();state=m.initSystem();m.realizePosition(state)
    # Model-derived crown-to-heel span is a scale initializer, not a subject measurement.
    native=osim.Model(str(path));s=native.initSystem()
    for i in range(native.getCoordinateSet().getSize()):
        c=native.updCoordinateSet().get(i)
        if not c.isDependent(s):c.setLocked(s,False);c.setValue(s,0.,False)
    synchronize(s,couplers(native,s));native.realizePosition(s)
    height=vector(native.getMarkerSet().get('HD_2').getLocationInGround(s))[1]-min(
        vector(native.getMarkerSet().get(n).getLocationInGround(s))[1] for n in ('HL_L','HL_R'))
    out=Path(folder)/'articulated_prior.osim';m.printToXML(str(out))
    if cfg.get('scalar_ROM_binding'):
        from .optical_rom_binding import check
        from .artifacts import write_new
        write_new(Path(folder)/'scalar_ROM_binding.json',check(out,cfg))
    return out,float(height)


def scaled(template,groups,factors,mass,local=None):
    import opensim as osim
    m=osim.Model(str(template));scale_bodies(m,{b:f for group,f in zip(groups.values(),factors) for b in group},mass)
    if local is not None:
        for name,point in local.items():m.updMarkerSet().get(name).set_location(osim.Vec3(*point))
    m.finalizeConnections();return m


def body_frames(model,labels,q,bodies):
    state=model.initSystem();bindings=couplers(model,state);coords=model.updCoordinateSet()
    handles=[coords.get(n) for n in labels];objects=[model.getBodySet().get(b) for b in bodies]
    rotations=np.empty((len(q),len(bodies),3,3));origins=np.empty((len(q),len(bodies),3))
    for t,row in enumerate(q):
        for c,v in zip(handles,row):
            if not c.isDependent(state):c.setValue(state,float(v),False)
        synchronize(state,bindings);model.realizePosition(state)
        for j,b in enumerate(objects):rotations[t,j],origins[t,j]=transform(b,state)
    return rotations,origins


def initialize_root(model,points,names,root_names):
    """Four pelvis markers initialize only the scene pose before whole-body IK."""
    state=model.initSystem();model.realizePosition(state);coords=model.updCoordinateSet()
    indices=[names.index(n) for n in ('LASI','RASI','LPSI','RPSI')]
    valid=np.flatnonzero(np.isfinite(points[:,indices]).all((1,2)))
    if not len(valid):raise ValueError('No original reliable pelvis frame to initialize the root')
    target=points[valid[0],indices];markers=[model.getMarkerSet().get(names[i]) for i in indices]
    handles=[coords.get(n) for n in root_names];q=np.array([c.getValue(state) for c in handles])
    q[3:]+=target.mean(0)-np.array([vector(m.getLocationInGround(state)) for m in markers]).mean(0)
    def residual(values):
        for c,v in zip(handles,values):c.setValue(state,float(v),False)
        model.realizePosition(state)
        return (np.array([vector(m.getLocationInGround(state)) for m in markers])-target).ravel()
    fit=least_squares(residual,q,max_nfev=80,ftol=1e-9,xtol=1e-9,gtol=1e-9)
    for c,v in zip(handles,fit.x):c.setDefaultValue(float(v))
    synchronize(state,couplers(model,state))
    for c,_,_ in couplers(model,state):c.setDefaultValue(c.getValue(state))
    model.finalizeConnections()


def solve(model,points,times,names,folder,cfg):
    """Global IK on independent coordinates; every FK obeys native couplers exactly."""
    from .articulated_ik import ArticulatedIK
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    initialize_root(model,points,names,cfg['root_coordinates'])
    ik=ArticulatedIK(model,names);initial=np.array([c.getValue(ik.state) for c in ik.free])
    q=np.empty((len(points),len(ik.labels)));predicted=np.empty_like(points);statuses=[]
    for i,p in enumerate(points):
        initial,predicted[i],status=ik.solve_frame(p,initial,cfg['ik_accuracy'],cfg.get('ik_max_evaluations',60))
        q[i]=ik.coordinates();statuses.append(status)
        if (i+1)%1000==0:
            from .optical_pipeline import progress
            progress(folder/'progress.json',{'state':'solving','frames':i+1,'total_frames':len(points)})
    ranges={};violations=np.zeros(len(q),bool);max_coupling=0.
    for i,c in enumerate(ik.coords):
        if c.getDefaultClamped() and not c.isDependent(ik.state):
            excess=np.maximum(c.getRangeMin()-q[:,i],q[:,i]-c.getRangeMax());ranges[c.getName()]=float(np.maximum(excess,0).max())
            violations|=excess>cfg['coordinate_numeric_tolerance']
    from .artifacts import write_new
    write_new(folder/'solver.json',{'frames':statuses,'coordinate_names':ik.labels,
        'free_coordinates':[c.getName() for c in ik.free],'couplers_eliminated_exactly':len(ik.bindings)})
    return ik.labels,q,predicted,{'native_clamped_range_violation_frames':int(violations.sum()),
        'maximum_range_excess':ranges,'native_FK_reported':True,'pose_solver':'global_articulated_OSIM_IK',
        'converged_frames':sum(s['status']=='converged' for s in statuses),
        'numerical_failure_frames':sum(s['status']=='numerical_budget_exhausted' for s in statuses),
        'unobserved_frames':sum(s['status']=='no_original_reliable_points' for s in statuses),
        'couplers_enforced_by_exact_native_functions':len(ik.bindings),
        'approved_ROM_binding_status':'separate_required_check; native ranges do not grant gold ROM qualification'}
