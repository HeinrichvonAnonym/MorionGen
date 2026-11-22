"""OpenSim fixed-model marker/rotation FK and exact constrained-coordinate Jacobians."""
import numpy as np

from .reference_optical_root import ROOT_NAMES
from .solver import cross_matrix


class OpticalModel:
    def __init__(self,path,marker_names,rotation_body_names,coordinate_names,seed):
        import opensim as osim
        from motiogen.evalkit.k.constraints import couplers
        self.osim=osim;self.model=osim.Model(str(path));self.state=self.model.initSystem();self.coords=self.model.getCoordinateSet();self.bindings=couplers(self.model,self.state)
        self.labels=list(coordinate_names);self.seed=np.asarray(seed,float);self.markers=[self.model.getMarkerSet().get(n) for n in marker_names]
        bodies=self.model.getBodySet();self.bodies=[bodies.get(n) for n in rotation_body_names]
        self.all_bodies=[bodies.get(i) for i in range(bodies.getSize())];self.body_names=[b.getName() for b in self.all_bodies];self.rotation_indices=[self.body_names.index(n)for n in rotation_body_names]
        self.active=[n for n in self.labels if n not in ROOT_NAMES and not self.coords.get(n).getLocked(self.state) and not self.coords.get(n).isDependent(self.state)]
        if any(self.coords.get(n).getMotionType()!=1 for n in self.active):raise ValueError('This reference solver requires non-root independent rotation coordinates')
        self.cols=[self.labels.index(n) for n in self.active];self.handles=[self.coords.get(n) for n in self.active]
        self.lower=np.array([c.getRangeMin() for c in self.handles]);self.upper=np.array([c.getRangeMax() for c in self.handles])
        self.on_body=osim.SimTKArrayMobilizedBodyIndex();self.station=osim.SimTKArrayVec3()
        self.marker_bodies=[];self.marker_points=[]
        for marker in self.markers:
            parent=marker.getParentFrame();base=parent.findBaseFrame();self.on_body.push_back(bodies.get(base.getName()).getMobilizedBodyIndex())
            point=parent.findStationLocationInAnotherFrame(self.state,marker.get_location(),base);self.station.push_back(point)
            self.marker_bodies.append(self.body_names.index(base.getName()));self.marker_points.append([point[i]for i in range(3)])
        self.marker_bodies=np.array(self.marker_bodies);self.marker_points=np.array(self.marker_points)
        self.frame_bodies=osim.SimTKArrayMobilizedBodyIndex();self.frame_points=osim.SimTKArrayVec3()
        for body in self.bodies:self.frame_bodies.push_back(body.getMobilizedBodyIndex());self.frame_points.push_back(osim.Vec3(0))
        # The constant Coordinate-speed -> mobility map is obtained once. Only
        # declared coupler derivatives depend on pose; avoid O(Q²) SWIG writes
        # at every frame/Jacobian evaluation.
        for i in range(self.coords.getSize()):self.coords.get(i).setSpeedValue(self.state,0.)
        self.u_from_coordinate=np.empty((self.state.getNU(),len(self.labels)))
        for i,name in enumerate(self.labels):
            c=self.coords.get(name);c.setSpeedValue(self.state,1.);self.u_from_coordinate[:,i]=self.state.getU().to_numpy();c.setSpeedValue(self.state,0.)

    def set_pose(self,frame,x):
        from motiogen.evalkit.k.constraints import synchronize
        for name,value in zip(self.labels,self.seed[frame]):self.coords.get(name).setValue(self.state,float(value),False)
        for handle,value in zip(self.handles,x):handle.setValue(self.state,float(value),False)
        synchronize(self.state,self.bindings);self.model.realizePosition(self.state)

    def full_body_values(self,frame,x):
        self.set_pose(frame,x)
        rotations=[];origins=[]
        for body in self.all_bodies:
            transform=body.getTransformInGround(self.state);r=transform.R();p=transform.p();rotations.append([[r.get(i,j)for j in range(3)]for i in range(3)]);origins.append([p[i]for i in range(3)])
        return np.array(rotations),np.array(origins)

    def values(self,frame,x):
        rotations,origins=self.full_body_values(frame,x)
        positions=np.einsum('mij,mj->mi',rotations[self.marker_bodies],self.marker_points)+origins[self.marker_bodies]
        return positions,rotations[self.rotation_indices]

    def jacobians(self,frame,x):
        self.set_pose(frame,x);o=self.osim;s=self.state;cs=self.coords
        # Coordinate speeds for this CustomJoint/PinJoint source model are qdot.
        # Coupled speeds are evaluated by the declared function chain rule.
        # Finite-difference tests verify the complete map, including patellae.
        derivative=np.zeros((len(self.labels),len(self.active)));derivative[self.cols,np.arange(len(self.active))]=1.
        for dependent,independent,function in self.bindings:
            values=o.Vector([c.getValue(s) for c in independent]);derivative[self.labels.index(dependent.getName())]=sum(function.calcDerivative([k],values)*derivative[self.labels.index(c.getName())]for k,c in enumerate(independent))
        chain=self.u_from_coordinate@derivative
        matter=self.model.getMatterSubsystem();jm=o.Matrix();jr=o.Matrix();matter.calcStationJacobian(s,self.on_body,self.station,jm);matter.calcFrameJacobian(s,self.frame_bodies,self.frame_points,jr)
        positions=(jm.to_numpy()@chain).reshape(len(self.markers),3,-1)
        frame_j=(jr.to_numpy()@chain).reshape(len(self.bodies),6,-1);rotation=[]
        for b,body in enumerate(self.bodies):
            r=np.array([[body.getTransformInGround(s).R().get(i,j) for j in range(3)] for i in range(3)])
            rotation.append(np.stack([cross_matrix(frame_j[b,:3,j])@r for j in range(len(self.active))],axis=-1))
        return positions,np.array(rotation)
