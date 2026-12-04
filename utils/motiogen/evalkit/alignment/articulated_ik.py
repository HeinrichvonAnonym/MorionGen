"""Global marker IK in independent OSIM coordinates with exact native couplers.

The Simbody station Jacobian is composed with the derivatives of the model's
coordinate couplers and qdot-to-u map. This eliminates dependent coordinates
from optimization instead of asking a generic assembler to satisfy them softly.
"""
import numpy as np
from scipy.optimize import least_squares
from ..k.constraints import couplers,synchronize


class ArticulatedIK:
    def __init__(self,model,names):
        import opensim as osim
        self.o=osim;self.model=model;self.state=model.initSystem();self.matter=model.getMatterSubsystem()
        self.coords=[model.updCoordinateSet().get(i) for i in range(model.getCoordinateSet().getSize())]
        self.labels=[c.getName() for c in self.coords];self.bindings=couplers(model,self.state)
        self.free=[c for c in self.coords if not c.isDependent(self.state) and not c.getLocked(self.state)]
        self.qindices={}
        for c in self.coords:
            value=c.getValue(self.state);before=self.state.getQ().to_numpy().copy()
            c.setValue(self.state,value+1e-7,False);delta=self.state.getQ().to_numpy()-before
            i=int(np.argmax(np.abs(delta)))
            if abs(delta[i]-1e-7)>1e-12 or np.count_nonzero(abs(delta)>1e-12)!=1:
                raise ValueError('Coordinate-to-Simbody-q mapping is not scalar')
            self.qindices[c.getName()]=i;c.setValue(self.state,value,False)
        if len(set(self.qindices.values()))!=len(self.coords):raise ValueError('Repeated q indices')
        # Dependency order is explicit rather than relying on ConstraintSet order.
        pending=list(self.bindings);ordered=[];ready={c.getName() for c in self.coords if not c.isDependent(self.state)}
        while pending:
            valid=[b for b in pending if all(c.getName() in ready for c in b[1])]
            if not valid:raise ValueError('Cyclic coordinate couplers are unsupported')
            for b in valid:ordered.append(b);ready.add(b[0].getName());pending.remove(b)
        self.bindings=ordered
        synchronize(self.state,self.bindings);model.realizePosition(self.state)
        self.coupling_data=[(dep,ind,fn,osim.Vector(len(ind),0.)) for dep,ind,fn in self.bindings]
        self.markers=[model.getMarkerSet().get(n) for n in names]
        self.bodies=osim.SimTKArrayMobilizedBodyIndex();self.stations=osim.SimTKArrayVec3()
        for marker in self.markers:
            parent=marker.getParentFrame();base=parent.findBaseFrame()
            self.bodies.push_back(osim.PhysicalFrame.safeDownCast(base).getMobilizedBodyIndex())
            station=parent.findStationLocationInAnotherFrame(self.state,marker.get_location(),base)
            self.stations.push_back(station)
        self.native_jac=osim.Matrix();self.dq=np.zeros((self.state.getNQ(),len(self.free)))
        self.lo=np.array([c.getRangeMin() if c.getDefaultClamped() else -np.inf for c in self.free])
        self.hi=np.array([c.getRangeMax() if c.getDefaultClamped() else np.inf for c in self.free])
        self.last_x=None
        self.speed_inputs=[osim.Vector(self.state.getNQ(),0.) for _ in self.free]
        self.speed_output=osim.Vector(self.state.getNU(),0.)

    def evaluate(self,x,jacobian=False):
        if self.last_x is None or not np.array_equal(x,self.last_x):
            for c,v in zip(self.free,x):c.setValue(self.state,float(v),False)
            for dep,ind,fn,values in self.coupling_data:
                for j,c in enumerate(ind):values.set(j,c.getValue(self.state))
                dep.setValue(self.state,fn.calcValue(values),False)
            self.model.realizePosition(self.state)
            locations=[m.getLocationInGround(self.state) for m in self.markers]
            self.p=np.array([[p.get(i) for i in range(3)] for p in locations])
            self.last_x=np.asarray(x).copy();self.jac=None
        if not jacobian:return self.p
        if self.jac is None:
            osim=self.o;self.dq.fill(0)
            for j,c in enumerate(self.free):self.dq[self.qindices[c.getName()],j]=1.
            for dep,ind,fn,values in self.coupling_data:
                row=self.qindices[dep.getName()]
                for j,c in enumerate(ind):
                    self.dq[row]+=fn.calcDerivative([j],values)*self.dq[self.qindices[c.getName()]]
            # CustomJoint need not be assumed to have an identity speed mapping.
            tangent=np.empty((self.state.getNU(),len(self.free)))
            for j in range(len(self.free)):
                v=self.speed_inputs[j];v.setToZero()
                for i in np.flatnonzero(self.dq[:,j]):v.set(int(i),self.dq[i,j])
                self.matter.multiplyByNInv(self.state,False,v,self.speed_output)
                tangent[:,j]=self.speed_output.to_numpy()
            self.matter.calcStationJacobian(self.state,self.bodies,self.stations,self.native_jac)
            self.jac=self.native_jac.to_numpy()@tangent
        return self.jac

    def solve_frame(self,points,initial,accuracy,max_evaluations):
        finite=np.isfinite(points).all(1);mask=np.repeat(finite,3)
        if not finite.any():
            self.evaluate(initial)
            return initial,self.p.copy(),{'status':'no_original_reliable_points','nfev':0,'optimality':None}
        def residual(x):return (self.evaluate(x)-points).ravel()[mask]
        def jac(x):return self.evaluate(x,True)[mask]
        fit=least_squares(residual,np.clip(initial,self.lo+1e-12,self.hi-1e-12),jac=jac,bounds=(self.lo,self.hi),
            ftol=accuracy,xtol=accuracy,gtol=accuracy,max_nfev=max_evaluations)
        p=self.evaluate(fit.x).copy()
        return fit.x,p,{'status':'converged' if fit.success else 'numerical_budget_exhausted','nfev':int(fit.nfev),'optimality':float(fit.optimality)}

    def coordinates(self):return np.array([c.getValue(self.state) for c in self.coords])
