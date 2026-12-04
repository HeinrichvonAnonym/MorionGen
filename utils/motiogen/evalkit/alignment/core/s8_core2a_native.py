"""Native accelerations, root ID and Cartesian child-subtree joint moments."""
import numpy as np
from .s8_core1_native import NativeClosure


class NativeDemand(NativeClosure):
    def __init__(self,path,names):
        super().__init__(path,names)
        self.body_names=list(self.bodies); self.bi={n:i for i,n in enumerate(self.body_names)}
        self.mass=np.array([b.getMass() for b in self.bodies.values()]); self.inertia=[]
        for b in self.bodies.values():
            I=b.getInertia();m=self.vec3(I.getMoments());p=self.vec3(I.getProducts())
            self.inertia.append([[m[0],p[0],p[1]],[p[0],m[1],p[2]],[p[1],p[2],m[2]]])
        self.inertia=np.array(self.inertia); self.joints=[];parents={}
        for i in range(self.model.getJointSet().getSize()):
            j=self.model.getJointSet().get(i)
            child=j.getChildFrame().findBaseFrame().getName();parent=j.getParentFrame().findBaseFrame().getName()
            parents[child]=parent
            if parent!='ground':self.joints.append(j)
        def descendant(body,root):
            while body!='ground':
                if body==root:return True
                body=parents[body]
            return False
        children=[j.getChildFrame().findBaseFrame().getName() for j in self.joints]
        self.subtree=np.array([[descendant(n,c) for n in self.body_names] for c in children])
        self.foot_subtree=np.array([[descendant('calcn_'+s,c) for s in ('l','r')] for c in children])
        self.accels=self.o.VectorOfSpatialVec()

    def demand(self,q,qd,qdd,t=0.,check_id=False):
        self.state_at(q,qd,t); self.model.realizeVelocity(self.state)
        u=self.o.Vector(self.state.getNU(),0.)
        for k,i in enumerate(self.u_indices):u.set(i,float(qdd[k]))
        self.model.getMatterSubsystem().calcBodyAccelerationFromUDot(self.state,u,self.accels)
        body_force=[];body_moment=[];origins=[];rotations=[];centers=[]
        gravity=self.vec3(self.model.getGravity())
        for k,b in enumerate(self.bodies.values()):
            X=b.getTransformInGround(self.state);R=np.array([[X.R().get(i,j) for j in range(3)] for i in range(3)])
            origin=self.vec3(X.p());r=R@self.vec3(b.getMassCenter());c=origin+r
            v=b.getVelocityInGround(self.state);omega=self.vec3(v.get(0))
            a=self.accels.get(int(b.getMobilizedBodyIndex()));alpha=self.vec3(a.get(0))
            acom=self.vec3(a.get(1))+np.cross(alpha,r)+np.cross(omega,np.cross(omega,r))
            f=self.mass[k]*(acom-gravity);I=R@self.inertia[k]@R.T
            m=I@alpha+np.cross(omega,I@omega)+np.cross(c,f)
            body_force.append(f);body_moment.append(m);origins.append(origin);rotations.append(R);centers.append(c)
        f=np.array(body_force);m=np.array(body_moment);required=np.r_[f.sum(0),m.sum(0)]
        jp=np.array([self.vec3(j.getChildFrame().getTransformInGround(self.state).p()) for j in self.joints])
        jm=self.subtree@m-np.cross(jp,self.subtree@f)
        generalized=self.vector(self.solver.solve(self.state,u))[self.u_indices]
        mismatch=0.
        if check_id:
            _,rf,rm=super().solve(q,qd,qdd,np.zeros((2,6)),t)
            rm+=np.cross(origins[self.bi['pelvis']],rf)
            mismatch=float(np.max(np.abs(required-np.r_[rf,rm])))
        return dict(required=required,joint_moments=jm,joint_points=jp,generalized=generalized,
            origin=np.array(origins),rotation=np.array(rotations),COM=np.average(centers,axis=0,weights=self.mass),
            native_balance_identity_error=mismatch)
