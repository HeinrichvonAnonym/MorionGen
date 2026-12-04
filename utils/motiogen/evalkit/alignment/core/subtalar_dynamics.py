"""Native OpenSim numerical probes, with no force or inertia qualification.

InverseDynamicsSolver returns residual mobility forces ignoring constraint
reactions. All ForceSet components are disabled in the diagnostic STATE only;
gravity remains. Frozen OSIM bytes, inertia and muscle paths are never edited.
Reference: opensim-org/opensim-core, Simulation/InverseDynamicsSolver.cpp.
"""
import numpy as np
from ._io import verify_asset


class NativeDynamicsProbe:
    def __init__(self,model_ref,names):
        import opensim as osim
        verify_asset(model_ref);osim.Logger.setLevelString('error')
        self.osim=osim;self.model=osim.Model(model_ref['path']);self.state=self.model.initSystem();self.names=list(names)
        self.coords=[self.model.getCoordinateSet().get(n) for n in names]
        self.speeds=self.state.getNU()
        if self.speeds!=len(names):raise ValueError('Unregistered q/u dimensions')
        for c in self.coords:c.setSpeedValue(self.state,0.)
        self.u_indices=[]
        for c in self.coords:
            c.setSpeedValue(self.state,1.);u=self.vector(self.state.getU());indices=np.flatnonzero(u)
            if len(indices)!=1 or u[indices[0]]!=1:raise ValueError('Coordinate speed is not a direct native U slot')
            self.u_indices.append(int(indices[0]));c.setSpeedValue(self.state,0.)
        if len(set(self.u_indices))!=self.speeds:raise ValueError('Duplicate native speed slot')
        forces=self.model.getForceSet();self.disabled=[]
        for i in range(forces.getSize()):
            force=forces.get(i);force.setAppliesForce(self.state,False);self.disabled.append(force.getName())
            if force.appliesForce(self.state):raise ValueError('External/internal force component remained enabled')
        self.inverse=self.osim.InverseDynamicsSolver(self.model)
        muscles=self.model.getMuscles();self.muscles={}
        prefixes=('tibant','tibpost','perlong','perbrev','soleus','gasmed','gaslat','flexdig','flexhal','extdig','exthal','perter')
        for i in range(muscles.getSize()):
            m=muscles.get(i)
            if m.getName().startswith(prefixes):self.muscles[m.getName()]=m
        for side in ('l','r'):
            if not all(n+'_'+side in self.muscles for n in prefixes[:7]):raise ValueError('Required cross-ankle muscles missing')

    @staticmethod
    def vector(v):return np.array([v.get(i) for i in range(v.size())])

    def set_state(self,q,qd=None):
        if len(q)!=len(self.coords) or not np.isfinite(q).all():raise ValueError('Nonfinite or wrong-sized coordinates')
        for c,v in zip(self.coords,q):
            if v<c.getRangeMin()-1e-12 or v>c.getRangeMax()+1e-12:raise ValueError('Probe would leave original coordinate domain')
            c.setValue(self.state,float(v),False)
        for i,c in enumerate(self.coords):c.setSpeedValue(self.state,0. if qd is None else float(qd[i]))
        self.model.realizePosition(self.state)

    def geometry(self,q,side,points=True):
        self.set_state(q);names=[n for n in self.muscles if n.endswith('_'+side)];length=[];arms=[];counts=[];path_points=[]
        sub=self.model.getCoordinateSet().get('subtalar_angle_'+side);ankle=self.model.getCoordinateSet().get('ankle_angle_'+side)
        for name in names:
            gp=self.muscles[name].getGeometryPath();length.append(gp.getLength(self.state))
            arms.append([gp.computeMomentArm(self.state,sub),gp.computeMomentArm(self.state,ankle)])
            if points:
                pp=gp.getCurrentPath(self.state);pts=np.array([[pp.get(i).getLocationInGround(self.state).get(j) for j in range(3)] for i in range(pp.getSize())])
                counts.append(pp.getSize());path_points.append(pts)
                if not np.isfinite(pts).all():raise ValueError('Nonfinite native muscle path point')
        return dict(names=names,length_m=np.array(length),moment_arm_m=np.array(arms),path_point_counts=counts,path_points=path_points)

    def lengths(self,q,names):
        self.set_state(q)
        return np.array([self.muscles[n].getGeometryPath().getLength(self.state) for n in names])

    def derivative_error(self,q,side,h=1e-4):
        g=self.geometry(q,side,False);errors=[]
        for k,name in enumerate(('subtalar_angle_'+side,'ankle_angle_'+side)):
            i=self.names.index(name);c=self.coords[i];a=q.copy();b=q.copy()
            a[i]=max(c.getRangeMin(),q[i]-h);b[i]=min(c.getRangeMax(),q[i]+h)
            fd=-(self.lengths(b,g['names'])-self.lengths(a,g['names']))/(b[i]-a[i]);errors.append(fd-g['moment_arm_m'][:,k])
        return np.column_stack(errors)

    def inverse_dynamics(self,q,qd=None,qdd=None):
        self.set_state(q,qd);udot=self.osim.Vector(self.speeds,0.)
        if qdd is not None:
            if not np.isfinite(qdd).all():raise ValueError('Nonfinite acceleration')
            for i,u in enumerate(self.u_indices):udot.set(u,float(qdd[i]))
        self.model.realizeVelocity(self.state)
        native=self.vector(self.inverse.solve(self.state,udot))
        return native[self.u_indices]

    def mass_probe(self,q):
        zero=np.zeros(len(q));gravity=self.inverse_dynamics(q,zero,zero);columns=[]
        for i in range(len(q)):
            a=zero.copy();a[i]=1.;columns.append(self.inverse_dynamics(q,zero,a)-gravity)
        M=np.column_stack(columns);sv=np.linalg.svd(M,compute_uv=False)
        symmetry=float(np.max(abs(M-M.T))/max(np.max(abs(M)),1e-30))
        return dict(matrix=M,gravity_residual=gravity,condition=float(sv[0]/sv[-1]) if sv[-1]>0 else float('inf'),
            min_singular=float(sv[-1]),max_singular=float(sv[0]),relative_symmetry_error=symmetry,
            min_symmetric_eigenvalue=float(np.linalg.eigvalsh((M+M.T)/2).min()))

    def coordinate_speed_identity_error(self,q):
        """Verify these FunctionBased mobilities use qdot=u, rather than assume it."""
        errors=[]
        for i in range(len(q)):
            u=np.zeros(len(q));u[i]=1.;self.set_state(q,u);self.model.realizeVelocity(self.state)
            qdot=np.array([c.getQDotValue(self.state) for c in self.coords]);errors.append(np.max(abs(qdot-u)))
        return float(max(errors))


def continuity_metrics(lengths,arms,derivative_errors,thresholds):
    L=np.asarray(lengths);R=np.asarray(arms);D=np.asarray(derivative_errors)
    dL=np.max(abs(np.diff(L,axis=0)),axis=1);dR=np.max(abs(np.diff(R,axis=0)),axis=(1,2))
    return dict(finite=bool(np.isfinite(L).all() and np.isfinite(R).all() and np.isfinite(D).all()),
        length_positive=bool((L>0).all()),length_max_adjacent_step_m=float(dL.max(initial=0)),
        moment_arm_max_adjacent_step_m=float(dR.max(initial=0)),
        derivative_consistency_max_m=float(abs(D).max(initial=0)),
        derivative_warning_samples=int((np.max(abs(D),axis=(1,2))>thresholds['length_derivative_tolerance_m']).sum()),
        suspect_intervals=np.flatnonzero((dL>thresholds['adjacent_length_jump_m'])|(dR>thresholds['adjacent_moment_arm_jump_m'])).tolist(),
        mesh_collision_absence_proved=False,force_eligible=False,inertia_verified=False)
