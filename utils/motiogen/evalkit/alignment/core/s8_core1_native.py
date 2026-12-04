"""Native OpenSim 4.6 ID with explicit measured loads; no fitting or RRA."""
import numpy as np


class NativeClosure:
    def __init__(self, path, names):
        import opensim as o
        o.Logger.removeFileSink(); o.Logger.setLevelString('error')
        self.o = o; self.model = o.Model(str(path)); self.names = list(names)
        self.loads = []; self.functions = []
        for side in ('l', 'r'):
            f = o.PrescribedForce()
            f.setName('X_gold_' + side); f.setBodyName('/bodyset/calcn_' + side)
            f.setForceIsInGlobalFrame(True); f.setPointIsInGlobalFrame(True)
            f.setPointFunctions(o.Constant(0), o.Constant(0), o.Constant(0))
            f.setForceFunctions(o.Constant(0), o.Constant(0), o.Constant(0))
            f.setTorqueFunctions(o.Constant(0), o.Constant(0), o.Constant(0))
            self.model.addForce(f); self.loads.append(f)
        self.state = self.model.initSystem()
        self.coords = [self.model.getCoordinateSet().get(n) for n in names]
        self.bodies = {self.model.getBodySet().get(i).getName(): self.model.getBodySet().get(i)
                       for i in range(self.model.getBodySet().getSize())}
        self.u_indices = []
        for c in self.coords: c.setSpeedValue(self.state, 0.)
        for c in self.coords:
            c.setSpeedValue(self.state, 1.)
            ids = np.flatnonzero(self.vector(self.state.getU()))
            if len(ids) != 1: raise ValueError('non_direct_coordinate_speed')
            self.u_indices.append(int(ids[0])); c.setSpeedValue(self.state, 0.)
        if len(set(self.u_indices)) != self.state.getNU():
            raise ValueError('native_speed_mapping')
        self.disabled = []
        for i in range(self.model.getForceSet().getSize()):
            f = self.model.getForceSet().get(i)
            enabled = f.getName() in ('X_gold_l', 'X_gold_r')
            f.setAppliesForce(self.state, enabled)
            if not enabled: self.disabled.append(f.getName())
        for f in self.loads:
            self.functions.append([o.Constant.safeDownCast(s.get(i)) for s in
                                   (f.updForceFunctions(), f.updTorqueFunctions()) for i in range(3)])
        self.solver = o.InverseDynamicsSolver(self.model)
        self.root_indices = [self.names.index(n) for n in
            ('pelvis_tilt','pelvis_list','pelvis_rotation','pelvis_tx','pelvis_ty','pelvis_tz')]

    @staticmethod
    def vector(v):
        return np.array([v.get(i) for i in range(v.size())])

    @staticmethod
    def vec3(v):
        return np.array([v.get(i) for i in range(3)])

    def state_at(self, q, qd=None, time=0.):
        if len(q) != len(self.coords) or not np.isfinite(q).all():
            raise ValueError('invalid_q')
        self.state.setTime(float(time))
        for i, (c, v) in enumerate(zip(self.coords, q)):
            if v < c.getRangeMin()-1e-10 or v > c.getRangeMax()+1e-10:
                raise ValueError('coordinate_domain')
            c.setValue(self.state, float(v), False)
            c.setSpeedValue(self.state, 0. if qd is None else float(qd[i]))
        self.model.realizePosition(self.state)

    def geometry(self, q):
        self.state_at(q)
        transforms = {}
        for name in ('calcn_l', 'calcn_r', 'toes_l', 'toes_r'):
            t = self.bodies[name].getTransformInGround(self.state)
            transforms[name] = (np.array([[t.R().get(i,j) for j in range(3)] for i in range(3)]), self.vec3(t.p()))
        return self.vec3(self.model.calcMassCenterPosition(self.state)), transforms

    def solve(self, q, qd, qdd, wrench, time=0.):
        if np.shape(wrench) != (2,6) or not np.isfinite(wrench).all():
            raise ValueError('unknown_wrench_not_zero')
        self.state_at(q, qd, time)
        for functions, values in zip(self.functions, wrench):
            for f, v in zip(functions, values): f.setValue(float(v))
        self.state.invalidateAllCacheAtOrAbove(self.o.Stage(self.o.Stage.Dynamics))
        a = self.o.Vector(self.state.getNU(), 0.)
        for k, i in enumerate(self.u_indices): a.set(i, float(qdd[k]))
        self.model.realizeVelocity(self.state)
        generalized = self.vector(self.solver.solve(self.state, a))[self.u_indices]
        # Jacobian of pelvis spatial velocity wrt the six root speeds. Its
        # transpose maps a ground wrench at pelvis origin to generalized force.
        J = np.zeros((6,6))
        for c in self.coords: c.setSpeedValue(self.state, 0.)
        for col, index in enumerate(self.root_indices):
            self.coords[index].setSpeedValue(self.state, 1.)
            self.model.realizeVelocity(self.state)
            v = self.bodies['pelvis'].getVelocityInGround(self.state)
            J[:3,col] = self.vec3(v.get(0)); J[3:,col] = self.vec3(v.get(1))
            self.coords[index].setSpeedValue(self.state, 0.)
        if np.linalg.cond(J) > 1e10: raise ValueError('singular_root_virtual_power_map')
        spatial = np.linalg.solve(J.T, generalized[self.root_indices])
        return generalized, spatial[3:], spatial[:3]
