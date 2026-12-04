import sys,unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'utils'),str(ROOT/'utils/motiogen')]
import opensim as osim
osim.Logger.setLevelString('error')
import biomech
from motiogen.evalkit.k.k4_fitting import resample_native
from motiogen.evalkit.k.resampling import audit_model,interpolate_rotations
from motiogen.evalkit.k.refinement import grouped_pseudo_huber


class FallbackProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model=osim.Model(str(biomech.MODEL));state=model.initSystem();cs=model.getCoordinateSet()
        cls.labels=[cs.get(i).getName() for i in range(cs.getSize())]
        cls.row=np.array([cs.get(n).getValue(state)*(180/np.pi if cs.get(n).getMotionType()==1 else 1) for n in cls.labels])
        cls.joint=audit_model(biomech.MODEL)['joints']['acromial_r']
    def near_pole_case(self):
        names=self.joint['rotation_coordinates'];cols=[self.labels.index(n) for n in names]
        q=np.tile(self.row,(2,1));q[0,cols]=(80,85,85);q[1,cols]=(-80,85,-85)
        t=np.array([0.,1.]);new,linear=resample_native(t,self.labels,q,10)
        return q,t,new,linear,cols
    def geodesic_error(self,q,t,new,out,cols):
        order,signs=self.joint['order'],np.asarray(self.joint['signs'])
        native=Rotation.from_euler(order,np.deg2rad(q[:,cols])*signs)
        actual=Rotation.from_euler(order,np.deg2rad(out[:,cols])*signs)
        return np.rad2deg((Slerp(t,native)(new).inv()*actual).magnitude())
    def test_default_fallback_keeps_linear_coordinates(self):
        q,t,new,linear,cols=self.near_pole_case()
        out,receipt=interpolate_rotations(biomech.MODEL,self.labels,q,t,new,linear)
        self.assertEqual(receipt['counts']['acromial_r']['fallback_intervals'],1)
        np.testing.assert_array_equal(out[:,cols],linear[:,cols])
        self.assertGreater(self.geodesic_error(q,t,new,out,cols).max(),90.)
    def test_projection_returns_to_geodesic_inside_domain(self):
        q,t,new,linear,cols=self.near_pole_case()
        out,receipt=interpolate_rotations(biomech.MODEL,self.labels,q,t,new,linear,'geodesic_projection')
        error=self.geodesic_error(q,t,new,out,cols)
        self.assertLess(error.max(),1.)
        self.assertLessEqual(receipt['counts']['acromial_r']['fallback_projection']['max_geodesic_error_after_deg'],1.)
        np.testing.assert_allclose(out[[0,-1]][:,cols],q[:,cols],atol=1e-9)
        bounds=np.rad2deg([self.joint['coordinates'][n]['range_rad'] for n in self.joint['rotation_coordinates']])
        self.assertTrue(np.all(out[:,cols]>=bounds[:,0]-1e-7) and np.all(out[:,cols]<=bounds[:,1]+1e-7))
    def test_unknown_policy_is_rejected(self):
        q,t,new,linear,_=self.near_pole_case()
        with self.assertRaises(ValueError):interpolate_rotations(biomech.MODEL,self.labels,q,t,new,linear,'clip')


class RangeWitnessTests(unittest.TestCase):
    def test_knee_interval_is_model_exact_and_bounds_excess(self):
        from motiogen.evalkit.k.actor_prior.reachability import reachable,witnesses
        bound=reachable(biomech.MODEL)['right_knee'];low,high=bound['interval_deg']
        self.assertLess(bound['invariance_drift_deg'],1e-6)
        self.assertLess(abs(high-bound['range_deg'][1]),2.)
        names=['right_hip','right_knee','right_ankle']
        bend=lambda deg:np.array([[0,.4,0],[0,0,0],[0,-.4*np.cos(np.deg2rad(deg)),.4*np.sin(np.deg2rad(deg))]])
        P=np.stack([bend(d) for d in (30.,high+20.,high+20.)])
        w=witnesses(biomech.MODEL,P,names)['right_knee']
        self.assertEqual(w['frames_outside'],2)
        self.assertAlmostEqual(w['excess_max_deg'],20-bound['sampling_tolerance_deg'],places=6)
    def test_free_subtalar_drops_only_the_foot_witness(self):
        import tempfile
        from motiogen.evalkit.k.actor_prior.reachability import reachable
        model=osim.Model(str(biomech.MODEL))
        for side in 'lr':model.getCoordinateSet().get(f'subtalar_angle_{side}').setDefaultLocked(False)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'free_subtalar.osim';model.printToXML(str(path))
            bound=reachable(path)
        for side in ('left','right'):
            self.assertTrue(bound[f'{side}_foot']['not_single_coordinate'])
            self.assertLess(bound[f'{side}_knee']['invariance_drift_deg'],1e-6)
            self.assertIn('interval_deg',bound[f'{side}_knee'])


class GroupedLossTests(unittest.TestCase):
    def test_quadratic_inside_bounded_growth_outside(self):
        small=np.array([[1e-3,0,0]]);large=np.array([[0,30.,40.]])
        self.assertAlmostEqual(float(np.sum(grouped_pseudo_huber(small)**2)),1e-6,places=10)
        self.assertAlmostEqual(float(np.sum(grouped_pseudo_huber(large)**2)),2*(np.sqrt(1+50.**2)-1),places=8)
        direction=grouped_pseudo_huber(large)[0];np.testing.assert_allclose(direction/np.linalg.norm(direction),[0,.6,.8])
    def test_trajectory_robust_groups_match_loss_and_jacobian(self):
        from motiogen.evalkit.k.trajectory_objective import TrajectoryObjective
        rng=np.random.default_rng(3);A=rng.normal(size=(6,2))
        feature=lambda i,x:np.tanh(A@x)*(1+i)
        target=rng.normal(size=(3,6))*2;times=np.array([0.,.1,.2]);scales=np.r_[.5,.5,.5,1,1,1]
        make=lambda robust:TrajectoryObjective(feature,target,times,scales,np.arange(3,6),1.,.5,-np.ones(2)*3,np.ones(2)*3,
                                               step=1e-7,violation_groups=[(0,3),(3,6)],violation_weight=4.,robust_groups=robust)
        x=rng.normal(size=6)*.5;plain,robust=make(()),make([1])
        r0,r1=plain.residual(x),robust.residual(x)
        np.testing.assert_array_equal(r0[:18].reshape(3,6)[:,:3],r1[:18].reshape(3,6)[:,:3])
        np.testing.assert_array_equal(r0[18:-6],r1[18:-6])
        local=(np.asarray([feature(i,row) for i,row in enumerate(x.reshape(3,2))])-target)/scales
        np.testing.assert_allclose(r1[:18].reshape(3,6)[:,3:],grouped_pseudo_huber(local[:,3:]),atol=1e-12)
        self.assertTrue(np.all(r1.reshape(-1)[-6:].reshape(3,2)[:,1]==0))
        numeric=np.stack([(robust.residual(x+e)-robust.residual(x-e))/2e-6 for e in np.eye(6)*1e-6],axis=1)
        np.testing.assert_allclose(robust.jacobian(x).toarray(),numeric,atol=1e-5)


if __name__=='__main__':unittest.main()
