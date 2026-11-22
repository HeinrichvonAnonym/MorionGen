"""Optical-only temporal reference: physical invariance, missingness and exact derivatives."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.x.temporal_optics import marker_noise,rigid_rotations,angle_noise
from motiogen.evalkit.x.temporal_objective import OpticalTrajectoryObjective


class AnalyticModel:
    active=['hinge'];lower=np.array([-10.]);upper=np.array([10.])
    points=np.array([[.2,0.,0.],[0.,.3,0.],[0.,0.,.1]])
    def __init__(self,world=None):self.world=np.eye(3) if world is None else world
    def values(self,frame,x):
        r=self.world@Rotation.from_rotvec([0.,0.,x[0]]).as_matrix()
        return self.points@r.T,r[None]
    def jacobians(self,frame,x):
        r=Rotation.from_rotvec([0.,0.,x[0]]).as_matrix();dr=self.world@np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,0.]])@r
        return (self.points@dr.T)[:,:,None],dr[None,:,:,None]


def objective(world=None,missing=False):
    t=np.arange(9)*.004;model=AnalyticModel(world);truth=np.linspace(2.9,3.4,len(t));observed=np.array([model.values(i,[x])[0]for i,x in enumerate(truth)])
    rotations=np.array([model.values(i,[x])[1]for i,x in enumerate(truth)]);valid=np.ones((len(t),1),bool)
    if missing:rotations[4]=np.nan;valid[4]=False
    return OpticalTrajectoryObjective(model,observed,t,rotations,valid,np.array([.001]),.0001,250.),truth


def test_rotation_rate_tracks_optical_motion_instead_of_penalizing_fast_true_rotation():
    obj,truth=objective();cost=obj.costs(truth+.15)
    assert cost['marker_position_cost_m2']>0
    assert cost['rotation_error_rate_cost_m2']<1e-25


def test_temporal_objective_is_invariant_to_world_frame_rotation():
    a,truth=objective();b,_=objective(Rotation.from_euler('xyz',[.7,.3,-.8]).as_matrix());x=truth+np.linspace(-.02,.04,len(truth))
    np.testing.assert_allclose(a.residual(x)@a.residual(x),b.residual(x)@b.residual(x),atol=1e-16)


def test_sparse_temporal_derivative_matches_independent_finite_difference_across_pi():
    obj,truth=objective();x=truth+np.linspace(-.02,.04,len(truth));h=1e-6
    numeric=np.stack([(obj.residual(x+np.eye(len(x))[i]*h)-obj.residual(x-np.eye(len(x))[i]*h))/(2*h)for i in range(len(x))],axis=1)
    np.testing.assert_allclose(obj.jacobian(x).toarray(),numeric,atol=1e-8,rtol=1e-6)


def test_missing_rotation_cannot_remove_available_marker_measurements():
    obj,truth=objective(missing=True);x=truth.copy();x[4]+=.8;cost=obj.costs(x)
    assert obj.mask.sum()==9*3*3
    assert cost['marker_position_cost_m2']>0
    assert cost['rotation_error_rate_cost_m2']<1e-25
    assert np.isnan(obj.optical_rotations[4]).all()


def test_rigid_observation_and_noise_preserve_missingness_and_units():
    rng=np.random.default_rng(17);points=np.array([[0.,0.,0.],[.2,0.,0.],[0.,.3,0.],[0.,0.,.4]])
    r=Rotation.from_euler('xyz',rng.normal(size=(21,3))).as_matrix();observed=points@np.swapaxes(r,-1,-2)+np.array([1.,2.,3.]);observed[5,:2]=np.nan
    recovered,valid,error=rigid_rotations(points,observed)
    np.testing.assert_allclose(recovered[valid],r[valid],atol=1e-14)
    assert not valid[5] and np.isnan(recovered[5]).all() and np.nanmax(error)<1e-14
    static=np.tile(points,(1001,1,1))+rng.normal(scale=.001,size=(1001,4,3));sigma=marker_noise(static)
    assert .0009<sigma<.0011
    sr,sv,_=rigid_rotations(points,static);scale,receipt=angle_noise(points,sr,sv,sigma)
    assert scale>=receipt['geometry_noise_rad']>0
    np.testing.assert_allclose(marker_noise(static*1000),sigma*1000,rtol=1e-12)


def test_model_jacobians_include_coordinate_couplers_and_original_root(tmp_path,monkeypatch):
    import opensim as o
    from motiogen.evalkit.x.temporal_fk import OpticalModel
    from test_evalkit_x_reference_ik import known_model
    monkeypatch.chdir(tmp_path);o.Logger.removeFileSink();path=tmp_path/'model.osim';known_model(path)
    m=o.Model(str(path));torso=m.updBodySet().get('torso');child=o.Body('distal',1.,o.Vec3(0),o.Inertia(.1));joint=o.PinJoint('coupled_joint',torso,o.Vec3(.1,.3,0),o.Vec3(0),child,o.Vec3(0),o.Vec3(0));joint.upd_coordinates(0).setName('dependent_angle');m.addBody(child);m.addJoint(joint)
    constraint=o.CoordinateCouplerConstraint();constraint.setName('coupling');names=o.ArrayStr();names.append('back_angle');constraint.setIndependentCoordinateNames(names);constraint.setDependentCoordinateName('dependent_angle');constraint.setFunction(o.PolynomialFunction(o.Vector([.1,.7,.2])));m.addConstraint(constraint)
    m.addMarker(o.Marker('distal_marker',child,o.Vec3(.1,.2,.1)));m.finalizeConnections();s=m.initSystem();labels=[m.getCoordinateSet().get(i).getName()for i in range(m.getCoordinateSet().getSize())];seed=np.zeros((2,len(labels)));seed[:,labels.index('pelvis_rotation')]=.6;m.printToXML(str(path))
    marker_names=[m.getMarkerSet().get(i).getName()for i in range(m.getMarkerSet().getSize())];model=OpticalModel(path,marker_names,['torso','distal'],labels,seed)
    assert model.active==['back_angle'];x=np.array([.4]);jp,jr=model.jacobians(0,x);h=1e-6;pa,ra=model.values(0,x+h);pb,rb=model.values(0,x-h)
    np.testing.assert_allclose(jp[...,0],(pa-pb)/(2*h),atol=2e-9);np.testing.assert_allclose(jr[...,0],(ra-rb)/(2*h),atol=2e-9)


def test_correlated_optical_discrepancy_scales_do_not_depend_on_world_frame():
    from motiogen.evalkit.x.temporal_optics import correlated_optical_scales
    rng=np.random.default_rng(9);local=np.array([[0.,0.,0.],[.2,0.,0.],[0.,.3,0.],[0.,0.,.4]])
    static=np.tile(local,(101,1,1))+rng.normal(scale=.0001,size=(101,4,3))
    dynamic=np.tile(local,(201,1,1))+np.linspace(0,.01,201)[:,None,None]*rng.normal(size=(1,4,3))+rng.normal(scale=.0001,size=(201,4,3))
    sr,sv,_=rigid_rotations(local,static);r,v,_=rigid_rotations(local,dynamic)
    a,angles,_=correlated_optical_scales([(local,dynamic,r,v,static,sr,sv)])
    world=Rotation.from_euler('xyz',[.2,.8,-.1]).as_matrix();translation=np.array([1.,2.,3.]);b,other,_=correlated_optical_scales([(local,dynamic@world.T+translation,world@r,v,static@world.T+translation,world@sr,sv)])
    np.testing.assert_allclose(a,b,atol=1e-14);np.testing.assert_allclose(angles,other,atol=1e-14)
    assert a>.0001


def test_projected_sparse_optimizer_respects_bounds_and_true_objective():
    from scipy import sparse
    from motiogen.evalkit.x.temporal_optimizer import solve
    class Linear:
        n=1;lower=np.array([-1.,-1.]);upper=np.array([1.,1.])
        def residual(self,x):return x-np.array([2.,.3])
        def jacobian(self,x):return sparse.eye(2,format='csr')
    fit=solve(Linear(),np.zeros(2),dict(max_nfev=100,gtol=1e-8,ftol=1e-8,xtol=1e-8))
    assert fit.success
    np.testing.assert_allclose(fit.x,[1.,.3],atol=1e-7)
    assert all(h['cost_after']<=h['cost_before']for h in fit.history)


def test_projected_sparse_optimizer_fits_the_physical_rotation_objective():
    from motiogen.evalkit.x.temporal_optimizer import solve
    obj,truth=objective();fit=solve(obj,truth+.2,dict(max_nfev=100,gtol=1e-8,ftol=1e-8,xtol=1e-8))
    assert fit.success
    np.testing.assert_allclose(fit.x,truth,atol=1e-6)
