import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment.surface_frame_calibration import calibrate_surface_frame,apply_surface_frame,rotation_jacobian


def test_rotation_differential_matches_independent_finite_perturbations():
    for v in [np.zeros(3),np.array([.13,-.35,.07]),np.array([.4,1.,-2.])]:
        delta=np.eye(3)*1e-6
        numeric=np.column_stack([((Rotation.from_rotvec(v+x).as_matrix()-Rotation.from_rotvec(v-x).as_matrix())/2e-6).ravel() for x in delta])
        np.testing.assert_allclose(rotation_jacobian(v),numeric,atol=5e-10,rtol=0)


def fixture():
    rng=np.random.default_rng(614);truth=np.eye(4)
    truth[:3,:3]=Rotation.from_rotvec([.13,-.35,.07]).as_matrix();truth[:3,3]=[.1,-.2,.03]
    sites=rng.normal(size=(4,3))*.2;records=[]
    for n in [137,29]:
        r=Rotation.random(n*4,random_state=rng).as_matrix().reshape(n,4,3,3)
        p=rng.normal(size=(n,4,3))*.4
        y=np.einsum('tmij,mj->tmi',r,sites)+p
        x=np.einsum('ji,tmj->tmi',truth[:3,:3],y-truth[None,None,:3,3])
        records.append({'surface_points':x,'site_rotations':r,'site_origins':p,'valid':np.ones((n,4),bool)})
    return truth,sites,records


def test_known_fixed_frame_and_sites_recover_without_joint_or_pose_fit():
    truth,sites,records=fixture();records[0]['valid'][:,1]=False
    mapping,local,report=calibrate_surface_frame(records,np.eye(4),dict(ftol=1e-12,xtol=1e-12,gtol=1e-12,max_nfev=200))
    np.testing.assert_allclose(mapping,truth,atol=1e-9)
    np.testing.assert_allclose(local,sites,atol=1e-9)
    assert report['site_records_observed']==[2,1,2,2]
    assert not report['A_qualified'] and not report['joint_parameters_changed']
    assert report['K_degrees_of_freedom_added']==0
    observed=apply_surface_frame(records[1],mapping)
    np.testing.assert_allclose(observed,np.tile(sites,(29,1,1)),atol=1e-9)
    records[1]['surface_points']+=.01
    assert np.max(abs(apply_surface_frame(records[1],mapping)-sites))>.01


def test_no_motion_does_not_manufacture_a_unique_frame_or_missing_site():
    truth,sites,records=fixture()
    for record in records:
        for key in ['surface_points','site_rotations','site_origins']:
            record[key][:]=record[key][0]
    records[1]={k:v.copy() for k,v in records[0].items()}
    with pytest.raises(ValueError,match='unidentifiable|semidefinite'):
        calibrate_surface_frame(records,np.eye(4),dict(max_nfev=200))
    for record in records:record['valid'][:,0]=False
    with pytest.raises(ValueError,match='absent from both'):
        calibrate_surface_frame(records,np.eye(4),dict(max_nfev=200))
