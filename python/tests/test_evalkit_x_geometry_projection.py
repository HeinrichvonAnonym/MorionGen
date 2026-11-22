"""Flattening a sole proxy loses rotation equivariance; quantify, do not hide it."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.x.geometry_review import planarization_bound


def test_pitched_mesh_height_becomes_horizontal_extent():
    rotations=Rotation.from_euler('x',np.array([0,30,90])[:,None],degrees=True).as_matrix()
    bound=planarization_bound(.06,rotations)
    np.testing.assert_allclose(bound,[0.,.03,.06],atol=1e-16)
    # Two points above the static sole plane: flattening before a 90-degree
    # rotation discards a real 6 cm projected extent of the unchanged geometry.
    points=np.array([[0.,0.,0.],[0.,.06,0.]])
    full=(points@rotations[2].T)[:,[0,2]]
    flat=points.copy();flat[:,1]=0.;flat=(flat@rotations[2].T)[:,[0,2]]
    assert abs(np.ptp(full[:,1])-.06)<1e-16 and np.ptp(flat[:,1])==0


def test_bound_controls_all_matched_points_under_arbitrary_rotation():
    rng=np.random.default_rng(31);points=rng.random((100,3));points[:,1]*=.04
    r=Rotation.from_rotvec([.9,-.4,.7]).as_matrix();flat=points.copy();flat[:,1]=points[:,1].min()
    difference=((points-flat)@r.T)[:,[0,2]]
    assert np.linalg.norm(difference,axis=1).max()<=planarization_bound(np.ptp(points[:,1]),r)+1e-15
