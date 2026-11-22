"""Full 3D clearance and conservative unknown-state handling, without forces."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.x.optical_air import candidates,CONFIG


def fixture():
    t=np.arange(31)*.004;r=np.tile(np.eye(3),(len(t),1,1));p=np.tile([0.,.10,0.],(len(t),1))
    v=np.array([[.10,.10,0.],[.05,0.,0.],[.10,.10,.1],[.05,0.,.1]])
    return t,r,p,v,np.ones(len(t),bool),np.full(len(t),.001),json.loads(CONFIG.read_text())


def test_full_3D_minimum_height_precedes_projection_and_tracks_tilt():
    t,r,p,v,valid,error,cfg=fixture();r[:]=Rotation.from_euler('z',-60,degrees=True).as_matrix()
    mask,height,margin,intervals=candidates(t,r,p,v,valid,error,.001,cfg)
    actual=np.min((v@r[0].T+p[0])[:,1]);flat=v.copy();flat[:,1]=0.;incorrect=np.min((flat@r[0].T+p[0])[:,1])
    np.testing.assert_allclose(height,actual)
    assert actual>margin[0]>incorrect and mask.all() and len(intervals)==1


def test_missing_optics_and_short_clearance_bursts_remain_unknown_without_gap_filling():
    t,r,p,v,valid,error,cfg=fixture();valid[8:23]=False
    mask,_,_,intervals=candidates(t,r,p,v,valid,error,.001,cfg)
    assert not mask.any() and intervals==[]  # both short residual bursts <30 ms


def test_cluster_nonrigidity_expands_candidate_margin_without_declaring_contact():
    t,r,p,v,valid,error,cfg=fixture();p[:,1]=.04
    good,_,_,_=candidates(t,r,p,v,valid,error,.001,cfg)
    uncertain,_,margin,_=candidates(t,r,p,v,valid,np.full(len(t),.02),.001,cfg)
    assert good.all() and not uncertain.any()
    np.testing.assert_allclose(margin,.08)
