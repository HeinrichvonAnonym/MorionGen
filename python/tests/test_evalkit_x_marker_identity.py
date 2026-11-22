"""Constant optical identity correction, uniqueness and primary marker preservation."""
from pathlib import Path
import sys,json
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.x.marker_identity import compare,apply_mapping,CONFIG


def fixture(symmetric=False):
    static=np.array([[.01,.12,.01],[.08,0,.10],[-.075,.003,.09],[-.08,.002,-.10],[.08,.004,-.08]])
    if symmetric:static=np.array([[0,.12,0],[.08,0,.10],[-.08,0,.10],[-.08,0,-.10],[.08,0,-.10]])
    rotation=Rotation.from_rotvec(np.column_stack([np.linspace(0,.4,301),np.linspace(-.2,.2,301),np.zeros(301)])).as_matrix()
    dynamic=np.einsum('tij,vj->tvi',rotation,static)+np.array([.4,1.6,-.2])
    dynamic=dynamic[:,[0,4,2,3,1]]
    return static,dynamic,np.ones((301,5),bool),json.loads(CONFIG.read_text())


def test_static_geometry_recovers_one_constant_swap_without_frame_or_force_selection():
    a,b,valid,cfg=fixture();rows,coverage=compare(a,b,valid,cfg)
    assert rows[0]['order']==[0,4,2,3,1] and rows[0]['rigid_rms_m']<1e-12
    assert coverage['complete_source_frames']==301 and coverage['second_to_best_ratio']>3


def test_symmetric_geometry_and_insufficient_complete_observations_remain_unresolved():
    a,b,valid,cfg=fixture(True)
    with pytest.raises(ValueError,match='unique'):compare(a,b,valid,cfg)
    valid[:100,1]=False
    with pytest.raises(ValueError,match='Insufficient'):compare(a,b,valid,cfg)


def test_only_registered_head_identities_and_validity_are_permuted():
    a,b,valid,cfg=fixture();names=[cfg['fixed_head_marker'],*cfg['permutable_markers'],'pelvis']
    points=np.concatenate([b,np.full((301,1,3),5.)],axis=1);v=np.column_stack([valid,np.ones(301,bool)]);v[1,4]=False
    mapping=dict(zip(cfg['permutable_markers'],[cfg['permutable_markers'][i]for i in [3,1,2,0]]))
    corrected,cv=apply_mapping(names,points,v,mapping)
    np.testing.assert_array_equal(corrected[:,-1],points[:,-1]);assert not cv[1,1] and v[1,1]
    np.testing.assert_array_equal(corrected[:,1],points[:,4])
    with pytest.raises(ValueError,match='bijective'):apply_mapping(names,points,v,dict(mapping,pelvis='head_l_ant'))
