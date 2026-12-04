import ast
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment.optical_pig_diagnostics import raw_pose_features,source_initial_indices


def test_moving_source_origins_do_not_imply_moving_joint_anchors():
    n=20;t=np.linspace(-1,1,n);R=np.tile(np.eye(3),(n,17,1,1));S=np.zeros((n,17,3))
    R[:,1]=Rotation.from_euler('Z',t[:,None]).as_matrix()
    R[:,2]=R[:,1]@Rotation.from_euler('X',t[:,None]/2).as_matrix()
    specs={'Thorax':{'parent_source_local_anchor_m':[0,1,0],'child_source_local_anchor_m':[0,.2,.1]},
           'Head':{'parent_source_local_anchor_m':[0,.5,0],'child_source_local_anchor_m':[.1,.2,0]}}
    for parent,child,name in [(0,1,'Thorax'),(1,2,'Head')]:
        a=specs[name]['parent_source_local_anchor_m'];b=specs[name]['child_source_local_anchor_m']
        S[:,child]=S[:,parent]+np.einsum('tij,j->ti',R[:,parent],a)-np.einsum('tij,j->ti',R[:,child],b)
    f=raw_pose_features(R,S,{'functional_anchor_initialization':specs})
    assert np.ptp(f['pelvis_thorax_origin_distance'])>.05
    assert np.max(f['pelvis_thorax_anchor_gap'])<1e-14
    assert np.max(f['thorax_head_anchor_gap'])<1e-14


def test_initial_source_recovery_records_future_borrow_and_root_next_frame():
    R=np.tile(np.eye(3),(5,2,1,1));R[1:4,1]=np.nan
    O=np.zeros((5,2,3));O[1:3,0]=np.nan;t=np.arange(5)*.01
    source,age,root=source_initial_indices(R,O,t)
    np.testing.assert_array_equal(source[:,1],[0,0,0,4,4])
    np.testing.assert_allclose(age[:,1],[0,-.01,-.02,.01,0])
    np.testing.assert_array_equal(root,[0,3,3,3,4])


def test_readonly_diagnostic_does_not_call_solver_or_calibration():
    path=Path(__file__).resolve().parents[2]/'utils/motiogen/evalkit/alignment/optical_pig_diagnostics.py'
    tree=ast.parse(path.read_text())
    names={call.func.attr if isinstance(call.func,ast.Attribute) else call.func.id
           for call in ast.walk(tree) if isinstance(call,ast.Call) and isinstance(call.func,(ast.Attribute,ast.Name))}
    assert not names & {'solve','solve_batch','least_squares','minimize','calibrate','compile_osim','quality_mask','repair_positions'}
