import ast
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment.articulated import FixedSkeleton
from motiogen.evalkit.alignment.fixed_tree_ik import forward
from motiogen.evalkit.alignment.optical_pig_diagnostics import raw_pose_features
from motiogen.evalkit.alignment.optical_pig_forensics import source_anchor_bindings


def test_final_anchor_bindings_include_marker_frame_basis_and_origin():
    sk=FixedSkeleton(('Pelvis','Thorax','Head'),(-1,0,1),np.array([[0,0,0],[.1,.2,0],[0,.4,.1]]),('ZXY',)*3)
    B=Rotation.from_rotvec(np.array([[.1,.2,.3],[-.2,.1,0],[.3,.1,-.1]])).as_matrix()
    shift=np.array([[.03,0,.02],[.1,.3,.01],[-.02,.15,.01]])
    rest=np.tile(np.eye(3),(1,3,1,1));_,O=forward(sk,rest,np.zeros((1,3)))
    bindings=source_anchor_bindings(sk,B,O[0]+shift,O[0])
    q=Rotation.from_rotvec(np.random.default_rng(99).normal(size=(30,3))).as_matrix().reshape(10,3,3,3)
    W,O=forward(sk,q,np.zeros((10,3)));R=W@B;S=O+np.einsum('tbij,bj->tbi',W,shift)
    f=raw_pose_features(R,S,{'functional_anchor_initialization':bindings})
    assert np.max(f['pelvis_thorax_anchor_gap'])<1e-14
    assert np.max(f['thorax_head_anchor_gap'])<1e-14
    assert np.ptp(f['thorax_head_origin_distance'])>.05


def test_forensics_never_refits_or_modifies_quality():
    path=Path(__file__).resolve().parents[2]/'utils/motiogen/evalkit/alignment/optical_pig_forensics.py'
    tree=ast.parse(path.read_text())
    calls={n.func.attr if isinstance(n.func,ast.Attribute) else n.func.id for n in ast.walk(tree)
           if isinstance(n,ast.Call) and isinstance(n.func,(ast.Attribute,ast.Name))}
    assert not calls & {'solve','solve_batch','least_squares','minimize','calibrate','quality_mask','repair_positions','compile_osim'}
