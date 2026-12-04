import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
from motiogen.evalkit.alignment.mvnx_kinematics import rotations_wxyz, fixed_joint_prediction, point_candidates


def test_quaternion_convention_is_scale_invariant_and_matches_independent_library():
    raw = np.array([[2., 0, 0, 0], [1, 0, 0, 1], [.2, -.5, .7, -.1]])
    saved = raw.copy()
    result = rotations_wxyz(raw)
    expected = Rotation.from_quat(raw[:, [1,2,3,0]]).as_matrix()
    np.testing.assert_allclose(result, expected, atol=8*np.finfo(float).eps)
    np.testing.assert_array_equal(raw, saved)
    np.testing.assert_allclose(result[1] @ [1,0,0], [0,1,0], atol=0)


def definition():
    return {'tree': {'names':['parent','child'],'root':0,'parents':[-1,0],
                    'parent_connector_m':[[0,0,0],[0,1,0]], 'child_connector_m':[[0,0,0],[0,-.5,0]],
                    'topological_order':[0,1], 'joint_names':[None,'joint']},
            'segments':[{'name':'parent','points':{'shared':{'pos_b_m':[0,1,0]}}},
                        {'name':'child','points':{'shared':{'pos_b_m':[0,-.5,0]}}}]}


def test_source_joint_gaps_remain_evidence_and_duplicate_owners_are_preserved():
    d=definition()
    r=np.broadcast_to(np.eye(3),(3,2,3,3)).copy()
    p=np.zeros((3,2,3));p[:,1,1]=1.5;p[1,1,0]=.02
    saved=p.copy()
    fixed, gaps=fixed_joint_prediction(d,r,p)
    np.testing.assert_array_equal(p,saved)
    np.testing.assert_array_equal(fixed[:,1],[[0,1.5,0]]*3)
    assert gaps['joint']['distance_quantiles_m'][-1]==.02
    owners=point_candidates(d,r,p,['shared'])['shared']
    assert set(owners)=={'parent','child'}
    np.testing.assert_array_equal(owners['child'][1]-owners['parent'][1],[.02,0,0])
