from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.articulated import FixedSkeleton, compile_osim, NativeOSIM
from motiogen.evalkit.alignment.artifacts import verify_asset
from motiogen.evalkit.alignment.mvnx_pose_replay import observed_translations, compile_pose_replay, ObservedPoseReplay


def test_preserves_observed_body_translation_without_mutating_fixed_actor(tmp_path):
    skeleton = FixedSkeleton(('pelvis', 'neck'), (-1, 0), np.array([[0., 0, 0], [0, 1., 0]]), ('XYZ', 'XYZ'))
    fixed = compile_osim(skeleton, tmp_path/'fixed.osim', actor_id='test/actor', world_up='Z',
                         geometry_evidence={'status':'passed', 'reference_origin':'known independent test geometry'})
    replay = compile_pose_replay(fixed, tmp_path/'source.osim')
    q = np.zeros((2, 2, 3)); q[1, 0, 2] = np.pi/2
    r = np.broadcast_to(np.eye(3), (2, 2, 3, 3)).copy()
    r[1] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
    p = np.array([[[0., 0., 0.], [.02, 1., .01]],
                  [[3., 2., 1.], [2., 2.03, 1.04]]])
    definition = {'tree': {'names':['pelvis', 'neck'], 'parents':[-1, 0],
                           'parent_connector_m': [[0., 0, 0], [0, 1., 0]], 'child_connector_m': [[0.,0,0],[0.,0,0]]}}
    t = observed_translations(definition, r, p)
    actual = ObservedPoseReplay(replay).evaluate_observed(q, t)
    np.testing.assert_allclose(actual[:, :, :3, 3], p, atol=1e-14)
    np.testing.assert_allclose(actual[:, :, :3, :3], r, atol=1e-14)
    old = NativeOSIM(fixed).evaluate(q, p[:, 0])
    assert np.max(abs(old[:, :, :3, 3]-p)) > .02
    verify_asset(fixed['model'])
    assert replay['geometry'] == fixed['geometry']
    assert replay['K_allowed'] is False
    assert replay['source_joint_translation_is_actor_geometry'] is False


def test_source_translation_transform_is_sensitive_to_wrong_parent_axes():
    d={'tree':{'names':['a','b'], 'parents':[-1,0], 'parent_connector_m':[[0,0,0],[0,1,0]],
               'child_connector_m':[[0,0,0],[0,0,0]]}}
    r=np.broadcast_to(np.eye(3),(1,2,3,3)).copy();r[0,0]=[[0,-1,0],[1,0,0],[0,0,1]]
    p=np.array([[[0.,0,0],[-1,.03,0]]])
    correct=observed_translations(d,r,p)
    wrong=observed_translations(d,r.swapaxes(-1,-2),p)
    np.testing.assert_allclose(correct[0,1],[.03,0,0],atol=1e-15)
    assert np.linalg.norm(wrong[0,1]-correct[0,1]) > 1.
