import numpy as np
from motiogen.evalkit.alignment.forensic_fk import axis_product, bvh_oracle, origin_gauge_counterexample
from motion_retarget.bvh import parse_bvh


def test_noncommuting_axes_have_hand_computed_order():
    r = axis_product(np.array([[np.pi/2, np.pi/2]]), 'ZX')[0]
    np.testing.assert_allclose(r @ [0., 1., 0.], [0., 0., 1.], atol=1e-15)
    assert np.linalg.norm(axis_product(np.array([[np.pi/2, np.pi/2]]), 'XZ')[0] @ [0., 1., 0.] - [0., 0., 1.]) > 1


def test_declared_translation_dialect_and_rotating_parent():
    p = parse_bvh('''HIERARCHY
ROOT Hips {
 OFFSET 0 0 0
 CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
 JOINT Child {
  OFFSET 0 100 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
 }
}
MOTION
Frames: 1
Frame Time: 0.01
10 20 30 90 0 0 0 100 0 0 0 0
''')
    frames, local, _, delta = bvh_oracle(p)
    np.testing.assert_allclose(frames[0, 1, :3, 3], [-.9, .2, .3], atol=1e-15)
    np.testing.assert_allclose(local[0, 1], [0., 1., 0.])
    assert delta == 0


def test_origin_distance_does_not_identify_landmark_correspondence():
    r = origin_gauge_counterexample()
    np.testing.assert_allclose(r['source_origin_distances_m'], .4)
    np.testing.assert_allclose(r['target_origin_distances_m'], .5)
    assert r['mapping_position_max_m'] == 0
    assert r['mapping_rotation_max_rad'] == 0
