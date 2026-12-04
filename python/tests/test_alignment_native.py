import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
from motiogen.evalkit.alignment.probes import known_states
from motiogen.evalkit.alignment.point_sources import decode_humanml_ric, capabilities, ric_roundoff_bound


class NativeContract(unittest.TestCase):
    def test_microprobes_cover_every_axis_and_sign(self):
        p = known_states(27, seed=1, mixed_frames=2, perturbation_rad=.001)
        self.assertEqual(len(p['labels']), 1+27*6+2)
        self.assertEqual(sum(x >= 0 for x in p['response_parent']), 27*6)

    def test_humanml_heading_is_half_angle_and_velocity_is_previous_frame(self):
        f = np.zeros((3, 263)); f[:, 3] = 1.; f[:, 4] = 1.
        f[0, 0] = np.pi/4; f[0, 1] = 2.; f[1, 2] = 1.
        p = decode_humanml_ric(f)
        np.testing.assert_allclose(p[:, 0], [[0,1,0],[0,1,2],[-1,1,2]], atol=1e-15)
        np.testing.assert_allclose(p[:, 1], [[1,0,0],[0,0,3],[-1,0,3]], atol=1e-15)

    def test_partial_data_does_not_become_a_complete_frame(self):
        self.assertFalse(capabilities(points=['head'])['full_SE3'])
        with self.assertRaises(ValueError): capabilities(points=['head'], rotations=['head'], image_plane=True)

    def test_missing_observation_rejected_and_unused_channel_not_invented(self):
        f = np.zeros((3,263)); f[:,100] = np.nan
        self.assertTrue(np.isfinite(decode_humanml_ric(f)).all())
        f[1,4] = np.nan
        with self.assertRaises(ValueError): decode_humanml_ric(f)

    def test_bound_depends_on_inputs_not_fit_error(self):
        f = np.zeros((50,263)); f[:,1] = .1
        self.assertTrue(np.all(ric_roundoff_bound(f) > 0))
        self.assertGreater(ric_roundoff_bound(f)[-1], ric_roundoff_bound(f)[0])


if __name__ == '__main__': unittest.main()
