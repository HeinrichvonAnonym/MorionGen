import unittest
from motiogen.evalkit.alignment.load_sources import akf_channels


class LoadSource(unittest.TestCase):
    def test_load_marker_and_implant_frame_do_not_create_kinematics(self):
        payload=b'Angle of Rotation (Deg): X = 0 Y = 0 Z = 0\nNumber of Data Sets = 2\nTime Fx Fy Fz F Mx My Mz Marker\n[s] [N] [N] [N] [N] [Nm] [Nm] [Nm] [0/1]\n0 1 2 3 4 5 6 7 0\n.004 1 2 3 4 5 6 7 1\n'
        result=akf_channels(payload)
        self.assertEqual(result['pose_fields'],[]);self.assertFalse(result['implant_axes_are_pose'])
        with self.assertRaises(ValueError):akf_channels(payload.replace(b'Sets = 2',b'Sets = 3'))


if __name__=='__main__':unittest.main()
