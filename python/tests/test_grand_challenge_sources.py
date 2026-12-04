import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.grand_challenge import trajectory_csv, trajectory_trc, marker_key, calibration_sources


class SourceTests(unittest.TestCase):
    def test_csv_preserves_origin_missing_clock_and_axes(self):
        data = trajectory_csv(b'Frame,time(sec),HeadX,HeadY,HeadZ,FootX,FootY,FootZ,\n7,0.125,0,0,0,,,,\n8,0.130,1,2,3,4,5,6,\n', units='mm')
        self.assertTrue(data['valid'][0, 0])
        self.assertFalse(data['valid'][0, 1])
        np.testing.assert_array_equal(data['times'], [.125, .130])
        np.testing.assert_array_equal(data['points'][1, 1], [.004, .005, .006])
        with self.assertRaises(ValueError):
            trajectory_csv(b'time(sec),HeadX,HeadZ,HeadY\n0,1,2,3\n', units='mm')
        extra = trajectory_csv(b'time(sec),HeadX,HeadY,HeadZ,\n0,1,2,3,4,\n0.01,2,3,4,5,\n', units='mm')
        np.testing.assert_array_equal(extra['unlabelled_source_values'],[[4],[5]])
        self.assertEqual(extra['names'],['Head'])

    def test_compact_label_row_keeps_xyz_and_actor_identity(self):
        raw = b'PathFileType\t3\t(X/Y/Z)\tx.trc\nDataRate\tNumFrames\tNumMarkers\tUnits\n120\t2\t2\tmm\nFrame#\tTime\tJW:Neck\t\tJW:Sternum\t\t\n\t\tX1\tY1\tZ1\tX2\tY2\tZ2\t\n1\t0\t1\t2\t3\t4\t5\t6\t\n2\t0.01\t2\t3\t4\t5\t6\t7\t\n'
        data = trajectory_trc(raw)
        for line_ending in (b'\r', b'\r\n'):
            np.testing.assert_array_equal(trajectory_trc(raw.replace(b'\n',line_ending))['points'], data['points'])
        self.assertEqual(data['names'], ['JW:Neck', 'JW:Sternum'])
        self.assertEqual(marker_key('JW:R.Shoulder', 'jw'), 'rshoulder')
        self.assertEqual(marker_key('synch_bar:synch_bar1','jw'),'auxiliary/synch_bar1')
        self.assertEqual(marker_key('synch_bar1','jw'),'auxiliary/synch_bar1')
        self.assertEqual(marker_key('Cable:DistCable2','jw'),'auxiliary/cable/distcable2')
        with self.assertRaises(ValueError):
            marker_key('DM:R.Shoulder', 'JW')

    def test_source_variant_is_not_independent_calibration(self):
        rows = [dict(trial=t, preprocessing=p, format=f, source={'path':n}) for t,p,f,n in (
            ('jw_2legsquat1','synchronized','csv','a'), ('jw_2legsquat1','raw','trc','b'),
            ('jw_chairrise1','raw','trc','c'))]
        selected = calibration_sources(rows, ['2legsquat','chairrise'])
        self.assertEqual([r['source']['path'] for r in selected], ['b','c'])


if __name__ == '__main__':
    unittest.main()
