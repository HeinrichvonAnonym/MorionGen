from pathlib import Path
import sys
import unittest
import tempfile
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.optical_sources import trc_points,opensim_trc_points


def source():
    return ('PathFileType  4\t(X/Y/Z) test.trc\n'
            'DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames\n'
            '100\t100\t2\t2\tmm\t100\t10\t2\n'
            'Frame#\tTime\tA\t\t\tB\t\t\n'
            '\t\tX1\tY1\tZ1\tX2\tY2\tZ2\n\n'
            '10\t0.12345678\t0\t0\t0\t100\t200\t-300\n'
            '11\t0.13345679\t1\t2\t3\t\t\t\n').encode()


class TRCPoints(unittest.TestCase):
    def test_units_names_missing_and_original_nonuniform_clock(self):
        r=trc_points(source())
        self.assertEqual(r['names'],['A','B'])
        np.testing.assert_array_equal(r['times'],[.12345678,.13345679])
        np.testing.assert_array_equal(r['frames'],[10,11])
        np.testing.assert_array_equal(r['points'][0,1],[.1,.2,-.3])
        self.assertTrue(r['valid'][0,0]);self.assertFalse(r['valid'][1,1])
        self.assertTrue(np.isnan(r['points'][1,1]).all())

    def test_partial_missing_bad_count_and_label_order_fail(self):
        raw=source()
        for changed in [raw.replace(b'1\t2\t3\t\t\t',b'1\t2\t\t\t\t'),
                        raw.replace(b'100\t100\t2\t2',b'100\t100\t3\t2'),
                        raw.replace(b'X2\tY2\tZ2',b'Z2\tY2\tX2'),
                        raw.replace(b'Time\tA',b'Time\tB')]:
            with self.assertRaises(ValueError):trc_points(changed)

    def test_nominal_rate_cannot_replace_wrong_or_duplicate_timestamps(self):
        with self.assertRaises(ValueError):trc_points(source().replace(b'0.13345679',b'0.12345678'))
        with self.assertRaises(ValueError):trc_points(source().replace(b'11\t0.133',b'12\t0.133'))

    def test_real_opensim_reader_preserves_source_units_and_clock(self):
        root=Path(__file__).resolve().parents[2]/'develop_logs/test_runs'
        raw=source().replace(b'1\t2\t3\t\t\t',b'1\t2\t3\t4\t5\t6')
        with tempfile.TemporaryDirectory(prefix='trc_reader_test_',dir=root) as directory:
            path=Path(directory)/'source.trc';path.write_bytes(raw)
            native=opensim_trc_points(path);decoded=trc_points(raw)
        self.assertEqual(native['names'],decoded['names'])
        np.testing.assert_array_equal(native['times'],decoded['times'])
        np.testing.assert_array_equal(native['source_values'],decoded['source_values'])


if __name__=='__main__':unittest.main()
