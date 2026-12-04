from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.optical_sources import andy_csv,paired_andy_observations


class OpticalSources(unittest.TestCase):
    def source(self):
        return andy_csv(('NO_OF_FRAMES,2\nNO_OF_CAMERAS,12\nNO_OF_MARKERS,2\nFREQUENCY,120\n'
            'DATA_INCLUDED,3D\nMARKER_NAMES,A,B\ntimestamp,A X,A Y,A Z,B X,B Y,B Z\n'
            '[s],[mm],[mm],[mm],[mm],[mm],[mm]\n1500000000,0,0,0,nan,nan,nan\n'
            '1500000000.0083333333,1000,2000,3000,4000,5000,6000\n').encode())

    def test_missing_placeholder_is_masked_but_real_origin_remains(self):
        source=self.source();p=np.nan_to_num(source['points'])
        got,report=paired_andy_observations(p,['A','B'],np.arange(2)/120,source)
        self.assertTrue(np.isnan(got[0,1]).all());np.testing.assert_array_equal(got[0,0],0)
        self.assertEqual(report['zero_placeholders_removed'],1)
        self.assertEqual(report['finite_origin_samples_retained'],1)

    def test_names_define_correspondence_even_when_order_changes(self):
        source=self.source();p=np.nan_to_num(source['points'][:,::-1])
        got,_=paired_andy_observations(p,['B','A'],np.arange(2)/120,source)
        np.testing.assert_array_equal(got,source['points'][:,::-1])

    def test_different_time_rows_cannot_share_missing_mask(self):
        source=self.source()
        with self.assertRaises(ValueError):
            paired_andy_observations(np.nan_to_num(source['points']),['A','B'],np.arange(2)/60,source)

    def test_timestamp_quantization_is_reported_without_clock_qualification(self):
        source=self.source();source['times'][1]+=3e-6
        original=source['times'].copy()
        _,report=paired_andy_observations(np.nan_to_num(source['points']),['A','B'],np.arange(2)/120,source)
        self.assertFalse(report['clock_A_qualified'])
        self.assertGreater(report['maximum_relative_clock_difference_s'],2e-6)
        np.testing.assert_array_equal(source['times'],original)

    def test_unexplained_missing_disagreement_is_not_silently_dropped(self):
        source=self.source();p=np.nan_to_num(source['points']);p[0,1]=1
        with self.assertRaises(ValueError):paired_andy_observations(p,['A','B'],np.arange(2)/120,source)


if __name__=='__main__':unittest.main()
