from fractions import Fraction
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.bilateral import bilateral_direction, sign_intervals


class BilateralTests(unittest.TestCase):
    def test_global_rotation_missing_and_label_interchange(self):
        p=np.array([[-.1,0,0],[.1,0,0],[-.07,.1,.02],[.07,.1,.02]])
        r=np.array([[0,0,1],[1,0,0],[0,1,0]])
        original=np.repeat((p@r.T+[2,3,4])[None],4,axis=0)
        self.assertEqual(bilateral_direction(original)['same_direction_frames'],4)
        changed=original[:,[0,1,3,2]].copy();changed[0,0]=np.nan
        row=bilateral_direction(changed)
        self.assertTrue(row['every_complete_frame_opposed']);self.assertEqual(row['opposed_frame_ranges'],[[1,3]])
        self.assertEqual(row['missing_or_degenerate_frames'],1)

    def test_interval_sign_contains_exact_stored_coordinate_arithmetic(self):
        rng=np.random.default_rng(72);p=rng.normal(size=(100,4,3))*1e3
        valid,lo,hi,_=sign_intervals(p)
        for i in range(len(p)):
            x=[[Fraction(float(v)) for v in point] for point in p[i]]
            exact=sum((x[1][j]-x[0][j])*(x[3][j]-x[2][j]) for j in range(3))
            self.assertLessEqual(Fraction(float(lo[i])),exact)
            self.assertGreaterEqual(Fraction(float(hi[i])),exact)
        self.assertTrue(valid.all())


if __name__=='__main__': unittest.main()
