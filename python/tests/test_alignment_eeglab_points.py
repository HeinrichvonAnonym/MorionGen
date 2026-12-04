from pathlib import Path
import tempfile
import unittest
import numpy as np
from motiogen.evalkit.alignment.eeglab_points import decode_channels,scalar_oracle


class EEGLABPoints(unittest.TestCase):
    def test_matlab_channel_fast_storage_and_named_noncontiguous_order(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'test.fdt';values=np.arange(35,dtype='<f4').reshape(5,7)
            values[2,1]=np.nan;values[0,5]=0;values.tofile(p)
            selected=[5,1,3]
            actual=decode_channels(p,5,7,selected)
            expected=scalar_oracle(p,5,7,selected)
            np.testing.assert_array_equal(actual,values[:,selected])
            np.testing.assert_array_equal(actual,expected)
            self.assertTrue(np.isnan(actual[2,1]));self.assertEqual(actual[0,0],0)
            with self.assertRaises(ValueError):decode_channels(p,4,7,selected)
            with self.assertRaises(ValueError):scalar_oracle(p,5,8,selected)
            self.assertFalse(np.array_equal(actual,decode_channels(p,5,7,[1,5,3]),equal_nan=True))


if __name__=='__main__':unittest.main()
