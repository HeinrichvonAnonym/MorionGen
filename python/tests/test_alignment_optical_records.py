from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.artifacts import asset
from motiogen.evalkit.alignment.optical_records import load_record


class OpticalRecords(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);p=self.root/'points.npz'
        points=np.arange(36,dtype=float).reshape(4,3,3);points[1,2]=np.nan
        times=np.arange(4)/100;source_times=times+.001
        np.savez_compressed(p,points=points,names=np.asarray(['a','b','c']),valid=np.isfinite(points).all(-1),times=times,source_times=source_times)
        self.row={'decoded':asset(p),'frames':4,'marker_names':['a','b','c'],'actor_id':'actor/a',
                  'source':{'path':'/original/a','sha256':'sourcehash','action':'walk'},'role':'validation'}

    def tearDown(self):self.temp.cleanup()

    def test_cluster_views_preserve_missing_observations_and_separate_clocks(self):
        r=load_record(self.row);c=r.cluster(['c','a']);self.assertTrue(np.isnan(c['points'][1,0]).all())
        self.assertAlmostEqual(r.source_times[0]-r.times[0],.001)
        c['points'][:]=0;self.assertTrue(np.isnan(r.points[1,2]).all())
        with self.assertRaises(ValueError):r.points[0,0]=0
        with self.assertRaises(ValueError):r.cluster(['unknown'])

    def test_invalid_masks_and_clocks_are_rejected(self):
        with np.load(self.row['decoded']['path']) as z:original={k:z[k] for k in z.files}
        for field in ('valid','times','source_times'):
            values={k:v.copy() for k,v in original.items()}
            if field=='valid':values[field][1,2]=True
            else:values[field][2]=values[field][1]
            path=self.root/(field+'.npz');np.savez_compressed(path,**values)
            with self.assertRaises(ValueError):load_record(dict(self.row,decoded=asset(path)))

    def test_wrong_source_fields_or_changed_asset_are_rejected(self):
        for change in ({'frames':5},{'marker_names':['a','c','b']}):
            with self.assertRaises(ValueError):load_record(dict(self.row,**change))
        Path(self.row['decoded']['path']).write_bytes(b'changed')
        with self.assertRaises(ValueError):load_record(self.row)


if __name__=='__main__':unittest.main()
