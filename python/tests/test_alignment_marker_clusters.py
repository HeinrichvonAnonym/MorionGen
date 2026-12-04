from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.marker_clusters import calibrate,track,distance_profile


class MarkerClusters(unittest.TestCase):
    def setUp(self):
        self.template=np.array([[0,0,0],[.1,0,0],[0,.1,0],[.05,.05,.07]])
        rng=np.random.default_rng(21)
        r=Rotation.random(90,random_state=rng).as_matrix();p=rng.normal(size=(90,3))
        self.points=r@self.template.T;self.points=self.points.swapaxes(-1,-2)+p[:,None]
        self.cal=calibrate([{'recording_id':'a','points':self.points[:30]},
                            {'recording_id':'b','points':self.points[30:60]}],[0,1,2])

    def test_unseen_marker_validates_same_frozen_geometry_across_poses(self):
        _,result=track(self.points[60:],self.cal,'c')
        self.assertLess(result['markers'][3]['maximum_error_m'],1e-14)
        self.assertFalse(result['markers'][3]['used_for_placement'])

    def test_drift_of_withheld_marker_cannot_move_validation_pose(self):
        frames,original=track(self.points[60:],self.cal,'c')
        changed=self.points[60:].copy();changed[:,3,0]+=.01
        new,result=track(changed,self.cal,'c')
        np.testing.assert_array_equal(frames,new)
        self.assertAlmostEqual(result['markers'][3]['maximum_error_m'],.01)

    def test_missing_support_stays_missing(self):
        points=self.points[60:].copy();points[0,0]=np.nan
        frames,result=track(points,self.cal,'c')
        self.assertTrue(np.isnan(frames[0]).all())
        self.assertEqual(result['placed_frames'],len(points)-1)

    def test_one_clip_repeated_does_not_build_shared_actor(self):
        with self.assertRaises(ValueError):
            calibrate([{'recording_id':'a','points':self.points}]*2,[0,1,2])

    def test_distance_invariants_distinguish_label_swaps_from_shape_change(self):
        names=['a','b','c','d'];changed=self.points.copy();changed[45:]=changed[45:][:,[0,3,2,1]]
        profile=distance_profile(changed,names)
        self.assertGreater(max(r['any_fixed_shape_endpoint_error_lower_bound_m'] for r in profile['pairs']),.005)
        self.assertLess(profile['permutation_invariant']['endpoint_error_lower_bound_m'],1e-14)
        changed=self.points.copy();changed[45:,3]+=1
        profile=distance_profile(changed,names)
        self.assertGreater(profile['permutation_invariant']['endpoint_error_lower_bound_m'],.1)

    def test_distance_invariants_keep_missing_samples_out_of_geometry(self):
        changed=self.points.copy();changed[:10,0]=np.nan
        profile=distance_profile(changed,['a','b','c','d'])
        self.assertEqual(profile['permutation_invariant']['complete_frames'],80)
        self.assertEqual(profile['pairs'][0]['valid_frames'],80)
        self.assertLess(profile['permutation_invariant']['endpoint_error_lower_bound_m'],1e-14)


if __name__=='__main__':unittest.main()
