from pathlib import Path
import sys
import unittest
import json
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.marker_chirality import diagnose,label_correspondence


class MarkerChirality(unittest.TestCase):
    def setUp(self):
        self.template=np.array([[0,0,0],[.16,0,0],[0,.12,0],[.16,.12,0],[.08,.06,-.1]])
        self.cal={'template_m':self.template.tolist(),'support_indices':[0,1,2],
                  'calibration_recordings':['cal_a','cal_b']}
        rng=np.random.default_rng(67);self.rotation=Rotation.random(100,random_state=rng).as_matrix()
        self.translation=rng.normal(size=(100,3))

    def placed(self,p):return np.einsum('tij,mj->tmi',self.rotation,p)+self.translation[:,None]

    def test_proper_rotations_preserve_chirality_even_inverted_poses(self):
        d=diagnose(self.placed(self.template),self.cal,'other',4)
        self.assertEqual(d['opposite_sign_frames'],0)
        self.assertLess(d['fitted_support_normal_error']['maximum'],1e-13)
        self.assertLess(d['target_reconstruction']['maximum_error_m'],1e-13)

    def test_reflection_is_invisible_to_distances_but_detectable_without_K(self):
        reflected=self.template.copy();reflected[:,2]*=-1
        d=diagnose(self.placed(reflected),self.cal,'other',4)
        self.assertEqual(d['opposite_sign_frames'],100)
        self.assertEqual(d['opposite_sign_frame_ranges'],[[0,99]])
        self.assertLess(d['permutation_invariant_max_pair_distance_difference_m']['maximum'],1e-13)
        self.assertAlmostEqual(d['target_reconstruction']['median_error_m'],.2)
        self.assertLess(d['native_signed_height_vs_fitted_normal_residual_difference_m']['maximum'],1e-13)
        self.assertFalse(d['reflection_or_relabeling_applied'])

    def test_missing_and_degenerate_frames_not_sign_reversals(self):
        p=self.placed(self.template);p[:10,4]=np.nan;p[10:20,2]=p[10:20,0]
        d=diagnose(p,self.cal,'other',4)
        self.assertEqual(d['valid_frames'],80);self.assertEqual(d['opposite_sign_frames'],0)

    def test_single_target_jump_localizes_discontinuity_without_repair(self):
        p=np.broadcast_to(self.template,(100,5,3)).copy();p[50:,4,2]*=-1
        d=diagnose(p,self.cal,'other',4)
        self.assertTrue(all(a['opposite_sign_frames']==50 for a in d['all_withheld_target_planes']))
        self.assertEqual(len(d['adjacent_sign_transitions']),1)
        jump=d['adjacent_sign_transitions'][0]
        self.assertEqual(jump['frame'],50)
        self.assertEqual(jump['marker_displacement_m'],[0.,0.,0.,0.,.2])

    def test_distance_hypotheses_find_label_swap_and_preserve_original(self):
        template=self.template.copy();template[3]=[.15,.14,.005];template[4]=[.07,.04,-.1]
        original=self.placed(template);p=original.copy();p[50:]=p[50:][:,[2,1,0,3,4]];before=p.copy()
        d=label_correspondence(p,template)
        counts={tuple(h['observed_slot_to_frozen_marker']):h['frames'] for h in d['hypotheses_observed']}
        self.assertEqual(counts,{(0,1,2,3,4):50,(2,1,0,3,4):50})
        np.testing.assert_array_equal(p,before)
        self.assertFalse(d['label_repair_applied'])

    def test_missing_points_do_not_acquire_label_hypotheses(self):
        p=self.placed(self.template);p[:10,0]=np.nan
        self.assertEqual(label_correspondence(p,self.template)['complete_frames'],90)

    def test_four_marker_swap_and_symmetric_ambiguity_remain_distinct(self):
        template=self.template[:4].copy();template[3]=[.15,.145,-.014]
        p=self.placed(template);p[50:]=p[50:][:,[2,1,0,3]]
        d=label_correspondence(p,template)
        counts={tuple(h['observed_slot_to_frozen_marker']):h['frames'] for h in d['hypotheses_observed']}
        self.assertEqual(counts,{(0,1,2,3):50,(2,1,0,3):50})
        symmetric=self.template[:4]
        d=label_correspondence(np.repeat(symmetric[None],3,axis=0),symmetric)
        self.assertEqual(d['hypotheses_observed'][0]['runner_up_rms_gap_m']['maximum'],0)
        self.assertFalse(d['label_repair_applied'])

    def test_missing_non_support_marker_at_transition_is_explicit_null(self):
        p=np.broadcast_to(self.template,(100,5,3)).copy();p[50:,4,2]*=-1;p[50,3]=np.nan
        d=diagnose(p,self.cal,'other',4)
        self.assertIsNone(d['adjacent_sign_transitions'][0]['marker_displacement_m'][3])
        self.assertEqual(d['opposite_sign_frames'],50)
        json.dumps(d,allow_nan=False)


if __name__=='__main__':unittest.main()
