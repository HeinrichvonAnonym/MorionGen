from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.source_consistency import inspect_bvh,inspect_scene_domain


def source(offset=20.,translations=(20.,20.)):
    header=f'''HIERARCHY
ROOT Hips
{{
 OFFSET 0 100 0
 CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
 JOINT LeftLeg
 {{
  OFFSET {offset} 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  End Site {{ OFFSET 0 -20 0 }}
 }}
}}
MOTION
Frames: {len(translations)}
Frame Time: 0.01
'''
    return header+'\n'.join(f'{i} 100 0 0 0 0 {v} 0 0 {30*i} 0 0' for i,v in enumerate(translations))


class SourceConsistency(unittest.TestCase):
    def test_scene_precision_domain_rejects_huge_native_Y_without_recentering(self):
        good=inspect_scene_domain(source(),100.)
        self.assertTrue(good['scene_domain_passed']);self.assertEqual(good['world_up_axis'],'Y')
        bad=inspect_scene_domain(source().replace(' 100 0 0 0 0 ',' 3.08352e26 0 0 0 0 '),100.)
        self.assertFalse(bad['scene_domain_passed']);self.assertFalse(bad['scene_recentered'])
        self.assertGreater(bad['maximum_abs_scene_translation_m'],1e24)

    def test_different_self_consistent_rigs_are_not_internal_failures(self):
        a=inspect_bvh(source(),1e-10);b=inspect_bvh(source(30,(30,30)),1e-10)
        for r in [a,b]:
            self.assertTrue(r['fixed_effective_geometry_within_arithmetic_check'])
            self.assertTrue(r['header_matches_effective_geometry_within_arithmetic_check'])
        self.assertNotEqual(a['effective_geometry_identity'],b['effective_geometry_identity'])

    def test_animated_override_is_reported_without_claiming_corrupt_source(self):
        r=inspect_bvh(source(20,(30,30)),1e-10)
        self.assertTrue(r['source_encoding_valid']);self.assertTrue(r['fixed_effective_geometry_within_arithmetic_check'])
        self.assertFalse(r['header_matches_effective_geometry_within_arithmetic_check'])

    def test_changing_joint_translation_cannot_claim_fixed_geometry(self):
        r=inspect_bvh(source(20,(20,21)),1e-10)
        self.assertTrue(r['source_encoding_valid']);self.assertFalse(r['fixed_effective_geometry_within_arithmetic_check'])
        self.assertFalse(r['actor_A_qualified'])

    def test_missing_motion_remains_a_failure(self):
        with self.assertRaises(ValueError):inspect_bvh('',1e-10)


if __name__=='__main__':unittest.main()
