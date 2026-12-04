from pathlib import Path
import sys
import unittest
import json
import copy
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.declared_geometry_admission import admit_fixed_geometry,native_local_lengths


def record(name,length,motions):
    return {'source_id':name,'actor_id':'actor','source':{'path':name,'sha256':'fixture'},
            'geometry':{'same_bone_fixed_attachments':length},'motion_families':motions}


class GeometryAdmission(unittest.TestCase):
    def test_native_body_frame_redefinition_does_not_change_shape_admission(self):
        definition={'segments':[{'name':'head','points':{'a':{'pos_b_m':[.1,.2,.3]},'b':{'pos_b_m':[.4,.1,.2]},'c':{'pos_b_m':[-.1,.2,.4]}}}]}
        before=native_local_lengths(definition);changed=copy.deepcopy(definition)
        for point in changed['segments'][0]['points'].values():
            x=np.asarray(point['pos_b_m']);point['pos_b_m']=[float(-x[1]+.2),float(x[0]-.1),float(x[2]+.3)]
        after=native_local_lengths(changed)
        self.assertEqual(before.keys(),after.keys())
        for name in before:self.assertAlmostEqual(before[name],after[name],places=14)
        changed['segments'][0]['points']['a']['pos_b_m'][2]+=.04
        self.assertGreater(max(abs(before[k]-v) for k,v in native_local_lengths(changed).items()),.005)

    def test_tail_is_a_motion_not_a_frame_or_fragment_vote(self):
        rows=[record('core',.3,[str(i) for i in range(9)]),record('tail',.32,['bad']*100)]
        r=admit_fixed_geometry(rows,.005,.1)
        self.assertEqual(r['actors'][0]['decision'],'admit')
        self.assertEqual(r['actors'][0]['known_original_motion_families'],10)
        self.assertEqual(sum(m['decision']=='exclude' for m in r['motions']),1)
        json.dumps(r,allow_nan=False)

    def test_widespread_conflict_excludes_whole_actor(self):
        r=admit_fixed_geometry([record('a',.3,[str(i) for i in range(8)]),record('b',.306,['8','9'])],.005,.1)
        self.assertEqual(r['actors'][0]['decision'],'exclude')
        self.assertTrue(all(s['decision']=='exclude' for s in r['sources']))

    def test_central_exemplar_cannot_hide_pairwise_excess(self):
        r=admit_fixed_geometry([record('a',.3,['a']),record('b',.304,['b']),record('c',.308,['c'])],.005,.1)
        self.assertEqual(r['actors'][0]['largest_compatible_motion_core'],2)
        self.assertEqual(r['actors'][0]['decision'],'exclude')

    def test_exact_limit_is_not_above_limit_and_empty_cannot_pass(self):
        r=admit_fixed_geometry([record('a',.3,['a']),record('b',.305,['b'])],.005,.1)
        self.assertEqual(r['actors'][0]['decision'],'admit')
        with self.assertRaises(ValueError):admit_fixed_geometry([],.005,.1)

    def test_conflicting_exports_of_one_capture_cannot_be_split(self):
        r=admit_fixed_geometry([record('a',.3,['capture']),record('b',.32,['capture'])],.005,.1)
        self.assertEqual(r['actors'][0]['largest_compatible_motion_core'],0)
        self.assertEqual(r['motions'][0]['decision'],'exclude')

    def test_record_ranges_cannot_hide_behind_equal_medians(self):
        rows=[record('a',.3,['a']),record('b',.3,['b'])]
        rows[1]['geometry_bounds']={'same_bone_fixed_attachments':(.29,.31)}
        r=admit_fixed_geometry(rows,.005,.1)
        self.assertEqual(r['actors'][0]['decision'],'exclude')
        self.assertEqual(r['actors'][0]['internally_inconsistent_source_files'],['b'])
        self.assertEqual(r['actors'][0]['largest_compatible_motion_core'],1)

    def test_bounded_lengths_use_extremes_not_only_central_values(self):
        rows=[record('a',.3,['a']),record('b',.304,['b'])]
        rows[0]['geometry_bounds']={'same_bone_fixed_attachments':(.299,.301)}
        rows[1]['geometry_bounds']={'same_bone_fixed_attachments':(.303,.305)}
        r=admit_fixed_geometry(rows,.005,.1)
        self.assertFalse(r['actors'][0]['pairs'][0]['compatible'])
        self.assertAlmostEqual(r['actors'][0]['pairs'][0]['maximum_fixed_length_difference_m'],.006)

    def test_one_internally_inconsistent_motion_is_a_tail_not_unknown(self):
        rows=[record('core',.3,[str(i) for i in range(9)]),record('tail',.3,['9'])]
        rows[1]['geometry_bounds']={'same_bone_fixed_attachments':(.29,.31)}
        r=admit_fixed_geometry(rows,.005,.1)
        self.assertEqual(r['actors'][0]['known_original_motion_families'],10)
        self.assertEqual(r['actors'][0]['decision'],'admit')
        self.assertEqual(r['sources'][1]['decision'],'exclude')


if __name__=='__main__':unittest.main()
