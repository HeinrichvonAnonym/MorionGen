from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.optical_sources import coincident_named_markers
from motiogen.evalkit.alignment.admission import admit_quality_records


class OpticalAdmission(unittest.TestCase):
    def test_literal_duplicates_distinguish_missing_and_valid_origins(self):
        p=np.array([[[0.,0,0],[1,0,0]],[[2,3,4],[2,3,4]],[[np.nan]*3,[np.nan]*3]])
        r=coincident_named_markers(p,['a','b'],{'head':['a','b','c']})
        self.assertEqual(r['faults'][0]['frame_indices'],[1])
        self.assertEqual(r['coverage']['head']['missing_named_markers'],['c'])
        p[1,1,0]=np.nextafter(2.,3.)
        self.assertTrue(coincident_named_markers(p,['a','b'],{'head':['a','b']})['source_quality_passed'])

    def test_tail_motion_is_excluded_but_widespread_actor_is_removed(self):
        rows=[dict(actor_id=a,source_id=a+str(i),source_quality_passed=i>=bad) for a,bad in [('tail',1),('widespread',2)] for i in range(10)]
        r=admit_quality_records(rows,.1);actors={x['actor_id']:x for x in r['actors']}
        self.assertEqual(actors['tail']['accepted_records'],9);self.assertEqual(actors['widespread']['accepted_records'],0)
        self.assertEqual(len(r['records']),20);self.assertFalse(r['A_passed'])

    def test_unknown_evidence_does_not_become_a_source_defect(self):
        with self.assertRaises(ValueError):admit_quality_records([dict(actor_id='a',source_id='s',source_quality_passed=None)],.1)
        with self.assertRaises(ValueError):admit_quality_records([],.1)


if __name__=='__main__':unittest.main()
