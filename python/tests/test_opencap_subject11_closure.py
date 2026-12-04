"""Guard the approved one-record scope transition independently of IK."""
from pathlib import Path
import copy
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'python/scripts'))
import osim_opencap_subject11_closure as closure


class Subject11DispositionTests(unittest.TestCase):
    def setUp(self):
        self.parent = closure.u.asset(closure.u.CFG / 'opencap_optical_disposition_v1.json')
        self.old = closure.u.read(self.parent)

    def test_only_approved_record_changes(self):
        new = closure.disposition_v2(self.old, self.parent, [])
        old_by_key = {(r['actor_id'], r['motion']): r for r in self.old['records']}
        changed = [(r['actor_id'], r['motion']) for r in new['records']
                   if r['decision'] != old_by_key[r['actor_id'], r['motion']]['decision']]
        self.assertEqual(changed, [(closure.ACTOR, closure.QUARANTINE)])
        self.assertEqual(new['original_records'], 170)
        self.assertEqual(new['retained_dynamic_records'], 117)
        self.assertEqual(new['retained_frames'], 57125)
        self.assertEqual(new['parent_disposition'], self.parent)
        self.assertFalse(new['A_qualified'])
        self.assertFalse(new['k2_0_allowed'])

    def test_calibration_quarantine_is_rejected(self):
        bad = copy.deepcopy(self.old)
        actor = next(a for a in bad['actors'] if a['actor_id'] == closure.ACTOR)
        actor['calibration_motions'] = ['squats1', closure.QUARANTINE]
        with self.assertRaises(AssertionError):
            closure.disposition_v2(bad, self.parent, [])

    def test_duplicate_record_is_rejected(self):
        bad = copy.deepcopy(self.old)
        bad['records'][-1] = copy.deepcopy(bad['records'][0])
        with self.assertRaises(AssertionError):
            closure.disposition_v2(bad, self.parent, [])


if __name__ == '__main__':
    unittest.main()
