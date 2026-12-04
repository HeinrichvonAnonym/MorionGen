from copy import deepcopy
from pathlib import Path
import sys
import unittest
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'utils'))
from motiogen.evalkit.alignment.admission import admit, actor_label


def rows(count=20):
    return [{'package':'LAB', 'member':f'EAWS/S2/S2P{i:02}R1.bvh', 'sha256':str(i), 'bytes':10,
             'frames':5, 'source_encoding_valid':True, 'maximum_non_scene_translation_drift_m':0.,
             'part_checks':[{'name':'Head','parent':'Neck','first_effective_translation_m':[0,.2,0]},
                            {'name':'LeftHandIndex3','parent':'LeftHandIndex2','first_effective_translation_m':[.01,0,0]}]}
            for i in range(count)]


POLICY = {'fixed_translation_bound_m':1e-10,'maximum_tail_fraction':.1}


class Admission(unittest.TestCase):
    def test_scene_corruption_is_an_exclusion_not_a_geometry_repair(self):
        data=rows()
        for r in data:r['scene_domain_passed']=True
        data[-1]['scene_domain_passed']=False
        result=admit(data,dict(POLICY,require_scene_domain=True))
        self.assertEqual(result['counts']['admit_files'],19)
        self.assertEqual(result['records'][-1]['quality'],'source_scene_outside_registered_numerical_domain')

    def test_tail_preserves_denominators_and_does_not_grant_A(self):
        data=rows();data[-1]['part_checks'][0]['first_effective_translation_m'][1]=.3
        result=admit(data,POLICY)
        self.assertEqual(result['counts']['admit_files'],19)
        self.assertEqual(result['counts']['exclude_known_frames'],5)
        self.assertEqual(len(result['records']),20)
        self.assertFalse(result['A_passed']);self.assertFalse(result['k2_0_allowed'])

    def test_widespread_finger_difference_excludes_whole_actor(self):
        data=rows()
        for r in data[-3:]:r['part_checks'][1]['first_effective_translation_m'][0]=.02
        result=admit(data,POLICY)
        self.assertEqual(result['counts']['admit_files'],0)
        self.assertEqual(result['actors'][0]['source_inconsistent_or_missing_files'],3)

    def test_empty_files_count_against_actor_not_only_readable_subset(self):
        data=rows()
        for r in data[-3:]:r.update(source_encoding_valid=False,frames=0,bytes=0)
        self.assertEqual(admit(data,POLICY)['counts']['admit_files'],0)

    def test_explicit_exclusions_and_invalid_identity(self):
        policy=dict(POLICY,excluded_actors=['LAB/S2'])
        self.assertEqual(admit(rows(),policy)['counts']['admit_files'],0)
        with self.assertRaises(ValueError):admit(rows(),dict(POLICY,excluded_actors=['LAB/S99']))
        with self.assertRaises(ValueError):admit(rows()+rows(),POLICY)

    def test_fixed_geometry_drift_and_topology_are_checked(self):
        data=rows();data[-1]['maximum_non_scene_translation_drift_m']=1e-6
        data[-2]['part_checks'][0]['parent']='Hips'
        self.assertEqual(admit(data,POLICY)['counts']['admit_files'],18)

    def test_selection_is_order_independent_and_nonmutating(self):
        data=rows();before=deepcopy(data)
        self.assertEqual(admit(data,POLICY),admit(list(reversed(data)),POLICY))
        self.assertEqual(data,before)
        self.assertNotEqual(actor_label('Television_AssemblyPackaging','Television_AssemblyPackaging/Packaging/S01/a.bvh'),
                            actor_label('Television_AssemblyPackaging','Television_AssemblyPackaging/Television_Assembly/S01/a.bvh'))


if __name__=='__main__':unittest.main()
