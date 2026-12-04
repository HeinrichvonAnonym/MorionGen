import sys
from pathlib import Path
import unittest
import json
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.actor_correspondence import limb_lengths,compare_actor_geometry


class PairTests(unittest.TestCase):
    def test_rigid_length_witness_does_not_confuse_offset_axes_or_identity(self):
        def geometry(v):return {'names':['a','b'],'parents':[-1,0],'offsets_m':[[0,0,0],v]}
        a=limb_lengths(geometry([1,0,0]),{'bone':['a','b']})
        b=limb_lengths(geometry([0,1,0]),{'bone':['a','b']})
        equal=compare_actor_geometry(a,b)
        self.assertFalse(equal['fixed_joint_centre_congruence_refuted'])
        self.assertFalse(equal['actor_identity_inferred_from_similar_geometry'])
        self.assertEqual(json.loads(json.dumps(equal)),equal)
        c=limb_lengths(geometry([0,1.001,0]),{'bone':['a','b']})
        self.assertTrue(compare_actor_geometry(a,c)['fixed_joint_centre_congruence_refuted'])

    def test_cannot_measure_across_an_unregistered_articulated_chain(self):
        g={'names':['a','b','c'],'parents':[-1,0,1],'offsets_m':[[0,0,0],[0,1,0],[1,0,0]]}
        with self.assertRaises(ValueError):limb_lengths(g,{'bone':['a','c']})


if __name__=='__main__':unittest.main()
