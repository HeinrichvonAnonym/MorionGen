from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.humanml_observations import bone_directions,position_parents,point_directions


class HumanMLObservations(unittest.TestCase):
    def test_axial_gauge_is_not_an_extra_observed_direction(self):
        frames=np.tile(np.eye(3),(2,22,1,1));axes=np.tile([0.,1.,0.],(22,1));axes[0]=0
        frames[1,15]=[[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]]
        np.testing.assert_array_equal(bone_directions(frames,axes)[0],bone_directions(frames,axes)[1])
        self.assertFalse(np.array_equal(frames[0,15],frames[1,15]))

    def test_incoming_line_uses_position_parent_even_when_rotation_resets(self):
        chains=[[0,2,5,8,11],[0,1,4,7,10],[0,3,6,9,12,15],[9,14,17,19,21],[9,13,16,18,20]]
        parents=position_parents(chains)
        self.assertEqual(parents[13],9);self.assertEqual(parents[14],9)
        p=np.zeros((1,22,3))
        for j in range(1,22):p[:,j]=p[:,parents[j]]+[1,j/22,0]
        expected=np.array([1,13/22,0]);expected/=np.linalg.norm(expected)
        np.testing.assert_allclose(point_directions(p,parents)[0,12],expected)

    def test_missing_direction_is_not_an_identity_or_zero(self):
        with self.assertRaises(ValueError):point_directions(np.zeros((1,22,3)),[-1]+[0]*21)
        with self.assertRaises(ValueError):bone_directions(np.tile(np.eye(3),(1,22,1,1)),np.zeros((22,3)))


if __name__=='__main__':unittest.main()
