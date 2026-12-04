from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.world import WorldMapping
from motiogen.evalkit.alignment.declared_validation import source_fk


class WorldConventions(unittest.TestCase):
    def setUp(self):self.mapping=WorldMapping('Z','Y',np.array([[1,0,0],[0,0,1],[0,-1,0]]))

    def test_only_root_changes_and_full_articulated_FK_commutes(self):
        rng=np.random.default_rng(99);q=rng.uniform(-2,2,(100,4,3));p=rng.uniform(-8,8,(100,3))
        names=['root','spine','neck','arm'];parents=[-1,0,1,1];orders=['ZXY','XYZ','YXZ','ZYX']
        offsets=np.array([[0,0,0],[0,0,.4],[0,0,.2],[.2,0,0]])
        native=source_fk(names,parents,orders,offsets,q,p)
        mapped,root=self.mapping.coordinates(q,p,orders[0])
        np.testing.assert_array_equal(q[:,1:],mapped[:,1:])
        target=source_fk(names,parents,orders,offsets,mapped,root)
        np.testing.assert_allclose(target,self.mapping.frames(native),rtol=0,atol=1e-14)

    def test_y_up_cannot_be_assumed_z_up(self):
        with self.assertRaises(ValueError):WorldMapping('Y','Y',self.mapping.basis)
        with self.assertRaises(ValueError):WorldMapping('Z','Y',np.eye(3))

    def test_reflection_fitted_rotation_and_scale_are_rejected(self):
        for b in (np.diag([-1,1,1]),2*np.eye(3),Rotation.from_euler('Y',.2).as_matrix()):
            with self.assertRaises(ValueError):WorldMapping('Y','Y',b)

    def test_double_conversion_and_local_conjugation_are_detectably_wrong(self):
        r=Rotation.from_euler('XYZ',[.4,-.3,.8]).as_matrix();b=self.mapping.basis
        self.assertGreater(np.linalg.norm(b@r-b@r@b.T),1)
        p=np.array([.3,1.2,.7]);self.assertGreater(np.linalg.norm(self.mapping.points(p)-self.mapping.points(self.mapping.points(p))),1)


if __name__=='__main__':unittest.main()
