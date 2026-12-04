import unittest
import numpy as np
from motiogen.evalkit.alignment.planar_sources import trajectory_table,calibrate_planar,project_template


class PlanarSource(unittest.TestCase):
    def test_explicit_column_order_and_missing_values(self):
        names,p=trajectory_table(b'P2_T1,P1_T1,\n0,1\n,2\n')
        self.assertEqual(names,['P2_T1','P1_T1']);self.assertTrue(np.isnan(p[1,0]))
        with self.assertRaises(ValueError):trajectory_table(b'P1_T1,P1_T1,\n1,2\n')
        with self.assertRaises(ValueError):trajectory_table(b'P1_T1,P2_T1,\n1\n')

    def test_disjoint_planar_pose_and_independent_third_marker(self):
        template=np.array([[0,0],[.04,0],[.02,.03]])
        def motion(angles):
            c,s=np.cos(angles),np.sin(angles);r=np.stack([c,-s,s,c],axis=-1).reshape(-1,2,2)
            return np.einsum('tij,kj->tki',r,template)+np.array([.7,.2])
        cal=calibrate_planar([{'id':'a','points':motion([0,.1])},{'id':'b','points':motion([1,1.5])}])
        p=motion([2,2.5]);pred,_,_,_=project_template(p,cal)
        np.testing.assert_allclose(pred,p,atol=1e-15,rtol=0)
        p[:,2,1]+=.01
        pred,_,_,_=project_template(p,cal)
        np.testing.assert_allclose(np.linalg.norm(p[:,2]-pred[:,2],axis=-1),.01)
        self.assertFalse(cal['depth_qualified']);self.assertFalse(cal['full_SE3'])

    def test_opposite_view_is_frozen_without_changing_actor_geometry(self):
        template=np.array([[0,0],[.04,0],[.02,.03]])
        first=np.tile(template,(4,1,1));other=first*np.array([1,-1])
        cal=calibrate_planar([{'id':'supine','points':other,'view_sign':-1},
            {'id':'prone','points':first,'view_sign':1}])
        pred,_,_,_=project_template(other,cal,-1)
        np.testing.assert_allclose(pred,other,atol=1e-15)
        wrong,_,_,_=project_template(other,cal,1)
        self.assertGreater(np.linalg.norm(wrong[:,2]-other[:,2],axis=-1).min(),.05)


if __name__=='__main__':unittest.main()
