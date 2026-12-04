from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.spherical_arc import calibrate_arc,arc_coordinates


class SphericalArc(unittest.TestCase):
    def test_two_action_geometry_and_unseen_direction(self):
        rng=np.random.default_rng(938);unit=rng.normal(size=(100,3));unit/=np.linalg.norm(unit,axis=-1,keepdims=True)
        c=np.array([.1,.2,-.3]);p=c+.25*unit
        result=calibrate_arc([{'recording_id':'a','points':p[:50]},{'recording_id':'b','points':p[50:]}])
        np.testing.assert_allclose(result['centre_m'],c,atol=2e-15)
        self.assertAlmostEqual(result['radius_m'],.25)
        q,pred,e=arc_coordinates(c+np.array([[0.,0.,.25]]),result)
        np.testing.assert_allclose(pred,c+[[0,0,.25]],atol=2e-15);self.assertLess(float(e[0]),2e-15)

    def test_planar_circle_cannot_identify_a_three_dimensional_centre(self):
        a=np.linspace(0,2*np.pi,80,endpoint=False);p=np.c_[np.cos(a),np.sin(a),np.zeros(80)]
        r=calibrate_arc([{'recording_id':'a','points':p[:40]},{'recording_id':'b','points':p[40:]}])
        self.assertEqual(r['status'],'unidentifiable');self.assertNotIn('centre_m',r)

    def test_wrong_radius_remains_a_validation_error(self):
        d={'centre_m':[0,0,0],'radius_m':.3}
        _,pred,e=arc_coordinates(np.array([[0.,.34,0.]]),d)
        self.assertAlmostEqual(float(e[0]),.04);np.testing.assert_allclose(pred,[[0,.3,0]])
        self.assertEqual(d['radius_m'],.3)


if __name__=='__main__':unittest.main()
