from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.provided_joint import SourceSpline


class DeclaredSpline(unittest.TestCase):
    def test_cubic_inside_and_endpoint_linear_outside(self):
        x=np.array([-1.,0.,.7,2.,3.]);f=lambda t:t**3-2*t*t+3*t+1
        s=SourceSpline(x,f(x));q=np.linspace(-1,3,67)
        np.testing.assert_allclose(s(q),f(q),atol=2e-14,rtol=1e-14)
        np.testing.assert_allclose(s(np.array([-2.,4.])),[f(-1)-(3+4+3),f(3)+(27-12+3)],atol=2e-14)

    def test_actual_opensim_function_including_extrapolation(self):
        import opensim as osim
        x=np.array([0.,.174533,.349066,.523599,.698132,.872665,1.0472,1.22173,1.39626,1.5708,1.74533,1.91986,2.0944])
        y=np.array([.00113686,-.00629212,-.105582,-.253683,-.414245,-.579047,-.747244,-.91799,-1.09044,-1.26379,-1.43763,-1.61186,-1.78634])
        original=osim.SimmSpline()
        for a,b in zip(x,y):original.addPoint(float(a),float(b))
        q=np.r_[x,np.linspace(-.2,2.8,257)];expected=[original.calcValue(osim.Vector([float(v)])) for v in q]
        np.testing.assert_allclose(SourceSpline(x,y)(q),expected,rtol=0,atol=2e-15)

    def test_affine_quadratic_and_malformed(self):
        np.testing.assert_allclose(SourceSpline([0,1],[2,5])(np.array([-1,0,.3,1,2])),[-1,2,2.9,5,8])
        np.testing.assert_allclose(SourceSpline([0,1,2],[0,1,4])(np.array([.25,1.5])),[.0625,2.25])
        with self.assertRaises(ValueError):SourceSpline([0,0],[1,2])


if __name__=='__main__':unittest.main()
