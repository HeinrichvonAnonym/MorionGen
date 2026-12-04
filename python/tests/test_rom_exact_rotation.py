"""Continuous membership and honest singular/boundary handling."""
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.rom.exact_rotation import forward,membership,distance,segment_basis,feature_rotation


def definition(shoulder):
    axes = [[0,1,0],[-1,0,0],[0,1,0]] if shoulder else [[0,0,1],[1,0,0],[0,1,0]]
    coefficients = [[1,0,0,0],[0,1,0,0],[-1,0,1,0]] if shoulder else np.c_[np.eye(3),np.zeros(3)].tolist()
    bounds=[[-95,130],[0,180],[-90,120]] if shoulder else [[-30,120],[-50,30],[-45,45]]
    return {'drivers':['a','b','c'],'bounds_rad':np.radians(bounds).tolist(),
            'factors':[dict(axis=a,affine=v) for a,v in zip(axes,coefficients)]}


class ExactROM(unittest.TestCase):
    def test_interior_and_corners_have_in_range_forward_witnesses(self):
        rng=np.random.default_rng(981)
        for shoulder in (False,True):
            d=definition(shoulder);b=np.array(d['bounds_rad'])
            for q in rng.uniform(b[:,0],b[:,1],(80,3)):
                r=forward(d,q);got=membership(d,r,2e-11)
                self.assertEqual(got['status'],'inside',got)
                w=np.array(got['coordinates_rad'])
                self.assertTrue(np.all(w>=b[:,0]) and np.all(w<=b[:,1]))
                self.assertLessEqual(distance(forward(d,w),r),2e-11)

    def test_tiny_exceedance_is_not_hidden_by_degree_tolerance(self):
        for shoulder in (False,True):
            d=definition(shoulder);b=np.array(d['bounds_rad']);q=b.mean(1)
            for i in (0,2):
                for edge,sign in ((0,-1),(1,1)):
                    p=q.copy();p[i]=b[i,edge]+sign*1e-5
                    got=membership(d,forward(d,p),2e-11)
                    self.assertEqual(got['status'],'outside',(shoulder,i,edge,got))

    def test_zero_elevation_is_not_a_false_rejection(self):
        d=definition(True)
        for c in (-1.,0.,1.):
            got=membership(d,forward(d,np.array([.2,0,c])),2e-11)
            self.assertEqual(got['status'],'inside',got)

    def test_left_hip_coordinate_signs_are_preserved(self):
        d=definition(False)
        d['factors'][1]['affine'][1]=-1
        d['factors'][2]['affine'][2]=-1
        for q in ([-.4,-.7,.6],[1.9,.4,-.7]):
            got=membership(d,forward(d,np.array(q)),2e-11)
            self.assertEqual(got['status'],'inside',got)
            np.testing.assert_allclose(got['coordinates_rad'],q,atol=2e-11,rtol=0)

    def test_near_singularity_cannot_be_used_as_exceedance_proof(self):
        d=definition(True)
        got=membership(d,forward(d,np.array([2.8,1e-7,2.8])),2e-11)
        self.assertEqual(got['status'],'unknown',got)

    def test_near_overhead_has_a_witness_without_acos_cancellation(self):
        d=definition(True)
        d['factors'][0]['axis']=[0.,np.sqrt(1-3.5e-6**2),3.5e-6]
        d['factors'][2]['axis']=d['factors'][0]['axis']
        d['factors'][1]['axis']=[0.,0.,1.]
        for delta in (1e-5,1e-8):
            q=np.array([.3,np.pi-delta,.4]);got=membership(d,forward(d,q),2e-11)
            self.assertEqual(got['status'],'inside',got)

    def test_nan_reflection_and_unsupported_chart_are_errors(self):
        d=definition(False)
        for r in (np.full((3,3),np.nan),np.diag([1,1,-1])):
            with self.assertRaises(ValueError):membership(d,r,2e-11)
        d['bounds_rad'][0][0]=-8
        with self.assertRaises(ValueError):membership(d,np.eye(3),2e-11)

    def test_feature_basis_preserves_swing_twist_and_left_mirroring(self):
        d=definition(False);u=np.array([0.,-1.,0]);v=np.array([-1.,0.,0]);s=np.diag([1.,1.,-1.])
        r=forward(d,np.array([.3,-.4,.2]))
        for side,mirror in (('r',np.eye(3)),('l',s)):
            d.update(feature_side=side,feature_basis_at_zero=segment_basis(mirror@u,mirror@v).tolist())
            mapped=feature_rotation(d,mirror@r@u,mirror@r@(v+.4*u))
            self.assertLess(distance(mapped,r),1e-14)
        with self.assertRaises(ValueError):segment_basis(u,u)


if __name__=='__main__':unittest.main()
