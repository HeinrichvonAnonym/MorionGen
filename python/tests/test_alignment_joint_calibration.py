import sys
from pathlib import Path
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.joint_calibration import joint_centres, rigid_geometry_witness
from motiogen.evalkit.alignment.transforms import numerical_precision


class JointCalibration(unittest.TestCase):
    def setUp(self):
        self.precision=numerical_precision(dtype='float64',operations=512,coordinate_scale_m=10.)

    def test_independent_frames_recover_centres_with_arbitrary_local_gauges(self):
        rng=np.random.default_rng(7); n=60
        p=np.tile(np.eye(4),(n,1,1));c=p.copy()
        p[:,:3,:3]=Rotation.random(n,random_state=rng).as_matrix()
        c[:,:3,:3]=Rotation.random(n,random_state=rng).as_matrix()
        a=np.array([.2,.3,-.1]);b=np.array([-.1,.05,.08])
        p[:,:3,3]=rng.normal(size=(n,3))
        c[:,:3,3]=p[:,:3,3]+np.einsum('tij,j->ti',p[:,:3,:3],a)-np.einsum('tij,j->ti',c[:,:3,:3],b)
        result=joint_centres(p,c,self.precision,['action1']*30+['action2']*30)
        self.assertEqual(result['status'],'identified')
        np.testing.assert_allclose(result['parent_centre_m'],a,atol=1e-14)
        np.testing.assert_allclose(result['child_centre_m'],b,atol=1e-14)

    def test_hinge_axis_coordinate_not_invented(self):
        p=np.tile(np.eye(4),(30,1,1));c=p.copy()
        c[:,:3,:3]=Rotation.from_euler('Z',np.linspace(-1,1,30)[:,None]).as_matrix();c[:,0,3]=.2
        result=joint_centres(p,c,self.precision,['action']*30)
        self.assertEqual(result['rank'],5)
        self.assertIsNone(result['parent_centre_m'])
        self.assertEqual(len(result['nullspace']),1)

    def test_rigid_frame_gauge_allowed_but_shape_change_detected(self):
        left={'a':[0,0,0],'b':[1,0,0],'c':[0,2,0]}
        r=Rotation.from_euler('XYZ',[.3,.4,.5]).as_matrix()
        right={k:r@v+np.array([4,5,6]) for k,v in left.items()}
        self.assertEqual(rigid_geometry_witness(left,right,1e-10)['status'],'not_refuted')
        right['b']=right['a']+1.02*(right['b']-right['a'])
        self.assertEqual(rigid_geometry_witness(left,right,1e-10)['status'],'incompatible')


if __name__=='__main__':unittest.main()
