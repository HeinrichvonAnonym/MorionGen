from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.humanml_rotations import cont6d_matrix,decode_local,orientation_parents,compose_bone_frames
from motiogen.evalkit.alignment.point_sources import decode_humanml_ric

CHAINS=[[0,2,5,8,11],[0,1,4,7,10],[0,3,6,9,12,15],[9,14,17,19,21],[9,13,16,18,20]]


class NativeRotations(unittest.TestCase):
    def features(self):
        f=np.zeros((4,263));f[:,3]=1
        f[:,67:193]=np.tile([1.,0,0,0,1,0],21)
        return f

    def test_real_rotation_columns_and_root_half_angle_clock(self):
        r=Rotation.from_rotvec([[.3,.2,-.1],[-.7,.4,1.2]]).as_matrix()
        a=np.concatenate([r[:,:,0],r[:,:,1]],axis=-1)
        np.testing.assert_allclose(cont6d_matrix(a),r,atol=1e-15)
        f=self.features();f[:,0]=.1
        np.testing.assert_allclose(decode_local(f)[:,0],Rotation.from_euler('Y',np.array([0,.2,.4,.6])[:,None]).as_matrix(),atol=1e-15)

    def test_rotations_are_retained_without_rewriting_ric_positions(self):
        f=self.features();before=decode_humanml_ric(f)
        r=Rotation.from_euler('Z',.7).as_matrix();f[:,67+14*6:67+15*6]=np.r_[r[:,0],r[:,1]]
        np.testing.assert_array_equal(decode_humanml_ric(f),before)
        np.testing.assert_allclose(decode_local(f)[0,15],r,atol=1e-15)

    def test_native_branch_orientation_resets_are_not_the_position_tree(self):
        parents=orientation_parents(CHAINS)
        self.assertEqual(parents[13],0);self.assertEqual(parents[14],0)
        local=decode_local(self.features());local[:,9]=Rotation.from_euler('X',.5).as_matrix()
        world=compose_bone_frames(local,parents)
        np.testing.assert_allclose(world[:,13],np.broadcast_to(np.eye(3),world[:,13].shape),atol=0)
        self.assertGreater(float(abs(world[:,12]-np.eye(3)).max()),.1)

    def test_missing_or_degenerate_rotation_is_never_identity(self):
        for v in ([0.,0,0,0,1,0],[1.,0,0,2,0,0],[1.,0,0,np.nan,1,0]):
            with self.assertRaises(ValueError):cont6d_matrix(np.asarray(v))


if __name__=='__main__':unittest.main()
