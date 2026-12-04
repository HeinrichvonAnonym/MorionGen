import sys
from pathlib import Path
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.rig_frames import frame_rotations, map_local_rotations


def fk(local, offsets, parents):
    n,j=local.shape[:2];r=np.empty_like(local);p=np.zeros((n,j,3))
    for i,parent in enumerate(parents):
        r[:,i]=local[:,i] if parent<0 else r[:,parent]@local[:,i]
        if parent>=0:p[:,i]=p[:,parent]+np.einsum('tij,j->ti',r[:,parent],offsets[i])
    return r,p


class RigFrames(unittest.TestCase):
    def test_frame_change_does_not_change_body_geometry_or_motion(self):
        parents=[-1,0,1,1,2];d=np.array([[0,0,0],[0,.2,0],[.1,.1,0],[-.1,.1,0],[0,.3,0]])
        rng=np.random.default_rng(42);given=Rotation.random(5,random_state=rng).as_matrix();source=d.copy()
        for i,parent in enumerate(parents):
            if parent>=0:source[i]=given[parent]@d[i]
        bases,receipt=frame_rotations(d,source,parents)
        local=Rotation.random(40*5,random_state=rng).as_matrix().reshape(40,5,3,3)
        raw_r,raw_p=fk(local,source,parents)
        mapped_r,mapped_p=fk(map_local_rotations(local,bases,parents),d,parents)
        np.testing.assert_allclose(mapped_p,raw_p,atol=1e-14)
        np.testing.assert_allclose(mapped_r,raw_r@bases,atol=1e-14)
        self.assertTrue(receipt[0]['unidentified_axial_frame'])

    def test_wrong_length_cannot_be_hidden_by_frame_calibration(self):
        target=np.array([[0,0,0],[0,.2,0],[.1,0,0]])
        source=target.copy();source[2]*=1.2
        _,receipt=frame_rotations(target,source,[-1,0,1])
        self.assertAlmostEqual(receipt[1]['maximum_offset_error_m'],.02)


if __name__=='__main__':unittest.main()
