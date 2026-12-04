import sys
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.articulated import FixedSkeleton,compile_osim,NativeOSIM
from motiogen.evalkit.alignment.humanml_actor import bone_fk


class HumanMLActorTests(unittest.TestCase):
    def test_offset_rotates_in_child_frame_and_survives_export(self):
        names=('root','bone','leaf');parents=(-1,0,1)
        offsets=np.array([[0,0,0],[0,1,0],[1,0,0]],float)
        skeleton=FixedSkeleton(names,parents,offsets,('XYZ',)*3)
        q=np.array([[[0,0,0],[0,0,np.pi/2],[0,0,0]],[[.2,.3,.4],[.4,-.2,.3],[.3,.2,-.1]]])
        local=Rotation.from_euler('XYZ',q.reshape(-1,3)).as_matrix().reshape(2,3,3,3)
        world=local.copy()
        for j,parent in enumerate(parents[1:],1):world[:,j]=world[:,parent]@local[:,j]
        root=np.array([[0,0,0],[.5,1.,-.2]])
        with tempfile.TemporaryDirectory() as folder:
            receipt=compile_osim(skeleton,Path(folder)/'actor.osim',actor_id='virtual/test',
                geometry_evidence={'status':'passed','reference_origin':'known_test_geometry'},offset_frame='child',world_up='Y')
            got=NativeOSIM(receipt).evaluate(q,root)
        np.testing.assert_allclose(got[...,:3,3],bone_fk(world,root,offsets,parents),atol=2e-15)
        np.testing.assert_allclose(got[...,:3,:3],world,atol=2e-15)
        np.testing.assert_allclose(got[0,1,:3,3],[-1,0,0],atol=2e-15)
        self.assertEqual(receipt['geometry']['offset_frame'],'child')


if __name__=='__main__':unittest.main()
