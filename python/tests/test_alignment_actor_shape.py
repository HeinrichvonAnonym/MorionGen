from pathlib import Path
import sys
import unittest
import tempfile
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.actor_shape import joint_attachment_distances,compare_shapes


class ActorShape(unittest.TestCase):
    def model(self,path,points):
        frames=''.join(f'<PhysicalOffsetFrame name="{i}"><socket_parent>/bodyset/bone</socket_parent><translation>{x} {y} {z}</translation><orientation>0 0 0</orientation></PhysicalOffsetFrame>' for i,(x,y,z) in enumerate(points))
        path.write_text('<OpenSimDocument><Model><JointSet><objects><CustomJoint name="j"><frames>'+frames+'</frames></CustomJoint></objects></JointSet></Model></OpenSimDocument>')
        return joint_attachment_distances(path)

    def test_frame_origin_and_axis_cannot_explain_different_bone_lengths(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);points=np.array([[0.,0,0],[0,.4,0],[.1,0,0]])
            left=self.model(p/'a.osim',points)
            rotation=np.array([[0,0,1],[1,0,0],[0,1,0]])
            right=self.model(p/'b.osim',points@rotation.T+[2,3,4])
            self.assertEqual(compare_shapes(left,right,1e-12)['status'],'not_refuted')
            points[1,1]=.48;changed=self.model(p/'c.osim',points)
            result=compare_shapes(left,changed,1e-12)
            self.assertEqual(result['status'],'fixed_rigid_mapping_refuted')
            self.assertAlmostEqual(result['any_common_model_endpoint_error_lower_bound_m'],.02)

    def test_missing_semantics_cannot_pass(self):
        self.assertEqual(compare_shapes({'a':1},{'b':1},1e-12)['status'],'unmatched_source_attachment_semantics')
        with self.assertRaises(ValueError):compare_shapes({}, {},1e-12)


if __name__=='__main__':unittest.main()
