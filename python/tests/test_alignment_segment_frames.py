"""Nonrigid trunk definitions must fail even when one static pose matches."""
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'utils'), str(ROOT/'utils/motiogen')]
from motiogen.evalkit.alignment.articulated import FixedSkeleton
from motiogen.evalkit.alignment.declared_validation import source_fk
from motiogen.evalkit.alignment.segment_frames import freeze, point_reference, mapped_frame, propagated_precision, assess
from motiogen.evalkit.alignment.transforms import numerical_precision
from motiogen.evalkit.rom.geometry import frame_from_axes


class SegmentFrames(unittest.TestCase):
    def setUp(self):
        self.skeleton = FixedSkeleton(('hip','chest','neck','left','right'), (-1,0,1,1,1),
            np.array([[0,0,0],[0,.4,0],[0,.2,0],[0,0,-.12],[0,0,.12]]), ('XYZ',)*5)
        self.spec = dict(body='chest', superior='neck', left='left', right='right')
        self.mapping = freeze(self.skeleton, self.spec)
        self.precision = propagated_precision(self.mapping, numerical_precision(dtype='float64', operations=4096, coordinate_scale_m=100))
        rng = np.random.default_rng(811)
        self.q = rng.uniform(-2.9, 2.9, (80,5,3))
        self.ref = source_fk(self.skeleton.names, self.skeleton.parents, self.skeleton.orders,
                             self.skeleton.offsets_m, self.q, rng.uniform(-10,10,(80,3)))

    def test_fixed_basis_survives_arbitrary_poses_and_child_rotations(self):
        points = point_reference(self.ref[...,:3,3], self.skeleton.names, self.mapping)
        self.assertEqual(assess(mapped_frame(self.ref[:,1], self.mapping), points, self.precision)['status'], 'passed')

    def test_cross_joint_superior_axis_is_not_a_rigid_anchor(self):
        with self.assertRaises(ValueError): freeze(self.skeleton, dict(self.spec, superior='hip'))

    def test_old_hip_to_neck_axis_drifts_when_chest_bends(self):
        q = np.zeros((2,5,3));q[1,1,2] = .5
        source = source_fk(self.skeleton.names,self.skeleton.parents,self.skeleton.orders,
                            self.skeleton.offsets_m,q,np.zeros((2,3)))
        p = source[...,:3,3]
        old = source[:,1].copy()
        old[:,:3,:3] = frame_from_axes(p[:,2]-p[:,0], p[:,4]-p[:,3]).swapaxes(-1,-2)
        self.assertEqual(assess(source[:1,1],old[:1],self.precision)['status'], 'passed')
        self.assertEqual(assess(source[:,1],old,self.precision)['failed_frame_indices'], [1])

    def test_wrong_axis_and_zero_are_detected(self):
        target = point_reference(self.ref[...,:3,3],self.skeleton.names,self.mapping)
        for rot in (Rotation.from_euler('X',90,degrees=True), Rotation.from_euler('Y',1,degrees=True)):
            wrong = dict(self.mapping,body_to_segment=rot.as_matrix().tolist())
            self.assertEqual(assess(mapped_frame(self.ref[:,1],wrong),target,self.precision)['status'],'failed')

    def test_unidentifiable_frame_and_large_uncertainty_are_rejected(self):
        offsets = self.skeleton.offsets_m.copy();offsets[4] = [0,.2,-.12]
        with self.assertRaises(ValueError): freeze(FixedSkeleton(self.skeleton.names,self.skeleton.parents,offsets,self.skeleton.orders),self.spec)
        from motiogen.evalkit.alignment.transforms import Precision
        with self.assertRaises(ValueError): propagated_precision(self.mapping,Precision(.2,.1,.1,'measurement','independent test source'))

    def test_missing_points_are_not_filled(self):
        p = self.ref[...,:3,3].copy();p[3,2,0] = np.nan
        with self.assertRaises(ValueError):point_reference(p,self.skeleton.names,self.mapping)


if __name__ == '__main__':unittest.main()
