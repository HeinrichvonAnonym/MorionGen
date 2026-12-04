"""Independent FK tests for OSIM shoulder/axial structure and shared actor geometry."""
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'utils'), str(ROOT / 'utils/motiogen')]
from motiogen.evalkit.alignment.articulated import FixedSkeleton, shared_geometry, compile_osim, NativeOSIM, assess_transfer
from motiogen.evalkit.alignment.transforms import numerical_precision


class ArticulatedModels(unittest.TestCase):
    def setUp(self):
        folder = ROOT / 'develop_logs/test_runs/20261125_osim_alignment_actor/unit_scratch'
        folder.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=folder); self.addCleanup(self.tmp.cleanup)
        self.precision = numerical_precision(dtype='float64', operations=4096, coordinate_scale_m=100.)
        self.names = ['pelvis', 'chest', 'clavicle', 'scapula', 'upper_arm', 'neck', 'head']
        self.parents = [-1, 0, 1, 2, 3, 1, 5]
        self.offsets = np.array([[0,0,0],[0,.4,0],[.05,.15,0],[.06,0,0],[.06,0,0],[0,.2,0],[0,.1,0]])
        self.orders = ['XYZ', 'XZY', 'YXZ', 'YZX', 'ZXY', 'ZYX', 'XYZ']

    def recordings(self):
        return [{'family': f'cal{i}', 'names': self.names, 'parents': self.parents, 'orders': self.orders,
                 'local_positions_m': np.tile(self.offsets, (3 + i * 20, 1, 1))} for i in range(2)]

    def test_multiaction_fixed_geometry_and_every_native_rotation_order(self):
        skeleton, evidence = shared_geometry(self.recordings(), self.precision.translation_m)
        receipt = compile_osim(skeleton, Path(self.tmp.name) / 'actor.osim', actor_id='actor/one', geometry_evidence=evidence)
        rng = np.random.default_rng(1025)
        q = rng.uniform(-.9, .9, (7, len(self.names), 3)); p = rng.uniform(-1, 1, (7, 3))
        # Independent SciPy FK, not the OSIM model or compiled XML itself.
        reference = np.tile(np.eye(4), (len(q), len(self.names), 1, 1))
        for i, name in enumerate(self.names):
            local = np.tile(np.eye(4), (len(q), 1, 1))
            local[:, :3, :3] = Rotation.from_euler(self.orders[i], q[:, i]).as_matrix()
            local[:, :3, 3] = p if i == 0 else self.offsets[i]
            reference[:, i] = local if i == 0 else reference[:, self.parents[i]] @ local
        got = NativeOSIM(receipt).evaluate(q, p)
        selected = NativeOSIM(receipt).evaluate(q, p, body_names=['neck', 'pelvis'])
        np.testing.assert_array_equal(selected, got[:, [5, 0]])
        row = assess_transfer(got, reference, self.names, self.precision)
        self.assertEqual(row['status'], 'passed', row)
        self.assertFalse(receipt['actor_A_qualified']); self.assertFalse(receipt['K_allowed'])
        self.assertFalse(receipt['external_head_or_shoulder_FK'])

    def test_same_actor_body_conflict_not_split_or_averaged_into_a_pass(self):
        records = self.recordings(); records[1]['local_positions_m'][:, 4, 0] += .02
        skeleton, evidence = shared_geometry(records, self.precision.translation_m)
        self.assertEqual(evidence['status'], 'failed')
        self.assertEqual(len(evidence['recordings']), 2)
        with self.assertRaises(ValueError):
            compile_osim(skeleton, Path(self.tmp.name)/'actor.osim', actor_id='same_actor', geometry_evidence=evidence)
        diagnostic = compile_osim(skeleton, Path(self.tmp.name)/'candidate.osim', actor_id='same_actor',
                                  geometry_evidence=evidence, diagnostic_candidate=True)
        self.assertEqual(diagnostic['geometry_evidence']['status'], 'failed')
        self.assertTrue(diagnostic['diagnostic_candidate'])
        self.assertFalse(diagnostic['actor_A_qualified'])
        self.assertFalse(diagnostic['K_allowed'])

    def test_geometry_cannot_be_mutated_after_freezing(self):
        skeleton, evidence = shared_geometry(self.recordings(), self.precision.translation_m)
        with self.assertRaises(ValueError): skeleton.offsets_m[2, 0] = .4

    def test_repeated_clip_does_not_count_as_multiaction(self):
        records = self.recordings(); records[1]['family'] = records[0]['family']
        with self.assertRaises(ValueError): shared_geometry(records, self.precision.translation_m)

    def test_topology_cannot_change_per_recording(self):
        records = self.recordings(); records[1]['parents'] = list(records[1]['parents']); records[1]['parents'][4] = 1
        with self.assertRaises(ValueError): shared_geometry(records, self.precision.translation_m)


if __name__ == '__main__': unittest.main()
