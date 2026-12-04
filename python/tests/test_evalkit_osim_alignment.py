"""A-contract tests: known rigid mappings, counterexamples and evidence isolation."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'utils'))
from motiogen.evalkit.alignment.artifacts import asset, qualification_gate, validate_registration, verify_asset, write_new
from motiogen.evalkit.alignment.transforms import (Precision, numerical_precision, calibrate_local, assess_local,
                                                  errors, validate_transforms, assess_response, assess_joint_relative)
from motiogen.evalkit.alignment.rigidity import fixed_parent_point, pair_distance_witness


def transform(angle=(0., 0., 0.), offset=(0., 0., 0.)):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_euler('xyz', angle, degrees=True).as_matrix()
    t[:3, 3] = offset
    return t


class AlignmentGeometry(unittest.TestCase):
    def setUp(self):
        self.precision = numerical_precision(dtype='float64', operations=4096, coordinate_scale_m=100.)
        self.b = transform((12., -4., 30.), (.01, .02, -.03))
        self.cal = np.stack([transform((a, b, c), (a / 100., b / 100., c / 100.))
                             for a, b, c in [(0, 0, 0), (30, 4, -10), (-35, 20, 15), (11, 55, -60)]])
        self.held = np.stack([transform((a, b, c), (c / 100., a / 100., b / 100.))
                              for a, b, c in [(55, -21, 38), (-80, 11, 26), (22, 70, -6), (0, 0, 90)]])

    def test_known_mapping_recovers_and_generalizes_to_unseen_poses(self):
        mapping = calibrate_local(self.cal, self.cal @ self.b, self.precision)
        np.testing.assert_allclose(mapping, self.b, atol=1e-13, rtol=0)
        result = assess_local(self.held, self.held @ self.b, mapping, ['a', 'a', 'b', 'b'], self.precision, ['a', 'b'])
        self.assertEqual(result['status'], 'passed')

    def test_error_has_physical_units(self):
        p, r = errors(transform(), transform((0, 0, 1), (.002, 0, 0)), self.precision)
        self.assertAlmostEqual(float(p), .002, places=12)
        self.assertAlmostEqual(float(r), np.pi / 180, places=12)

    def test_rotation_pi_is_detected(self):
        _, r = errors(transform(), transform((0, 0, 180)), self.precision)
        self.assertAlmostEqual(float(r), np.pi, places=12)

    def test_single_spike_cannot_hide_behind_p95(self):
        source = np.repeat(self.held[:1], 100, axis=0)
        target = source @ self.b; target[-1, 0, 3] += .001
        result = assess_local(source, target, self.b, ['a'] * 50 + ['b'] * 50, self.precision, ['a', 'b'])
        self.assertEqual(result['status'], 'failed')

    def test_pose_dependent_mapping_is_rejected(self):
        target = self.held @ self.b
        target[-2:] = target[-2:] @ transform((0, 1, 0))
        result = assess_local(self.held, target, self.b, ['a', 'a', 'b', 'b'], self.precision, ['a', 'b'])
        self.assertEqual(result['status'], 'failed')

    def test_wrong_zero_is_rejected(self):
        wrong = self.b @ transform((.01, 0, 0))
        result = assess_local(self.held, self.held @ self.b, wrong, ['a', 'a', 'b', 'b'], self.precision, ['a', 'b'])
        self.assertEqual(result['status'], 'failed')

    def test_long_recording_does_not_dominate_shared_calibration(self):
        source = np.repeat(np.eye(4)[None], 101, axis=0)
        target = source.copy(); target[:100, 0, 3] = .001; target[100, 0, 3] = .003
        mapping = calibrate_local(source, target, self.precision, ['long'] * 100 + ['short'])
        self.assertAlmostEqual(mapping[0, 3], .002, places=14)

    def test_wrong_axis_cannot_pass_known_perturbation(self):
        before = transform(); source_after = transform((1, 0, 0)); wrong_after = transform((0, 1, 0))
        good = assess_response(before, source_after, before @ self.b, source_after @ self.b, self.b, self.precision)
        bad = assess_response(before, source_after, before @ self.b, wrong_after @ self.b, self.b, self.precision)
        self.assertEqual(good['status'], 'passed'); self.assertEqual(bad['status'], 'failed')

    def test_joint_relative_check_ignores_common_scene_placement(self):
        parent = self.held; child = parent @ transform((5, 3, 8), (.3, 0, 0))
        scene = transform((40, 90, -7), (2, -1, 5))
        row = assess_joint_relative(parent, child, scene @ parent @ self.b, scene @ child @ self.b,
                                    self.b, self.b, ['a', 'a', 'b', 'b'], self.precision, ['a', 'b'])
        self.assertEqual(row['status'], 'passed')

    def test_wrong_body_length_not_hidden_by_neutral_calibration(self):
        calibration = np.repeat(transform(offset=(1, 0, 0))[None], 2, axis=0)
        target = calibration.copy(); target[:, 0, 3] += .01
        mapping = calibrate_local(calibration, target, self.precision)
        source = np.stack([transform((0, 0, a), (1, 0, 0)) for a in (30, 90)])
        target = source.copy(); target[:, 0, 3] += .01
        row = assess_local(source, target, mapping, ['a', 'b'], self.precision, ['a', 'b'])
        self.assertEqual(row['status'], 'failed')

    def test_missing_pose_domain_is_not_a_pass(self):
        result = assess_local(self.held, self.held @ self.b, self.b, ['a'] * 4, self.precision, ['a', 'b'])
        self.assertEqual(result['status'], 'insufficient_coverage')

    def test_reflection_is_not_silently_repaired(self):
        t = transform(); t[0, 0] = -1
        with self.assertRaises(ValueError): validate_transforms(t, self.precision)

    def test_missing_rotation_cannot_be_promoted_to_frame(self):
        t = transform(); t[0, 0] = np.nan
        with self.assertRaises(ValueError): validate_transforms(t, self.precision)

    def test_measurement_bound_requires_independent_basis(self):
        with self.assertRaises(ValueError): Precision(.001, .001, 1e-9, 'measurement', '')

    def test_deforming_pair_refutes_even_oracle_static_recalibration(self):
        left = np.zeros((3, 3)); right = np.array([[.3, 0, 0], [.31, 0, 0], [.32, 0, 0]])
        row = pair_distance_witness(left, right, .31, 1e-6)
        self.assertAlmostEqual(row['any_constant_width_endpoint_error_lower_bound_max_m'], .005)
        self.assertIs(row['static_recalibration_sufficient'], False)

    def test_rigid_pair_is_not_claimed_as_full_A_pass(self):
        row = pair_distance_witness(np.zeros((3, 3)), np.tile([.3, 0, 0], (3, 1)), .3, 1e-6)
        self.assertEqual(row['status'], 'not_refuted')
        self.assertIsNone(row['static_recalibration_sufficient'])

    def test_unobserved_pair_is_not_zero_error(self):
        row = pair_distance_witness(np.full((3, 3), np.nan), np.zeros((3, 3)), .3, 1e-6)
        self.assertEqual(row['status'], 'unobservable')


class AlignmentEvidence(unittest.TestCase):
    def setUp(self):
        folder = ROOT / 'develop_logs/test_runs/20261125_osim_alignment/test_scratch'
        folder.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=folder)
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'asset.txt'; self.path.write_text('registered asset')
        self.ref = asset(self.path)

    def registration(self):
        return {'schema': 'osim-alignment-experiment-v1', 'actor_id': 'actor/a',
                'source_representation_id': 'source/v1', 'model_version': 'v1',
                'reference_origin': 'known_state', 'k_fit_used': False,
                'model': self.ref, 'source_definition': self.ref, 'precision_basis': self.ref,
                'calibration_recordings': ['c1', 'c2'], 'validation_recordings': ['v1', 'v2'],
                'required_pose_groups': ['neutral', 'rotated']}

    def test_registration_has_disjoint_recording_families(self):
        self.assertEqual(len(validate_registration(self.registration())), 64)
        reg = self.registration(); reg['validation_recordings'] = ['c1', 'v1']
        with self.assertRaises(ValueError): validate_registration(reg)

    def test_K_fit_cannot_be_the_A_oracle(self):
        reg = self.registration(); reg['reference_origin'] = 'K_fit'
        with self.assertRaises(ValueError): validate_registration(reg)
        reg = self.registration(); reg['k_fit_used'] = True
        with self.assertRaises(ValueError): validate_registration(reg)

    def test_asset_mutation_invalidates_registration(self):
        self.path.write_text('changed')
        with self.assertRaises(ValueError): verify_asset(self.ref)

    def test_wrong_actor_does_not_inherit_qualification(self):
        expected = {'actor': 'a', 'model': 'm'}
        actual = {'binding': {'actor': 'b', 'model': 'm'}, 'status': 'passed', 'independent_validation': True}
        row = qualification_gate({'A_r': expected}, {'A_r': actual})
        self.assertFalse(row['k2_0_allowed']); self.assertEqual(row['rows']['A_r'], 'identity_mismatch')

    def test_missing_mandatory_evidence_cannot_shrink_denominator(self):
        row = qualification_gate({'A_model': {}, 'A_gold': {}, 'A_r': {}},
                                 {'A_model': {'binding': {}, 'status': 'passed', 'independent_validation': True}})
        self.assertEqual(row['required_count'], 3); self.assertFalse(row['passed'])

    def test_empty_gate_cannot_pass_vacuously(self):
        with self.assertRaises(ValueError): qualification_gate({}, {})

    def test_output_receipts_cannot_be_overwritten(self):
        output = Path(self.tmp.name) / 'receipt.json'
        write_new(output, {'status': 'failed'})
        with self.assertRaises(FileExistsError): write_new(output, {'status': 'passed'})

    def test_moving_anchor_is_not_used_for_false_impossibility_proof(self):
        axes = ''.join('<TransformAxis><Constant><value>0</value></Constant></TransformAxis>' for _ in range(6))
        text = '<OpenSimDocument><Model><JointSet><objects><CustomJoint name="shoulder"><socket_parent_frame>parent</socket_parent_frame><frames><PhysicalOffsetFrame name="parent"><socket_parent>/bodyset/torso</socket_parent><translation>0 1 0</translation></PhysicalOffsetFrame></frames><SpatialTransform>' + axes + '</SpatialTransform></CustomJoint></objects></JointSet></Model></OpenSimDocument>'
        path = Path(self.tmp.name) / 'model.osim'; path.write_text(text)
        np.testing.assert_array_equal(fixed_parent_point(path, 'shoulder', 'torso'), [0, 1, 0])
        path.write_text(text.replace('<value>0</value>', '<value>0.1</value>'))
        with self.assertRaises(ValueError): fixed_parent_point(path, 'shoulder', 'torso')


if __name__ == '__main__': unittest.main()
