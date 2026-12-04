import tempfile
from pathlib import Path
import sys
import unittest

import opensim as osim


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "utils"), str(ROOT / "utils/motiogen")]

import biomech
from motiogen.kx.model_audit import (
    audit_model,
    compare_models,
    principal_axis_identifiability,
)


osim.Logger.setLevelString("error")


class ModelAuditTests(unittest.TestCase):
    def test_same_model_has_zero_parameter_difference(self):
        result = compare_models(biomech.MODEL, biomech.MODEL, reference_label="dynamics")
        comparison = result["comparison"]
        aggregate = comparison["aggregate"]
        self.assertEqual(result["reference"]["label"], "dynamics")
        self.assertTrue(
            all(value["order_equal"] for value in comparison["inventory_alignment"].values())
        )
        self.assertEqual(aggregate["total_mass_relative_error"], 0.0)
        self.assertEqual(aggregate["segment_mass_ratio_abs_median"], 0.0)
        self.assertEqual(aggregate["body_com_distance_m_p95"], 0.0)
        self.assertEqual(aggregate["inertia_principal_relative_p95"], 0.0)
        self.assertEqual(aggregate["joint_frame_translation_m_p95"], 0.0)
        self.assertEqual(aggregate["joint_frame_rotation_deg_p95"], 0.0)
        self.assertEqual(aggregate["marker_location_m_p95"], 0.0)
        self.assertEqual(aggregate["gravity_delta_m_s2"], 0.0)
        self.assertEqual(aggregate["neutral_com_delta_m"], 0.0)
        self.assertEqual(aggregate["fk_response_body_origin_m_p95"], 0.0)
        self.assertEqual(aggregate["fk_response_joint_center_m_p95"], 0.0)
        self.assertEqual(aggregate["fk_response_marker_m_p95"], 0.0)
        self.assertGreater(comparison["fk_response"]["counts"]["compared"], 0)
        self.assertGreater(comparison["fk_response"]["counts"]["skipped"], 0)
        self.assertEqual(comparison["coordinate_semantics_changed"], [])

    def test_synthetic_parameter_changes_are_detected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "changed.osim"
            model = osim.Model(str(biomech.MODEL))
            pelvis = model.updBodySet().get("pelvis")
            pelvis.setMass(pelvis.getMass() + 1.25)
            pelvis.setMassCenter(osim.Vec3(-0.06, 0.01, 0.02))
            pelvis.setInertia(osim.Inertia(0.12, 0.10, 0.08, 0.001, 0.002, 0.0015))
            joint = model.updJointSet().get("hip_r")
            parent = osim.PhysicalOffsetFrame.safeDownCast(joint.getParentFrame())
            translation = parent.get_translation()
            parent.set_translation(
                osim.Vec3(translation.get(0) + 0.01, translation.get(1), translation.get(2))
            )
            coordinate = model.updCoordinateSet().get("hip_flexion_r")
            coordinate.setRangeMax(coordinate.getRangeMax() + 0.1)
            marker = model.updMarkerSet().get("RACR")
            location = marker.get_location()
            marker.set_location(osim.Vec3(location.get(0) + 0.005, location.get(1), location.get(2)))
            model.setGravity(osim.Vec3(0.0, -9.7, 0.0))
            model.printToXML(str(path))

            result = compare_models(biomech.MODEL, path)
            comparison = result["comparison"]
            pelvis_diff = comparison["per_body"]["pelvis"]
            self.assertAlmostEqual(pelvis_diff["mass_delta_kg"], 1.25)
            self.assertGreater(pelvis_diff["mass_center_distance_m"], 0.0)
            self.assertGreater(pelvis_diff["inertia_frobenius_error_kg_m2"], 0.0)
            self.assertAlmostEqual(
                comparison["per_joint"]["hip_r"]["parent_frame"]["translation_error_m"],
                0.01,
            )
            self.assertIn("hip_flexion_r", comparison["coordinate_semantics_changed"])
            self.assertAlmostEqual(comparison["per_marker"]["RACR"]["location_distance_m"], 0.005)
            self.assertGreater(comparison["aggregate"]["gravity_delta_m_s2"], 0.1)
            self.assertGreater(comparison["aggregate"]["neutral_com_delta_m"], 0.0)

    def test_near_degenerate_principal_axes_are_unidentifiable(self):
        status = principal_axis_identifiability(
            [1.0, 1.0 + 1e-8, 2.0], relative_tolerance=1e-6
        )
        self.assertEqual(status["status"], "unidentifiable")
        result = audit_model(biomech.MODEL)
        self.assertEqual(
            result["per_body"]["talus_r"]["physical_validity"]["principal_axes"]["status"],
            "unidentifiable",
        )
        paired = compare_models(biomech.MODEL, biomech.MODEL)
        axes = paired["comparison"]["per_body"]["talus_r"]["principal_axes"]
        self.assertEqual(axes["status"], "unidentifiable")
        self.assertIsNone(axes["axis_angles_deg"])


if __name__ == "__main__":
    unittest.main()
