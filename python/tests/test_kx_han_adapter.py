import unittest

import numpy as np

from motiogen.kx.han_adapter import (
    BODY, HEAD_MARKERS, JOINTS, THORAX_MARKERS, build_hybrid,
)


class HanAdapterTests(unittest.TestCase):
    def fixture(self):
        frames = 6
        joint_names = sorted(set(JOINTS.values()) | {"back", "acromial_l", "acromial_r"})
        base = {
            "ground_pelvis": [0, 1, 0], "hip_l": [-.1, 1, 0], "hip_r": [.1, 1, 0],
            "walker_knee_l": [-.1, .55, 0], "walker_knee_r": [.1, .55, 0],
            "ankle_l": [-.1, .1, 0], "ankle_r": [.1, .1, 0],
            "mtp_l": [-.1, .05, -.2], "mtp_r": [.1, .05, -.2],
            "back": [0, 1.15, 0], "acromial_l": [-.25, 1.5, 0], "acromial_r": [.25, 1.5, 0],
            "elbow_l": [-.55, 1.25, 0], "elbow_r": [.55, 1.25, 0],
            "radius_hand_l": [-.75, 1.05, 0], "radius_hand_r": [.75, 1.05, 0],
        }
        centers = np.stack([
            np.asarray([base[name] for name in joint_names], dtype=float) + [0, 0, .01 * time]
            for time in range(frames)
        ])
        body_names = sorted(set(BODY.values()))
        rotations = np.broadcast_to(np.eye(3), (frames, len(body_names), 3, 3)).copy()
        marker_names = list(HEAD_MARKERS + THORAX_MARKERS)
        marker_base = {
            "head_l_ant": [-.08, 1.72, -.08], "head_r_ant": [.08, 1.72, -.08],
            "head_l_post": [-.08, 1.72, .08], "head_r_post": [.08, 1.72, .08],
            "trunk_c7": [-.05, 1.55, .08], "trunk_t12": [-.05, 1.2, .08],
            "trunk_manu": [.05, 1.55, -.08], "trunk_xyph": [.05, 1.2, -.08],
            "trunk_t8": [0, 1.35, .05],
        }
        markers = np.stack([
            np.asarray([marker_base[name] for name in marker_names]) + [0, 0, .01 * time]
            for time in range(frames)
        ])
        markers[-1, marker_names.index("head_l_post")] = np.nan
        return centers, joint_names, rotations, body_names, markers, marker_names

    def test_complete_scaffold_and_template_recovery(self):
        hybrid = build_hybrid(*self.fixture())
        self.assertEqual(hybrid["positions"].shape, (6, 22, 3))
        self.assertTrue(np.isfinite(hybrid["positions"]).all())
        self.assertTrue(np.isfinite(hybrid["rotations"]).all())
        self.assertEqual(hybrid["labels"]["Head"], "marker_observed")
        self.assertEqual(hybrid["labels"]["Spine3"], "derived_scaffold")
        self.assertEqual(hybrid["labels"]["LeftLeg"], "native")
        self.assertEqual(hybrid["parents"], [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])

    def test_missing_required_marker_is_rejected(self):
        values = list(self.fixture())
        marker_names = values[-1]
        keep = [index for index, name in enumerate(marker_names) if name != "trunk_t8"]
        values[-2] = values[-2][:, keep]
        values[-1] = [marker_names[index] for index in keep]
        with self.assertRaisesRegex(ValueError, "missing Han inputs"):
            build_hybrid(*values)


if __name__ == "__main__":
    unittest.main()
