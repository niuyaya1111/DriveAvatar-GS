"""Regression checks for walking through parked cars and alpha-hole leakage."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from occlusion import plan_placement, overlaps, vehicle_depth_layer, front_coverage


class OcclusionRegression(unittest.TestCase):
    def setUp(self):
        self.intrinsic = np.array([[100., 0, 50], [0, 100., 50], [0, 0, 1]])
        self.ground = np.array([0., 0, 1.6])
        self.offsets = np.array([[0., 0, 0], [-1., 0, -.15], [-2., 0, -.3]])
        self.bounds = np.tile([[-.25, -.2], [.25, .2]], (3, 1, 1))
        self.cars = [dict(center=[0., 6.], size=[2., 3.5], angle=0.)]

    def test_blocked_path_is_repositioned_for_all_frames(self):
        path, report = plan_placement(6., 50, self.intrinsic, self.ground,
                                     self.offsets, self.bounds, self.cars)
        self.assertGreater(report["requested_collision_frames"], 0)
        self.assertGreater(report["effective_depth"], 6.)
        self.assertFalse(overlaps(path, self.bounds, self.cars, .05).any())
        np.testing.assert_allclose(path - path[0], self.offsets, atol=1e-6)

    def test_strict_mode_rejects_a_late_collision(self):
        # The first frame is clear but walking toward the car is blocked later.
        offsets = np.array([[0., 0, 0], [0., 0, -1.], [0., 0, -3.]])
        with self.assertRaisesRegex(ValueError, "intersects"):
            plan_placement(9., 50, self.intrinsic, self.ground, offsets,
                           self.bounds, self.cars, strict=True)

    def test_clear_path_remains_unchanged(self):
        _, report = plan_placement(10., 50, self.intrinsic, self.ground,
                                  self.offsets, self.bounds, self.cars)
        self.assertEqual(report["depth_shift"], 0.)
        self.assertEqual(report["requested_collision_frames"], 0)

    def test_low_alpha_vehicle_cannot_reveal_human_behind_it(self):
        cars = np.ones((7, 7), np.uint8)
        stereo = np.full((7, 7), 6., np.float32)
        depth = np.full((7, 7), 12., np.float32)  # GS expected depth behind glass.
        alpha = np.full((7, 7), .2, np.float32)
        fixed, known, _ = vehicle_depth_layer(cars, stereo, depth, alpha)
        behind = front_coverage(np.full((7, 7), 8.), fixed, known)
        ahead = front_coverage(np.full((7, 7), 5.), fixed, known)
        self.assertTrue(known.all())
        self.assertEqual(float(behind.max()), 0.)
        self.assertEqual(float(ahead.min()), 1.)

    def test_stereo_fills_invalid_gs_depth_inside_vehicle(self):
        fixed, _, _ = vehicle_depth_layer(np.ones((7, 7), np.uint8),
            np.full((7, 7), 6., np.float32), np.zeros((7, 7), np.float32),
            np.zeros((7, 7), np.float32))
        np.testing.assert_allclose(fixed, 6.)

    def test_unknown_background_stays_visible(self):
        coverage = front_coverage(np.ones((2, 2)), np.zeros((2, 2)),
                                  np.zeros((2, 2), bool))
        np.testing.assert_array_equal(coverage, np.ones((2, 2)))


if __name__ == "__main__":
    unittest.main()
