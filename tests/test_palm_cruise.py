"""Confirm that interval overlap and per-path speed thresholds remain distinct."""

import unittest
import numpy as np
from script.palm_approach.cruise_metrics import speeds, statistics


class CruiseTests(unittest.TestCase):
    def test_unfiltered_three_dimensional_distance(self) -> None:
        xyz = np.array([[0, 0, 0], [0.003, 0.004, 0], [0.003, 0.004, 0.001]])
        np.testing.assert_allclose(speeds(xyz, np.array([30, 30.004, 30.006])), [0, 1250, 500])

    def test_partial_frame_does_not_disappear(self) -> None:
        values = statistics(np.array([0, 80, 100, 110]), np.arange(4) * 0.004, 0.003, 0.010, 100.0)
        self.assertAlmostEqual(values["mean"], 100)
        self.assertAlmostEqual(values["fixed"], 6 / 7)
        self.assertAlmostEqual(values["over"], 0.001)
        self.assertEqual(values["over_frames"], 1)

    def test_fixed_target_does_not_follow_actual_mean(self) -> None:
        values = statistics(np.array([0.0, 120, 120, 120]), np.arange(4) * 0.004, 0, 0.012, 100.0)
        self.assertEqual(values["own"], 1)
        self.assertEqual(values["fixed"], 0)
        self.assertAlmostEqual(values["over"], 0.012)

    def test_inclusive_band_and_zero_overlap(self) -> None:
        values = statistics(np.array([0.0, 50, 90, 110, 140]), np.arange(5) * 0.004, 0.004, 0.012, 100.0)
        self.assertEqual(values["fixed"], 1)
        self.assertEqual(values["over_frames"], 0)
        self.assertAlmostEqual(values["cv"], 0.1)
