"""Offline fixed-force trial accounting and physics clock regression tests."""

import unittest

import numpy as np

from script.mug_fixed_metrics import lift_time, nearest
from script.mug_fixed_report import aggregate, spans
from script.mug_fixed_sweep import PRIMARY, RESERVE


class MugSweepTests(unittest.TestCase):
    def test_clock_and_truncated_lift(self) -> None:
        samples = dict(phase=np.array(["squeeze"] + ["lift"] * 155), time_s=5.32 + np.arange(156) * 0.004)
        ids, times = lift_time(samples)
        self.assertEqual(ids[nearest(times, 0.620)], 155)
        self.assertEqual(ids[nearest(times, 0.548)], 137)
        self.assertIsNone(nearest(times[:-1], 0.620))
        self.assertIsNone(nearest(np.array([]), 0.548))

    def test_intervals_do_not_bridge_gaps(self) -> None:
        self.assertEqual(spans([30, 20, 21, 23, 19]), [(19, 21), (23, 23), (30, 30)])
        self.assertEqual(spans([]), [])

    @staticmethod
    def rows() -> list[dict]:
        return [
            dict(
                mass_g=600,
                target_n=25,
                pose=pose,
                clean=i not in (4, 8),
                raw=pose,
                outcome="missing_grasp" if i in (4, 8) else "clean",
                squeeze_end_n=25,
                lift_peak_n=None if i in (4, 8) else 23,
                lift_p95_n=20,
                hold_mean_n=18,
            )
            for i, pose in enumerate(PRIMARY + RESERVE)
        ]

    def test_distinct_denominators_and_missing_data(self) -> None:
        rows = self.rows()
        five, nine = aggregate(rows)
        self.assertTrue(five["passed"] and nine["passed"])
        self.assertEqual((five["success"], nine["success"]), (4, 7))
        self.assertEqual(nine["all_lift_peak_n_count"], 7)
        self.assertEqual(nine["all_lift_peak_n_median"], 23)
        self.assertEqual(nine["fail_missing_grasp"], 2)
        self.assertFalse(aggregate(rows[:-1])[1]["passed"])
        self.assertFalse(aggregate(rows[:4])[0]["passed"])
        with self.assertRaises(ValueError):
            aggregate(rows + [rows[0]])

    def test_failed_group_has_no_successful_mean(self) -> None:
        rows = self.rows()
        for row in rows:
            row.update(clean=False, outcome="grasp_lost", hold_mean_n=0)
        self.assertIsNone(aggregate(rows)[0]["clean_hold_mean_n_median"])
        self.assertEqual(aggregate(rows)[0]["all_hold_mean_n_median"], 0)
