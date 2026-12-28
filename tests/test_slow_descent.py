"""Check the independent physics-clock travel and confirmation budget."""

import unittest
import numpy as np
from ada_grasp_ctrl.pipeline.slow_descent import SlowDescent


class SlowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.s = SlowDescent(-np.arange(31)[:, None] * 0.0005, 5.0, 0.004)

    def test_pause_resume_and_zero_motion(self) -> None:
        s = self.s
        s.sample(4.996, False, False)
        s.sample(5, False, False)
        self.assertEqual(s.travel, 0)
        s.sample(5.004, True, False)
        self.assertAlmostEqual(s.reference(0.1)[0], -0.00002)
        for i in range(2, 6):
            s.sample(5 + i * 0.004, True, False)
        s.sample(5.024, False, False)
        self.assertEqual(s.interruptions, 1)
        self.assertAlmostEqual(s.reference()[0], -0.00002)
        self.assertAlmostEqual(s.reference(0.1)[0], -0.00052)
        s.sample(5.028, False, False)
        self.assertAlmostEqual(s.reference()[0], -0.00004)

    def test_limit_and_confirmation(self) -> None:
        for loaded in (True, False):
            s = SlowDescent(self.s.path, 5.0, 0.004)
            for i in range(1, 751):
                s.sample(5 + i * 0.004, i == 750 and loaded, False)
            self.assertAlmostEqual(s.reference(0.1)[0], -0.015)
            if loaded:
                for i in range(1, 8):
                    s.sample(8 + i * 0.004, True, i == 7)
                self.assertIsNone(s.failure)
            else:
                self.assertEqual(s.failure, "slow_descent_travel_exhausted")

    def test_bounded_intermittent_support(self) -> None:
        for i in range(1, 1001):
            self.s.sample(5 + i * 0.004, i % 2 == 0, False)
        self.assertEqual(self.s.failure, "slow_descent_timeout")

    def test_world_vertical_knots_and_first_endpoint(self) -> None:
        from types import SimpleNamespace

        def fk(q, side):
            target = np.eye(4)
            target[:3, 3] = q[28:31]
            return target

        def solve(q, side, pose):
            q = q.copy()
            q[28:31] = pose[:3, 3]
            return q, {"accepted": True}

        end = [0.2, 0.3, 0.1, 1.0, 2.0, 3.0] + [0.5] * 22
        row = {"right": end}
        stage = {
            "waypoints_rad": [{"right": [0] * 28}] * 49 + [row] * 6,
            "segment_durations_s": [0.1] * 55,
            "arms": {"right": {"positions_rad": end}},
        }
        s = SlowDescent.from_stage(SimpleNamespace(fk=fk, solve_arm_ik=solve), stage, "right", np.zeros(56), 0.004)
        self.assertAlmostEqual(s.start, 5)
        np.testing.assert_allclose(s.reference()[28:], end)
        np.testing.assert_allclose(np.diff(s.path[:, 30]), -0.0005)
        np.testing.assert_allclose(np.diff(np.delete(s.path, 30, axis=1), axis=0), 0)
