"""Offline boundary and regression tests. These never step the simulator."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from ada_grasp_ctrl.motion_planning.palm_approach import (
    ARM,
    V,
    ACC,
    JERK,
    CHANNELS,
    DT,
    EPS,
    Rejected,
    check,
    motion_peaks,
    timed,
    violation,
)
from ada_grasp_ctrl.motion_planning.placement_collision import PlanningScene
from ada_grasp_ctrl.pipeline.simulation_approach import stable


class PalmApproachTests(unittest.TestCase):
    def test_channels(self):
        for index, name in enumerate(CHANNELS):
            d = np.zeros(len(CHANNELS))
            d[index] = 0.001
            with self.subTest(channel=name):
                self.assertEqual(bool(violation(d, False)), index < 10)
                self.assertEqual(bool(violation(d, True)), 5 <= index < 10)
                d[index] = 0.002 + 2 * EPS
                self.assertEqual(bool(violation(d, True)), index not in (10, 11))

    def test_spline_limits(self):
        q = np.zeros((4, 56))
        q[:, ARM] = np.array([0, 1, 1.2, 2])[:, None] * [1, -1, 0.5, -0.2, 0.05, 1.5]
        q[-1, 34:] = 0.3
        y = timed(q)
        np.testing.assert_array_equal(y[[0, -1]], q[[0, -1]])
        self.assertEqual((len(y) - 1) % 5, 0)
        self.assertTrue((motion_peaks(y) <= [V, ACC, JERK]).all())
        self.assertTrue((np.diff(y[:, 34]) >= 0).all())
        self.assertLess(np.max(np.abs(np.diff(y[:, 28]))), V[0] * DT + EPS)

    def test_reject_corruption_and_jump(self):
        q = np.zeros((11, 56))
        g = SimpleNamespace(
            scene=SimpleNamespace(start=q[0].copy(), robot=SimpleNamespace(limits=np.tile([-2, 2], (56, 1)))),
            goal=q[-1].copy(),
        )
        for frame, joint, value in [
            (0, 28, 0.01),
            (1, 0, 0.01),
            (7, 34, 0.01),
            (1, 29, np.nan),
            (2, 28, 1),
            (10, 32, 0.1),
        ]:
            y = q.copy()
            y[frame, joint] = value
            with self.subTest(frame=frame), self.assertRaises(Rejected):
                check(g, y, 5, 5)

    def test_handoff_is_strict(self):
        p = np.zeros(28)
        v = p.copy()
        self.assertTrue(stable(p, v))
        for x, i, deg in [(p, 0, 0.5), (p, 6, 2), (v, 5, 2), (v, 27, 5)]:
            x[i] = np.deg2rad(deg)
            self.assertFalse(stable(p, v))
            x[i] = 0

    def test_separating_proof_is_simulation_only(self):
        scene = PlanningScene.__new__(PlanningScene)
        scene.simulation_planning = True
        scene.model = SimpleNamespace(geom_size=np.ones((2, 3)))
        vertices = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
        scene.support_geometry = {(0, 1): (0, 1, vertices)}
        d = SimpleNamespace(
            geom_xmat=np.array([np.eye(3)] * 2),
            geom_xpos=np.array([[0.0, 0.0, 1.00000053], [0.0, 0.0, 0.0]]),
            contact=[],
        )

        def distance():
            return scene.support_distance(d, (0, 1))

        with patch("ada_grasp_ctrl.motion_planning.placement_collision.mujoco.mj_geomDistance", return_value=-0.02):
            self.assertAlmostEqual(distance(), 0.00000053, places=12)
            scene.simulation_planning = False
            self.assertEqual(distance(), -0.02)
            scene.simulation_planning = True
            d.contact = [SimpleNamespace(geom=(1, 0))]
            self.assertEqual(distance(), -0.02)
            d.contact = []
            vertices[1, 2] = -0.006
            self.assertEqual(distance(), -0.02)
