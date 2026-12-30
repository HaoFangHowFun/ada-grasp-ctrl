"""Offline boundary and regression tests. These never step the simulator."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from ada_grasp_ctrl.motion_planning.placement_collision import PlanningScene


class PalmApproachTests(unittest.TestCase):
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
