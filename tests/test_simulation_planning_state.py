"""The simulation planning copy must not weaken shared/hardware validation."""

import unittest

import numpy as np

from ada_grasp_ctrl.pipeline.simulation_planning_state import planning_state
from ada_grasp_ctrl.robot_environment.model import DualArmModel, JOINT_NAMES


class PlanningStateTests(unittest.TestCase):
    def setUp(self):
        self.robot = object.__new__(DualArmModel)
        self.robot.limits = np.tile([0.0, 1.0], (56, 1))
        self.records = []

    def project(self, q):
        return planning_state(self.robot, q, phase="retreat", caller="test", records=self.records)

    def test_in_bounds_and_exact_bounds_unchanged(self):
        q = np.linspace(0, 1, 56)
        result = self.project(q)
        np.testing.assert_array_equal(result, q)
        self.assertFalse(np.shares_memory(result, q))
        self.assertEqual(self.records, [])

    def test_lower_upper_and_threshold(self):
        q = np.full(56, 0.5)
        q[:4] = [-1.5665093246343844e-6, 1 + 1e-7, -1e-5, 1 + 1e-6]
        original = q.copy()
        np.testing.assert_array_equal(self.project(q)[:4], [0, 1, 0, 1])
        np.testing.assert_array_equal(q, original)
        self.assertEqual(len(self.records), 4)
        self.assertTrue(all(r["projected"] for r in self.records))
        self.assertEqual(self.records[0]["joint"], JOINT_NAMES[0])
        self.assertEqual(self.records[0]["signed_violation_rad"], original[0])
        self.assertEqual(self.records[0]["tolerance_rad"], 1e-5)
        self.assertEqual(self.records[1]["tolerance_rad"], 1e-6)
        # The same feedback still fails the shared exact hardware/model validator.
        with self.assertRaisesRegex(ValueError, "source joint limits"):
            self.robot.configuration(q)

    def test_larger_violation_remains_rejected(self):
        for value in (-np.nextafter(1e-5, np.inf), -0.101, 1.000002):
            q = np.zeros(56)
            q[0] = value
            with self.assertRaisesRegex(ValueError, "source joint limits"):
                self.project(q)
            self.assertFalse(self.records[-1]["projected"])

    def test_invalid_states(self):
        for value in (np.nan, np.inf, -np.inf):
            q = np.zeros(56)
            q[0] = value
            with self.assertRaisesRegex(ValueError, "finite canonical"):
                self.project(q)
        with self.assertRaises(ValueError):
            self.project(np.zeros(55))
        self.robot.joint_names = tuple(reversed(JOINT_NAMES))
        with self.assertRaisesRegex(ValueError, "joint order"):
            self.project(np.zeros(56))
