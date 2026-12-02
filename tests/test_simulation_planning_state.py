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

    def test_lower_upper_five_degree_allowance_preserves_raw_state_and_exact_model(self):
        for index in (0, 13, 28, 38, 55):
            for bound, sign in ((0.0, -1), (1.0, 1)):
                for degrees in (0.0001, 1.0, 4.999, 5.0):
                    with self.subTest(joint=JOINT_NAMES[index], bound=bound, degrees=degrees):
                        self.records.clear()
                        q = np.full(56, 0.5)
                        q[index] = bound + sign * np.deg2rad(degrees)
                        original = q.copy()
                        result = self.project(q)
                        self.assertEqual(result[index], bound)
                        np.testing.assert_array_equal(q, original)
                        self.assertFalse(np.shares_memory(result, q))
                        self.assertEqual(len(self.records), 1)
                        record = self.records[0]
                        self.assertTrue(record["projected"])
                        self.assertEqual(record["joint"], JOINT_NAMES[index])
                        self.assertEqual(record["raw_rad"], original[index])
                        self.assertEqual(record["signed_violation_rad"], original[index] - bound)
                        self.assertEqual(record["tolerance_rad"], np.deg2rad(5.0))
                        # Commands and hardware/model inputs retain exact source limits.
                        with self.assertRaisesRegex(ValueError, "source joint limits"):
                            self.robot.configuration(q)

    def test_larger_violation_remains_rejected(self):
        for index in (0, 13, 28, 38, 55):
            for bound, sign in ((0.0, -1), (1.0, 1)):
                for degrees in (5.001, 6.0):
                    with self.subTest(joint=JOINT_NAMES[index], bound=bound, degrees=degrees):
                        q = np.full(56, 0.5)
                        q[index] = bound + sign * np.deg2rad(degrees)
                        original = q.copy()
                        with self.assertRaisesRegex(ValueError, "source joint limits"):
                            self.project(q)
                        self.assertFalse(self.records[-1]["projected"])
                        np.testing.assert_array_equal(q, original)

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
