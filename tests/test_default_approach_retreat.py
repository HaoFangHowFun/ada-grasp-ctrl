"""Offline bounded default-hand retreat and full Pregrasp connector contracts."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure
from ada_grasp_ctrl.pipeline.nominal_placement import default_approach_path
from ada_grasp_ctrl.pipeline.rrt_placement import settings
from ada_grasp_ctrl.robot_environment.model import side_slice
from test_nominal_hardware_placement import NominalScene


class DefaultApproachRetreatTests(unittest.TestCase):
    def setup_scene(self, sides=("right",)):
        scene = NominalScene(list(sides))
        start, pregrasp = np.zeros(56), np.zeros(56)
        for side in sides:
            pregrasp[side_slice(side)][0] = -0.2 if side == "left" else 0.2
            pregrasp[side_slice(side)][3] = 0.1
            pregrasp[side_slice(side)][6:] = 0.1
        scene.pregrasp_approach = True
        return scene, start, pregrasp

    def run_prefix(self, scene, start, pregrasp, search=None, canceled=lambda: False):
        search = search or Mock(side_effect=lambda goal, _: [scene.fixed.copy(), goal.copy()])
        return default_approach_path(scene, start, pregrasp, np.eye(4), settings({}), canceled, search)

    def test_zero_offset_uses_selected_arm_without_new_ik(self):
        scene, start, pregrasp = self.setup_scene()
        with patch.object(scene.robot, "solve_arm_ik", side_effect=AssertionError("Unnecessary IK")):
            goal, path, report = self.run_prefix(scene, start, pregrasp)
        self.assertEqual(report["selected_offset_mm"], 0)
        np.testing.assert_array_equal(goal[scene.arm], pregrasp[scene.arm])
        np.testing.assert_array_equal(goal[34:], 0)
        np.testing.assert_array_equal(path[0], start)
        np.testing.assert_array_equal(path[-1], goal)

    def test_midpoint_collision_retries_paired_radial_offsets_and_preserves_orientation(self):
        scene, start, pregrasp = self.setup_scene(("left", "right"))
        original = pregrasp.copy()
        queried = []

        def query(q):
            queried.append(q.copy())
            # All default and Pregrasp endpoints are valid; only connector interiors collide.
            bad = any(
                0.04 <= q[side_slice(side)][6] <= 0.06 and abs(q[side_slice(side)][0]) < 0.211 for side in scene.sides
            )
            return SimpleNamespace(forbidden=["inter-hand collision"] if bad else [], hand={})

        with patch.object(scene, "query", side_effect=query):
            goal, _, report = self.run_prefix(scene, start, pregrasp)
        self.assertEqual([a["offset_mm"] for a in report["attempts"]], [0, 10, 20, 30])
        self.assertEqual(report["selected_offset_mm"], 30)
        self.assertTrue(queried)
        for side, sign in (("left", -1), ("right", 1)):
            pose = scene.robot.fk(goal, side)
            np.testing.assert_allclose(pose[:3, 3], [sign * 0.23, 0, 0])
            np.testing.assert_array_equal(pose[:3, :3], scene.robot.fk(pregrasp, side)[:3, :3])
            np.testing.assert_array_equal(goal[side_slice(side)][6:], 0)
        np.testing.assert_array_equal(pregrasp, original)

    def test_cap_is_inclusive_and_never_tries_sixty_mm(self):
        for required_mm, succeeds in ((50, True), (60, False)):
            scene, start, pregrasp = self.setup_scene()
            search = Mock(side_effect=lambda goal, _: [scene.fixed.copy(), goal.copy()])

            def query(q):
                bad = q[34] == 0 and q[28] < 0.2 + required_mm / 1000 - 1e-12
                return SimpleNamespace(forbidden=["default collision"] if bad else [], hand={})

            with patch.object(scene, "query", side_effect=query):
                if succeeds:
                    _, _, report = self.run_prefix(scene, start, pregrasp, search)
                    self.assertEqual(report["selected_offset_mm"], 50)
                else:
                    with self.assertRaises(CandidatePlanningFailure) as caught:
                        self.run_prefix(scene, start, pregrasp, search)
                    report = caught.exception.reason
                    self.assertEqual(report["reason"], "default_retreat_exhausted")
            self.assertEqual([a["offset_mm"] for a in report["attempts"]], [0, 10, 20, 30, 40, 50])
            self.assertEqual(search.call_count, int(succeeds))

    def test_failed_approach_search_tries_next_offset(self):
        scene, start, pregrasp = self.setup_scene()
        search = Mock(side_effect=[CandidatePlanningFailure("approach", "invalid_goal"), [start.copy()]])
        _, _, report = self.run_prefix(scene, start, pregrasp, search)
        self.assertEqual(report["selected_offset_mm"], 10)
        self.assertEqual(report["attempts"][0]["reason"], "invalid_goal")

    def test_ik_rejection_is_bounded_and_errors_and_cancellation_propagate(self):
        scene, start, pregrasp = self.setup_scene()
        search = Mock(side_effect=CandidatePlanningFailure("approach", "blocked"))
        with patch.object(scene.robot, "solve_arm_ik", side_effect=lambda q, *_: (q, dict(accepted=False))):
            with self.assertRaises(CandidatePlanningFailure) as caught:
                self.run_prefix(scene, start, pregrasp, search)
        self.assertEqual(len(caught.exception.reason["attempts"]), 6)
        self.assertEqual(search.call_count, 1)
        for error in (RuntimeError("solver bug"), ValueError("invalid solver output"), InterruptedError("cancel")):
            with patch.object(scene.robot, "solve_arm_ik", side_effect=error):
                with self.assertRaisesRegex(type(error), str(error)):
                    self.run_prefix(scene, start, pregrasp, search)
        with self.assertRaises(InterruptedError):
            self.run_prefix(scene, start, pregrasp, canceled=lambda: True)


if __name__ == "__main__":
    unittest.main()
