"""Approach continuity, full-scene edges, bounded fallback and preshape timing."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ada_grasp_ctrl.motion_planning.placement_collision import Observation
from ada_grasp_ctrl.pipeline.cartesian_approach import approach_path
from ada_grasp_ctrl.pipeline.placement_schedule import planned_stage
from ada_grasp_ctrl.pipeline.rrt_placement import settings
from test_cartesian_carry import PostureRobot
from test_phase2_pipeline import FakeSim


def scene_fixture(robot=None, blocked=lambda q: False):
    scene = SimpleNamespace(
        robot=robot or PostureRobot(), sides=["left"], fixed=np.zeros(56), queries=0, mode="approach", arm=slice(0, 6)
    )

    def query(q):
        scene.queries += 1
        return Observation({}, {}, [dict(category="robot_object")] if blocked(q) else [])

    scene.query = query
    return scene


class CartesianApproachTests(unittest.TestCase):
    def test_sequential_seed_exact_endpoint_and_short_path(self):
        scene = scene_fixture()
        goal = scene.fixed.copy()
        goal[:3] = [0.04, 0.02, 0.03]
        original = scene.robot.solve_arm_ik
        seeds = []

        def solve(q, side, pose):
            seeds.append((q.copy(), pose.copy()))
            return original(q, side, pose)

        with (
            patch.object(scene.robot, "solve_arm_ik", side_effect=solve),
            patch("ada_grasp_ctrl.pipeline.cartesian_approach.arm_path", side_effect=AssertionError("unneeded RRT")),
        ):
            path, report = approach_path(scene, FakeSim(), goal, settings({}), lambda: False)
        self.assertEqual(report["method"], "cartesian")
        np.testing.assert_array_equal(path[-1], goal)
        self.assertAlmostEqual(report["geometry_metrics"]["path_ratio"], 1.0)
        for index, q in enumerate(path):
            np.testing.assert_allclose(q[:3], goal[:3] * index / (len(path) - 1))
            np.testing.assert_array_equal(q[6:], 0)
        for index in range(2, len(path)):
            expected = scene.robot.fk(path[index], "left")
            seed = next(q for q, pose in seeds if np.allclose(pose, expected))
            np.testing.assert_allclose(seed, path[index - 1])

    def test_edge_collision_between_cartesian_samples_reaches_checked_fallback(self):
        class ScaledRobot(PostureRobot):
            def fk(self, q, side, frame=None):
                copy = q.copy()
                copy[0] /= 40
                return super().fk(copy, side, frame)

            def solve_arm_ik(self, q, side, pose):
                result, diagnostic = super().solve_arm_ik(q, side, pose)
                result[0] *= 40
                return result, diagnostic

        samples = []
        scene = scene_fixture(ScaledRobot(), lambda q: 0.08 < q[0] < 0.12)
        query = scene.query

        def record(q):
            samples.append(q.copy())
            return query(q)

        scene.query = record
        goal = np.zeros(56)
        goal[0] = 0.4
        with patch(
            "ada_grasp_ctrl.pipeline.cartesian_approach.arm_path", return_value=([], dict(status="blocked"))
        ) as rrt:
            path, report = approach_path(scene, FakeSim(), goal, settings({}), lambda: False)
        self.assertFalse(path)
        self.assertEqual(report["status"], "blocked")
        self.assertTrue(any(0.08 < q[0] < 0.12 for q in samples))
        self.assertEqual(rrt.call_count, 1)
        self.assertFalse(rrt.call_args.kwargs.get("allow_fallback", False))
        self.assertIn("cartesian_failure", report)

    def test_forward_endpoint_is_adopted_without_snapping_to_old_branch(self):
        class RedundantRobot(PostureRobot):
            def fk(self, q, side, frame=None):
                copy = q.copy()
                copy[5] = 0
                return super().fk(copy, side, frame)

        scene = scene_fixture(RedundantRobot())
        goal = np.zeros(56)
        goal[0], goal[5] = 0.02, 0.2
        with patch(
            "ada_grasp_ctrl.pipeline.cartesian_approach.arm_path", return_value=([], dict(status="blocked"))
        ) as rrt:
            path, report = approach_path(scene, FakeSim(), goal, settings({}), lambda: False)
        self.assertEqual(report["status"], "success")
        self.assertEqual(report["method"], "cartesian")
        rrt.assert_not_called()
        np.testing.assert_allclose(scene.robot.fk(path[-1], "left"), scene.robot.fk(goal, "left"))
        self.assertEqual(path[-1][5], 0)
        self.assertEqual(goal[5], 0.2)
        self.assertTrue(all(q[5] == 0 for q in path))

    def test_soft_posture_cannot_reject_a_continuous_elbow_down_path(self):
        scene = scene_fixture()
        scene.fixed[5] = -0.2
        goal = scene.fixed.copy()
        goal[0] = 0.02
        path, report = approach_path(scene, FakeSim(), goal, settings({}), lambda: False)
        self.assertEqual(report["status"], "success")
        self.assertTrue(all(scene.robot.fk(q, "left", "left_J3")[2, 3] < 0 for q in path))

    def test_cancel_and_solver_errors_do_not_retry(self):
        scene = scene_fixture()
        goal = scene.fixed.copy()
        goal[0] = 0.1
        with patch("ada_grasp_ctrl.pipeline.cartesian_approach.arm_path", side_effect=AssertionError("retry")):
            with self.assertRaises(InterruptedError):
                approach_path(scene, FakeSim(), goal, settings({}), lambda: True)
            with patch.object(scene.robot, "solve_arm_ik", side_effect=RuntimeError("solver bug")):
                with self.assertRaisesRegex(RuntimeError, "solver bug"):
                    approach_path(scene, FakeSim(), goal, settings({}), lambda: False)

    def test_dense_arm_timing_preserves_original_preshape_interval(self):
        start = np.zeros(56)
        preshape = start.copy()
        preshape[6:28] = 0.2
        goal = preshape.copy()
        goal[0] = 0.2
        path = list(np.linspace(preshape, goal, 41))
        hand = planned_stage("left", "above_object", [start, preshape], 0)
        arm = planned_stage("left", "above_object", path, 0, continuous_motion=True)
        joined = planned_stage(
            "left", "above_object", [start, *path], 0, continuous_motion=True, continuous_motion_start=1
        )
        self.assertEqual(joined["segment_durations_s"][0], hand["duration_s"])
        self.assertAlmostEqual(joined["duration_s"], hand["duration_s"] + arm["duration_s"])


if __name__ == "__main__":
    unittest.main()
