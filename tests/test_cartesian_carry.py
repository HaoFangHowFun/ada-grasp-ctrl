"""Continuous branch connection, timing and simulation-only posture contracts."""

from pathlib import Path
from unittest.mock import patch, Mock
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure
from ada_grasp_ctrl.pipeline.cartesian_carry import continuations, transport
from ada_grasp_ctrl.pipeline.bimanual_placement import interpolate_pose
from ada_grasp_ctrl.pipeline.placement_schedule import planned_stage
from ada_grasp_ctrl.pipeline.simulation_plan import reference
from ada_grasp_ctrl.pipeline.mpc_episode import runtime_stage
from ada_grasp_ctrl.robot_environment.model import DualArmModel, side_slice
from ada_grasp_ctrl.robot_environment.posture import posture, order_branches
from test_bimanual_placement import CartesianRobot
from test_phase2_pipeline import FakeSim


class PostureRobot(CartesianRobot):
    def fk(self, q, side, frame=None):
        if frame is None:
            return super().fk(q, side)
        result = np.eye(4)
        result[:3, 3] = {
            side + "_J2": [0, 0, 0],
            side + "_J3": [0.5, 0, q[side_slice(side).start + 5]],
            side + "_J5": [1, 0, 0],
        }[frame]
        return result


class CartesianTests(unittest.TestCase):
    def test_interpolation_continuation_frozen_joints_and_dense_timing(self):
        robot = PostureRobot()
        for side in ("left", "right"):
            start = np.zeros(56)
            pose = np.eye(4)
            pose[:3, 3] = [0.1, 0.02, 0.15]
            pose[:3, :3] = Rotation.from_euler("z", 0.4).as_matrix()
            np.testing.assert_allclose(interpolate_pose(np.eye(4), pose, 0.5)[:3, 3], pose[:3, 3] / 2)
            paths, report = continuations(robot, FakeSim(), side, start, pose, "lift", lambda: False)
            self.assertEqual(report["status"], "success")
            path = paths[0]
            self.assertGreater(len(path), 30)
            for index, q in enumerate(path):
                np.testing.assert_allclose(
                    robot.fk(q, side), interpolate_pose(np.eye(4), pose, index / (len(path) - 1)), atol=1e-12
                )
            stage = planned_stage(side, "lift", path, 0, continuous_motion=True)
            endpoints = planned_stage(side, "lift", [path[0], path[-1]], 0)
            self.assertAlmostEqual(stage["duration_s"], endpoints["duration_s"])
            plan = dict(initial_q56=start.tolist(), active_arms=[side])
            np.testing.assert_array_equal(reference(plan, stage, stage["duration_s"]), path[-1])
            held = np.ones(22) * 0.02
            adapted = runtime_stage(stage, side, np.r_[start[side_slice(side, True)], held], held)
            for actual, original in zip(adapted["waypoints_rad"], stage["waypoints_rad"]):
                np.testing.assert_array_equal(actual[side][:6], original[side][:6])
                np.testing.assert_array_equal(actual[side][6:], held)

    def test_wrong_branch_discontinuous_and_errors_are_not_accepted(self):
        robot, pose = PostureRobot(), np.eye(4)
        pose[0, 3] = 0.02
        wrong = np.zeros(56)
        wrong[5] = 1
        with self.assertRaises(CandidatePlanningFailure):
            continuations(robot, FakeSim(), "left", np.zeros(56), pose, "transport", lambda: False, endpoint=wrong)
        # Redundant analytical joint: both endpoints have exactly the same FK,
        # yet the forward solution is not the retained joint branch.
        original_fk = robot.fk

        def redundant_fk(q, side, frame=None):
            copy = q.copy()
            copy[5] = 0
            return original_fk(copy, side, frame)

        endpoint = np.zeros(56)
        endpoint[0], endpoint[5] = 0.02, 0.2
        with patch.object(robot, "fk", side_effect=redundant_fk):
            np.testing.assert_allclose(robot.fk(endpoint, "left"), pose)
            with self.assertRaises(CandidatePlanningFailure):
                continuations(
                    robot, FakeSim(), "left", np.zeros(56), pose, "transport", lambda: False, endpoint=endpoint
                )
        discontinuous = np.zeros(56)
        discontinuous[0] = 1
        with (
            patch.object(robot, "solve_arm_ik", return_value=(discontinuous, dict(accepted=True))),
            patch("ada_grasp_ctrl.pipeline.cartesian_carry.arm_path", side_effect=AssertionError("Place RRT")),
        ):
            with self.assertRaises(CandidatePlanningFailure):
                continuations(robot, FakeSim(), "left", np.zeros(56), pose, "place", lambda: False)
        with patch.object(robot, "solve_arm_ik", side_effect=RuntimeError("bug")):
            with self.assertRaisesRegex(RuntimeError, "bug"):
                continuations(robot, FakeSim(), "left", np.zeros(56), pose, "place", lambda: False)
        with self.assertRaises(InterruptedError):
            continuations(robot, FakeSim(), "left", np.zeros(56), pose, "place", lambda: True)

    def test_transport_direct_avoids_rrt_and_failure_is_typed(self):
        robot, pose = PostureRobot(), np.eye(4)
        pose[0, 3] = 0.02
        start = np.zeros(56)
        goal, _ = robot.solve_arm_ik(start, "left", pose)
        with patch("ada_grasp_ctrl.pipeline.cartesian_carry.PlanningScene", side_effect=AssertionError("RRT")):
            path, _ = transport(robot, FakeSim(), None, "left", start, goal, pose, start, np.eye(4), {}, lambda: False)
            np.testing.assert_array_equal(path[-1], goal)

    def test_posture_is_soft_and_candidate_effort_order_is_unchanged(self):
        robot = PostureRobot()
        rows = []
        for name, effort, height, seed in (("a", 1, -0.2, 0), ("a", 1, 0.2, 1), ("b", 2, 0.3, 0)):
            q = np.zeros(56)
            q[5] = height
            rows.append(
                dict(
                    candidate_id=name,
                    effort=effort,
                    seed_index=seed,
                    selected_side="left",
                    stages=dict(grasp=dict(q56=q.tolist())),
                )
            )
        ordered = order_branches(robot, rows, np.zeros(56))
        self.assertEqual([(r["candidate_id"], r["seed_index"]) for r in ordered], [("a", 1), ("a", 0), ("b", 0)])
        self.assertEqual(len(ordered), 3)

    def test_transport_fallback_checks_attachment_and_propagates_failed_search(self):
        robot, start = PostureRobot(), np.zeros(56)
        goal = start.copy()
        goal[0] = 0.02
        scene = Mock()
        scene.query.return_value = SimpleNamespace(hand={})
        module = "ada_grasp_ctrl.pipeline.cartesian_carry."
        with (
            patch(module + "continuations", side_effect=CandidatePlanningFailure("transport", "wrong branch")),
            patch(module + "PlanningScene", return_value=scene),
            patch(
                module + "arm_path", return_value=([start, goal], dict(status="success", method="rrt_connect"))
            ) as search,
        ):
            path, record = transport(
                robot,
                FakeSim(),
                object(),
                "left",
                start,
                goal,
                robot.fk(goal, "left"),
                start,
                np.eye(4),
                dict(resolution=0.02),
                lambda: False,
            )
            self.assertEqual(record["method"], "rrt_connect")
            self.assertEqual(scene.configure.call_args.args[1], "carry")
            np.testing.assert_array_equal(scene.configure.call_args.kwargs["attachment"], np.eye(4))
            self.assertFalse(search.call_args.kwargs.get("allow_fallback", False))
            np.testing.assert_array_equal(path[-1], goal)
            search.return_value = [], dict(status="timeout")
            with self.assertRaises(CandidatePlanningFailure):
                transport(
                    robot,
                    FakeSim(),
                    object(),
                    "left",
                    start,
                    goal,
                    robot.fk(goal, "left"),
                    start,
                    np.eye(4),
                    dict(resolution=0.02),
                    lambda: False,
                )

    def test_place_failure_never_searches_and_alternative_seed_lanes_survive(self):
        robot = PostureRobot()
        original = robot.solve_arm_ik

        def alternative(q, side, pose):
            solved, diagnostic = original(q, side, pose)
            solved[5] = 0.1 if q[0] > 0.1 else -0.1
            return solved, diagnostic

        pose = np.eye(4)
        pose[0, 3] = 0.004
        with patch.object(robot, "solve_arm_ik", side_effect=alternative):
            paths, _ = continuations(robot, FakeSim(), "left", np.zeros(56), pose, "place", lambda: False)
            self.assertEqual(len(paths), 2)
        with (
            patch.object(robot, "solve_arm_ik", return_value=(np.ones(56), dict(accepted=True))),
            patch("ada_grasp_ctrl.pipeline.cartesian_carry.arm_path", side_effect=AssertionError("Place RRT")),
        ):
            with self.assertRaisesRegex(ValueError, "changed held"):
                continuations(robot, FakeSim(), "left", np.zeros(56), pose, "place", lambda: False)

    def test_real_joint_centers_match_mujoco_both_mounts(self):
        import mujoco

        root = Path("output/dual_arm/phase1_20261111/commit_snapshot")
        if not root.exists():
            self.skipTest("Exported model unavailable")
        robot = DualArmModel(root)
        q = robot.home_configuration()
        data = mujoco.MjData(robot.mj_model)
        mujoco.mj_forward(robot.mj_model, data)
        for side in ("left", "right"):
            for i in (2, 3, 5):
                joint = side + "_J" + str(i)
                np.testing.assert_allclose(
                    robot.fk(q, side, joint)[:3, 3], data.xanchor[robot.mj_model.joint(joint).id], atol=1e-10
                )
            self.assertGreater(posture(robot, q, side)["elbow_height_m"], 0)
