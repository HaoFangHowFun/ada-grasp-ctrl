"""Runtime return uses the existing planner and preserves actual command boundaries."""

from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np

from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure
from ada_grasp_ctrl.motion_planning.placement_collision import Observation
from ada_grasp_ctrl.pipeline.mpc_retreat import runtime_retreat
from ada_grasp_ctrl.pipeline.rrt_placement import settings
from ada_grasp_ctrl.robot_environment.model import DualArmModel, side_slice


class Scene:
    """Single/paired collision fixture exercising the real edge policy and RRT."""

    def __init__(self, side, obstacle="none"):
        self.robot = object.__new__(DualArmModel)
        self.robot.limits = np.tile([-2.0, 2.0], (56, 1))
        self.sides = [side] if isinstance(side, str) else list(side)
        self.arm = np.concatenate([np.arange(56)[side_slice(s, True)] for s in self.sides])
        self.queries = 0
        self.obstacle, self.mode = obstacle, "grasp"

    def configure(self, fixed, mode, pose, **kwargs):
        self.fixed = self.robot.configuration(fixed)
        self.mode, self.allowed_pairs = mode, kwargs.get("allowed_pairs", set())

    def full(self, arm):
        q = self.fixed.copy()
        q[self.arm] = arm
        return q

    def query(self, q):
        self.queries += 1
        x, y = q[self.arm][:2]
        blocked = (
            self.obstacle == "impossible"
            or (self.obstacle == "wall" and 0.4 < x < 0.6 and abs(y) < 0.3)
            or (self.obstacle == "barrier" and 0.4 < x < 0.6)
        )
        return Observation({}, {}, [dict(category="robot_table")] if blocked else [])


class RuntimeRetreatTests(unittest.TestCase):
    def test_nominal_searchable_thumbs_retain_measured_release_endpoint(self):
        from ada_grasp_ctrl.motion_planning.reduced_space import ReducedSpace

        for sides in (["right"], ["left", "right"]):
            scene = Scene(sides)
            scene.thumb_search = True
            command = np.zeros(56)
            mapping = ReducedSpace(scene.robot, sides, command)
            measured = command.copy()
            measured[mapping.thumb] = 0.12
            initial = command.copy()
            initial[scene.arm] = 0.3
            stage, report = runtime_retreat(scene, measured, command, initial, np.eye(4), settings({}), lambda: False)
            for key in ("planning_start_q56", "planning_goal_q56", "goal_q56"):
                np.testing.assert_array_equal(np.asarray(report[key])[mapping.thumb], measured[mapping.thumb])
            np.testing.assert_array_equal(stage["fixed_q56"], command)
            np.testing.assert_array_equal(np.asarray(report["goal_q56"])[scene.arm], initial[scene.arm])
            self.assertEqual(report["thumb_endpoint_source"], "measured_release_completed")

    def run_path(self, side="right", obstacle="none", canceled=lambda: False, packet=None, limits=None, timeout=3.0):
        measured = np.full(56, 0.1)
        block, arm = side_slice(side), side_slice(side, True)
        measured[block] = 0.0
        measured[block][6] = 0.01
        commanded = measured.copy()
        commanded[arm][0] = -0.01
        commanded[block][6:] = 0
        commanded[side_slice("left" if side == "right" else "right")] = 0.2
        initial = measured.copy()
        initial[arm][0] = 1
        initial[block][6:] = 0.2  # Goal fingers must remain the default release target.
        stage, report = runtime_retreat(
            Scene(side, obstacle),
            measured,
            commanded,
            initial,
            np.eye(4),
            settings({"simulation": {"rrt_connect": {"timeout_s": timeout}}}),
            canceled,
            packet=packet,
            limits=limits,
        )
        self.assertEqual(stage["arms"][side]["start_positions_rad"], commanded[block].tolist())
        np.testing.assert_array_equal(np.array(report["goal_q56"])[arm], initial[arm])
        path = np.array(report["execution_path_q56"])
        frozen = np.ones(56, dtype=bool)
        frozen[arm] = False
        np.testing.assert_array_equal(path[:, block][:, 6:], 0.0)
        for point in path:
            np.testing.assert_array_equal(point[frozen], commanded[frozen])
        np.testing.assert_array_equal(np.array(report["planning_start_q56"])[arm], measured[arm])
        self.assertEqual(report["attachment"], "static_nominal_placed_object")
        return stage, report

    def test_direct_both_sides_and_command_connection(self):
        for side in ("left", "right"):
            _, report = self.run_path(side)
            self.assertEqual(report["method"], "direct")

    def test_blocked_direct_uses_rrt(self):
        _, report = self.run_path(obstacle="wall")
        self.assertEqual(report["method"], "rrt_connect")
        self.assertGreater(report["iterations"], 0)

    def test_impossible_and_cancellation_do_not_return_a_stage(self):
        with self.assertRaises(CandidatePlanningFailure):
            self.run_path(obstacle="impossible")
        with self.assertRaises(InterruptedError):
            self.run_path(canceled=lambda: True)
        with self.assertRaisesRegex(CandidatePlanningFailure, "timeout"):
            self.run_path(obstacle="barrier", timeout=0.01)

    def test_paired_return_uses_checked_rrt_without_cartesian_lift(self):
        arms = np.r_[0:6, 28:34]
        fingers = np.r_[6:28, 34:56]
        measured = np.zeros(56)
        measured[fingers] = 0.01
        command = np.zeros(56)
        command[[0, 28]] = -0.01
        initial = np.full(56, 0.2)
        initial[arms] = 0.0
        initial[[0, 28]] = 1.0
        for obstacle, method in (("none", "direct"), ("wall", "rrt_connect")):
            with self.subTest(obstacle=obstacle):
                # This model has no FK/IK data: returning must use joint-space planning.
                scene = Scene(["left", "right"], obstacle)
                stage, report = runtime_retreat(
                    scene, measured, command, initial, np.eye(4), settings({}), lambda: False
                )
                self.assertEqual(report["method"], method)
                self.assertNotIn("retreat_lift", report)
                self.assertEqual(set(stage["arms"]), {"left", "right"})
                self.assertEqual(stage["completion"], "arrival")
                path = np.asarray(report["execution_path_q56"])
                np.testing.assert_array_equal(path[0], command)
                np.testing.assert_array_equal(path[-1, arms], initial[arms])
                np.testing.assert_array_equal(path[:, fingers], 0.0)
                for side in scene.sides:
                    self.assertEqual(stage["arms"][side]["start_positions_rad"], command[side_slice(side)].tolist())
        with self.assertRaises(CandidatePlanningFailure):
            runtime_retreat(
                Scene(["left", "right"], "impossible"),
                measured,
                command,
                initial,
                np.eye(4),
                settings({}),
                lambda: False,
            )

    def test_hardware_retiming_and_packet_immutable(self):
        from test_timed_trajectory import placement_packet
        from shared_executor_fixtures import limits

        for side in ("left", "right"):
            packet = placement_packet((side,))
            before = deepcopy(packet)
            stage, _ = self.run_path(side, packet=packet, limits=limits())
            self.assertEqual(packet, before)
            self.assertIn("segment_ticks", stage)
            self.assertEqual(stage["completion"], "arrival")

    def test_worker_response_cannot_cross_operation_or_episode(self):
        from ada_grasp_ctrl.ros_execution.mpc_adapter import HardwareMPC

        for token, operation in (("previous_episode:1", "plan_retreat"), ("current:1", "solve")):
            driver = HardwareMPC.__new__(HardwareMPC)
            driver.pending_request = ("current:1", "plan_retreat")
            driver.checking = True
            driver.worker = SimpleNamespace(poll=lambda **kw: dict(request_id=token, operation=operation))
            with self.assertRaisesRegex(ValueError, "ownership mismatch"):
                driver.reference(1.0, {}, [])

    def test_pending_planning_worker_is_closed_on_cancellation(self):
        from unittest.mock import Mock
        from ada_grasp_ctrl.ros_execution.mpc_adapter import HardwareMPC

        driver = HardwareMPC.__new__(HardwareMPC)
        driver.info = dict(status="completed")
        driver.worker = Mock(pending=1.0)
        driver.retreat_pending = driver.checking = True
        driver.close()
        driver.worker.close.assert_called_once_with()
