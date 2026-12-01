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
    """Six-dimensional collision fixture exercising the real edge policy and RRT."""

    def __init__(self, side, obstacle="none"):
        self.robot = object.__new__(DualArmModel)
        self.robot.limits = np.tile([-2.0, 2.0], (56, 1))
        self.sides, self.arm, self.queries = [side], side_slice(side, True), 0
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
