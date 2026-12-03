"""Forward-history and nominal hierarchy regression contracts."""

import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ada_grasp_ctrl.motion_planning.placement_collision import NUMERICAL_EPS, Observation
from ada_grasp_ctrl.motion_planning.separation import ContactHistory, ForwardSeparation
from ada_grasp_ctrl.pipeline.nominal_search import hierarchical_path
from ada_grasp_ctrl.pipeline.rrt_placement import settings
from test_nominal_hardware_placement import NominalScene


def scene_fixture():
    scene = NominalScene(["right"])
    fk = scene.robot.fk
    scene.robot.fk = lambda q, side, frame=None: fk(q, side) if frame is None else np.eye(4)
    return scene


class SeparationTests(unittest.TestCase):
    def test_depth_tolerance_cannot_accumulate_and_recontact_latches(self):
        first = Observation({}, {(1, 2): -0.01, (3, 4): -0.02}, [])
        state = ContactHistory.initial(first)
        state, bad = state.advance(Observation({}, {(1, 2): -0.01 - NUMERICAL_EPS * 0.6}, []))
        self.assertFalse(bad)
        _, bad = state.advance(Observation({}, {(1, 2): -0.01 - NUMERICAL_EPS * 1.2}, []))
        self.assertEqual(bad[0]["reason"], "increasing_penetration")
        _, bad = state.advance(first)
        self.assertEqual(bad[0]["pair"], (3, 4))
        self.assertEqual(bad[0]["reason"], "new_contact_or_recontact")

    def test_multiple_edges_and_asynchronous_hands_beyond_old_radius(self):
        scene = SimpleNamespace(edge_forbidden=lambda o, p: o.forbidden)

        def query(q):
            return Observation(
                {},
                {pair: q[0] - threshold for pair, threshold in (((1, 2), 0.4), ((3, 4), 0.8)) if q[0] <= threshold},
                [],
            )

        scene.query = query
        policy = ForwardSeparation(scene, 0.01, time.monotonic() + 2, lambda: False)
        points = [np.array([v]) for v in (0, 0.2, 0.4, 0.6, 0.9)]
        self.assertTrue(policy.path(points))
        self.assertFalse(policy.path(points + [np.array([0.3])]))

    def test_shortcut_rechecks_prefix_history(self):
        scene = SimpleNamespace(
            edge_forbidden=lambda o, p: o.forbidden,
            query=lambda q: Observation({}, {(1, 2): -0.1} if q[0] < 0.5 else {}, []),
        )
        policy = ForwardSeparation(scene, 0.02, time.monotonic() + 2, lambda: False)
        self.assertTrue(policy.path([np.array([0.0]), np.array([1.0])]))
        self.assertFalse(policy.path([np.array([0.0]), np.array([1.0]), np.array([0.2]), np.array([1.0])]))


class HierarchyTests(unittest.TestCase):
    def test_direct_skips_search_and_keeps_passive_and_fingers(self):
        scene = scene_fixture()
        start, goal = np.zeros(56), np.zeros(56)
        goal[28] = 1
        scene.configure(start, "retreat", np.eye(4))
        scene.edge_forbidden = lambda o, previous: o.forbidden
        scene.query = lambda q: Observation({}, {(1, 2): q[28] - 0.6} if q[28] <= 0.6 else {}, [])
        path, report = hierarchical_path(scene, goal, settings({}), lambda: False)
        self.assertEqual(report["method"], "direct")
        self.assertEqual(report["levels"], [])
        np.testing.assert_array_equal(path[-1], goal)

    def test_thumb_assist_only_after_arm_failure(self):
        scene = scene_fixture()
        start, goal = np.zeros(56), np.zeros(56)
        goal[28] = 1
        scene.robot.limits = np.zeros_like(scene.robot.limits)
        scene.robot.limits[[28, 34]] = [0, 1]
        scene.configure(start, "approach", np.eye(4))
        scene.query = lambda q: Observation(
            {}, {}, [dict(category="wall")] if 0.3 < q[28] < 0.7 and q[34] < 0.4 else []
        )
        path, report = hierarchical_path(scene, goal, dict(settings({}), max_iterations=1000), lambda: False)
        self.assertEqual(report["status"], "success")
        self.assertEqual(report["method"], "arm_thumb")
        self.assertEqual([r["dimension"] for r in report["levels"]], [6, 9])
        self.assertLessEqual(report["search_s"], 3.05)
        self.assertGreater(max(q[34] for q in path), 0.4)
        np.testing.assert_array_equal(path[-1], goal)

    def test_failed_executable_reference_advances_to_next_level(self):
        scene = scene_fixture()
        start, goal = np.zeros(56), np.zeros(56)
        goal[28] = 0.2
        scene.configure(start, "approach", np.eye(4))
        methods = []

        def executable(path, deadline):
            methods.append(scene.nominal_reference_method)
            return scene.nominal_reference_method == "arm_thumb"

        scene.nominal_reference_validator = executable
        path, report = hierarchical_path(scene, goal, settings({}), lambda: False)
        self.assertEqual(report["status"], "success")
        self.assertEqual(methods, ["direct", "arm_only", "arm_only", "arm_thumb"])
        # A rejected shortcut retries the original path before advancing levels.
        np.testing.assert_array_equal(path[-1], goal)

    def test_cancel_does_not_produce_a_partial_path(self):
        scene = scene_fixture()
        scene.configure(np.zeros(56), "retreat", np.eye(4))
        with self.assertRaises(InterruptedError):
            hierarchical_path(scene, np.zeros(56), settings({}), lambda: True)


class ActualBoundaryTests(unittest.TestCase):
    def test_actual_fingers_and_passive_geometry_are_frozen_without_old_command_waypoint(self):
        from ada_grasp_ctrl.pipeline.mpc_retreat import runtime_retreat
        from ada_grasp_ctrl.ros_execution.settings import DEFAULTS

        scene = scene_fixture()
        scene.edge_forbidden = lambda observation, previous: observation.forbidden
        scene.nominal_actual_start = scene.nominal_hierarchy = scene.thumb_search = True
        scene.reference_interval_s = 0.04
        scene.command_settings = dict(DEFAULTS, hand_tolerance=0.15)
        measured = np.zeros(56)
        measured[:28] = 0.03
        measured[34:] = 0.1
        commanded = np.zeros(56)
        initial = np.zeros(56)
        initial[28] = 0.5
        stage, report = runtime_retreat(scene, measured, commanded, initial, np.eye(4), settings({}), lambda: False)
        points = np.asarray(report["execution_path_q56"])
        np.testing.assert_array_equal(points[0], measured)
        np.testing.assert_array_equal(points[:, :28], np.repeat(measured[None, :28], len(points), axis=0))
        np.testing.assert_array_equal(points[:, 34:], np.repeat(measured[None, 34:], len(points), axis=0))
        np.testing.assert_array_equal(commanded, 0)
        self.assertFalse(report["command_handoff"]["previous_command_is_path_waypoint"])
        self.assertEqual(stage["arms"]["right"]["start_positions_rad"], measured[28:].tolist())

    def test_invalid_boundary_reports_handoff_before_search(self):
        from ada_grasp_ctrl.pipeline.mpc_retreat import runtime_retreat
        from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure
        from ada_grasp_ctrl.ros_execution.settings import DEFAULTS

        scene = scene_fixture()
        scene.nominal_actual_start = True
        scene.reference_interval_s = 0.04
        scene.command_settings = dict(DEFAULTS, hand_tolerance=0.15)
        measured = np.zeros(56)
        measured[34] = 0.2
        with self.assertRaises(CandidatePlanningFailure) as caught:
            runtime_retreat(scene, measured, np.zeros(56), np.zeros(56), np.eye(4), settings({}), lambda: False)
        self.assertEqual(caught.exception.stage, "retreat_command_handoff")
        self.assertEqual(scene.queries, 0)


class SupportWitnessTests(unittest.TestCase):
    def test_negative_oracle_requires_strict_geometric_separation_and_nominal_opt_in(self):
        from ada_grasp_ctrl.motion_planning.placement_collision import PlanningScene

        scene = PlanningScene.__new__(PlanningScene)
        scene.model = SimpleNamespace(geom_size=np.array([[1.0, 1.0, 0.1], [0, 0, 0]]))
        data = SimpleNamespace(
            geom_xmat=np.tile(np.eye(3).ravel(), (2, 1)),
            geom_xpos=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.11]]),
        )
        scene.support_geometry = {(0, 1): (1, 0, np.array([[-0.01, 0, 0], [0.01, 0, 0]]))}
        with patch("mujoco.mj_geomDistance", return_value=-0.08):
            self.assertEqual(scene.support_distance(data, (0, 1)), -0.08)
            scene.nominal_support_witness = True
            self.assertAlmostEqual(scene.support_distance(data, (0, 1)), 0.01)
            for height in (0.09, 0.1, 0.1 + NUMERICAL_EPS / 2):
                data.geom_xpos[1, 2] = height
                self.assertEqual(scene.support_distance(data, (0, 1)), -0.08)
