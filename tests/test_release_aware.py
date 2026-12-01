"""Directed release, immutable pending plans and shared MPC ON/OFF tail contracts."""

from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure
from ada_grasp_ctrl.motion_planning.placement_collision import EdgePolicy, Observation
from ada_grasp_ctrl.pipeline.release_aware import ReleaseGuide, runtime_release, runtime_stages, reduced_search
from ada_grasp_ctrl.pipeline.placement_schedule import parameters, planned_stage, PHASES
from ada_grasp_ctrl.pipeline.rrt_placement import settings
from ada_grasp_ctrl.pipeline.simulation_plan import verify_plan, preview
from ada_grasp_ctrl.pipeline.simulation_placement import POLICY, PENDING
from ada_grasp_ctrl.robot_environment.model import DualArmModel, side_slice


class Scene:
    def __init__(self, side="left", obstacle=lambda q: False):
        self.robot = object.__new__(DualArmModel)
        self.robot.limits = np.tile([-2.0, 2.0], (56, 1))
        self.sides = [side]
        self.arm = side_slice(side, True)
        self.robot.fk = lambda q, side: np.eye(4)

        def solve(q, side, pose):
            result = q.copy()
            result[self.arm][:3] = pose[:3, 3]
            return result, dict(accepted=True)

        self.robot.solve_arm_ik = solve
        self.obstacle = obstacle
        self.queries = 0
        self.samples = []
        self.pose = np.eye(4)
        self.mode = "release"

    def configure(self, start, mode, destination):
        self.mode = mode
        self.pose = destination.copy()

    def query(self, q):
        self.queries += 1
        self.samples.append(q.copy())
        return Observation({}, {}, [dict(category="robot_table")] if self.obstacle(q) else [])


def pending_plan(side="left"):
    initial = np.zeros(56)
    stages, endpoints, q, cursor = [], {}, initial.copy(), 0.0
    for phase in PHASES[:9]:
        goal = q.copy()
        if phase != "settle":
            goal[side_slice(side, True)] += 0.01
            if phase in ("above_object", "pregrasp", "grasp", "squeeze"):
                goal[side_slice(side)][6:] += 0.01
        stage = planned_stage(
            side,
            phase,
            [q, goal],
            cursor,
            fixed_duration=0.5 if phase == "settle" else None,
            dwell=0 if phase in ("place", "settle") else 0.3,
        )
        stages.append(stage)
        endpoints[phase] = goal.tolist()
        q, cursor = goal, stage["settled_time"]
    return dict(
        kind="ada_simulation_reference",
        environment="simulation",
        workflow="grasp_to_place",
        runtime_tail=POLICY,
        pending_segments=PENDING.copy(),
        active_arms=[side],
        stage_completion="timed",
        initial_q56=initial.tolist(),
        accepted_place_q56=q.tolist(),
        nominal_endpoints=endpoints,
        release_grasp_fingers=endpoints["grasp"][side_slice(side)][6:],
        references={},
        execution_phases=list(PHASES[:9]),
        schedule=dict(
            active_arms=[side],
            stages=stages,
            end_time=cursor,
            parameters=parameters({}),
            retreat_policy="initial_arm_rrt_connect",
        ),
    )


class ReleaseTests(unittest.TestCase):
    def run_release(self, side="left", obstacle=lambda q: False, **kwargs):
        scene = Scene(side, obstacle)
        q = np.zeros(56)
        q[side_slice(side)][6:] = 0.8
        report = {}
        stages = runtime_release(
            scene,
            q,
            q,
            np.full(22, 0.4),
            np.eye(4),
            np.array([0.0, 0.0, 1.0]),
            settings({}),
            parameters({}),
            lambda: False,
            report,
            **kwargs,
        )
        return scene, stages, report

    def test_direct_preserves_both_targets_and_skips_search(self):
        for side in ("left", "right"):
            with patch(
                "ada_grasp_ctrl.pipeline.release_aware.reduced_search", side_effect=AssertionError("unnecessary")
            ):
                scene, stages, report = self.run_release(side)
            self.assertEqual(report["method"], "fixed_arm_direct")
            self.assertEqual(stages[0]["duration_s"], 0.5)
            self.assertEqual(stages[1]["duration_s"], 1.0)
            self.assertEqual(stages[1]["completion"], "arrival")
            np.testing.assert_array_equal(stages[0]["arms"][side]["positions_rad"][6:], 0.4)
            np.testing.assert_array_equal(stages[1]["arms"][side]["positions_rad"][6:], 0.0)
            for q in scene.samples:
                np.testing.assert_array_equal(q[side_slice("right" if side == "left" else "left")], 0)

    def test_fixed_arm_blocked_finds_nearby_coordinated_goal_and_checks_decoded_edges(self):
        for side in ("left", "right"):
            block = side_slice(side)

            def obstacle(q):
                return q[block][6] < 0.3 and q[block][2] < 0.012

            scene, stages, report = self.run_release(side, obstacle)
            self.assertEqual(report["method"], "direct_coordinated_7d")
            self.assertIn("direct_failure", report)
            self.assertTrue(np.all(np.diff(report["alpha"]) >= 0))
            self.assertIn(0.5, report["alpha"])
            for stage in stages:
                points = [np.array(stage["fixed_q56"])]
                for row in stage["waypoints_rad"]:
                    q = points[0].copy()
                    q[block] = row[side]
                    points.append(q)
                for a, b in zip(points, points[1:]):
                    for t in np.linspace(0, 1, 201):
                        self.assertFalse(obstacle(a + t * (b - a)))
            self.assertGreater(stages[-1]["arms"][side]["positions_rad"][2], 0)
            np.testing.assert_array_equal(stages[-1]["arms"][side]["positions_rad"][6:], 0)

    def test_forward_tree_and_shortcuts_keep_alpha_monotone(self):
        scene = Scene(obstacle=lambda q: 0.3 < q[6] < 0.5 and q[0] < 0.08)
        start = np.zeros(56)
        start[6:28] = 0.8
        guide = ReleaseGuide(scene, start, np.full(22, 0.4))
        report = {}
        path = reduced_search(guide, np.array([0.0, 0.0, 1.0]), settings({}), lambda: False, report)
        self.assertEqual(report["method"], "forward_directed_rrt_7d")
        self.assertGreater(report["iterations"], 0)
        self.assertTrue(np.all(np.diff(report["alpha"]) >= 0))
        for a, b in zip(path, path[1:]):
            for t in np.linspace(0, 1, 101):
                self.assertFalse(scene.obstacle(a + t * (b - a)))
        np.testing.assert_array_equal(path[-1][6:28], 0)

    def test_checked_measured_command_boundary_preserves_original_direct_timing(self):
        scene = Scene()
        measured, command = np.zeros(56), np.zeros(56)
        measured[0], command[0] = 0.01, 0.02
        measured[6:28], command[6:28] = 0.81, 0.8
        report = {}
        stages = runtime_release(
            scene,
            measured,
            command,
            np.full(22, 0.4),
            np.eye(4),
            np.array([0.0, 0.0, 1.0]),
            settings({}),
            parameters({}),
            lambda: False,
            report,
        )
        self.assertEqual(stages[0]["duration_s"], 0.5)
        self.assertEqual(stages[0]["arms"]["left"]["start_positions_rad"], command[:28].tolist())
        self.assertTrue(any(np.array_equal(q, measured) for q in scene.samples))
        np.testing.assert_array_equal(np.array(report["planning_start_q56"])[:28], command[:28])

    def test_mapping_breakpoint_is_sampled_even_when_full_endpoints_equal(self):
        scene = Scene(obstacle=lambda q: q[6] > 0.99)
        start = np.zeros(56)
        guide = ReleaseGuide(scene, start, np.ones(22))
        a, b = np.zeros(7), np.r_[np.zeros(6), 1.0]
        self.assertEqual(guide.split(a, b)[1][-1], 0.5)
        np.testing.assert_array_equal(guide.decode(a), start)
        np.testing.assert_array_equal(guide.decode(b), start)
        policy = EdgePolicy(scene, start, start, full=True)
        self.assertFalse(guide.edge(a, b, policy))
        self.assertFalse(guide.edge(b, a, policy))
        with self.assertRaises(ValueError):
            guide.split(b, a)

    def test_timeout_cancellation_and_contract_error_never_trigger_fallback(self):
        for error in (TimeoutError("deadline"), InterruptedError("cancel"), ValueError("bad state")):
            with (
                patch("ada_grasp_ctrl.pipeline.release_aware.transition", side_effect=error),
                patch("ada_grasp_ctrl.pipeline.release_aware.reduced_search") as fallback,
            ):
                with self.assertRaises(type(error)):
                    self.run_release()
                fallback.assert_not_called()

    def test_search_exhaustion_and_cancellation_have_no_path(self):
        scene = Scene(obstacle=lambda q: True)
        guide = ReleaseGuide(scene, np.zeros(56), np.zeros(22))
        for canceled, error in ((lambda: False, CandidatePlanningFailure), (lambda: True, InterruptedError)):
            with self.assertRaises(error):
                reduced_search(guide, np.array([0.0, 0.0, 1.0]), settings({}), canceled, {})

    def test_pending_plan_preview_and_tamper_rejection(self):
        for side in ("left", "right"):
            plan = pending_plan(side)
            verify_plan(plan)
            np.testing.assert_array_equal(preview(plan, 100), plan["accepted_place_q56"])
            for key, value in (("pending_segments", []), ("runtime_tail", "other"), ("environment", "hardware")):
                bad = deepcopy(plan)
                bad[key] = value
                with self.assertRaises(ValueError):
                    verify_plan(bad)
            bad = deepcopy(plan)
            bad["schedule"]["stages"][-1]["duration_s"] += 1
            with self.assertRaises(ValueError):
                verify_plan(bad)
            bad = deepcopy(plan)
            bad["schedule"]["retreat_policy"] = "unchecked"
            with self.assertRaises(ValueError):
                verify_plan(bad)
            bad = deepcopy(plan)
            del bad["runtime_tail"]
            with self.assertRaises(ValueError):
                verify_plan(bad)

    def test_tail_owner_finishes_mpc_once_before_planning_and_waits_for_release(self):
        for enabled in (False, True):
            mpc = Mock(side="left", completed=False) if enabled else None
            executor = SimpleNamespace(
                plan=pending_plan(),
                cancel=Mock(is_set=lambda: False),
                mpc=mpc,
                mpc_info={},
                mpc_running=enabled,
                sim=SimpleNamespace(
                    targets=np.zeros(56), data=SimpleNamespace(time=1.0), configuration=lambda: np.zeros(56)
                ),
            )
            if enabled:
                mpc.info = {}
            with (
                patch(
                    "ada_grasp_ctrl.pipeline.release_aware.simulation_release",
                    return_value=[{"phase": "release_1"}, {"phase": "release_2"}],
                ) as release,
                patch(
                    "ada_grasp_ctrl.pipeline.mpc_retreat.simulation_retreat", return_value={"phase": "retreat"}
                ) as retreat,
            ):
                stages = runtime_stages(executor)
                for _ in PHASES[:9]:
                    next(stages)
                release.assert_not_called()
                next(stages)
                release.assert_called_once_with(executor)
                self.assertFalse(executor.mpc_running)
                next(stages)
                retreat.assert_not_called()
                next(stages)
                retreat.assert_called_once_with(executor)
                if enabled:
                    mpc.finish_placement.assert_called_once()
                with self.assertRaises(StopIteration):
                    next(stages)
