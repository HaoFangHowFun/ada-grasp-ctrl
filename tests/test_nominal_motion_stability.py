"""Endpoint-first, named reduced-space, directed contact and shared reference contracts."""

import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import mujoco
import numpy as np

from ada_grasp_ctrl.grasp_selection.multi_arm import forbidden_contacts
from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure
from ada_grasp_ctrl.motion_planning.placement_collision import EdgePolicy, Observation, PlanningScene
from ada_grasp_ctrl.motion_planning.progress import PlanningProgress
from ada_grasp_ctrl.motion_planning.reduced_space import ReducedSpace, THUMB_JOINTS
from ada_grasp_ctrl.pipeline.nominal_placement import plan_retreat
from ada_grasp_ctrl.pipeline.pregrasp_endpoint import select_endpoint, approach_to_endpoint, OFFSETS_MM
from ada_grasp_ctrl.pipeline.placement_schedule import planned_stage
from ada_grasp_ctrl.pipeline.rrt_placement import arm_path, settings
from ada_grasp_ctrl.pipeline.simulation_plan import reference
from ada_grasp_ctrl.robot_environment.model import JOINT_NAMES
from test_nominal_hardware_placement import NominalScene


class ReducedTests(unittest.TestCase):
    def test_named_single_and_paired_mapping_freezes_other_joints(self):
        for sides in (["left"], ["right"], ["left", "right"]):
            robot = SimpleNamespace(
                joint_names=JOINT_NAMES,
                limits=np.tile([-2, 2], (56, 1)),
                configuration=lambda q: np.array(q, copy=True),
            )
            fixed = np.arange(56) / 100
            mapping = ReducedSpace(robot, sides, fixed)
            self.assertEqual(len(mapping.indices), len(sides) * 9)
            self.assertEqual([JOINT_NAMES[i] for i in mapping.thumb], [f"{s}_{j}" for s in sides for j in THUMB_JOINTS])
            value = mapping.encode(fixed) + 0.1
            expanded = mapping.decode(value)
            inactive = np.setdiff1d(np.arange(56), mapping.indices)
            np.testing.assert_array_equal(expanded[inactive], fixed[inactive])
            np.testing.assert_array_equal(mapping.encode(expanded), value)
            # Name resolution remains authoritative if a mapping is presented in another order.
            shuffled = SimpleNamespace(**{**vars(robot), "joint_names": JOINT_NAMES[::-1]})
            reverse = ReducedSpace(shuffled, sides, fixed)
            self.assertEqual(
                [shuffled.joint_names[i] for i in reverse.indices], [JOINT_NAMES[i] for i in mapping.indices]
            )

    def corridor(self, mode):
        scene = NominalScene(["right"])
        start, goal = np.zeros(56), np.zeros(56)
        goal[28] = 1
        scene.robot.limits = np.zeros_like(scene.robot.limits)
        scene.robot.limits[[28, 34]] = [0, 1]
        scene.configure(start, mode, np.eye(4))
        scene.thumb_search = True
        seen = []

        def query(q):
            scene.queries += 1
            seen.append(q.copy())
            blocked = 0.3 < q[28] < 0.7 and q[34] < 0.4
            return Observation({}, {}, [dict(category="thumb_object")] if blocked else [])

        scene.query = query
        path, report = arm_path(scene, goal, settings({}), lambda: False, time.monotonic())
        self.assertEqual(report["status"], "success")
        self.assertEqual(report["search_dimension"], 9)
        self.assertGreater(max(q[34] for q in path), 0.4)
        np.testing.assert_array_equal(path[-1], goal)
        fixed = np.setdiff1d(np.arange(56), [28, 34])
        for q in [*seen, *path]:
            np.testing.assert_array_equal(q[fixed], 0)
        return scene, path

    def test_thumb_assisted_approach_and_shortcuts(self):
        self.corridor("approach")

    def test_thumb_assisted_retreat_and_fixed_thumb_goal(self):
        self.corridor("retreat")

    def test_retreat_has_independent_ten_second_budget_and_no_rounding(self):
        scene = NominalScene(["left", "right"])
        scene.thumb_search = True
        q = np.zeros(56)
        with patch(
            "ada_grasp_ctrl.pipeline.nominal_placement.arm_path", return_value=([q, q], {"status": "success"})
        ) as search:
            _, _, radius = plan_retreat(scene, q, q, np.eye(4), dict(settings({}), timeout_s=0.01), lambda: False)
        self.assertEqual(search.call_args.args[2]["timeout_s"], 10)
        self.assertIsNone(radius)
        self.assertLess(time.monotonic() - search.call_args.args[4], 0.1)

    def test_shared_segment_clock_survives_json_and_preview(self):
        scene, path = self.corridor("approach")
        # Include a second participating arm with a different required speed.
        path = [q.copy() for q in path]
        for i, q in enumerate(path):
            q[0] = i / len(path)
        stage = planned_stage(["left", "right"], "above_object", path, 0, continuous_motion=True, coupled_motion=True)
        plan = dict(initial_q56=path[0].tolist(), active_arms=["left", "right"])
        stage = json.loads(json.dumps(stage))
        cursor = 0
        for a, b, duration in zip(path, path[1:], stage["segment_durations_s"]):
            np.testing.assert_allclose(reference(plan, stage, cursor + duration / 2), (a + b) / 2, atol=1e-12)
            cursor += duration
        np.testing.assert_allclose(reference(plan, stage, cursor), path[-1])


class EndpointTests(unittest.TestCase):
    def fixture(self, distances):
        scene = NominalScene(["left", "right"])
        q = np.zeros(56)
        q[0], q[28] = -0.2, 0.2
        q[[6, 34]] = 0.3
        scene.configure(q, "pregrasp", np.eye(4))
        scene.hand_object_distances = lambda: {(1, 2): distances(round((scene.fixed[28] - 0.2) * 1000))}
        return scene, q

    def test_clearance_priority_smallest_offset_and_unchanged_fingers(self):
        scene, q = self.fixture(lambda mm: 0.0021 if mm >= 20 else 0.0011)
        endpoint, report = select_endpoint(scene, q, np.eye(4), settings({}), lambda: False)
        self.assertEqual(report["selected_offset_mm"], 20)
        self.assertEqual(report["selected_clearance_m"], 0.002)
        self.assertAlmostEqual(endpoint[0], -0.22)
        self.assertAlmostEqual(endpoint[28], 0.22)
        np.testing.assert_array_equal(endpoint[[6, 34]], q[[6, 34]])
        self.assertEqual(report["path_searches"], 0)

    def test_threshold_fallback_reuses_ik_and_distance_queries(self):
        scene, q = self.fixture(lambda mm: 0.0006)
        with patch.object(scene.robot, "solve_arm_ik", wraps=scene.robot.solve_arm_ik) as ik:
            _, report = select_endpoint(scene, q, np.eye(4), settings({}), lambda: False)
        self.assertEqual(ik.call_count, 22)  # Original offset seeds plus nearby seeds; cached across clearance passes.
        self.assertEqual(scene.queries, 6)
        self.assertEqual(report["selected_offset_mm"], 0)
        self.assertEqual(report["selected_clearance_m"], 0.0005)
        self.assertEqual([a["offset_mm"] for a in report["attempts"]], list(OFFSETS_MM))

    def test_invalid_endpoint_exhausts_before_any_path_search(self):
        scene, q = self.fixture(lambda mm: 0.0004)
        search = Mock(side_effect=AssertionError("RRT before valid endpoint"))
        with self.assertRaises(CandidatePlanningFailure) as caught:
            approach_to_endpoint(scene, np.zeros(56), q, np.eye(4), settings({}), lambda: False, search)
        self.assertEqual(caught.exception.stage, "pregrasp_endpoint")
        self.assertEqual(caught.exception.reason["reason"], "endpoint_infeasible")
        self.assertEqual(len(caught.exception.reason["attempts"]), 6)
        search.assert_not_called()

    def test_path_failure_never_restarts_with_another_offset(self):
        scene, q = self.fixture(lambda mm: 0.003)
        search = Mock(side_effect=CandidatePlanningFailure("approach", "timeout"))
        with self.assertRaises(CandidatePlanningFailure):
            approach_to_endpoint(scene, np.zeros(56), q, np.eye(4), settings({}), lambda: False, search)
        self.assertEqual(search.call_count, 1)
        self.assertEqual(scene.queries, 1)

    def test_signed_distance_establishes_positive_gap_without_contacts(self):
        model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
          <geom name="thumb" type="sphere" size=".01"/>
          <body pos=".021 0 0"><geom name="object" type="sphere" size=".01"/></body>
        </worldbody></mujoco>""")
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        self.assertEqual(data.ncon, 0)
        scene = PlanningScene.__new__(PlanningScene)
        scene.model, scene.data, scene.hand_object_pairs = model, data, [(0, 1)]
        self.assertAlmostEqual(scene.hand_object_distances()[(0, 1)], 0.001)


class DirectedPolicyTests(unittest.TestCase):
    def policy(self, distance):
        scene = SimpleNamespace(mode="retreat", query=lambda q: Observation({}, distance(q), []))
        start, goal = np.zeros(56), np.zeros(56)
        goal[6] = 0.3
        return EdgePolicy(scene, start, goal, full=True, resolution=0.01), start, goal

    def test_thumb_motion_separates_initial_contact(self):
        policy, start, goal = self.policy(lambda q: {(1, 2): -0.001 + q[6] * 0.01} if q[6] <= 0.1 else {})
        self.assertTrue(policy(start, goal))
        self.assertFalse(policy(goal, start))

    def test_increasing_penetration_new_contact_and_recontact_are_rejected(self):
        for distances in (
            lambda q: {(1, 2): -0.001 - q[6]},
            lambda q: {(1, 2): -0.001, (3, 4): -0.001} if q[6] > 0.01 else {(1, 2): -0.001},
            lambda q: {(1, 2): -0.001} if q[6] < 0.03 or q[6] > 0.1 else {},
        ):
            policy, start, goal = self.policy(distances)
            self.assertFalse(policy(start, goal))

    def test_connector_must_separate_and_cannot_disable_other_collisions(self):
        policy, start, goal = self.policy(lambda q: {(1, 2): -0.001})
        self.assertFalse(policy(start, goal))
        policy.scene.query = lambda q: Observation({}, {}, [{"category": "left_right"}])
        self.assertFalse(policy(start, goal))


class CollisionAndTelemetryTests(unittest.TestCase):
    def test_simulation_only_numerical_tolerance(self):
        for category, bodies, sides in (
            ("robot_table", ["right_J4_link", "table"], ["right"]),
            ("within_robot", ["right_J4_link", "right_J6_link"], ["right"]),
            ("left_right", ["left_J4_link", "right_J4_link"], ["left", "right"]),
            ("robot_object", ["right_thumb_PP", "object"], ["right"]),
        ):
            row = dict(
                category=category,
                bodies=bodies,
                sides=sides,
                hand_bodies=["right_thumb_PP"],
                penetration_m=0.000018,
                distance_m=-0.000018,
            )
            self.assertFalse(forbidden_contacts([row], ["left", "right"], simulation_execution=True))
            row["penetration_m"] = 0.000101
            rejected = forbidden_contacts([row], ["left", "right"], simulation_execution=True)
            self.assertEqual(rejected[0]["tolerance_m"], 0.0001)
            if category != "robot_object":
                row["penetration_m"] = 0.000018
                self.assertTrue(forbidden_contacts([row], "right"))

    def test_intended_contacts_and_other_hand_policies_unchanged(self):
        row = dict(
            category="robot_object",
            bodies=["right_thumb_PP", "object"],
            sides=["right"],
            hand_bodies=["right_thumb_PP"],
            penetration_m=0.02,
        )
        for phase in ("grasp", "squeeze", "lift"):
            self.assertFalse(forbidden_contacts([row], "right", phase=phase, simulation_execution=True))
        row.update(category="robot_table", penetration_m=0.009)
        self.assertFalse(forbidden_contacts([row], "right", simulation_execution=True))

    def test_candidate_change_clears_old_goal(self):
        monitor = PlanningProgress()
        monitor.update(dict(candidate_id="a", pregrasp_goal_q56=[0] * 56, clearance_m=0.002))
        monitor.update(dict(candidate_id="b"))
        self.assertNotIn("pregrasp_goal_q56", monitor.snapshot())

    def test_failure_capture_contains_exact_rejected_frame(self):
        from ada_grasp_ctrl.pipeline.simulation_executor import SimulationExecutor

        executor = SimulationExecutor.__new__(SimulationExecutor)
        executor.plan = dict(candidate_id="both:1", execution_mode="both_full", active_arms=["left", "right"])
        actual, commanded = np.ones(56), np.zeros(56)
        data = SimpleNamespace(
            time=12.5, **{k: np.ones(2) for k in ("qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied")}
        )
        executor.sim = SimpleNamespace(data=data, configuration=lambda: actual)
        executor.result, executor.latest = {}, {}
        row = dict(
            bodies=["table", "right_J4_link"],
            geom_ids=[1, 2],
            distance_m=-0.0002,
            penetration_m=0.0002,
            tolerance_m=0.0001,
            rejected=True,
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("ada_grasp_ctrl.pipeline.simulation_executor.body_pose", return_value=np.eye(4)),
        ):
            executor.root = Path(tmp)
            executor.capture_failure("settle", 0.04, commanded, [row], [row], "simulation_execution")
            saved = json.loads((executor.root / "collision_failure.json").read_text())
            self.assertEqual(saved["rejected_contacts"], [row])
            self.assertEqual(saved["reference_q56"], commanded.tolist())
            self.assertEqual(saved["q56"], actual.tolist())
            self.assertEqual(saved["time_s"], 12.5)
            self.assertTrue((executor.root / "failure_state.npz").exists())


if __name__ == "__main__":
    unittest.main()
