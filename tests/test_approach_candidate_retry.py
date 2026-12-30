"""Offline preshape, collision-policy and ordered full-motion retry regressions."""

from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from ada_grasp_ctrl.grasp_selection.multi_arm import forbidden_contacts
from ada_grasp_ctrl.motion_planning.corner_blend import smooth_checked_path
from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure
from ada_grasp_ctrl.motion_planning.placement_collision import PlanningScene, EdgePolicy
from ada_grasp_ctrl.pipeline import hardware_placement_ui as ui
from ada_grasp_ctrl.pipeline.nominal_placement import plan_nominal
from ada_grasp_ctrl.pipeline.rrt_placement import settings
from ada_grasp_ctrl.robot_environment.model import side_slice
from test_hierarchical_selection import row, run
from test_native_paired import paired
from test_nominal_hardware_placement import NominalScene, target_fixture, winner
from test_phase2_pipeline import FakeRobot


class PreshapeTests(unittest.TestCase):
    def test_unexpected_carry_solver_errors_propagate_for_single_and_paired(self):
        with tempfile.TemporaryDirectory() as root:
            obs, geometry, session = target_fixture(root)
            target = geometry.resolve(session, [0.02, 0.01], 1)
            for sides in (["right"], ["left", "right"]):
                scene = NominalScene(sides)
                with patch.object(scene.robot, "solve_arm_ik", side_effect=RuntimeError("solver bug")):
                    with self.assertRaisesRegex(RuntimeError, "solver bug"):
                        plan_nominal(scene, winner(sides, target), target, obs.source_pose, np.zeros(56), {})

    def test_preshape_and_all_rrt_queries_preserve_frozen_joints(self):
        with tempfile.TemporaryDirectory() as root:
            obs, geometry, session = target_fixture(root)
            target = geometry.resolve(session, [0.02, 0.01], 1)
            for sides in (["left"], ["right"], ["left", "right"]):
                scene = NominalScene(sides)
                initial = np.full(56, 0.004)
                selected = winner(sides, target)
                active = np.concatenate([np.arange(56)[side_slice(s)] for s in sides])
                for endpoint in selected["stages"].values():
                    q = initial.copy()
                    q[active] = np.array(endpoint["q56"])[active]
                    endpoint["q56"] = q.tolist()
                selected["placement"]["source_held_q56"] = selected["stages"]["squeeze"]["q56"]
                fingers = np.concatenate([np.arange(56)[side_slice(s)][6:] for s in sides])
                fixed = np.ones(56, dtype=bool)
                fixed[scene.arm] = False
                preshape = initial.copy()
                preshape[fingers] = 0.0
                query = scene.query
                samples = []

                def checked(q):
                    if scene.mode == "approach":
                        np.testing.assert_array_equal(q[fixed], preshape[fixed])
                        samples.append(q.copy())
                    return query(q)

                with (
                    patch.object(scene, "query", side_effect=checked),
                    patch.object(scene, "full", wraps=scene.full) as full,
                ):
                    plan = plan_nominal(scene, selected, target, obs.source_pose, initial, {})
                self.assertTrue(samples)
                self.assertTrue(all(len(c.args[0]) == 6 * len(sides) for c in full.call_args_list))
                stages = {s["phase"]: s for s in plan["schedule"]["stages"]}
                np.testing.assert_array_equal(stages["hand_preshape"]["fixed_q56"], initial)
                np.testing.assert_array_equal(stages["approach"]["fixed_q56"], preshape)
                approach_goal = np.array(selected["stages"]["pregrasp"]["q56"])
                approach_goal[fingers] = 0.0
                np.testing.assert_array_equal(stages["pregrasp"]["fixed_q56"], approach_goal)
                for side in sides:
                    np.testing.assert_array_equal(
                        stages["pregrasp"]["arms"][side]["positions_rad"],
                        selected["stages"]["pregrasp"]["q56"][side_slice(side)],
                    )
                for s in sides:
                    np.testing.assert_array_equal(
                        stages["hand_preshape"]["arms"][s]["positions_rad"][:6], initial[side_slice(s, True)]
                    )

    def test_preshape_failure_is_retryable_but_invalid_target_is_not(self):
        with tempfile.TemporaryDirectory() as root:
            obs, geometry, session = target_fixture(root)
            target = geometry.resolve(session, [0.02, 0], 1)
            scene = NominalScene(["right"])
            scene.fail = "pregrasp"
            with self.assertRaises(CandidatePlanningFailure) as failure:
                plan_nominal(scene, winner(scene.sides, target), target, obs.source_pose, np.zeros(56), {})
            self.assertEqual(failure.exception.stage, "pregrasp")
            invalid = deepcopy(target)
            invalid["Delta_T"][0][3] += 0.01
            try:
                plan_nominal(scene, winner(scene.sides, target), invalid, obs.source_pose, np.zeros(56), {})
            except ValueError as error:
                self.assertNotIsInstance(error, CandidatePlanningFailure)
            else:
                self.fail("Changed target must stop planning")


class ApproachPolicyTests(unittest.TestCase):
    def test_endpoint_edges_and_blends_share_exact_pregrasp_policy(self):
        checker = PlanningScene.__new__(PlanningScene)
        checker.side = "left"
        checker.allowed_pairs, checker.table_pairs = set(), []
        checker.model = SimpleNamespace(geom_bodyid=np.array([1, 2]))
        checker.sim = SimpleNamespace(body_labels={1: "left", 2: "object"})
        checker.proxy = SimpleNamespace()
        checker.fixed, checker.arm, checker.queries = np.zeros(56), slice(0, 6), 0
        checker.mode = "approach"

        def query(q):
            checker.queries += 1
            return checker.observe(checker.data)

        checker.query = query
        for category, side, body, hand in (
            ("robot_object", "left", "left_middle_DP", True),
            ("robot_object", "right", "right_middle_DP", True),
            ("robot_object", "left", "left_J6_link", False),
            ("robot_table", "left", "left_middle_DP", True),
            ("robot_table", "left", "left_J6_link", False),
            ("within_robot", "left", "left_J6_link", False),
            ("inter_robot", "left", "left_middle_DP", True),
        ):
            for depth in (0.009, 0.01, np.nextafter(0.01, np.inf)):
                contact = dict(
                    category=category,
                    sides=[side],
                    bodies=[body, "object"],
                    hand_bodies=[body] if hand else [],
                    penetration_m=depth,
                    distance_m=-depth,
                )
                checker.sim.body_labels[1] = side
                checker.data = SimpleNamespace(contact=[SimpleNamespace(geom=(0, 1), dist=-depth)])
                expected = bool(forbidden_contacts([contact], "left", phase="pregrasp"))
                with patch("ada_grasp_ctrl.motion_planning.placement_collision.live_contacts", return_value=[contact]):
                    checker.pregrasp_approach = True
                    self.assertEqual(bool(query(checker.fixed).forbidden), expected)
                    policy = EdgePolicy(checker, np.zeros(6), np.ones(6) * 0.1)
                    self.assertEqual(policy(np.zeros(6), np.ones(6) * 0.1), not expected)
                    path = [np.zeros(56) for _ in range(3)]
                    path[1][0], path[2][:2] = 0.1, 0.1
                    _, radius, report = smooth_checked_path(checker, path, settings({}), lambda: False)
                    self.assertEqual(radius is None, expected, report)
                    checker.pregrasp_approach = False
                    # The original strict simulation Approach is preserved.
                    simulation_bad = True if category == "robot_object" else expected
                    self.assertEqual(bool(query(checker.fixed).forbidden), simulation_bad)


class RetrySelectionTests(unittest.TestCase):
    def test_same_candidate_next_seed_then_stop_without_resolving_again(self):
        attempts = []
        groups = {"left_full": [row("left_full", "left", 0.4)], "right_full": [row("right_full")]}

        def accept(mode, branch):
            attempts.append((mode, branch["candidate_id"], branch["seed_index"]))
            return branch["seed_index"] == 1

        with patch.object(FakeRobot, "solve_arm_ik", autospec=True, side_effect=FakeRobot.solve_arm_ik) as ik:
            result = run(groups, {"left_full": 2, "right_full": 1}, branch_gate=accept)
        self.assertEqual(attempts, [("left_full", "left:c0", 0), ("left_full", "left:c0", 1)])
        self.assertEqual(result["selected"]["seed_index"], 1)
        self.assertEqual(result["endpoint_feasible_branch_count"], 6)
        self.assertEqual(ik.call_count, 18)
        self.assertEqual(result["mode_trace"][1]["evaluated_candidate_count"], 0)

    def test_effort_then_candidate_then_seed_and_mode_priority(self):
        groups = {
            "left_full": [row("left_full", "left", 0.4, "z"), row("left_full", "left", 0.2, "a")],
            "right_full": [row("right_full", distance=0.01)],
        }
        attempts = []

        def accept(mode, branch):
            attempts.append((mode, branch["effort"], branch["candidate_id"], branch["seed_index"]))
            return branch["candidate_id"] == "left:z"

        result = run(groups, {"left_full": 2, "right_full": 1}, branch_gate=accept)
        self.assertEqual(len(attempts), 7)
        self.assertEqual(attempts, sorted(attempts))
        self.assertEqual(result["selected"]["candidate_id"], "left:z")
        self.assertEqual(result["selected_mode"], "left_full")
        fallen = run(groups, {"left_full": 2, "right_full": 1}, branch_gate=lambda mode, _: mode == "right_full")
        self.assertEqual(fallen["selected_mode"], "right_full")
        self.assertEqual(fallen["mode_trace"][0]["status"], "no_motion_feasible_branch")

    def test_paired_retries_stay_in_original_eligible_modes(self):
        from ada_grasp_ctrl.grasp_selection.contracts import candidate_from_schema1

        attempts = []

        def accept(mode, branch):
            attempts.append(branch["seed_index"])
            return len(attempts) == 2

        result = run(
            {"both_full": [candidate_from_schema1(paired(), mode="both_full")], "right_full": [row("right_full")]},
            {"both_full": 1},
            supported_modes=["both_full", "right_full"],
            branch_gate=accept,
        )
        self.assertEqual(attempts, [0, 1])
        self.assertEqual(result["selected"]["required_arms"], ["left", "right"])
        self.assertEqual(result["endpoint_feasible_branch_count"], 36)
        self.assertIn("missing_priority", result["mode_trace"][1]["reasons"])

    def test_all_fail_is_distinct_from_no_endpoints(self):
        for distance, status in ((0.1, "NO_MOTION_FEASIBLE_GRASP"), (6, "NO_FEASIBLE_GRASP")):
            result = run(
                {"right_full": [row("right_full", distance=distance)]}, {"right_full": 1}, branch_gate=lambda *_: False
            )
            self.assertEqual(result["status"], status)
            self.assertIsNone(result["selected"])
            self.assertIsNone(result["plan"])

    def test_cancellation_and_unexpected_error_stop_retry(self):
        canceled, attempts = [], []

        def accept(mode, branch):
            attempts.append(branch)
            canceled.append(True)
            return False

        with self.assertRaises(InterruptedError):
            run(
                {"right_full": [row("right_full")]},
                {"right_full": 1},
                branch_gate=accept,
                canceled=lambda: bool(canceled),
            )
        self.assertEqual(len(attempts), 1)
        for error in (ValueError("target identity"), RuntimeError("programming error")):
            gate = Mock(side_effect=error)
            with self.assertRaises(type(error)):
                run({"right_full": [row("right_full")]}, {"right_full": 1}, branch_gate=gate)
            self.assertEqual(gate.call_count, 1)


class PreparationFailureTests(unittest.TestCase):
    def test_edit_clears_previous_winner_and_packet_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            app = ui.HardwarePlacementApp.__new__(ui.HardwarePlacementApp)
            app.root = Path(directory)
            app.report = dict(
                packet_path="old",
                candidate_id="old",
                selected_mode="both_full",
                seed_index=0,
                planning_attempts=[{}],
                selection_status="selected",
            )
            app.packet_path, app.reviewed = Path("old"), {"packet_sha256": "old"}
            app.config = {}
            app.refresh_button = SimpleNamespace(disabled=True)
            app.execute_button = SimpleNamespace(disabled=False)
            app.status = SimpleNamespace(content="")
            app.transition("PLACEMENT_EDITING")
            self.assertEqual(app.report, dict(status="placement_editing"))
            self.assertIsNone(app.packet_path)
            self.assertIsNone(app.reviewed)
            self.assertTrue(app.execute_button.disabled)

    def test_only_explicit_planning_failures_retry_and_export_errors_propagate(self):
        with tempfile.TemporaryDirectory() as directory:
            app = ui.HardwarePlacementApp.__new__(ui.HardwarePlacementApp)
            app.rows, app.native, app.config, app.report = [], None, {}, {}
            app.sim, app.robot = object(), object()
            app.observation = SimpleNamespace(source_pose=np.eye(4))
            app.state_data = dict(full_positions_rad=[0.0] * 56)
            app.state_path = app.obj = app.root = Path(directory)
            branch = dict(candidate_id="candidate", seed_index=0, effort=1, required_arms=["right"])

            def select(*args, branch_gate, **kwargs):
                for seed in range(2):
                    current = dict(branch, seed_index=seed)
                    if branch_gate("right_full", current):
                        return (
                            dict(selected=current, status="selected"),
                            {},
                            dict(endpoint_feasible_branch_count=2, selected_mode="right_full"),
                        )
                return (
                    dict(selected=None, status="no_motion_feasible_candidate"),
                    {},
                    dict(endpoint_feasible_branch_count=2),
                )

            with patch.object(ui, "select_endpoints", side_effect=select), patch.object(ui, "PlanningScene") as scenes:
                with (
                    patch.object(
                        ui, "plan_nominal", side_effect=[CandidatePlanningFailure("approach", "invalid_goal"), {}]
                    ),
                    patch.object(ui, "export_timed_selection", side_effect=ValueError("export integration")) as export,
                ):
                    with self.assertRaisesRegex(ValueError, "export integration"):
                        app.prepare({}, Path(directory), lambda: False)
                    self.assertEqual(scenes.call_count, 2)
                    self.assertEqual(export.call_args.args[2]["selected"]["seed_index"], 1)
                for error in (ValueError("target identity"), RuntimeError("bug"), InterruptedError("cancel")):
                    with patch.object(ui, "plan_nominal", side_effect=error) as planning:
                        with self.assertRaises(type(error)):
                            app.prepare({}, Path(directory), lambda: False)
                        self.assertEqual(planning.call_count, 1)
                changed = []

                def stale_plan(*args, **kwargs):
                    changed.append(True)
                    return {}

                with (
                    patch.object(ui, "plan_nominal", side_effect=stale_plan),
                    patch.object(ui, "export_timed_selection") as export,
                ):
                    with self.assertRaises(InterruptedError):
                        app.prepare({}, Path(directory), lambda: bool(changed))
                    export.assert_not_called()


if __name__ == "__main__":
    unittest.main()
