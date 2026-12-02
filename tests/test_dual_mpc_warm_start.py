"""Stage 4 seed identity, lifecycle and unchanged optimization contracts."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from ada_grasp_ctrl.dual_mpc import Controller, grasp_controller as module
from ada_grasp_ctrl.errors import ControlSolveEpisodeAbort
from test_dual_mpc_core_isolation import observation, runner

FLAG = "task.control.scheduled_weights.placement_warm_start="


def contacts():
    rows = deepcopy(list(observation().contacts))
    for i, row in enumerate(rows):
        row.update(source="mujoco", geom_ids=[i, 10], contact_id=i)
    return rows


def solve(core, rows=None, stage=4):
    return core.ctrl_opt(
        stage,
        0.1,
        np.zeros(7),
        np.zeros(7),
        np.zeros(7),
        15.0,
        np.zeros(7),
        contacts() if rows is None else deepcopy(rows),
    )


def problem(core, rows):
    context = core._prepare_control_problem(
        stage=4,
        dt=0.1,
        current_qpos_a=np.zeros(7),
        current_qpos_f=np.zeros(7),
        target_qpos_f=np.zeros(7),
        contacts=deepcopy(rows),
    )
    return core._build_control_problem(
        policy="coordinated",
        context=context,
        stage=4,
        dt=0.1,
        current_qpos_a=np.zeros(7),
        target_qpos_f=np.zeros(7),
        last_delta_qpos_a=np.zeros(7),
        desired_sum_force=15.0,
        desired_forces=None,
        contacts=rows,
        grasp_matrix=None,
        use_arm_motion=True,
    )


class WarmStartTests(unittest.TestCase):
    def setUp(self):
        self.run = runner(overrides=[FLAG + "true"])
        self.core = self.run.grasp_ctrl

    def test_first_cold_then_accepted_solution_copy_and_index_is_not_identity(self):
        with patch.object(module, "minimize", wraps=module.minimize) as optimizer:
            result = solve(self.core)
            self.assertFalse(self.core.r_data["solver_diagnostics"][-1]["warm_start"]["used"])
            np.testing.assert_array_equal(optimizer.call_args.kwargs["x0"][:7], 0)
            saved = self.core._placement_warm["x"].copy()
            result["dq_a"][:] = 99
            np.testing.assert_array_equal(self.core._placement_warm["x"], saved)
            rows = contacts()
            for row in rows:
                row["contact_id"] += 100  # The array index may change for the same geometry pair.
            solve(self.core, rows)
            np.testing.assert_array_equal(optimizer.call_args.kwargs["x0"], saved)
            self.assertTrue(self.core.r_data["solver_diagnostics"][-1]["warm_start"]["used"])
            self.assertEqual(optimizer.call_count, 2)

    def test_guess_projection_does_not_touch_cached_solution_or_problem(self):
        solve(self.core)
        self.core._placement_warm["x"][:] = 1000
        built = problem(self.core, contacts())
        cold = built.initial_variables.copy()
        seed, _, diagnostic = self.core._placement_initial_guess(built, contacts(), 7, self.core._placement_warm)
        np.testing.assert_array_equal(seed, np.array(built.bounds)[:, 1])
        np.testing.assert_array_equal(self.core._placement_warm["x"], 1000)
        np.testing.assert_array_equal(built.initial_variables, cold)
        self.assertTrue(diagnostic["used"])

    def test_changed_basis_transports_world_force(self):
        solve(self.core)
        previous = deepcopy(self.core._placement_warm)
        rows = contacts()
        rotation = Rotation.from_rotvec([0.3, 0.0, 0.0]).as_matrix()
        for row in rows:
            row["contact_frame"] = row["contact_frame"] @ rotation
        built = problem(self.core, contacts())
        seed, _, diagnostic = self.core._placement_initial_guess(built, rows, 7, previous)
        self.assertTrue(diagnostic["used"])
        np.testing.assert_allclose(
            np.einsum("nij,nj->ni", [r["contact_frame"] for r in rows], seed[7:].reshape(-1, 3)),
            previous["world_forces"],
            atol=1e-12,
        )
        bad = deepcopy(rows)
        bad[0]["contact_frame"] = np.zeros((3, 3))
        seed, metadata, diagnostic = self.core._placement_initial_guess(built, bad, 7, previous)
        self.assertIsNone(metadata)
        self.assertEqual(diagnostic["reason"], "invalid_basis")
        np.testing.assert_array_equal(seed, built.initial_variables)

    def test_contact_changes_and_ambiguous_or_missing_identity_start_cold(self):
        solve(self.core)
        saved = deepcopy(self.core._placement_warm)
        original = contacts()
        added = deepcopy(original) + [deepcopy(original[0])]
        added[-1]["geom_ids"] = [20, 10]
        missing = deepcopy(original)
        missing[0].pop("geom_ids")
        side = deepcopy(original)
        for row in side:
            row["hand_side"] = "left"
        for rows, reason in (
            (original[::-1], "contacts_changed"),
            (original[:1], "contacts_changed"),
            (added, "contacts_changed"),
            ([original[0]] * 2, "ambiguous_identity"),
            (missing, "unavailable_identity"),
            (side, "contacts_changed"),
        ):
            with self.subTest(reason=reason):
                built = problem(self.core, rows)
                seed, _, diagnostic = self.core._placement_initial_guess(built, rows, 7, saved)
                self.assertEqual(diagnostic["reason"], reason)
                np.testing.assert_array_equal(seed, built.initial_variables)

    def test_invalid_cache_and_model_change(self):
        solve(self.core)
        previous = deepcopy(self.core._placement_warm)
        built = problem(self.core, contacts())
        for value in (np.full(13, np.nan), np.zeros(12), "bad"):
            invalid = {**previous, "x": value}
            seed, _, diagnostic = self.core._placement_initial_guess(built, contacts(), 7, invalid)
            self.assertEqual(diagnostic["reason"], "invalid_cache")
            np.testing.assert_array_equal(seed, built.initial_variables)
        self.core.robot_adaptor.robot_model = object()
        _, _, diagnostic = self.core._placement_initial_guess(built, contacts(), 7, previous)
        self.assertEqual(diagnostic["reason"], "model_changed")

    def test_zero_contacts_stage_exit_reset_and_episode_isolation(self):
        solve(self.core)
        solve(self.core, [])
        self.assertIsNone(self.core._placement_warm)
        self.assertEqual(self.core.r_data["solver_diagnostics"][-1]["warm_start"]["reason"], "no_contacts")
        solve(self.core)
        for stage in (1, 2, 3):
            solve(self.core, stage=stage)
            self.assertIsNone(self.core._placement_warm)
            solve(self.core)
            self.assertFalse(self.core.r_data["solver_diagnostics"][-1]["warm_start"]["used"])
        Controller("ours").reset(self.run)
        self.assertIsNone(self.core._placement_warm)
        solve(self.core)
        other = runner(overrides=[FLAG + "true"]).grasp_ctrl
        self.assertIsNone(other._placement_warm)
        from ada_grasp_ctrl.pipeline.mpc_episode import Episode

        episode = Episode.__new__(Episode)
        episode.runner, episode.info = self.run, {}
        episode.hand_posture_reference = None
        episode.finish_placement(1.0, np.zeros(7), np.zeros(7))
        self.assertIsNone(self.core._placement_warm)

    def test_rejected_solve_never_retries_and_invalidates_even_abort(self):
        for policy in ("apply_candidate", "hold_current", "fail_episode"):
            core = runner(overrides=[FLAG + "true", f"task.control.solver_failure_policy={policy}"]).grasp_ctrl
            solve(core)
            original = module.minimize

            def reject(*args, **kwargs):
                result = original(*args, **kwargs)
                result.success = False
                return result

            with patch.object(module, "minimize", side_effect=reject) as optimizer:
                if policy == "fail_episode":
                    with self.assertRaises(ControlSolveEpisodeAbort):
                        solve(core)
                else:
                    solve(core)
                self.assertEqual(optimizer.call_count, 1)
            self.assertIsNone(core._placement_warm)
            solve(core)
            self.assertFalse(core.r_data["solver_diagnostics"][-1]["warm_start"]["used"])

    def test_degraded_preparation_invalidates_seed_without_latching_future_steps(self):
        solve(self.core)
        prepare = self.core._prepare_control_problem

        def degraded(**kwargs):
            context = prepare(**kwargs)
            self.core._record_solver_diagnostic("linear:test", {"accepted": False})
            return context

        with patch.object(self.core, "_prepare_control_problem", side_effect=degraded):
            solve(self.core)
        self.assertTrue(self.core.r_data["solver_diagnostics"][-1]["accepted"])
        self.assertIsNone(self.core._placement_warm)
        solve(self.core)
        self.assertFalse(self.core.r_data["solver_diagnostics"][-1]["warm_start"]["used"])
        solve(self.core)
        self.assertTrue(self.core.r_data["solver_diagnostics"][-1]["warm_start"]["used"])

    def test_disabled_exact_cold_path_and_unchanged_objective_constraints(self):
        cold = runner(overrides=[FLAG + "false"]).grasp_ctrl
        rows = contacts()
        a, b = problem(cold, rows), problem(self.core, rows)
        x = a.initial_variables + 0.001
        self.assertEqual(a.objective(x), b.objective(x))
        np.testing.assert_array_equal(a.jacobian(x), b.jacobian(x))
        self.assertEqual(a.bounds, b.bounds)
        self.assertEqual(a.constraint_names, b.constraint_names)
        for ca, cb in zip(a.constraints, b.constraints):
            for key in ("fun", "jac"):
                np.testing.assert_array_equal(ca[key](x), cb[key](x))
        for stage in (1, 2, 3, 4):
            expected = solve(cold, stage=stage)
            actual = solve(self.core, stage=stage)
            for key in expected:
                np.testing.assert_array_equal(expected[key], actual[key])
        with patch.object(module, "minimize", wraps=module.minimize) as optimizer:
            solve(cold)
            np.testing.assert_array_equal(optimizer.call_args.kwargs["x0"], a.initial_variables)
        self.assertIsNone(cold._placement_warm)

    def test_tactile_single_point_session_identity(self):
        rows = contacts()
        for i, row in enumerate(rows):
            row.update(
                source="tactile_replay_point_contact",
                provenance=dict(observation=dict(finger=str(i), session_id="session", contact_count=1)),
            )
        solve(self.core, rows)
        solve(self.core, rows)
        self.assertTrue(self.core.r_data["solver_diagnostics"][-1]["warm_start"]["used"])
        rows[0]["provenance"]["observation"]["session_id"] = "new-session"
        solve(self.core, rows)
        self.assertFalse(self.core.r_data["solver_diagnostics"][-1]["warm_start"]["used"])
