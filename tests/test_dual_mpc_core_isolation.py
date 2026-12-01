"""Real SLSQP regression of the isolated core using deterministic offline inputs."""

from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hydra import compose, initialize_config_module
import numpy as np
from omegaconf import OmegaConf

from ada_grasp_ctrl.contact import ContactObservation
from ada_grasp_ctrl.dual_mpc import Controller, GraspController, make_runner
from ada_grasp_ctrl.dual_mpc.config import load_config
from ada_grasp_ctrl.dual_mpc import grasp_controller as isolated_core
from ada_grasp_ctrl.dual_mpc import optimization as isolated_optimization
from ada_grasp_ctrl.errors import ControlSolveEpisodeAbort
from ada_grasp_ctrl.experiments.right_full_control import Controller as LegacyController
from ada_grasp_ctrl import optimization as legacy_optimization
from ada_grasp_ctrl.tasks.control_eval_func import optimized_runner as legacy_policy
from ada_grasp_ctrl.tasks.control_eval_func.episode_runner import EpisodeStep
from ada_grasp_ctrl.utils import grasp_controller as legacy_core


def baseline_config(overrides=()):
    """Compose the baseline's actual Hydra task and hand defaults."""
    with initialize_config_module(version_base="1.3", config_module="ada_grasp_ctrl.config"):
        return compose(config_name="base", overrides=["task=control_eval", "hand=dummy_arm_sharpa_right", *overrides])


class CartesianKinematics:
    """One translating arm and two Cartesian fingertips with exact FK/Jacobians.

    Only the robot is synthetic: stiffness, balance, objectives, constraints,
    SLSQP, diagnosis and policy decisions all execute the actual implementation.
    """

    doa2dof_matrix = np.eye(7)
    joint_limits_f = np.array([[-2.0] * 7, [2.0] * 7])

    def __init__(self):
        self.q = np.zeros(7)

    def compute_fk_f(self, q):
        self.q = np.asarray(q).copy()

    compute_fk_a = compute_fk_f
    compute_jaco_a = compute_fk_f

    def get_frame_pose(self, frame_name):
        pose = np.eye(4)
        pose[2, 3] = self.q[0]
        if frame_name != "palm":
            start = 1 if frame_name == "finger_left" else 4
            pose[:3, 3] += self.q[start : start + 3]
            pose[0, 3] += -0.03 if start == 1 else 0.03
        return pose

    def get_frame_jaco(self, frame_name, type="body"):
        jac = np.zeros((6, 7))
        jac[2, 0] = 1.0
        if frame_name != "palm":
            start = 1 if frame_name == "finger_left" else 4
            jac[:3, start : start + 3] = np.eye(3)
        return jac

    def _dof2doa(self, q):
        return np.asarray(q).copy()


def robot_fixture():
    return SimpleNamespace(
        n_doa=7,
        arm=SimpleNamespace(n_dof=1),
        hand=SimpleNamespace(n_dof=6, n_doa=6, base_name="palm"),
        doa_kp=np.array([100.0] + [7.5] * 6),
        doa_max_vel=np.full(7, 2.0),
    )


def paths():
    target = np.array([0.02, 0.01, 0.002, 0.003, -0.01, -0.002, -0.003])
    return np.linspace(np.zeros(7), target, 21)[1:], np.linspace(target, target * 1.1, 21)[1:]


def runner(isolated=True, overrides=()):
    robot, kin = robot_fixture(), CartesianKinematics()
    approach, squeeze = paths()
    if isolated:
        return make_runner(robot, kin, approach, squeeze, overrides=overrides)
    config = baseline_config(overrides)
    return SimpleNamespace(
        robot=robot,
        robot_adaptor=kin,
        grasp_ctrl=legacy_core.GraspController(config.task.control, robot, kin),
        evaluator=SimpleNamespace(configs=config, action_dt=0.1),
        path_approach=approach,
        path_squeeze=squeeze,
        qpos_path=np.concatenate([approach, squeeze]),
    )


def observation(count=2, force=2.0):
    kin = CartesianKinematics()
    contacts = []
    for name, rotation in (("finger_left", np.eye(3)), ("finger_right", np.diag([-1.0, -1.0, 1.0]))):
        contacts.append(
            dict(
                body1_name=name,
                body2_name="object",
                contact_pos=kin.get_frame_pose(name)[:3, 3],
                contact_pos_local=np.zeros((3, 1)),
                contact_frame=rotation,
                contact_frame_local=rotation,
                contact_force=np.array([force, 0.0, 0.0, 0.0, 0.0, 0.0]),
                normal_force=force,
                timestamp=0.0,
                source="synthetic_cartesian",
                hand_side="right",
                valid=True,
            )
        )
    return ContactObservation(0.0, tuple(contacts[:count]), "synthetic_cartesian")


def state(run, obs, index=0):
    forces = np.array([c["contact_force"][:3] for c in obs.contacts]).reshape(-1, 3)
    return EpisodeStep(
        index,
        min(index, 39),
        run.qpos_path[min(index, 39)],
        np.zeros(7),
        np.full(7, 1e-4),
        list(obs.contacts),
        np.full(7, np.nan),
        forces,
        float(forces[:, 0].sum()),
    )


class CoreIsolationTests(unittest.TestCase):
    def assert_nested_close(self, actual, expected):
        """Use the repository's retained numerical regression tolerances."""
        if isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key in expected:
                if key not in {"t_check_balance", "t_ctrl_opt"}:
                    self.assert_nested_close(actual[key], expected[key])
        elif isinstance(expected, (list, tuple)):
            self.assertEqual(len(actual), len(expected))
            for a, b in zip(actual, expected):
                self.assert_nested_close(a, b)
        elif isinstance(expected, (np.ndarray, float, np.floating)):
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
        else:
            self.assertEqual(actual, expected)

    def pair(self, overrides=()):
        runs = [runner(False, overrides), runner(True, overrides)]
        controls = [LegacyController("ours"), Controller("ours")]
        for control, run in zip(controls, runs):
            control.reset(run)
        return runs, controls

    def compare_step(self, runs, controls, obs, index):
        outputs = [
            c.step(state(r, deepcopy(obs), index), deepcopy(obs), 0.1, timestamp=0.0) for r, c in zip(runs, controls)
        ]
        self.assert_nested_close(outputs[1].target_qpos_a, outputs[0].target_qpos_a)
        self.assert_nested_close(outputs[1].diagnostics, outputs[0].diagnostics)
        self.assert_nested_close(runs[1].grasp_ctrl.r_data, runs[0].grasp_ctrl.r_data)
        self.assertEqual(runs[1].grasp_ctrl.solver_degraded, runs[0].grasp_ctrl.solver_degraded)
        return outputs[1]

    def test_effective_configuration_and_override_precedence(self):
        for overrides in (
            (),
            ("hand.controller.final_sum_force=12",),
            ("hand.controller.final_sum_force=12", "task.control.final_sum_force=9"),
            ("task.control.command_solver.maxiter=7", "task.control.free_stage_switch=false"),
        ):
            with self.subTest(overrides=overrides):
                original, isolated = baseline_config(overrides), load_config(overrides)
                self.assertEqual(
                    OmegaConf.to_container(original.task.control, resolve=True),
                    {
                        k: v
                        for k, v in OmegaConf.to_container(isolated.task.control, resolve=True).items()
                        if k != "scheduled_weights"
                    },
                )
                self.assertEqual(original.task.debug_viewer, isolated.task.debug_viewer)
        self.assertEqual(load_config().task.control.final_sum_force, 15.0)

    def test_grasp_squeeze_force_history_and_completion(self):
        runs, controls = self.pair()
        for c in controls:
            self.assertEqual(c.policy.stage, 1)
            self.assertEqual(c.policy.desired_sum_force, 0.2)
            self.assertEqual(c.max_steps(), 80)
        # Empty approach, single-contact Grasp, balanced Squeeze, switch back,
        # then force Stage 2 after the path and cap the force trajectory.
        cases = [(0, 0, 0.0, 1), (1, 1, 0.2, 1), (20, 2, 2.0, 2), (21, 1, 1.0, 1), (41, 1, 1.0, 2), (42, 2, 8.0, 2)]
        for index, count, force, stage in cases:
            with self.subTest(index=index):
                output = self.compare_step(runs, controls, observation(count, force), index)
                self.assertEqual(output.diagnostics["stage"], stage)
                diagnostic = runs[1].grasp_ctrl.r_data["solver_diagnostics"][-1]
                self.assertEqual(diagnostic["solver"], "control")
                self.assertTrue(diagnostic["accepted"], diagnostic)
                self.assertEqual(diagnostic["decision"], "apply_accepted")
        self.assertEqual(controls[1].policy.desired_sum_force, 15.2)
        for index, force, expected in ((39, 8.0, False), (40, 7.5, False), (40, 7.6, True)):
            for r, c in zip(runs, controls):
                self.assertEqual(c.should_stop(state(r, observation(2, force), index)), expected)
        controls[1].reset(runs[1])
        self.assertEqual(controls[1].diagnostics(), {})
        np.testing.assert_array_equal(controls[1].policy.last_delta_qpos_a, np.zeros(7))

    def test_first_step_squeeze_and_force_reference_options(self):
        for overrides in (
            (),
            ("task.control.desired_sum_force_as_traj=false",),
            ("task.control.use_desired_sum_force_ub=false",),
            ("task.control.free_stage_switch=false",),
        ):
            with self.subTest(overrides=overrides):
                runs, controls = self.pair(overrides)
                first = self.compare_step(runs, controls, observation(2, 0.05), 0)
                self.assertEqual(first.diagnostics["stage"], 2)
                expected = 0.85 if overrides == ("task.control.desired_sum_force_as_traj=false",) else 0.95
                self.assertAlmostEqual(first.diagnostics["desired_sum_force"], expected)
                self.compare_step(runs, controls, observation(1, 0.2), 1)
                self.compare_step(runs, controls, observation(2, 8.0), 2)

    def test_real_solver_rejection_decisions(self):
        for policy, decision in (
            ("apply_candidate", "apply_candidate"),
            ("hold_current", "hold_current"),
            ("fail_episode", "abort_episode"),
        ):
            with self.subTest(policy=policy):
                runs, controls = self.pair(
                    (
                        "task.control.command_solver.maxiter=1",
                        f"task.control.solver_failure_policy={policy}",
                    )
                )
                obs = observation(0)
                if policy == "fail_episode":
                    for r, c in zip(runs, controls):
                        with self.assertRaises(ControlSolveEpisodeAbort):
                            c.step(state(r, obs, 10), obs, 0.1, timestamp=0.0)
                    self.assert_nested_close(runs[1].grasp_ctrl.r_data, runs[0].grasp_ctrl.r_data)
                else:
                    output = self.compare_step(runs, controls, obs, 10)
                    if policy == "hold_current":
                        np.testing.assert_array_equal(output.target_qpos_a, np.full(7, 1e-4))
                        np.testing.assert_array_equal(controls[1].policy.last_delta_qpos_a, np.zeros(7))
                for r in runs:
                    diagnostic = r.grasp_ctrl.r_data["solver_diagnostics"][-1]
                    self.assertFalse(diagnostic["accepted"])
                    self.assertEqual(diagnostic["decision"], decision)
                    self.assertTrue(r.grasp_ctrl.solver_degraded)

    def test_runtime_is_independent_of_original_symbols_and_config(self):
        expected_runner = runner()
        expected = Controller("ours")
        expected.reset(expected_runner)
        obs = observation()
        output = expected.step(state(expected_runner, deepcopy(obs)), deepcopy(obs), 0.1, timestamp=0.0)
        original_config = baseline_config()
        original_config.task.control.final_sum_force = 999.0
        with ExitStack() as stack:
            for owner, symbol in (
                (legacy_core.GraspController, "__init__"),
                (legacy_core.GraspController, "ctrl_opt"),
                (legacy_policy._CoordinatedWrenchPolicy, "initialize"),
                (legacy_policy._CoordinatedWrenchPolicy, "control"),
                (LegacyController, "__init__"),
            ):
                stack.enter_context(patch.object(owner, symbol, side_effect=AssertionError("research dependency")))
            for symbol in (
                "solve_linear_system",
                "friction_cone_slack",
                "friction_cone_jacobian",
                "diagnose_slsqp_result",
                "select_control_solution",
            ):
                for owner in (legacy_core, legacy_optimization):
                    stack.enter_context(patch.object(owner, symbol, side_effect=AssertionError("research helper")))
            run = runner()
            control = Controller("ours")
            control.reset(run)
            actual = control.step(state(run, deepcopy(obs)), deepcopy(obs), 0.1, timestamp=0.0)
        self.assertIs(type(run.grasp_ctrl), GraspController)
        self.assertEqual(type(control.policy).__module__, "ada_grasp_ctrl.dual_mpc.policy")
        self.assertIs(isolated_core.select_control_solution, isolated_optimization.select_control_solution)
        self.assertIsNot(isolated_core.select_control_solution, legacy_optimization.select_control_solution)
        self.assertEqual(run.grasp_ctrl.final_sum_force, 15.0)
        self.assert_nested_close(actual.target_qpos_a, output.target_qpos_a)
        self.assert_nested_close(actual.diagnostics, output.diagnostics)
        self.assert_nested_close(run.grasp_ctrl.r_data, expected_runner.grasp_ctrl.r_data)
        run.evaluator.configs.task.control.final_sum_force = 123.0
        self.assertEqual(load_config().task.control.final_sum_force, 15.0)

    def test_observation_failure_and_timestep_contract(self):
        runs, controls = self.pair()
        for r, c in zip(runs, controls):
            obs = replace(observation(), valid=False, errors=("unavailable",))
            with self.assertRaises(ValueError):
                c.step(state(r, obs), obs, 0.1, timestamp=0.0)
            with self.assertRaises(ValueError):
                c.step(state(r, obs), obs, 0.2, timestamp=0.0)
            self.assertEqual(r.grasp_ctrl.r_data["solver_diagnostics"], [])


if __name__ == "__main__":
    unittest.main()
