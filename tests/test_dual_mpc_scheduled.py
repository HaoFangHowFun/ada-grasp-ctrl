"""Scheduled MPC force, contact-model and world-pose differential contracts."""

from copy import deepcopy
from dataclasses import replace
import unittest

import numpy as np
from scipy.optimize._numdiff import approx_derivative
from scipy.spatial.transform import Rotation

from test_dual_mpc_core_isolation import runner, observation


def problem(stage, contacts=None, target=None):
    run = runner()
    core = run.grasp_ctrl
    contacts = deepcopy(list(observation().contacts)) if contacts is None else contacts
    target = np.zeros(7) if target is None else target
    context = core._prepare_control_problem(
        stage=stage,
        dt=0.1,
        current_qpos_a=np.zeros(7),
        current_qpos_f=np.zeros(7),
        target_qpos_f=target,
        contacts=contacts,
    )
    built = core._build_control_problem(
        policy="coordinated",
        context=context,
        stage=stage,
        dt=0.1,
        current_qpos_a=np.zeros(7),
        target_qpos_f=target,
        last_delta_qpos_a=np.full(7, 0.001),
        desired_sum_force=15.0,
        desired_forces=None,
        contacts=contacts,
        grasp_matrix=None,
        use_arm_motion=True,
    )
    return core, context, built


class ScheduledNumerics(unittest.TestCase):
    def test_pose_cache_owns_values_and_is_local_to_one_solve(self):
        from unittest.mock import patch

        core, context, built = problem(4, contacts=[])
        adaptor = core.robot_adaptor
        x = built.initial_variables.copy()
        x[:7] = 0.001
        with patch.object(adaptor, "compute_fk_a", wraps=adaptor.compute_fk_a) as fk:
            expected = built.objective(x)
            self.assertEqual(fk.call_count, 1)
            # Another kinematics consumer may mutate the adaptor between callbacks.
            adaptor.compute_fk_a(np.full(7, 0.02))
            gradient = built.jacobian(x)
            self.assertEqual(fk.call_count, 2)
            self.assertEqual(built.objective(x), expected)
            np.testing.assert_array_equal(built.jacobian(x), gradient)
            changed = x.copy()
            changed[0] += 0.001
            built.objective(changed)
            self.assertEqual(fk.call_count, 3)
            objective, _ = core._scheduled_objective(context, 4, 0.1, np.zeros(7), np.zeros(7), 15.0, None)
            objective(x)
            self.assertEqual(fk.call_count, 4)

    def test_constraints_stiffness_and_finger_guide(self):
        for stage in (3, 4):
            core, context, built = problem(stage)
            self.assertNotIn("force_magnitude", built.constraint_names)
            self.assertNotIn("increase_normal_force", built.constraint_names)
            self.assertIn("friction_cone", built.constraint_names)
            self.assertEqual("arm_doa" in built.constraint_names, stage == 3)
            self.assertEqual(bool(np.any(context.stiffness_jacobian[:, 0])), stage == 4)
            target = np.r_[0.0, np.ones(6)]
            _, _, guided = problem(stage, target=target)
            self.assertAlmostEqual(built.objective(built.initial_variables), guided.objective(built.initial_variables))
            for count in (0, 1, 2):
                _, _, varying = problem(stage, contacts=list(observation(count).contacts))
                self.assertTrue(np.isfinite(varying.objective(varying.initial_variables)))
                self.assertTrue(np.isfinite(varying.jacobian(varying.initial_variables)).all())

    def test_force_wrench_signs_and_independent_gradients(self):
        for stage in (3, 4):
            core, context, built = problem(stage)
            for normal in (2.0, 7.5, 10.0):
                for vertical in (-2.0, 0.0, 2.0):
                    x = built.initial_variables.copy()
                    x[:7] = np.linspace(-0.01, 0.01, 7)
                    x[7::3] = normal
                    x[9::3] = vertical
                    # Call the gradient first, with unrelated previous objective state.
                    built.objective(x + 0.001)
                    analytic = built.jacobian(x)
                    numeric = approx_derivative(lambda z: np.array([built.objective(z)]), x, abs_step=1e-7).ravel()
                    np.testing.assert_allclose(analytic, numeric, atol=1e-5, rtol=1e-5)
                    built.objective(x)
                    terms = core.scheduled_terms
                    self.assertAlmostEqual(terms["force"], 10 * (2 * normal - 15) ** 2)
                    self.assertAlmostEqual(terms["down"], 100 * min(0, 2 * vertical) ** 2 if stage == 4 else 0)
                    self.assertAlmostEqual(terms["wrench"], 0)

    def test_anisotropic_so3_gradient_at_nonzero_world_rotation(self):
        core, context, _ = problem(4, contacts=[])

        class RotatingPalm:
            def compute_fk_a(self, q):
                self.q = q.copy()

            compute_jaco_a = compute_fk_a

            def get_frame_pose(self, name):
                pose = np.eye(4)
                pose[:3, :3] = Rotation.from_euler("xyz", self.q[:3]).as_matrix()
                pose[:3, 3] = self.q[:3]
                return pose

            def get_frame_jaco(self, name, type):
                q = self.q.copy()
                base = Rotation.from_euler("xyz", q[:3])
                jac = np.zeros((6, 7))
                jac[:3, :3] = np.eye(3)
                jac[3:, :3] = approx_derivative(
                    lambda z: (Rotation.from_euler("xyz", z) * base.inv()).as_rotvec(), q[:3]
                )
                return jac

        core.robot_adaptor = RotatingPalm()
        context = replace(context, target_hand_base_orientation=Rotation.from_euler("xyz", [-0.2, 0.1, 0.4]))
        objective, gradient = core._scheduled_objective(context, 4, 0.1, np.zeros(7), np.zeros(7), 15.0, None)
        x = np.r_[[0.3, -0.4, 0.2], np.zeros(4)]
        np.testing.assert_allclose(
            gradient(x), approx_derivative(lambda z: np.array([objective(z)]), x).ravel(), rtol=1e-5, atol=1e-5
        )

    def test_real_slsqp_can_increase_and_decrease_force(self):
        for stage in (3, 4):
            for force in (2.0, 10.0):
                run = runner()
                core = run.grasp_ctrl
                contacts = deepcopy(list(observation(force=force).contacts))
                result = core.ctrl_opt(stage, 0.1, np.zeros(7), np.zeros(7), np.zeros(7), 15.0, np.zeros(7), contacts)
                self.assertTrue(np.isfinite(result["q_a"]).all())
                diagnostic = core.r_data["solver_diagnostics"][-1]
                self.assertTrue(diagnostic["accepted"], diagnostic)
                self.assertGreater(np.sign(15 - 2 * force) * result["dq_a"][1], 0)


class ScheduledLifecycle(unittest.TestCase):
    def test_grasp_complete_is_not_episode_complete_and_budget_is_native_only(self):
        from ada_grasp_ctrl.dual_mpc import Controller
        from ada_grasp_ctrl.pipeline.mpc_episode import Episode

        for full in (False, True):
            episode = Episode.__new__(Episode)
            episode.runner = run = runner()
            episode.controller = Controller("ours")
            episode.controller.reset(run)
            episode.side, episode.info = "right", {}
            episode.completion_mode, episode.pose_adjustment = "right_two", None
            episode.index = len(run.qpos_path)
            episode.completed = episode.grasp_complete = False
            episode.full_placement, episode.previous_command = full, None
            episode.last = np.zeros(7)
            original = episode.controller
            terminal = observation(force=8.0)
            for contact, finger in zip(terminal.contacts, ("thumb", "index")):
                contact["body1_name"] = f"right_{finger}_PP"
            result = episode.step(0.0, np.zeros(7), np.zeros(7), terminal)
            self.assertTrue(result["grasp_complete"])
            self.assertEqual(result["complete"], not full)
            if not full:
                continue
            episode.index = 1000  # Scheduled phases do not inherit the native budget.
            command = np.zeros(7)
            for phase in ("lift", "reorient", "transport", "preplace", "place", "settle"):
                result = episode.step(
                    1.0,
                    np.zeros(7),
                    command,
                    observation(force=8.0),
                    phase=phase,
                    reference=np.zeros(7),
                    reference_time=0.1,
                )
                self.assertFalse(result["complete"])
                self.assertEqual(result["diagnostics"]["desired_sum_force"], 15.0)
                self.assertEqual(result["diagnostics"]["stage"], 4 if phase in ("place", "settle") else 2)
                self.assertIs(episode.controller, original)
                command = np.asarray(result["command"])
            episode.finish_placement(3.0, command, np.zeros(7))
            self.assertTrue(episode.completed)
            self.assertEqual(episode.info["final_command"], command.tolist())

    def test_single_persistent_mock_worker_timed_stream_and_adaptive_release(self):
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        from ada_grasp_ctrl.ros_execution import mpc_adapter
        from ada_grasp_ctrl.pipeline.mpc_episode import settings
        from ada_grasp_ctrl.pipeline.mpc_handoff import carry_stages, release_stages
        from test_timed_trajectory import placement_packet
        from test_unified_publisher import PublicationTests

        class Worker:
            instances = []
            placement_failure = None

            def __init__(self, python, initialization, log, *, module):
                self.instances.append(self)
                self.plan = initialization["plan"]
                self.side = self.plan["plan_identity"]["active_arms"][0]
                self.pending, self.count, self.requests, self.closed = None, 0, [], False

            def submit_state(self, request):
                self.requests.append(deepcopy(request))
                self.pending, self.request = request["now"], request
                self.polls = 0

            def poll(self, **kwargs):
                if self.pending is None:
                    return None
                if self.request.get("operation") == "plan_retreat":
                    assert kwargs["timeout"] is None
                    self.polls += 1
                    # A 250 ms planning response is not a 100 ms MPC solve.
                    if self.polls < 25:
                        return None
                self.pending = None
                r = self.request
                if r.get("operation") == "plan_retreat":
                    from ada_grasp_ctrl.pipeline.mpc_episode import runtime_stage

                    original = next(s for s in self.plan["schedule"]["stages"] if s["phase"] == "retreat")
                    stage = runtime_stage(
                        original,
                        self.side,
                        np.asarray(r["goal"]),
                        np.asarray(r["goal"])[6:],
                        packet=self.plan,
                        limits=r["limits"],
                    )
                    return dict(
                        stages=[stage],
                        retreat_planning=dict(status="success", test_fixture=True),
                        request_id=r["request_id"],
                        operation=r["operation"],
                    )
                if "operation" in r:
                    builder = release_stages if r["operation"] == "validate_release" else carry_stages
                    return dict(
                        request_id=r["request_id"],
                        operation=r["operation"],
                        stages=builder(self.plan, self.side, r["goal"], r["limits"]),
                        carry_checked=dict(status="success", test_fixture=True),
                    )
                self.count += 1
                native = r["phase"] in ("grasp", "pregrasp", "squeeze")
                command = np.asarray(r["q_cmd"]).copy()
                if native:
                    command += 0.0001
                elif r["phase"] in ("lift", "transport"):
                    command[:6] = 123.0  # Must never overwrite the native-rate arm trajectory.
                    command[6:] += 0.00001
                else:
                    command[0] += 0.00001
                return dict(
                    request_id=r["request_id"],
                    operation="solve",
                    complete=False,
                    grasp_complete=self.count >= 4,
                    command=None if native and self.count >= 4 else command.tolist(),
                    diagnostics={},
                    computed_at=r["now"],
                    solve_duration_s=0.11 if self.placement_failure == "deadline" and r["phase"] == "place" else 0.001,
                )

            def close(self):
                self.closed = True

        real_driver = mpc_adapter.HardwareMPC

        def driver(packet, config, runtimes, log):
            log.path = Path("/tmp/scheduled_mock_unused.json")
            try:
                return real_driver(packet, config, runtimes, log)
            finally:
                del log.path

        for side in ("left", "right"):
            packet = placement_packet((side,))
            original = deepcopy(packet)
            config = dict(
                settings=settings({}, {"enabled": True}),
                python="unused",
                robot_snapshot="unused",
                package_share="unused",
                table_plane="unused",
            )
            with (
                patch.object(mpc_adapter, "MPCWorker", Worker),
                patch.object(mpc_adapter, "LiveFeed", return_value=SimpleNamespace(sample=lambda: (None, {}))),
                patch.object(mpc_adapter, "HardwareMPC", driver),
            ):
                from ada_grasp_ctrl.ros_execution.shared_hardware import KIND

                hardware = placement_packet((side,), rotated=True)
                self.assertIn("reorient", hardware["nominal_plan"]["execution_phases"])
                hardware.update(
                    environment="hardware",
                    kind=KIND,
                    operator_review_required=True,
                    source=dict(plan_path="fixture", references={"fixture": "0" * 64}),
                )
                for family in ("two", "three", "full"):
                    hardware["plan_identity"]["mode"] = "right_" + family
                    _, hw_result = PublicationTests().run_fake(
                        hardware, mpc_config=config, environment="hardware", validator=lambda *_: dict(status="success")
                    )
                    info = hw_result["mpc"]
                    self.assertEqual(
                        (info["active"], info["status"], info["side"], info["mode"], info["target_normal_force"]),
                        (True, "completed", side, side + "_" + family, 15),
                    )
                records, result = PublicationTests().run_fake(packet, mpc_config=config)
            worker = Worker.instances[-1]
            self.assertTrue(result["task_completed"], result)
            self.assertTrue(worker.closed)
            self.assertEqual(packet, original)
            phases = [r["phase"] for r in worker.requests if "phase" in r]
            self.assertIn("lift", phases)
            self.assertIn("transport", phases)
            self.assertIn("place", phases)
            self.assertIn("settle", phases)
            self.assertEqual(sum(r.get("operation") == "validate_carry" for r in worker.requests), 1)
            self.assertEqual(sum(r.get("operation") == "validate_release" for r in worker.requests), 1)
            self.assertEqual(sum(r.get("operation") == "plan_retreat" for r in worker.requests), 1)
            frames = [v for k, v in records if k == "paired_published"]
            self.assertTrue(all(f["command_dt_s"] <= 0.010001 for f in frames))
            completed = [v["phase"] for k, v in records if k == "stage_completed"]
            self.assertEqual(len(completed), len(set(completed)))
            settle_frames = [f for f in frames if f["phase"] == "settle"]
            settle = next(s for s in packet["schedule"]["stages"] if s["phase"] == "settle")
            self.assertGreaterEqual(
                settle_frames[-1]["monotonic_time"] - settle_frames[0]["stage_start_time"],
                settle["duration_s"] + settle["dwell_s"] - 1e-8,
            )
            release = [f for f in frames if f["phase"] in ("release_1", "release_2")]
            boundary = next(r["goal"] for r in worker.requests if r.get("operation") == "validate_release")
            for frame in release:
                np.testing.assert_array_equal(frame["reference"][side][:6], boundary[:6])
            request = next(r for r in worker.requests if r.get("operation") == "plan_retreat")
            pending = [f for f in release if f["monotonic_time"] >= request["now"]]
            self.assertGreaterEqual(len(pending), 25)
            for frame in pending:
                np.testing.assert_array_equal(frame["commands"][side], request["goal"])
            for phase in ("lift", "transport"):
                moving = [f["reference"][side][0] for f in frames if f["phase"] == phase]
                self.assertGreater(len(np.unique(moving)), 10)
                self.assertLess(max(np.abs(moving)), 1.0)
            Worker.placement_failure = "deadline"
            with (
                patch.object(mpc_adapter, "MPCWorker", Worker),
                patch.object(mpc_adapter, "LiveFeed", return_value=SimpleNamespace(sample=lambda: (None, {}))),
                patch.object(mpc_adapter, "HardwareMPC", driver),
            ):
                late_records, late_result = PublicationTests().run_fake(packet, mpc_config=config)
            self.assertTrue(late_result["task_completed"])
            self.assertTrue(any(k == "mpc_solve_timing" and v["outcome"] == "late_accepted" for k, v in late_records))
            self.assertTrue(Worker.instances[-1].closed)
            Worker.placement_failure = None


class ScheduledRealModels(unittest.TestCase):
    def test_left_and_right_world_palm_gradient_and_units(self):
        import torch  # noqa: F401
        from pathlib import Path
        from types import SimpleNamespace
        from ada_grasp_ctrl.robot_environment import DualArmModel
        from ada_grasp_ctrl.robot_environment.model import side_slice
        from ada_grasp_ctrl.pipeline.mpc_episode import Episode, settings
        from test_timed_trajectory import placement_packet

        snapshot = Path("output/dual_arm/phase1_20261111/commit_snapshot")
        if not snapshot.is_dir():
            self.skipTest("Local dual-arm snapshot unavailable")
        robot = DualArmModel.load(snapshot)
        scene = SimpleNamespace(robot=robot, sim=SimpleNamespace(model=robot.mj_model))
        for side in ("left", "right"):
            q = robot.home_configuration()
            episode = Episode(scene, placement_packet((side,)), settings({}, {"enabled": True}), q)
            core = episode.runner.grasp_ctrl
            current = q[side_slice(side)].copy()
            current[:6] += [0.2, -0.1, 0.2, 0.1, -0.2, 0.1]
            target = current.copy()
            target[:6] += [0.03, 0.04, -0.03, 0.02, 0.04, -0.05]
            context = core._prepare_control_problem(
                stage=4, dt=0.1, current_qpos_a=current, current_qpos_f=current, target_qpos_f=target, contacts=[]
            )
            objective, gradient = core._scheduled_objective(context, 4, 0.1, current, np.zeros(28), 15.0, None)
            x = np.r_[np.linspace(-0.02, 0.02, 6), np.zeros(22)]
            np.testing.assert_allclose(
                gradient(x), approx_derivative(lambda z: np.array([objective(z)]), x).ravel(), atol=1e-5, rtol=1e-5
            )
        core, _, _ = problem(3)
        contacts = list(observation().contacts)
        matrix = core.compute_grasp_matrix(contacts)
        forces = np.array([8.0, 0.2, 0.3, 6.0, -0.1, -0.2])
        world_force = sum(c["contact_frame"] @ f for c, f in zip(contacts, forces.reshape(-1, 3)))
        centroid = np.mean([c["contact_pos"] for c in contacts], axis=0)
        world_torque = sum(
            np.cross((c["contact_pos"] - centroid) * 100.0, c["contact_frame"] @ f)
            for c, f in zip(contacts, forces.reshape(-1, 3))
        )
        np.testing.assert_allclose(matrix @ forces, np.r_[world_force, world_torque])

    def test_new_stage_rejection_and_invalid_observation_contracts(self):
        from ada_grasp_ctrl.dual_mpc import Controller
        from ada_grasp_ctrl.errors import ControlSolveEpisodeAbort
        from test_dual_mpc_core_isolation import state

        for stage in (3, 4):
            for policy in ("apply_candidate", "hold_current", "fail_episode"):
                run = runner(
                    overrides=("task.control.command_solver.maxiter=1", f"task.control.solver_failure_policy={policy}")
                )
                control = Controller("ours")
                control.reset(run)
                obs = observation()
                if policy == "fail_episode":
                    with self.assertRaises(ControlSolveEpisodeAbort):
                        control.step(state(run, obs), obs, 0.1, timestamp=0.0, stage=stage)
                else:
                    result = control.step(state(run, obs), obs, 0.1, timestamp=0.0, stage=stage)
                    self.assertTrue(np.isfinite(result.target_qpos_a).all())
                    if policy == "hold_current":
                        np.testing.assert_array_equal(control.policy.last_delta_qpos_a, np.zeros(7))
                self.assertFalse(run.grasp_ctrl.r_data["solver_diagnostics"][-1]["accepted"])
                invalid = replace(obs, valid=False, errors=("unavailable",))
                with self.assertRaises(ValueError):
                    control.step(state(run, invalid), invalid, 0.1, timestamp=0.0, stage=stage)
