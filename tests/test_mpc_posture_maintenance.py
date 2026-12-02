"""Fixed applied grasp reference, all-joint costs and unchanged force problems."""

from copy import deepcopy
from dataclasses import replace
import unittest

import numpy as np
from scipy.optimize._numdiff import approx_derivative
from scipy.spatial.transform import Rotation

from test_dual_mpc_core_isolation import runner, observation
from test_mpc_contact_completion import episode, sample


def build(stage, count, hold=None, *, mapping=None, extended=False):
    run = runner()
    core = run.grasp_ctrl
    if mapping is not None:
        run.robot_adaptor.doa2dof_matrix = mapping
    contacts = deepcopy(list(observation(count).contacts))
    target = np.linspace(-0.08, 0.15, 7)
    context = core._prepare_control_problem(
        stage=stage,
        dt=0.1,
        current_qpos_a=np.zeros(7),
        current_qpos_f=np.zeros(7),
        target_qpos_f=target,
        contacts=contacts,
    )
    problem = core._build_control_problem(
        policy="coordinated",
        context=context,
        stage=stage,
        dt=0.1,
        current_qpos_a=np.zeros(7),
        target_qpos_f=target,
        last_delta_qpos_a=np.linspace(-0.002, 0.003, 7),
        desired_sum_force=15.0,
        desired_forces=None,
        contacts=contacts,
        grasp_matrix=None,
        use_arm_motion=True,
        extended_stage2=extended,
        hand_posture_reference=hold,
    )
    return core, context, problem


class PostureCosts(unittest.TestCase):
    def test_additive_cost_gradient_and_constraints_for_every_joint_and_contact_state(self):
        for stage in (2, 4):
            for count in (2, 1, 0, 1):  # Includes a formerly contacting finger and recontact.
                for mapped in (False, True):
                    mapping = np.eye(7)
                    if mapped:
                        mapping[2, 1] = 0.3
                        mapping[4, 4] = 0.7
                    hold = np.linspace(-0.09, 0.12, 6)
                    core, context, old = build(stage, count, mapping=mapping, extended=stage == 2)
                    _, _, new = build(stage, count, hold, mapping=mapping, extended=stage == 2)
                    weight = core._require_parameters().objective_weights.hand_joint_position
                    self.assertGreater(weight, 0)
                    self.assertEqual(old.bounds, new.bounds)
                    self.assertEqual(old.constraint_names, new.constraint_names)
                    self.assertEqual("force_magnitude" in new.constraint_names, stage == 2 and count > 0)
                    for joint in range(7):
                        x = old.initial_variables.copy()
                        x[1:7] = np.linalg.solve(mapping[1:, 1:], hold)
                        x[joint] += 0.01
                        error = mapping[1:] @ x[:7] - hold
                        expected = weight * (error @ error)
                        self.assertAlmostEqual(new.objective(x) - old.objective(x), expected, places=9)
                        old.objective(x)
                        old_gradient = old.jacobian(x)
                        new.objective(x)
                        new_gradient = new.jacobian(x)
                        delta = np.r_[2 * weight * mapping[1:].T @ error, np.zeros(3 * count)]
                        np.testing.assert_allclose(new_gradient - old_gradient, delta, atol=1e-9)
                        if joint == 0:
                            self.assertAlmostEqual(expected, 0.0)
                        else:
                            self.assertGreater(expected, 0.0)
                        for a, b in zip(old.constraints, new.constraints):
                            np.testing.assert_array_equal(a["fun"](x), b["fun"](x))
                            np.testing.assert_array_equal(a["jac"](x), b["jac"](x))
                    new.objective(x)
                    analytic = new.jacobian(x)
                    numeric = approx_derivative(lambda z: np.array([new.objective(z)]), x, abs_step=1e-7).ravel()
                    np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-5)

    def test_native_and_legacy_stages_ignore_optional_hold(self):
        for stage in (1, 2, 3):
            _, _, old = build(stage, 2)
            _, _, new = build(stage, 2, np.ones(6))
            x = old.initial_variables + 0.001
            self.assertEqual(old.objective(x), new.objective(x))
            np.testing.assert_array_equal(old.jacobian(x), new.jacobian(x))

    def test_stage4_nonzero_rotation_contacts_and_reported_terms(self):
        core, context, _ = build(4, 2)

        class Palm:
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

        core.robot_adaptor = Palm()
        context = replace(
            context,
            target_hand_base_position=np.array([0.1, -0.2, 0.3]),
            target_hand_base_orientation=Rotation.from_euler("xyz", [-0.2, 0.1, 0.4]),
        )
        matrix = core.compute_grasp_matrix(list(observation().contacts))
        old, old_gradient = core._scheduled_objective(context, 4, 0.1, np.zeros(7), np.zeros(7), 15.0, matrix)
        new, gradient = core._scheduled_objective(
            context, 4, 0.1, np.zeros(7), np.zeros(7), 15.0, matrix, hand_posture_reference=np.full(6, 0.1)
        )
        x = np.r_[[0.3, -0.4, 0.2], np.full(4, 0.02), [7.0, 0.2, -0.4, 8.0, -0.1, -0.3]]
        old(x)
        original_terms = core.scheduled_terms.copy()
        analytic = gradient(x)  # Scheduled gradient does not depend on a previous evaluation.
        np.testing.assert_allclose(
            analytic, approx_derivative(lambda z: np.array([new(z)]), x).ravel(), rtol=1e-5, atol=1e-5
        )
        new(x)
        terms = core.scheduled_terms.copy()
        self.assertGreater(terms.pop("hand_posture"), 0)
        self.assertEqual(terms, original_terms)
        np.testing.assert_array_equal(analytic[7:], old_gradient(x)[7:])


class PostureLifecycle(unittest.TestCase):
    def test_actual_sharpa_all_22_joints_and_fresh_episode(self):
        import torch  # noqa: F401  Torch must precede Pinocchio.
        from types import SimpleNamespace
        from ada_grasp_ctrl.paths import project_root
        from ada_grasp_ctrl.robot_environment import DualArmModel
        from ada_grasp_ctrl.pipeline.mpc_episode import Episode, settings
        from test_timed_trajectory import placement_packet

        snapshot = project_root() / "output/dual_arm/phase1_20261111/commit_snapshot"
        if not snapshot.is_dir():
            self.skipTest("Local dual-arm snapshot unavailable")
        robot = DualArmModel.load(snapshot)
        scene = SimpleNamespace(robot=robot, sim=SimpleNamespace(model=robot.mj_model))
        plan = placement_packet(("left",))
        plan["execution_mode"] = "left_full"
        requested = settings({}, {"enabled": True})
        q56 = robot.home_configuration()
        e = Episode(scene, plan, requested, q56)
        self.assertIsNone(e.hand_posture_reference)
        q = q56[:28].copy()
        e.index = e.controller.max_steps()
        e.step(0.0, q, q, sample(()))
        self.assertEqual(e.hand_posture_reference.shape, (22,))
        np.testing.assert_array_equal(e.hand_posture_reference, q[6:])
        core = e.runner.grasp_ctrl
        for stage in (2, 4):
            context = core._prepare_control_problem(
                stage=stage, dt=0.1, current_qpos_a=q, current_qpos_f=q, target_qpos_f=q, contacts=[]
            )
            problems = [
                core._build_control_problem(
                    policy="coordinated",
                    context=context,
                    stage=stage,
                    dt=0.1,
                    current_qpos_a=q,
                    target_qpos_f=q,
                    last_delta_qpos_a=np.zeros(28),
                    desired_sum_force=15.0,
                    desired_forces=None,
                    contacts=[],
                    grasp_matrix=None,
                    use_arm_motion=True,
                    extended_stage2=stage == 2,
                    hand_posture_reference=hold,
                )
                for hold in (None, e.hand_posture_reference)
            ]
            old, new = problems
            weight = core._require_parameters().objective_weights.hand_joint_position
            for joint in range(28):
                x = np.zeros(28)
                x[joint] = 0.01
                self.assertAlmostEqual(new.objective(x) - old.objective(x), weight * 0.01**2 if joint >= 6 else 0.0)
                delta = new.jacobian(x) - old.jacobian(x)
                expected = np.zeros(28)
                if joint >= 6:
                    expected[joint] = 2 * weight * 0.01
                np.testing.assert_allclose(delta, expected, atol=1e-10)
        other = Episode(scene, plan, requested, q56)
        self.assertIsNone(other.hand_posture_reference)

    def test_capture_applied_not_measured_or_pending_immutable_until_release(self):
        for timeout in (False, True):
            e = episode()
            e.hand_posture_reference = None
            e.index = e.controller.max_steps() if timeout else len(e.runner.qpos_path)
            applied = np.linspace(0.01, 0.07, 7)
            measured = applied + 0.2
            e.last = applied + 0.4  # Pending proposal must not become the reference.
            mapping = np.eye(7)
            mapping[2, 1] = 0.3
            e.runner.robot_adaptor.doa2dof_matrix = mapping
            original = applied.copy()
            end = e.step(2.0, measured, applied, sample(()) if timeout else sample())
            self.assertEqual(end["diagnostics"]["termination"], "native_timeout_lift" if timeout else "native_complete")
            hold = e.hand_posture_reference
            np.testing.assert_array_equal(hold, (mapping @ original)[1:])
            self.assertFalse(hold.flags.writeable)
            self.assertFalse(np.shares_memory(hold, applied))
            applied[:] = -0.2
            for index, phase in enumerate(("lift", "lift", "reorient", "transport", "preplace", "place", "settle")):
                nominal = np.full(7, 0.02 * index)
                e.step(3.0 + index, measured, applied, sample(()), phase=phase, reference=nominal)
                args = e.controller.step.call_args
                self.assertIs(args.kwargs["hand_posture_reference"], hold)
                np.testing.assert_array_equal(args.args[0].target_qpos_f, nominal)
                np.testing.assert_array_equal(hold, (mapping @ original)[1:])
            e.finish_placement(10.0, applied, measured)
            self.assertIsNone(e.hand_posture_reference)
            e.controller.step.reset_mock()
            e.step(11.0, measured, applied, sample(()), phase="release")
            e.controller.step.assert_not_called()
            other = episode()
            other.hand_posture_reference = None
            self.assertIsNone(other.hand_posture_reference)

    def test_hardware_and_grasp_only_do_not_capture(self):
        for hardware, full in ((True, True), (True, False), (False, False)):
            e = episode(full=full)
            e.hand_posture_reference = None
            e.step(0.0, np.zeros(7), np.ones(7), sample(), hardware=hardware)
            self.assertIsNone(e.hand_posture_reference)
            self.assertNotIn("hand_posture_capture", e.info)
            if full:
                e.step(1.0, np.zeros(7), np.ones(7), sample(), hardware=True, phase="place", reference=np.zeros(7))
                self.assertIsNone(e.controller.step.call_args.kwargs["hand_posture_reference"])


if __name__ == "__main__":
    unittest.main()
