"""Production WR-REF-NATIVE Lift objective and simulation handoff contracts."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.optimize._numdiff import approx_derivative

from ada_grasp_ctrl.dual_mpc.native_force import joint_solve
from ada_grasp_ctrl.pipeline.native_adaptive import NativeAdaptive
from test_mpc_contact_completion import episode, sample


class NativeLiftPostureTests(unittest.TestCase):
    def test_fixed_handoff_even_after_slip(self) -> None:
        for group in ("E", "A"):
            ep = episode()
            ep.native = NativeAdaptive(lift_posture_group=group)
            ep.info["controller"] = "load_adaptive"
            qd = np.linspace(0.0, 0.06, 7)
            q = qd + 0.02
            expected = (q if group == "E" else qd)[1:].copy()
            ep.step(1.0, q, qd, sample(), phase="squeeze")
            ref = ep.hand_posture_reference
            self.assertFalse(ref.flags.writeable)
            q[:] = qd[:] = 0
            slip = SimpleNamespace(key=1, fired=True, pending=[])
            self.assertTrue(ep.native.memory.decision(1.1, [slip], 1.0)["raised"])
            np.testing.assert_array_equal(ref, expected)
            ep.runner.grasp_ctrl.r_data["solver_diagnostics"].append(dict(accepted=True))
            result = dict(q_a=qd, cf=np.empty(0))
            with patch("ada_grasp_ctrl.pipeline.native_adaptive.joint_solve", return_value=(result, {})) as solve:
                for phase in ("lift", "lift", "hold", "place"):
                    ep.native.solve(ep, qd, q, [], np.zeros(3), qd, qd, phase, 7.0, {})
                    active = group == "E" and phase in ("lift", "place")
                    self.assertIs(solve.call_args.kwargs["measured_entry"], ref if active else None)

    def setUp(self) -> None:
        self.q = np.linspace(0.01, 0.25, 28)
        self.qd = self.q + 0.03
        self.ref = self.qd - 0.01
        self.entry = self.q[6:] + 0.04
        self.f = np.array([2.1, 0.05, -0.1, 1.3, 0.01, 0.03])
        # Deliberately distinguish J(q) from J(qd) and exercise tangential force columns.
        self.jf = np.zeros((6, 22))
        self.jf[:, :6] = np.diag(np.linspace(0.01, 0.06, 6))
        self.ja = np.zeros((6, 28))
        self.ja[:, 6:12] = self.jf[:, :6] * 0.8
        self.kp = np.linspace(6.0, 8.0, 22)

    def problem(self, entry: np.ndarray | None, phase: str = "lift", count: int = 2) -> tuple:
        """Capture the actual objective passed to SLSQP with a frozen contact model."""
        k = 3 * count
        contacts = [
            dict(contact_pos=np.zeros(3), contact_frame=np.eye(3), jaco_hf=self.jf[i : i + 3]) for i in range(0, k, 3)
        ]
        ctrl = Mock(mu=0.5, Kp_inv=np.diag(np.r_[np.ones(6), 1 / self.kp]))
        ctrl.robot.hand.base_name = "right_hand"
        ctrl.robot_adaptor.get_frame_jaco.return_value = np.eye(6, 28)
        ctrl.robot_adaptor.get_frame_pose.return_value = np.eye(4)
        ctrl.compute_grasp_matrix.return_value = np.zeros((6, k))
        ctrl._prepare_control_problem.return_value = SimpleNamespace(
            contact_jacobian=self.ja[:k],
            stiffness_jacobian=20 * self.ja[:k],
            contact_forces=self.f[:k],
            joint_limits=np.array([np.full(28, -2.0), np.full(28, 2.0)]),
            max_delta_qpos=np.full(28, 0.1),
        )
        ctrl._solve_control_problem.return_value = dict(dq_a=np.zeros(28), cf=self.f[:k])
        ctrl.r_data = {"solver_diagnostics": [{"accepted": True}]}
        _, audit = joint_solve(
            ctrl,
            self.qd,
            self.q,
            contacts,
            np.zeros(3),
            self.ref,
            self.qd,
            np.full(28, 0.001),
            phase,
            5.0,
            dict(z_limit_m=0.001),
            measured_entry=entry,
        )
        return ctrl._solve_control_problem.call_args.kwargs, audit

    def test_descent_matches_native_lift(self) -> None:
        lift, _ = self.problem(self.entry)
        descent, audit = self.problem(self.entry, phase="place")
        self.assertEqual(audit["wrench_origin"], "COM")
        self.assertEqual(audit["lift_posture_group"], "E")
        self.assertEqual(audit["grip_weight"], 1.0)
        np.testing.assert_allclose(audit["rigid_increment"][:6], self.ref[:6] - self.qd[:6])
        np.testing.assert_array_equal(audit["rigid_increment"][6:], 0)
        x = lift["initial_variables"]
        self.assertEqual(lift["objective"](x), descent["objective"](x))
        np.testing.assert_array_equal(lift["jacobian"](x), descent["jacobian"](x))
        self.assertEqual(len(lift["constraints"]), len(descent["constraints"]))
        for a, b in zip(lift["constraints"], descent["constraints"], strict=True):
            np.testing.assert_array_equal(a["fun"](x), b["fun"](x))

    def test_full_gradient_and_only_posture_changes(self) -> None:
        for count in (0, 1, 2):
            old, a = self.problem(None, count=count)
            new, e = self.problem(self.entry, count=count)
            self.assertEqual(old["bounds"], new["bounds"])
            np.testing.assert_array_equal(old["initial_variables"], new["initial_variables"])
            np.testing.assert_array_equal(e["position_weights"][6:], np.full(22, 100.0))
            np.testing.assert_array_equal(e["velocity_weights"], a["velocity_weights"])
            k = 3 * count
            mask = self.ja[:k, 6:].any(axis=0)
            np.testing.assert_array_equal(e["velocity_weights"][6:], np.where(mask, 100.0, 1.0))
            np.testing.assert_array_equal(a["position_weights"][6:], 0.01 * ~mask)
            x = new["initial_variables"] + np.linspace(-0.003, 0.02, 28 + k)
            for c, d in zip(old["constraints"], new["constraints"], strict=True):
                self.assertEqual(c["type"], d["type"])
                for key in ("fun", "jac"):
                    np.testing.assert_array_equal(c[key](x), d[key](x))
            delta = self.jf[:k].T @ (x[28:] - self.f[:k]) / self.kp
            actual = self.q[6:] + x[6:28] - delta - self.entry
            command = self.qd[6:] + x[6:28] - self.ref[6:]
            expected = 100 * (actual @ actual) - 0.01 * np.sum(command[~mask] ** 2)
            self.assertAlmostEqual(new["objective"](x) - old["objective"](x), expected, places=10)
            numeric = approx_derivative(new["objective"], x).ravel()
            np.testing.assert_allclose(new["jacobian"](x), numeric, atol=1e-6, rtol=1e-5)

    def test_squeeze_and_hold_keep_command_tracking(self) -> None:
        for phase, weight in (("squeeze", 1.0), ("hold", 0.01)):
            baseline, _ = self.problem(None, phase)
            other, audit = self.problem(self.entry, phase)
            self.assertNotIn("lift_posture_group", audit)
            np.testing.assert_array_equal(audit["position_weights"][6:], weight * ~self.ja[:, 6:].any(axis=0))
            x = baseline["initial_variables"] + 0.005
            for key in ("objective", "jacobian"):
                np.testing.assert_array_equal(baseline[key](x), other[key](x))


class DescentTests(unittest.TestCase):
    def test_command_handoff_and_original_endpoint(self) -> None:
        from ada_grasp_ctrl.pipeline.native_adaptive import descent_from_hold
        from scipy.spatial.transform import Rotation

        def fk(q, side):
            pose = np.eye(4)
            pose[:3, 3] = q[28:31]
            pose[:3, :3] = Rotation.from_rotvec(q[31:34]).as_matrix()
            return pose

        def ik(q, side, target):
            result = q.copy()
            result[28:31] = target[:3, 3]
            result[31:34] = Rotation.from_matrix(target[:3, :3]).as_rotvec()
            return result, {"accepted": True}

        robot = SimpleNamespace(fk=fk, solve_arm_ik=ik)
        q = np.zeros(56)
        q[30] = 0.21917
        q[34:] = 0.2
        goal = [0.003, 0.006, 0.11982, np.deg2rad(10), 0, 0]
        original = dict(
            arms={"right": {"positions_rad": goal + [0] * 22}},
            segment_durations_s=[0.1] * 55,
            stage_start_time=12.32,
            duration_s=5.5,
        )
        stage = descent_from_hold(robot, "right", q, original)
        np.testing.assert_array_equal(stage["arms"]["right"]["start_positions_rad"], q[28:])
        path = np.array([r["right"] for r in stage["waypoints_rad"]])
        np.testing.assert_allclose(path[:, 2], np.maximum(0.11982, 0.21917 - 0.002 * np.arange(1, 56)))
        np.testing.assert_array_equal(path[-1, :6], goal)
        np.testing.assert_allclose(path[19, 3], goal[3])
        np.testing.assert_allclose(path[:, 6:], 0.2)
        self.assertAlmostEqual(stage["duration_s"], 5.5)
