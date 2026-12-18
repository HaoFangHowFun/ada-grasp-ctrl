"""Regression contracts for the opt-in support latch, solve and measured gate."""

from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from ada_grasp_ctrl.dual_mpc.load_adaptive import quadratic
from ada_grasp_ctrl.pipeline.load_feedback import Feedback, Track
from ada_grasp_ctrl.pipeline.me231a_v6 import latch, schedule, wrist_bounds


def trial(active: bool = True) -> Feedback:
    """Return an isolated feedback state without constructing a scene."""
    t = Feedback.__new__(Feedback)
    t.options = dict(
        align_s=1.0,
        ramp_s=1.0,
        timeout_s=2.0,
        release_n=1.0,
        v6="H10" if active else "N10",
        grip_weight=0.002,
        finger_end_factor=0.1,
    )
    t.meta = dict(active_hold=active)
    t.grip = 34.0
    t.support = True
    t.initial_grip = None
    return t


class V6Tests(unittest.TestCase):
    def test_single_latch_chatter_and_boundary(self):
        t = trial()
        t.side = "right"
        t.block = slice(28)
        t.obj = 0
        t.tracks = [Track(1, (), np.zeros(3), retained=5, until=10, pending=[{}])]
        t.table = 2.0
        t.last = []
        q = np.arange(28, dtype=float)
        t.sim = SimpleNamespace(
            model=SimpleNamespace(body=lambda obj: SimpleNamespace(jntadr=[0]), jnt_qposadr=[0]),
            robot=SimpleNamespace(fk=lambda q, side: np.eye(4)),
            configuration=lambda: q,
            targets=q,
            data=SimpleNamespace(time=3.0, qpos=np.zeros(7)),
        )
        e = SimpleNamespace(trial=t, mpc_target=q)
        latch(e, q)
        self.assertIsNone(e.mpc_target)
        self.assertEqual(t.tracks[0].reference(3, True), 0)
        t.grip = 2.0
        t.sim.data.time += 0.4
        t.support = False
        self.assertFalse(t.release_done(0.4))
        t.support = True
        latch(e, q + 1)
        self.assertEqual(t.meta["support_s"], 3.0)
        np.testing.assert_array_equal(t.frozen, q)
        for time, alpha, weight in [
            (0, 0, "B4"),
            (0.999, 0, "B4"),
            (1, 0, "B1"),
            (1.5, 0.5, "B1"),
            (2, 1, "B1"),
            (3, 1, "B1"),
        ]:
            a, opts = schedule(t, time)
            self.assertEqual((a, opts["v4"]), (alpha, weight))
            cost = t.unloading_cost(time)
            self.assertAlmostEqual(cost["grip_target"], 34 * (1 - a))
            self.assertAlmostEqual(cost["finger_factor"], 1 - 0.9 * a)
        self.assertEqual(t.meta["first_ramp_elapsed_s"], 1)

    def test_no_hold_only_latches_at_ramp(self):
        t = trial(False)
        self.assertEqual(t.unloading_cost(0.988), {})
        t.grip = 9
        self.assertAlmostEqual(t.unloading_cost(1.088)["grip_target"], 9 * 0.912)
        t.grip = 1
        self.assertAlmostEqual(t.unloading_cost(1.5)["grip_target"], 4.5)

    def test_strict_gate_and_timeout(self):
        t = trial()
        t.grip = 0.99
        self.assertFalse(t.release_done(1.99))
        self.assertEqual(t.meta["legacy_gate_elapsed_s"], 1.99)
        t.grip = 1.0
        self.assertFalse(t.release_done(2.0))
        t.grip = 0.5
        t.support = False
        self.assertFalse(t.release_done(2.1))
        with self.assertRaises(TimeoutError):
            t.release_done(4.0)
        t.support = True
        self.assertTrue(t.release_done(2.2))

    def test_grip_gradient(self):
        rng = np.random.default_rng(45)
        u = rng.normal(size=28)
        args = (
            np.eye(28),
            u,
            rng.normal(size=(6, 9)),
            np.arange(6),
            rng.normal(size=(9, 28)),
            rng.normal(size=9),
            np.zeros(28),
            u,
            np.eye(28),
        )
        obj, grad = quadratic(*args, 35.0, 0.002)
        base, dbase = quadratic(*args)
        fd = np.array([(obj(u + h) - obj(u - h) - base(u + h) + base(u - h)) / 2e-5 for h in np.eye(28) * 1e-5])
        np.testing.assert_allclose(grad(u) - dbase(u), fd, rtol=1e-5, atol=1e-6)

    def test_absolute_wrist_fk_and_derivative(self):
        class Wrist:
            def compute_fk_a(self, q):
                self.q = q

            compute_jaco_a = compute_fk_a

            def get_frame_pose(self, frame):
                pose = np.eye(4)
                pose[:3, :3] = Rotation.from_euler("xyz", self.q[3:6]).as_matrix()
                pose[:3, 3] = self.q[:3]
                return pose

            def get_frame_jaco(self, frame):
                jac = np.eye(6, 28)
                jac[3:, 3] = self.get_frame_pose(frame)[:3, 0]
                jac[3:, 4] = Rotation.from_euler("z", self.q[5]).as_matrix()[:, 1]
                return jac

        q = np.zeros(28)
        q[3] = np.deg2rad(9)
        u = np.zeros_like(q)
        u[2:6] = [0.002, 0.04, -0.01, 0.03]
        limits = dict(rp_limit_rad=np.deg2rad(10), z_limit_m=0.003, dt_s=0.004)
        constraint = wrist_bounds(Wrist(), "flange", q, np.zeros_like(q), limits)
        f = constraint["fun"]
        self.assertGreaterEqual(min(f(u * 0)), 0)
        self.assertLess(min(f(u)), 0)
        fd = np.array([(f(u + h) - f(u - h)) / 2e-6 for h in np.eye(28)[:6] * 1e-6]).T
        np.testing.assert_allclose(constraint["jac"](u)[:, :6], fd, atol=1e-8)
