"""Analytic A1 trajectory regressions, independent of the local experiment archive."""

import unittest
from types import SimpleNamespace
import numpy as np
from ada_grasp_ctrl.motion_planning.continuous_approach import polynomial, extrema, generate, certify
from ada_grasp_ctrl.motion_planning.palm_approach import ARM, DT, Rejected


class A1Tests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0.0] * 6, [0.6, 0.2, 0.5, 0.1, -0.2, 0.4], [0.7, 0.23, 0.45, 0.19, -0.22, 0.42]])
        self.dt = np.array([1.2, 0.5])
        self.c = polynomial(self.x, self.dt)
        self.ref = dict(points=self.x, ticks=np.rint(self.dt / DT).astype(int), bound=300)
        start = np.zeros(56)
        goal = start.copy()
        goal[34:] = 0.45
        goal[ARM] = self.x[-1]
        self.g = SimpleNamespace(start=start, goal=goal, scene=SimpleNamespace(start=start))

    def test_continuous_and_nonstationary_via(self):
        for k in (0, 1, 2):
            np.testing.assert_allclose(self.c(1.2 - 1e-10, k), self.c(1.2 + 1e-10, k), atol=2e-7)
        for k in (1, 2):
            self.assertGreater(np.linalg.norm(self.c(1.2, k)), 0.01)
            np.testing.assert_allclose(self.c([0.0, 1.7], k), 0, atol=1e-10)

    def test_extrema_bound_both_sides(self):
        t = np.r_[np.linspace(0, 1.7, 20001), 1.2 - 1e-10, 1.2]
        actual = np.array([abs(self.c(t, k)).max(0) for k in (1, 2, 3)])
        bounds = extrema(self.c)
        self.assertTrue(np.all(bounds + 1e-8 >= actual))
        np.testing.assert_allclose(actual, bounds, atol=2e-5, rtol=1e-5)

    def test_refinement_and_preshape(self):
        q, c, t = generate(self.g, self.ref, 1)
        dense, _, _ = generate(self.g, self.ref, 2)
        np.testing.assert_array_equal(dense[::2], q)
        self.assertTrue(np.all(q[300:, 34:] == 0.45))
        np.testing.assert_array_equal(q[-1], self.g.goal)
        self.assertTrue(np.all(q[:, :28] == 0))
        self.assertGreater(np.linalg.norm(q[300] - q[299]), 0)
        self.assertGreater(np.linalg.norm(q[301] - q[300]), 0)

    def test_modified_command_rejected(self):
        q, _, _ = generate(self.g, self.ref, 1)
        q[33, 28] += 0.001
        with self.assertRaisesRegex(Rejected, "stored reference"):
            certify(self.g, dict(**self.ref, q=q))

    def test_inconsistent_boundary_rejected(self):
        with self.assertRaisesRegex(Rejected, "time grid"):
            certify(self.g, {**self.ref, "bound": 299})

    def test_slowdown_preserves_shared_path_and_preshape(self):
        from ada_grasp_ctrl.motion_planning.continuous_approach import clock
        from ada_grasp_ctrl.motion_planning.palm_approach import smooth

        old, _, _ = generate(self.g, self.ref, 1)
        # Quantization of the via and end causes different segment ratios.
        ref = dict(self.ref, bound=400, duration_ticks=565)
        q, curve, t = generate(self.g, ref, 1)
        dense, _, _ = generate(self.g, ref, 2)
        np.testing.assert_array_equal(dense[::2], q)
        np.testing.assert_allclose(q[[0, 400, -1]], old[[0, 300, -1]], rtol=0, atol=1e-12)
        u, rate, curvature, via = clock(ref, t)
        np.testing.assert_allclose(u[[0, 400, -1]], [0, 1.2, 1.7], atol=1e-14)
        self.assertTrue(np.all((rate > 0) & (rate < 1)))
        self.assertTrue(np.all(np.diff(u) > 0))
        np.testing.assert_allclose(q[:, ARM], self.c(u), atol=1e-12)
        np.testing.assert_allclose(q[:, 34], 0.45 * smooth(np.minimum(u / via, 1)), atol=1e-12)
        np.testing.assert_array_equal(q[400:, 34], np.full(166, 0.45))
        self.assertTrue(np.linalg.norm(curve(u[400], 1) * rate[400]) > 0)
        z, dz, ddz, _ = clock(ref, t[400] + np.array([-1e-10, 1e-10]))
        vel = curve(z, 1) * dz[:, None]
        acc = curve(z, 2) * dz[:, None] ** 2 + curve(z, 1) * ddz
        np.testing.assert_allclose(vel[0], vel[1], rtol=0, atol=1e-8)
        np.testing.assert_allclose(acc[0], acc[1], rtol=0, atol=1e-7)
        np.testing.assert_allclose(curve(u[-1], 2) * rate[-1] ** 2 + curve(u[-1], 1) * curvature, 0, atol=1e-10)

    def test_half_speed_exact_subsequence(self):
        q, _, _ = generate(self.g, self.ref, 1)
        slow, _, _ = generate(self.g, dict(self.ref, duration_ticks=850, bound=600), 1)
        np.testing.assert_array_equal(slow[::2], q)

    def test_reject_accelerating_or_off_grid_retiming(self):
        for b, n in ((450, 450), (401, 565), (400, 563), (410, 425), (200, 280)):
            with self.subTest(bound=b, duration_ticks=n), self.assertRaises(Rejected):
                certify(self.g, dict(self.ref, bound=b, duration_ticks=n))
