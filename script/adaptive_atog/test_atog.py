"""Analytic and discrete policy contracts for the opt-in simulation."""

import unittest
import os
from pathlib import Path
import numpy as np
from ada_grasp_ctrl.pipeline.load_feedback import Track
from ada_grasp_ctrl.pipeline.squeeze_contact import decide
from ada_grasp_ctrl.pipeline.mpc_episode import object_contact_fingers
from ada_grasp_ctrl.dual_mpc import load_adaptive as la
from ada_grasp_ctrl.dual_mpc.optimization import select_control_solution
from formula import carry, build, State, convert, world_z
from frames import Run, folder, minimum
from fixed import DE
from scipy.spatial.transform import Rotation


class Tests(unittest.TestCase):
    def test_wrench(self):
        z = dict(
            G=la.grasp_map([dict(contact_frame=np.eye(3), contact_pos=np.array([0.04, 0, 0]))], np.zeros(3), np.eye(3)),
            phase="lift",
        )
        convert(z)
        w = z["G"] @ [0, 0, 2]
        self.assertEqual(w[4], -8)
        self.assertEqual(w @ (z["W"] * w), (-0.08) ** 2 * 10000)
        self.assertEqual(z["W"][2], 0)

    def test_derivatives(self):
        rng = np.random.default_rng(0)
        peak = relative = direction = 0
        for m in (0, 1, 2, 5):
            n = 28
            b = rng.normal(size=n) * 0.02
            mat = rng.normal(size=(3 * m, n))
            frames = Rotation.random(max(1, m), random_state=rng).as_matrix()[:m]
            contacts = [
                dict(
                    contact_frame=a,
                    contact_pos=rng.normal(size=3) * 0.03,
                    body1_name="right_index_1" if j < 2 else "right_ring_2",
                )
                for j, a in enumerate(frames)
            ]
            z = dict(
                G=la.grasp_map(contacts, b[:3], Rotation.from_rotvec([0.1, 0.2, 0.3]).as_matrix()),
                phase="lift",
                f=rng.normal(size=3 * m),
                b=b,
                B=mat,
                previous=b + 0.1,
                jn=mat[::3, 6:],
                Q=np.eye(n),
                R=np.eye(n) * 0.3,
                error=b + 0.03,
                qd=b,
                lo=b - 1,
                hi=b + 1,
                mu=0.5,
                minimum=np.zeros(m),
                floor=5,
                lower=b - 0.3,
                upper=b + 0.3,
                seed=b,
                C=np.eye(5, n),
                D=rng.normal(size=(2, n)),
                limits=np.array([0.003]),
            )
            convert(z)
            for kind in ["S1", "S2"]:
                p = build(z, kind, "=")
                x = rng.normal(size=n + 3 * m) * 0.3
                self.assertEqual(len(p["bounds"]), len(x))
                for c in p["constraints"] + [dict(fun=p["objective"], jac=p["jacobian"])]:
                    fn = c["fun"]
                    jac = c["jac"](x)
                    h = 1e-5
                    approx = np.array([(fn(x + u * h) - fn(x - u * h)) / (2 * h) for u in np.eye(len(x))]).T
                    err = abs(jac - approx)
                    peak = max(peak, err.max())
                    relative = max(relative, (err / (1 + abs(jac))).max())
                    v = rng.normal(size=len(x))
                    direction = max(direction, np.max(abs(jac @ v - (fn(x + v * h) - fn(x - v * h)) / (2 * h))))
                    np.testing.assert_allclose(jac, approx, rtol=2e-6, atol=2e-7)
        print("central abs / normalized / directional", peak, relative, direction)
        self.assertLess(direction, 1e-5)

    def test_ramp(self):
        s = State()
        self.assertEqual(s.ramp(0, 44, 22, 0.2, 0.15, True)["mode"], "<=")
        self.assertAlmostEqual(s.ramp(1, 44, 22, 0.199, 0.15, True)["desired"], 0.2 + 5 / 22)
        self.assertEqual(s.ramp(1, 44, 22, 1, 100, True)["stage"], 2)
        self.assertTrue(s.ramp(2, 44, 22, 1, 0.15, True)["back"])
        self.assertIsNone(s.ramp(3, 44, 22, 0, 0, False)["mode"])
        self.assertEqual(s.ramp(44, 44, 22, 1, 0, True)["stage"], 1)
        self.assertAlmostEqual(s.ramp(45, 44, 22, 1, 2, True)["desired"], 2 + 5 / 22)
        self.assertEqual(s.ramp(46, 44, 22, 1, 9, True)["desired"], 5.2)

    def test_external(self):
        f = np.array([7, 1, 8, 3, 4, -2])
        z = world_z([np.eye(3)] * 2, f)
        self.assertAlmostEqual(z, 6.0)
        for gamma, want in [(1.2, 14.4), (2, 24)]:
            for g in "EFG":
                for shear in [np.ones(2), np.array([8, 0])]:
                    mode, total, m = carry(g, z, gamma, shear, shear, 0.5)
                    self.assertEqual(mode, ">=" if g == "E" else "=")
                    self.assertAlmostEqual(total, dict(E=want, F=5, G=15)[g])
                    self.assertFalse(m.any())
        self.assertEqual(carry("E", 0, 2, np.ones(1), np.ones(1), 0.5)[1], 5)

    def test_slip(self):
        s = State()
        tracks = [Track(i, (), np.zeros(3)) for i in range(2)]
        for t in tracks:
            for i in range(7):
                self.assertIsNone(t.update(0.006, 1, 0.004, 0.004 * i))
            self.assertTrue(t.update(0.006, 1, 0.004, 0.032))
            self.assertIsNone(t.update(0.006, 1, 0.004, 0.036))
        self.assertEqual(s.consume(tracks, 0.1, True)["hand_gamma"], 1.4)
        self.assertFalse(s.consume(tracks, 0.1, True)["raised_gamma"])
        for i in range(5):
            for t in tracks:
                t.update(0, 1, 0.004, 1)
                for j in range(8):
                    t.update(0.01, 1, 0.004, 1)
            self.assertEqual(len(s.consume(tracks[:1], i + 2, True)["valid_events"]), 1)
        self.assertEqual(s.gamma, 2.0)
        self.assertEqual(State().gamma, 1.2)
        self.assertFalse(s.consume([], 10, True)["raised_gamma"])

    def test_gate(self):
        req = frozenset("right_" + i for i in "thumb index ring middle pinky".split())

        def gate(digits, force):
            observed = object_contact_fingers(
                [dict(body1_name="right_" + i + "_1", hand_side="right") for i in digits.split()], "right"
            )
            t = decide(req, observed, "right", force, 5, 2.0)
            return t.legacy and t.force_ok

        self.assertFalse(gate("index ring middle", 6))
        self.assertFalse(gate("thumb index index palm", 5))
        self.assertFalse(gate("thumb index middle", 4.74))
        self.assertTrue(gate("thumb index middle", 4.75))

    def test_reference(self):
        with np.load(DE / "runs/B/P/c0263/600/A/matrices/058.npz") as z:
            fz = world_z(z["frame"], z["f"])
            np.testing.assert_allclose(
                [z["shear"].sum(), z["floor"], z["minimum"].sum(), fz], [21.1069, 70.5875, 50.6565, 7.3555], atol=0.0001
            )
            for gamma, expected in [(1.2, 17.65), (2, 29.42)]:
                self.assertAlmostEqual(carry("E", fz, gamma, z["shear"], z["minimum"], 0.5)[1], expected, places=2)

    def test_hold(self):
        for accepted in (True, False):
            sol = select_control_solution(
                np.ones(28), np.ones(3), np.arange(31), 28, dict(accepted=accepted), failure_policy="hold_current"
            )
            np.testing.assert_array_equal(sol.qpos, np.ones(28) + (np.arange(28) if accepted else 0))

    def test_replay(self):
        root = Path(os.environ["ATOG_ROOT"])
        with self.assertRaises(FileNotFoundError):
            Run(root / "absent")
        r = Run(folder(root, "c0233", 800, "A"))
        self.assertIsNone(r.lift)
        self.assertIsNone(minimum(r.tick(r.reject))[3])
        self.assertEqual(r.home, r.end)
        r = Run(folder(root, "c0263", 600, "E"))
        self.assertEqual(r.tick(r.lift)["hand_gamma"], 1.2)
        self.assertEqual(r.tick(r.end)["hand_gamma"], 2.0)
        self.assertEqual(r.tick(r.lift)["hand_gamma"], 1.2)
        self.assertTrue(r.end - r.lift < 1750)
