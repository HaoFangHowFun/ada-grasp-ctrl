"""Check the A1 projection boundary on a tiny independent MuJoCo PD model."""

import io
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np
from ada_grasp_ctrl.motion_planning.palm_approach import ARM, DT
from ada_grasp_ctrl.pipeline.simulation_approach import execute_prefix


class IdealTest(unittest.TestCase):
    def simulate(self, ideal: bool) -> list:
        """Inject a small perturbation after arrival to expose any continued projection."""
        bodies = "".join(
            f'<body><joint name="j{i}"/><geom type="sphere" size=".01" contype="0" conaffinity="0"/></body>'
            for i in range(56)
        )
        m = mj.MjModel.from_xml_string(
            f'<mujoco><option timestep=".004"/><worldbody>{bodies}'
            '<body><freejoint/><geom type="sphere" size=".01" contype="0" conaffinity="0"/></body></worldbody>'
            '<actuator><position joint="j28" kp=".0001" kv=".000001"/></actuator></mujoco>'
        )
        d = mj.MjData(m)
        q = np.zeros((11, 56))
        q[:, 28] = np.linspace(0, 1e-4, 11)
        dq = np.zeros((11, 6))
        dq[1:-1, 0] = 0.0025
        sim = SimpleNamespace(
            model=m,
            data=d,
            qpos=np.arange(56),
            qvel=np.arange(56),
            targets=q[0].copy(),
            configuration=lambda: d.qpos[:56].copy(),
        )

        def target(x: np.ndarray, side: str) -> None:
            d.ctrl[0] = x[0]

        sim.set_target = target

        def step(phase: str) -> None:
            if phase == "stabilize" and d.time < 0.041:
                d.qpos[28] += 1e-5
            mj.mj_step(m, d)

        e = SimpleNamespace(
            sim=sim,
            trial=Mock(step=step),
            scene=Mock(pose=d.qpos[56:].copy(), robot=Mock(limits=np.tile([-1.0, 1.0], (56, 1)))),
            recording=Mock(),
            initial_targets=q[0],
            result={"phase_events": []},
            cancel=threading.Event(),
            lock=threading.Lock(),
            warning_start=d.warning.number.copy(),
        )
        g = Mock(m=m, d=mj.MjData(m))
        g.sample.return_value = (np.zeros(13), np.zeros(3))
        frames = []

        def capture(i, phase, geom, depth, raw):
            self.assertAlmostEqual(d.time, i * DT)
            frames.append((d.qpos[ARM].copy(), d.qvel[ARM].copy(), raw))

        with patch("ada_grasp_ctrl.pipeline.simulation_approach.Geometry", return_value=g):
            kw = {"ideal": True} if ideal else {}
            execute_prefix(e, dict(a1=True, q=q, dq=dq, bound=5), io.StringIO(), lambda: None, observe=capture, **kw)
        self.assertEqual(len(frames), 24)
        if ideal:
            np.testing.assert_array_equal([r[0] for r in frames[:11]], q[:, ARM])
            np.testing.assert_array_equal([r[1] for r in frames[:11]], dq)
            self.assertNotEqual(frames[1][2][0][0], q[1, 28])
        return frames

    def test_projection_released_before_first_hold_step(self) -> None:
        f = self.simulate(True)
        self.assertTrue(all(x[2] is None for x in f[11:]))
        self.assertGreater(f[11][0][0], f[10][0][0])
        self.assertLess(f[11][1][0], 0)
        self.assertLess(f[-1][0][0], f[11][0][0])

    def test_default_remains_pd(self) -> None:
        f = self.simulate(False)
        self.assertTrue(all(x[2] is None for x in f))
        self.assertLess(f[10][0][0], 1e-4)
