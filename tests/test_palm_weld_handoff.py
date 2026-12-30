"""Protect the released approach-to-MPC boundary with a lightweight simulator."""

import io
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np

from ada_grasp_ctrl.pipeline.simulation_approach import execute_prefix
from ada_grasp_ctrl.pipeline.simulation_weld import WristWeld


class HandoffTest(unittest.TestCase):
    def test_switch_before_stability_and_no_projection(self) -> None:
        bodies = "".join(
            f'<body name="{"right_hand_flange" if i == 28 else f"b{i}"}">'
            f'<joint name="j{i}" type="slide"/>'
            '<geom type="sphere" mass="1" size=".01" contype="0" conaffinity="0"/></body>'
            for i in range(56)
        )
        motors = "".join(f'<position joint="j{i}" kp="100" kv="4"/>' for i in range(56))
        m = mj.MjModel.from_xml_string(
            f'<mujoco><option timestep=".004" gravity="0 0 0"/><worldbody>{bodies}'
            '<body name="approach_mocap" mocap="true"/>'
            '<body><freejoint/><geom type="sphere" mass="1" size=".01" contype="0" conaffinity="0"/></body></worldbody>'
            '<equality><weld name="approach_weld" body1="approach_mocap" body2="right_hand_flange" '
            'active="false" solref="-60000 -250" solimp=".9999 .9999 .001 .5 2"/></equality>'
            f"<actuator>{motors}</actuator></mujoco>"
        )
        d = mj.MjData(m)
        d.time = 3.0
        d.qvel[56] = 0.001
        q = np.zeros((6, 56))
        q[:, 28] = [0, 1e-5, 2e-5, 3e-5, 4e-5, 4e-5]
        ref = dict(a1=True, q=q, bound=2)
        sim = SimpleNamespace(
            model=m,
            data=d,
            qpos=np.arange(56),
            qvel=np.arange(56),
            actuators=np.arange(56),
            targets=d.ctrl,
            configuration=lambda: d.qpos[:56].copy(),
            set_target=lambda x, side: np.copyto(d.ctrl[28:], x),
        )
        w = WristWeld(sim, ref)
        phases = []

        def step(phase: str) -> None:
            self.assertEqual(bool(d.eq_active[0]), phase != "stabilize")
            self.assertEqual(m.actuator_gainprm[28, 0], 100 if phase == "stabilize" else 0)
            self.assertEqual(m.actuator_gainprm[34, 0], 100)
            phases.append(phase)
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
        with patch("ada_grasp_ctrl.pipeline.simulation_approach.Geometry", return_value=g), w.scoped():
            execute_prefix(e, ref, io.StringIO(), lambda: None, weld=w)
        self.assertTrue(e.result["approach"]["handoff"])
        self.assertEqual(phases, ["approach"] * 2 + ["connector"] * 3 + ["stabilize"] * 13)
        self.assertTrue(w.release["pd_restored"])
        self.assertNotEqual(w.release["before"]["qpos"][28], q[-1, 28])
        self.assertAlmostEqual(d.time, 3.072)
        self.assertAlmostEqual(d.qpos[56], 0.000072)
        self.assertFalse(d.eq_active[0])
