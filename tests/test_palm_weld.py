"""Exercise an actual six-row weld without using any Palm187 path."""

from types import SimpleNamespace
import unittest
import numpy as np
import mujoco as mj
from ada_grasp_ctrl.pipeline.simulation_weld import WristWeld


class WeldTests(unittest.TestCase):
    def setUp(self) -> None:
        xml = (
            """<mujoco><option timestep=".004" gravity="0 0 0"/>
        <worldbody><body name="approach_mocap" mocap="true"/>
        <body name="right_hand_flange"><joint type="slide" axis="1 0 0" name="x"/>
        <geom type="sphere" size=".02" mass="1"/></body></worldbody>
        <equality><weld name="approach_weld" body1="approach_mocap" body2="right_hand_flange"
          active="false" solref="-60000 -250" solimp=".9999 .9999 .001 .5 2"/></equality>
        <actuator>"""
            + '<position joint="x" kp="10" kv="1"/>' * 7
            + "</actuator></mujoco>"
        )
        dummy = '<body><joint/><geom type="sphere" size=".01" contype="0" conaffinity="0"/></body>'
        xml = xml.replace("</worldbody>", dummy * 55 + "</worldbody>")
        m = mj.MjModel.from_xml_string(xml)
        d = mj.MjData(m)
        self.d = d
        self.m = m
        self.sim = SimpleNamespace(
            model=m, data=d, actuators=np.r_[np.zeros(28, int), np.arange(6)], qpos=np.arange(56)
        )
        self.ref = dict(q=np.zeros((4, 56)))
        self.ref["q"][:, 0] = [0, 0.001, 0.002, 0.002]
        self.ref["q"][-1, 28:34] = 0.002
        self.w = WristWeld(self.sim, self.ref)

    def test_live_state_and_switch(self) -> None:
        d, m, w = self.d, self.m, self.w
        with w.scoped():
            w.drive(0)
            for i in range(1, 4):
                prior = d.qpos.copy(), d.qvel.copy()
                w.drive(i)
                np.testing.assert_array_equal(prior, (d.qpos, d.qvel))
                self.assertTrue(d.eq_active[0])
                self.assertEqual(d.mocap_pos[0, 0], self.ref["q"][i, 0])
                self.assertEqual(m.actuator_gainprm[6, 0], 10)
                d.ctrl[:6] = self.ref["q"][i, 0]
                mj.mj_step(m, d)
                self.assertFalse(d.actuator_force[:6].any())
                w.integrated(i)
                if i == 1:
                    self.assertGreater(d.qpos[0], 0)
                    self.assertNotEqual(d.qpos[0], d.mocap_pos[0, 0])
            self.assertFalse(d.eq_active[0])
            self.assertTrue(w.release["pd_restored"])
            self.assertAlmostEqual(d.time, 0.012)
            w.drive(4)
            mj.mj_step(m, d)
            w.integrated(4)
            self.assertTrue(d.actuator_force[:6].any())
            self.assertFalse(w.step_info["weld_step"])

    def test_interruption_restores_pd(self) -> None:
        with self.assertRaises(InterruptedError), self.w.scoped():
            self.w.drive(0)
            raise InterruptedError()
        self.assertFalse(self.d.eq_active[0])
        np.testing.assert_array_equal(self.m.actuator_gainprm[:6], self.w.gain)
        np.testing.assert_array_equal(self.m.actuator_biasprm[:6], self.w.bias)
