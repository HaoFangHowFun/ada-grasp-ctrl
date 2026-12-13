"""Regression checks for the ME231A release cost, range experiment and replay."""

from types import SimpleNamespace
import unittest

import mujoco
import numpy as np
from scipy.optimize._numdiff import approx_derivative

from ada_grasp_ctrl.dual_mpc.load_adaptive import quadratic
from ada_grasp_ctrl.pipeline.load_feedback import Feedback, extend_pinky


class ReleaseTests(unittest.TestCase):
    def test_latch_once_and_reset_on_new_trial(self):
        def trial():
            f = Feedback.__new__(Feedback)
            f.options = dict(grip_weight=0.002, finger_end_factor=0.1, align_s=0.5, ramp_s=1.0)
            f.initial_grip = None
            f.meta = {}
            f.grip = 12.0
            return f

        f = trial()
        self.assertEqual(f.unloading_cost(0.4), {})
        self.assertIsNone(f.initial_grip)
        self.assertEqual(f.unloading_cost(0.5), dict(grip_weight=0.002, grip_target=12.0, finger_factor=1.0))
        f.grip = 4.0
        self.assertEqual(f.unloading_cost(1.0)["grip_target"], 6.0)
        self.assertAlmostEqual(f.unloading_cost(1.0)["finger_factor"], 0.55)
        for t in (1.5, 2.5, 3.5):
            self.assertEqual(f.unloading_cost(t)["grip_target"], 0.0)
            self.assertAlmostEqual(f.unloading_cost(t)["finger_factor"], 0.1)
        self.assertIsNone(trial().initial_grip)
        del f.options["grip_weight"]
        self.assertEqual(f.unloading_cost(1.0), {})

    def test_condensed_grip_gradient_and_value(self):
        rng = np.random.default_rng(231)
        for count in [0, 1, 4]:
            B = rng.normal(size=(3 * count, 28))
            f = rng.normal(size=count * 3)
            u, b = rng.normal(size=(2, 28)) * 0.03
            args = (np.eye(28), u, rng.normal(size=(6, count * 3)), np.ones(6), B, f, b, u, np.eye(28))
            old, _ = quadratic(*args)
            for target in (0.0, 8.0):
                fun, jac = quadratic(*args, grip_target=target, grip_weight=0.002)
                grip = (f + B @ (u - b))[::3].sum()
                self.assertAlmostEqual(fun(u) - old(u), 0.002 * (grip - target) ** 2)
                np.testing.assert_allclose(approx_derivative(fun, u, method="3-point").ravel(), jac(u), atol=1e-7)

    def test_simulation_range_maps_only_named_hinge(self):
        model = mujoco.MjModel.from_xml_string("""<mujoco><compiler angle="radian"/><worldbody>
            <body><joint name="arm" range="-1 1"/><joint name="right_pinky_CMC" axis="1 0 0" range="0 .2618"/>
            <geom type="sphere" size=".03"/></body></worldbody>
            <actuator><position name="right_pinky_CMC_position" joint="right_pinky_CMC" ctrlrange="0 .2618" kp="7.5"/>
            <position joint="arm" ctrlrange="-1 1"/></actuator></mujoco>""")
        robot = SimpleNamespace(
            limits=model.jnt_range.copy(),
            joint_names=["arm", "right_pinky_CMC"],
            pin_q=[1, 0],
            pin_model=SimpleNamespace(lowerPositionLimit=np.zeros(2), upperPositionLimit=np.zeros(2)),
        )
        sim = SimpleNamespace(robot=robot, model=model, actuators=[1, 0])
        extend_pinky(sim, 5)
        expected = np.array([0, 0.2618]) + np.deg2rad([-5, 5])
        np.testing.assert_allclose(model.jnt_range[1], expected)
        np.testing.assert_allclose(model.actuator_ctrlrange[0], expected)
        np.testing.assert_allclose(robot.limits[1], expected)
        np.testing.assert_allclose(
            [robot.pin_model.lowerPositionLimit[0], robot.pin_model.upperPositionLimit[0]], expected
        )
        np.testing.assert_array_equal(model.jnt_range[0], [-1, 1])
        np.testing.assert_array_equal(model.actuator_ctrlrange[1], [-1, 1])
        self.assertEqual(model.actuator_gainprm[0, 0], 7.5)

    def test_playback_pause_seek_and_stop_at_final_record(self):
        from script.replay_me231a import Replay
        import threading
        from unittest.mock import Mock

        app = Replay.__new__(Replay)
        app.lock = threading.RLock()
        app.server = Mock()
        from contextlib import nullcontext

        app.server.atomic = nullcontext
        app.model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body><joint/><geom type="sphere" size=".01"/></body></worldbody></mujoco>'
        )
        app.data = mujoco.MjData(app.model)
        app.times = np.array([0.52, 0.524, 0.528])
        app.meta = {"outcome": "joint limit"}
        app.frames = dict.fromkeys(("grip", "grip_target", "hand_fz", "table_fz", "phase", "slips"), np.zeros(3))
        app.frames["qpos"] = np.array([[0.2], [0.1], [-0.1]])
        app.arms, app.view, app.slider, app.status = Mock(), Mock(), Mock(), Mock()
        app.seek(0.525)
        self.assertFalse(app.playing)
        self.assertEqual(app.data.qpos[0], 0.1)
        app.play()
        self.assertTrue(app.playing)
        app.cursor = 1.0
        app.draw()
        self.assertFalse(app.playing)
        self.assertEqual(app.data.qpos[0], -0.1)
        self.assertEqual(app.data.time, 0.528)
        app.seek(0.52)
        self.assertEqual(app.data.qpos[0], 0.2)
