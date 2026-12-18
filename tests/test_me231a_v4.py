"""Checks for isolated v4 gain scaling and independent world moment reconstruction."""

from types import SimpleNamespace
import unittest

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ada_grasp_ctrl.pipeline.me231a_v4 import configure_trial, world_contact, WEIGHTS


class V4Tests(unittest.TestCase):
    def test_world_sign_both_orders_and_couple(self):
        for second in [False, True]:
            frame = Rotation.from_euler("y", 90 if second else -90, degrees=True).as_matrix()
            raw = np.array([2.0, 0, 0, 0, 0.03 if second else -0.03, 0])
            f, point, full = world_contact(frame, raw, np.array([0.04, 0, 0]), second)
            np.testing.assert_allclose(f, [0, 0, 2], atol=1e-14)
            np.testing.assert_allclose(point, [0, -0.08, 0], atol=1e-14)
            np.testing.assert_allclose(full, [0, -0.05, 0], atol=1e-14)

    def test_per_joint_baselines_and_passive_damping(self):
        for row, alpha in [("A3", [1.5, 1.2, 0.8]), ("A0", [1, 1, 1]), ("B4", [1, 1, 1])]:
            names = ["right_thumb_IP", "right_ring_PIP", "right_pinky_CMC"]
            joints = "".join(f'<body><joint name="{n}" damping=".05"/><geom size=".02"/></body>' for n in names)
            servo = "".join(
                f'<position joint="{n}" name="{n}_position" kp="{i + 2}" kv="{i}"/>' for i, n in enumerate(names)
            )
            model = mujoco.MjModel.from_xml_string(
                f"<mujoco><worldbody>{joints}</worldbody><actuator>{servo}</actuator></mujoco>"
            )
            sim = SimpleNamespace(model=model, robot=SimpleNamespace(joint_names=["arm"] * 6 + names))
            trial = SimpleNamespace(sim=sim, meta={}, options={}, block=slice(None))
            configure_trial(trial, row)
            kp = np.array([2, 3, 4]) * alpha
            np.testing.assert_allclose(model.actuator_gainprm[:, 0], kp)
            np.testing.assert_allclose(model.actuator_biasprm[:, 1], -kp)
            np.testing.assert_allclose(model.actuator_biasprm[:, 2], -np.sqrt(alpha) * [0, 1, 2])
            np.testing.assert_allclose(model.dof_damping, 0.05)

    def test_descent_tilt_is_absolute_and_defaults_to_five_degrees(self):
        from ada_grasp_ctrl.pipeline.simulation_placement import vertical_path

        robot = SimpleNamespace(fk=lambda q, side: q, solve_arm_ik=lambda q, side, target: (target, {"accepted": True}))
        for tilt, kw, expected in [(True, {}, 5.0), (True, {"tilt_deg": 15.0}, 15.0), (False, {}, 0.0)]:
            path = vertical_path(robot, "right", np.eye(4), tilt, lambda: False, **kw)
            np.testing.assert_allclose(path["lift"][-1][:3, :3], np.eye(3))
            for tick in (10, 20, 55):
                roll = Rotation.from_matrix(path["place"][tick][:3, :3]).as_rotvec(degrees=True)[0]
                self.assertAlmostEqual(roll, expected * min(1, tick / 20))

    def test_release_dwell_requires_continuous_low_grip_and_support(self):
        from ada_grasp_ctrl.pipeline.load_feedback import Feedback
        from ada_grasp_ctrl.pipeline.me231a_v4 import RELEASE_CASES

        trial = Feedback.__new__(Feedback)
        trial.options = dict(align_s=0.5, timeout_s=2.0, **RELEASE_CASES["C2"])
        trial.meta = {}
        trial.support = True
        trial.grip = 1.0
        self.assertFalse(trial.release_done(1.48))
        self.assertFalse(trial.release_done(1.5))
        trial.grip = 1.01
        self.assertFalse(trial.release_done(1.68))
        trial.grip = 0.95
        self.assertFalse(trial.release_done(1.7))
        trial.support = False
        self.assertFalse(trial.release_done(1.86))
        trial.support = True
        self.assertFalse(trial.release_done(1.88))
        self.assertFalse(trial.release_done(2.06))
        self.assertTrue(trial.release_done(2.08))
        self.assertEqual(trial.meta["release_ready_elapsed_s"], 1.88)
        trial.grip = 1.1
        self.assertFalse(trial.release_done(3.46))
        trial.grip = 0
        with self.assertRaises(TimeoutError):
            trial.release_done(3.5)

    def test_release_threshold_and_ramp_are_independent(self):
        from ada_grasp_ctrl.pipeline.load_feedback import Feedback
        from ada_grasp_ctrl.pipeline.me231a_v4 import RELEASE_CASES

        trial = Feedback.__new__(Feedback)
        trial.meta = {}
        trial.support = True
        for name, threshold, end in [("C0", 1, 1.5), ("C1", 0.5, 1.5), ("C4", 1, 2), ("C5", 1, 2.5)]:
            trial.options = dict(align_s=0.5, timeout_s=2.0, **RELEASE_CASES[name])
            trial.grip = threshold + 0.001
            self.assertFalse(trial.release_done(end))
            trial.grip = threshold
            self.assertFalse(trial.release_done(end - 0.02))
            self.assertTrue(trial.release_done(end))

    def test_stage_weights(self):
        np.testing.assert_allclose(
            np.array(list(WEIGHTS.values())) * [8, 0.5], [[8, 0.5], [8, 0.5], [80, 0.5], [800, 0.5], [800, 0.05]]
        )
