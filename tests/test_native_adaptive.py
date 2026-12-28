"""Regression coverage for the single-arm simulated vertical grasp profile."""

import unittest
from types import SimpleNamespace

import mujoco
import numpy as np

from ada_grasp_ctrl.pipeline.load_feedback import scene_friction
from ada_grasp_ctrl.pipeline.mpc_episode import settings
from ada_grasp_ctrl.pipeline.native_adaptive import Memory, State, target

PLAN = dict(workflow="me231a_grasp", active_arms=["right"], environment="simulation")
CONFIG = dict(environment="simulation", simplified=True, mpc=dict(enabled=True, mode="load_adaptive"))


class ProfileTests(unittest.TestCase):
    def test_resolution_and_rollback(self) -> None:
        default = settings(CONFIG, plan=PLAN)
        self.assertEqual(default, settings(CONFIG, dict(adaptive_profile="WR-REF-NATIVE"), plan=PLAN))
        self.assertEqual(default, settings(CONFIG, default, plan=PLAN))
        self.assertEqual(default["lift_posture_group"], "E")
        baseline = settings(CONFIG, dict(lift_posture_group="A"), plan=PLAN)
        self.assertEqual(baseline, dict(default, lift_posture_group="A"))
        with self.assertRaisesRegex(ValueError, "Lift posture group"):
            settings(CONFIG, dict(lift_posture_group="F"), plan=PLAN)
        self.assertEqual(default["squeeze_strategy"], "A")
        self.assertEqual(default["squeeze_reference_ratio"], 1)
        self.assertEqual(default["closing_speed"], 3.0)
        self.assertEqual(default["target_normal_force"], 5)
        self.assertIn("task.control.stage2_Ks_hand_only=true", default["overrides"])
        self.assertIn("task.control.stage2_tan_force_constraint=false", default["overrides"])
        old = settings(CONFIG, dict(adaptive_profile="legacy"), plan=PLAN)
        self.assertIn("task.control.stage2_Ks_hand_only=false", old["overrides"])
        self.assertIn("task.control.stage2_tan_force_constraint=true", old["overrides"])
        self.assertNotIn("squeeze_strategy", old)
        self.assertNotIn("lift_posture_group", old)
        self.assertEqual(settings(CONFIG, dict(squeeze_strategy="C"), plan=PLAN)["adaptive_profile"], "legacy")

    def test_separate_physical_and_internal_friction(self) -> None:
        resolved = settings(CONFIG, plan=PLAN)
        self.assertEqual(resolved["physical_friction"], 0.6)
        self.assertIn("task.control.friction_cone_mu=0.6", resolved["overrides"])
        config = dict(CONFIG, simulation=dict(physical_friction=0.7))
        explicit = settings(config, dict(overrides=["task.control.friction_cone_mu=0.4"]), plan=PLAN)
        self.assertEqual(explicit["physical_friction"], 0.7)
        self.assertEqual([x for x in explicit["overrides"] if "friction" in x], ["task.control.friction_cone_mu=0.4"])
        self.assertAlmostEqual(Memory(mu=0.4).decision(0, [], -4)["base"], 12)
        self.assertAlmostEqual(Memory(mu=0.6).decision(0, [], -4)["base"], 8)
        for bad in (0, -1, np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "physical_friction"):
                settings(dict(CONFIG, simulation=dict(physical_friction=bad)), plan=PLAN)
        self.assertNotIn("physical_friction", settings(CONFIG, dict(adaptive_profile="legacy"), plan=PLAN))

    def test_mujoco_scene_friction_and_restore(self) -> None:
        for pair in ("", '<contact><pair geom1="ball" geom2="table"/></contact>'):
            model = mujoco.MjModel.from_xml_string(f"""<mujoco><worldbody>
                <geom name="table" type="plane" size="1 1 0.1"/>
                <body pos="0 0 0.09"><freejoint/><geom name="ball" type="sphere" size="0.1"/></body>
                </worldbody>{pair}</mujoco>""")
            data = mujoco.MjData(model)
            source = model.geom_friction.copy(), model.pair_friction.copy()
            with self.assertRaises(InterruptedError), scene_friction(model, 0.6):
                mujoco.mj_step1(model, data)
                self.assertEqual(data.ncon, 1)
                np.testing.assert_array_equal(data.contact[0].friction, [0.6, 0.6, 0.02, 0.0001, 0.0001])
                raise InterruptedError
            np.testing.assert_array_equal(model.geom_friction, source[0])
            np.testing.assert_array_equal(model.pair_friction, source[1])

    def test_isolation(self) -> None:
        for plan in (
            dict(PLAN, active_arms=["left", "right"]),
            dict(PLAN, workflow="grasp_to_place"),
            dict(PLAN, environment="hardware"),
        ):
            self.assertEqual(settings(CONFIG, plan=plan), settings(CONFIG))
        for cfg in (dict(CONFIG, environment="hardware"), dict(CONFIG, simplified=False)):
            self.assertNotIn("adaptive_profile", settings(cfg, plan=PLAN))
            self.assertNotIn("lift_posture_group", settings(cfg, dict(lift_posture_group="E"), plan=PLAN))
        self.assertNotIn("adaptive_profile", settings(CONFIG, dict(enabled=False), plan=PLAN))
        c = settings(CONFIG, dict(mode="coorgrasp"), plan=PLAN)
        self.assertEqual(c["target_normal_force"], 15)
        self.assertNotIn("adaptive_profile", c)

    def test_free_switch_and_ramp(self) -> None:
        state = State()
        self.assertEqual(state.ramp(0, 44, 22, 0, 0, False)["stage"], 1)
        self.assertAlmostEqual(state.ramp(1, 44, 22, 0.1, 3, True)["desired"], 3 + 5 / 22)
        self.assertTrue(state.ramp(2, 44, 22, 0.2, 3, True)["back"])
        self.assertAlmostEqual(state.desired, 3 - 5 / 22)
        self.assertEqual(state.ramp(44, 44, 22, 1, 6, True)["stage"], 1)
        self.assertEqual(state.ramp(45, 44, 22, 1, 6, True)["desired"], 5.2)

    def test_memory_and_cap(self) -> None:
        self.assertEqual(target(-6, 8, 2), 21.2)
        self.assertEqual(target(0, None, 0), 5)
        t = SimpleNamespace(key=1, fired=False, duration=0, pending=[])
        mem = Memory()
        mem.sample(0.01, [t], -7)
        t.fired, t.duration = True, 0.032
        mem.sample(0.05, [t], -2)
        for i in range(12):
            for _ in range(2):
                info = mem.decision(0.1 * i, [t], -2)
                self.assertEqual(info["slip_n"], min(20, 2 * (i + 1)))
                self.assertEqual(info["memory"], 7)
        mem.sample(1.2, [], 0.0)
        self.assertIsNone(mem.snapshot)
