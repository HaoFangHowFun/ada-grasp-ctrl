"""ME231A grasp-only schedule, feedback boundaries and reporting."""

import inspect
import unittest
import numpy as np

from ada_grasp_ctrl.dual_mpc.load_adaptive import solve
from ada_grasp_ctrl.pipeline.mpc_episode import settings, dispatch
from ada_grasp_ctrl.pipeline.simulation_plan import verify_plan
from ada_grasp_ctrl.pipeline.simulation_placement import vertical_path
from script.report_me231a_v5 import airborne, paired, verify, mean


class GraspTests(unittest.TestCase):
    def test_no_goal_or_release(self):
        from script.run_me231a_v5 import make_plan
        from ada_grasp_ctrl.pipeline.placement_schedule import planned_stage

        q = np.zeros(56)
        stages = [
            planned_stage("right", phase, [q, q], 0, fixed_duration=duration)
            for phase, duration in zip(("grasp", "squeeze", "lift", "hold"), (2, 2, 5, 2))
        ]
        from pathlib import Path

        plan = make_plan("shape", Path("."), "right:right_full:c0000", q, q, stages, [0, 0, 1, 0], {})
        self.assertNotIn("target", plan)
        self.assertEqual(plan["execution_phases"][-1], "hold")
        self.assertTrue(dispatch(plan, dict(enabled=True, target_normal_force=5))["active"])
        for key, value in (("runtime_tail", "pending"), ("stage_completion", "arrival"), ("active_arms", ["left"])):
            with self.assertRaises(ValueError):
                verify_plan({**plan, key: value})
        plan["schedule"]["stages"].append({"phase": "release_1"})
        with self.assertRaises(ValueError):
            verify_plan(plan)

    def test_vertical_only(self):
        class Robot:
            def fk(self, q, side):
                return np.eye(4)

            def solve_arm_ik(self, q, side, target):
                return target[2, 3], {"accepted": True}

        path = vertical_path(Robot(), "right", 0, False, lambda: False, lift_only=True)
        self.assertEqual(list(path), ["lift", "hold"])
        np.testing.assert_allclose(np.diff(path["lift"]), 0.002)
        np.testing.assert_allclose(path["hold"], 0.1)

    def test_no_mass_or_gain_schedule(self):
        for mode, force in (("coorgrasp", 15), ("load_adaptive", 5)):
            configs = [
                settings(dict(simplified=True, environment="simulation", mpc=dict(enabled=True, mode=mode), mass_kg=m))
                for m in (0.2, 0.8)
            ]
            self.assertEqual(*configs)
            self.assertEqual(configs[0]["target_normal_force"], force)
            self.assertIn("task.control.friction_cone_mu=0.5", configs[0]["overrides"])
        self.assertFalse({"mass", "mass_kg", "weight", "weight_n"} & set(inspect.signature(solve).parameters))

    def test_complete_airborne_hold_required(self):
        f = dict(
            phase=np.repeat("hold", 500), grip=np.ones(500), height_m=np.ones(500) * 0.05, table_contacts=np.zeros(500)
        )
        self.assertTrue(airborne(f, 0))
        self.assertFalse(airborne(f, None))
        for key, value in (("phase", "lift"), ("grip", 0), ("table_contacts", 1), ("height_m", 0.029)):
            test = {k: v.copy() for k, v in f.items()}
            test[key][45] = value
            self.assertFalse(airborne(test, 0))

    def test_pairing_and_failed_holds(self):
        rows = [
            dict(
                method=m,
                settings=m,
                fixture="one",
                config=1,
                gains=1,
                mass_g=200,
                plan="a",
                reset="b",
                com=1,
                unit_inertia=1,
                clean=False,
                outcome="failed",
            )
            for m in ("position", "coorgrasp", "load_adaptive")
        ]
        verify(rows)
        self.assertIsNone(mean([None]))
        self.assertEqual(mean([1, None, 3]), 2)
        self.assertIsNone(paired(rows)[0]["adaptive_minus_grip_n"])
        for key in ("plan", "reset", "gains", "unit_inertia"):
            with self.assertRaises(AssertionError):
                verify([*rows, {**rows[0], key: "changed"}])
