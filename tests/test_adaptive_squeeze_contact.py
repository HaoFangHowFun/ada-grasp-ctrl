"""Regression tests for single-hand simulated adaptive Squeeze handoff."""

from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from ada_grasp_ctrl.pipeline.mpc_episode import Episode, object_contact_fingers, required_contact_fingers, settings
from ada_grasp_ctrl.pipeline.simulation_executor import SimulationExecutor
from ada_grasp_ctrl.pipeline.squeeze_contact import SqueezeSearch, decide
from ada_grasp_ctrl.contact.force_display import FINGERS

FULL = required_contact_fingers("right_full", "right")
THREE = required_contact_fingers("right_three", "right")


def make(strategy: str = "C", ratio: float = 1.0, side: str = "right", mode: str = "full") -> SqueezeSearch:
    names = tuple(["arm"] * 6 + [side + "_" + d + "_PP" for d in FINGERS])
    delta = np.ones(11) * 0.1
    return SqueezeSearch(
        strategy,
        side,
        side + "_" + mode,
        names,
        np.zeros(11),
        delta * 2,
        delta * ratio,
        2,
        np.tile([-1.0, 1.0], (11, 1)),
    )


def tick(search: SqueezeSearch, i: int, digits: frozenset[str] = THREE, force: float = 5.0) -> object:
    return search.advance(5.32 + i * 0.1, digits, force, 5, np.zeros(11), np.zeros(11), np.ones(11))


class ContactSearchTests(unittest.TestCase):
    def test_force_and_reference(self):
        self.assertEqual(decide(FULL, FULL, "right", 10, 5, None).reason, "path")
        self.assertTrue(tick(make(), 0, FULL, 4.75).lift)
        s = make()
        self.assertFalse(tick(s, 0, FULL, 4.74).lift)
        np.testing.assert_array_equal(s.ref, s.base)
        self.assertTrue(tick(s, 1, FULL, 4.75).lift)
        self.assertEqual(tick(make(), 0, THREE, 4.74).reason, "wait")
        self.assertEqual(decide(FULL, FULL, "right", 4.74, 5, 2).reason, "failed")
        d = decide(FULL, frozenset(), "right", 0, 5, 2)
        self.assertTrue(d.missing_thumb and d.too_few and not d.force_ok and not d.lift)
        for digits in (FULL - {"right_thumb"}, frozenset(["right_thumb", "right_index"])):
            self.assertFalse(decide(FULL, digits, "right", 5, 5, 2).lift)
        with self.assertRaises(ValueError):
            tick(make(), 0, FULL, np.nan)

    def test_identity_mirrors_and_deduplication(self):
        for side in ("right", "left"):
            s = make(side=side, mode="two")
            self.assertTrue(tick(s, 0, s.required | {side + "_pinky"}).lift)
            self.assertIsNone(make(side=side).done)
        with self.assertRaises(ValueError):
            required_contact_fingers("right_full", "left")
        contacts = [
            dict(hand_side=name.split("_")[0], body1_name=name)
            for name in ("right_thumb_PP", "right_thumb_DP", "right_hand_C_MC", "left_index_PP", "table", "right_arm")
        ]
        self.assertEqual(object_contact_fingers(contacts, "right"), {"right_thumb"})
        s = make(mode="three")
        digits = THREE - {"right_middle"} | {"right_ring"}
        for i in range(20):
            self.assertFalse(tick(s, i, digits).lift)
        self.assertEqual(tick(s, 20, digits).reason, "partial_timeout")
        np.testing.assert_array_equal(np.flatnonzero(s.ref != s.base), [8])

    def test_monotone_bounded_increments_and_final_sample(self):
        for ratio, steps in ((1, 20), (1.8, 4), (2, 0)):
            s = make(ratio=ratio)
            for i in range(20):
                decision = tick(s, i)
                self.assertIs(tick(s, i), decision)
                self.assertAlmostEqual(s.ratios["right_ring"], min(2, ratio + (i + 1) * 0.05))
            self.assertEqual(tick(s, 20, FULL).reason, "full")
            self.assertEqual(len(s.rows), 21)
            self.assertEqual(sum(r["ratios"]["right_ring"]["status"] == "advance" for r in s.rows), steps)
            np.testing.assert_allclose(s.ref[-2:], 0.2)
            np.testing.assert_array_equal(s.ref[:-2], s.base[:-2])

    def test_hold_resume_and_no_contact_union(self):
        a, b = make(), make("B")
        for i in range(4):
            tick(a, i)
            tick(b, i)
        tick(a, 4, THREE | {"right_ring"})
        self.assertAlmostEqual(a.ratios["right_ring"], 1.2)
        self.assertAlmostEqual(a.ratios["right_pinky"], 1.25)
        self.assertFalse(tick(a, 5, THREE | {"right_pinky"}).lift)
        self.assertEqual(a.rows[-1]["ratios"]["right_ring"]["status"], "resume")
        self.assertAlmostEqual(a.ratios["right_ring"], 1.25)
        self.assertEqual(a.done, 5.32)
        np.testing.assert_array_equal(b.ref, b.base)
        self.assertEqual(tick(a, 20).reason, "partial_timeout")

    def test_limits(self):
        for reason in ("joint_limit", "reference_limit", "torque_limit", "zero_direction", "rejected"):
            a = make()
            tor = np.zeros(11)
            if reason == "zero_direction":
                a.direction[-1] = 0
            if reason == "torque_limit":
                tor[-1] = 1
            if reason == "joint_limit":
                a.limits[-1, 1] = 0
            if reason == "reference_limit":
                a.limits[-1, 1] = 0.102
            a.rejected = reason == "rejected"
            a.advance(0, THREE, 5, 5, np.zeros(11), tor, np.ones(11))
            self.assertEqual(a.rows[-1]["ratios"]["right_pinky"]["status"], reason)
            self.assertAlmostEqual(a.ref[-1], 0.102 if reason == "reference_limit" else 0.1)
            if not a.rejected:
                self.assertGreater(a.ref[-2], 0.1)

    def test_default_and_other_controllers(self):
        cfg = dict(environment="simulation", simplified=True, mpc=dict(enabled=True))
        self.assertNotIn("squeeze_strategy", settings(cfg))
        self.assertNotIn("squeeze_strategy", settings(cfg, dict(mode="coorgrasp", squeeze_strategy="C")))
        self.assertNotIn("squeeze_strategy", settings(dict(cfg, environment="hardware"), dict(squeeze_strategy="C")))
        self.assertEqual(settings(cfg, dict(squeeze_strategy="C"))["target_normal_force"], 5)

    def test_both_executor_routes_use_applied_target_once(self):
        for workflow in ("me231a_grasp", "grasp_to_place"):
            plan = dict(
                active_arms=["right"],
                workflow=workflow,
                environment="simulation",
                pipeline_mode="simplified",
                execution_mode="right_full",
                schedule=dict(
                    stages=[
                        dict(phase=p)
                        for p in (
                            ["grasp", "squeeze", "lift", "hold"] + ([] if workflow == "me231a_grasp" else ["place"])
                        )
                    ]
                ),
            )
            e = SimulationExecutor.__new__(SimulationExecutor)
            ep = e.mpc = Episode.__new__(Episode)
            ep.full_placement = workflow == "me231a_grasp" or any(
                x["phase"] == "place" for x in plan["schedule"]["stages"]
            )
            ep.side, ep.completion_mode, ep.pose_adjustment = "right", "right_full", None
            ep.controller = NS(policy=NS(stage=2, final_sum_force=5), should_stop=lambda _: False, max_steps=lambda: 44)
            ep.grasp_complete = ep.completed = False
            ep.runner = NS(
                qpos_path=np.zeros((44, 28)), robot_adaptor=NS(doa2dof_matrix=np.eye(28)), robot=NS(arm=NS(n_dof=6))
            )
            ep.index = 44
            ep.info = dict(controller="load_adaptive")
            e.mpc_next = e.mpc_stage_began = 4.0
            e.mpc_stage = dict(phase="squeeze")
            e.plan = plan
            e.mpc_settings = dict(squeeze_strategy="C", target_normal_force=5)
            e.sim = NS(data=NS(time=4.0), targets=np.arange(56) * 0.01, configuration=lambda: np.zeros(56))
            e.mpc_info = {}
            e.mpc_records = []
            e.mpc_target = np.zeros(28)
            e.trial = NS(
                method="load_adaptive",
                grip=5.0,
                last=[],
                sample=Mock(),
                forward=Mock(),
                control=Mock(return_value=dict(command=[0.0] * 28, complete=False)),
            )
            cs = [dict(hand_side="right", body1_name=d + "_PP", contact_force=np.array([1.0, 0, 0])) for d in FULL]
            e.mpc_contacts = NS(
                observe=lambda: NS(timestamp=e.sim.data.time, source="test", controller_contacts=lambda _: cs)
            )
            with (
                patch(
                    "ada_grasp_ctrl.pipeline.squeeze_contact.observe_end",
                    side_effect=[decide(FULL, THREE, "right", 5, 5, 0), decide(FULL, FULL, "right", 5, 5, 0.1)],
                ) as check,
                patch.object(e, "_bounded_mpc_target", return_value=np.zeros(28)),
                patch("ada_grasp_ctrl.pipeline.simulation_executor.reference", return_value=np.zeros(56)),
            ):
                e.mpc_solve()
                e.mpc_solve()
                e.sim.data.time = 4.1
                e.mpc_solve()
                self.assertEqual(check.call_count, 2)
                e.trial.sample.assert_called_once()
                self.assertTrue(ep.grasp_complete)
                np.testing.assert_array_equal(e.mpc_held, e.sim.targets[34:])
                np.testing.assert_array_equal(ep.hand_posture_reference, e.mpc_held)
