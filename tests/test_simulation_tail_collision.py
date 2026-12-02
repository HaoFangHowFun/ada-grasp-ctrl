"""Simulation tail-only table gates and directed initial-contact separation."""

from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure
from ada_grasp_ctrl.motion_planning.placement_collision import EdgePolicy, Observation, PlanningScene
from ada_grasp_ctrl.motion_planning.simulation_tail_collision import POLICY, SimulationTailScene
from ada_grasp_ctrl.pipeline.placement_schedule import parameters
from ada_grasp_ctrl.pipeline.release_aware import runtime_release
from ada_grasp_ctrl.pipeline.rrt_placement import settings
from test_release_aware import Scene


def observation(distance, pair=(1, 2)):
    table = {pair: distance} if distance < -1e-5 else {}
    rows = [dict(category="robot_table", policy=POLICY, pair=pair, distance_m=distance)] if table else []
    return Observation({}, {}, rows, table)


class TailFixture(Scene, SimulationTailScene):
    def __init__(self, side="left"):
        self.__dict__.update(vars(Scene(side)))
        self.side = side
        self.initial_hand_table = {}

    def query(self, q):
        self.queries += 1
        self.samples.append(q.copy())
        # Full opening reaches 18.762 mm below the table unless the wrist rises.
        block = 0 if self.sides == ["left"] else 28
        return observation(q[block + 2] - 0.018762 * (1 - q[block + 6] / 0.8))


class TailCollisionTests(unittest.TestCase):
    def test_real_classification_tightens_only_active_hand_table(self):
        scene = object.__new__(SimulationTailScene)
        scene.side = "left"
        scene.model = NS(geom_bodyid=np.arange(5), body=lambda i: NS(name=str(i)))
        scene.sim = NS(body_labels={0: "table", 1: "left", 2: "left", 3: "right", 4: "object"}, hand_body_ids={1, 3})
        legacy = dict(category="within_robot", penetration_m=0.02)
        for pair, distance, strict in (
            ((0, 1), -0.0088, True),
            ((1, 0), -0.0088, True),
            ((0, 1), -1e-5, False),
            ((0, 1), -1.1e-5, True),
            ((0, 2), -0.0088, False),  # Arm retains its inherited rule.
            ((0, 3), -0.0088, False),  # Passive hand retains its inherited rule.
            ((1, 4), -0.0088, False),  # Grasp contacts retain their inherited rule.
        ):
            with self.subTest(pair=pair, distance=distance):
                with patch.object(PlanningScene, "observe", return_value=Observation({}, {}, [legacy])):
                    result = scene.observe(NS(contact=[NS(geom=pair, dist=distance)]))
                self.assertEqual(bool(result.hand_table), strict)
                self.assertIn(legacy, result.forbidden)
                self.assertEqual(len(result.forbidden), 2 if strict else 1)

    def test_initial_contact_can_separate_but_not_deepen_or_recontact(self):
        for mode in ("release", "retreat"):
            for distances, accepted in (
                ([-0.003, -0.002, 0.001], True),
                ([-0.003, -0.004, 0.001], False),
                ([-0.003, 0.001, -0.001], False),
                ([0.001, -0.001, 0.001], False),
            ):
                with self.subTest(mode=mode, distances=distances):
                    scene = object.__new__(SimulationTailScene)
                    scene.mode = mode
                    scene.initial_hand_table = {(1, 2): -0.003}
                    scene.query = lambda q: observation(distances[int(q[0])])
                    samples = [np.array([float(i)]) for i in range(3)]
                    policy = EdgePolicy(scene, samples[0], samples[-1], full=True)
                    self.assertEqual(policy.check_samples(samples), accepted)
        scene.query = lambda q: observation(-0.002, pair=(2, 3))
        self.assertFalse(policy.check_samples(samples))

    def test_deep_initial_contact_uses_separation_instead_of_legacy_10mm_gate(self):
        scene = object.__new__(SimulationTailScene)
        scene.side = "left"
        scene.model = NS(geom_bodyid=np.arange(2), body=lambda i: NS(name=str(i)))
        scene.sim = NS(body_labels={0: "table", 1: "left"}, hand_body_ids={1})
        scene.initial_hand_table = {(0, 1): -0.02}
        legacy = dict(category="robot_table", sides=["left"], hand_bodies=["left_thumb_DP"], penetration_m=0.015)
        with patch.object(PlanningScene, "observe", return_value=Observation({}, {}, [legacy])):
            result = scene.observe(NS(contact=[NS(geom=(0, 1), dist=-0.015)]))
        self.assertEqual(len(result.forbidden), 1)
        self.assertEqual(result.forbidden[0]["policy"], POLICY)
        self.assertFalse(scene.edge_forbidden(result, None))
        self.assertTrue(scene.edge_forbidden(result, observation(-0.014, pair=(0, 1))))

    def test_initial_exception_never_accepts_contact_as_final_goal(self):
        scene = object.__new__(SimulationTailScene)
        scene.mode = "release"
        scene.initial_hand_table = {(1, 2): -0.003}
        scene.query = lambda q: observation(-0.002)
        self.assertFalse(scene.edge_forbidden(scene.query(None), None))
        with self.assertRaisesRegex(CandidatePlanningFailure, "hand_table_goal_not_separated"):
            scene.require_clear_goal(np.zeros(56))
        scene.query = lambda q: observation(0.001)
        scene.require_clear_goal(np.zeros(56))

    def test_coordinated_release_rejects_10mm_overlap_and_tries_20mm_both_sides(self):
        for side, offset in (("left", 0), ("right", 28)):
            with self.subTest(side=side):
                scene = TailFixture(side)
                start = np.zeros(56)
                start[offset + 6 : offset + 28] = 0.8
                report = {}
                stages = runtime_release(
                    scene,
                    start,
                    start,
                    np.full(22, 0.4),
                    np.eye(4),
                    np.array([0.0, 0.0, 1.0]),
                    settings({}),
                    parameters({}),
                    lambda: False,
                    report,
                )
                self.assertEqual(report["method"], "direct_coordinated_7d")
                attempts = [r for r in report["fallback"]["goal_attempts"] if "goal" in r]
                self.assertFalse(next(r for r in attempts if r["offset_mm"] == 10)["accepted"])
                self.assertTrue(next(r for r in attempts if r["offset_mm"] == 20)["accepted"])
                self.assertEqual([s["phase"] for s in stages], ["release_1", "release_2"])
                for q in report["path_q56"]:
                    self.assertFalse(scene.query(np.array(q)).forbidden)

    def test_legacy_scene_has_no_table_separation_override(self):
        scene = object.__new__(PlanningScene)
        observed = Observation({}, {}, [])
        self.assertEqual(scene.edge_forbidden(observed, None), [])
        collision = dict(category="robot_table", penetration_m=0.011)
        observed.forbidden.append(collision)
        self.assertEqual(scene.edge_forbidden(observed, None), [collision])


class PairedTailClassificationTests(unittest.TestCase):
    def test_both_active_hands_keep_strict_table_policy_and_other_collisions(self):
        scene = object.__new__(SimulationTailScene)
        scene.side = ["left", "right"]
        scene.model = NS(geom_bodyid=np.arange(5), body=lambda i: NS(name=str(i)))
        scene.sim = NS(body_labels={0: "table", 1: "left", 2: "left", 3: "right", 4: "object"}, hand_body_ids={1, 3})
        cross_hand = dict(category="inter_robot", sides=["left", "right"], penetration_m=0.01)
        with patch.object(PlanningScene, "observe", return_value=Observation({}, {}, [cross_hand])):
            result = scene.observe(NS(contact=[NS(geom=(0, 1), dist=-0.002), NS(geom=(3, 0), dist=-0.003)]))
        self.assertEqual(set(result.hand_table), {(0, 1), (0, 3)})
        self.assertIn(cross_hand, result.forbidden)
        self.assertEqual(len(result.forbidden), 3)
