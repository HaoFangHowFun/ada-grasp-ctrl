"""The new simulation preparation uses object-scene edges and never solves a nominal tail."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure
from ada_grasp_ctrl.motion_planning.placement_collision import Observation
from ada_grasp_ctrl.pipeline.simulation_placement import prepare_branch
from ada_grasp_ctrl.pipeline.simulation_plan import verify_plan
from ada_grasp_ctrl.robot_environment.model import side_slice
from test_nominal_hardware_placement import NominalScene, target_fixture, winner
from test_phase2_pipeline import FakeSim, candidate


class SimulationApproachTests(unittest.TestCase):
    def prepare(self, side="right", obstacle="none", *, flipped=False, simplified=False):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        obs, geometry, session = target_fixture(temporary.name)
        target = geometry.resolve(session, [0.02, 0.01], 1)
        scene = NominalScene([side])
        scene.pose = obs.source_pose
        original_fk = scene.robot.fk

        def fk(q, side, frame=None):
            value = q.copy()
            if flipped:
                value[side_slice(side).start + 5] = 0
            return original_fk(value, side) if frame is None else np.eye(4)

        scene.robot.fk = fk
        selected = winner([side], target)
        selected.update(selected_side=side, seed_index=0, candidate=candidate(side, 0.7))
        selected["candidate"]["candidate_id"] = selected["candidate_id"]
        for phase, x in (("pregrasp", 0.7), ("grasp", 0.8), ("squeeze", 0.9)):
            selected["stages"][phase]["q56"][side_slice(side).start] = x
        selected["stages"]["pregrasp"]["q56"][side_slice(side).start + 6 : side_slice(side).stop] = [0.1] * 22
        selected["placement"].update(T_world_hand_place=np.eye(4).tolist(), T_world_hand_source_held=np.eye(4).tolist())
        if flipped:
            for stage in selected["stages"].values():
                stage["q56"][side_slice(side).start + 5] = 0.2
            selected["placement"]["q56"][side_slice(side).start + 5] = 0.2
        q = np.zeros(56)
        config = dict(above_object_open_hand=True, above_object_hand_factor=1.5, simulation={}, simplified=simplified)
        engine = SimpleNamespace(
            robot=scene.robot,
            static=FakeSim(),
            state=dict(full_positions_rad=q.tolist()),
            config=config,
            source_hash="test",
            root=Path(temporary.name),
        )
        samples = []

        def query(q):
            scene.queries += 1
            samples.append((scene.mode, q.copy()))
            x, y = q[side_slice(side, True)][:2]
            blocked = obstacle == "wall" and scene.mode == "approach" and 0.3 < x < 0.5 and abs(y) < 0.2
            blocked |= obstacle == "connector" and scene.mode == "pregrasp" and 0.04 < q[side_slice(side)][6] < 0.08
            return Observation({}, {}, [dict(category="robot_object")] if blocked else [])

        scene.query = query
        lift = np.array(selected["stages"]["squeeze"]["q56"])[side_slice(side)].copy()
        lift[2] += 0.15
        with (
            patch("ada_grasp_ctrl.pipeline.simulation_placement.PlanningScene", return_value=scene) as constructor,
            patch("ada_grasp_ctrl.pipeline.simulation_placement.SideAdapter", return_value=object()),
            patch(
                "ada_grasp_ctrl.pipeline.simulation_placement.lift_target", return_value=dict(positions=lift.tolist())
            ),
            patch(
                "ada_grasp_ctrl.pipeline.placement_execution.prepare_retreat",
                side_effect=AssertionError("offline tail"),
            ),
        ):
            plan = prepare_branch(engine, selected, target, object(), lambda: False)
        constructor.assert_called_once()
        return plan, scene, samples

    def test_direct_and_blocked_direct_use_same_checked_scene_and_frozen_hand(self):
        for side in ("left", "right"):
            for obstacle, method in (("none", "cartesian"), ("wall", "rrt_connect")):
                plan, scene, samples = self.prepare(side, obstacle)
                verify_plan(plan)
                self.assertEqual(plan["planning_reports"][0]["method"], method)
                self.assertTrue(scene.pregrasp_approach)
                self.assertEqual(plan["pending_segments"], ["release_1", "release_2", "retreat"])
                self.assertEqual(plan["execution_phases"].count("pregrasp"), 1)
                approach = [q for mode, q in samples if mode == "approach"]
                self.assertTrue(approach)
                for q in approach:
                    np.testing.assert_array_equal(q[side_slice(side)][6:], 0)
                    np.testing.assert_array_equal(q[side_slice("left" if side == "right" else "right")], 0)
                self.assertTrue(any(mode == "pregrasp" and 0 < q[side_slice(side)][6] < 0.1 for mode, q in samples))

    def test_replaced_pregrasp_grasp_and_place_are_continuous_and_published(self):
        for side in ("left", "right"):
            plan, scene, _ = self.prepare(side=side, flipped=True)
            verify_plan(plan)
            wrist = side_slice(side).start + 5
            resolved = plan["resolved_branch"]
            self.assertEqual(resolved["endpoint_resolution"]["original_grasp_q56"][wrist], 0.2)
            self.assertEqual(resolved["endpoint_resolution"]["original_place_q56"][wrist], 0.2)
            for phase in ("pregrasp", "grasp", "squeeze", "place"):
                self.assertEqual(plan["nominal_endpoints"][phase][wrist], 0)
                published = resolved["placement"] if phase == "place" else resolved["stages"][phase]
                self.assertEqual(published["q56"], plan["nominal_endpoints"][phase])
            self.assertEqual(resolved["placement"]["endpoint_policy"], "forward_cartesian")
            self.assertEqual(resolved["placement"]["source_held_q56"], plan["nominal_endpoints"]["squeeze"])
            for stage in plan["schedule"]["stages"]:
                for row in stage["waypoints_rad"]:
                    self.assertEqual(row[side][5], 0)
            for phase in ("transport", "place"):
                self.assertTrue(
                    any(
                        r.get("segment") == phase and r.get("endpoint_policy") == "forward_cartesian"
                        for r in plan["planning_reports"]
                    )
                )

    def test_full_finger_connector_collision_is_not_an_unchecked_fallback(self):
        with self.assertRaises(CandidatePlanningFailure):
            self.prepare(obstacle="connector")
