"""Forward Place continuity, collision failures, and published endpoint hash contracts."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from ada_grasp_ctrl.grasp_selection.adapters.dexlearn import file_hash
from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure
from ada_grasp_ctrl.pipeline.continuous_branch import forward_placement, check_placement_fallback
from ada_grasp_ctrl.pipeline.rrt_placement import settings
from ada_grasp_ctrl.pipeline.simulation_placement import bind_plan
from ada_grasp_ctrl.pipeline.simulation_plan import verify_plan
from test_cartesian_approach import scene_fixture
from test_phase2_pipeline import FakeSim
import test_simulation_object_approach as approach_tests


class ForwardBranchTests(unittest.TestCase):
    def scene(self, blocked=lambda q: False):
        scene = scene_fixture(blocked=blocked)

        def configure(q, mode, pose, **kwargs):
            scene.fixed, scene.mode = q.copy(), mode
            scene.attachment = kwargs.get("attachment")

        scene.configure = configure
        return scene

    def test_forward_place_follows_transport_endpoint_with_fixed_fingers(self):
        scene = self.scene()
        held = np.zeros(56)
        held[6:28] = 0.15
        held[28:] = 0.25
        preplace, place = np.eye(4), np.eye(4)
        preplace[:3, 3] = [0.03, 0, 0.02]
        place[:3, 3] = [0.03, 0, 0]
        paths, reports = forward_placement(
            scene, FakeSim(), held, preplace, place, held, np.eye(4), settings({}), lambda: False
        )
        np.testing.assert_array_equal(paths["place"][0], paths["transport"][-1])
        np.testing.assert_allclose(scene.robot.fk(paths["place"][-1], "left"), place)
        for points in paths.values():
            for q in points:
                np.testing.assert_array_equal(q[6:], held[6:])
        self.assertTrue(all(r["endpoint_policy"] == "forward_cartesian" for r in reports))
        self.assertIsNotNone(scene.attachment)

    def test_forward_place_rejects_full_scene_collision_and_propagates_cancel(self):
        scene = self.scene(lambda q: q[0] > 0.01 and q[2] < 0.009)
        start = np.zeros(56)
        start[2] = 0.02
        preplace, place = np.eye(4), np.eye(4)
        preplace[:3, 3] = [0.03, 0, 0.02]
        place[:3, 3] = [0.03, 0, 0]
        with self.assertRaises(CandidatePlanningFailure) as caught:
            forward_placement(scene, FakeSim(), start, preplace, place, start, np.eye(4), settings({}), lambda: False)
        self.assertEqual(caught.exception.stage, "place")
        self.assertIn("edge_collision", str(caught.exception.reason))
        with self.assertRaises(InterruptedError):
            forward_placement(scene, FakeSim(), start, preplace, place, start, np.eye(4), settings({}), lambda: True)

    def test_fallback_cannot_bypass_forward_scene_collision(self):
        scene = self.scene(lambda q: 0.01 < q[0] < 0.03)
        start = np.zeros(56)
        goal = start.copy()
        goal[0] = 0.04
        with self.assertRaises(CandidatePlanningFailure) as caught:
            check_placement_fallback(scene, {"transport": [start, goal]}, start, np.eye(4), settings({}), lambda: False)
        self.assertIn("fallback_edge_collision", str(caught.exception.reason))
        scene = self.scene()
        check_placement_fallback(scene, {"transport": [start, goal]}, start, np.eye(4), settings({}), lambda: False)

    def test_bind_updates_selection_endpoint_and_hashes_together(self):
        fixture = approach_tests.SimulationApproachTests()
        self.addCleanup(fixture.doCleanups)
        plan, _, _ = fixture.prepare(flipped=True)
        # Real forward-carry reports retain tuple geom pairs before JSON serialization.
        plan["planning_reports"].append(dict(segment="transport", allowed_pairs=[(97, 147), (99, 147)]))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "object").mkdir()
            for name in ("object/object.json", "scene_config.yaml", "model.urdf", "manifest.json", "table.json"):
                (root / name).write_text("{}")
            old_selection = dict(selected=dict(candidate_id=plan["candidate_id"], effort=99))
            old_selection["hierarchical_report"] = deepcopy(old_selection)
            old_selection["hierarchical_report"]["effort"] = 99
            (root / "placement_selection_report.json").write_text(json.dumps(old_selection))
            endpoint = dict(references={}, effort=99, place_q56=[99] * 56)
            (root / "placement_endpoint_preview.json").write_text(json.dumps(endpoint))
            engine = SimpleNamespace(
                root=root,
                config=dict(table_plane=str(root / "table.json")),
                robot=SimpleNamespace(urdf_path=root / "model.urdf", directory=root),
            )
            bound = bind_plan(engine, plan, endpoint, root)
            verify_plan(bound)
            saved = json.loads((root / "simulation_plan.json").read_text())
            self.assertEqual(bound, saved)  # Execute compares the entire reviewed plan.
            self.assertEqual(bound["planning_reports"][-1]["allowed_pairs"], [[97, 147], [99, 147]])
            self.assertEqual(plan["planning_reports"][-1]["allowed_pairs"], [(97, 147), (99, 147)])
            selection = json.loads((root / "placement_selection_report.json").read_text())
            preview = json.loads((root / "placement_endpoint_preview.json").read_text())
            self.assertEqual(selection["selected"]["placement"]["q56"], bound["accepted_place_q56"])
            self.assertEqual(selection["hierarchical_report"]["selected"]["effort"], bound["effort"])
            self.assertEqual(preview["place_q56"], bound["accepted_place_q56"])
            self.assertEqual(preview["grasp_q56"], bound["nominal_endpoints"]["squeeze"])
            for name in ("placement_selection_report.json", "placement_endpoint_preview.json"):
                self.assertEqual(bound["references"][str(root / name)], file_hash(root / name))
            self.assertEqual(endpoint["place_q56"], [99] * 56)
            self.assertFalse(plan["references"])
            (root / "placement_endpoint_preview.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Stale reviewed source"):
                verify_plan(bound)


if __name__ == "__main__":
    unittest.main()
