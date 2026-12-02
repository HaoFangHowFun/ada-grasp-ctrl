"""The simulation selection caller retries retained branches and publishes only its winner."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure
from ada_grasp_ctrl.pipeline.placement_preview import PlacementPreview
from ada_grasp_ctrl.placement.session import write_json
from ada_grasp_ctrl.robot_environment.model import JOINT_NAMES
from test_phase2_pipeline import FakeRobot, FakeSim, candidate


class SimulationRetryTests(unittest.TestCase):
    def run_selection(self, planner, selector="hierarchical"):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        (root / "object").mkdir()
        (root / "object/object.npz").write_bytes(b"observation")
        write_json(root / "table.json", {})
        for name in ("scene.mjb", "settled_state.npz", "robot_state.json"):
            (root / name).write_bytes(b"source")
        robot = FakeRobot()
        robot.joint_names = JOINT_NAMES
        robot.fk = lambda q, side, frame: np.eye(4)
        config = dict(
            robot_snapshot=str(root),
            table_plane=str(root / "table.json"),
            enabled_arms=["right"],
            grasp_model="right_full",
            hierarchical_selector=dict(
                prior=dict(schema_version=1, kind="ranking", ranking=["right_full", "left_full"]),
                supported_modes=["left_full", "right_full"],
            ),
        )
        rows = [candidate("right", distance, name) for name, distance in (("a", 0.1), ("b", 0.2))]
        for row in rows:
            row["provenance"].update(generator="right_full", checkpoint="test", metadata="test")

        def infer(*args):
            write_json(root / "candidates.json", dict(candidates=rows))
            return deepcopy(rows)

        destination = root / "target"
        destination.mkdir()
        target = dict(target_revision=1, target_sha256="test", source_sha256="source", Delta_T=np.eye(4).tolist())
        write_json(destination / "placement_target.json", target)
        with (
            patch("ada_grasp_ctrl.pipeline.placement_preview.live_scene", return_value=(robot, FakeSim())),
            patch("ada_grasp_ctrl.pipeline.placement_preview.infer_live_sides", side_effect=infer) as inference,
            patch("ada_grasp_ctrl.pipeline.simulation_placement.prepare_branch", side_effect=planner) as planning,
            patch(
                "ada_grasp_ctrl.pipeline.simulation_placement.bind_plan", side_effect=lambda engine, plan, *args: plan
            ) as bind,
        ):
            engine = PlacementPreview(config, selector, root, dict(full_positions_rad=np.zeros(56).tolist()), None)
            result = engine.prepare(target, destination, lambda: False, sim=object())
        return (
            result,
            json.loads((destination / "placement_selection_report.json").read_text()),
            engine,
            inference,
            planning,
            bind,
        )

    def test_retry_keeps_order_inference_count_and_cached_winner(self):
        accepted = dict(unique="accepted plan")

        def plan(engine, chosen, *args):
            if chosen["candidate_id"] == "right:a":
                raise CandidatePlanningFailure("approach", {"status": "timeout"})
            return accepted

        for selector in ("hierarchical", "legacy"):
            result, report, engine, inference, planning, bind = self.run_selection(plan, selector)
            self.assertEqual(result["candidate_id"], "right:b")
            self.assertEqual(report["selected"]["candidate_id"], "right:b")
            self.assertIs(engine.accepted_plan, accepted)
            inference.assert_called_once()
            bind.assert_called_once()
            attempts = report["planning_attempts"]
            self.assertEqual(planning.call_count, len(attempts))
            self.assertEqual(attempts[-1]["candidate_id"], "right:b")
            self.assertEqual(attempts[-1]["status"], "success")
            self.assertTrue(all(a["candidate_id"] == "right:a" and a["stage"] == "approach" for a in attempts[:-1]))
            self.assertEqual([a["seed_index"] for a in attempts[:-1]], sorted(a["seed_index"] for a in attempts[:-1]))

    def test_all_fail_returns_no_motion_and_diagnostics(self):
        for stage in ("approach", "lift", "transport"):
            result, report, engine, inference, _, bind = self.run_selection(CandidatePlanningFailure(stage, "blocked"))
            self.assertIsNone(result)
            self.assertIsNone(engine.accepted_plan)
            self.assertEqual(report["status"], "no_motion_feasible_candidate")
            self.assertTrue(report["planning_attempts"])
            self.assertTrue(all(a["stage"] == stage for a in report["planning_attempts"]))
            inference.assert_called_once()
            bind.assert_not_called()

    def test_resolved_endpoints_replace_published_selection_and_preview(self):
        def plan(engine, chosen, *args):
            resolved = deepcopy({k: chosen[k] for k in ("stages", "placement", "effort")})
            resolved["stages"]["grasp"]["q56"][28] = 0.35
            resolved["placement"]["q56"][28] = 0.45
            resolved["placement"]["source_held_q56"][28] = 0.36
            resolved["effort"] = 0.35**2
            return dict(resolved_branch=resolved)

        for selector in ("hierarchical", "legacy"):
            preview, report, engine, _, _, _ = self.run_selection(plan, selector)
            self.assertEqual(report["selected"]["stages"]["grasp"]["q56"][28], 0.35)
            self.assertEqual(preview["place_q56"][28], 0.45)
            self.assertEqual(preview["grasp_q56"][28], 0.36)
            self.assertEqual(preview["effort"], 0.35**2)
            self.assertEqual(engine.accepted_plan["resolved_branch"]["placement"], preview["placement"])

    def test_cancellation_and_unexpected_errors_propagate(self):
        for error in (InterruptedError("canceled"), RuntimeError("solver bug"), ValueError("corrupt state")):
            with self.assertRaisesRegex(type(error), str(error)):
                self.run_selection(error)
