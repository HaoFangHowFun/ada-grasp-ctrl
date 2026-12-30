"""Offline hardware-format review, arm-only search, and shared fake-publisher execution."""

from copy import deepcopy
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from ada_grasp_ctrl.grasp_selection.cli import write_json
from ada_grasp_ctrl.pipeline import dual_runner, hardware_placement_ui as ui
from ada_grasp_ctrl.pipeline import nominal_placement as planning
from ada_grasp_ctrl.pipeline.mpc_episode import dispatch, settings
from ada_grasp_ctrl.pipeline.timed_artifacts import timed_packet
from ada_grasp_ctrl.ros_execution import start_alignment  # noqa: F401  Load before replacing ROS modules.
from ada_grasp_ctrl.ros_execution.shared_hardware import validate_hardware_packet
from ada_grasp_ctrl.robot_environment.model import side_slice
import shared_executor_fixtures as fixtures
import test_unified_publisher as publisher
from test_mpc_retreat import Scene
from test_nominal_hardware_placement import NominalScene, target_fixture, winner
from test_phase2_pipeline import candidate


def manipulation(root, sides):
    observation, geometry, session = target_fixture(root)
    target = geometry.resolve(session, [0.02, 0.01], 1)
    scene = NominalScene(sides)
    selected = winner(sides, target)
    with (
        patch.object(planning, "default_approach_path", side_effect=AssertionError("Long approach")),
        patch.object(planning, "plan_retreat", side_effect=AssertionError("Retreat")),
    ):
        intent = planning.plan_nominal(
            scene, selected, target, observation.source_pose, np.zeros(56), {"simplified": True}
        )
    return scene, intent


class ManualPlacementTests(unittest.TestCase):
    def test_deployment_cli_routes_and_effective_mpc_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            base = [
                "--environment",
                "hardware",
                "--ros-domain-id",
                "87",
                "--selector",
                "hierarchical",
                "--grasp-model",
                "native_multimode",
                "--placement-aware",
                "--placement-execute",
                "--tactile",
            ]
            for side, simplified in (
                ("auto", False),
                ("left", False),
                ("right", False),
                ("left", True),
                ("right", True),
                ("both_only", True),
            ):
                extra = ["--simplified"] if simplified else []
                output = str(Path(directory) / f"{side}_{simplified}")
                with patch.object(dual_runner, "Processes"), patch.object(dual_runner, "run") as run:
                    self.assertEqual(dual_runner.main([*base, "--output-root", output, "--arms", side, *extra]), 0)
                    cfg = run.call_args.args[1]
                    self.assertEqual(cfg.get("simplified", False), simplified)
                    self.assertEqual(cfg["ros_domain_id"], 87)
                    self.assertFalse(cfg.get("multi_camera"))
                    if side in ("left", "right"):
                        self.assertEqual(cfg["enabled_arms"], [side])
                        for family in ("two", "three", "full"):
                            request = settings(cfg, {"enabled": True})
                            info = dispatch(
                                {"plan_identity": {"active_arms": [side], "mode": "right_" + family}}, request
                            )
                            self.assertEqual(
                                (info["active"], info["mode"], info["target_normal_force"]),
                                (True, side + "_" + family, 15),
                            )
                    if side == "both_only":
                        self.assertEqual(cfg["grasp_mode"], "both_only")

    def test_checked_intent_to_measured_packet_and_terminal_hold(self):
        for sides in (["left"], ["right"], ["left", "right"]):
            with self.subTest(sides=sides), tempfile.TemporaryDirectory() as root:
                scene, intent = manipulation(root, sides)
                saved = deepcopy(intent)
                self.assertEqual(intent["execution_phases"][0], "pregrasp")
                measured = np.zeros(56)
                for side in sides:
                    measured[side_slice(side)] = 0.035
                with patch.object(planning, "checked_arm_path", side_effect=AssertionError("unnecessary search")):
                    plan = planning.connect_manual_start(scene, intent, measured, lambda: False)
                self.assertEqual(intent, saved)
                self.assertEqual(plan["execution_phases"][2:], intent["execution_phases"])
                self.assertEqual(
                    plan["schedule"]["stages"][1]["arms"][sides[0]]["positions_rad"],
                    intent["schedule"]["stages"][0]["arms"][sides[0]]["start_positions_rad"],
                )
                for before, after in zip(saved["schedule"]["stages"], plan["schedule"]["stages"][2:]):
                    self.assertEqual(before["waypoints_rad"], after["waypoints_rad"])
                data = fixtures.packet(sides, full=True)
                identity = data["plan_identity"]
                identity["candidate_id"] = plan["candidate_id"]
                for side, row in data["snapshot"].items():
                    row["positions_rad"] = measured[side_slice(side)].tolist()
                packet = timed_packet(
                    plan["schedule"],
                    identity,
                    data["snapshot"],
                    fixtures.description(),
                    environment="hardware",
                    nominal=plan,
                )
                packet.update(
                    source=dict(plan_path="fixture", references={"fixture": "offline"}),
                    operator_review_required=True,
                    source_schedule_sha256="0" * 64,
                )
                validate_hardware_packet(packet)
                with self.assertRaisesRegex(ValueError, "does not support MPC"):
                    dispatch(packet, settings({}, {"enabled": True}))
                with patch("ada_grasp_ctrl.ros_execution.mpc_adapter.MPCWorker", side_effect=AssertionError("worker")):
                    frames, report = publisher.PublicationTests().run_fake(
                        packet,
                        environment="hardware",
                        initial={s: r["positions_rad"] for s, r in data["snapshot"].items()},
                        validator=lambda *_: {"status": "success"},
                        mpc_config=dict(settings=settings({})),
                    )
                self.assertTrue(report["task_completed"])
                self.assertFalse(report["mpc"]["active"])
                observed = [
                    f for k, f in frames if k == "paired_published" and f["phase"] == "post_release_observation"
                ]
                self.assertGreaterEqual(len(observed), 200)
                self.assertTrue(all(f["commands"] == observed[0]["commands"] for f in observed))
                self.assertEqual(
                    observed[-1]["commands"],
                    {s: plan["schedule"]["stages"][-2]["arms"][s]["positions_rad"] for s in sides},
                )
                self.assertEqual(packet["schedule"]["stages"][-1]["duration_s"], 2)

    def test_real_rrt_around_obstacle_and_infeasible_barrier(self):
        for sides in (["right"], ["left", "right"]):
            with tempfile.TemporaryDirectory() as root:
                _, intent = manipulation(root, sides)
                scene = Scene(sides, obstacle="wall")
                measured = np.zeros(56)
                measured[scene.arm[0]] = 1.0
                plan = planning.connect_manual_start(scene, intent, measured, lambda: False)
                self.assertEqual(len(scene.arm), 6 * len(sides))
                self.assertGreater(len(plan["schedule"]["stages"][1]["waypoints_rad"]), 2)
                self.assertIn("direct_failure", plan["planning_reports"][-1])
                scene.obstacle = "barrier"
                with self.assertRaises(planning.CandidatePlanningFailure):
                    planning.connect_manual_start(scene, intent, measured, lambda: False)

    def test_ui_repeated_refresh_rebinds_packet_then_rejects_stale_execute(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene, intent = manipulation(root, ["right"])
            app = ui.HardwarePlacementApp.__new__(ui.HardwarePlacementApp)
            app.robot = scene.robot
            app.robot.directory = root
            app.robot.urdf_path = root / "model.urdf"
            app.robot.urdf_path.write_text(fixtures.description())
            write_json(root / "manifest.json", {})
            app.intent, app.intent_sources = intent, {}
            row = candidate("right", 0, intent["candidate_id"])
            row["candidate_id"] = intent["candidate_id"]
            app.selection = {
                "enabled_arms": ["left", "right"],
                "selected": {
                    "candidate": row,
                    "candidate_id": row["candidate_id"],
                    "selected_side": "right",
                    "required_arms": ["right"],
                },
            }
            write_json(root / "selection.json", app.selection)
            write_json(root / "candidates.json", {"candidates": [row]})
            write_json(root / "object.json", {})
            (root / "object.npz").write_bytes(b"synthetic object fixture")
            app.root = app.obj = app.plan_root = root
            app.plan = app.packet_path = app.reviewed = None
            app.sim = scene
            app.config = dict(
                simplified=True,
                ros_python="unused",
                ros_domain_id=87,
                mpc_python="unused",
                mpc_package_share="unused",
                table_plane="unused",
                robot_snapshot=str(root),
            )
            app.report, app.tactile, app.motion_enabled = {}, None, True
            app.refresh_count, app.lock = 0, threading.RLock()
            app.owner = SimpleNamespace(cancel=threading.Event(), run=Mock(side_effect=AssertionError("motion")))
            app.panel = SimpleNamespace(
                active=True,
                worker_lock=threading.Lock(),
                notice=Mock(),
                begin_execution=Mock(),
                executing=False,
                edit_button=Mock(),
            )
            for key in ("refresh_button", "execute_button", "playing", "phase", "progress", "status", "mpc_controls"):
                setattr(app, key, Mock())
            app.mpc_controls.freeze.return_value = settings({})
            app.transition("AWAITING_MANUAL_POSITIONING")
            measured = np.zeros(56)

            def snapshot(label):
                rows = deepcopy(fixtures.packet(["right"], full=True)["snapshot"])
                for side in rows:
                    rows[side]["positions_rad"] = measured[side_slice(side)].tolist()
                path = root / (label + ".json")
                write_json(
                    path,
                    dict(
                        environment="hardware",
                        full_joint_names=list(scene.robot.joint_names),
                        full_positions_rad=measured.tolist(),
                        sides=rows,
                    ),
                )
                return path

            app.snapshot = snapshot
            with (
                patch.object(ui, "PlanningScene", return_value=scene),
                patch.object(ui, "select_endpoints", side_effect=AssertionError("reselected")),
            ):
                app.execute()
                app.refresh_start()
                app.worker.join()
                self.assertEqual(app.state, "PREVIEW_READY", app.status.content)
                old = ui.preview_identity(app.plan, app.packet_path)
                measured[0] = 0.1
                scene.fail = "carry"
                app.refresh_start()
                app.worker.join()
                self.assertEqual(app.state, "AWAITING_MANUAL_POSITIONING")
                self.assertIn("recapture", app.status.content)
                self.assertIsNone(app.packet_path)
                self.assertIsNone(app.reviewed)
                self.assertTrue(app.execute_button.disabled)
                scene.fail = None
                measured[28] = 0.05
                app.refresh_start()
                app.worker.join()
                self.assertEqual(app.state, "PREVIEW_READY", app.status.content)
                self.assertEqual(app.plan["nominal_plan"]["schedule"]["stages"][2]["fixed_q56"][0], 0.1)
                self.assertEqual(app.intent["initial_q56"][0], 0)
                app.reviewed = ui.preview_identity(app.plan, app.packet_path)
                self.assertNotEqual(app.reviewed, old)
                app.execute_button.disabled = False
                measured[28] += 0.1
                app.execute()
                app.worker.join()
                self.assertEqual(app.state, "AWAITING_MANUAL_POSITIONING")
                self.assertTrue(app.execute_button.disabled)
                app.owner.run.assert_not_called()
