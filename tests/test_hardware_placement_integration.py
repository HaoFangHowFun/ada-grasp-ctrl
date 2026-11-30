"""Real calibrated assets and one Viser server, with explicitly synthetic perception/inference."""

from copy import deepcopy
from pathlib import Path
import socket
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import mujoco

from ada_grasp_ctrl.calibration import calibrated_snapshot
from ada_grasp_ctrl.grasp_selection.adapters.dexlearn import file_hash, read_json
from ada_grasp_ctrl.grasp_selection.cli import write_json
from ada_grasp_ctrl.pipeline import hardware_placement_ui as ui
from ada_grasp_ctrl.pipeline.dual_runner import configuration
from ada_grasp_ctrl.pipeline.dual_packet import load_execution_packet
from ada_grasp_ctrl.experiments.simulated_object_cloud import initial_configuration
from ada_grasp_ctrl.robot_environment import DualArmModel
from ada_grasp_ctrl.experiments.right_ros_contract import side_names
from test_nominal_hardware_placement import cloud
from test_phase2_pipeline import candidate


class HardwarePlacementIntegrationTests(unittest.TestCase):
    def test_one_viewer_target_planning_packet_preview_and_readonly_execution_gate(self):
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", 8089)) == 0:
                self.skipTest("User viewer already owns 8089")
        config = configuration("src/ada_grasp_ctrl/config/experiments/dual_grasp_pipeline.yaml")
        if not Path(config["robot_snapshot"]).is_dir():
            self.skipTest("Local calibrated assets unavailable")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config["robot_snapshot"] = str(calibrated_snapshot(config["robot_snapshot"], root / "robot"))
            config.update(grasp_model="right_full", ros_domain_id=88)
            robot = DualArmModel.load(config["robot_snapshot"])
            initial = initial_configuration(robot, {})
            state = dict(
                environment="hardware",
                full_joint_names=list(robot.joint_names),
                full_positions_rad=initial.tolist(),
                sides={
                    s: dict(
                        joint_names=list(sum(side_names(s), ())), positions_rad=initial[i * 28 : (i + 1) * 28].tolist()
                    )
                    for i, s in enumerate(("left", "right"))
                },
            )
            write_json(root / "state.json", state)
            plane = read_json(Path(config["table_plane"]))
            xy, n = np.array([0.45, -0.45]), np.array(plane["normal_xyz"])
            z = (-plane["d"] - n[:2] @ xy) / n[2]
            points = cloud() + [*xy, z]
            points[:, 2] += max(0, -np.min(points @ n + plane["d"])) / n[2]
            obj = root / "object"
            obj.mkdir()
            np.savez_compressed(root / "fused.npz", points_world_m=points)
            np.savez_compressed(
                obj / "object.npz",
                points_world_m=points,
                points_color_m=points,
                T_world_color=np.eye(4),
                source_indices=np.arange(len(points)),
            )
            write_json(
                obj / "object.json",
                dict(
                    schema_version=1,
                    frame_id="world",
                    unit="m",
                    source_type="multi_camera_fused",
                    object_sha256=file_hash(obj / "object.npz"),
                    plane_path=str(Path(config["table_plane"]).resolve()),
                    plane_sha256=file_hash(Path(config["table_plane"])),
                    extrinsics={"sha256": "synthetic"},
                    multi_camera=dict(fused_path=str(root / "fused.npz"), fused_sha256=file_hash(root / "fused.npz")),
                ),
            )
            row = candidate("right", 0)
            row["provenance"].update(
                generator="right_full", checkpoint={"sha256": "fixture"}, metadata={"fixture": True}
            )
            for phase in ("pregrasp", "grasp", "squeeze"):
                row["targets"]["right"][phase]["T_world_hand"] = robot.fk(initial, "right").tolist()

            def infer(obj, config, processes, destination):
                write_json(destination / "candidates.json", dict(candidates=[row]))
                return [deepcopy(row)]

            processes = SimpleNamespace(
                cancel=threading.Event(),
                check_services=lambda: None,
                run=lambda *a, **kw: self.fail("No execution/capture subprocess permitted in fixture"),
            )
            args = SimpleNamespace(
                placement_execute=False, preview_only=False, export_only=True, uop_root=None, uop_python=None
            )
            with (
                patch.object(ui, "infer_live_sides", side_effect=infer),
                patch.object(ui, "create_server", wraps=ui.create_server) as servers,
                patch.object(mujoco, "mj_step", side_effect=AssertionError("No physics stepping")),
            ):
                app = ui.HardwarePlacementApp(
                    args,
                    config,
                    root,
                    processes,
                    {},
                    obj,
                    root / "state.json",
                    lambda label: self.fail("No live snapshot"),
                )
                try:
                    app.panel.confirm()
                    app.worker.join(20)
                    self.assertFalse(app.worker.is_alive())
                    self.assertEqual(app.state, "PREVIEW_READY", app.status.content)
                    app.progress.value = 50
                    app.run()
                    np.testing.assert_array_equal(app.sim.configuration(), initial)
                    self.assertIsNotNone(app.reviewed)
                    self.assertEqual(servers.call_count, 1)
                    packet = load_execution_packet(app.packet_path)
                    self.assertEqual(packet["schema_version"], 2)
                    self.assertEqual(packet["schedule"]["task"], "placement")
                    self.assertEqual(len(packet["schedule"]["stages"]), 12)
                    self.assertEqual(packet["nominal_plan"]["target"]["target_revision"], app.panel.revision)
                    app.execute()
                    self.assertFalse(app.report.get("execution_started", False))
                    # An edit invalidates the reviewed packet before another plan can be used.
                    app.panel.edit_target()
                    self.assertIsNone(app.plan)
                    self.assertTrue(app.execute_button.disabled)
                finally:
                    app.close()

    def test_cli_nonmotion_combinations_and_execution_conflict(self):
        from ada_grasp_ctrl.pipeline import dual_runner

        with tempfile.TemporaryDirectory() as root:
            for flags in (["--preview-only"], ["--export-only"], []):
                with patch.object(dual_runner, "Processes") as processes, patch.object(dual_runner, "run") as run:
                    output = Path(root) / str(len(list(Path(root).iterdir())))
                    result = dual_runner.main(
                        [
                            "--environment",
                            "hardware",
                            "--ros-domain-id",
                            "87",
                            "--placement-aware",
                            "--selector",
                            "hierarchical",
                            "--placement-planner",
                            "rrt_connect",
                            "--output-root",
                            str(output),
                            *flags,
                        ]
                    )
                    self.assertEqual(result, 0)
                    self.assertFalse(run.call_args.args[0].placement_execute)
                    processes.return_value.close.assert_called_once()
            with patch.object(dual_runner, "Processes") as processes:
                self.assertEqual(
                    dual_runner.main(
                        [
                            "--environment",
                            "hardware",
                            "--placement-aware",
                            "--placement-execute",
                            "--preview-only",
                            "--output-root",
                            str(Path(root) / "forbidden"),
                        ]
                    ),
                    2,
                )
                processes.assert_not_called()
