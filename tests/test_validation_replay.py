"""Real Viser replay publication and read-only display isolation."""

import gzip
import json
from pathlib import Path
import socket
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import mujoco
import viser
from websockets.sync.client import connect

from ada_grasp_ctrl.pipeline.dual_runner import configuration
from ada_grasp_ctrl.pipeline.simulation_scene import SceneBuilder
from ada_grasp_ctrl.pipeline.simulation_ui import SimulationApp
from ada_grasp_ctrl.pipeline.validation_replay import load_trace


class ReplayTests(unittest.TestCase):
    def test_real_publication_seek_speed_filters_and_live_isolation(self):
        from test_object_placement_web import receive

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            builder = SceneBuilder(configuration("src/ada_grasp_ctrl/config/experiments/dual_grasp_pipeline.yaml"))
            obj = next(iter(builder.entries.values()))
            q = builder.initial.copy()
            pose = np.eye(4)
            pose[:3, 3] = [0.5, -0.5, 0.1]
            trace = root / "trace.jsonl.gz"
            with gzip.open(trace, "wt") as stream:
                for index in range(3):
                    actual = q.copy()
                    actual[28] += index * 0.01
                    stream.write(
                        json.dumps(
                            dict(
                                time_s=10.0 + index,
                                phase="retreat",
                                q56=actual.tolist(),
                                object_pose=pose.tolist(),
                                forces=None,
                            )
                        )
                        + "\n"
                    )
            cases = [
                dict(
                    id="final/single",
                    revision="final",
                    active_arms=["right"],
                    motion_completed=True,
                    physical_placement_success=None,
                    object=dict(mesh=obj["mesh"], scale=0.1),
                    trace=str(trace),
                    source=str(root),
                ),
                dict(
                    id="current/planning_only",
                    revision="current",
                    active_arms=["left", "right"],
                    motion_completed=False,
                    physical_placement_success=None,
                    trace=None,
                ),
            ]
            index = root / "index.json"
            index.write_text(json.dumps(dict(cases=cases)))
            (root / "simulation_plan.json").write_text(
                json.dumps(dict(references={str(builder.robot.urdf_path): "test-reference"}))
            )
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            server = viser.ViserServer(host="127.0.0.1", port=port)
            app = None
            try:
                args = SimpleNamespace(
                    placement_only=False, preview_only=False, export_only=False, validation_replay=str(index)
                )
                app = SimulationApp(server, builder, args, root)
                app.closed.set()
                app.render_thread.join(timeout=2)
                replay = app.validation_replay
                # CLI startup applies today's calibration; historical playback
                # must still use the original mount transform from its snapshot.
                flange = builder.display.model.body("left_hand_flange").id
                builder.display.model.body_pos[flange, 0] += 0.03
                live_mount = builder.display.model.body_pos.copy()
                original = builder.display.data.qpos.copy()
                generation, state = app.generation, app.state
                with connect(
                    f"ws://127.0.0.1:{port}", subprotocols=[f"viser-v{viser.__version__}"], max_size=None
                ) as ws:
                    replay.enable.value = True
                    replay.toggle()
                    replay.position = 1.5
                    with patch("mujoco.mj_step", side_effect=AssertionError("Replay must not step physics")):
                        replay.render()
                    np.testing.assert_allclose(replay.data.qpos[builder.display.qpos][28], q[28] + 0.01)
                    np.testing.assert_array_equal(builder.display.data.qpos, original)
                    np.testing.assert_allclose(replay.mesh.position, pose[:3, 3])
                    expected = mujoco.MjData(builder.robot.mj_model)
                    mapping = builder.robot.mapping_for(builder.robot.mj_model)
                    expected.qpos[[mapping[n]["qpos"] for n in builder.robot.joint_names]] = replay.data.qpos[
                        builder.display.qpos
                    ]
                    mujoco.mj_forward(builder.robot.mj_model, expected)
                    for name in ("left_hand_flange", "left_thumb_DP", "left_index_elastomer"):
                        np.testing.assert_allclose(replay.data.body(name).xpos, expected.body(name).xpos, atol=1e-9)
                    for group in app.view._mesh_groups:
                        if group.handle.visible:
                            np.testing.assert_allclose(
                                group.handle.batched_positions, replay.data.xpos[group.body_ids], atol=1e-6
                            )
                    np.testing.assert_array_equal(builder.display.model.body_pos, live_mount)
                    messages = []
                    deadline = time.monotonic() + 15
                    while "Validation Replay" not in str(messages) or "/validation_replay/object" not in str(messages):
                        self.assertLess(time.monotonic(), deadline)
                        messages.extend(receive(ws))
                    self.assertIn("Not recorded in this trace", app.force_overlay.hud.content)
                    for speed in ("0.5x", "1x", "2x", "4x"):
                        replay.speed.value = speed
                        replay.position = 0.0
                        replay.playing = True
                        replay.last_wall = time.monotonic() - 0.1
                        replay.render()
                        self.assertAlmostEqual(replay.position, 0.1 * float(speed[:-1]), delta=0.04)
                    replay.playing = False
                    replay.rewind()
                    self.assertEqual(replay.position, 0)
                    replay.enable.value = False
                    replay.toggle()
                    self.assertFalse(replay.mesh.visible)
                    self.assertTrue(app.object_handle.visible)
                    self.assertEqual((app.generation, app.state), (generation, state))
                    np.testing.assert_array_equal(builder.display.data.qpos, original)
                    replay.mode.value = "Both"
                    replay.filter()
                    self.assertEqual(set(replay.filtered), {"current/planning_only"})
                    self.assertEqual(replay.rows, [])
                    replay.result.value = "Physical Placement Success"
                    replay.filter()
                    self.assertEqual(replay.filtered, {})
            finally:
                if app:
                    app.close()
                server.stop()

    def test_reject_nonmonotonic_or_malformed_recorded_state(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "physics.jsonl"
            row = dict(time_s=1.0, phase="retreat", q56=[0] * 56, object_pose=np.eye(4).tolist())
            path.write_text(json.dumps(row) + "\n" + json.dumps(dict(row, time_s=0.0)))
            with self.assertRaisesRegex(ValueError, "timestamp"):
                load_trace(path)
