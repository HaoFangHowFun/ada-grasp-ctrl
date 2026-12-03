"""Real isolated Viser goal meshes and revision ownership; no physics mutation."""

from pathlib import Path
import socket
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from ada_grasp_ctrl.pipeline.dual_runner import configuration
from ada_grasp_ctrl.pipeline.simulation_scene import SceneBuilder
from ada_grasp_ctrl.pipeline.pregrasp_visual import PregraspVisual
from ada_grasp_ctrl.placement.target_ui import PlacementTargetPanel
from ada_grasp_ctrl.motion_planning.progress import PlanningProgress


class PregraspVisualTests(unittest.TestCase):
    def test_ik_branch_change_clears_previous_goal_before_endpoint_search(self):
        monitor = PlanningProgress()
        monitor.update(dict(candidate_id="same", seed_index=1, pregrasp_goal_q56=[0] * 56, endpoint_status="valid"))
        monitor.update(dict(candidate_id="same", seed_index=2))
        self.assertNotIn("pregrasp_goal_q56", monitor.snapshot())
        self.assertNotIn("endpoint_status", monitor.snapshot())
        self.assertEqual(monitor.snapshot()["seed_index"], 2)

    def test_actual_meshes_named_controls_and_private_fk_with_real_server(self):
        import viser
        from websockets.sync.client import connect
        from test_object_placement_web import receive

        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        server = viser.ViserServer(host="127.0.0.1", port=port)
        try:
            builder = SceneBuilder(configuration("src/ada_grasp_ctrl/config/experiments/dual_grasp_pipeline.yaml"))
            display = builder.display
            qpos, rgba = display.data.qpos.copy(), display.model.geom_rgba.copy()
            ghost = PregraspVisual(server, display)
            self.assertTrue(ghost.show_hand.value)
            self.assertFalse(ghost.show_arm.value)
            q = builder.initial.copy()
            q[34] += 0.2
            with connect(
                f"ws://127.0.0.1:{server.get_port()}", subprotocols=[f"viser-v{viser.__version__}"], max_size=None
            ) as ws:
                snapshot = dict(
                    candidate_id="bimanual-test",
                    seed_index=2,
                    active_arms=["left", "right"],
                    pregrasp_goal_q56=q.tolist(),
                )
                ghost.update(3, snapshot)
                messages = []
                deadline = time.monotonic() + 20
                while "/pregrasp_goal/" not in str(messages) or "Show Pregrasp Arm" not in str(messages):
                    self.assertLess(time.monotonic(), deadline)
                    messages.extend(receive(ws))
                self.assertIn("/pregrasp_goal/", str(messages))
                self.assertIn("Show Pregrasp Hand", str(messages))
                self.assertIn("Show Pregrasp Arm", str(messages))
            for name, frame in ghost.frames.items():
                self.assertEqual(frame.visible, name in ghost.hands)
                np.testing.assert_allclose(frame.position, ghost.data.body(name).xpos)
                self.assertEqual(ghost.meshes[name].opacity, 0.35)
            with patch.object(ghost, "pose", side_effect=AssertionError("Per-sample goal update")):
                ghost.update(3, snapshot)
            ghost.show_arm.value = True
            ghost.visibility()
            self.assertTrue(all(f.visible for f in ghost.frames.values()))
            ghost.update(4, dict(snapshot, active_arms=["right"]))
            self.assertFalse(any(f.visible for n, f in ghost.frames.items() if n.startswith("left_")))
            ghost.failure(dict(time_s=1, q56=q.tolist(), rejected_contacts=[dict(bodies=["right_J4_link", "object"])]))
            self.assertEqual([n for n, f in ghost.frames.items() if f.visible], ["right_J4_link"])
            ghost.clear()
            self.assertFalse(any(f.visible for f in ghost.frames.values()))
            np.testing.assert_array_equal(display.data.qpos, qpos)
            np.testing.assert_array_equal(display.model.geom_rgba, rgba)
        finally:
            server.stop()

    def test_stale_revision_cannot_publish_goal(self):
        panel = PlacementTargetPanel.__new__(PlacementTargetPanel)
        panel.active, panel.revision = True, 2
        visual = Mock()
        panel.app = SimpleNamespace(
            state="PLACEMENT_PREPARING", pregrasp_visual=visual, planning_status=SimpleNamespace(content="")
        )
        monitor = PlanningProgress()
        monitor.update(dict(candidate_id="a", pregrasp_goal_q56=[0] * 56, active_arms=["right"]))
        with tempfile.TemporaryDirectory() as tmp:
            panel.planning_progress = (1, Path(tmp), monitor)
            panel.progress_rendered_at = panel.progress_saved_at = 0
            panel.update_planning_progress()
            visual.update.assert_not_called()
            panel.planning_progress = (2, Path(tmp), monitor)
            panel.update_planning_progress()
            self.assertEqual(visual.update.call_args.args[0], 2)
            panel.active = False
            visual.reset_mock()
            panel.update_planning_progress()
            visual.update.assert_not_called()


if __name__ == "__main__":
    unittest.main()
