"""Planning telemetry clocks, thread/revision isolation and sidebar publication."""

import json
import socket
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ada_grasp_ctrl.motion_planning.progress import (
    PlanningProgress,
    observe_planning,
    report_progress,
    progress_markdown,
)
from ada_grasp_ctrl.placement.target_ui import PlacementTargetPanel


class PlanningProgressTests(unittest.TestCase):
    def test_live_viser_client_receives_search_and_fallback_details(self):
        import viser
        from websockets.sync.client import connect
        from test_object_placement_web import receive

        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        server = viser.ViserServer(host="127.0.0.1", port=port)
        try:
            handle = server.gui.add_markdown("")
            with (
                TemporaryDirectory() as tmp,
                connect(
                    f"ws://127.0.0.1:{server.get_port()}",
                    subprotocols=[f"viser-v{viser.__version__}"],
                    max_size=None,
                ) as ws,
            ):
                panel = PlacementTargetPanel.__new__(PlacementTargetPanel)
                panel.active, panel.revision = True, 1
                panel.app = SimpleNamespace(state="PLACEMENT_PREPARING", planning_status=handle)
                monitor = PlanningProgress()
                panel.planning_progress = (1, Path(tmp), monitor)
                for method in ("Cartesian", "RRT-Connect"):
                    monitor.update(
                        dict(
                            phase="approach",
                            method=method,
                            budget_s=3.0,
                            candidate_id="both_full:live",
                            candidate_total=10,
                            offset_mm=20,
                            last_failure="Cartesian deadline" if method == "RRT-Connect" else None,
                        )
                    )
                    panel.progress_rendered_at = panel.progress_saved_at = 0.0
                    panel.update_planning_progress()
                    deadline = time.monotonic() + 20
                    while True:
                        messages = receive(ws)
                        matching = [m for m in messages if m.get("uuid") == handle._impl.uuid and method in str(m)]
                        if matching:
                            self.assertIn("both_full:live", str(matching))
                            self.assertIn("20 mm", str(matching))
                            if method == "RRT-Connect":
                                self.assertIn("Cartesian deadline", str(matching))
                            break
                        self.assertLess(time.monotonic(), deadline)
        finally:
            server.stop()

    def test_live_clock_fallback_reason_and_thread_isolation(self):
        now = [10.0]
        with patch("time.monotonic", side_effect=lambda: now[0]):
            monitor = PlanningProgress()
            with observe_planning(monitor):
                report_progress(
                    phase="approach",
                    candidate_id="both_full:c0473",
                    candidate_total=10,
                    seed_index=1,
                    place_seed_index=2,
                    offset_mm=20,
                    method="Cartesian",
                    budget_s=3.0,
                )
                worker = threading.Thread(target=lambda: report_progress(candidate_id="wrong_thread"))
                worker.start()
                worker.join()
                now[0] += 3.1
                report_progress(method="RRT-Connect", budget_s=3.0, last_failure="Cartesian timeout")
                now[0] += 1.0
                snapshot = monitor.snapshot()
                self.assertAlmostEqual(snapshot["activity_elapsed_s"], 1)
                self.assertAlmostEqual(snapshot["elapsed_s"], 4.1)
                text = progress_markdown(snapshot)
                for expected in ("both_full:c0473", "RRT-Connect", "20 mm", "Cartesian timeout", "visited 1/10"):
                    self.assertIn(expected, text)
                self.assertNotIn("wrong_thread", text)
            report_progress(candidate_id="outside_context")
            self.assertEqual(monitor.snapshot()["candidate_id"], "both_full:c0473")

    def test_old_activity_details_clear_and_snapshot_is_independent(self):
        monitor = PlanningProgress()
        monitor.update(dict(phase="approach", method="Cartesian", waypoint=3, waypoints=100, budget_s=3))
        monitor.update(dict(phase="lift"))
        snapshot = monitor.snapshot()
        self.assertNotIn("waypoint", snapshot)
        self.assertNotIn("method", snapshot)
        snapshot["phase"] = "wrong"
        self.assertEqual(monitor.snapshot()["phase"], "lift")

    def test_sidebar_updates_during_search_and_rejects_stale_revision(self):
        with TemporaryDirectory() as tmp:
            panel = PlacementTargetPanel.__new__(PlacementTargetPanel)
            panel.active, panel.revision = True, 7
            panel.app = SimpleNamespace(state="PLACEMENT_PREPARING", planning_status=SimpleNamespace(content=""))
            monitor = PlanningProgress()
            monitor.update(dict(phase="approach", method="RRT-Connect", budget_s=3))
            panel.planning_progress = (7, Path(tmp), monitor)
            panel.progress_rendered_at = panel.progress_saved_at = 0.0
            panel.update_planning_progress()
            self.assertIn("RRT-Connect", panel.app.planning_status.content)
            artifact = Path(tmp) / "planning_progress.json"
            original = artifact.read_bytes()
            self.assertEqual(json.loads(original)["target_revision"], 7)
            panel.revision = 8
            panel.app.planning_status.content = "editing"
            panel.progress_rendered_at = panel.progress_saved_at = 0.0
            panel.update_planning_progress()
            panel.save_planning_progress("complete")
            self.assertEqual(panel.app.planning_status.content, "editing")
            self.assertEqual(artifact.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
