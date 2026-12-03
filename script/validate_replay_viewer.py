"""Exercise a real saved trace through the existing Viser application on an isolated port."""

import argparse
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch
import urllib.request

import numpy as np
import viser
from websockets.sync.client import connect

from ada_grasp_ctrl.pipeline.dual_runner import configuration
from ada_grasp_ctrl.pipeline.dual_viewer import create_server
from ada_grasp_ctrl.pipeline.simulation_scene import SceneBuilder
from ada_grasp_ctrl.pipeline.simulation_ui import SimulationApp
from ada_grasp_ctrl.placement.session import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", required=True)
    parser.add_argument("--port", type=int, default=18089)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    builder = SceneBuilder(configuration("src/ada_grasp_ctrl/config/experiments/dual_grasp_pipeline.yaml"))
    server = create_server(port=args.port)
    app = None
    try:
        app = SimulationApp(
            server,
            builder,
            SimpleNamespace(
                placement_only=False, preview_only=False, export_only=False, validation_replay=str(args.index.resolve())
            ),
            args.output,
        )
        app.closed.set()
        app.render_thread.join(timeout=2)
        replay = app.validation_replay
        replay.case.value = args.case
        replay.select()
        if not replay.rows:
            raise ValueError("Requested case has no actual trace")
        original = builder.display.data.qpos.copy()
        with urllib.request.urlopen(f"http://127.0.0.1:{args.port}", timeout=5) as response:
            http_status = response.status
        with connect(f"ws://127.0.0.1:{args.port}", subprotocols=[f"viser-v{viser.__version__}"], max_size=None) as ws:
            replay.enable.value = True
            replay.toggle()
            observations = []
            for fraction in (0.0, 0.5, 1.0):
                replay.position = replay.seek.max * fraction
                replay.render()
                index = min(
                    len(replay.rows) - 1,
                    max(0, int(np.searchsorted(replay.times, replay.times[0] + replay.position, side="right")) - 1),
                )
                row = replay.rows[index]
                np.testing.assert_array_equal(replay.data.qpos[builder.display.qpos], row["q56"])
                np.testing.assert_array_equal(replay.mesh.position, np.asarray(row["object_pose"])[:3, 3])
                observations.append(dict(index=index, time_s=row["time_s"], phase=row["phase"]))
            force_checks = []
            recorded = [(i, r) for i, r in enumerate(replay.rows) if (r.get("forces") or {}).get("contacts")]
            if recorded:
                frame, row = max(recorded, key=lambda pair: len(pair[1]["forces"]["contacts"]))
                replay.position = float(replay.times[frame] - replay.times[0])
                with patch("mujoco.mj_step", side_effect=AssertionError("Replay stepped physics")):
                    replay.render()
                force = row["forces"]
                np.testing.assert_allclose(force["timestamp"], row["time_s"], atol=1e-10, rtol=0)
                if f"{row['time_s']:.2f} s" not in app.force_overlay.hud.content:
                    raise AssertionError("Force HUD timestamp differs from recorded pose")
                for contact, (marker, arrow) in zip(force["contacts"], app.force_overlay.groups):
                    np.testing.assert_allclose(marker.position, contact["position"], atol=1e-7)
                    if not marker.visible:
                        raise AssertionError("Recorded contact marker is hidden")
                force_checks.append(dict(frame=frame, time_s=row["time_s"], contacts=len(force["contacts"])))
            speed_checks = []
            for speed in ("0.5x", "1x", "2x", "4x"):
                replay.speed.value = speed
                replay.position = 0
                replay.playing = True
                replay.last_wall = time.monotonic() - 0.1
                replay.render()
                if abs(replay.position - float(speed[:-1]) * 0.1) > 0.06:
                    raise AssertionError("Playback speed differs")
                speed_checks.append(dict(speed=speed, advanced_s=replay.position))
            replay.playing = False
            # Receive actual Viser publication, not only local scene handles.
            payload = ws.recv(timeout=10)
            np.testing.assert_array_equal(builder.display.data.qpos, original)
            replay.enable.value = False
            replay.toggle()
            if replay.mesh.visible or not app.object_handle.visible:
                raise AssertionError("Replay overlays were not restored")
            np.testing.assert_array_equal(builder.display.data.qpos, original)
        write_json(
            args.output / "viewer_evidence.json",
            dict(
                status="passed",
                case=args.case,
                port=args.port,
                http_status=http_status,
                websocket_payload_bytes=len(payload),
                actual_frames=observations,
                speed_checks=speed_checks,
                force_checks=force_checks,
                live_qpos_unchanged=True,
                overlay_restored=True,
                trace=replay.filtered[args.case]["trace"],
                physics_steps=0,
            ),
        )
    finally:
        if app:
            app.close()
        server.stop()


if __name__ == "__main__":
    main()
