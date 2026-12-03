"""Review the selected cycle and display optional measured pose/forces during execution."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import mujoco
import numpy as np
import yaml
from mjviser import ViserMujocoScene
import viser

from .dual_packet import load_execution_packet as load_packet, preview_identity
from ada_grasp_ctrl.ros_execution.shared_packet import stage_reference
from ada_grasp_ctrl.grasp_selection.adapters.dexlearn import read_json
from ada_grasp_ctrl.grasp_selection.cli import write_json
from ada_grasp_ctrl.experiments.fixed_camera_preview import plane_mesh
from ada_grasp_ctrl.paths import resolve_from_root
from ada_grasp_ctrl.robot_environment.model import side_slice
from .dual_scene import live_scene
from .plan import sample_plan, phase_at_progress, phase_progress


def sample_shared_preview(packet: dict, progress: float) -> np.ndarray:
    """Render both arms from the same nominal phase clock and lift waypoints."""
    schedule = packet["schedule"]
    now = schedule["stage_start_time"] + progress / 100 * (schedule["end_time"] - schedule["stage_start_time"])
    stage = next((s for s in schedule["stages"] if now <= s["settled_time"]), schedule["stages"][-1])
    q = np.zeros(56)
    for side in ("left", "right"):
        if side not in stage["arms"]:
            q[side_slice(side)] = packet["snapshot"][side]["positions_rad"]
            continue
        q[side_slice(side)] = stage_reference(
            stage,
            side,
            stage["arms"][side]["start_positions_rad"],
            now - stage["stage_start_time"],
            stage["duration_s"],
        )
    return q


def model_summary(report: dict) -> str:
    """Format the existing run report for the viewer's markdown panel."""
    scores = report.get("availability_scores", {})
    text = (
        f"**Model:** {report.get('grasp_model', 'right_full')}\n\n"
        f"**Checkpoint:** {report.get('checkpoint', {}).get('path', 'unknown')}\n\n"
        f"**Source mode:** {report.get('selected_source_mode', 'right_full')} · "
        f"**Execution:** {report.get('execution_mode', report.get('selected_side', 'unknown'))}\n\n"
        f"**Effort:** {report.get('effort', 0):.6f} rad²"
    )
    if scores:
        text += "\n\n**Availability:** " + ", ".join(f"{m}: {s:.4f}" for m, s in scores.items())
        text += "\n\n**Ranked available:** " + ", ".join(report["ranked_available_modes"])
        text += "\n\n**Executable modes:** " + ", ".join(report["eligible_modes"])
    return text


def create_server(*, port: int = 8089) -> viser.ViserServer:
    """Own the existing single 8089 preview for either grasp or placement review."""
    server = viser.ViserServer(host="127.0.0.1", port=port, label="Ada · Grasp / Placement Preview")
    if server.get_port() != port:
        server.stop()
        raise RuntimeError(f"Port {port} is occupied")
    return server


def add_measured_table(server: object, model: mujoco.MjModel, plane: dict) -> None:
    """Replace the nominal table display with the measured support patch.

    The viewer hides geometry group 3. Keep the collision plane and its physics
    unchanged; the finite patch depicts observed support, not full table bounds.
    The placement collision scene's assumed table box is hidden here as well.
    """
    for index in range(model.ngeom):
        name = model.geom(index).name
        if name.startswith("calibration_table_surface") or name == "simulation_table_surface":
            model.geom_group[index] = 3
    vertices, faces = plane_mesh(plane)
    server.scene.add_mesh_simple(
        "/measured_table",
        vertices=vertices,
        faces=faces,
        color=(140, 120, 90),
        opacity=0.35,
        side="double",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--placement-only", action="store_true")
    args = parser.parse_args()
    root = args.run
    if args.placement_only:
        from ada_grasp_ctrl.placement.ui import serve_saved

        serve_saved(root, create_server)
        return
    config = yaml.safe_load((root / "effective_config.yaml").read_text())
    packet_path = root / "export/targets.json"
    packet = load_packet(packet_path)
    paired = "schedule" in packet
    if paired:
        schedule = packet["schedule"]
        plan = dict(
            phases=[s["phase"] for s in schedule["stages"]],
            durations_s=[s["duration_s"] for s in schedule["stages"]],
            settle_time_s=schedule["settle_time_s"],
            candidate_id=packet["plan_identity"]["candidate_id"],
        )
        side_label = " + ".join(packet["plan_identity"]["active_arms"])
    else:
        plan = packet["reviewed_plan"]
        side_label = packet["side"]
    state = read_json(root / "state/robot_state.json")
    plane = read_json(resolve_from_root(config["table_plane"]))
    robot, sim = live_scene(resolve_from_root(config["robot_snapshot"]), state, plane)
    q56 = np.asarray(state["full_positions_rad"])
    block = None if paired else side_slice(packet["side"])
    server = create_server()
    tactile = None
    try:
        if server.get_port() != 8089:
            raise RuntimeError("Port 8089 is occupied")
        server.initial_camera.position = (1.7, -1.5, 1.1)
        server.initial_camera.look_at = (0.4, -0.4, 0.0)
        server.initial_camera.up = (0, 0, 1)
        add_measured_table(server, sim.model, plane)
        scene = ViserMujocoScene(server, sim.model, num_envs=1)
        scene.camera_tracking_enabled = False
        scene.geom_groups_visible[0] = False
        scene.geom_groups_visible[3] = False
        scene._sync_visibilities()
        if config.get("multi_camera"):
            from ada_grasp_ctrl.experiments.multi_camera_preview import add_layers

            add_layers(server, root / "multi_camera")
        else:
            with np.load(root / "object/object.npz", allow_pickle=False) as data:
                points = data["points_world_m"]
            server.scene.add_point_cloud(
                "/object", points=points, colors=np.tile([80, 200, 80], (len(points), 1)), point_size=0.003
            )
            with np.load(root / "capture/snapshot.npz", allow_pickle=False) as data:
                points = data["points_world_m"][::10]
            server.scene.add_point_cloud(
                "/environment", points=points, colors=np.tile([160, 160, 160], (len(points), 1)), point_size=0.002
            )
        server.gui.add_markdown(
            f"**Selected: {side_label.upper()} · {plan['candidate_id']}**\n\n"
            "Review the selected cycle before Execute. Preview shows nominal geometry."
        )
        if config.get("saved_scene_source"):
            server.gui.add_markdown("**Saved scene:** object and cameras are historical; joints and tactile are live.")
        server.gui.add_markdown(model_summary(read_json(root / "run_report.json")))
        progress = server.gui.add_slider("Playback (%)", min=0, max=100, step=0.1, initial_value=0.0)
        playing = server.gui.add_checkbox("Play", initial_value=False)
        phase = server.gui.add_dropdown("Phase", options=tuple(plan["phases"]), initial_value=plan["phases"][0])
        phase.on_update(
            lambda event: setattr(progress, "value", phase_progress(plan, plan["phases"].index(phase.value) + 1))
        )
        label = server.gui.add_markdown("Start")
        if config.get("tactile"):
            from ada_grasp_ctrl.contact.force_display import ForceOverlay
            from .dual_tactile import DualTactile, display_frame, execution_display_locked

            tactile = DualTactile.start(config, robot)
            live = server.gui.add_checkbox("Live measured pose + tactile", initial_value=True)
            overlay = ForceOverlay(server, hardware=True)
        if paired and packet["environment"] == "hardware":
            from .mpc_ui import MPCControls, execution_settings

            mpc_controls = MPCControls(server, config)
            mpc_controls.preview(packet)
            execute_button = server.gui.add_button("Execute Grasp")

            def execute_grasp(_: object = None) -> None:
                if execute_button.disabled:
                    return
                values = mpc_controls.freeze(packet)
                settings_path = execution_settings(config, values, packet_path, root / "mpc_settings.json")
                write_json(
                    root / "execute_request.json",
                    dict(preview=preview_identity(packet, packet_path), mpc_settings=settings_path),
                )
                execute_button.disabled = True

            execute_button.on_click(execute_grasp)
        last_report = -float("inf")
        duration = (
            packet["schedule"]["end_time"]
            if paired
            else sum(plan["durations_s"]) + len(plan["phases"]) * plan["settle_time_s"]
        )
        ready = False
        execution_live = False
        previous = time.monotonic()
        while True:
            now = time.monotonic()
            if tactile is not None:
                execution_live = execution_display_locked(root, execution_live)
                live.disabled = execution_live
                if execution_live:
                    live.value = True
            if playing.value and not (tactile is not None and live.value):
                progress.value = (progress.value + (now - previous) / duration * 100) % 100
            previous = now
            q = q56.copy()
            if paired:
                q = sample_shared_preview(packet, float(progress.value))
            else:
                q[block] = sample_plan(plan, float(progress.value))
            if tactile is not None:
                measured_q, forces, report = tactile.sample()
                progress.disabled = playing.disabled = phase.disabled = bool(live.value)
                q, visible_forces = display_frame(
                    q, sim.data.qpos[sim.qpos].copy(), measured_q, forces, live=live.value
                )
                overlay.update(visible_forces)
                report["display_mode"] = "measured" if live.value else "planned; forces hidden"
                report["execution_started"] = execution_live
                if now - last_report >= 1:
                    write_json(root / "tactile_state.json", report)
                    last_report = now
            sim.data.qpos[sim.qpos] = q
            mujoco.mj_forward(sim.model, sim.data)
            scene.update_from_mjdata(sim.data)
            label.content = (
                f"{'Execution · ' if execution_live else ''}**{report['pose_status']}**"
                if tactile is not None and live.value
                else f"**{phase_at_progress(plan, progress.value)}** · {side_label}"
            )
            if not ready:
                write_json(
                    root / "viewer_state.json",
                    preview_identity(packet, packet_path),
                )
                print("PREVIEW_URL=http://localhost:8089", flush=True)
                ready = True
            time.sleep(0.03)
    except KeyboardInterrupt:
        pass
    finally:
        if tactile is not None:
            tactile.close()
        server.stop()


if __name__ == "__main__":
    main()
