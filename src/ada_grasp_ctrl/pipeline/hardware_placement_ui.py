"""One hardware placement viewer and review owner; capture/planning never publish motion."""

from copy import copy, deepcopy
from collections.abc import Callable
import os
from pathlib import Path
import threading
import time

import mujoco
import numpy as np
from mjviser import ViserMujocoScene

from ada_grasp_ctrl.grasp_selection.adapters.dexlearn import file_hash, read_json
from ada_grasp_ctrl.grasp_selection.cli import write_json
from ada_grasp_ctrl.paths import resolve_from_root
from ada_grasp_ctrl.placement.session import PlacementSession
from ada_grasp_ctrl.placement.target import transform_points
from ada_grasp_ctrl.placement.target_ui import PlacementTargetPanel
from ada_grasp_ctrl.placement.workflow import prepare_session, run_uop
from ada_grasp_ctrl.motion_planning.placement_collision import PlanningScene
from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure
from ada_grasp_ctrl.ros_execution.trajectory import DT
from .dual_inference import infer_live_sides
from .dual_scene import live_scene
from .dual_viewer import create_server, add_measured_table, sample_shared_preview
from .dual_packet import load_execution_packet, preview_identity
from .hardware_placement import prepare_geometry, select_endpoints
from .nominal_placement import connect_manual_start, plan_nominal, preview_nominal
from .timed_artifacts import export_timed_selection, selection_sources
from .observation import read_observation
from .plan import check_start


def captured_session(obj: Path, destination: Path) -> PlacementSession:
    """Bind single-camera or fused observations to the existing immutable UOP session."""
    destination.mkdir()
    info, points, _ = read_observation(obj)
    if info.get("source_type") != "multi_camera_fused":
        return prepare_session(obj, destination)
    source = info["multi_camera"]
    fused = Path(source["fused_path"])
    plane_path = Path(info["plane_path"])
    if file_hash(fused) != source["fused_sha256"] or file_hash(plane_path) != info["plane_sha256"]:
        raise ValueError("Fused observation or calibrated table changed")
    with np.load(fused, allow_pickle=False) as archive, np.load(obj / "object.npz", allow_pickle=False) as selected:
        environment = archive["points_world_m"]
        indices = selected["source_indices"]
        if not np.array_equal(environment[indices], points):
            raise ValueError("Fused object differs from captured cloud")
        plane = read_json(plane_path)
        np.savez_compressed(
            destination / "snapshot.npz",
            object_points_world_m=points,
            environment_points_world_m=environment,
            object_source_indices=indices,
            table_normal_world=plane["normal_xyz"],
            T_world_color=selected["T_world_color"],
        )
    metadata = dict(
        frame_id="world",
        unit="m",
        source_type="multi_camera_fused",
        calibration=info["extrinsics"],
        snapshot_sha256=file_hash(destination / "snapshot.npz"),
        source_object_sha256=info["object_sha256"],
        table_plane_sha256=info["plane_sha256"],
        target_support_normal=(-np.asarray(plane["normal_xyz"])).tolist(),
    )
    write_json(destination / "source_object.json", info)
    write_json(destination / "table_plane.json", plane)
    session = PlacementSession(destination, points, info["object_sha256"], metadata)
    session.save_candidates()
    return session


def execution_progress(packet: dict, execution: dict) -> float:
    """Keep startup alignment at the source pose rather than indexing the final stage."""
    index = execution["index"]
    if execution["phase"] == "start_alignment" and index == -1:
        return 0.0
    if type(index) is not int or not 0 <= index < len(packet["schedule"]["stages"]):
        raise ValueError("Execution stage index differs from reviewed schedule")
    stage = packet["schedule"]["stages"][index]
    if execution["phase"] != stage["phase"]:
        raise ValueError("Execution phase differs from reviewed schedule")
    return (
        100 * (stage["stage_start_time"] + execution["progress"] * stage["duration_s"]) / packet["schedule"]["end_time"]
    )


def preview_object(packet: dict, robot: object, q: np.ndarray, progress: float) -> tuple[dict, np.ndarray]:
    """Use the final timed packet for phase and explicitly predicted object pose."""
    from .bimanual_placement import interpolate_pose
    from ada_grasp_ctrl.ros_execution.motion import smoothstep

    schedule, nominal = packet["schedule"], packet["nominal_plan"]
    now = progress / 100 * schedule["end_time"]
    stage = next((s for s in schedule["stages"] if now <= s["settled_time"]), schedule["stages"][-1])
    if "object_waypoints" in stage:
        cursor = max(0.0, (now - stage["stage_start_time"]) / DT)
        for i, ticks in enumerate(stage["segment_ticks"]):
            if cursor <= ticks:
                return stage, interpolate_pose(
                    np.asarray(stage["object_waypoints"][i]),
                    np.asarray(stage["object_waypoints"][i + 1]),
                    smoothstep(cursor / ticks),
                )
            cursor -= ticks
        return stage, np.asarray(stage["object_waypoints"][-1])
    if stage["object_attached"]:
        side = nominal["active_arms"][0]
        return stage, robot.fk(q, side) @ np.linalg.inv(nominal["attachments"][side])
    return stage, np.asarray(stage["nominal_object_end"])


class HardwarePlacementPanel(PlacementTargetPanel):
    """Reuse face/XY controls and publish only the confirmed motion-feasible winner."""

    def confirm(self, _: object = None) -> None:
        with self.lock:
            if not self.active or self.executing or self.confirm_button.disabled:
                return
            try:
                self.invalidate()
                target = self.geometry.resolve(self.session, [s.value for s in self.xy], self.revision)
                self.session.confirm()
                destination = self.session.root / f"target_{self.revision:04d}"
                destination.mkdir()
                write_json(destination / "placement_target.json", target)
                revision = self.revision
                self.confirm_button.disabled = True
                self.edit_button.disabled = False
                self.app.transition("PREPARING", "Inference, placement selection and full trajectory planning")
            except (ValueError, OSError) as error:
                self.notice.content = str(error)
                return

        def canceled() -> bool:
            return not self.active or revision != self.revision or self.processes.cancel.is_set()

        def prepare() -> None:
            try:
                with self.worker_lock:
                    if canceled():
                        return
                    packet_path, selection = self.app.prepare(target, destination, canceled)
                    if canceled():
                        return
                    packet = load_execution_packet(packet_path) if packet_path else None
                with self.lock:
                    if canceled():
                        return
                    self.app.report.update(
                        selection_status=selection["status"],
                        planning_attempts=selection["planning_attempts"],
                        endpoint_feasible_branch_count=selection["endpoint_feasible_branch_count"],
                    )
                    if selection["selected"] is None:
                        motion_failed = selection["status"] == "no_motion_feasible_candidate"
                        failure = (
                            selection["planning_attempts"][-1]
                            if motion_failed and selection["planning_attempts"]
                            else {}
                        )
                        reason = str(failure.get("reason", ""))[:220]
                        self.app.transition(
                            "NO_MOTION_FEASIBLE_GRASP" if motion_failed else "NO_FEASIBLE_GRASP",
                            f"All branches failed. Last {failure.get('stage')}: {reason}. See planning_attempts.json."
                            if motion_failed
                            else "No feasible grasp-to-place candidate. Edit the target.",
                        )
                        return
                    self.endpoint = selection["selected"]
                    self.app.report.update(
                        packet_path=str(packet_path) if packet_path else None,
                        candidate_id=self.endpoint["candidate_id"],
                        seed_index=self.endpoint["seed_index"],
                        effort=self.endpoint["effort"],
                        selected_mode=selection["hierarchical_report"]["selected_mode"],
                        execution_mode=self.endpoint["candidate"].get(
                            "execution_mode", selection["hierarchical_report"]["selected_mode"]
                        ),
                        selected_side=self.endpoint["selected_side"],
                        required_arms=self.endpoint["required_arms"],
                        physical_execution_verified=False,
                    )
                    self.app.plan, self.app.plan_root = packet, destination
                    self.app.packet_path = packet_path
                    self.target_cloud.points = transform_points(self.session.points, target)
                    self.target_cloud.visible = True
                    if self.app.tactile:
                        self.app.live.value = False
                    self.app.reviewed = None
                    if packet is None:
                        self.app.intent = read_json(destination / "nominal_plan.json")
                        self.app.selection = selection
                        self.app.intent_sources = read_json(destination / "manipulation_sources.json")
                        self.app.show_phases(self.app.intent)
                        self.app.summary.content = (
                            f"**{self.endpoint['candidate_id']} · {self.app.report['execution_mode']}**"
                            " · Pregrasp and carry"
                        )
                        self.notice.content = (
                            "Manually position active arms near Pregrasp, then return to automatic mode."
                        )
                        self.app.transition("AWAITING_MANUAL_POSITIONING")
                    else:
                        self.app.show_phases(packet)
                        self.app.summary.content = (
                            f"**{self.app.report['execution_mode']} · {packet['plan_identity']['candidate_id']}**"
                            f" · effort {self.endpoint['effort']:.6f} rad²"
                        )
                        self.notice.content = "Review the full trajectory before execution."
                        self.app.transition("PREVIEW_READY")
            except Exception as error:
                write_json(
                    destination / "failure.json", dict(error=f"{type(error).__name__}: {error}", canceled=canceled())
                )
                with self.lock:
                    if not canceled():
                        self.app.transition("FAILED", str(error))

        self.app.worker = threading.Thread(target=prepare, daemon=True)
        self.app.worker.start()

    def begin_execution(self) -> None:
        """Freeze the same reviewed target and its controls for the execution owner."""
        if self.endpoint is None or self.app.plan["nominal_plan"]["target"]["target_revision"] != self.revision:
            raise ValueError("Reviewed target revision changed")
        self.executing = True
        for control in (self.choice, self.run_button, self.confirm_button, self.edit_button, *self.xy):
            control.disabled = True
        self.marker.visible = False


class HardwarePlacementApp:
    """The existing Execute interaction authorizes only the exact displayed packet."""

    def __init__(
        self,
        args: object,
        config: dict,
        root: Path,
        processes: object,
        report: dict,
        obj: Path,
        state_path: Path,
        snapshot: object,
    ) -> None:
        self.args, self.config, self.root, self.owner, self.report = args, config, root, processes, report
        self.obj, self.state_path, self.snapshot = obj, state_path, snapshot
        self.lock = threading.RLock()
        self.owner.cancel = threading.Event()
        self.worker = None
        self.plan = self.plan_root = self.packet_path = self.reviewed = None
        self.intent = self.selection = None
        self.refresh_count = 0
        self.rows = self.native = None
        self.finished = False
        self.placement_execute = True  # Full trajectory controls also in non-motion modes.
        self.motion_enabled = bool(args.placement_execute and not (args.preview_only or args.export_only))
        self.state_data = read_json(state_path)
        self.attempt = root
        info, points, _ = read_observation(obj)
        plane = read_json(Path(info["plane_path"]))
        self.robot, _ = live_scene(resolve_from_root(config["robot_snapshot"]), self.state_data, plane)
        self.observation, geometry, self.sim = prepare_geometry(self.robot, self.state_data, points, plane, config)
        # Rendering and live FK must never mutate the captured planning buffers.
        self.display_data = mujoco.MjData(self.sim.model)
        mujoco.mj_copyData(self.display_data, self.sim.model, self.sim.data)
        self.display_robot = copy(self.robot)
        self.display_robot.pin_data = self.robot.pin_model.createData()
        self.session = captured_session(obj, root / "placement")
        self.server = create_server()
        self.tactile = None
        try:
            add_measured_table(self.server, self.sim.model, plane)
            self.scene = ViserMujocoScene(self.server, self.sim.model, num_envs=1)
            self.scene.camera_tracking_enabled = False
            self.scene.geom_groups_visible[0] = False
            self.scene.geom_groups_visible[3] = False
            self.scene._sync_visibilities()
            self.summary = self.server.gui.add_markdown("")
            self.status = self.server.gui.add_markdown("Select placement face and destination.")
            self.progress = self.server.gui.add_slider("Playback (%)", min=0, max=100, step=0.1, initial_value=0.0)
            self.playing = self.server.gui.add_checkbox("Play", initial_value=False)
            self.phase = self.server.gui.add_dropdown("Phase", options=("approach",), initial_value="approach")
            self.phase.on_update(self.jump_phase)
            self.execute_button = self.server.gui.add_button(
                "Execute Grasp-to-Place", disabled=True, visible=self.motion_enabled
            )
            self.execute_button.on_click(self.execute)
            self.refresh_button = self.server.gui.add_button(
                "Update Robot State & Plan", disabled=True, visible=bool(config.get("simplified"))
            )
            self.refresh_button.on_click(self.refresh_start)
            from .mpc_ui import MPCControls

            self.mpc_controls = MPCControls(self.server, config)
            uop_root = resolve_from_root(args.uop_root or os.getenv("UOP_NET_ROOT") or "../uop-net")
            python = resolve_from_root(args.uop_python) if args.uop_python else uop_root / ".venv/bin/python"
            self.panel = HardwarePlacementPanel(
                self,
                self.session,
                lambda: run_uop(self.session, uop_root, python, config.get("seed", 4)),
                self.state_data,
                geometry=geometry,
                processes=processes,
            )
            if config.get("multi_camera"):
                from ada_grasp_ctrl.experiments.multi_camera_preview import add_layers

                add_layers(self.server, root / "multi_camera", fused_visible=False)
            if config.get("tactile"):
                from .dual_tactile import DualTactile
                from ada_grasp_ctrl.contact.force_display import ForceOverlay

                self.tactile = DualTactile.start(config, self.display_robot)
                self.live = self.server.gui.add_checkbox("Live measured pose + tactile", initial_value=True)
                self.overlay = ForceOverlay(self.server, hardware=True)
            self.transition("PLACEMENT_EDITING")
        except BaseException:
            self.close()
            raise

    def transition(self, state: str, message: str = "") -> None:
        if state == "PREVIEW_READY":
            self.mpc_controls.preview(self.plan)
        if state == "PLACEMENT_EDITING":
            if hasattr(self, "mpc_controls"):
                self.mpc_controls.reset()
            self.intent = self.selection = None
            self.packet_path = self.reviewed = None
            for field in (
                "packet_path",
                "candidate_id",
                "seed_index",
                "effort",
                "selected_mode",
                "execution_mode",
                "selected_side",
                "required_arms",
                "selection_status",
                "planning_attempts",
                "endpoint_feasible_branch_count",
            ):
                self.report.pop(field, None)
        if self.config.get("simplified"):
            self.mpc_controls.enabled.disabled = self.mpc_controls.force.disabled = True
            self.mpc_controls.status.content = "Simplified placement · nominal only"
        self.refresh_button.disabled = not self.config.get("simplified") or state not in (
            "AWAITING_MANUAL_POSITIONING",
            "PREVIEW_READY",
        )
        self.state = state
        self.execute_button.disabled = True
        self.status.content = message or state.replace("_", " ").title()
        self.report.update(status=state.lower())
        if message:
            self.report["status_detail"] = message
        else:
            self.report.pop("status_detail", None)
        write_json(self.root / "run_report.json", self.report)

    def show_phases(self, preview: dict) -> None:
        self.playing.value = False
        self.phase.options = tuple(s["phase"] for s in preview["schedule"]["stages"])
        self.phase.value = self.phase.options[0]
        self.progress.value = 0

    def jump_phase(self, _: object = None) -> None:
        preview = self.plan or self.intent
        if preview is not None:
            stage = next(s for s in preview["schedule"]["stages"] if s["phase"] == self.phase.value)
            self.progress.value = 100 * stage["stage_start_time"] / preview["schedule"]["end_time"]

    def prepare(self, target: dict, destination: Path, canceled: Callable[[], bool]) -> tuple[Path | None, dict]:
        """Try sorted endpoint branches, exporting only the first complete checked path.

        Cancellation and unexpected errors propagate; candidate-local motion failures
        remain attributable in planning_attempts.json. Publication belongs to the panel
        under the target revision lock, after packet validation.
        """

        def guard() -> None:
            if canceled():
                raise InterruptedError("Hardware placement preparation canceled")

        guard()
        if self.rows is None:
            self.rows = infer_live_sides(self.obj, self.config, self.owner, self.root)
            if self.config.get("grasp_model") == "native_multimode":
                self.native = read_json(self.root / "candidates.json")
        guard()
        attempts, nominal = [], None

        def try_branch(mode: str, branch: dict) -> bool:
            nonlocal nominal
            guard()
            began = time.monotonic()
            attempt = dict(
                mode=mode, candidate_id=branch["candidate_id"], seed_index=branch["seed_index"], effort=branch["effort"]
            )
            try:
                planned = plan_nominal(
                    PlanningScene(self.sim, branch["required_arms"]),
                    branch,
                    target,
                    self.observation.source_pose,
                    self.state_data["full_positions_rad"],
                    self.config,
                    canceled=canceled,
                )
            except CandidatePlanningFailure as error:
                guard()
                attempt.update(status="failed", stage=error.stage, reason=error.reason)
            else:
                guard()
                nominal = planned
                attempt.update(status="success", stage="complete", reason=None)
            attempt["elapsed_s"] = time.monotonic() - began
            attempts.append(attempt)
            write_json(destination / "planning_attempts.json", dict(attempts=attempts))
            return nominal is not None

        selection, batch, audit = select_endpoints(
            self.sim,
            self.observation,
            self.state_data,
            self.rows,
            target,
            self.config,
            native_diagnostics=self.native,
            canceled=canceled,
            branch_gate=try_branch,
        )
        guard()
        audit["planning_attempts"] = deepcopy(attempts)
        selection["hierarchical_report"] = deepcopy(audit)
        selection["planning_attempts"] = deepcopy(attempts)
        selection["endpoint_feasible_branch_count"] = audit["endpoint_feasible_branch_count"]
        write_json(destination / "selection.json", selection)
        write_json(destination / "canonical_candidates.json", batch)
        write_json(destination / "hierarchical_selection.json", audit)
        if selection["selected"] is None:
            return None, selection
        if nominal is None:
            raise RuntimeError("Selected branch has no complete nominal plan")
        write_json(destination / "nominal_plan.json", nominal)
        guard()
        if self.config.get("simplified"):
            paths = selection_sources(
                self.robot, self.state_path, self.obj, self.root / "candidates.json", destination / "selection.json"
            )
            paths.append(destination / "nominal_plan.json")
            write_json(destination / "manipulation_sources.json", {str(p): file_hash(p) for p in paths})
            return None, selection
        path = export_timed_selection(
            self.robot,
            self.sim,
            selection,
            self.state_path,
            self.obj,
            self.config,
            destination / "export",
            self.root / "candidates.json",
            nominal=nominal,
        )
        guard()
        return path, selection

    def refresh_start(self, _: object = None) -> None:
        """Invalidate the last review, then publish only the current target revision's checked connector."""
        with self.lock:
            if self.intent is None or self.state not in ("AWAITING_MANUAL_POSITIONING", "PREVIEW_READY"):
                return
            self.refresh_count += 1
            label = f"manual_state_{self.refresh_count:04d}"
            intent, selection, destination, sources = self.intent, self.selection, self.plan_root, self.intent_sources
            self.packet_path = self.reviewed = self.plan = None
            self.report.pop("packet_path", None)
            write_json(self.root / "viewer_state.json", dict(status="review_invalidated"))
            self.show_phases(intent)
            self.transition("PLANNING_SHORT_APPROACH")

        def canceled() -> bool:
            return self.intent is not intent or not self.panel.active or self.owner.cancel.is_set()

        def work() -> None:
            try:
                with self.panel.worker_lock:
                    state_path = self.snapshot(label)
                    measured = read_json(state_path)
                    if canceled():
                        return
                    if measured["full_joint_names"] != intent["full_joint_names"] or measured["full_positions_rad"] != (
                        measured["sides"]["left"]["positions_rad"] + measured["sides"]["right"]["positions_rad"]
                    ):
                        raise ValueError("Measured full configuration and side records differ")
                    if measured["environment"] != "hardware" or any(
                        file_hash(Path(p)) != h for p, h in sources.items()
                    ):
                        raise ValueError("Manipulation source changed; recapture and replan")
                    nominal = connect_manual_start(
                        PlanningScene(self.sim, intent["active_arms"]), intent, measured["full_positions_rad"], canceled
                    )
                    path = export_timed_selection(
                        self.robot,
                        self.sim,
                        selection,
                        state_path,
                        self.obj,
                        self.config,
                        destination / label,
                        self.root / "candidates.json",
                        nominal=nominal,
                        reviewed_sources=sources,
                    )
                    packet = load_execution_packet(path)
                with self.lock:
                    if canceled():
                        return
                    self.packet_path, self.plan = path, packet
                    self.report["packet_path"] = str(path)
                    self.show_phases(packet)
                    if self.tactile:
                        self.live.value = False
                    self.panel.notice.content = "Review the measured start and Short Approach before Execute."
                    self.transition("PREVIEW_READY")
            except Exception as error:
                with self.lock:
                    if not canceled():
                        self.transition("AWAITING_MANUAL_POSITIONING", str(error))

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def execute(self, _: object = None) -> None:
        with self.lock:
            if not self.motion_enabled or self.state != "PREVIEW_READY" or self.execute_button.disabled:
                return
            if self.reviewed != preview_identity(self.plan, self.packet_path):
                raise ValueError("Displayed hardware packet changed")
            from .mpc_ui import execution_settings

            mpc_path = execution_settings(
                self.config, self.mpc_controls.freeze(self.plan), self.packet_path, self.plan_root / "mpc_settings.json"
            )
            self.panel.begin_execution()
            self.transition("EXECUTING")
            packet, path, destination, reviewed = (
                deepcopy(self.plan),
                self.packet_path,
                self.plan_root,
                self.reviewed.copy(),
            )
            if self.tactile:
                self.live.value = True
                self.live.disabled = True

        def work() -> None:
            try:
                label = f"before_execute_{self.refresh_count:04d}" if self.intent else "before_execute"
                fresh = read_json(self.snapshot(label))
                try:
                    for side in ("left", "right"):
                        check_start(fresh["sides"][side]["positions_rad"], packet["snapshot"][side]["positions_rad"])
                except ValueError as error:
                    if self.intent is None:
                        raise
                    with self.lock:
                        self.panel.executing = False
                        self.panel.edit_button.disabled = False
                        self.packet_path = self.reviewed = self.plan = None
                        self.report.pop("packet_path", None)
                        write_json(self.root / "viewer_state.json", dict(status="review_invalidated"))
                        self.show_phases(self.intent)
                        if self.tactile:
                            self.live.disabled = self.live.value = False
                        self.transition("AWAITING_MANUAL_POSITIONING", f"{error}. Update Robot State & Plan.")
                    return
                if load_execution_packet(path) != packet or preview_identity(packet, path) != reviewed:
                    raise ValueError("Reviewed packet/source changed")
                self.report.update(execution_started=True)
                write_json(self.root / "run_report.json", self.report)
                self.owner.run(
                    [
                        self.config["ros_python"],
                        "-m",
                        "ada_grasp_ctrl.ros_execution.shared_hardware",
                        "--targets",
                        str(path),
                        "--reviewed-sha256",
                        reviewed["packet_sha256"],
                        "--ros-domain-id",
                        str(self.config["ros_domain_id"]),
                        "--output-root",
                        str(destination / "shared_executor"),
                        "--mpc-settings",
                        mpc_path,
                    ],
                    "shared_executor",
                    ros=True,
                    timeout=3000,
                )
                self.report["execution"] = read_json(destination / "shared_executor/run_report.json")
                info = self.report["execution"].get("mpc")
                if info and not self.intent:
                    self.mpc_controls.status.content = (
                        f"MPC {info['status']} · {info['mode']} · {info['target_normal_force']:g} N · {info['reason']}"
                    )
                self.playing.value = False
                self.progress.value = 100
                self.transition("COMPLETED")
            except Exception as error:
                report_path = destination / "shared_executor/run_report.json"
                if report_path.is_file():
                    self.report["execution"] = read_json(report_path)
                self.transition("FAILED", str(error))

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def run(self) -> None:
        print("PREVIEW_URL=http://localhost:8089", flush=True)
        previous, last_report = time.monotonic(), 0.0
        while not self.finished:
            now = time.monotonic()
            with self.lock:
                q = np.asarray(self.state_data["full_positions_rad"])
                execution = None
                if self.state == "EXECUTING" and self.plan_root:
                    try:
                        execution = read_json(self.plan_root / "shared_executor/execution_state.json")
                        if execution["source_schedule_sha256"] != self.plan["source_schedule_sha256"]:
                            execution = None
                    except (OSError, ValueError, KeyError):
                        execution = None
                    if execution:
                        self.progress.value = execution_progress(self.plan, execution)
                        self.status.content = f"Executing {execution['phase']} · nominal/predicted object pose"
                self.progress.disabled = self.playing.disabled = self.phase.disabled = self.state == "EXECUTING"
                preview = self.plan or self.intent
                if preview:
                    if self.playing.value and self.state in ("PREVIEW_READY", "AWAITING_MANUAL_POSITIONING"):
                        self.progress.value = (
                            self.progress.value + (now - previous) / preview["schedule"]["end_time"] * 100
                        ) % 100
                    if self.plan:
                        q = sample_shared_preview(self.plan, self.progress.value)
                        stage, pose = preview_object(self.plan, self.display_robot, q, self.progress.value)
                    else:
                        q, pose = preview_nominal(self.intent, self.display_robot, self.progress.value)
                    transform = pose @ np.linalg.inv(self.observation.source_pose)
                    self.panel.cloud.points = self.session.points @ transform[:3, :3].T + transform[:3, 3]
                    if self.state == "PREVIEW_READY":
                        self.status.content = f"{stage['phase']} · nominal/predicted object pose"
                if execution and not self.tactile:
                    from ada_grasp_ctrl.ros_execution.settings import DEFAULTS

                    if 0 <= now - execution["monotonic_time"] <= DEFAULTS["feedback_timeout"]:
                        q = np.array(sum((execution["feedback"][s]["positions_rad"] for s in ("left", "right")), []))
                    else:
                        q = self.display_data.qpos[self.sim.qpos].copy()
                if self.tactile:
                    from .dual_tactile import display_frame

                    measured, forces, diagnostics = self.tactile.sample()
                    q, visible = display_frame(
                        q, self.display_data.qpos[self.sim.qpos].copy(), measured, forces, live=self.live.value
                    )
                    self.overlay.update(visible)
                    self.progress.disabled = self.playing.disabled = self.phase.disabled = (
                        self.live.value or self.state == "EXECUTING"
                    )
                    if now - last_report >= 1:
                        write_json(self.root / "tactile_state.json", diagnostics)
                        last_report = now
                self.display_data.qpos[self.sim.qpos] = q
                mujoco.mj_forward(self.sim.model, self.display_data)
                self.scene.update_from_mjdata(self.display_data)
                displaying_plan = not (self.tactile and self.live.value)
                if self.plan and self.state == "PREVIEW_READY" and self.reviewed is None and displaying_plan:
                    self.reviewed = preview_identity(self.plan, self.packet_path)
                    write_json(self.root / "viewer_state.json", self.reviewed)
                    self.execute_button.disabled = not self.motion_enabled
                    if self.args.export_only:
                        self.report["status"] = "exported"
                        return
            previous = now
            self.owner.check_services()
            time.sleep(0.03)

    def close(self) -> None:
        self.owner.cancel.set()
        if hasattr(self, "panel"):
            self.panel.active = False
        if self.tactile:
            self.tactile.close()
        self.server.stop()


def run_hardware_placement(
    args: object,
    config: dict,
    root: Path,
    processes: object,
    report: dict,
    obj: Path,
    state_path: Path,
    snapshot: object,
) -> None:
    """Enter capture-bound UI; only explicit CLI authorization plus Execute can dispatch."""
    app = HardwarePlacementApp(args, config, root, processes, report, obj, state_path, snapshot)
    try:
        app.run()
    finally:
        app.close()
