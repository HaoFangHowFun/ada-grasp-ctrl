"""Compact actual-state traces and read-only playback in the existing viewer."""

from dataclasses import asdict
import gzip
import json
from pathlib import Path
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from ada_grasp_ctrl.contact.simulation_forces import DisplayContact, SimulationForceSnapshot, unavailable
from ada_grasp_ctrl.paths import resolve_from_root
from ada_grasp_ctrl.placement.session import write_json
from ada_grasp_ctrl.robot_environment import DualArmModel


class TraceWriter:
    """Stream at visualization cadence; retain a terminal failure frame without physics replay."""

    def __init__(self, executor: object) -> None:
        self.executor = executor
        self.stream = gzip.open(executor.root / "replay.jsonl.gz", "wt")
        self.last_time = -float("inf")
        write_json(
            executor.root / "replay_metadata.json",
            dict(
                schema_version=1,
                candidate_id=executor.plan["candidate_id"],
                active_arms=executor.plan["active_arms"],
                object=executor.scene.config["object"],
                target=executor.plan.get("target"),
                initial_object_pose=executor.settled_pose.tolist(),
                joint_names=list(executor.scene.robot.joint_names),
                robot_snapshot=str(executor.scene.robot.directory),
                geometry_source="actual_time_stamped_mujoco_state",
                cadence_hz=30,
            ),
        )

    def append(self, row: dict, force: object = None, *, terminal: bool = False) -> None:
        stamp = row["time_s"]
        if not terminal and stamp - self.last_time < 1 / 30 - 1e-9:
            return
        if stamp < self.last_time:
            raise ValueError("Replay timestamp regressed")
        record = {k: row[k] for k in ("time_s", "phase", "q56", "object_pose")}
        record["forces"] = asdict(force) if force is not None else None
        record["contacts"] = row.get("contacts", [])
        self.stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
        self.last_time = stamp

    def close(self) -> None:
        self.stream.close()


def load_trace(path: Path) -> list[dict]:
    """Load recorded poses only; legacy forces remain explicitly unavailable."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    for index, row in enumerate(rows):
        q, pose = np.asarray(row["q56"]), np.asarray(row["object_pose"])
        if q.shape != (56,) or pose.shape != (4, 4) or not np.isfinite(q).all() or not np.isfinite(pose).all():
            raise ValueError(f"Invalid replay pose at frame {index}")
        if not np.isfinite(row["time_s"]) or (index and row["time_s"] < rows[index - 1]["time_s"]):
            raise ValueError(f"Invalid replay timestamp at frame {index}")
    return rows


class ValidationReplay:
    """Own private FK buffers and display overlays; never touch a live simulator."""

    def __init__(self, app: object, index: Path | None) -> None:
        self.app = app
        self.cases = [] if index is None else json.loads(index.read_text())["cases"]
        self.index = index
        self.active = self.playing = False
        self.rows, self.times = [], np.array([])
        self.mesh = None
        self.data = mujoco.MjData(app.builder.display.model)
        self.recorded_robot = None
        self.recorded_data = None
        self.robot_cache = {}
        self.saved_controls = []
        self.saved_visibility = []
        self.position = 0.0
        self.last_wall = time.monotonic()
        self.updating = False
        with app.server.gui.add_folder("Validation Replay", expand_by_default=False):
            self.mode = app.server.gui.add_dropdown("Arms", options=("All", "Single", "Both"))
            self.revision = app.server.gui.add_dropdown(
                "Revision", options=("All", *sorted({c["revision"] for c in self.cases}))
            )
            self.result = app.server.gui.add_dropdown(
                "Result", options=("All Cases", "Physical Placement Success", "Motion Completed")
            )
            self.case = app.server.gui.add_dropdown("Saved case", options=("No matching cases",))
            self.enable = app.server.gui.add_checkbox("Replay mode (read only)", initial_value=False)
            self.play = app.server.gui.add_button("Play / pause")
            self.restart = app.server.gui.add_button("Restart")
            self.seek = app.server.gui.add_slider("Time (s)", min=0.0, max=1.0, step=0.001, initial_value=0.0)
            self.speed = app.server.gui.add_dropdown("Speed", options=("0.5x", "1x", "2x", "4x"), initial_value="1x")
            self.info = app.server.gui.add_markdown(
                "Choose a saved actual execution. Planning-only cases have no executed replay."
            )
        for control in (self.mode, self.revision, self.result):
            control.on_update(self.filter)
        self.case.on_update(self.select)
        self.enable.on_update(self.toggle)
        self.play.on_click(self.toggle_play)
        self.restart.on_click(self.rewind)
        self.seek.on_update(self.scrub)
        self.filter()

    def filter(self, _: object = None) -> None:
        self.filtered = {
            c["id"]: c
            for c in self.cases
            if (self.mode.value == "All" or len(c["active_arms"]) == (1 if self.mode.value == "Single" else 2))
            and (self.revision.value == "All" or c["revision"] == self.revision.value)
            and (
                self.result.value == "All Cases"
                or (self.result.value == "Motion Completed" and c.get("motion_completed") is True)
                or (self.result.value == "Physical Placement Success" and c.get("physical_placement_success") is True)
            )
        }
        self.case.options = tuple(self.filtered) or ("No matching cases",)
        self.case.value = self.case.options[0]
        self.select()

    def select(self, _: object = None) -> None:
        with self.app.lock:
            self.playing = False
            entry = self.filtered.get(self.case.value)
            self.rows = []
            if entry is None or not entry.get("trace"):
                self.info.content = "No executed replay (planning-only or no recorded trajectory)."
                if self.mesh is not None:
                    self.mesh.visible = False
                return
            trace = Path(entry["trace"])
            if not trace.is_absolute():
                trace = self.index.parent / trace
            self.rows = load_trace(trace)
            self.load_kinematics(entry, trace)
            self.times = np.asarray([r["time_s"] for r in self.rows])
            self.position = 0.0
            self.last_wall = time.monotonic()
            if not self.rows:
                self.info.content = "No executed frames."
                return
            self.seek.max = max(0.001, float(self.times[-1] - self.times[0]))
            self.seek.value = 0.0
            if self.mesh is not None:
                self.mesh.remove()
            obj = entry["object"]
            mesh = trimesh.load(resolve_from_root(obj["mesh"]), process=False)
            self.mesh = self.app.server.scene.add_mesh_simple(
                "/validation_replay/object",
                vertices=np.asarray(mesh.vertices) * obj.get("scale", 1.0),
                faces=np.asarray(mesh.faces),
                color=(70, 180, 90),
                visible=self.active,
            )
            self.info.content = (
                f"**{entry['id']}** · {entry['revision']} · {entry.get('status', 'unknown')}\n\n"
                f"Motion completed: {entry.get('motion_completed')} · Physical placement: "
                f"{entry.get('physical_placement_success', 'unknown')} · Failure: {entry.get('failure_phase')}\n\n"
                "Actual executed frames; forces unavailable where not recorded."
            )

    def load_kinematics(self, entry: dict, trace: Path) -> None:
        """Use the recorded robot calibration, including legacy plan references.

        The live viewer may have applied newer base or hand-mount calibration.
        Its geometry handles can be reused, but its FK cannot reconstruct the
        recorded world poses. Keep recorded FK and display buffers independent.
        """
        snapshot = entry.get("robot_snapshot")
        metadata_path = trace.parent / "replay_metadata.json"
        if snapshot is None and metadata_path.exists():
            snapshot = json.loads(metadata_path.read_text()).get("robot_snapshot")
        if snapshot is None and entry.get("source"):
            source = resolve_from_root(entry["source"])
            plan_path = source / "simulation_plan.json"
            boundary_path = source / "release_boundary.json"
            plan = (
                json.loads(plan_path.read_text())
                if plan_path.exists()
                else json.loads(boundary_path.read_text()).get("plan", {})
                if boundary_path.exists()
                else {}
            )
            snapshot = next(
                (str(Path(p).parent) for p in plan.get("references", {}) if Path(p).name == "model.urdf"), None
            )
        self.recorded_robot = self.recorded_data = None
        if snapshot is None:
            return
        path = resolve_from_root(snapshot)
        if path not in self.robot_cache:
            self.robot_cache[path] = DualArmModel.load(path)
        robot = self.robot_cache[path]
        self.recorded_robot = robot
        self.recorded_data = mujoco.MjData(robot.mj_model)
        mapping = robot.mapping_for(robot.mj_model)
        self.recorded_qpos = np.array([mapping[n]["qpos"] for n in robot.joint_names])
        display = self.app.builder.display
        self.display_body_ids = np.array(
            [i for i in range(display.model.nbody) if display.model.body(i).name.startswith(("left_", "right_"))]
        )
        self.recorded_body_ids = np.array(
            [robot.mj_model.body(display.model.body(int(i)).name).id for i in self.display_body_ids]
        )

    def update_kinematics(self, q: list[float]) -> None:
        """Publish recorded world transforms in the live renderer's body ordering."""
        display = self.app.builder.display
        self.data.qpos[display.qpos] = q
        mujoco.mj_forward(display.model, self.data)
        if self.recorded_robot is None:
            return
        self.recorded_data.qpos[self.recorded_qpos] = q
        mujoco.mj_forward(self.recorded_robot.mj_model, self.recorded_data)
        for field in ("xpos", "xquat", "xmat"):
            getattr(self.data, field)[self.display_body_ids] = getattr(self.recorded_data, field)[
                self.recorded_body_ids
            ]

    def toggle(self, _: object = None) -> None:
        with self.app.lock:
            if self.enable.value:
                if self.app.state in (
                    "EXECUTING",
                    "HOLDING",
                    "SETTLING",
                    "PLANNING",
                    "PLACEMENT_PREPARING",
                    "RESETTING",
                ):
                    self.info.content = "Replay is available while the live owner is idle."
                    self.enable.value = False
                    return
                if self.active:
                    return
                controls = [
                    *self.app.edit_controls,
                    self.app.execute_button,
                    self.app.reset_button,
                    self.app.phase,
                    self.app.progress,
                ]
                panel = getattr(self.app, "panel", None)
                if panel is not None:
                    for value in vars(panel).values():
                        for control in value if isinstance(value, (list, tuple)) else (value,):
                            if hasattr(control, "disabled"):
                                controls.append(control)
                unique = {id(control): control for control in controls}
                self.saved_controls = [(control, control.disabled) for control in unique.values()]
                visual = getattr(self.app, "pregrasp_visual", None)
                self.saved_visibility = [(frame, frame.visible) for frame in getattr(visual, "frames", {}).values()]
                for frame, _visible in self.saved_visibility:
                    frame.visible = False
                for control, _disabled in self.saved_controls:
                    control.disabled = True
                self.active = True
                self.last_wall = time.monotonic()
                if self.app.object_handle:
                    self.app.object_handle.visible = False
            else:
                self.active = self.playing = False
                for control, disabled in self.saved_controls:
                    control.disabled = disabled
                self.saved_controls = []
                for frame, visible in self.saved_visibility:
                    frame.visible = visible
                self.saved_visibility = []
                if self.mesh:
                    self.mesh.visible = False
                if self.app.object_handle:
                    self.app.object_handle.visible = True
                display = self.app.builder.display
                self.app.view.update_from_mjdata(display.data)
                self.app.arm_visuals.update(display.data)
                if self.app.force_overlay:
                    self.app.force_overlay.clear()

    def toggle_play(self, _: object = None) -> None:
        self.playing = self.active and not self.playing
        self.last_wall = time.monotonic()

    def rewind(self, _: object = None) -> None:
        self.position = 0.0
        self.seek.value = 0.0
        self.last_wall = time.monotonic()

    def scrub(self, _: object = None) -> None:
        if not self.updating:
            self.position = float(self.seek.value)
            self.last_wall = time.monotonic()

    def render(self) -> None:
        if not self.rows:
            return
        now = time.monotonic()
        if self.playing:
            self.position = min(self.seek.max, self.position + (now - self.last_wall) * float(self.speed.value[:-1]))
            if self.position == self.seek.max:
                self.playing = False
        self.last_wall = now
        index = min(
            len(self.rows) - 1,
            max(0, int(np.searchsorted(self.times, self.times[0] + self.position, side="right")) - 1),
        )
        row = self.rows[index]
        self.update_kinematics(row["q56"])
        self.app.view.update_from_mjdata(self.data)
        self.app.arm_visuals.update(self.data)
        pose = np.asarray(row["object_pose"])
        self.mesh.visible = True
        self.mesh.position = pose[:3, 3]
        self.mesh.wxyz = Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]]
        force = row.get("forces")
        snapshot = (
            SimulationForceSnapshot(
                force["timestamp"],
                tuple(DisplayContact(**c) for c in force["contacts"]),
                tuple(force.get("errors", ())),
            )
            if force
            else unavailable(row["time_s"], "Not recorded in this trace")
        )
        if self.app.force_overlay:
            self.app.force_overlay.update(snapshot)
        self.updating = True
        self.seek.value = self.position
        self.updating = False
