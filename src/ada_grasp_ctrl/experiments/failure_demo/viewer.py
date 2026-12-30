"""Loopback Viser experiment browser. One display thread owns all scene updates."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from queue import Empty, Queue
import threading
import time
from uuid import uuid4

import mujoco
from mjviser import ViserMujocoScene
import numpy as np
import viser

from ada_grasp_ctrl.contact.simulation_forces import DisplayContact, SimulationForceOverlay, SimulationForceSnapshot
from .display import CAMERA, display_model
from .episode import execute, read
from .video import export


class Viewer:
    def __init__(self, server: viser.ViserServer, root: Path) -> None:
        self.server, self.root = server, root
        self.entries = read(root / "manifest.json")["episodes"]
        self.events = Queue()
        self.jobs = ThreadPoolExecutor(max_workers=1)
        self.job = None
        self.live = False
        self.cancel = threading.Event()
        self.gate = threading.Event()
        self.latest = None
        self.playing = False
        self.reset_pending = False
        self.index = 0
        self.mode = "Recorded"
        az, el = np.deg2rad([CAMERA["azimuth"], CAMERA["elevation"]])
        center = np.asarray(CAMERA["lookat"])
        server.initial_camera.position = center - CAMERA["distance"] * np.array(
            [np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)]
        )
        server.initial_camera.look_at = center
        server.initial_camera.up = (0, 0, 1)
        gui = server.gui
        self.case = gui.add_dropdown("Experiment", options=list(dict.fromkeys(e["case"] for e in self.entries)))
        self.condition = gui.add_dropdown("Recording", options=self.labels())
        self.multiplier = gui.add_slider("Custom physical multiplier", min=1, max=5, step=0.1, initial_value=3)
        self.overlay = SimulationForceOverlay(server)
        self.hud = gui.add_markdown("")
        self.show = gui.add_checkbox("Show diagnostics", initial_value=True)
        self.run = gui.add_button("Run Experiment")
        self.replay = gui.add_button("Replay")
        self.pause = gui.add_button("Pause")
        self.resume = gui.add_button("Resume")
        self.reset = gui.add_button("Reset")
        self.timeline = gui.add_slider("Recorded timeline (%)", min=0, max=100, step=0.01, initial_value=0)
        self.speed = gui.add_dropdown(
            "Playback / export speed", options=["0.25×", "0.5×", "1×", "2×"], initial_value="1×"
        )
        self.save = gui.add_button("Save Video")
        self.notice = gui.add_markdown("")
        for name in ("run", "replay", "pause", "resume", "reset", "save"):
            getattr(self, name).on_click(lambda event, n=name: self.events.put(n))
        for name in ("case", "condition", "timeline", "show", "speed", "multiplier"):
            getattr(self, name).on_update(
                lambda event, n=name: self.events.put(n) if event.client is not None else None
            )
        self.select()

    def labels(self) -> list[str]:
        labels = [e["label"] for e in self.entries if e["case"] == self.case.value]
        if not self.case.value.startswith("Case 2"):
            labels.append("Custom physical trial")
        return labels

    def select(self) -> None:
        entries = [e for e in self.entries if e["case"] == self.case.value]
        self.entry = next((e for e in entries if e["label"] == self.condition.value), entries[0])
        custom = self.condition.value == "Custom physical trial"
        self.multiplier.visible = custom
        self.multiplier.max = 10 if self.case.value.startswith("Case 3") else 5
        self.multiplier.value = min(self.multiplier.max, self.multiplier.value)
        self.playing = False
        self.notice.content = (
            "Custom preview uses the baseline start. Run Experiment to record the selected multiplier."
            if custom
            else self.entry["description"]
        )
        self.load(self.root / self.entry["path"])
        self.replay.disabled = self.save.disabled = self.timeline.disabled = custom

    def load(self, directory: Path) -> None:
        self.directory = directory
        self.metadata = read(directory / "case.json")
        self.server.scene.reset()
        self.overlay.groups.clear()
        self.overlay.root = self.server.scene.add_frame("/contact_forces", show_axes=False, visible=False)
        model = display_model(directory)
        self.data = mujoco.MjData(model)
        self.view = ViserMujocoScene(self.server, model, num_envs=1)
        self.view.camera_tracking_enabled = False
        self.view.geom_groups_visible[:] = [False, True, True, False, False, False]
        self.view._sync_visibilities()
        with np.load(directory / "trajectory.npz") as a:
            self.frames = {k: a[k] for k in ("time", "qpos", "phase", "contacts_json")}
        with np.load(directory / "pose_diagnostics.npz") as a:
            self.errors = a["target_position_error_mm"]
        self.mode = "Recorded"
        self.draw(0)

    def render(self, q: np.ndarray, t: float, phase: str, snap: SimulationForceSnapshot, error: float) -> None:
        self.data.qpos[:] = q
        mujoco.mj_forward(self.view.mj_model, self.data)
        self.view.update_from_mjdata(self.data)
        self.overlay.update(snap if self.show.value else None)
        self.hud.visible = self.show.value
        loads = [snap.totals[s] for s in ("left", "right")]
        force = "unavailable" if None in loads else f"{loads[0]:.1f} / {loads[1]:.1f} N"
        speed, mass = (
            self.parameters() if self.live else (self.metadata["reorient_speed"], self.metadata["mass_multiplier"])
        )
        mass_kg = mass * self.metadata["original_mass_kg"]
        self.hud.content = (
            f"**{self.mode} · {phase} · {t:.2f} s**\n\n{self.case.value} · {self.condition.value}"
            f"\n\n{self.metadata['object_name']} · Reorient {speed:g}× · {mass_kg:.3f} kg"
            f"\n\nL / R {force} · Target error {error:.1f} mm"
        )

    def draw(self, index: int) -> None:
        self.index = min(index, len(self.frames["time"]) - 1)
        i = self.index
        raw = json.loads(self.frames["contacts_json"][i])
        snap = SimulationForceSnapshot(
            raw["timestamp"], tuple(DisplayContact(**c) for c in raw["contacts"]), tuple(raw["errors"])
        )
        self.render(self.frames["qpos"][i], self.frames["time"][i], self.frames["phase"][i], snap, self.errors[i])
        times = self.frames["time"]
        self.timeline.value = round(100 * (times[i] - times[0]) / max(1e-12, times[-1] - times[0]), 2)

    def parameters(self) -> tuple[float, float]:
        if self.condition.value == "Custom physical trial":
            return (1, self.multiplier.value) if self.case.value.startswith("Case 3") else (self.multiplier.value, 1)
        return self.entry["speed"], self.entry["mass"]

    def start(self) -> None:
        self.playing = False
        self.cancel.clear()
        self.gate.set()
        self.live = True
        self.latest = None
        self.mode = "Live MuJoCo"
        self.notice.content = "Running physical experiment"
        source = Path(self.metadata["reviewed_episode"])
        self.destination = self.root / "runs" / uuid4().hex

        def sample(t: float, phase: str, q: np.ndarray, snap: SimulationForceSnapshot) -> None:
            self.gate.wait()
            self.latest = t, phase, q, snap

        self.job = self.jobs.submit(execute, source, self.destination, *self.parameters(), sample, self.cancel)
        self.busy(True)

    def busy(self, value: bool) -> None:
        for handle in (self.run, self.case, self.condition, self.multiplier, self.save, self.replay, self.timeline):
            handle.disabled = value

    def handle(self, event: str) -> None:
        if self.job and event in ("run", "case", "condition", "save", "replay", "timeline", "multiplier"):
            return
        if event == "case":
            self.condition.options = self.labels()
            self.condition.value = self.labels()[0]
            self.select()
        elif event in ("condition", "multiplier"):
            self.select()
        elif event == "run":
            self.start()
        elif event == "save":
            self.playing = False
            self.busy(True)
            self.notice.content = "Encoding recorded physical states"
            self.job = self.jobs.submit(export, self.directory, float(self.speed.value[:-1]))
        elif event == "reset":
            self.playing = False
            if self.live:
                self.reset_pending = True
                self.cancel.set()
                self.gate.set()
            else:
                self.draw(0)
        elif event == "pause":
            self.playing = False
            self.gate.clear()
        elif event in ("resume", "replay", "speed"):
            if self.live:
                if event == "resume":
                    self.gate.set()
            elif not self.timeline.disabled and (event != "speed" or self.playing):
                if event == "replay" or self.index == len(self.frames["time"]) - 1:
                    self.draw(0)
                self.playing = True
                self.wall = time.monotonic()
                self.start_time = self.frames["time"][self.index]
        elif event == "timeline":
            self.playing = False
            times = self.frames["time"]
            self.draw(int(times.searchsorted(times[0] + (times[-1] - times[0]) * self.timeline.value / 100)))
        elif event == "show" and not self.live:
            self.draw(self.index)

    def tick(self) -> None:
        try:
            self.handle(self.events.get(timeout=0.025))
        except Empty:
            pass
        if self.job and self.job.done():
            job, self.job = self.job, None
            was_live, self.live = self.live, False
            self.busy(False)
            self.mode = "Recorded"
            try:
                result = job.result()
                if was_live:
                    if self.reset_pending:
                        self.select()
                    else:
                        self.load(self.destination)
                        self.draw(len(self.frames["time"]) - 1)
                        self.notice.content = f"Physical run ended · {result['status']} · {self.destination.name}"
                else:
                    self.notice.content = f"Saved {result}"
            finally:
                self.reset_pending = False
        elif self.live and self.latest is not None:
            frame = self.latest
            if frame is not getattr(self, "last_live_frame", None):
                self.last_live_frame = frame
                t, phase, q, snap = frame
                adr = int(self.data.model.joint("object_free").qposadr[0])
                error = 1000 * np.linalg.norm(q[adr : adr + 3] - np.asarray(self.metadata["target_pose"])[:3, 3])
                self.render(q, t, phase, snap, error)
        elif self.playing:
            now = self.start_time + (time.monotonic() - self.wall) * float(self.speed.value[:-1])
            i = int(self.frames["time"].searchsorted(now, side="right")) - 1
            if i != self.index:
                self.draw(i)
            if self.index == len(self.frames["time"]) - 1:
                self.playing = False


def serve(root: Path) -> None:
    server = viser.ViserServer(host="127.0.0.1", port=8090, label="Ada · Failure Demonstrations")
    try:
        if server.get_port() != 8090:
            raise RuntimeError("Port 8090 is occupied")
        viewer = Viewer(server, root)
        print("http://localhost:8090", flush=True)
        while True:
            try:
                viewer.tick()
            except Exception as error:
                viewer.playing = False
                viewer.notice.content = f"{type(error).__name__}: {error}"
                import traceback

                traceback.print_exc()
    finally:
        server.stop()
