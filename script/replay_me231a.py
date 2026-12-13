"""Serve a local, read-only Viser replay of completed ME231A recordings."""

import argparse
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import torch  # noqa: F401
import mujoco
from mjviser import ViserMujocoScene
import numpy as np
import viser

from ada_grasp_ctrl.pipeline.dual_viewer import create_server
from ada_grasp_ctrl.pipeline.simulation_visuals import SimulationArmVisuals


def catalog(root: Path) -> dict:
    """Discover only published indexes. Never infer a pose from a reference or report."""
    cases = {}
    for path in sorted(root.glob("**/replay.json")):
        meta = json.loads(path.read_text())
        run = path.parent
        label = (
            f"{meta['version']} · {meta['method']} · {meta['mass_g']} g · "
            f"±{meta['extension_deg']}° · {meta['outcome'].split(':')[0]} · {run.relative_to(root)}"
        )
        cases[label] = (run, meta)
    return cases


class Replay:
    """Use a private model for the shared fixture. Only measured poses drive the scene."""

    def __init__(self, server: object, root: Path) -> None:
        self.root = root
        self.lock = threading.RLock()
        self.server = server
        self.cases = catalog(root)
        label = self.preferred() or next(iter(self.cases))
        folder, meta = self.cases[label]
        self.model = mujoco.MjModel.from_binary_path(str(folder / "scene.mjb"))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        display = SimpleNamespace(model=self.model, data=self.data, robot=SimpleNamespace(urdf_path=meta["urdf"]))
        self.arms = SimulationArmVisuals(server, display)
        self.view = ViserMujocoScene(server, self.model, num_envs=1)
        self.view.camera_tracking_enabled = False
        self.view.geom_groups_visible[0] = False
        self.view.geom_groups_visible[3] = False
        self.view._sync_visibilities()
        server.initial_camera.position = (1.06, -0.29, 0.39)
        server.initial_camera.look_at = (0.49, -0.53, 0.03)
        server.initial_camera.up = (0, 0, 1)
        gui = server.gui
        gui.add_markdown("### ME231A · MuJoCo Replay")
        self.choice = gui.add_dropdown("Case", options=list(self.cases), initial_value=label)
        self.toggle = gui.add_button("Play / Pause")
        restart = gui.add_button("Restart")
        self.slider = gui.add_slider("Timeline (s)", min=0.0, max=30.0, step=0.004, initial_value=0.0)
        self.speed = gui.add_dropdown("Speed", options=["0.25x", "0.5x", "1x"], initial_value="1x")
        self.lift = gui.add_button("Jump to Lift")
        self.support = gui.add_button("Jump to first support")
        self.details = gui.add_markdown("")
        self.status = gui.add_markdown("")
        self.load(label)
        self.choice.on_update(lambda event: self.switch() if event.client_id is not None else None)
        self.toggle.on_click(lambda _: self.play())
        self.slider.on_update(lambda event: self.seek(self.slider.value) if event.client_id is not None else None)
        restart.on_click(lambda _: self.seek(self.times[0]))
        self.lift.on_click(lambda _: self.seek(self.lift_time))
        self.support.on_click(lambda _: self.seek(self.support_time))

    def preferred(self) -> str | None:
        for label, (folder, _) in self.cases.items():
            if folder.relative_to(self.root).as_posix() == "comparison/load_adaptive_400":
                return label
        return None

    def load(self, label: str) -> None:
        folder, self.meta = self.cases[label]
        # Scene geometry and body ordering are fixed across cases. Use the recorded
        # dynamic model for FK while retaining the original Viser mesh handles.
        self.model = mujoco.MjModel.from_binary_path(str(folder / "scene.mjb"))
        self.data = mujoco.MjData(self.model)
        meta = self.meta
        bounds = (
            "Original limits" if not meta["extension_deg"] else f"Simulation only · pinky CMC ±{meta['extension_deg']}°"
        )
        self.details.content = (
            f"**{meta['version']} · {meta['method']} · {meta['mass_g']} g**  \n"
            f"{bounds}  \n`{folder.relative_to(self.root)}`"
        )
        with np.load(folder / "replay.npz", allow_pickle=False) as f:
            self.frames = {
                k: f[k] for k in ("qpos", "time_s", "phase", "grip", "grip_target", "hand_fz", "table_fz", "slips")
            }
        self.times = self.frames["time_s"]
        poses = self.frames["qpos"]
        if (
            poses.shape != (len(self.times), self.model.nq)
            or not np.isfinite(poses).all()
            or not np.all(np.diff(self.times) > 0)
        ):
            raise ValueError(f"Invalid recorded states in {folder}")
        self.slider.min = float(self.times[0])
        self.slider.max = float(self.times[-1])
        lift = np.flatnonzero(self.frames["phase"] == "lift")
        self.lift_time = float(self.times[lift[0]]) if lift.size else None
        self.support_time = self.meta["experiment"].get("first_support", {}).get("time_s")
        self.lift.disabled = self.lift_time is None
        self.support.disabled = self.support_time is None
        self.seek(self.times[0])
        print("Loaded", label, flush=True)

    def switch(self) -> None:
        with self.lock:
            self.load(self.choice.value)

    def refresh(self) -> None:
        with self.lock:
            latest = catalog(self.root)
            if latest.keys() == self.cases.keys():
                return
            previous = self.preferred()
            self.cases = latest
            self.choice.options = list(latest)
            new = self.preferred()
            if new and not previous and not self.playing and self.index == 0:
                self.choice.value = new
                self.load(new)

    def seek(self, when: float | None) -> None:
        with self.lock:
            if when is not None:
                self.playing = False
                self.cursor = float(when)
                self.draw()

    def play(self) -> None:
        with self.lock:
            if self.index == len(self.times) - 1:
                self.cursor = self.times[0]
            self.playing = not self.playing
            self.last = time.monotonic()
            self.draw()

    def draw(self) -> None:
        i = self.index = max(0, int(np.searchsorted(self.times, self.cursor + 1e-9, side="right")) - 1)
        if i == len(self.times) - 1:
            self.playing = False
        f = self.frames
        self.data.qpos[:] = f["qpos"][i]
        self.data.time = self.times[i]
        mujoco.mj_forward(self.model, self.data)
        goal = f["grip_target"][i]
        target = f"{goal:.2f} N" if np.isfinite(goal) else "N/A"
        with self.server.atomic():
            self.view.update_from_mjdata(self.data)
            self.arms.update(self.data)
            self.slider.value = float(self.times[i])
            self.status.content = (
                f"**{'Playing' if self.playing else 'Paused'} · {self.times[i]:.3f} s · {f['phase'][i]}**\n\n"
                f"Grip  **{f['grip'][i]:.2f} N**  ·  Target  {target}\n\n"
                f"Hand Z  {f['hand_fz'][i]:.2f} N  ·  Table Z  {f['table_fz'][i]:.2f} N\n\n"
                f"Local slips  **{f['slips'][i]}**\n\nOutcome  `{self.meta['outcome']}`"
            )

    def run(self) -> None:
        next_scan = 0
        while True:
            now = time.monotonic()
            if now >= next_scan:
                self.refresh()
                next_scan = now + 2
            with self.lock:
                if self.playing:
                    now = time.monotonic()
                    self.cursor += (now - self.last) * float(self.speed.value[:-1])
                    self.last = now
                    self.draw()
            time.sleep(1 / 45)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--port", type=int, default=8089)
    args = parser.parse_args()
    server = create_server() if args.port == 8089 else viser.ViserServer(host="127.0.0.1", port=args.port)
    try:
        app = Replay(server, args.root)
        print(f"PREVIEW_URL=http://127.0.0.1:{server.get_port()}", flush=True)
        app.run()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
