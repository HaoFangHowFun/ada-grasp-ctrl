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
    if (root / "selected.json").exists() and (root / "followup_audit.json").exists():
        for group in ("primary", "followup", "extra", "regression"):
            if not (root / f"{group}_audit.json").exists():
                continue
            for row in json.loads((root / f"{group}_audit.json").read_text()):
                folder = Path(row["raw"])
                meta = json.loads((folder / "replay.json").read_text())
                meta.update(outcome=row["outcome"], fixture=row["fixture"])
                cases[(row["shape"], row["candidate"].split(":")[-1], str(row["mass_g"]), row["method"])] = (
                    folder,
                    meta,
                )
        return cases
    for path in sorted(root.glob("**/replay.json")):
        meta = json.loads(path.read_text())
        run = path.parent
        label = (
            f"{meta['version']} · {meta['method']} · {meta['mass_g']} g · "
            f"±{meta['extension_deg']}° · {meta['outcome'].split(':')[0]} · {run.relative_to(root)}"
        )
        if "tilt_deg" in meta["experiment"]:
            method = {"coorgrasp": "CoorGrasp MPC", "position": "Position Control", "load_adaptive": "Adaptive MPC"}[
                meta["method"]
            ]
            row = meta["experiment"].get("v4")
            label = (
                f"{meta['experiment']['tilt_deg']:g}° · {row + ' ' if row else ''}{method} · "
                f"{meta['mass_g']} g · {meta['outcome'].split(':')[0]} · {run.relative_to(root)}"
            )
        if "v6" in meta["experiment"]:
            row = meta["experiment"]["v6"]
            state = "degraded" if meta["outcome"].startswith("MPC completed under") else meta["outcome"]
            label = f"{row} · Adaptive MPC · {meta['mass_g']} g · {state}"
        cases[label] = (run, meta)
    return cases


class Replay:
    """Use a private model for the shared fixture. Only measured poses drive the scene."""

    def __init__(self, server: object, root: Path) -> None:
        self.root = root.resolve()
        self.lock = threading.RLock()
        self.server = server
        self.cases = catalog(self.root)
        label = self.preferred() or next(iter(self.cases))
        self.geometry = None
        self.v5 = isinstance(label, tuple)
        server.initial_camera.position = (0.95, -0.62, 0.12) if self.v5 else (1.06, -0.29, 0.39)
        server.initial_camera.look_at = (0.49, -0.53, 0.03)
        server.initial_camera.up = (0, 0, 1)
        gui = server.gui
        gui.add_markdown("### ME231A · MuJoCo Replay")
        if self.v5:
            self.filters = []
            for i, title in enumerate(("Shape", "Candidate", "Mass (g)", "Method")):
                options = list(dict.fromkeys(k[i] for k in self.cases if k[:i] == label[:i]))
                self.filters.append(gui.add_dropdown(title, options=sorted(options), initial_value=label[i]))
        else:
            self.choice = gui.add_dropdown("Case", options=list(self.cases), initial_value=label)
        self.v6 = any("v6" in meta["experiment"] for _, meta in self.cases.values())
        self.toggle = gui.add_button("Play / Pause")
        restart = gui.add_button("Restart")
        self.slider = gui.add_slider("Timeline (s)", min=0.0, max=30.0, step=0.004, initial_value=0.0)
        self.speed = gui.add_dropdown("Speed", options=["0.25x", "0.5x", "1x"], initial_value="1x")
        self.lift = gui.add_button("Jump to Lift")
        self.support = gui.add_button("Jump to touchdown")
        self.preopen = gui.add_button("Jump to pre-open / timeout")
        if self.v6:
            self.speed.value = "0.25x"
            self.confirm = gui.add_button("Confirmed support")
            self.align = gui.add_button("Final alignment sample")
            self.peak = gui.add_button("Peak rebound")
            self.confirm.on_click(lambda _: self.seek(self.confirm_time))
            self.align.on_click(lambda _: self.seek(self.align_time))
            self.peak.on_click(lambda _: self.seek(self.peak_time))
        self.details = gui.add_markdown("")
        self.status = gui.add_markdown("")
        self.load(label)
        for choice in self.filters if self.v5 else [self.choice]:
            choice.on_update(lambda event: self.switch() if event.client_id is not None else None)
        self.preopen.visible = self.support.visible = not self.v5
        self.toggle.on_click(lambda _: self.play())
        self.slider.on_update(lambda event: self.seek(self.slider.value) if event.client_id is not None else None)
        restart.on_click(lambda _: self.seek(self.times[0]))
        self.lift.on_click(lambda _: self.seek(self.lift_time))
        self.preopen.on_click(lambda _: self.seek(self.preopen_time))
        self.support.on_click(lambda _: self.seek(self.support_time))

    def preferred(self) -> str | tuple | None:
        if isinstance(next(iter(self.cases)), tuple):
            selected = json.loads((self.root / "selected.json").read_text())
            return next(
                k
                for k in self.cases
                if "_".join(k[:2]) in selected
                and k[2:] == ("600", "load_adaptive")
                and self.cases[k][1]["outcome"] == "clean"
            )
        for label, (_, meta) in self.cases.items():
            if meta["experiment"].get("v6") == "H10":
                return label
        for label, (folder, _) in self.cases.items():
            if folder.relative_to(self.root).as_posix() in ("B1", "comparison/load_adaptive_400"):
                return label
        return None

    def rebuild(self, folder: Path, meta: dict) -> None:
        server = self.server
        if self.geometry is not None:
            server.scene.reset()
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

    def load(self, label: str | tuple) -> None:
        folder, self.meta = self.cases[label]
        geometry = label[0] if self.v5 else "legacy"
        if geometry != self.geometry:
            self.rebuild(folder, self.meta)
            self.geometry = geometry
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
            if "v4" in meta["experiment"]:
                for k in ("hand_nm", "table_nm", "wrist_rad", "wrist_z_m", "tilt_deg", "torque"):
                    if k in f:
                        self.frames[k] = f[k]
        if "tilt_deg" in meta["experiment"] and "tilt_deg" not in self.frames:
            plan = json.loads((folder / "simulation_plan.json").read_text())
            self.table_normal = np.asarray(plan["target"]["table_plane_world"][:3])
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
        release = np.flatnonzero(self.frames["phase"] == "release_1")
        self.preopen_time = float(self.times[release[-1]]) if release.size else None
        self.preopen.disabled = self.preopen_time is None
        if self.v6:
            e = meta["experiment"]
            self.confirm_time = e.get("support_s")
            self.align_time = self.peak_time = None
            ramp = e.get("first_ramp_elapsed_s", e.get("grip_latch_elapsed_s"))
            if self.confirm_time is not None and ramp is not None:
                j = np.searchsorted(self.times, self.confirm_time + ramp - 1e-9)
                self.align_time = self.times[j - 1]
            if self.preopen_time is not None and np.any(self.frames["phase"] == "release_2"):
                window = np.flatnonzero((self.times > self.preopen_time) & (self.times <= self.preopen_time + 2 + 1e-9))
                if "tilt_deg" not in self.frames:
                    angles = []
                    for q in poses:
                        self.data.qpos[:] = q
                        mujoco.mj_kinematics(self.model, self.data)
                        base = self.data.body("object").xmat.reshape(3, 3) @ e["base_axis"]
                        angles.append(np.degrees(np.arccos(np.clip(self.table_normal @ base, -1, 1))))
                    self.frames["tilt_deg"] = np.array(angles)
                self.peak_time = self.times[window[np.argmax(self.frames["tilt_deg"][window])]]
            self.confirm.disabled = self.confirm_time is None
            self.align.disabled = self.align_time is None
            self.peak.disabled = self.peak_time is None
        self.seek(
            self.support_time - 0.2
            if self.support_time
            and ("tilt_deg" in meta["experiment"] or meta["experiment"].get("v4", "").startswith("B"))
            else self.times[0]
        )
        print("Loaded", label, flush=True)

    def switch(self) -> None:
        with self.lock:
            if not self.v5:
                self.load(self.choice.value)
                return
            key = ()
            for i, choice in enumerate(self.filters):
                options = list(dict.fromkeys(k[i] for k in self.cases if k[:i] == key))
                value = choice.value
                if set(choice.options) != set(options):
                    choice.options = sorted(options)
                if value not in options:
                    value = options[0]
                choice.value = value
                key += (value,)
            self.load(key)

    def refresh(self) -> None:
        with self.lock:
            if self.v5:
                return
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
        if self.meta.get("fixture") and self.meta["method"] == "load_adaptive" and f["phase"][i] in ("lift", "hold"):
            target = "5 N floor + shear bounds"
        extra = ""
        if "hand_nm" in f:
            roll, pitch = np.degrees(f["wrist_rad"][i, :2])
            hx, hy = f["hand_nm"][i, :2]
            tx, ty = f["table_nm"][i, :2]
            extra = (
                f"\n\nMug tilt **{f['tilt_deg'][i]:.3f}°**"
                f"\n\nHand Mx / My {hx:+.4f} / {hy:+.4f} N·m"
                f"\n\nTable Mx / My {tx:+.4f} / {ty:+.4f} N·m"
                f"\n\nWrist ΔR / ΔP {roll:+.3f}° / {pitch:+.3f}° · ΔZ {1000 * f['wrist_z_m'][i]:+.2f} mm"
            )
        elif "torque" in f:
            j = self.meta["joint_names"].index("right_pinky_CMC")
            angle = np.degrees(f["qpos"][i, self.meta["qpos_indices"][j]])
            extra = f"\n\nPinky CMC **{angle:+.3f}°** · {f['torque'][i, j]:+.4f} N·m"
        elif "tilt_deg" in self.meta.get("experiment", {}):
            base = self.data.body("object").xmat.reshape(3, 3) @ self.meta["experiment"]["base_axis"]
            angle = np.degrees(np.arccos(np.clip(self.table_normal @ base, -1, 1)))
            extra = f"\n\nMug tilt **{angle:.3f}°**"
        support = self.meta.get("experiment", {}).get("support_s")
        if support is not None and "tilt_deg" in self.meta["experiment"]:
            extra += f"\n\nFrom confirmed support **{self.times[i] - support:+.3f} s**"
        with self.server.atomic():
            self.view.update_from_mjdata(self.data)
            self.arms.update(self.data)
            self.slider.value = float(self.times[i])
            self.status.content = (
                f"**{'Playing' if self.playing else 'Paused'} · {self.times[i]:.3f} s · {f['phase'][i]}**\n\n"
                f"Grip  **{f['grip'][i]:.2f} N**  ·  Target  {target}\n\n"
                f"Hand Z  {f['hand_fz'][i]:.2f} N  ·  Table Z  {f['table_fz'][i]:.2f} N\n\n"
                f"{extra}\n\nLocal slips  **{f['slips'][i]}**\n\nOutcome  `{self.meta['outcome']}`"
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
