"""Palm187 local Viser replay. All display channels use one recorded sample."""

import threading
import time
import socket

import mujoco as mj
import numpy as np
import viser
from mjviser import ViserMujocoScene
from ada_grasp_ctrl.contact.simulation_forces import CLASSES
from ada_grasp_ctrl.contact.force_display import GREEN
from ada_grasp_ctrl.pipeline.simulation_visuals import SimulationArmVisuals
from palm_approach.frozen import FrozenScene, BY_ID, checked, read
from .archive import D, GROUPS, CACHE, REASONS

STAGES = dict(
    approach="Approach + Preshape",
    connector="Connector + Preshape",
    stabilize="Pregrasp PD Handover",
    pregrasp="Pregrasp",
    grasp="Grasp",
    squeeze="Squeeze",
    lift="Lift",
    hold="Hold",
)
WIDE = ((1.43, -1.35, 0.90), (0.4, -0.4, 0.22))
CLOSE = ((0.97, -0.83, 0.30), (0.48, -0.46, 0.06))


def inventory() -> dict:
    entries = read(D / "five.json") + read(D / "sixth.json")
    lookup = {(GROUPS[x["group"]], x["candidate"], x["mass"]): x for x in entries}
    assert len(entries) == len(lookup) == 1200 and all((CACHE / x["file"]).exists() for x in entries)
    return lookup


def load_arrays(r: dict) -> dict:
    with np.load(checked(CACHE / r["file"], r["sha"])) as data:
        return dict(data)


def hud(r: dict, z: dict, i: int) -> str:
    stage = "Default Position" if i == 0 and r["group"] == "X" else STAGES[z["stage"][i]]
    goal = z["target"][i]
    target = f"{goal:.2f} N" if np.isfinite(goal) else "N/A"
    if i >= r["switch"]:
        target += " (Diagnostic)"
    success = r["success"]
    result = "Success" if success else "Failed · " + REASONS[r["reason"]]

    def row(label: str, value: str, color: str = "#17212b") -> str:
        return (
            f'<div style="display:flex;justify-content:space-between;gap:20px;margin-top:8px"><span>{label}:</span>'
            f'<strong style="color:{color}">{value}</strong></div>'
        )

    return (
        '<div id="contact-force-overlay" style="position:fixed;top:16px;left:16px;z-index:1000;'
        "pointer-events:none;background:rgba(255,255,255,.96);color:#17212b;padding:16px 22px;"
        'border-radius:10px;box-shadow:0 2px 14px #0002;min-width:260px;font-family:sans-serif;font-size:15px">'
        + row("Stage", stage)
        + row("Grasp Force", f"{z['grip'][i]:.2f} N", "#c45b00")
        + row("Target Force", target)
        + row("Result", result, "#087b51" if success else "#c83232")
        + "</div>"
    )


class Forces:
    """Pool the original 2 mm markers and batch arrows by contact type."""

    def __init__(self, server: viser.ViserServer) -> None:
        self.scene = server.scene
        self.markers = {k: [] for k in CLASSES}
        self.arrows = {
            k: self.scene.add_arrows(
                "/contact_forces/" + k,
                points=np.zeros((1, 2, 3)),
                colors=color,
                shaft_radius=0.001,
                head_radius=0.003,
                head_length=0.008,
                visible=False,
            )
            for k, (_, color) in CLASSES.items()
        }
        self.normal = self.scene.add_arrows(
            "/contact_forces/normals",
            points=np.zeros((1, 2, 3)),
            colors=GREEN,
            shaft_radius=0.0007,
            head_radius=0.002,
            head_length=0.005,
            visible=False,
        )

    def draw(self, z: dict, i: int, scale: float, enabled: dict, normals: bool) -> None:
        s = slice(*z["offsets"][i : i + 2])
        for number, (k, (_, color)) in enumerate(CLASSES.items(), 1):
            mask = (z["kind"][s] == number) & enabled[k]
            pts = z["pos"][s][mask]
            markers = self.markers[k]
            while len(markers) < len(pts):
                markers.append(
                    self.scene.add_icosphere(
                        f"/contact_points/{k}/{len(markers)}", radius=0.002, color=color, visible=False
                    )
                )
            for j, marker in enumerate(markers):
                if j < len(pts):
                    marker.position = pts[j]
                marker.visible = j < len(pts)
            arrow = self.arrows[k]
            arrow.visible = bool(len(pts))
            if len(pts):
                arrow.points = np.stack((pts, pts + scale * z["force"][s][mask]), axis=1).astype(np.float32)
            if number == 1:
                self.normal.visible = bool(normals and len(pts))
                if self.normal.visible:
                    self.normal.points = np.stack((pts, pts + 0.025 * z["normal"][s][mask]), axis=1).astype(np.float32)


class Player:
    def __init__(self) -> None:
        self.rows = inventory()
        self.lock = threading.RLock()
        self.play = False
        self.key = None
        self.elapsed = 0.0
        self.last = 0.0
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", 8089))
        self.server = s = viser.ViserServer(host="127.0.0.1", port=8089, label="Palm187")
        assert s.get_port() == 8089
        s.initial_camera.position, s.initial_camera.look_at = CLOSE
        s.initial_camera.up = (0, 0, 1)
        g = s.gui
        g.configure_theme(control_layout="floating", control_width="large", show_logo=False, show_share_button=False)
        self.controller = g.add_dropdown("Controller", options=list(GROUPS.values()))
        self.obj = g.add_dropdown("Object", options=sorted({x["object"] for x in self.rows.values()}))
        self.grasp = g.add_dropdown("Grasp", options=self.options())
        self.mass = g.add_dropdown("Mass (g)", options=["100", "400", "600", "800"])
        self.timeline = g.add_slider("Time (s)", min=0.0, max=20.0, step=0.004, initial_value=0.0)
        self.clock = g.add_markdown("")
        self.speed = g.add_dropdown("Speed", options=["0.1×", "0.25×", "0.5×", "1×", "2×"], initial_value="1×")
        btn = g.add_button_group("Playback", options=["Play / Pause", "Start", "End"])
        jump = g.add_button_group("Jump to", options=["Lift", "Hold"])
        view = g.add_button_group("View", options=["Focus", "Overview"])
        with g.add_folder("Contact Forces", expand_by_default=False):
            self.enabled = g.add_checkbox("Enable contact forces", initial_value=True)
            self.classes = {k: g.add_checkbox(label, initial_value=True) for k, (label, _) in CLASSES.items()}
            self.normals = g.add_checkbox("Normal (green)", initial_value=True)
            self.scale = g.add_slider("Force scale (m/N)", min=0.001, max=0.1, step=0.001, initial_value=0.01)
        self.overlay = g.add_html("")
        self.load()
        for h in (self.controller, self.obj, self.grasp, self.mass):
            h.on_update(lambda e: self.load() if e.client_id is not None else None)
        for h in (self.enabled, *self.classes.values(), self.normals, self.scale):
            h.on_update(lambda e: self.redraw())
        self.timeline.on_update(lambda e: self.seek(self.timeline.value) if e.client_id is not None else None)
        btn.on_click(lambda e: self.action(e.target.value))
        jump.on_click(lambda e: self.action(e.target.value))
        view.on_click(lambda e: self.camera(e.target.value))

    def options(self) -> list:
        return sorted({r["candidate"] for r in self.rows.values() if r["object"] == self.obj.value})

    def camera(self, mode: str) -> None:
        with self.lock:
            center = self.sim.data.body("object").xipos.copy() + [0, 0, 0.048]
            pos, look = WIDE if mode == "Overview" else (tuple(center + [0.48, -0.32, 0.28]), tuple(center))
            self.server.initial_camera.position = pos
            self.server.initial_camera.look_at = look
            for client in self.server.get_clients().values():
                client.camera.position = pos
                client.camera.look_at = look
                client.camera.up_direction = (0, 0, 1)

    def load(self) -> None:
        with self.lock:
            self.play = False
            obj = self.obj.value
            if obj != self.key:
                self.grasp.options = self.options()
                self.grasp.value = self.grasp.options[0]
            r = self.rows[self.controller.value, self.grasp.value, self.mass.value]
            z = load_arrays(r)
            if obj != self.key:
                self.sim = FrozenScene(BY_ID[r["pair"]]).sim
                self.server.scene.reset()
                self.arms = SimulationArmVisuals(self.server, self.sim)
                self.view = ViserMujocoScene(self.server, self.sim.model, num_envs=1)
                self.view.camera_tracking_enabled = False
                self.view.geom_groups_visible[0] = self.view.geom_groups_visible[3] = False
                self.view._sync_visibilities()
                self.forces = Forces(self.server)
            prev = getattr(self, "r", {}).get("group")
            self.r, self.z = r, z
            self.timeline.max = float(z["t"][-1])
            self.seek(0.0)
            if r["group"] == "X" and prev != "X":
                self.camera("Overview")
            elif r["group"] != "X" and (prev == "X" or (self.key and obj != self.key)):
                self.camera("Focus")
            self.key = obj
            print("Loaded", r["group"], r["pair"], r["frames"], flush=True)

    def action(self, name: str) -> None:
        with self.lock:
            if name == "Play / Pause":
                if self.elapsed >= self.z["t"][-1]:
                    self.seek(0.0)
                self.play = not self.play
                self.last = time.monotonic()
            elif name in ("Start", "End"):
                self.seek(0.0 if name == "Start" else self.z["t"][-1])
            else:
                index = np.flatnonzero(self.z["stage"] == name.lower())
                if index.size:
                    self.seek(self.z["t"][index[0]])

    def redraw(self) -> None:
        with self.lock:
            self.seek(self.elapsed)

    def seek(self, t: float) -> None:
        with self.lock:
            z = self.z
            self.elapsed = min(max(t, 0.0), float(z["t"][-1]))
            if self.elapsed >= z["t"][-1]:
                self.play = False
            i = int(np.searchsorted(z["t"], self.elapsed + 1e-9, side="right")) - 1
            d = self.sim.data
            d.qpos[:] = z["q"][i]
            mj.mj_kinematics(self.sim.model, d)
            mj.mj_comPos(self.sim.model, d)
            with self.server.atomic():
                self.view.update_from_mjdata(d)
                self.arms.update(d)
                self.forces.draw(
                    z,
                    i,
                    self.scale.value,
                    {k: self.enabled.value and h.value for k, h in self.classes.items()},
                    self.normals.value,
                )
                self.overlay.content = hud(self.r, z, i)
                self.timeline.value = float(z["t"][i])
                self.clock.content = f"{z['t'][i]:.3f} / {z['t'][-1]:.3f} s"

    def run(self) -> None:
        while True:
            with self.lock:
                if self.play:
                    now = time.monotonic()
                    self.seek(self.elapsed + (now - self.last) * float(self.speed.value[:-1]))
                    self.last = now
            time.sleep(0.025 if self.play else 0.05)


if __name__ == "__main__":
    Player().run()
