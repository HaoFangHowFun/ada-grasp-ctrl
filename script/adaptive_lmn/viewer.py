"""Loopback-only, integer-step, dual Viser replay of published trials."""

import os
import sys
import threading
import time
from pathlib import Path
import numpy as np
import replay_me231a as app
from frames import Run, folder, POSES, GROUPS
from signals import clock
from hud import panel, charts, prepare
from project import graphic
from types import SimpleNamespace

ROOT = Path(os.environ["LMN_ROOT"])
OPTIONS = [g + " · " + n for g, n in GROUPS.items()]


def option(g):
    return next(o for o in OPTIONS if o[0] == g)


class Names:
    def __init__(self, scene, prefix):
        self.base, self.prefix = scene, prefix

    def __getattr__(self, k):
        fn = getattr(self.base, k)
        if not k.startswith("add_"):
            return fn

        def add(name, *args, **kw):
            handle = fn(self.prefix + name, *args, **kw)
            if "/left_" in name:
                handle.visible = False
            return handle

        return add


class Copy(app.Replay):
    def __init__(self, parent, k, path, meta):
        self.prefix = "/" + ("left", "right")[k]
        self.parent = parent
        self.frame = parent.server.scene.add_frame(self.prefix, show_axes=False)
        self.server = SimpleNamespace(
            flush=parent.server.flush,
            atomic=parent.server.atomic,
            scene=Names(parent.server.scene, self.prefix),
            gui=parent.server.gui,
        )
        self.geometry = None
        self.arrows, self.numbers, self.scale = parent.arrows, parent.numbers, parent.scale
        self.rebuild(path, meta)
        for mesh in self.view._mesh_groups:
            if all(self.model.body(int(j)).name.startswith("left_") for j in mesh.body_ids):
                mesh.handle.visible = False
        self.arrow = None
        self.r = None
        self.shift = np.zeros(3)

    def draw(self, r, i, k, count):
        self.r = None
        if not r or i < 0 or i > r.end:
            self.frame.visible = False
            return
        self.r, self.index = r, i
        self.frame.visible = True
        for name, handle in self.arms.frames.items():
            handle.visible = name.startswith("right_") and (count == 1 or name == "right_J6_link")
        self.shift = np.array([0.282, 0.959, 0]) * (0.34 * (k - 0.5) if count == 2 else 0)
        self.frame.position = self.shift
        self.data.qpos[:] = r.f["qpos"][i]
        self.data.time = r.ms[i] / 1000
        app.mujoco.mj_forward(self.model, self.data)
        self.view.update_from_mjdata(self.data)
        self.arms.update(self.data)
        sat = {r.md["names"][34 + j].split("_")[1] for j in np.flatnonzero(r.f["saturated"][i])}
        lines, colors = [], []
        for p in r.contacts(i) if self.arrows.value else []:
            start = p[2:5]
            lines.append([start, start + p[5:8] * min(0.115, p[8] * self.scale.value / 1000)])
            colors.append(
                (255, 55, 66)
                if "thumb index middle ring pinky palm".split()[int(p[1])] in sat
                else (255, 144, 15)
                if p[15]
                else (5, 197, 166)
            )
        if self.parent.vertical.value:
            start = r.com[i]
            z = r.contacts(i)[:, 9:12].sum(axis=0) * self.scale.value / 1000
            z *= 0.115 / max(0.115, np.linalg.norm(z))
            if np.linalg.norm(z) > 1e-6:
                lines.append([start, start + z])
                colors.append((118, 107, 255))
        if lines:
            if self.arrow is None:
                self.arrow = self.server.scene.add_arrows(
                    "/forces",
                    np.array(lines, np.float32),
                    np.array(colors, np.uint8),
                    shaft_radius=0.0013,
                    head_radius=0.0033,
                    head_length=0.005,
                )
            else:
                self.arrow.points = np.array(lines, np.float32)
                self.arrow.colors = np.array(colors, np.uint8)
                self.arrow.visible = True
        elif self.arrow is not None:
            self.arrow.visible = False


class Viewer:
    def __init__(self, server):
        self.server = server
        self.lock = threading.RLock()
        self.playing = False
        self.runs = []
        self.clients = {}
        self.copies = []
        server.initial_camera.position = (0.99, -0.678, 0.28)
        server.initial_camera.look_at = (0.49, -0.53, 0.095)
        server.initial_camera.up = (0, 0, 1)
        gui = server.gui
        gui.configure_theme(control_layout="floating", control_width="medium", show_logo=False, show_share_button=False)
        self.hud = gui.add_html("")
        self.curve = gui.add_html("")
        gui.add_markdown("### Adaptive MPC · LMN")
        self.pose = gui.add_dropdown("Pose", options=POSES, initial_value="c0263")
        self.mass = gui.add_dropdown("Mass (g)", options=["800", "600", "400"])
        self.left = gui.add_dropdown("Left", options=OPTIONS, initial_value=option("I"))
        self.right = gui.add_dropdown("Right", options=OPTIONS, initial_value=option("N"))
        self.dual = gui.add_checkbox("Compare", initial_value=True)
        self.quick = gui.add_button_group("Pairs", options=["I/L", "I/M", "I/N"])
        self.quick.on_click(lambda e: self.action("pair", e.target.value))
        gui.add_button_group("More pairs", options=["L/M", "L/N", "M/N"]).on_click(
            lambda e: self.action("pair", e.target.value)
        )
        self.anchor = gui.add_dropdown("Sync", options=["Lift", "Distance", "Independent", "Squeeze", "Clear", "Start"])
        self.side = gui.add_dropdown("Control", options=["Left side", "Right side"], visible=False)
        self.side.on_update(lambda e: self.action("focus") if e.client_id is not None else None)
        self.slider = gui.add_slider("Relative seconds", min=-12.0, max=15.0, step=0.004, initial_value=0.0)
        self.speed = gui.add_dropdown("Speed", options=["0.1×", "0.25×", "0.5×", "1×"], initial_value="0.25×")
        self.nav = gui.add_button_group("Playback", options=["Play / Pause", "Replay"])
        self.step = gui.add_button_group("Step", options=["−4 ms", "+4 ms"])
        for b in [
            self.nav,
            self.step,
            gui.add_button_group("Seek", options=["Start", "Home"]),
            gui.add_button_group("Decision", options=["−100 ms", "+100 ms"]),
        ]:
            b.on_click(lambda e: self.action(e.target.value))
        self.event = gui.add_dropdown(
            "Event",
            options=[
                "Squeeze",
                "Stage 2",
                "Lift",
                "Clear event",
                "Slip",
                "Confirmed",
                "Add force",
                "Lost digit",
                "Sustained",
                "Max penetration",
                "Max force",
                "Protection",
                "Target 60",
                "Target 80",
                "Rejection",
                "Pinky CMC",
                "Limit",
                "Stop",
                "Saturation",
            ],
        )
        self.jump = gui.add_button_group("Jump", options=["Left event", "Right event"])
        self.jump.on_click(lambda e: self.action(e.target.value))
        self.description = gui.add_markdown("")
        self.overlay = gui.add_checkbox("Force panel", initial_value=True)
        self.plot = gui.add_checkbox("Curves", initial_value=False)
        self.arrows = gui.add_checkbox("Force arrows", initial_value=True)
        self.numbers = gui.add_checkbox("Point labels", initial_value=False)
        self.detail = gui.add_checkbox("All digit histories", initial_value=False)
        self.vertical = gui.add_checkbox("Net hand force", initial_value=False)
        self.scale = gui.add_slider("mm / N", min=1, max=25, step=1, initial_value=6)
        gui.add_markdown(
            "Teal normal · Orange SLIP · Red SAT · Purple net. CUT at 115 mm. "
            "Distance uses the M/N clock. Independent uses Control. "
            "✓ seen · lost s · action · ρ · remaining · ↺ return s. [E single case](http://127.0.0.1:18089)"
        )
        gui.add_button("Reload data").on_click(lambda e: self.action("load"))
        for b in (self.pose, self.mass, self.left, self.right, self.dual, self.anchor):
            b.on_update(lambda e: self.action("load") if e.client_id is not None else None)
        for b in (self.plot, self.arrows, self.numbers, self.scale, self.overlay, self.detail, self.vertical):
            b.on_update(lambda e: self.action("refresh") if e.client_id is not None else None)
        self.slider.on_update(lambda e: self.action("seek") if e.client_id is not None else None)
        self.action("load")

        @server.on_client_connect
        def connect(client):
            with self.lock:
                handle = client.gui.add_html(self.graphics(client.camera))
                self.clients[client.client_id] = (client.camera, handle)

            @client.camera.on_update
            def update(cam):
                with self.lock:
                    handle.content = self.graphics(cam)

        @server.on_client_disconnect
        def disconnect(client):
            with self.lock:
                self.clients.pop(client.client_id, None)

    def graphics(self, cam):
        return "".join(graphic(c, cam) for c in self.copies if c.r is not None)

    def load(self):
        self.runs = []
        self.hud.content = self.curve.content = ""
        for c in self.copies:
            c.draw(None, 0, 0, 0)
        for cam, handle in self.clients.values():
            handle.content = ""
        runs = []
        for b in [self.left, self.right] if self.dual.value else [self.left]:
            p = folder(
                ROOT if b.value[0] in GROUPS else ROOT.parents[1] / "adaptive_mpc_atog/20261221_125057",
                self.pose.value,
                self.mass.value,
                b.value[0],
            )
            if not all(
                (p / f).exists()
                for f in (
                    "ready.json model.json replay.npz scene.mjb contacts.npz ticks.jsonl replay.json events.json"
                ).split()
            ):
                self.description.content = "**Recording unavailable** · Reload data"
                return
            runs.append(Run(p))
            prepare(runs[-1])
        self.runs = runs
        if not self.copies:
            self.copies = [Copy(self, k, runs[0].path, runs[0].meta) for k in range(2)]
        options = [k for k in ["Lift", "Squeeze", "Clear", "Start"] if all(r.events[k] is not None for r in runs)]
        if "Lift" in options:
            options.insert(1, "Distance")
        options.append("Independent")
        anchor = self.anchor.value
        if anchor not in options:
            anchor = "Squeeze" if "Squeeze" in options else "Start"
        self.anchor.options = options
        self.anchor.value = anchor
        missing = [key for key in ("Lift", "Clear") if key not in options]
        self.free = anchor == "Independent"
        if not self.free:
            self.side.value = "Left side"
        self.distance = anchor == "Distance"
        self.side.visible = self.free and len(runs) > 1
        self.anchors = [r.home if anchor in ("Distance", "Independent") else r.events[anchor] for r in runs]
        self.indices = [0] * len(runs)
        self.lo = -max(self.anchors)
        self.hi = max(self.axis(k, r.end - a) for k, (r, a) in enumerate(zip(runs, self.anchors)))
        self.home = 0
        self.slider.min = self.lo * 0.004
        self.slider.max = self.hi * 0.004
        self.index = self.home
        self.svg = charts(runs, self.anchors, self.lo, self.hi, self.axis)
        self.description.content = " · ".join(r.info["run_id"] for r in runs) + (
            "  \n缺少共同事件 " + " / ".join(missing) + "，對齊 " + anchor if missing else ""
        )
        print(self.description.content, flush=True)

    def axis(self, k: int, i: int) -> int:
        return clock(self.runs[k].group, i) if self.distance else i

    def action(self, action, value=None):
        with self.lock:
            self.note = ""
            if action not in ("refresh", "Play / Pause"):
                self.playing = False
            if action == "pair":
                self.left.value = option(value[0])
                self.right.value = option(value[-1])
                self.dual.value = True
                action = "load"
            if action == "load":
                self.load()
            if not self.runs:
                return
            focus = int(self.side.value == "Right side" and len(self.runs) > 1)
            if self.free and action == "focus":
                self.index = self.indices[focus]
            if action == "Play / Pause":
                if self.index == self.hi:
                    self.index = self.lo
                self.playing = not self.playing
            if action in ("Start", "Replay"):
                self.index = self.lo
                self.playing = action == "Replay"
            if action == "Home":
                self.index = self.home
            if action.endswith("ms"):
                self.index += int(action[:-2].replace("−", "-")) // 4
            if action == "seek":
                self.index = round(self.slider.value * 250)
            if action.endswith("event"):
                k = int(action.startswith("Right"))
                v = self.runs[k].events[self.event.value] if k < len(self.runs) else None
                if v is not None:
                    if self.free:
                        self.side.value = ["Left side", "Right side"][k]
                    self.index = self.axis(k, v - self.anchors[k])
                else:
                    self.note = "NA · " + self.event.value
            self.index = max(self.lo, min(self.hi, self.index))
            self.last = time.monotonic()
            self.cursor = float(self.index)
            self.draw()

    def draw(self):
        if self.index == self.hi:
            self.playing = False
        with self.server.atomic():
            self.slider.value = float(self.index * 0.004)
            cards = ""
            for k, c in enumerate(self.copies):
                if k < len(self.runs):
                    if not self.free or k == int(self.side.value == "Right side" and len(self.runs) > 1):
                        self.indices[k] = clock(self.runs[k].group, self.index, True) if self.distance else self.index
                    i = self.anchors[k] + self.indices[k]
                    c.draw(self.runs[k], min(i, self.runs[k].end), k, len(self.runs))
                    cards += panel(
                        self.runs[k],
                        i,
                        k,
                        self.playing
                        and (not self.free or k == int(self.side.value == "Right side" and len(self.runs) > 1)),
                        self.detail.value,
                    )
                else:
                    c.draw(None, 0, 0, 0)
            self.hud.content = (
                f"""<div id="atog" data-relative="{self.index}"
            style="position:fixed;left:10px;top:10px;z-index:1000;pointer-events:none;
            color:#e6eff9;font:clamp(9px,.74vw,12px)/1.31 monospace">
            <style>#atog section{{background:#0b1b2fec;padding:9px 12px;border-radius:9px;width:29em}}
            #atog table{{font:inherit;width:100%;color:inherit;border-collapse:collapse}}
            #atog td,#atog th{{padding:0;text-align:right}}
            #atog td:first-child,#atog th:first-child{{text-align:left}}
            #atog tr:last-child{{font-weight:bold;border-top:1px solid #7d8ca0}}
            #atog .target{{font-size:1.1em;font-weight:bold;margin:5px 0}}</style>
            <div style="display:flex;gap:7px">{cards}</div><b style="background:#192a40">{self.note}</b></div>"""
                if self.overlay.value
                else ""
            )
            x = 96 + 740 * (self.index - self.lo) / (self.hi - self.lo)
            self.curve.content = (
                f'<div style="position:fixed;bottom:12px;left:12px;pointer-events:none;width:54vw;'
                f'background:#0b1b2fea;border-radius:10px;color:white;padding:7px;font:12px monospace">'
                f"L teal · R amber · dashed demand and slip · "
                f"{self.anchor.value} {self.index * 0.004:+.3f}s{self.svg}"
                f'<path d="M{x} 0v212" stroke="white" stroke-width="2"/></svg></div>'
                if self.plot.value
                else ""
            )
            for cam, handle in self.clients.values():
                handle.content = self.graphics(cam)

    def run(self):
        while True:
            with self.lock:
                if self.playing:
                    now = time.monotonic()
                    self.cursor += (now - self.last) * 250 * float(self.speed.value[:-1])
                    self.last = now
                    i = min(int(self.cursor), self.hi)
                    if self.index != i:
                        self.index = i
                        self.draw()
            time.sleep(0.012)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8089
    server = app.viser.ViserServer(host="127.0.0.1", port=port, label="Adaptive MPC")
    try:
        if server.get_port() != port:
            raise RuntimeError("Port busy")
        Viewer(server).run()
    finally:
        server.stop()
