"""Local, read-only Viser playback of verified references and failed IK tails."""

import json
import threading
import time

import mujoco as mj
import numpy as np
import viser
from mjviser import ViserMujocoScene

from ada_grasp_ctrl.motion_planning.palm_approach import CHANNELS, DT
from ada_grasp_ctrl.pipeline.simulation_visuals import SimulationArmVisuals
from .frozen import OUT, BY_ID, NAMES, MASSES, FrozenScene, checked, read


class Player:
    def __init__(self):
        self.server = s = viser.ViserServer(host="127.0.0.1", port=8089, label="Palm187 · Approach")
        if s.get_port() != 8089:
            raise RuntimeError("Port 8089 busy")
        self.lock = threading.RLock()
        self.play = False
        self.key = None
        self.records = {}
        s.initial_camera.position = (1.43, -1.35, 0.90)
        s.initial_camera.look_at = (0.40, -0.40, 0.22)
        s.initial_camera.up = (0, 0, 1)
        g = s.gui
        g.configure_theme(control_layout="floating", control_width="medium", show_logo=False, show_share_button=False)
        g.add_markdown("### Palm187 · 參考軌跡")
        self.head = g.add_markdown("")
        self.filt = g.add_dropdown("結果", options=["全部", "通過", "失敗"])
        self.obj = g.add_dropdown("物體", options=["—"])
        self.choice = g.add_dropdown("抓姿", options=["—"])
        self.mass = g.add_dropdown("質量 (g)", options=list(map(str, MASSES)))
        self.desc = g.add_markdown("")
        self.stage = g.add_dropdown("跳至階段", options=["接近與預形", "外移點", "最後 30 mm", "Pregrasp"])
        self.stage.on_update(
            lambda e: (
                self.action(
                    {"接近與預形": "起點", "外移點": "外移點", "最後 30 mm": "30 mm", "Pregrasp": "終點"}[
                        e.target.value
                    ]
                )
                if e.client_id is not None
                else None
            )
        )
        self.timeline = g.add_slider("時間 (s)", min=0.0, max=10.0, step=DT, initial_value=0.0)
        self.speed = g.add_dropdown("播放倍率", options=["0.1", "0.25", "0.5", "1", "2"], initial_value="1")
        g.add_button_group("控制", options=["播放 / 暫停", "起點", "終點"]).on_click(
            lambda e: self.action(e.target.value)
        )
        g.add_button_group("定位", options=["外移點", "30 mm", "最深處"]).on_click(
            lambda e: self.action(e.target.value)
        )
        g.add_button("下一筆失敗").on_click(lambda e: self.jump())
        g.add_button("對準物體 / 全景").on_click(lambda e: self.focus())
        self.info = g.add_markdown("")
        self.close = False
        self.refresh()
        for h in (self.obj, self.choice, self.mass, self.filt):
            h.on_update(lambda e: self.load() if e.client_id is not None else None)
        self.timeline.on_update(lambda e: self.scrub() if e.client_id is not None else None)

    def refresh(self):
        with self.lock:
            gate = read(OUT / "gate.json")
            if "conditions" not in gate or gate == getattr(self, "gate", None):
                return
            rows = {n: read(OUT / "plans" / n / "result.json") for n in NAMES if n not in gate["pending"]}
            if not rows or any(r["plan"]["signature"] != gate["signature"] for r in rows.values()):
                return
            self.records = rows
            self.head.content = (
                f"規劃通過 **{gate['planned']}/50** · 條件 **{gate['validated']}/200**  \n"
                f"已檢查 {len(rows)} 抓姿 · MuJoCo 實際執行尚未啟動"
            )
            self.load()
            self.gate = gate
            print("loaded", len(rows), gate["signature"], flush=True)

    @staticmethod
    def select(handle, options, prefer=None):
        value = prefer if prefer in options else handle.value
        if tuple(options) != tuple(handle.options):
            handle.options = tuple(options)
        handle.value = value if value in options else options[0]

    def load(self, name=None):
        with self.lock:
            self.play = False

            def row(n):
                return next(r for r in self.records[n]["validation"] if str(r["mass_g"]) == self.mass.value)

            status = {"通過": "pass", "失敗": "fail"}.get(self.filt.value)
            names = [n for n in self.records if not status or row(n)["status"] == status]
            if not names:
                self.filt.value = "全部"
                names = list(self.records)
            self.select(self.obj, sorted({row(n)["key"] for n in names}), row(name)["key"] if name else None)
            self.select(self.choice, [n for n in names if row(n)["key"] == self.obj.value], name)
            name = self.choice.value
            p = self.records[name]["plan"]
            v = row(name)
            self.ok = v["status"] == "pass"
            self.partial = v.get("ik_steps", 30) < 30
            with np.load(checked(OUT / "plans" / name / v["file"], v["trajectory"])) as z:
                self.data = dict(z)
            key = (self.obj.value, self.mass.value)
            if self.key != key:
                self.sim = FrozenScene(BY_ID[name + "_" + self.mass.value]).sim
                self.server.scene.reset()
                self.arms = SimulationArmVisuals(self.server, self.sim)
                self.view = ViserMujocoScene(self.server, self.sim.model, num_envs=1)
                self.view.camera_tracking_enabled = False
                self.view.geom_groups_visible[0] = False
                self.view.geom_groups_visible[3] = False
                self.view._sync_visibilities()
                self.key = key
            self.sim.data.qpos[56:] = np.asarray(json.loads(BY_ID[name + "_" + self.mass.value]["pose"]))
            self.bound = int(self.data["bound"])
            self.outer = int(self.data["outer"])
            self.peak = int(np.argmax(self.data["depth"][:, :10].max(axis=1)))
            self.end = (len(self.data["q"]) - 1) * DT
            self.desc.content = (
                f"**通過** · {p['method']} · {p['offset_mm']} mm"
                if self.ok
                else f"**失敗 · 僅末段診斷，不可執行**  \n{v['error']}  \n要求 30 mm · 可顯示 {v['boundary_mm']:.3f} mm"
            )
            points = self.data["wrist"]
            if len(points) > 1:
                parts = np.stack([points[:-1], points[1:]], axis=1)
                colors = np.empty_like(parts, dtype=np.uint8)
                colors[:] = (25, 117, 193)
                colors[self.bound :] = (12, 168, 120) if self.ok else (217, 65, 44)
                self.server.scene.add_line_segments(
                    "/approach_path", points=parts.astype(np.float32), colors=colors, line_width=3
                )
            self.stage.visible = self.ok
            self.timeline.max = max(self.end, DT)
            self.seek(0.0)
            print("selected", name, self.mass.value, self.ok, self.end, flush=True)

    def scrub(self):
        with self.lock:
            self.play = False
            self.seek(self.timeline.value)

    def jump(self):
        with self.lock:
            names = list(self.records)
            i = names.index(self.choice.value) + 1
            for n in names[i:] + names[:i]:
                if self.records[n]["plan"]["status"] == "fail":
                    self.filt.value = "失敗"
                    self.load(n)
                    self.action("最深處")
                    return

    def focus(self):
        with self.lock:
            self.close = not self.close
            center = self.sim.data.body("object").xipos.copy() + [0, 0, 0.04]
            for client in self.server.get_clients().values():
                client.camera.position = tuple(center + [0.38, -0.25, 0.22]) if self.close else (1.43, -1.35, 0.90)
                client.camera.look_at = tuple(center) if self.close else (0.40, -0.40, 0.22)
                client.camera.up_direction = (0, 0, 1)

    def action(self, what):
        with self.lock:
            if what == "播放 / 暫停":
                if self.elapsed >= self.end:
                    self.seek(0.0)
                self.play = not self.play
                self.last = time.monotonic()
            else:
                self.play = False
                self.seek(
                    {
                        "起點": 0.0,
                        "終點": self.end,
                        "外移點": self.outer * DT,
                        "30 mm": self.bound * DT,
                        "最深處": self.peak * DT,
                    }[what]
                )

    def seek(self, t):
        self.elapsed = min(max(0.0, t), self.end)
        if self.elapsed >= self.end:
            self.play = False
        i = round(self.elapsed / DT)
        a = self.data
        d = self.sim.data
        d.qpos[:56] = a["q"][i]
        mj.mj_forward(self.sim.model, d)
        label = "接近與同步預形" if i < self.outer else "外段" if i < self.bound else "低速直線"
        if self.partial:
            label = "IK 片段，未抵達 30 mm"
        distance = np.linalg.norm(a["wrist"][i] - a["wrist"][-1]) * 1000
        contacts = " · ".join(f"{k} {v * 1000:.4f}" for k, v in zip(CHANNELS[:10], a["depth"][i]) if v > 0)
        with self.server.atomic():
            self.view.update_from_mjdata(d)
            self.arms.update(d)
            self.timeline.value = float(i * DT)
            if self.ok:
                self.stage.value = (
                    "Pregrasp"
                    if i == len(a["q"]) - 1
                    else "最後 30 mm"
                    if i >= self.bound
                    else "外移點"
                    if i >= self.outer
                    else "接近與預形"
                )
            self.info.content = (
                f"**{label}** · {i * DT:.3f} / {self.end:.3f} s  \n"
                f"手腕 {a['speed'][i] * 1000:.2f} mm/s · 距終點 {distance:.3f} mm  \n"
                f"外部穿透 (mm) · {contacts or '0'}  \n"
                f"接觸 {d.ncon} 點（含支撐與自碰）  \n"
                "物體固定 · 位移 0 mm · 0°  \nMPC 未啟動 · 無握力目標或實測值"
            )

    def run(self):
        update = 0
        while True:
            time.sleep(1 / 40)
            with self.lock:
                now = time.monotonic()
                if now > update:
                    self.refresh()
                    update = now + 2
                if self.play:
                    self.seek(self.elapsed + (now - self.last) * float(self.speed.value))
                    self.last = now


if __name__ == "__main__":
    player = Player()
    print("READY", flush=True)
    player.run()
