"""Read-only Viser playback using the original Palm187 controls and recorded poses."""

import csv
import os
import sys
import threading
import time
import tempfile
from pathlib import Path
import numpy as np
import mujoco as mj
import viser
from mjviser import ViserMujocoScene
from ada_grasp_ctrl.paths import resolve_external_root
from ada_grasp_ctrl.pipeline.simulation_visuals import SimulationArmVisuals
from provenance import read, check, inputs
from runner import case
from recorded import reused, targets


def stage_trace(path: Path, t: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """Align solver stages to post-step samples; exclude terminal checks."""
    trace = np.zeros(len(t), dtype=int)
    for step in read(path / "mpc_episode.json")["steps"]:
        a = step["diagnostics"]
        if "stage" in a and step.get("command") is not None:
            trace[(t > a["time_s"] + 1e-9) & (phase == a["phase"])] = a["stage"]
    return trace


def index(b: Path, d: Path) -> dict:
    items = {}
    if (d / "reuse.json").exists() and "position_speed_v1" in read(d / "run_manifest.yaml")["config"]["reuse"]:
        for row in reused(d) + read(d / "matrix.json"):
            label = row["group"]
            path = Path(row["path"]) if "path" in row else case(d, row)
            items[row["candidate"], row["mass_g"], label] = dict(
                row, display=label, path=path, speed=int(label[-1]), family=label[:4]
            )
        return items
    if (d / "reuse.json").exists() and "closing_v1" in read(d / "run_manifest.yaml")["config"]["reuse"]:
        for row in reused(d) + read(d / "matrix.json"):
            speed = {"A": 1, "B": 2, "C": 3}[row["group"]]
            display = f"{row['group']} · {speed}×" + (" (2.75× 執行)" if speed == 3 else "")
            path = Path(row["path"]) if "path" in row else case(d, row)
            items[row["candidate"], row["mass_g"], display] = dict(row, display=display, path=path, speed=speed)
        return items
    if (d / "reuse.json").exists():
        for r in reused(d):
            display = f"{r['group']} position · {r['ratio']:g}× · {r['physical_mu']} / —"
            items[r["candidate"], r["mass_g"], display] = dict(r, display=display, path=Path(r["path"]))
    else:
        with (b / "summary_600.csv").open() as f:
            for r in csv.DictReader(f):
                cone = "—" if r["method"] == "position" else "0.5"
                display = f"舊 {r['method']} · 2× · 0.8 (手 0.5) / {cone}"
                items[r["candidate"], int(r["mass_g"]), display] = dict(r, display=display, path=b / "cases" / r["id"])
    for j in read(d / "matrix.json"):
        e = j["exp"]
        display = f"{j['group']} {j['method']} · {e['ratio']:g}× · {e['physical_mu']} / {e.get('mpc_mu', '—')}"
        if j["group"] == "CG19":
            display += " · 19 N"
        elif e.get("unified_mu"):
            display += " · Adaptive E"
        items[j["candidate"], j["mass_g"], display] = dict(j, display=display, path=case(d, j))
    return items


def serve(cfg: dict, b: Path, d: Path, port: int) -> None:
    global R, restore, scene_for
    inputs(b)
    w = resolve_external_root("data", cfg["preflight"])
    os.environ.update(B=str(b), W=str(w), RUN="unified", O=str(resolve_external_root("data", cfg["sources"])))
    sys.path.extend([str(b / "tools"), str(w / "tools")])
    from base import R, restore, scene_for

    player = Player(port, index(b, d))
    print("READY", player.label, flush=True)
    player.run()


class Player:
    def __init__(self, port: int, records: dict) -> None:
        self.records = records
        self.server = s = viser.ViserServer(host="127.0.0.1", port=port, label="Palm187 · Grip force")
        assert s.get_port() == port
        self.lock = threading.RLock()
        self.key = None
        self.play = False
        self.last = 0.0
        self.elapsed = 0.0
        self.finished = {}
        s.initial_camera.position = (0.97, -0.83, 0.30)
        s.initial_camera.look_at = (0.48, -0.46, 0.06)
        s.initial_camera.up = (0, 0, 1)
        g = s.gui
        g.configure_theme(control_layout="floating", control_width="medium", show_logo=False, show_share_button=False)
        g.add_markdown("### 右掌 187 · 握力比較")
        closing = "speed" in next(iter(records.values()))
        self.nine = "family" in next(iter(records.values()))
        if self.nine:
            g.add_markdown("Grasp / Squeeze · μ 0.6 · 3× 最短執行為 2.75×")
        else:
            g.add_markdown("LA06 · Grasp / Squeeze · μ 0.6" if closing else "擠壓比 · 物理 μ / MPC μ")
        self.head = g.add_markdown("")
        self.obj = g.add_dropdown("物件", options=list(dict.fromkeys(r["key"] for r in self.records.values())))
        self.choice = g.add_dropdown("抓取", options=self.options())
        self.mass = g.add_dropdown("質量 (g)", options=["100", "400", "600", "800"])
        if self.nine:
            self.method = g.add_dropdown("控制器", options=["Position", "LA06"])
            self.ratio = g.add_dropdown("擠壓比", options=["1.0", "2.0"])
            self.multiplier = g.add_dropdown("閉合倍率", options=["1×", "2×", "3×"])
        else:
            self.method = g.add_dropdown(
                "閉合倍率" if closing else "控制器", options=list(dict.fromkeys(r["display"] for r in records.values()))
            )
        self.timeline = g.add_slider("時間 (s)", min=0.0, max=20.0, step=0.004, initial_value=0.0)
        self.speed = g.add_dropdown("播放速度", options=["0.1", "0.25", "0.5", "1", "2"], initial_value="1")
        btn = g.add_button_group("播放", options=["播放 / 暫停", "起點", "Lift", "Hold"])
        self.center = g.add_button("對準物件")
        self.latest = g.add_button("最新完成")
        self.info = g.add_markdown("")
        self.refresh()
        self.load()
        self.timeline.on_update(lambda e: self.seek(self.timeline.value) if e.client_id is not None else None)
        selectors = [self.obj, self.choice, self.mass, self.method]
        if self.nine:
            selectors.extend([self.ratio, self.multiplier])
        for h in selectors:
            h.on_update(lambda e: self.load() if e.client_id is not None else None)
        btn.on_click(lambda e: self.action(e.target.value))
        self.center.on_click(lambda _: self.focus())
        self.latest.on_click(lambda _: self.jump())

    def options(self) -> list:
        return list(dict.fromkeys(r["candidate"] for r in self.records.values() if r["key"] == self.obj.value))

    def refresh(self) -> None:
        for label, r in self.records.items():
            if label not in self.finished and (r["path"] / "done.json").is_file():
                self.finished[label] = read(r["path"] / "done.json")
        self.head.content = f"已記錄 **{len(self.finished)} / {len(self.records)}** · 含失敗"

    def jump(self) -> None:
        with self.lock:
            if not self.finished:
                return
            label = max(self.finished, key=lambda k: self.finished[k]["finished"])
            row = self.records[label]
            self.obj.value = row["key"]
            self.choice.options = self.options()
            self.choice.value = row["candidate"]
            self.mass.value = str(row["mass_g"])
            if self.nine:
                self.method.value = "LA06" if row["family"] == "LA06" else "Position"
                if self.method.value == "Position":
                    self.ratio.options = ("1.0", "2.0")
                self.ratio.value = "2.0" if row["family"] == "P200" else "1.0"
                self.multiplier.value = f"{row['speed']}×"
            else:
                self.method.value = row["display"]
            self.load()

    def action(self, what: str) -> None:
        with self.lock:
            if what == "播放 / 暫停":
                if self.elapsed >= self.t[-1]:
                    self.elapsed = 0
                self.play = not self.play
                self.last = time.monotonic()
            elif what == "起點":
                self.seek(0)
            else:
                at = np.flatnonzero(self.data["phase"] == what.lower())
                if at.size:
                    self.seek(self.t[at[0]])

    def focus(self) -> None:
        center = self.sim.data.body("object").xipos.copy() + [0, 0, 0.048]
        for client in self.server.get_clients().values():
            client.camera.position = tuple(center + [0.48, -0.32, 0.28])
            client.camera.look_at = tuple(center)
            client.camera.up_direction = (0, 0, 1)

    def load(self) -> None:
        with self.lock:
            self.play = False
            k = self.obj.value
            g = self.mass.value
            if k != self.key:
                if self.choice.value not in self.options():
                    self.choice.options = self.options()
                    self.choice.value = self.choice.options[0]
                self.server.scene.reset()
                with tempfile.TemporaryDirectory() as tmp:
                    self.sim = scene_for(k, int(g), Path(tmp)).sim
                self.arms = SimulationArmVisuals(self.server, self.sim)
                self.view = ViserMujocoScene(self.server, self.sim.model, num_envs=1)
                self.view.camera_tracking_enabled = False
                self.view.geom_groups_visible[0] = False
                self.view.geom_groups_visible[3] = False
                self.view._sync_visibilities()
            name = self.choice.value
            label = self.method.value
            self.title = label
            if self.nine:
                adaptive = label == "LA06"
                self.ratio.options = ("1.0",) if adaptive else ("1.0", "2.0")
                self.ratio.disabled = adaptive
                family = "LA06" if adaptive else ("P100" if self.ratio.value == "1.0" else "P200")
                label = family + "x" + self.multiplier.value[0]
                self.title = f"{family} · {self.multiplier.value} · 擠壓比 {self.ratio.value}"
            self.label = (name, int(g), label)
            rec = self.records.get(self.label)
            path = rec["path"] if rec else None
            self.pending = not path or not (path / "done.json").exists()
            self.target = np.full(1, np.nan)
            self.stages = None
            self.cg = bool(rec and rec.get("group") == "CG19")
            if self.pending:
                a = np.load(R / "plans" / name / f"pre_{g}.npz")
                restore(self.sim, a["integration"])
                self.data = dict(
                    qpos=[self.sim.data.qpos.copy()], phase=["pregrasp"], grip=[0], slips=[0], table_contacts=[0]
                )
                self.t = np.zeros(1)
                self.message = "等待結果 · 顯示凍結 Pregrasp" if rec else "本次未選取此組合"
            else:
                done = read(path / "done.json")
                check(path / "replay.npz", done["sha256"]["replay.npz"])
                self.message = rec.get("reason") or done.get("reason") or done["status"]
                with np.load(path / "replay.npz") as z:
                    self.data = {i: z[i] for i in ["qpos", "phase", "grip", "slips", "table_contacts"]}
                    self.t = z["time_s"] - z["time_s"][0]
                    if "decisions.csv" in done["sha256"]:
                        check(path / "decisions.csv", done["sha256"]["decisions.csv"])
                    self.target = targets(path, z["time_s"], z["phase"])
                    if "speed" in rec and rec["method"] == "load_adaptive":
                        check(path / "mpc_episode.json", done["sha256"]["mpc_episode.json"])
                        self.stages = stage_trace(path, z["time_s"], z["phase"])
                    if "speed" in rec or rec.get("group") in ("P100", "P200", "CG19", "LA03", "LA06"):
                        from measure import forces, masks

                        check(path / "contacts.npz", done["sha256"]["contacts.npz"])
                        self.data["grip"], _, _ = forces(path, masks(k), len(self.t))
            self.timeline.max = max(0.004, float(self.t[-1]))
            self.seek(0.0)
            if self.key != k:
                self.focus()
            self.key = k

    def seek(self, t: float) -> None:
        with self.lock:
            self.elapsed = min(t, float(self.t[-1]))
            if self.elapsed >= self.t[-1]:
                self.play = False
            i = max(0, int(np.searchsorted(self.t, self.elapsed + 1e-9, side="right")) - 1)
            d = self.sim.data
            d.qpos[:] = self.data["qpos"][i]
            mj.mj_forward(self.sim.model, d)
            with self.server.atomic():
                self.view.update_from_mjdata(d)
                self.arms.update(d)
                self.timeline.value = float(self.t[i])
                goal = f"{self.target[i]:.2f} N" if np.isfinite(self.target[i]) else "—"
                if self.cg and self.data["phase"][i] in ("lift", "hold"):
                    goal = "19 N 設定 · 保持指令"
                timing = ""
                if self.stages is not None or self.nine:
                    first = np.flatnonzero(self.data["phase"] == self.data["phase"][i])[0]
                    elapsed = self.t[i] - self.t[max(0, first - 1)]
                    timing = f"相位 {elapsed:.3f} s"
                    if self.stages is not None:
                        timing += f" · MPC Stage {self.stages[i] or '—'}"
                    timing += "  \n"
                demand = "" if self.nine and self.method.value == "Position" else f"MPC 需求 {goal}  \n"
                self.info.content = (
                    f"**{self.title}**  \n"
                    f"{timing}{demand}"
                    f"**{self.data['phase'][i]}** · {self.t[i]:.3f} / {self.t[-1]:.3f} s · 右手  \n"
                    f"握力 {self.data['grip'][i]:.2f} N · 滑移事件 {self.data['slips'][i]} "
                    f"· 桌面接觸 {self.data['table_contacts'][i]}  \n"
                    f"嚴格判定 · {self.message}  \nclean 表示通過嚴格判定。"
                )

    def run(self) -> None:
        tick = 0.0
        while True:
            with self.lock:
                now = time.monotonic()
                if now - tick > 3:
                    self.refresh()
                    if self.pending and self.label in self.finished:
                        self.load()
                    tick = now
                if self.play:
                    self.seek(self.elapsed + (now - self.last) * float(self.speed.value))
                    self.last = now
            time.sleep(0.025 if self.play else 0.12)
