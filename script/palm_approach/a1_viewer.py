"""A1 and archived planning, with incremental playback of actual MuJoCo states."""

import os
import csv
import threading
from pathlib import Path
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
import viser
from mjviser import ViserMujocoScene
from ada_grasp_ctrl.pipeline.simulation_visuals import SimulationArmVisuals
from ada_grasp_ctrl.motion_planning.palm_approach import DT, CHANNELS
from .frozen import OUT, NAMES, BY_ID, FrozenScene, checked, read
from .viewer import Player

OLD = Path(os.environ["F"])
SETS = ("A1 參考軌跡", "A1 MuJoCo 實際執行", "首輪參考與失敗診斷")
SLOW = Path(os.environ["SLOW187"]) if "SLOW187" in os.environ else None
IDEAL = Path(os.environ["IDEAL187"]) if "IDEAL187" in os.environ else None
IDEAL_LABEL = "A1 Ideal · 50 · 1.0×"
WELD = Path(os.environ["WELD187"]) if "WELD187" in os.environ else None
WELD_LABEL = "A1 Mocap + Weld · 50 · 1.0×"
FULL = Path(os.environ["FULL187"]) if "FULL187" in os.environ else None
FULL_LABEL = "A1 Mocap + Weld · 200 · 1.0×"
LABELS = dict(
    approach="接近與預形",
    connector="Connector",
    stabilize="停穩等待",
    grasp="Grasp",
    squeeze="Squeeze",
    lift="Lift",
    hold="Hold",
)


def graph(speed, b, mpc):
    img = Image.new("RGB", (640, 156), "#f3f6fa")
    draw = ImageDraw.Draw(img)
    top = max(120.0, float(max(speed)) * 1.04)
    x = np.linspace(46, 626, len(speed))
    y = 130 - 115 * speed / top
    draw.line((46, 130, 626, 130), fill="#abb8c7", width=2)
    draw.text((2, 6), str(round(top)), fill="#34425a")
    draw.text((14, 119), "0", fill="#34425a")
    draw.line((46, 130 - 11500 / top, 626, 130 - 11500 / top), fill="#c3483f", width=2)
    for j, label, color in [(b, "via", "#07866c"), (mpc, "MPC", "#9a5b12")]:
        if j is not None and j < len(speed):
            draw.line((x[j], 10, x[j], 132), fill=color, width=3)
            draw.text((x[j] - 10, 134), label, fill=color)
    if len(speed) > 1:
        draw.line(list(zip(x, y)), fill="#165ac2", width=3)
    return np.asarray(img)


def error_plot(a: dict, bound: int, end: int) -> np.ndarray:
    """Separate scales make the much smaller PD residual visible."""
    img = Image.new("RGB", (640, 222), "#f3f6fa")
    draw = ImageDraw.Draw(img)
    n = len(a["time_s"])
    x = np.linspace(65, 619, n)
    for j, (label, series, lo, hi, color) in enumerate(
        [
            (
                ("Arm joint max (deg)", abs(a["error"][:, 2:8]).max(1), 0, n, "#b04620")
                if "weld_active" in a
                else ("Before projection (mm)", a["raw_error"][:, 0], 1, end + 1, "#b04620")
            ),
            ("Measured incl. PD (mm)", a["error"][:, 0], 0, n, "#165ac2"),
            ("Measured incl. PD (deg)", a["error"][:, 1], 0, n, "#00775f"),
        ]
    ):
        base = 68 + 70 * j
        y = series[lo:hi]
        peak = float(max(y, default=0))
        draw.text((65, base - 65), f"{label}   max {peak:.6g}", fill=color)
        draw.line((65, base, 619, base), fill="#abb8c7")
        if len(y) > 1:
            draw.line(list(zip(x[lo:hi], base - 46 * y / max(peak, 1e-15))), fill=color, width=3)
    for i, name, col in [(bound, "via", "#00775f"), (end, "PD", "#754797"), (n - 1, "stop", "#303c52")]:
        if i < n:
            draw.line((x[i], 20, x[i], 208), fill=col, width=2)
            draw.text((x[i] - 14, 208), name, fill=col)
    return np.asarray(img)


class Replay(Player):
    def __init__(self):
        self.lock = threading.RLock()
        self.play = False
        self.key = None
        self.close = False
        self.server = s = viser.ViserServer(host="127.0.0.1", port=8089, label="Palm187 · A1")
        assert s.get_port() == 8089
        s.initial_camera.position = (1.43, -1.35, 0.90)
        s.initial_camera.look_at = (0.4, -0.4, 0.22)
        s.initial_camera.up = (0, 0, 1)
        g = s.gui
        g.configure_theme(control_layout="floating", control_width="large", show_logo=False, show_share_button=False)
        g.add_markdown("### Palm187 · A1 連續接近")
        self.head = g.add_markdown("")
        self.dataset = g.add_dropdown("資料集", options=SETS)
        self.filt = g.add_dropdown("結果", options=["全部", "通過", "失敗"])
        self.obj = g.add_dropdown("物體", options=["—"])
        self.choice = g.add_dropdown("抓姿", options=["—"])
        self.mass = g.add_dropdown("質量 (g)", options=["100"])
        self.desc = g.add_markdown("")
        self.stage = g.add_dropdown("階段", options=["起點"])
        self.timeline = g.add_slider("時間 (s)", min=0.0, max=15.0, step=DT, initial_value=0.0)
        self.speed = g.add_dropdown("播放倍率", options=["0.1", "0.25", "0.5", "1", "2"], initial_value="1")
        g.add_button_group("控制", options=["播放 / 暫停", "起點", "終點"]).on_click(
            lambda e: self.action(e.target.value)
        )
        g.add_button_group("定位", options=["途經點", "最深處", "MPC / PD"]).on_click(
            lambda e: self.action(e.target.value)
        )
        g.add_button_group("案例", options=["下一筆失敗", "最新完成", "聚焦"]).on_click(
            lambda e: self.jump(e.target.value)
        )
        self.plot = g.add_image(np.zeros((156, 640, 3), np.uint8), label="手腕速度 mm/s · 紅線 100")
        self.err_plot = g.add_image(
            np.zeros((222, 640, 3), np.uint8), label="藍色腕部位置 mm · 綠色姿態 °", visible=False
        )
        self.mode = g.add_dropdown("姿態", options=["實測", "參考"], visible=False)
        self.mode.on_update(lambda e: self.scrub() if e.client_id is not None else None)
        self.info = g.add_markdown("")
        self.catalog = {}
        for kind, path in ((0, OUT), (2, OLD)):
            rows = {}
            for n in NAMES:
                rec = read(path / "plans" / n / "result.json")
                for v in rec["validation"]:
                    rows[n, str(v["mass_g"])] = (rec["plan"], v, path / "plans" / n)
            self.catalog[kind] = rows
        self.catalog[1] = {}
        self.slow_sets = {}
        self.slow_stamp = None
        self.refresh()
        if self.catalog.get(-3):
            self.dataset.value = FULL_LABEL
        elif self.catalog.get(-2):
            self.dataset.value = WELD_LABEL
        elif self.catalog.get(-1):
            self.dataset.value = IDEAL_LABEL
        self.load()
        self.timeline.on_update(lambda e: self.scrub() if e.client_id is not None else None)
        for h in (self.dataset, self.filt, self.obj, self.choice, self.mass):
            h.on_update(lambda e: self.load() if e.client_id is not None else None)
        self.stage.on_update(lambda e: self.action(e.target.value) if e.client_id is not None else None)

    def refresh(self):
        with self.lock:
            done = self.catalog[1]
            before = len(done)
            for key in self.catalog[0]:
                if key in done:
                    continue
                root = OUT / "trials" / "_".join(key)
                f = root / "done.json"
                if not f.exists():
                    continue
                meta = read(f)
                p, v, _ = self.catalog[0][key]
                if meta["trajectory"] != v["trajectory"]:
                    continue
                done[key] = (
                    p,
                    dict(
                        v,
                        status="pass" if meta["row"]["task"] else "fail",
                        result=meta["row"],
                        finished=f.stat().st_mtime,
                        hash=meta["sha256"],
                    ),
                    root,
                )
            if before != len(done) or not before:
                ok = sum(v["result"]["task"] for _, v, _ in done.values())
                self.head.content = f"規劃 50/50 · 重驗 200/200  \n模擬 {len(done)}/200 · Task 通過 {ok} · 含失敗"
                print("updated", len(done), ok, flush=True)
                if hasattr(self, "kind") and self.kind == 1 and before != len(done):
                    self.options()

            if SLOW:
                self.refresh_slow()

            if IDEAL:
                self.refresh_experiment(-1, IDEAL, IDEAL_LABEL)
            if WELD:
                self.refresh_experiment(-2, WELD, WELD_LABEL)

            if FULL:
                self.refresh_experiment(-3, FULL, FULL_LABEL)

    def full_header(self) -> str:
        results = [v["result"] for _, v, _ in self.catalog[-3].values()]
        counts = [sum(r[field] for r in results) for field in ("task", "clean_2", "clean_1")]
        return f"已完成 {len(results)}/200 · Task {counts[0]} · Clean {counts[1]} · Strict {counts[2]}"

    def refresh_experiment(self, kind: int, base: Path, label: str) -> None:
        """Publish only completed paths matching this exact original reference."""
        rows = self.catalog.setdefault(kind, {})
        size = len(rows)
        for key in self.catalog[0]:
            if kind != -3 and key[1] != "100":
                continue
            root = base / "trials" / "_".join(key)
            path = root / "done.json"
            if key in rows or not path.exists():
                continue
            meta = read(path)
            p, v, _ = self.catalog[0][key]
            r = meta["row"]
            assert v["trajectory"] == meta["trajectory"] and r["fingerprint"] == v["fingerprint"]
            rows[key] = (
                p,
                dict(
                    v,
                    status="pass" if (r["task"] if kind == -3 else r["passed"]) else "fail",
                    result=r,
                    finished=path.stat().st_mtime,
                    hash=meta["sha256"],
                ),
                root,
            )
        if rows and label not in self.dataset.options:
            self.select(self.dataset, (label, *self.dataset.options))
        if size != len(rows):
            if getattr(self, "kind", None) == kind:
                self.head.content = (
                    self.full_header()
                    if kind == -3
                    else f"{label} · 已完成 {len(rows)}/50 · 100 g · 原速 · PD 交接即停"
                )
            print(label + " available", len(rows), flush=True)
            if not size and hasattr(self, "kind") and not self.server.get_clients():
                self.dataset.value = label
                self.load()
            if getattr(self, "kind", None) == kind:
                self.options()

    def refresh_slow(self):
        path = SLOW / "sweep.csv"
        sources = [p for p in (path, SLOW / "extra15.csv", SLOW / "extra_low.csv") if p.exists()]
        stamp = tuple(p.stat().st_mtime_ns for p in sources)
        if not sources or self.slow_stamp == stamp:
            return
        self.slow_stamp = stamp
        rows = []
        for file in sources:
            with file.open() as stream:
                rows.extend(csv.DictReader(stream))
        for r in rows:
            pct = int(r["percent"])
            if pct not in self.slow_sets:
                self.slow_sets[pct] = len(self.catalog)
                self.catalog[self.slow_sets[pct]] = {}
            catalog = self.catalog[self.slow_sets[pct]]
            key = (r["candidate"], r["mass_g"])
            if key in catalog:
                continue
            root = SLOW / f"p{pct:02d}"
            trial = root / "trials" / "_".join(key)
            meta = read(trial / "done.json")
            target = root / "refs" / ("_".join(key) + ".npz")
            cert = read(target.with_suffix(".json"))
            plan, v, _ = self.catalog[0][key]
            assert cert["trajectory"] == meta["trajectory"] and cert["source"] == v["trajectory"]
            assert meta["row"]["fingerprint"] == v["fingerprint"] == r["fingerprint"]
            catalog[key] = (
                plan,
                dict(
                    v,
                    status="pass" if meta["row"]["task"] else "fail",
                    file=str(target),
                    trajectory=meta["trajectory"],
                    result=meta["row"],
                    finished=(trial / "done.json").stat().st_mtime,
                    hash=meta["sha256"],
                    qualified=int(r["qualified"]),
                    actual_percent=float(r["actual_percent"]),
                ),
                trial,
            )
        choices = SETS + tuple(f"A1 減速實測 {pct}%" for pct in sorted(self.slow_sets, reverse=True))
        self.select(self.dataset, choices)
        self.head.content = f"原 A1 · 規劃 50/50 · Task 137/200  \n成功轉失敗 32 組 · 已減速實測 {len(rows)} 次"
        if getattr(self, "kind", 0) >= 3:
            self.options()

    def kind_index(self):
        label = self.dataset.value
        if label == FULL_LABEL:
            return -3
        if label == WELD_LABEL:
            return -2
        if label == IDEAL_LABEL:
            return -1
        if label in SETS:
            return SETS.index(label)
        return self.slow_sets[int(label.split()[-1][:-1])]

    def label(self, kind):
        if kind == -3:
            return FULL_LABEL
        if kind == -2:
            return WELD_LABEL
        if kind == -1:
            return IDEAL_LABEL
        if kind < 3:
            return SETS[kind]
        return next(f"A1 減速實測 {pct}%" for pct, idx in self.slow_sets.items() if idx == kind)

    def options(self, prefer=None):
        kind = self.kind_index()
        rows = self.catalog[kind]
        status = {"通過": "pass", "失敗": "fail"}.get(self.filt.value)
        keys = [k for k, (_, v, _) in rows.items() if not status or v["status"] == status]
        if not keys:
            self.filt.value = "全部"
            keys = list(rows)
        if not keys:
            return None
        self.select(self.obj, sorted({rows[k][1]["key"] for k in keys}), rows[prefer][1]["key"] if prefer else None)
        self.select(
            self.choice,
            sorted({n for n, m in keys if rows[n, m][1]["key"] == self.obj.value}),
            prefer[0] if prefer else None,
        )
        self.select(
            self.mass, sorted({m for n, m in keys if n == self.choice.value}, key=int), prefer[1] if prefer else None
        )
        return self.choice.value, self.mass.value

    def load(self, prefer=None):
        with self.lock:
            self.play = False
            key = self.options(prefer)
            if not key:
                return
            self.kind = self.kind_index()
            if self.kind == -3:
                self.head.content = self.full_header()
            elif IDEAL:
                self.head.content = (
                    f"{self.label(self.kind)} · 已完成 {len(self.catalog[self.kind])}/50 · 100 g · 原速 · PD 交接即停"
                    if self.kind in (-1, -2)
                    else "歷史資料 · " + self.label(self.kind)
                )
            p, v, root = self.catalog[self.kind][key]
            actual = self.kind not in (0, 2)
            folder = OUT / "plans" / key[0] if actual else root
            with np.load(checked(folder / v["file"], v["trajectory"])) as z:
                ref = dict(z)
            self.bound = int(ref["bound"])
            self.pre = len(ref["q"]) - 1
            self.goal = ref["wrist"][-1]
            self.mpc = None
            self.jumps = {"起點": 0}
            if self.kind == 2 and not v.get("ik_steps", 30) < 30:
                self.jumps["30 mm"] = self.bound
            if self.kind != 2:
                self.jumps["途經點"] = self.bound
            result = "通過" if v["status"] == "pass" else "失敗"
            self.desc.content = f"**{result}** · {p['method']} · {p['offset_mm']:.2f} mm"
            if actual:
                row = v["result"]
                why = "完成" if row.get("passed", row.get("task")) else row["reason"]
                collision = "通過" if row["collision_ok"] else "未通過"
                speed = f"{row['connector_peak_mm_s']:.1f} mm/s" if row["frames"] > self.bound else "未進入"
                hold = f"{row['stable_s']:.3f} s" if row["stable_s"] is not None else "未到位"
                self.desc.content = (
                    f"**Task {result}** · {p['method']} · {p['offset_mm']:.2f} mm  \n"
                    f"{why} · 接近碰撞檢查{collision}  \n"
                    f"末段實測峰值 {speed} · 等待 {hold}"
                )
                if self.kind in (-1, -2):
                    gate = "通過" if row["handoff"] else "未到達" if row["stable_s"] is None else "逾時"
                    if row["stable_s"] is None:
                        collision = "已觀測段無超限" if row["collision_ok"] else "未通過"
                        why = "關節超限，提前結束" if row["error"] == "live_joint_limit_overshoot" else why
                    self.desc.content = (
                        f"**檢查{result}** · {why}  \n碰撞{collision} · 交接{gate} · 等待 {hold}  \n末段峰速 {speed}"
                    )
                if self.kind == -3:
                    self.desc.content += (
                        f"  \nClean {row['clean_2']} · Strict {row['clean_1']}"
                        f" · 舊 PD {row['pd']} · Pregrasp {row['baseline']}"
                        f"  \n交接前物體峰值 {row['peak_mm']:.3f} mm · {row['peak_deg']:.3f}°"
                    )
                if self.kind >= 3:
                    state = "通過" if v["qualified"] else "未通過"
                    self.desc.content += (
                        f"  \n接近平均倍率 {v['actual_percent']:.2f}% · 本檔 {len(self.catalog[self.kind])}/32"
                        f"  \nTask ＋ 碰撞 ＋ 腕速 {state}"
                    )
                with np.load(checked(root / "replay.npz", v["hash"]["replay.npz"])) as z:
                    a = {k: z[k] for k in ("wrist", "qpos", "time_s", "phase", "grip", "depth", "count")}
                    if self.kind == -3:
                        # Frame zero was sampled before enabling the equality.
                        end = np.isin(a["phase"], ["approach", "connector", "stabilize"]).sum()
                        sl = slice(1, end)
                        idx = np.minimum(np.arange(1, end), self.pre)
                        actual = Rotation.from_matrix(z["rotation"][sl])
                        target = Rotation.from_quat(z["mocap_quat"][sl], scalar_first=True)
                        a["error"] = np.column_stack(
                            [
                                1000 * np.linalg.norm(a["wrist"][sl] - z["mocap_pos"][sl], axis=1),
                                np.degrees((actual * target.inv()).magnitude()),
                                np.degrees(a["qpos"][sl, 28:34] - ref["q"][idx, 28:34]),
                            ]
                        )
                        a["ref_wrist"] = ref["wrist"]
                        self.jumps["PD 切換"] = self.pre
                        self.err_plot.image = error_plot(
                            dict(error=a["error"], time_s=a["time_s"][sl], weld_active=z["weld_active"][sl]),
                            self.bound - 1,
                            self.pre - 1,
                        )
                    if self.kind in (-1, -2):
                        a.update({k: z[k] for k in ("error", "stable", "ref_q", "ref_wrist")})
                        if self.kind == -2:
                            a.update({k: z[k] for k in ("mocap_error", "weld_active", "pd_active", "qvel")})
                            self.desc.content += (
                                f"  \n腕部峰值 {row['peak_mm']:.4g} mm · {row['peak_deg']:.4g}° · 橘色為最大關節誤差 °"
                            )
                        else:
                            a["raw_error"] = z["raw_error"]
                            self.desc.content += "  \n橘色為校正前腕部偏差 mm"
                        self.jumps["PD 切換"] = self.pre
                        self.jumps["交接通過" if row["handoff"] else "停止檢查"] = len(a["qpos"]) - 1
                        if row["first_violation"]:
                            self.jumps["首次超限"] = row["first_violation"]["index"]
                        self.err_plot.image = error_plot(a, self.bound, self.pre)
                a["speed"] = np.r_[0, np.linalg.norm(np.diff(a["wrist"], axis=0), axis=1) / DT]
                a["target"] = np.full(len(a["qpos"]), np.nan)
                if "decisions.csv" in v["hash"]:
                    with checked(root / "decisions.csv", v["hash"]["decisions.csv"]).open() as f:
                        for decision in csv.DictReader(f):
                            mask = (a["phase"] == decision["phase"]) & (a["time_s"] > float(decision["time_s"]) + 1e-9)
                            a["target"][mask] = float(decision["target_N"] or "nan")
                if len(a["phase"]) > self.pre:
                    self.jumps["Pregrasp"] = self.pre
                for ph in dict.fromkeys(a["phase"]):
                    i = int(np.flatnonzero(a["phase"] == ph)[0])
                    if ph == "grasp":
                        self.mpc = max(0, i - 1)
                        self.jumps["MPC"] = self.mpc
                    self.jumps[LABELS.get(ph, ph)] = i
                quat = Rotation.from_quat(a["qpos"][:, 59:], scalar_first=True)
                a["angle"] = np.degrees((quat * quat[0].inv()).magnitude())
                a["drift"] = np.linalg.norm(a["qpos"][:, 56:59] - a["qpos"][0, 56:59], axis=1) * 1000
            else:
                a = ref
                if v["status"] == "fail":
                    self.desc.content += f"  \n僅末段診斷 · {v['error']}"
                else:
                    self.jumps["Pregrasp"] = self.pre
            self.err_plot.visible = self.kind < 0
            self.mode.visible = self.kind in (-1, -2)
            self.mode.value = "實測"
            self.data = a
            self.end = (len(a["speed"]) - 1) * DT
            self.jumps = {k: i for k, i in self.jumps.items() if i < len(a["speed"])}
            self.jumps["終點"] = len(a["speed"]) - 1
            self.peak = int(np.argmax(a["depth"][: (self.mpc or self.pre) + 1, :10].max(1)))
            if self.kind in (-1, -2):
                self.peak = int(np.argmax(a["depth"][:, :10].max(1)))
            self.stage.options = tuple(self.jumps)
            self.stage.value = "起點"
            self.timeline.max = max(DT, self.end)
            if hasattr(self, "reference_handle"):
                self.reference_handle.remove()
                del self.reference_handle
            if self.key != key:
                self.sim = FrozenScene(BY_ID["_".join(key)]).sim
                self.pose = self.sim.data.qpos[56:].copy()
                self.server.scene.reset()
                self.arms = SimulationArmVisuals(self.server, self.sim)
                self.view = ViserMujocoScene(self.server, self.sim.model, num_envs=1)
                self.view.camera_tracking_enabled = False
                self.view.geom_groups_visible[0] = False
                self.view.geom_groups_visible[3] = False
                self.view._sync_visibilities()
                self.key = key
            pts = a["wrist"][: self.pre + 1]
            if len(pts) > 1:
                seg = np.stack((pts[:-1], pts[1:]), axis=1)
                colors = np.empty_like(seg, dtype=np.uint8)
                colors[:] = (25, 117, 193)
                colors[self.bound :] = (12, 168, 120) if v["status"] == "pass" else (217, 65, 44)
                self.server.scene.add_line_segments(
                    "/approach_path", points=seg.astype(np.float32), colors=colors, line_width=3
                )
            if self.kind in (-2, -3):
                target = a["ref_wrist"]
                seg = np.stack([target[:-1], target[1:]], axis=1)
                self.reference_handle = self.server.scene.add_line_segments(
                    "/weld_reference", points=seg.astype(np.float32), colors=(242, 167, 45), line_width=1.5
                )
            self.plot.image = graph(a["speed"] * 1000, self.bound, self.mpc)
            self.seek(0.0)
            print("loaded", self.label(self.kind), key, self.end, flush=True)

    def jump(self, what):
        with self.lock:
            if what == "聚焦":
                return self.focus()
            if what == "最新完成":
                idx = max(
                    (1, *self.slow_sets.values(), *(j for j in (-1, -2, -3) if self.catalog.get(j))),
                    key=lambda j: max((v["finished"] for _, v, _ in self.catalog[j].values()), default=0),
                )
                records = self.catalog[idx]
                if not records:
                    return
                self.dataset.value = self.label(idx)
                self.filt.value = "全部"
                self.load(max(records, key=lambda k: records[k][1]["finished"]))
                return
            kind = self.kind if self.kind != 0 else 1
            rows = self.catalog[kind]
            failed = [k for k in rows if rows[k][1]["status"] == "fail"]
            if not failed:
                return
            self.dataset.value = self.label(kind)
            self.filt.value = "失敗"
            self.load(failed[(failed.index(self.key) + 1) % len(failed)] if self.key in failed else failed[0])
            self.action("終點" if self.kind in (-1, -2) and self.pre > len(self.data["phase"]) - 1 else "最深處")

    def action(self, what):
        with self.lock:
            if what == "播放 / 暫停":
                return super().action(what)
            self.play = False
            if what == "MPC / PD":
                what = "PD 切換" if self.kind in (-1, -2) else "MPC"
            i = self.peak if what == "最深處" else self.jumps.get(what)
            if i is not None:
                self.seek(i * DT)

    def seek(self, t):
        self.elapsed = np.clip(t, 0.0, self.end)
        if self.elapsed >= self.end:
            self.play = False
        i = round(self.elapsed / DT)
        a = self.data
        d = self.sim.data
        if self.kind not in (0, 2):
            d.qpos[:] = a["qpos"][i]
            label = LABELS.get(a["phase"][i], a["phase"][i])
            if i == self.mpc:
                label = "MPC 交接"
            force = f"{a['target'][i]:.2f} N" if np.isfinite(a["target"][i]) else "無目標"
            footer = f"物體 {a['drift'][i]:.3f} mm · {a['angle'][i]:.3f}°  \nMPC {force} · 實測 {a['grip'][i]:.2f} N"
            if self.kind == -3 and 0 < i <= len(a["error"]):
                if i == self.pre:
                    label = "Pregrasp · PD 切換"
                err = a["error"][i - 1]
                mode = "Weld" if i < self.pre else "PD"
                footer += f"  \n{mode} · 腕部 {err[0]:.5g} mm · {err[1]:.5g}° · 六軸最大偏差 {max(abs(err[2:])):.4g}°"
            if self.kind in (-1, -2):
                if self.mode.value == "參考":
                    d.qpos[:56] = a["ref_q"][i]
                err = a["error"][i]
                before = f"{a['raw_error'][i, 0]:.5f} mm" if self.kind == -1 and 0 < i <= self.pre else "—"
                tag = "尚未抵達" if i < self.pre else "窗內合格" if a["stable"][i] else "未穩定"
                if i == self.pre:
                    label = "Pregrasp · PD 切換"
                if i >= self.pre and a["stable"][i]:
                    k = i
                    while k > self.pre and a["stable"][k - 1]:
                        k -= 1
                    tag = f"連續 {(i - k) * 4} / 50 ms"
                details = f"校正前 {before}"
                if self.kind == -2:
                    mode = "Weld" if a["weld_active"][i] else "PD"
                    peak_rate = np.degrees(abs(a["qvel"][i, 28:34])).max()
                    details = f"{mode} · 最大關節偏差 {max(abs(err[2:8])):.4g}° · 峰速 {peak_rate:.3f}°/s"
                footer = (
                    f"物體 {a['drift'][i]:.4f} mm · {a['angle'][i]:.4f}°  \n"
                    f"實測誤差 {err[0]:.6g} mm · {err[1]:.6g}°  \n{details} · {tag}  \n"
                    f"手腕 XYZ mm 參考 {np.round(a['ref_wrist'][i] * 1000, 3)}  \n"
                    f"實測 {np.round(a['wrist'][i] * 1000, 3)}"
                )
        else:
            d.qpos[:56] = a["q"][i]
            d.qpos[56:] = self.pose
            label = "接近與預形" if i < self.bound else "途經點" if i == self.bound else "Connector"
            if i == self.pre:
                label = "Pregrasp"
            if self.kind == 2 and self.bound == 0:
                label = "首輪失敗片段"
            footer = "物體固定 · 無 MPC 目標或實測握力"
        mj.mj_forward(self.sim.model, d)
        contacts = " · ".join(f"{k} {v * 1000:.3f}" for k, v in zip(CHANNELS[:10], a["depth"][i]) if v > 0)
        with self.server.atomic():
            self.view.update_from_mjdata(d)
            self.arms.update(d)
            self.timeline.value = i * DT
            self.stage.value = max((k for k, j in self.jumps.items() if j <= i), key=self.jumps.get)
            dist = np.linalg.norm(a["wrist"][i] - self.goal) * 1000
            self.info.content = (
                f"**{label}** · {i * DT:.3f} / {self.end:.3f} s  \n"
                f"手腕 {a['speed'][i] * 1000:.2f} mm/s · 距 Pregrasp {dist:.2f} mm  \n"
                f"穿透 (mm) · {contacts or '0'}  \n"
                f"接觸 {d.ncon} 點（含支撐與自碰）  \n{footer}"
            )


if __name__ == "__main__":
    player = Replay()
    print("READY", flush=True)
    player.run()
