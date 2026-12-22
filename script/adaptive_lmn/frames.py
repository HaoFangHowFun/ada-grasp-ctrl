"""Read published data only. Integer milliseconds determine decision boundaries."""

import json
from pathlib import Path
import numpy as np
from ada_grasp_ctrl.paths import project_root

DIGITS = "Thumb Index Middle Ring Pinky Palm".split()
OLDGROUPS = dict(
    A="Legacy whole hand", B="Restored costs", C="Joint solver", D="Ramp", E="Net load", F="Fixed 5 N", G="Fixed 15 N"
)

BASE = project_root() / "output/adaptive_mpc_htok/20261221_160000"
GROUPS = dict(I="2 N · 20 mm/s", L="4 N · 20 mm/s", M="2 N · 10→20 mm/s", N="4 N · 10→20 mm/s")
POSES = "c0263 c0245 c0233 c0249 c0255".split()


def read(p: Path) -> dict:
    return json.loads(p.read_text())


def folder(root: Path, pose: str, mass: str, group: str) -> Path:
    if group == "I":
        root = BASE
    return root / "runs" / group / "P" / pose / str(mass) / "A"


def minimum(t: dict | None) -> tuple:
    per = [None] * 6
    if t is None:
        return None, per, None, None
    extra = None
    if t["phase"] in ("lift", "hold") and t["mode"] == ">=" and t.get("hand_gamma") is None:
        for j, n in zip(t["finger"], t["minimum_n"], strict=True):
            per[j] = (per[j] or 0) + n
        extra = t["target"] - sum(t["minimum_n"])
    return t["target"], per, extra, t["predicted_n"]


def predicted(t: dict | None) -> list:
    if not t or t["predicted"] is None:
        return [None] * 6
    return np.bincount(t["finger"], weights=t["predicted"][::3], minlength=6).tolist()


def first(mask: np.ndarray) -> int | None:
    match = np.flatnonzero(mask)
    return int(match[0]) if len(match) else None


class Run:
    def __init__(self, p: Path) -> None:
        self.path = p
        self.info = read(p / "ready.json")
        self.meta = read(p / "replay.json")
        self.md = md = read(p / "model.json")
        self.group = self.info["group"]
        with np.load(p / "replay.npz") as z:
            self.f = f = {k: z[k] for k in z.files}
        with np.load(p / "contacts.npz") as z:
            self.points, self.offsets, self.wrist, self.com = (z[k] for k in ("points", "offsets", "wrist", "com"))
        self.ticks = [json.loads(x) for x in (p / "ticks.jsonl").read_text().splitlines()]
        self.ms = np.rint(1000 * f["time_s"]).astype(int)
        self.end = len(self.ms) - 1
        assert (
            self.info["frames"] == self.end + 1 and len(self.offsets) == self.end + 2 and np.all(np.diff(self.ms) == 4)
        )
        self.starts = np.array([self.index(t["time_s"]) for t in self.ticks])
        self.ids = np.searchsorted(self.starts, np.arange(self.end + 1), side="right") - 1
        self.lift = next((int(i) for i, t in zip(self.starts, self.ticks) if t["phase"] == "lift"), None)
        self.home = self.lift if self.lift is not None else self.end
        self.sat = first(np.any(f["saturated"], axis=1))
        self.pinky = first(f["saturated"][:, 17])
        self.reject = next((int(i) for i, t in zip(self.starts, self.ticks) if not t["solver"]["accepted"]), None)
        self.slips = [x for x in read(p / "events.json") if x["kind"] == "slip"]
        self.slip = self.index(self.slips[0]["time_s"]) if self.slips else None
        self.cap = min(a[51][1] for a in (md["force"], md["joint_force"]) if a[51][1] > 0)
        self.angles = f["qpos"][:, md["qpos"][34:]]
        low, high = np.array(md["limits"])[34:].T
        self.excess = np.maximum(low - self.angles, self.angles - high)
        self.outside = first(np.any(self.excess > 0, axis=1))
        self.events = {
            "Saturation": self.sat,
            "Pinky CMC": self.pinky,
            "Slip": self.slip,
            "Rejection": self.reject,
            "Limit": self.outside,
        }

        def find(fn):
            return next((int(i) for i, t in zip(self.starts, self.ticks) if fn(t)), None)

        self.squeeze = find(lambda t: t["phase"] == "squeeze")
        self.clear = first(
            np.convolve(
                (np.isin(f["phase"], ["lift", "hold"]) & (f["table_contacts"] == 0) & (f["table_fz"] <= 0.2)).astype(
                    int
                ),
                np.ones(8),
                mode="valid",
            )
            == 8
        )
        self.events.update(
            {
                "Squeeze": self.squeeze,
                "Stage 2": find(lambda t: t["stage"] == 2),
                "Lift": self.lift,
                "Clear": self.clear,
                "Target 60": find(lambda t: (t["target"] or 0) >= 60),
                "Target 80": find(lambda t: (t["target"] or 0) >= 80),
                "Stop": self.end,
                "Start": 0,
            }
        )
        self.raises = []
        for t in self.ticks:
            self.raises.append(int(t.get("raised_gamma", False)) if self.group == "E" else 0)
        if self.group in "ABCD":
            for e in self.slips:
                if e.get("action_s") is not None:
                    self.raises[self.ids[self.index(e["action_s"])]] += 1
        self.raises = np.cumsum(self.raises)
        self.events["Gamma"] = find(lambda t: self.raises[t["tick_id"]] > 0)
        self.rejections = np.cumsum([not t["solver"]["accepted"] for t in self.ticks])
        self.base = f["height_m"][self.lift if self.lift is not None else self.squeeze]
        self.height = (f["height_m"] - self.base) * 1000
        self.last_slip = np.full(self.end + 1, -1)
        self.slip_tracks = {}
        for ev in self.slips:
            i = self.index(ev["time_s"])
            self.slip_tracks.setdefault(i, set()).add(ev["track"])
            self.last_slip[i:] = i

    def index(self, sec: float) -> int:
        return int(np.clip(round((sec * 1000 - self.ms[0]) / 4), 0, self.end))

    def tick(self, i: int) -> dict | None:
        return self.ticks[self.ids[i]] if self.ids[i] >= 0 else None

    def contacts(self, i: int) -> np.ndarray:
        return self.points[self.offsets[i] : self.offsets[i + 1]]

    def phase(self, i: int) -> str:
        t = self.tick(i)
        return t["phase"] if t else str(self.f["phase"][i])

    def rel(self, i: int) -> float | None:
        return (i - self.lift) * 0.004 if self.lift is not None else None

    def align(self, rel: float | None) -> tuple:
        if self.lift is None:
            return self.end, "No Lift · " + str(self.info["error"])
        if rel is None:
            return self.home, "No Lift reference · at Lift start"
        i = self.home + round(rel * 250)
        return max(0, min(i, self.end)), ("" if 0 <= i <= self.end else "Outside recording · nearest boundary")
