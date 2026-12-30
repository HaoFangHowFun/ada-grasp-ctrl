"""Freeze arc windows in the original A1 parameter before optimizing either clock."""

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from ada_grasp_ctrl.motion_planning.continuous_approach import polynomial
from ada_grasp_ctrl.motion_planning.palm_approach import ARM, DT, smooth
from .batch import digest, table
from .frozen import OUT, checked, read, save
from .weld_scene import RUN, augmented
from .ideal_inputs import inputs

ROOT = Path(os.environ["C"])
METHODS = ("timeopt", "cruise")


class PathData:
    def __init__(self, row: dict, load: bool = True):
        self.name = row["candidate"]
        self.path = ROOT / "geometry" / (self.name + ".npz")
        with np.load(checked(OUT / "plans" / self.name / "ref.npz", row["trajectory"])) as z:
            self.ref = dict(z)
        self.curve = polynomial(self.ref["points"], self.ref["ticks"] * DT)
        self.via, self.end = self.curve.x[-2:]
        self.start, self.goal = self.ref["q"][[0, -1]]
        if load:
            with np.load(self.path) as z:
                self.speed = CubicSpline(z["s"], z["speed"])
                self.lo, self.hi = z["window"]
                self.hand_caps = z["hand_caps"]
                self.length = float(z["length"])
            self.window = 0.6 * self.length

    def configuration(self, s: np.ndarray) -> np.ndarray:
        q = np.tile(self.start, (len(s), 1))
        q[:, ARM] = self.curve(s)
        q[:, 34:] += smooth(np.minimum(s / self.via, 1))[:, None] * (self.goal - self.start)[34:]
        q[s >= self.via, 34:] = self.goal[34:]
        q[s == 0] = self.start
        q[s == self.end] = self.goal
        return q

    def hand_ratio(self, s: np.ndarray) -> np.ndarray:
        u = np.minimum(s / self.via, 1)
        return 30 * u**2 * (1 - u) ** 2 / self.via * np.max(abs(self.goal[34:] - self.start[34:]) / self.hand_caps)


def freeze(r: dict) -> dict:
    path = PathData(r, False)
    original = RUN / "trials" / (path.name + "_100")
    done = read(original / "done.json")
    assert (
        done["row"]["handoff"]
        and done["trajectory"] == r["trajectory"]
        and done["row"]["fingerprint"] == r["fingerprint"]
    )
    scene = augmented(r)
    m, d = scene.sim.model, scene.sim.data
    with np.load(checked(original / "replay.npz", done["sha256"]["replay.npz"])) as z:
        for k in ("qpos", "qvel"):
            np.testing.assert_array_equal(z[k][0], getattr(d, k))
    limits = {
        x.get("name"): float(x.find("limit").get("velocity"))
        for x in ET.parse(scene.robot.urdf_path).iter("joint")
        if x.find("limit") is not None
    }
    hand = np.array([limits[m.joint(j).name] for j in range(34, 56)])
    assert hand.min() > 0
    n = int(sum(path.ref["ticks"]))
    s = np.linspace(0, path.end, n * 8 + 1)
    q = path.configuration(s[::8])
    np.testing.assert_allclose(q, path.ref["q"], atol=1e-12, rtol=0)
    w = m.body("right_hand_flange").id
    jac = np.empty((3, m.nv))
    fk = mj.MjData(m)
    v = []
    for pt, dq in zip(path.curve(s), path.curve(s, 1)):
        fk.qpos[ARM] = pt
        mj.mj_kinematics(m, fk)
        mj.mj_comPos(m, fk)
        mj.mj_jacBody(m, fk, jac, None, w)
        v.append(np.linalg.norm(jac[:, ARM] @ dq) * 1000)
    speed = CubicSpline(s, v)
    arc = speed.antiderivative()
    length = arc(path.via)
    window = [brentq(lambda x: arc(x) - fraction * length, 0, path.via, xtol=1e-14) for fraction in (0.2, 0.8)]
    np.testing.assert_allclose(speed(s[::8]), path.ref["speed"] * 1000, atol=1e-9, rtol=0)
    np.savez(path.path, s=s, speed=v, window=window, length=length, hand_caps=hand)
    return dict(
        path_id=path.name,
        start_s=window[0],
        end_s=window[1],
        via=path.via,
        pre_mm=length,
        window_mm=0.6 * length,
        fraction=0.6,
        exception_mm=0,
        exception_s=0,
        seed=r["seed"],
        input_hash=r["trajectory"],
        geometry_hash=digest(path.path),
        mass_g=100,
        fingerprint=r["fingerprint"],
        min_hand_cap=hand.min(),
    )


if __name__ == "__main__":
    rows = inputs()
    for k, h in read(RUN / "run_manifest.yaml")["source_hashes"].items():
        checked(Path(k), h)
    with ProcessPoolExecutor(7) as pool:
        data = list(pool.map(freeze, rows))
    assert len(data) == 50
    table(ROOT / "windows.csv", data)
    save(ROOT / "population.json", rows)
    print("All 50 windows frozen", flush=True)
