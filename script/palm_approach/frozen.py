"""Load paired local Palm187 trials, with fresh MuJoCo data per mass."""

import csv
import json
import hashlib
import os
from pathlib import Path
from functools import lru_cache
import numpy as np
import mujoco as mj
from ada_grasp_ctrl.robot_environment import DualArmSimulation, DualArmModel
from ada_grasp_ctrl.experiments.simulated_object_cloud import ObjectScene
from ada_grasp_ctrl.pipeline.simulation_plan import reference
from ada_grasp_ctrl.motion_planning.placement_collision import PlanningScene

OUT = Path(os.environ["O"]).resolve()
AUDIT = Path(os.environ["A"]).resolve()
ROWS = list(csv.DictReader((AUDIT / "pairing_200.csv").open()))
BY_ID = {r["candidate"] + "_" + r["mass_g"]: r for r in ROWS}
NAMES = sorted({r["candidate"] for r in ROWS})
MASSES = (100, 400, 600, 800)
assert len(BY_ID) == 200 and len(NAMES) == 50 and all(r["status"] == "ok" for r in ROWS)


def checked(path, expected):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
        raise ValueError(f"Input digest mismatch {path}")
    return Path(path)


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False, allow_nan=False, default=lambda x: x.tolist()))
    tmp.replace(path)


@lru_cache(None)
def robot_for(directory):
    return DualArmModel.load(Path(directory))


class FrozenScene:
    gravity_mode = "object_only"
    apply_forces = ObjectScene.apply_forces

    def __init__(self, r):
        folder = Path(r["path"])
        done = read(checked(folder / "done.json", r["done_sha256"]))
        j = read(checked(folder / "case.json", done["sha256"]["case.json"]))
        self.job = j
        assert (
            j["fingerprint"] == r["fingerprint"]
            and j["closing"]["speed"] == 3
            and j["settings"]["lift_posture_group"] == "E"
        )
        assert j["exp"]["physical_mu"] == j["exp"]["mpc_mu"] == 0.6 and j["exp"]["ratio"] == 1
        self.plan = p = read(checked(r["plan_path"], j["plan"]))
        for st in p["schedule"]["stages"][:3]:
            np.testing.assert_array_equal(reference(p, st, st["duration_s"]), json.loads(r[st["phase"] + "_q56_rad"]))
        self.cfg = cfg = j["config"]
        assert cfg["environment"] == "simulation" and not cfg["controller"]["hardware_enable"]
        checked(Path(cfg["robot_snapshot"]) / "model.urdf", r["robot"])
        checked(cfg["table_plane"], j["table"])
        self.robot = robot_for(cfg["robot_snapshot"])
        self.config = read(checked(Path(r["reset_path"]).parents[2] / j["asset_file"], j["asset"]))["config"]
        model = mj.MjModel.from_binary_path(str(checked(r["model_path"], j["model"])))
        assert model.opt.timestep == 0.004 and model.nq == 63 and model.npair == 0
        palm = np.flatnonzero((model.geom_bodyid == model.body("right_hand_C_MC").id) & (model.geom_contype != 0))
        assert [model.mesh(model.geom_dataid[g]).name for g in palm] == [f"palm_b_{i:02d}" for i in range(187)]
        active = (model.geom_contype | model.geom_conaffinity) != 0
        model.geom_friction[active, :2] = [0.6, 0.02]
        obj = model.body("object")
        obj.mass[0] = j["mass_g"] / 1000
        obj.inertia[:] = json.loads(r["inertia"])
        mj.mj_setConst(model, mj.MjData(model))
        self.sim = sim = DualArmSimulation.from_compiled(self.robot, model)
        assert np.array_equal(sim.qpos, np.arange(56)) and np.array_equal(sim.qvel, np.arange(56))
        with np.load(checked(r["reset_path"], j["reset"])) as z:
            sim.reset(z["targets"])
            mj.mj_setState(model, sim.data, z["integration"], mj.mjtState.mjSTATE_INTEGRATION)
            np.testing.assert_array_equal(sim.data.qpos, z["qpos"])
            np.testing.assert_array_equal(sim.data.ctrl[sim.actuators], sim.targets)
        self.apply_forces()
        mj.mj_forward(model, sim.data)
        self.metadata = dict(
            gravity_environment={"mode": "object_only"}, contact_profile={"friction": [0.6, 0.02, 0.0001]}
        )
        self.start = sim.configuration()
        self.goal = np.asarray(p["initial_q56"])
        np.testing.assert_array_equal(self.goal, json.loads(r["pregrasp_q56_rad"]))
        np.testing.assert_allclose(self.start, p["selector_initial_q56"], atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            np.degrees(self.start[np.r_[0:6, 28:34]]),
            [0, 30, -30, 0, 60, 0, -90, -30, 210, 0, -60, 0],
            rtol=0,
            atol=1e-6,
        )
        np.testing.assert_allclose(sim.targets[np.r_[6:28, 34:56]], 0, atol=1.01e-4, rtol=0)
        np.testing.assert_allclose(self.start[:28], self.goal[:28], atol=1e-10, rtol=0)
        self.pose = sim.data.qpos[56:].copy()
        np.testing.assert_array_equal(self.pose, json.loads(r["pose"]))
        self.checker = PlanningScene(sim, "right", simulation_planning=True)
        self.checker.pregrasp_approach = True
        self.checker.configure(self.start, "approach", self.checker.pose)
        self.checker.snapshot()

    def check_support(self):
        for q in (self.start, self.goal):
            bad = self.checker.query(q).forbidden
            if bad:
                raise ValueError(f"Full scene rejected {bad}")


if __name__ == "__main__":
    for i, r in enumerate(ROWS):
        scene = FrozenScene(r)
        scene.check_support()
        if i % 10 == 9:
            print(i + 1, r["id"], flush=True)
