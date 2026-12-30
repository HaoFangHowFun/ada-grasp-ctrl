"""Pair the four original A1 mass conditions with the validated mocap models."""

import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from ada_grasp_ctrl.pipeline.simulation_executor import SimulationExecutor
from ada_grasp_ctrl.motion_planning.placement_collision import PlanningScene
from ada_grasp_ctrl.robot_environment import DualArmSimulation
from .frozen import BY_ID, OUT, FrozenScene, checked, read, save
from .ideal_inputs import inputs
from .weld_scene import RUN, SOLREF, SOLIMP

DEST = Path(os.environ["FULL187"]).resolve()


def population() -> list[dict]:
    """Require the reviewed path and two historical outcomes for every fingerprint."""
    refs = {r["candidate"]: r for r in inputs()}
    hashes = {Path(p): h for h, p in (x.split(None, 1) for x in (OUT / "manifest.sha256").read_text().splitlines())}
    with checked(OUT / "paired_200.csv", hashes[OUT / "paired_200.csv"]).open() as f:
        previous = {r["fingerprint"]: r for r in csv.DictReader(f)}
    with (OUT / "validation_200.csv").open() as f:
        rows = list(csv.DictReader(f))
    for f, h in read(RUN / "run_manifest.yaml")["source_hashes"].items():
        checked(Path(f), h)
    assert len(previous) == len(rows) == len(set(v["fingerprint"] for v in rows)) == 200
    for v in rows:
        key = v["candidate"] + "_" + v["mass_g"]
        r = BY_ID[key]
        ref = refs[v["candidate"]]
        for k in ("candidate", "key", "model", "reset", "plan", "fingerprint", "mass_g"):
            assert v[k] == r[k], (key, k)
        for k in ("file", "trajectory", "key", "signature", "frames", "via_s", "duration_s", "plan", "model"):
            assert v[k] == ref[k], (key, k)
        assert v["status"] == "pass" and v["replanned"] == "0"
        old = previous[v["fingerprint"]]
        trial = OUT / "trials" / key
        pd = read(checked(trial / "done.json", hashes[trial / "done.json"]))
        assert pd["trajectory"] == v["trajectory"] and pd["row"]["fingerprint"] == v["fingerprint"]
        assert int(old["task"]) == pd["row"]["task"] and old["baseline"] == r["v5_clean"]
        base = Path(r["path"])
        done = read(checked(base / "done.json", r["done_sha256"]))
        result = read(checked(base / "trial.json", done["sha256"]["trial.json"]))
        assert result["v5_clean"] == int(old["baseline"]) and result["fingerprint"] == v["fingerprint"]
        v.update(
            seed=ref["seed"],
            baseline=int(old["baseline"]),
            pd=int(old["task"]),
            pd_reason=old["reason"],
            prior_reason=result["reason"],
        )
    assert sum(v["baseline"] for v in rows) == 167 and sum(v["pd"] for v in rows) == 137
    return rows


def build(r: dict, root: Path) -> SimulationExecutor:
    """Restore the paired integration state in a fresh model before enabling the weld."""
    scene = FrozenScene(BY_ID[r["candidate"] + "_" + r["mass_g"]])
    row = read(RUN / "models.json")[r["key"]]
    assert row["original"] == r["model"]
    m = mj.MjModel.from_binary_path(str(checked(RUN / "models" / (r["key"] + ".mjb"), row["model"])))
    old = scene.sim
    obj = m.body("object")
    obj.mass[:] = old.model.body("object").mass
    obj.inertia[:] = old.model.body("object").inertia
    mj.mj_setConst(m, mj.MjData(m))
    assert obj.mass[0] == int(r["mass_g"]) / 1000 and str(m.opt) == str(old.model.opt)
    np.testing.assert_array_equal(m.eq_solref[0], SOLREF)
    np.testing.assert_array_equal(m.eq_solimp[0], SOLIMP)
    for k in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_invweight0"):
        np.testing.assert_array_equal(getattr(m, k)[:-1], getattr(old.model, k))
    for k in ("actuator_gainprm", "actuator_biasprm", "geom_friction", "dof_damping", "dof_armature", "dof_invweight0"):
        np.testing.assert_array_equal(getattr(m, k), getattr(old.model, k))
    scene.sim = sim = DualArmSimulation.from_compiled(scene.robot, m)
    sim.set_target(old.targets[:28], side="left")
    sim.set_target(old.targets[28:], side="right")
    flags = mj.mjtState
    mask = int(flags.mjSTATE_INTEGRATION)
    for bit in (flags.mjSTATE_MOCAP_POS, flags.mjSTATE_MOCAP_QUAT, flags.mjSTATE_EQ_ACTIVE, flags.mjSTATE_XFRC_APPLIED):
        mask &= ~int(bit)
    state = np.empty(mj.mj_stateSize(old.model, mask))
    mj.mj_getState(old.model, old.data, state, mask)
    mj.mj_setState(m, sim.data, state, mask)
    sim.data.xfrc_applied[:-1] = old.data.xfrc_applied
    scene.apply_forces()
    mj.mj_forward(m, sim.data)
    scene.checker = PlanningScene(sim, "right", simulation_planning=True)
    scene.checker.pregrasp_approach = True
    scene.checker.configure(scene.start, "approach", scene.checker.pose)
    scene.checker.snapshot()
    with np.load(checked(OUT / "plans" / r["candidate"] / r["file"], r["trajectory"])) as f:
        ref = dict(f)
    assert ref["a1"] and "duration_ticks" not in ref
    e = SimulationExecutor(
        scene, scene.plan, scene.cfg, root, mpc_settings=scene.job["settings"], approach=ref, weld_approach=True
    )
    current = np.empty_like(state)
    mj.mj_getState(m, sim.data, current, mask)
    np.testing.assert_array_equal(current, state)
    np.testing.assert_array_equal(sim.data.xfrc_applied[:-1], old.data.xfrc_applied)
    np.testing.assert_array_equal(sim.data.xpos[:-1], old.data.xpos)
    np.testing.assert_array_equal(sim.data.contact.geom, old.data.contact.geom)
    np.testing.assert_array_equal(sim.data.contact.dist, old.data.contact.dist)
    assert e.trial.mass == obj.mass[0] and not sim.data.eq_active[0] and not e.mpc_running
    assert e.mpc_settings["mode"] == "load_adaptive" and e.mpc_settings["physical_friction"] == 0.6
    assert e.mpc_settings["closing_speed"] == 3 and e.mpc_settings["squeeze_reference_ratio"] == 1
    assert e.mpc_settings["lift_posture_group"] == "E" and e.mpc_settings["target_normal_force"] == 5
    return e


def probe(v: dict) -> str:
    """Certify all reference samples in this mass-specific scene without stepping."""
    with TemporaryDirectory(dir=DEST) as folder:
        build(v, Path(folder))
    return v["fingerprint"]


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    rows = population()
    with ProcessPoolExecutor(7) as pool:
        for i, (row, fp) in enumerate(zip(rows, pool.map(probe, rows)), 1):
            assert fp == row["fingerprint"]
            if i % 10 == 0:
                print("Verified", i, flush=True)
    save(DEST / "verified.json", rows)
