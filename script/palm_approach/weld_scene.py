"""Rebuild the original Palm187 model with one passive mocap target and one equality."""

import os
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import mujoco as mj
from ada_grasp_ctrl.experiments import simulated_object_cloud as cloud
from ada_grasp_ctrl.robot_environment import DualArmSimulation
from ada_grasp_ctrl.motion_planning.placement_collision import PlanningScene
from ada_grasp_ctrl.motion_planning.palm_approach import ARM
from .frozen import BY_ID, FrozenScene, read, save, checked
from .batch import digest
from .ideal_inputs import inputs

RUN = Path(os.environ["WELD187"]).resolve()
BENCH = Path(os.environ["B"]) / "output/benchmark600_187/validated"
SOLREF = [-60000.0, -250.0]
SOLIMP = [0.9999, 0.9999, 0.001, 0.5, 2.0]
WRIST = "right_hand_flange"
TARGET = "approach_mocap"
WELD = "approach_weld"


def add_weld(spec: mj.MjSpec) -> None:
    """Append an identity weld to the exact flange body in the diagnostic scene."""
    spec.worldbody.add_body(name=TARGET, mocap=True)
    spec.add_equality(
        name=WELD,
        type=mj.mjtEq.mjEQ_WELD,
        objtype=mj.mjtObj.mjOBJ_BODY,
        name1=TARGET,
        name2=WRIST,
        active=False,
        data=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        solref=SOLREF,
        solimp=SOLIMP,
    )


def compile_scene(r: dict) -> dict:
    """Reproduce even the table-only tessellations of the archived model."""
    sys.path.insert(0, str(BENCH / "tools"))
    import tiles

    scene = FrozenScene(BY_ID[r["candidate"] + "_100"])
    cfg = deepcopy(scene.config)
    cfg["scene"]["right_palm_hulls"] = str(BENCH / "models/palm187.npz")
    mode = cfg["object"]["physics"].get("table_support", "")

    def compile_augmented(robot: object, *, scene_spec: mj.MjSpec, **kw) -> DualArmSimulation:
        add_weld(scene_spec)
        return DualArmSimulation(robot, scene_spec=scene_spec, **kw)

    with TemporaryDirectory(dir=RUN) as tmp, patch.object(cloud, "DualArmSimulation", compile_augmented):
        s = tiles.build(cfg, Path(tmp), mode) if mode.startswith("G") else cloud.ObjectScene(cfg, Path(tmp))
    old = scene.sim.model
    m = s.sim.model
    active = (m.geom_contype | m.geom_conaffinity) != 0
    m.geom_friction[active, :2] = [0.6, 0.02]
    for field in ("mass", "inertia"):
        getattr(m.body("object"), field)[:] = getattr(old.body("object"), field)
    mj.mj_setConst(m, mj.MjData(m))
    assert m.nbody == old.nbody + 1 and m.nmocap == m.neq == 1 and m.body(TARGET).id == old.nbody
    assert m.eq_obj2id[0] == m.body(WRIST).id and m.eq_obj1id[0] == m.body(TARGET).id
    np.testing.assert_array_equal(m.eq_data[0], [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1])
    assert str(old.opt) == str(m.opt)
    fields = []
    for key in dir(old):
        if key == "mesh_pathadr":  # Paths into temporary mesh directories differ. Geometry is checked below.
            continue
        if not key.startswith(
            ("body_", "dof_", "jnt_", "geom_", "mesh_", "actuator_", "exclude_", "qpos0", "qpos_spring")
        ):
            continue
        a = getattr(old, key)
        if isinstance(a, np.ndarray):
            b = getattr(m, key)
            if key.startswith("body_"):
                b = b[: old.nbody]
            if not np.array_equal(a, b):
                print(
                    "difference",
                    r["key"],
                    key,
                    a.shape,
                    b.shape,
                    abs(a - b).max() if a.shape == b.shape else "",
                    flush=True,
                )
            np.testing.assert_array_equal(a, b, err_msg=key)
            fields.append(key)
    file = RUN / "models" / (r["key"] + ".mjb")
    mj.mj_saveModel(m, str(file))
    print(r["key"], m.ngeom, "matched", len(fields), flush=True)
    return dict(key=r["key"], original=r["model"], model=digest(file), checked_fields=fields)


def augmented(r: dict) -> FrozenScene:
    """Restore the reviewed integration state before execution, preserving new fields."""
    scene = FrozenScene(BY_ID[r["candidate"] + "_100"])
    row = read(RUN / "models.json")[r["key"]]
    assert row["original"] == r["model"]
    m = mj.MjModel.from_binary_path(str(checked(RUN / "models" / (r["key"] + ".mjb"), row["model"])))
    old = scene.sim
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
    for field in ("qpos", "qvel", "ctrl", "time", "qacc_warmstart", "qfrc_applied"):
        np.testing.assert_array_equal(getattr(sim.data, field), getattr(old.data, field))
    np.testing.assert_array_equal(sim.data.xfrc_applied[:-1], old.data.xfrc_applied)
    np.testing.assert_array_equal(sim.data.xpos[:-1], old.data.xpos)
    np.testing.assert_array_equal(sim.data.contact.geom, old.data.contact.geom)
    np.testing.assert_array_equal(sim.data.contact.dist, old.data.contact.dist)
    assert not sim.data.eq_active[0] and np.array_equal(sim.actuators[ARM], old.actuators[ARM])
    scene.checker = PlanningScene(sim, "right", simulation_planning=True)
    scene.checker.pregrasp_approach = True
    scene.checker.configure(scene.start, "approach", scene.checker.pose)
    scene.checker.snapshot()
    return scene


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    selected = {r["key"]: r for r in inputs()}
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(compile_scene, selected.values()))
    save(RUN / "models.json", {x["key"]: x for x in rows})
