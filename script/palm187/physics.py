"""Frozen scene checks, squeeze-only replanning and simulation overrides."""

from pathlib import Path
from copy import deepcopy
import tempfile
import numpy as np
from base import R, scene_for, check_scene, restore, read, mj, v, vertical_path, VERTICAL_CLOCK
from ada_grasp_ctrl.robot_environment.kinematics import residual
from ada_grasp_ctrl.grasp_selection.multi_arm import hand_names
from ada_grasp_ctrl.dual_mpc.config import load_config
from omegaconf import OmegaConf
from provenance import check


def environment(scene: object, mu: float) -> None:
    """Change sliding friction only. Feedback has its own per-contact override."""
    m = scene.sim.model
    collision = (m.geom_contype | m.geom_conaffinity) != 0
    assert m.npair == 0 and m.opt.timestep == 0.004
    m.geom_friction[collision, 0] = mu
    assert np.all(m.geom_friction[collision, 0] == mu)


def stability(scene: object, reset: Path, mu: float, out: Path) -> dict:
    """Measure 10 s of free decay from the approved reset, without resettling trial starts."""
    environment(scene, mu)
    sim = scene.sim
    sim.reset(scene.initial_q)
    restore(sim, np.load(reset)["integration"])
    m, d = sim.model, sim.data
    j = d.joint("object_free")
    trace = []
    for _ in range(2501):
        mj.mj_step1(m, d)
        assert np.all(d.contact.friction[:, :2] == mu)
        n = np.sum((m.geom_bodyid[d.contact.geom] == m.body("object").id).any(axis=1))
        trace.append([d.time, *j.qpos, *j.qvel, n])
        mj.mj_step2(m, d)
    x = np.array(trace)
    np.save(out, x)
    assert np.isfinite(x).all() and not d.warning.number.any()

    def rms(a: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.sum(a * a, axis=1))))

    lin = 1000 * rms(x[-250:, 8:11])
    ang = np.degrees(rms(x[-250:, 11:14]))
    return dict(
        mu=mu,
        rms_mm_s=lin,
        rms_deg_s=ang,
        min_contacts=int(min(x[-250:, 14])),
        drift_mm=np.linalg.norm(x[-1, 1:4] - x[0, 1:4]) * 1000,
        supported=bool(lin <= 1 and ang <= 0.5 and min(x[-250:, 14]) > 0),
    )


def plan_for(robot: object, p: dict, targets: dict, ratio: float) -> tuple[dict, dict]:
    """Keep frozen pregrasp/grasp, seed squeeze IK from grasp and rebuild only its suffix."""
    stages = p["schedule"]["stages"]
    if ratio != 2:
        for t in targets.values():
            t["T_world_hand"] = (np.array(p["source_to_100g"]) @ t["T_world_hand"]).tolist()
        assert targets["grasp"] == p["targets_world"]["grasp"] and targets["pregrasp"] == p["targets_world"]["pregrasp"]
        np.testing.assert_array_equal(
            np.array(targets["squeeze"]["T_world_hand"])[:3, :3],
            np.array(p["targets_world"]["squeeze"]["T_world_hand"])[:3, :3],
        )
        grasp = np.array(stages[2]["fixed_q56"])
        q = grasp.copy()
        q[34:] = [targets["squeeze"]["joint_positions_rad"][k] for k in hand_names("right")]
        q, info = robot.solve_arm_ik(q, "right", targets["squeeze"]["T_world_hand"])
        if not info["accepted"]:
            raise ValueError((p["fixture"], info))
        q = robot.configuration(q)
        carry = vertical_path(robot, "right", q, False, lambda: False, lift_only=True)
        for i, (phase, path) in enumerate([("squeeze", [grasp, q]), *carry.items()], 2):
            stages[i] = v.planned_stage(
                "right",
                phase,
                path,
                stages[i - 1]["settled_time"],
                fixed_duration=VERTICAL_CLOCK.get(phase),
                continuous_motion=phase in carry,
            )
        p["targets_world"] = targets
    v.verify_plan(p)
    assert stages[3]["segment_durations_s"] == [0.1] * 50 and stages[4]["duration_s"] == 2
    q = np.array(stages[3]["fixed_q56"])
    start = robot.fk(q, "right")
    errors = residual(start, np.array(p["targets_world"]["squeeze"]["T_world_hand"]))
    for i, w in enumerate(stages[3]["waypoints_rad"], 1):
        q[28:] = w["right"]
        robot.configuration(q)
        goal = start.copy()
        goal[2, 3] += 0.002 * i
        current = residual(robot.fk(q, "right"), goal)
        for k, value in current.items():
            errors["lift_max_" + k] = max(value, errors.get("lift_max_" + k, 0))
    return p, errors


def prepare_object(job: tuple) -> list:
    obj, ratios, mus, masses, dest = job
    key = obj["key"]
    candidates = obj["candidates"]
    first = read(R / candidates[0]["plan"])
    src = Path(first["source"])
    raw = src / "inference_native/original_auto.npz"
    check(raw, first["references"][str(raw)])
    rows = []
    for g in masses:
        with tempfile.TemporaryDirectory() as tmp:
            scene = scene_for(key, g, Path(tmp))
            check_scene(scene, read(R / obj["asset_file"]))
            if g == masses[0]:
                for ratio in ratios:
                    predictions = {n: t for n, t, _ in v.candidates(src, ratio=ratio)}
                    for c in candidates:
                        path = R / c["plan"]
                        check(path, c["sha256"])
                        p = read(path)
                        assert p["candidate_id"] == c["candidate"] and p["fixture"] == c["fixture"]
                        p, err = plan_for(scene.robot, p, predictions[c["candidate"]], ratio)
                        if ratio != 2:
                            v.freeze(dest / f"{c['fixture']}_{ratio}.json", p)
                        rows.append(dict(key=key, fixture=c["fixture"], ratio=ratio, **err))
            for mu in mus:
                metrics = stability(scene, R / obj["states"][str(g)]["path"], mu, dest / f"{key}_{g}_{mu}.npy")
                rows.append(dict(key=key, mass_g=g, **metrics))
    print("checked", key, flush=True)
    return rows


def resolve(runtime: dict, exp: dict, g: int) -> tuple:
    method = exp["controller"]
    cfg = deepcopy(runtime[method]["config"])
    cfg["mass_kg"] = g / 1000
    assert cfg["environment"] == "simulation" and not cfg["controller"]["hardware_enable"]
    settings = deepcopy(runtime[method]["settings"])
    if method == "position":
        assert not settings["enabled"]
        return cfg, settings, None
    cfg["mpc"].update(exp.get("overrides", {}))
    from ada_grasp_ctrl.pipeline.mpc_episode import settings as policy

    settings = policy(
        dict(cfg, simplified=True), plan=dict(workflow="me231a_grasp", environment="simulation", active_arms=["right"])
    )
    cone = "task.control.friction_cone_mu="
    settings["overrides"] = [cone + str(exp["mpc_mu"]) if s.startswith(cone) else s for s in settings["overrides"]]
    control = OmegaConf.to_container(load_config(settings["overrides"]).task.control, resolve=True)
    assert control["friction_cone_mu"] == exp["mpc_mu"]
    if "torsion" in exp:
        cfg["uniform_scene_mu"] = exp["physical_mu"]
        settings["squeeze_reference_ratio"] = exp["ratio"]
    if exp.get("unified_mu"):
        settings["unified_mu"] = True
    if method == "load_adaptive":
        assert settings["lift_posture_group"] == "E"
    return cfg, settings, control


def executor(scene: object, plan: dict, job: dict, out: Path) -> object:
    """Resolve only the simulation instance. Position never constructs a controller."""
    from ada_grasp_ctrl.pipeline.mpc_episode import validate_execution

    exp = job["exp"]
    environment(scene, exp["physical_mu"])
    if "torsion" in exp:
        m = scene.sim.model
        collision = (m.geom_contype | m.geom_conaffinity) != 0
        m.geom_friction[collision, 1] = exp["torsion"]
        assert (m.geom_friction[collision, 2] == 0.0001).all()
    e = v.SimulationExecutor(scene, deepcopy(plan), deepcopy(job["config"]), out)
    e.trial.hand_sliding_mu = exp["physical_mu"]
    assert e.dt == 0.004 and e.substeps == 5 and e.trial.method == exp["controller"]
    if job["control"] is not None:
        e.mpc_settings = deepcopy(job["settings"])
        assert validate_execution(e.plan, e.mpc_settings) == e.mpc_info
    else:
        assert not e.mpc_info["active"]
    return e
