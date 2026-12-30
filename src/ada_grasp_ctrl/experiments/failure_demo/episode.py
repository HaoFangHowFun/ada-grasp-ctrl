"""Run one isolated, measured-state MuJoCo experiment from a reviewed simplified plan."""

from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import shutil
from typing import Callable

import torch  # noqa: F401  # Load before Pinocchio.
import mujoco
import numpy as np
import yaml

from ada_grasp_ctrl.experiments.simulated_object_cloud import ObjectScene, body_pose
from ada_grasp_ctrl.grasp_selection.adapters.dexlearn import file_hash
from ada_grasp_ctrl.pipeline.dual_runner import configuration
from ada_grasp_ctrl.pipeline.simulation_executor import SimulationExecutor
from ada_grasp_ctrl.placement.session import write_json

SIDES = ("left", "right")


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def motion_schedule(schedule: dict, speed: float) -> dict:
    """Scale moving Reorient segments on a private execution clock."""
    result = deepcopy(schedule)
    shift = 0.0
    for stage in result["stages"]:
        stage["stage_start_time"] -= shift
        if stage["phase"] == "reorient":
            previous = {side: arm["start_positions_rad"] for side, arm in stage["arms"].items()}
            durations = []
            for duration, point in zip(stage["segment_durations_s"], stage["waypoints_rad"], strict=True):
                moving = any(not np.array_equal(point[s], previous[s]) for s in previous)
                durations.append(duration / speed if moving else duration)
                previous = point
            shift = stage["duration_s"] - sum(durations)
            stage["segment_durations_s"] = durations
            stage["duration_s"] -= shift
            stage["required_durations_s"] = {s: t - shift for s, t in stage["required_durations_s"].items()}
        stage["stage_end_time"] -= shift
        stage["settled_time"] -= shift
    result["end_time"] -= shift
    return result


def angle(matrix: np.ndarray) -> np.ndarray:
    return np.rad2deg(np.arccos(np.clip((np.trace(matrix[..., :3, :3], axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def execute(
    episode: Path, output: Path, speed: float = 1, mass: float = 1, on_sample: Callable | None = None, cancel=None
) -> dict:
    """Load a fresh model, restore the settled snapshot, then step the original executor."""
    if not 1 <= speed <= 5 or not 1 <= mass <= 10 or (mass != 1 and speed != 1):
        raise ValueError("Expected one experimental parameter in its supported range")
    if (episode / "case.json").exists():
        case = read(episode / "case.json")
    else:
        source = episode.resolve().parents[1]
        case = dict(
            source=str(source),
            original_target=str(episode.resolve()),
            effective_config=str(source.parent / "effective_config.yaml"),
        )
    plan = read(episode / "simulation_plan.json")
    if plan.get("pipeline_mode") != "simplified":
        raise ValueError("Expected a reviewed simplified plan")
    source = Path(case["source"])
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    scene = ObjectScene(yaml.safe_load((source / "scene_config.yaml").read_text()), output)
    sim = scene.sim
    model, data = sim.model, sim.data
    obj = model.body("object")
    original_mass = float(obj.mass[0])
    if mass != 1:
        obj.mass[:] *= mass
        obj.inertia[:] *= mass
        mujoco.mj_setConst(model, data)
        scene.metadata["compiled_object_mass_kg"] = float(obj.mass[0])
        scene.metadata["compiled_object_inertia_kg_m2"] = obj.inertia.tolist()
        if scene.gravity_mode == "object_only":
            scene.metadata["gravity_environment"]["object_force_world_n"] = [0, 0, -10 * float(obj.mass[0])]
    with np.load(source / "settled_state.npz") as state:
        for name in ("qpos", "qvel", "ctrl", "xfrc_applied", "qfrc_applied"):
            if name in state:
                getattr(data, name)[:] = state[name]
        data.time = float(state["time"])
    mujoco.mj_forward(model, data)
    start = body_pose(sim)
    target = np.asarray(plan["target"]["Delta_T"]) @ start
    raw = yaml.safe_load(Path(case["effective_config"]).read_text())
    config = configuration(case["effective_config"]) if "base_config" in raw else raw
    config["simplified"] = True
    executor = SimulationExecutor(scene, plan, config, output, mpc_settings={"enabled": False})
    if cancel is not None:
        executor.cancel = cancel
    case.update(
        reviewed_episode=str(episode.resolve()),
        plan_sha256=file_hash(episode / "simulation_plan.json"),
        object_name=scene.config["object"]["name"],
        reorient_speed=speed,
        mass_multiplier=mass,
        original_mass_kg=original_mass,
        mass_kg=float(obj.mass[0]),
        inertia_kg_m2=obj.inertia.tolist(),
        weight_n=float(obj.mass[0])
        * (10 if scene.gravity_mode == "object_only" else np.linalg.norm(model.opt.gravity)),
        gravity_mode=scene.gravity_mode,
        mujoco_version=mujoco.__version__,
        target_pose=target.tolist(),
        scene=scene.metadata,
    )
    case.update(
        candidate_id=plan["candidate_id"],
        seed_index=plan.get("seed_index"),
        simulation_only=True,
        effective_config_sha256=file_hash(Path(case["effective_config"])),
        scene_config_sha256=file_hash(source / "scene_config.yaml"),
        settled_state_sha256=file_hash(source / "settled_state.npz"),
        original_inertia_kg_m2=(obj.inertia / mass).tolist(),
    )
    write_json(output / "case.json", case)
    shutil.copyfile(episode / "simulation_plan.json", output / "simulation_plan.json")
    clock = motion_schedule(plan["schedule"], speed) if speed != 1 else plan["schedule"]
    write_json(output / "execution_schedule.json", clock)
    frames = defaultdict(list)
    kinematics = mujoco.MjData(model)
    contacts = []
    normal = np.asarray(plan["target"]["table_plane_world"][:3])

    def capture(phase: str) -> None:
        if frames["time"] and data.time == frames["time"][-1]:
            return
        kinematics.qpos[:] = data.qpos
        mujoco.mj_kinematics(model, kinematics)
        for name in ("qpos", "qvel", "ctrl"):
            frames[name].append(getattr(data, name).copy())
        frames["time"].append(data.time)
        frames["phase"].append(phase)
        frames["q56"].append(sim.configuration().copy())
        frames["target_q56"].append(sim.targets.copy())
        for name in ("object", "left_hand_flange", "right_hand_flange"):
            body = kinematics.body(name)
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = body.xmat.reshape(3, 3), body.xpos
            frames[name].append(pose)
        snap = executor.force_source.sample()
        frames["forces_n"].append([snap.totals[s] if not snap.errors else np.nan for s in (*SIDES, "object_table")])
        frames["table_support_n"].append(
            sum(np.dot(c.force, normal) for c in snap.contacts if c.category == "object_table")
            if not snap.errors
            else np.nan
        )
        contacts.append(
            json.dumps(dict(timestamp=snap.timestamp, errors=snap.errors, contacts=[vars(c) for c in snap.contacts]))
        )
        if on_sample:
            on_sample(data.time, phase, data.qpos.copy(), snap)

    initialize = sim.initialize_robot

    def initialize_experiment(q: object) -> None:
        initialize(q)
        # run() verified the original plan immediately before this pregrasp callback.
        executor.plan["schedule"] = deepcopy(clock)
        capture("pregrasp")

    sim.initialize_robot = initialize_experiment
    step = sim.step
    next_frame = data.time + 1 / 60
    last_phase = "pregrasp"

    def record_step() -> None:
        nonlocal next_frame, last_phase
        phase = executor.result["phase_events"][-1]["phase"]
        if "post_release_observation" in executor.result and isinstance(
            executor.result["post_release_observation"], dict
        ):
            phase = "post_release_observation"
        if phase != last_phase:
            capture(last_phase)
            last_phase = phase
        step()
        if data.time >= next_frame - 1e-10:
            capture(phase)
            next_frame += 1 / 60

    sim.step = record_step
    result = executor.run(realtime=on_sample is not None, continue_hold=False)
    capture(last_phase)
    case.update(status=result["status"], error=result.get("error"))
    write_json(output / "case.json", case)
    a = {k: np.asarray(v) for k, v in frames.items()}
    a["contacts_json"] = np.asarray(contacts)
    a["object_velocity"] = a["qvel"][:, int(model.joint("object_free").dofadr[0]) :][:, :6]
    a["robot_velocity"] = a["qvel"][:, sim.qvel]
    squeeze = np.flatnonzero(a["phase"] == "squeeze")
    diagnostics = dict(
        status=result["status"],
        termination=result.get("error"),
        final_phase=last_phase,
        final_position_error_mm=float(np.linalg.norm(a["object"][-1, :3, 3] - target[:3, 3]) * 1000),
        final_orientation_error_deg=float(angle(np.linalg.solve(target, a["object"][-1]))),
    )
    if len(squeeze):
        ref = squeeze[-1]
        diagnostics["squeeze_reference_time_s"] = float(a["time"][ref])
        for side in SIDES:
            rel = np.linalg.inv(a[side + "_hand_flange"]) @ a["object"]
            delta = np.linalg.inv(rel[ref]) @ rel
            a[side + "_translation_mm"] = np.linalg.norm(delta[:, :3, 3], axis=1) * 1000
            a[side + "_rotation_deg"] = angle(delta)
        lift = a["phase"] == "lift"
        if lift.any():
            diagnostics["lift_phase_peak_mm"] = float((a["object"][lift, 2, 3].max() - a["object"][ref, 2, 3]) * 1000)
    np.savez_compressed(output / "trajectory.npz", **a)
    write_json(output / "diagnostics.json", diagnostics)
    from .diagnostics import analyze

    return analyze(output)
