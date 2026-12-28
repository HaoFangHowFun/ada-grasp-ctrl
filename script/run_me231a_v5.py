"""ME231A v5. Frozen HUGS geometry, fresh simulation per load and method, no placement."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Iterator
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch  # noqa: F401
import mujoco
import numpy as np
import yaml

from ada_grasp_ctrl.experiments.simulated_object_cloud import ObjectScene
from ada_grasp_ctrl.grasp_selection.adapters.dexlearn import file_hash, read_json
from ada_grasp_ctrl.grasp_selection.types import jsonable
from ada_grasp_ctrl.pipeline.mpc_episode import DEFAULT_LIFT_POSTURE_GROUP
from ada_grasp_ctrl.pipeline.placement_schedule import planned_stage
from ada_grasp_ctrl.pipeline.simulation_executor import SimulationExecutor
from ada_grasp_ctrl.pipeline.simulation_plan import verify_plan
from ada_grasp_ctrl.placement.session import write_json

ORIGINAL = Path("output/me231a_1213")
MUG = ORIGINAL / "u1/source"
CONFIG = ORIGINAL / "u1/effective_config.yaml"
CONTROL = ORIGINAL / "frozen/simulation_plan.json"
METHODS = ("position", "coorgrasp", "load_adaptive")
PHASES = ["pregrasp", "grasp", "squeeze", "lift", "hold"]


def freeze(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    value = jsonable(value)
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Frozen input changed: {path}")
    else:
        write_json(path, value)
    return file_hash(path)


def make_plan(shape, source, candidate, initial, pre, stages, plane, refs):
    start = planned_stage(["right"], "pregrasp", [np.array(pre)] * 2, 0.0, fixed_duration=0.4)
    clock = 0.0
    for stage in [start, *stages]:
        for key in ("stage_start_time", "stage_end_time", "settled_time"):
            stage[key] += (
                clock - stage["stage_start_time"] if key == "stage_start_time" else (0.4 if stage is not start else 0)
            )
        clock = stage["settled_time"]
    plan = dict(
        schema_version=1,
        kind="ada_simulation_reference",
        environment="simulation",
        workflow="me231a_grasp",
        pipeline_mode="simplified",
        me231a=True,
        active_arms=["right"],
        reference_hz=50,
        stage_completion="timed",
        schedule=dict(active_arms=["right"], stages=[start, *stages]),
        initial_q56=pre,
        selector_initial_q56=initial,
        execution_phases=PHASES,
        start_stage="pregrasp",
        end_stage="hold",
        skipped_stages=[],
        post_release_observation_s=0.0,
        candidate_id=candidate,
        fixture=shape + "_" + candidate.split(":")[-1],
        source=str(source.resolve()),
        source_mode="right_full",
        execution_mode="right_full",
        effort=None,
        table_plane_world=plane,
        references=refs,
    )
    verify_plan(plan)
    return plan


def control():
    a = read_json(CONTROL)
    refs = {k: v for k, v in a["references"].items() if not Path(k).name.startswith("placement_")}
    refs[str(CONFIG.resolve())] = file_hash(CONFIG)
    return make_plan(
        "mug",
        MUG,
        a["candidate_id"],
        a["selector_initial_q56"],
        a["initial_q56"],
        a["schedule"]["stages"][:4],
        a["target"]["table_plane_world"],
        refs,
    )


def restore(source, dest):
    scene = ObjectScene(yaml.safe_load((source / "scene_config.yaml").read_text()), dest.resolve())
    sim = scene.sim
    with np.load(source / "settled_state.npz", allow_pickle=False) as snapshot:
        for field in ("qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied"):
            if field in snapshot:
                getattr(sim.data, field)[:] = snapshot[field]
        sim.data.time = float(snapshot["time"])
    mujoco.mj_forward(sim.model, sim.data)
    return scene


def trial(
    path, digest, dest, method, mass, *, adaptive_profile: str | None = None, lift_posture_group: str | None = None
):
    if file_hash(path) != digest:
        raise ValueError("Frozen plan hash mismatch")
    plan = read_json(path)
    verify_plan(plan)
    dest.mkdir(parents=True, exist_ok=True)
    scene = restore(Path(plan["source"]), dest)
    sim = scene.sim
    config = yaml.safe_load(CONFIG.read_text())
    enabled = method != "position"
    config.update(
        environment="simulation",
        simplified=True,
        me231a=True,
        record_me231a=True,
        v4_row="A0",
        mass_kg=mass / 1000,
        mpc=dict(enabled=enabled, mode=method if enabled else "load_adaptive"),
    )
    if method == "load_adaptive" and adaptive_profile is not None:
        config["mpc"]["adaptive_profile"] = adaptive_profile
    if method == "load_adaptive" and lift_posture_group is not None:
        config["mpc"]["lift_posture_group"] = lift_posture_group
    executor = SimulationExecutor(scene, plan, config, dest)
    obj = sim.model.body("object").id
    unit = sim.model.body_inertia[obj] / sim.model.body_mass[obj]
    case = dict(
        fixture=plan["fixture"],
        controller=method,
        mpc=enabled,
        candidate_id=plan["candidate_id"],
        mass_g=mass,
        plan_sha256=digest,
        plan_source=str(path.resolve()),
        settings=executor.mpc_settings,
        config=config,
        mj_version=mujoco.__version__,
        argv=sys.argv,
        unit_inertia=unit.tolist(),
    )
    write_json(dest / "case.json", jsonable(case))
    assert executor.trial.method == method
    result = executor.run(realtime=False, continue_hold=False)
    data = np.load(dest / "replay.npz")
    np.testing.assert_allclose(sim.model.body_inertia[obj], unit * mass / 1000)
    np.testing.assert_allclose(data["object_force_n"], np.tile([0, 0, -mass / 100], (len(data["time_s"]), 1)))
    assert sim.model.body_mass[obj] == mass / 1000 and scene.gravity_mode == "object_only"
    meta = result["experiment"]
    assert all(f == 0.5 for f in meta["sliding_friction"])
    assert all(g["factor"] == 1 for g in meta["gains"]) and len(meta["gains"]) == 22
    assert set(data["phase"]) <= set(PHASES) and "post_release_observation" not in result
    reset = hashlib.sha256(b"".join(data[k][0].tobytes() for k in ("qpos", "qvel", "command", "time_s"))).hexdigest()
    case.update(status=result["status"], error=result.get("error"), actual_kg=sim.model.body_mass[obj], reset=reset)
    write_json(dest / "case.json", jsonable(case))
    freeze(
        dest / "done.json", dict(plan_sha256=digest, reset=reset, status=result["status"], mass_g=mass, method=method)
    )


def batch(
    root, group, plans, masses, workers, *, adaptive_profile: str | None = None, lift_posture_group: str | None = None
):
    def execute(job):
        name, mass, method = job
        path = root / "plans" / (name + ".json")
        dest = root / group / name / f"{method}_{mass}"
        profile = adaptive_profile if method == "load_adaptive" else None
        posture = lift_posture_group if method == "load_adaptive" and profile != "legacy" else None
        done = dest / "done.json"
        if done.exists():
            record = read_json(done)
            assert (record["plan_sha256"], record["mass_g"], record["method"]) == (plans[name], mass, method)
            if method == "load_adaptive":
                saved = read_json(dest / "case.json")["settings"]
                if saved.get("adaptive_profile", "legacy") != (profile or "WR-REF-NATIVE"):
                    raise ValueError(f"Cannot resume {dest} with a different adaptive profile")
                # Before Group E became the default, unlabelled native trials used Group A.
                if profile != "legacy" and saved.get("lift_posture_group", "A") != (
                    posture or DEFAULT_LIFT_POSTURE_GROUP
                ):
                    raise ValueError(f"Cannot resume {dest} with a different Lift posture group")
            return True
        if dest.exists():
            import time

            dest.rename(root / f"incomplete_{name}_{method}_{mass}_{time.time_ns()}")
        dest.mkdir(parents=True, exist_ok=True)
        with (dest / "run.log").open("a") as log:
            run = subprocess.run(
                [
                    sys.executable,
                    __file__,
                    str(root),
                    "trial",
                    str(path),
                    plans[name],
                    str(dest),
                    method,
                    str(mass),
                    *(["--adaptive-profile", profile] if profile else []),
                    *(["--lift-posture-group", posture] if posture else []),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        print(dest, read_json(done)["status"] if done.exists() else "CHECK run.log", flush=True)
        return run.returncode == 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        ok = list(pool.map(execute, [(name, mass, method) for name in plans for mass in masses for method in METHODS]))
    if not all(ok):
        raise RuntimeError("Incomplete trials, inspect run.log and resume")


def smoke(root, workers):
    plan = control()
    name = plan["fixture"]
    digest = freeze(root / "plans" / (name + ".json"), plan)
    batch(root, "regression", {name: digest}, [400], workers, adaptive_profile="legacy")
    comparison = {}
    for method in METHODS:
        folder = f"{method}_400"
        old = np.load(Path("output/me231a_v3/20261213_141250/comparison") / folder / "replay.npz")
        dest = root / "regression" / name / folder
        new = np.load(dest / "replay.npz")
        n = len(new["phase"])
        assert new["phase"][-1] == "hold" and old["phase"][n] == "place"
        for key in ("phase", "qpos", "time_s", "command", "grip"):
            np.testing.assert_array_equal(new[key], old[key][:n])
        rows = [json.loads(x) for x in (dest / "measurements.jsonl").read_text().splitlines()]
        comparison[method] = dict(frames_equal=n, grip_n=np.mean([r["grip"] for r in rows if r["phase"] == "hold"]))
    print(comparison)
    freeze(root / "regression.json", comparison)


SOURCES = {
    "book": Path("output/simulation/manual_20261130_200850/attempt_0001"),
    "mug": MUG,
    "bowl": Path("output/simulation/nominal_recovery_20261202/inputs50/small_bowl_01"),
    "detergent": Path("output/simulation/squeeze_cases_20261201_130047/attempt_0011"),
}


def candidates(source: Path, *, ratio: float = 2.0) -> Iterator[tuple[str, dict, float]]:
    """Decode all 100 cached right_full samples, checking against the exported top ten."""
    from scipy.spatial.transform import Rotation
    from ada_grasp_ctrl.grasp_selection.multi_arm import hand_names, STAGES
    from ada_grasp_ctrl.pipeline.simulation_plan import adjust_squeeze_candidates
    from copy import deepcopy

    cached = {
        r["candidate_id"]: r
        for r in read_json(source / "simulation_candidates.json")["candidates"]
        if r["candidate_id"].startswith("right:right_full:")
    }
    template = next(iter(cached.values()))
    data = np.load(source / "inference_native/original_auto.npz")
    poses = data["poses"].astype(float)
    for i in np.flatnonzero(data["type_ids"] == 3):
        cid = f"right:right_full:c{i:04d}"
        row = deepcopy(template)
        row["candidate_id"] = cid
        row["provenance"].pop("simulation_pose_adjustment")
        for phase, v in zip(STAGES, poses[i]):
            target = row["targets"]["right"][phase]
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_quat(v[[4, 5, 6, 3]]).as_matrix()
            pose[:3, 3] = v[:3] + data["center_world_m"]
            target.update(
                T_world_hand=pose.tolist(), joint_positions_rad=dict(zip(hand_names("right"), v[7:29].tolist()))
            )
        t = adjust_squeeze_candidates([row], 2.0)[0]["targets"]["right"]
        if cid in cached:
            for phase in STAGES:
                other = cached[cid]["targets"]["right"][phase]
                np.testing.assert_allclose(other["T_world_hand"], t[phase]["T_world_hand"], atol=1e-7)
                np.testing.assert_allclose(
                    list(other["joint_positions_rad"].values()),
                    list(t[phase]["joint_positions_rad"].values()),
                    atol=1e-7,
                )
        if ratio != 2.0:
            t = adjust_squeeze_candidates([row], ratio)[0]["targets"]["right"]
        yield cid, t, float(data["log_probabilities"][i])


def check(sim, q, phase, log):
    from ada_grasp_ctrl.experiments.dual_arm_grasp_episode import live_contacts
    from ada_grasp_ctrl.grasp_selection.multi_arm import forbidden_contacts

    sim.data.qpos[sim.qpos] = q
    mujoco.mj_fwdPosition(sim.model, sim.data)
    rows = live_contacts(sim)
    bad = forbidden_contacts(rows, "right", phase=phase)
    if bad:
        raise ValueError(phase + "_" + bad[0]["category"])
    if phase == "pregrasp":
        depth = max([0.0, *[r["penetration_m"] for r in rows if r["category"] in ("robot_object", "robot_table")]])
        log["initial_overlap_mm"] = 1000 * depth
        if depth > 0 and log["fixture"] != "mug_c0263":
            raise ValueError("initial_overlap")
    if phase == "squeeze":
        thumb, other = [], []
        for c in sim.data.contact:
            a, b = (sim.model.body(i).name for i in sim.model.geom_bodyid[c.geom])
            if "object" not in (a, b):
                continue
            link = b if a == "object" else a
            if link.startswith("right_") and link.split("_")[1] in ("thumb", "index", "middle", "ring", "pinky"):
                (thumb if "thumb" in link else other).append(c.frame[:3].copy() * (1 if b == "object" else -1))
        log["opposition_cos"] = min((float(a @ b) for a in thumb for b in other), default=None)
        if log["opposition_cos"] is None or log["opposition_cos"] >= 0:
            raise ValueError("no_opposed_thumb")


def geometry(sim, initial, targets, log):
    from ada_grasp_ctrl.grasp_selection.multi_arm import SEEDS, hand_names
    from ada_grasp_ctrl.robot_environment.model import side_slice

    robot = sim.robot
    arm = side_slice("right", True)
    hand = slice(arm.stop, arm.stop + 22)
    fingers = {k: np.array([targets[k]["joint_positions_rad"][j] for j in hand_names("right")]) for k in PHASES[:3]}
    if any(np.any(q < robot.limits[hand, 0]) or np.any(q > robot.limits[hand, 1]) for q in fingers.values()):
        raise ValueError("hand_joint_limits")
    for seed_id, seed in enumerate([initial[arm], *SEEDS]):
        q = initial.copy()
        q[arm] = seed
        points = {}
        for phase in ("grasp", "pregrasp", "squeeze"):
            q = points.get("grasp", q).copy()
            q[hand] = fingers[phase]
            q, info = robot.solve_arm_ik(q, "right", targets[phase]["T_world_hand"])
            if not info["accepted"]:
                break
            points[phase] = robot.configuration(q)
        else:
            log["seed"] = seed_id
            return points
    raise ValueError("arm_ik")


def one_shape(item):
    from tempfile import TemporaryDirectory
    from ada_grasp_ctrl.pipeline.simulation_placement import vertical_path, VERTICAL_CLOCK
    from collections import Counter

    shape, source = item
    with TemporaryDirectory() as tmp:
        scene = restore(source, Path(tmp))
        sim = scene.sim
        initial = sim.configuration().copy()
        cfg = scene.config
        pl = cfg["scene"]["table_plane"]
        plane = [*pl["normal_xyz"], pl["d"]]
        files = [
            source / n
            for n in (
                "settled_state.npz",
                "scene_config.yaml",
                "robot_state.json",
                "simulation_candidates.json",
                "inference_native/original_auto.npz",
            )
        ]
        files.extend(
            [CONFIG, Path(cfg["object"]["mesh"]), *map(Path, cfg["object"]["collision_meshes"]), scene.robot.urdf_path]
        )
        refs = {str(p.resolve()): file_hash(p) for p in files}
        logs = []
        valid = []
        for cid, t, score in candidates(source):
            name = shape + "_" + cid.split(":")[-1]
            log = dict(
                fixture=name,
                candidate_id=cid,
                source=str(source),
                likelihood=score,
                scale=cfg["object"]["scale"][0],
                mesh=cfg["object"]["name"],
            )
            logs.append(log)
            try:
                if name == "mug_c0263":
                    plan = control()
                    pts = {s["phase"]: np.array(s["fixed_q56"]) for s in plan["schedule"]["stages"]}
                    pts = dict(pregrasp=pts["pregrasp"], grasp=pts["squeeze"], squeeze=pts["lift"])
                else:
                    pts = geometry(sim, initial, t, log)
                for phase in PHASES[:3]:
                    check(sim, pts[phase], phase, log)
                for prev, k in zip(PHASES[:2], PHASES[1:3]):
                    for q in np.linspace(pts[prev], pts[k], 11)[1:-1]:
                        check(sim, q, "grasp", log)
                if name != "mug_c0263":
                    carry = vertical_path(scene.robot, "right", pts["squeeze"], False, lambda: False, lift_only=True)
                    for q in carry["lift"]:
                        check(sim, q, "lift", log)
                    stages = []
                    prev = pts["pregrasp"]
                    for phase in PHASES[1:]:
                        path = carry[phase] if phase in carry else [prev, pts[phase]]
                        stages.append(
                            planned_stage(
                                "right",
                                phase,
                                path,
                                stages[-1]["settled_time"] if stages else 0.0,
                                continuous_motion=phase in carry,
                                fixed_duration=VERTICAL_CLOCK.get(phase),
                            )
                        )
                        prev = path[-1]
                    plan = make_plan(
                        shape, source, cid, initial.tolist(), pts["pregrasp"].tolist(), stages, plane, refs
                    )
                pose = scene.robot.fk(pts["grasp"], "right")
                log.update(reason="diversity_reserve", xyz_m=pose[:3, 3].tolist())
                feature = np.r_[pose[:3, 3], 0.05 * pose[:3, :3].ravel()]
                valid.append((log, plan, feature))
            except ValueError as exc:
                log["reason"] = str(exc)[:150]
        valid.sort(key=lambda x: (x[0]["fixture"] == "mug_c0263", x[0]["likelihood"]), reverse=True)
        selected = []
        while valid and len(selected) < 5:
            if selected:
                for row, _, feat in valid:
                    row["nearest_m"] = float(min(np.linalg.norm(feat - v[2]) for v in selected))
                valid.sort(key=lambda x: x[0]["nearest_m"], reverse=True)
                if valid[0][0]["nearest_m"] < 0.01:
                    for row, _, _ in valid:
                        row["reason"] = "near_duplicate"
                    break
            chosen = valid.pop(0)
            chosen[0]["reason"] = "eligible"
            selected.append(chosen)
        print(shape, Counter(x["reason"].split(":")[0] for x in logs), [x[0]["fixture"] for x in selected], flush=True)
        return logs, [x[1] for x in selected]


def screen(root):
    from concurrent.futures import ProcessPoolExecutor

    assert (root / "regression.json").exists()
    if (root / "eligible.json").exists():
        return
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(one_shape, SOURCES.items()))
    logs = [x for group, _ in results for x in group]
    write_json(root / "eligibility.json", logs)
    if not any(x["fixture"] == "mug_c0263" and x["reason"] == "eligible" for x in logs):
        raise ValueError("Control missing")
    plans = {}
    for i in range(5):
        for _, rows in results:
            if i < len(rows):
                plan = rows[i]
                name = plan["fixture"]
                plans[name] = freeze(root / "plans" / (name + ".json"), plan)
    freeze(root / "eligible.json", plans)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=["smoke", "trial", "screen", "primary", "followup", "extra"])
    parser.add_argument("args", nargs="*")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--adaptive-profile", choices=("legacy", "WR-REF-NATIVE"))
    parser.add_argument("--lift-posture-group", choices=("A", "E"), help="WR-REF-NATIVE Lift only (default E)")
    a = parser.parse_args()
    root = a.root
    policy = dict(adaptive_profile=a.adaptive_profile, lift_posture_group=a.lift_posture_group)
    if a.action == "trial":
        path, digest, dest, method, mass = a.args
        trial(Path(path), digest, Path(dest), method, int(mass), **policy)
    elif a.action == "smoke":
        smoke(root, a.workers)
    elif a.action == "screen":
        screen(root)
    elif a.action == "extra":
        fixtures = read_json(root / "eligible.json")
        order = sorted(fixtures, key=lambda name: not name.startswith("mug_"))
        batch(
            root,
            "extra",
            {key: fixtures[key] for key in order},
            [300, 500],
            a.workers,
            **policy,
        )
    else:
        primary = a.action == "primary"
        plans = read_json(root / ("eligible.json" if primary else "selected.json"))
        batch(root, a.action, plans, [200, 600] if primary else [400, 800], a.workers, **policy)


if __name__ == "__main__":
    main()
