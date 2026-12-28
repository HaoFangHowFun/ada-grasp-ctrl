"""Reprepare a saved placement branch and replay physics without inference or ROS."""

import argparse
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import sys
import traceback

# Pinocchio's shared-library initialization in the maintained environment needs torch first.
import torch  # noqa: F401
import mujoco
import numpy as np
import yaml

from ada_grasp_ctrl.experiments.simulated_object_cloud import ObjectScene, body_pose
from ada_grasp_ctrl.grasp_selection.adapters.dexlearn import read_json, file_hash
from ada_grasp_ctrl.grasp_selection.types import jsonable
from ada_grasp_ctrl.pipeline.dual_runner import configuration
from ada_grasp_ctrl.pipeline.dual_scene import live_scene
from ada_grasp_ctrl.pipeline.placement_preview import PlacementPreview
from ada_grasp_ctrl.pipeline.release_aware import runtime_release
from ada_grasp_ctrl.pipeline.rrt_placement import settings
from ada_grasp_ctrl.pipeline.placement_schedule import parameters
from ada_grasp_ctrl.pipeline.simulation_executor import SimulationExecutor
from ada_grasp_ctrl.pipeline.simulation_placement import prepare_branch, bind_plan
from ada_grasp_ctrl.placement.session import write_json
from ada_grasp_ctrl.motion_planning.placement_collision import PlanningScene


class NoROS:
    """Ensure validation cannot start either ROS client runtime."""

    def find_spec(self, fullname: str, path: object = None, target: object = None) -> None:
        if fullname.split(".")[0] in ("rclpy", "rospy"):
            raise AssertionError("Simulation validation must not import ROS")


def main() -> None:
    """Read original source references and emit only fresh, independently bound artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="Saved placement target directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--mpc", action="store_true")
    parser.add_argument(
        "--pinky-deg",
        type=int,
        choices=(0, 5, 10),
        default=0,
        help="Simulation only, extend right pinky CMC by this many degrees per side",
    )
    parser.add_argument("--simplified", action="store_true")
    parser.add_argument("--config", help="Use an explicit pipeline config instead of the saved effective config")
    parser.add_argument("--target-force", type=float)
    parser.add_argument("--planning-only", action="store_true")
    parser.add_argument("--release-geometry", action="store_true")
    parser.add_argument("--retry", action="store_true")
    parser.add_argument("--grasp-mode", choices=("auto", "both_only"))
    parser.add_argument("--use-plan", type=Path, help="Execute a previously checked new plan without planning it again")
    from ada_grasp_ctrl.pipeline.simplified_options import add_options, configure

    from ada_grasp_ctrl.pipeline.me231a_v4 import GAINS, RELEASE_CASES, WEIGHTS

    parser.add_argument(
        "--v4-row", choices=(*GAINS, *WEIGHTS, *RELEASE_CASES), help="Opt in to a matched ME231A v4 row"
    )
    parser.add_argument("--tilt-deg", type=float, help="Override nominal descent roll for a tilted simulation plan")
    from ada_grasp_ctrl.pipeline.me231a_v6 import ROWS

    parser.add_argument("--v6-row", choices=ROWS, help="Matched alignment before unloading")
    parser.add_argument("--adaptive-placement", action="store_true", help="Native carry through descent, B1 release")
    parser.add_argument("--slow-descent", action="store_true", help="Extend Adaptive Placement at 5 mm/s")
    add_options(parser)
    args = parser.parse_args()
    if args.v6_row and not (
        args.v3
        and args.mpc
        and args.mpc_mode == "load_adaptive"
        and args.tilt
        and not (args.pinky_deg or args.v4_row or args.lock_rp)
    ):
        parser.error("Use adaptive v3 with --tilt and original joint limits for V6")
    if args.v4_row and not (
        args.v3
        and args.mpc
        and args.mpc_mode == "load_adaptive"
        and not args.pinky_deg
        and args.tilt == (args.v4_row not in GAINS)
        and args.lock_rp == (args.v4_row == "B0")
    ):
        parser.error("Use adaptive v3, original limits, --tilt for B/C rows and --lock-rp only for B0")
    sys.meta_path.insert(0, NoROS())
    output, original = args.output.resolve(), args.target.resolve()
    output.mkdir(parents=True, exist_ok=False)
    endpoint_path = original / "placement_endpoint_preview.json"
    endpoint = read_json(endpoint_path) if endpoint_path.exists() else None
    if endpoint is None and not (args.retry or args.use_plan):
        raise ValueError("A rejected source target requires --retry")
    source = (
        next(Path(p).parent for p in endpoint["references"] if Path(p).name == "settled_state.npz")
        if endpoint
        else original.parent.parent
    )
    target = read_json(original / "placement_target.json")
    scene = ObjectScene(yaml.safe_load((source / "scene_config.yaml").read_text()), output)
    sim = scene.sim
    with np.load(source / "settled_state.npz", allow_pickle=False) as snapshot:
        for field in ("qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied"):
            if field in snapshot:
                getattr(sim.data, field)[:] = snapshot[field]
        sim.data.time = float(snapshot["time"])
    mujoco.mj_forward(sim.model, sim.data)
    config = configuration("src/ada_grasp_ctrl/config/experiments/dual_grasp_pipeline.yaml")
    effective = next(
        (parent / "effective_config.yaml" for parent in source.parents if (parent / "effective_config.yaml").exists()),
        None,
    )
    if effective is not None:
        config = yaml.safe_load(effective.read_text())
    if args.config:
        config = configuration(args.config)
        effective = Path(args.config).resolve()
    configure(config, args, "simulation")
    if args.slow_descent:
        if not args.adaptive_placement:
            parser.error("--slow-descent requires --adaptive-placement")
        config["slow_descent"] = True
    if args.adaptive_placement:
        if not (args.me231a and args.simplified and args.v4_row == "B1"):
            parser.error("Adaptive placement requires the simplified ME231A B1 simulation")
        config["mpc"].update(adaptive_placement=True, adaptive_profile="WR-REF-NATIVE", lift_posture_group="E")
    config["record_me231a"] = bool(config.get("me231a"))
    if args.pinky_deg and not (args.simplified and args.me231a and args.v3):
        raise ValueError("Simulation range test requires --simplified --me231a --v3")
    config["pinky_deg"] = args.pinky_deg
    if args.v6_row:
        config["v6_row"] = args.v6_row
    if args.v4_row:
        config["v4_row"] = args.v4_row
    if args.tilt_deg is not None:
        if not args.tilt or not np.isfinite(args.tilt_deg):
            parser.error("--tilt-deg requires --tilt and a finite angle")
        config["tilt_deg"] = args.tilt_deg
    if args.simplified:
        args.mpc = bool(config["mpc"].get("enabled"))
    if args.grasp_mode:
        config["grasp_mode"] = args.grasp_mode
    state = read_json(source / "robot_state.json")
    robot, static = live_scene(Path(config["robot_snapshot"]), state, read_json(Path(config["table_plane"])))
    selection_path = original / "placement_selection_report.json"
    selection = read_json(selection_path) if selection_path.exists() or not args.retry else dict(selected=None)
    chosen = selection["selected"]
    engine = SimpleNamespace(
        robot=robot,
        static=static,
        state=state,
        config=config,
        root=source,
        source_hash=file_hash(source / "object/object.npz"),
    )
    force = args.target_force
    episode_path = original / "mpc_episode.json"
    if force is None and not args.simplified and episode_path.exists():
        force = read_json(episode_path)["settings"]["target_normal_force"]
    case = dict(
        source=str(source),
        original_target=str(original),
        candidate_id=chosen["candidate_id"] if chosen else None,
        seed_index=chosen["seed_index"] if chosen else None,
        mpc=args.mpc,
        pipeline_mode="simplified" if args.simplified else "full",
        target_force_n=force,
        evidence="nominal_boundary_geometry"
        if args.release_geometry
        else "planning"
        if args.planning_only
        else "physics",
    )
    case["input_hashes"] = {
        str(p): file_hash(p)
        for p in [
            original / "placement_target.json",
            *([selection_path] if selection_path.exists() else []),
            source / "scene_config.yaml",
            source / "settled_state.npz",
            source / "robot_state.json",
            source / "simulation_candidates.json",
            source / "candidates.json",
            source / "object/object.npz",
            *([effective] if effective else []),
        ]
    }
    case["grasp_mode"] = config.get("grasp_mode", "auto")
    write_json(output / "case.json", case)
    try:
        if args.release_geometry:
            planning = PlanningScene(sim, endpoint["arm"])
            destination = np.asarray(endpoint["target"]["Delta_T"]) @ planning.pose
            start = np.asarray(endpoint["place_q56"])
            block = slice(0, 28) if endpoint["arm"] == "left" else slice(28, 56)
            report = {}
            try:
                stages = runtime_release(
                    planning,
                    start,
                    start,
                    np.asarray(chosen["stages"]["grasp"]["q56"])[block][6:],
                    destination,
                    np.asarray(endpoint["target"]["table_plane_world"][:3]),
                    settings(config),
                    parameters(config.get("simulation", {}).get("placement", {})),
                    lambda: False,
                    report,
                )
                write_json(output / "release_stages.json", stages)
            finally:
                write_json(output / "release_geometry.json", jsonable(report))
            return
        for name in ("placement_target.json", "placement_endpoint_preview.json", "placement_selection_report.json"):
            if (original / name).exists():
                shutil.copy2(original / name, output / name)
        if args.use_plan:
            plan = read_json(args.use_plan)
            write_json(output / "simulation_plan.json", plan)
        elif args.retry:
            preview = PlacementPreview(config, "hierarchical", source, state, None)
            preview.rows = read_json(source / "simulation_candidates.json")["candidates"]
            preview.native = read_json(source / "candidates.json")
            result = preview.prepare(target, output, lambda: False, sim=sim)
            if result is None:
                raise ValueError("No motion-feasible branch in saved candidate set")
            plan = preview.accepted_plan
        else:
            plan = prepare_branch(engine, chosen, endpoint["target"], sim, lambda: False)
            plan = bind_plan(engine, plan, endpoint, output)
        case.update(
            candidate_id=plan["candidate_id"],
            seed_index=plan.get("seed_index"),
            plan_source=str(args.use_plan) if args.use_plan else str(output / "simulation_plan.json"),
            effective_config=str(effective),
        )
        write_json(output / "case.json", case)
        from ada_grasp_ctrl.pipeline.mpc_episode import validate_execution, settings as mpc_settings

        if (
            (plan.get("pipeline_mode") == "simplified") != args.simplified
            or bool(plan.get("me231a")) != bool(config.get("me231a"))
            or bool(plan.get("tilt")) != bool(config.get("tilt"))
            or plan.get("tilt_deg", 5.0) != config.get("tilt_deg", 5.0)
        ):
            raise ValueError("Replay flags must match the reviewed plan preset")
        if args.simplified and force is None:
            force = mpc_settings(config)["target_normal_force"]
            case["target_force_n"] = force if args.mpc else None
        case["dispatch"] = {
            str(enabled): validate_execution(
                plan,
                mpc_settings(
                    config, dict(enabled=enabled, **({"target_normal_force": force} if force is not None else {}))
                ),
            )
            for enabled in ((args.mpc,) if args.simplified else (False, True))
        }
        write_json(output / "case.json", case)
        if args.planning_only:
            return
        if args.mpc and force is None:
            raise ValueError("Saved target has no force record; provide the original --target-force")
        overrides = dict(enabled=args.mpc)
        if force is not None:
            overrides["target_normal_force"] = force
        executor = SimulationExecutor(scene, plan, config, output, mpc_settings=overrides)
        if args.adaptive_placement and not executor.mpc_settings.get("adaptive_placement"):
            raise RuntimeError("Reviewed plan did not select native Adaptive Placement")
        if args.simplified and executor.mpc_info != case["dispatch"][str(args.mpc)]:
            raise RuntimeError("Controller dispatch differs from the replay request")
        if executor.trial:
            import subprocess

            case.update(
                argv=sys.argv,
                revision=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True, cwd=Path(__file__).resolve().parent
                ).strip(),
                seed=config.get("seed"),
                model=scene.metadata,
                settings=executor.mpc_settings,
                plan_sha256=file_hash(args.use_plan or output / "simulation_plan.json"),
                mujoco=mujoco.__version__,
            )
            write_json(output / "case.json", jsonable(case))
            result = executor.run(realtime=False, continue_hold=False)
            case.update(status=result["status"], error=result.get("error"), controller=result["mpc"]["controller"])
            write_json(output / "case.json", jsonable(case))
            print(case["status"], case["error"], flush=True)
            if result.get("exit_code") or not result["pipeline_completed"]:
                raise SystemExit(1)
            return
        original_configuration = scene.robot.configuration

        def diagnosed_configuration(value: object, **kwargs: object) -> np.ndarray:
            try:
                return original_configuration(value, **kwargs)
            except ValueError:
                q = np.asarray(value, dtype=float)
                if q.shape == (56,) and np.isfinite(q).all():
                    bounds = scene.robot.limits
                    outside = np.maximum(bounds[:, 0] - q, q - bounds[:, 1])
                    with (output / "joint_validation_failures.jsonl").open("a") as failures:
                        failures.write(
                            json.dumps(
                                dict(
                                    timestamp=float(sim.data.time),
                                    violations=[
                                        dict(
                                            joint=scene.robot.joint_names[i],
                                            value=float(q[i]),
                                            bounds=bounds[i].tolist(),
                                            excess=float(outside[i]),
                                        )
                                        for i in np.flatnonzero(outside > 0)
                                    ],
                                    stack=traceback.format_stack(),
                                )
                            )
                            + "\n"
                        )
                raise

        scene.robot.configuration = diagnosed_configuration
        original_step = sim.step
        normal = np.asarray(plan["target"]["table_plane_world"][:3])
        initial_pose = body_pose(sim)
        nominal_pose = np.asarray(plan["target"]["Delta_T"]) @ initial_pose
        bottom_normal = nominal_pose[:3, :3].T @ normal
        seen, ticks = set(), 0
        object_id = sim.model.body("object").id
        truth = (output / "truth.jsonl").open("w")
        force_evidence = (output / "force_evidence.jsonl").open("w")
        from ada_grasp_ctrl.pipeline.fingertip_forces import FingertipForceSource
        from ada_grasp_ctrl.contact.force_display import normal_load_totals

        sensing_source = FingertipForceSource(sim.model, sim.data)

        def record_forces(actual_mpc: dict | None = None) -> None:
            snapshot = executor.force_source.sample()
            equivalents = {}
            if not snapshot.errors:
                for side, adapter in executor.force_source.adapters.items():
                    observation = adapter.observe()
                    equivalents[side] = sum(c["normal_force"] for c in observation.contacts)
            force_evidence.write(
                json.dumps(
                    jsonable(
                        dict(
                            timestamp=snapshot.timestamp,
                            totals=snapshot.totals,
                            errors=snapshot.errors,
                            sensing_surface_totals=dict(
                                zip(("left", "right"), normal_load_totals(sensing_source.sample()))
                            ),
                            mpc_equivalent=equivalents,
                            actual_mpc=actual_mpc,
                            contacts=[vars(c) for c in snapshot.contacts],
                        )
                    ),
                    allow_nan=False,
                )
                + "\n"
            )

        original_mpc_solve = executor.mpc_solve

        def record_mpc() -> None:
            before = len(executor.mpc_records)
            original_mpc_solve()
            if len(executor.mpc_records) > before:
                record_forces(executor.mpc_records[-1]["diagnostics"])

        executor.mpc_solve = record_mpc

        def record_step() -> None:
            nonlocal ticks
            phase = executor.result["phase_events"][-1]["phase"]
            if phase not in seen:
                seen.add(phase)
                np.savez(
                    output / ("boundary_" + phase + ".npz"),
                    **{
                        key: getattr(sim.data, key).copy()
                        for key in ("qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied")
                    },
                    time=float(sim.data.time),
                    targets=sim.targets.copy(),
                )
            original_step()
            ticks += 1
            if ticks % executor.substeps:
                return
            record_forces()
            support, count = 0.0, 0
            for index, contact in enumerate(sim.data.contact):
                bodies = [int(sim.model.geom_bodyid[g]) for g in contact.geom]
                labels = {sim.body_labels[b] for b in bodies}
                if labels != {"object", "table"}:
                    continue
                force = np.zeros(6)
                mujoco.mj_contactForce(sim.model, sim.data, index, force)
                world = contact.frame.reshape(3, 3).T @ force[:3] * (1 if bodies[1] == object_id else -1)
                support += float(world @ normal)
                count += 1
            pose = body_pose(sim)
            truth.write(
                json.dumps(
                    dict(
                        time_s=float(sim.data.time),
                        phase=phase,
                        table_contacts=count,
                        table_force_n=support,
                        weight_n=float(sim.model.body_mass[object_id] * 9.81),
                        bottom_tilt_deg=float(
                            np.rad2deg(np.arccos(np.clip((pose[:3, :3] @ bottom_normal) @ normal, -1, 1)))
                        ),
                        object_pose=pose.tolist(),
                    )
                )
                + "\n"
            )

        sim.step = record_step
        try:
            result = executor.run(realtime=False, continue_hold=False)
        finally:
            truth.close()
            force_evidence.close()
        case.update(status=result["status"], error=result.get("error"))
        write_json(output / "case.json", case)
        print(result["status"], result.get("error"), flush=True)
    except (ValueError, RuntimeError, TimeoutError, InterruptedError) as error:
        write_json(output / "failure.json", dict(type=type(error).__name__, error=str(error)))
        raise


if __name__ == "__main__":
    main()
