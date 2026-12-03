"""Headless fixed-manifest nominal simulation; immutable inputs shared across revisions."""

import argparse
import json
from copy import deepcopy
from pathlib import Path
import sys
import time
import traceback

import torch  # noqa: F401 -- initialize shared libraries before Pinocchio
import mujoco
import numpy as np
import yaml

from ada_grasp_ctrl.experiments.simulated_object_cloud import ObjectScene, body_pose
from ada_grasp_ctrl.grasp_selection.adapters.dexlearn import file_hash, read_json
from ada_grasp_ctrl.motion_planning.progress import PlanningProgress, observe_planning
from ada_grasp_ctrl.pipeline.dual_runner import configuration
from ada_grasp_ctrl.pipeline.dual_inference import infer_live_sides
from ada_grasp_ctrl.pipeline.grasp_models import configure_model
from ada_grasp_ctrl.pipeline.placement_preview import PlacementPreview
from ada_grasp_ctrl.pipeline.simulation_executor import SimulationExecutor
from ada_grasp_ctrl.pipeline.simulation_plan import simulation_candidates
from ada_grasp_ctrl.pipeline.simulation_processes import SimulationProcesses
from ada_grasp_ctrl.pipeline.simulation_scene import SceneBuilder
from ada_grasp_ctrl.placement.session import write_json
from ada_grasp_ctrl.placement.target import TargetGeometry
from ada_grasp_ctrl.placement.workflow import prepare_simulation_session


class NoROS:
    """Fail before either ROS runtime can be imported."""

    def find_spec(self, fullname: str, path: object = None, target: object = None) -> None:
        if fullname.split(".")[0] in ("rclpy", "rospy"):
            raise RuntimeError("Nominal validation prohibits ROS")


def prepare(row: dict, root: Path, config: dict) -> None:
    """Settle and infer exactly once; preserve actual inputs and their hashes."""
    root.mkdir(parents=True, exist_ok=False)
    config = deepcopy(config)
    config.update(seed=row["seed"], enabled_arms=row["active_arms"], grasp_mode=row["grasp_mode"])
    processes = SimulationProcesses(root)
    try:
        builder = SceneBuilder(config)
        requested = builder.tabletop_request(row["object_id"], row["xy_m"], row["yaw_deg"], row["seed"], row["scale"])
        scene, obj, state = builder.confirm(requested, root)
        session = prepare_simulation_session(obj, root / "placement", state)
        target = TargetGeometry(builder, scene, session).resolve(session, row["target_xy_m"], 1)
        target_root = root / "placement/target_0001"
        target_root.mkdir()
        write_json(target_root / "placement_target.json", target)
        candidates = simulation_candidates(infer_live_sides(obj, config, processes, root), config)
        write_json(root / "simulation_candidates.json", dict(schema_version=1, candidates=candidates))
        (root / "effective_config.yaml").write_text(yaml.safe_dump(config))
        write_json(
            root / "inputs.json",
            dict(
                scene=row,
                requested=requested,
                initial_q56=state["full_positions_rad"],
                hashes={
                    str(p.relative_to(root)): file_hash(p)
                    for p in (
                        root / "settled_state.npz",
                        root / "simulation_candidates.json",
                        root / "candidates.json",
                        root / "scene_config.yaml",
                        root / "robot_state.json",
                        target_root / "placement_target.json",
                    )
                },
            ),
        )
    finally:
        processes.close()


def run(row: dict, source: Path, output: Path, reviewed_plan: Path | None = None) -> dict:
    """Plan with the imported revision, then execute without a viewer or MPC."""
    output.mkdir(parents=True, exist_ok=False)
    began = time.monotonic()
    result = dict(
        scene_id=row["id"],
        active_arms=row["active_arms"],
        planning_success=False,
        pipeline_completed=False,
        cleanup_completed=False,
        status="preparing",
    )
    monitor = PlanningProgress()
    try:
        if (source / "preparation_failure.json").exists():
            result.update(status="scene_setup_failed", reason=read_json(source / "preparation_failure.json")["error"])
            return result
        inputs = read_json(source / "inputs.json")
        for name, expected in inputs["hashes"].items():
            if file_hash(source / name) != expected:
                raise ValueError("Validation input changed: " + name)
        write_json(output / "inputs.json", inputs)
        config = yaml.safe_load((source / "effective_config.yaml").read_text())
        scene = ObjectScene(yaml.safe_load((source / "scene_config.yaml").read_text()), output)
        with np.load(source / "settled_state.npz", allow_pickle=False) as saved:
            for key in ("qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied"):
                getattr(scene.sim.data, key)[:] = saved[key]
            scene.sim.data.time = float(saved["time"])
        mujoco.mj_forward(scene.sim.model, scene.sim.data)
        preview = PlacementPreview(config, "hierarchical", source, read_json(source / "robot_state.json"), None)
        preview.rows = read_json(source / "simulation_candidates.json")["candidates"]
        preview.native = read_json(source / "candidates.json")
        target = read_json(source / "placement/target_0001/placement_target.json")
        desired = np.asarray(target["Delta_T"]) @ body_pose(scene.sim)
        write_json(output / "placement_target.json", target)
        if reviewed_plan is None:
            with observe_planning(monitor):
                endpoint = preview.prepare(target, output, lambda: False, sim=scene.sim)
            result["planning_s"] = time.monotonic() - began
            if endpoint is None:
                result.update(status="planning_failed", reason="candidate_pool_exhausted")
                return result
            plan = preview.accepted_plan
        else:
            plan = read_json(reviewed_plan)
            result["replayed_preexecution_plan"] = str(reviewed_plan)
            write_json(output / "simulation_plan.json", plan)
        if plan["active_arms"] != row["active_arms"]:
            raise ValueError("Validation mode restriction was not respected")
        result.update(planning_success=True, candidate_id=plan["candidate_id"])
        executor = SimulationExecutor(scene, plan, config, output, mpc_settings=dict(enabled=False))
        execution = executor.run(realtime=False, continue_hold=False)
        result.update(
            {
                k: execution.get(k)
                for k in (
                    "status",
                    "pipeline_completed",
                    "cleanup_completed",
                    "physical_grasp_acquisition",
                    "object_retention",
                    "physical_placement_success",
                    "error",
                    "failed_phase",
                    "collision_failure",
                )
            }
        )
        pose = body_pose(scene.sim)
        result["final_object_pose_error_m"] = float(np.linalg.norm(pose[:3, 3] - desired[:3, 3]))
        result["final_object_orientation_error_rad"] = float(
            np.arccos(np.clip((np.trace(desired[:3, :3].T @ pose[:3, :3]) - 1) / 2, -1, 1))
        )
        result["final_object_pose"] = pose.tolist()
        return result
    except Exception as error:
        result.update(
            status="validation_error", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc()
        )
        return result
    finally:
        result["elapsed_s"] = time.monotonic() - began
        write_json(output / "planning_progress.json", monitor.snapshot())
        write_json(output / "result.json", result)


def main() -> None:
    """Create inputs or run one/all manifest scenes with bounded existing planners."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scene")
    parser.add_argument(
        "--replay-plan", type=Path, help="Replay an unchanged checked prefix; replan measured runtime tail"
    )
    args = parser.parse_args()
    if args.replay_plan and (not args.scene or args.prepare):
        parser.error("--replay-plan requires one --scene and execution mode")
    sys.meta_path.insert(0, NoROS())
    manifest = read_json(args.manifest)
    rows = [r for r in manifest["scenes"] if args.scene is None or r["id"] == args.scene]
    config = configuration("src/ada_grasp_ctrl/config/experiments/dual_grasp_pipeline.yaml")
    config["environment"] = "simulation"
    configure_model(config, "native_multimode", "hierarchical")
    report_root = args.inputs.resolve() if args.prepare else args.output.resolve() if args.output else None
    if report_root is None:
        parser.error("--output is required for execution")
    report_root.mkdir(parents=True, exist_ok=True)
    (report_root / "run_manifest.yaml").write_text(
        yaml.safe_dump(
            dict(
                schema_version=1,
                manifest=str(args.manifest.resolve()),
                manifest_sha256=file_hash(args.manifest),
                inputs=str(args.inputs.resolve()),
                prepare=args.prepare,
                scene_ids=[r["id"] for r in rows],
                config=config,
            )
        )
    )
    results = []
    for row in rows:
        source = args.inputs.resolve() / row["id"]
        if args.prepare:
            if (source / "inputs.json").exists():
                continue
            try:
                prepare(row, source, config)
            except Exception as error:
                write_json(
                    source / "preparation_failure.json", dict(error=str(error), traceback=traceback.format_exc())
                )
                print(row["id"], "preparation_failed", flush=True)
            else:
                print(row["id"], "prepared", flush=True)
        else:
            if args.output is None:
                parser.error("--output is required for execution")
            result = run(row, source, args.output.resolve() / row["id"], args.replay_plan)
            print(row["id"], result["status"], flush=True)
            results.append(result)
            write_json(report_root / "run_report.json", dict(schema_version=1, scenes=results))
            if result["status"] != "completed":
                with (report_root / "failures.jsonl").open("a") as stream:
                    stream.write(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
