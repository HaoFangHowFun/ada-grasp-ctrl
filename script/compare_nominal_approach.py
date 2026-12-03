"""Compare one saved candidate and seed at identical source/target geometry."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

import torch  # noqa: F401 -- initialize shared libraries before Pinocchio
import mujoco
import numpy as np
import yaml

from ada_grasp_ctrl.experiments.simulated_object_cloud import ObjectScene
from ada_grasp_ctrl.pipeline.placement_preview import PlacementPreview
from ada_grasp_ctrl.pipeline import simulation_placement, paired_simulation_placement, cartesian_approach
from ada_grasp_ctrl.placement.session import write_json


def compare(source: Path, selection: Path, output: Path, *, branch_only: bool = False) -> dict:
    """Reuse original pre-adoption endpoints retained in the selection audit."""
    source, selection, output = source.resolve(), selection.resolve(), output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    saved = json.loads(selection.read_text())
    chosen = deepcopy(saved["selected"])
    candidate = next(row for row in saved["evaluations"] if row["candidate_id"] == chosen["candidate_id"])
    original = next(row for row in candidate["attempts"] if row["seed_index"] == chosen["seed_index"])
    chosen["stages"] = deepcopy(original["stages"])
    chosen["placement"] = deepcopy(original["placement"])
    write_json(output / "fixed_candidate.json", chosen)
    config = yaml.safe_load((source / "effective_config.yaml").read_text())
    scene = ObjectScene(yaml.safe_load((source / "scene_config.yaml").read_text()), output)
    with np.load(source / "settled_state.npz", allow_pickle=False) as saved_state:
        for key in ("qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied"):
            getattr(scene.sim.data, key)[:] = saved_state[key]
        scene.sim.data.time = float(saved_state["time"])
    mujoco.mj_forward(scene.sim.model, scene.sim.data)
    engine = PlacementPreview(
        config, "hierarchical", source, json.loads((source / "robot_state.json").read_text()), None
    )
    target = json.loads((source / "placement/target_0001/placement_target.json").read_text())
    approach = cartesian_approach.approach_path
    calls = []

    def recorded(planning_scene: object, static: object, goal: np.ndarray, options: dict, canceled: object) -> tuple:
        path, report = approach(planning_scene, static, goal, options, canceled)
        calls.append(
            dict(
                report=report,
                start_q56=planning_scene.fixed.tolist(),
                goal_q56=goal.tolist(),
                path_q56=[q.tolist() for q in path],
                wrist_waypoints={
                    side: [planning_scene.robot.fk(q, side).tolist() for q in path] for side in planning_scene.sides
                },
            )
        )
        write_json(output / "approach_calls.json", calls)
        return path, report

    original_arm = cartesian_approach.arm_path

    def arm_without_hierarchy(planning_scene: object, *args: object, **kwargs: object) -> tuple:
        planning_scene.nominal_hierarchy = False
        return original_arm(planning_scene, *args, **kwargs)

    simulation_placement.approach_path = paired_simulation_placement.approach_path = recorded
    if branch_only:
        cartesian_approach.arm_path = arm_without_hierarchy
    began = time.monotonic()
    try:
        plan = simulation_placement.prepare_branch(engine, chosen, target, scene.sim, lambda: False)
        write_json(output / "simulation_plan.json", plan)
        result = dict(
            status="planned",
            candidate_id=chosen["candidate_id"],
            seed_index=chosen["seed_index"],
            calls=calls,
            wall_s=time.monotonic() - began,
        )
    except (ValueError, TimeoutError) as error:
        result = dict(status="failed", error=str(error), calls=calls, wall_s=time.monotonic() - began)
    write_json(output / "comparison.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--branch-only", action="store_true")
    args = parser.parse_args()
    result = compare(args.source, args.selection, args.output, branch_only=args.branch_only)
    print(result["status"], result.get("error", ""))


if __name__ == "__main__":
    main()
