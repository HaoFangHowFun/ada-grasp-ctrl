"""Independently audit saved executable references using actual MuJoCo geometry."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import tempfile

import torch  # noqa: F401 -- initialize shared libraries before Pinocchio
import mujoco
import numpy as np
import yaml

from ada_grasp_ctrl.experiments.simulated_object_cloud import ObjectScene
from ada_grasp_ctrl.motion_planning.placement_collision import PlanningScene, contacts
from ada_grasp_ctrl.motion_planning.reduced_space import ReducedSpace
from ada_grasp_ctrl.pipeline.mpc_handoff import check_retreat
from ada_grasp_ctrl.pipeline.rrt_placement import settings
from ada_grasp_ctrl.pipeline.simulation_plan import reference


def audit(source: Path, result: Path, runtime: Path | None = None, *, baseline: bool = False) -> dict:
    """Check exact scheduled samples plus dense segment samples; do not step physics."""
    plan = json.loads((result / "simulation_plan.json").read_text())
    execution_root = runtime if runtime is not None and (runtime / "execution_report.json").exists() else result
    execution = json.loads((execution_root / "execution_report.json").read_text())
    config = yaml.safe_load((source / "effective_config.yaml").read_text())
    with tempfile.TemporaryDirectory(prefix="ada-reference-audit-") as tmp:
        obj = ObjectScene(yaml.safe_load((source / "scene_config.yaml").read_text()), Path(tmp))
        sim = obj.sim
        with np.load(source / "settled_state.npz", allow_pickle=False) as snapshot:
            sim.data.qpos[:] = snapshot["qpos"]
        mujoco.mj_forward(sim.model, sim.data)
        scene = PlanningScene(sim, plan["active_arms"], simulation_planning=True)
        endpoint = next((r for r in plan["planning_reports"] if r["segment"] == "pregrasp_endpoint"), None)
        if endpoint is None and not baseline:
            raise ValueError("Final plan is missing its selected endpoint report")
        scene.hand_object_clearance = endpoint["selected_clearance_m"] if endpoint else 0.0005
        source_pose = np.asarray(plan.get("source_object_pose", scene.pose))
        mapping = ReducedSpace(scene.robot, scene.sides, np.asarray(plan["initial_q56"]))
        records = []
        for stage in plan["schedule"]["stages"]:
            if stage["phase"] not in ("above_object", "pregrasp"):
                continue
            scene.configure(np.asarray(stage["fixed_q56"]), "pregrasp", source_pose)
            times, cursor = list(np.arange(0, stage["duration_s"], 1 / plan["reference_hz"])), 0.0
            previous = reference(plan, stage, 0)
            for duration in stage["segment_durations_s"]:
                end = reference(plan, stage, cursor + duration)
                count = max(2, int(np.ceil(np.max(np.abs(end - previous)) / 0.01)) + 1)
                times.extend(cursor + np.linspace(0, duration, count))
                previous, cursor = end, cursor + duration
            minimum, violations, counterfactual, samples = 0.003, [], 0, []
            for elapsed in sorted(set(times)):
                q = reference(plan, stage, elapsed)
                samples.append(q)
                observation = scene.query(q)
                minimum = min(minimum, min(observation.hand_clearance.values(), default=0.003))
                if observation.forbidden:
                    violations.append(dict(elapsed_s=elapsed, contacts=observation.forbidden))
                # A diagnostic only: same arm path with the initial thumb held fixed.
                fixed = q.copy()
                fixed[mapping.thumb] = mapping.fixed[mapping.thumb]
                if not np.array_equal(fixed, q) and scene.query(fixed).forbidden:
                    counterfactual += 1
            values = np.asarray(samples)
            records.append(
                dict(
                    phase=stage["phase"],
                    samples=len(values),
                    minimum_hand_object_distance_m=minimum,
                    required_clearance_m=scene.hand_object_clearance,
                    violations=violations,
                    thumb_joint_names=[scene.robot.joint_names[i] for i in mapping.thumb],
                    thumb_travel_range_rad=np.ptp(values[:, mapping.thumb], axis=0).tolist(),
                    same_arm_path_initial_thumb_fixed_rejections=counterfactual,
                )
            )
        retreat = execution.get("runtime_retreat", {})
        retreat_record = dict(status="not_planned")
        if "stage" in retreat and retreat["planning"].get("command_handoff"):
            from ada_grasp_ctrl.motion_planning.simulation_tail_collision import SimulationTailScene
            from ada_grasp_ctrl.motion_planning.separation import ForwardSeparation
            import time

            with np.load(execution_root / "release_boundary.npz", allow_pickle=False) as saved:
                mujoco.mj_setState(
                    sim.model, sim.data, saved["integration_state"], mujoco.mjtState(int(saved["state_spec"]))
                )
            mujoco.mj_forward(sim.model, sim.data)
            tail = SimulationTailScene(sim, plan["active_arms"])
            stage, report = retreat["stage"], retreat["planning"]
            start = np.asarray(stage["fixed_q56"])
            tail.configure(start, "grasp", np.asarray(report["object_pose"]))
            pairs = set(contacts(tail.query(start).hand))
            tail.configure(start, "retreat", np.asarray(report["object_pose"]), allowed_pairs=pairs)
            policy = ForwardSeparation(tail, 0.01, time.monotonic() + 20.0, lambda: False)
            times = np.r_[np.arange(0, stage["duration_s"], 1 / plan["reference_hz"]), stage["duration_s"]]
            samples = [reference(plan, stage, t) for t in times]
            passed = policy.path(samples)
            retreat_record = dict(
                status="passed" if passed else "failed",
                reason=policy.last_failure,
                samples=len(samples),
                direction="execution_forward",
                scope="exact_boundary_full_geometry_and_whole_path_contact_history",
                initial_hand_table_policy=tail.policy_report(),
            )
            return dict(
                scene_id=result.name, policy="selected_final_clearance", approach=records, retreat=retreat_record
            )
        if "stage" in retreat:
            report, stage = retreat["planning"], retreat["stage"]
            start = np.asarray(stage["fixed_q56"])
            scene.configure(start, "grasp", np.asarray(report["object_pose"]))
            pairs = set(contacts(scene.query(start).hand))
            scene.configure(start, "retreat", np.asarray(report["object_pose"]), allowed_pairs=pairs)
            try:
                check_retreat(scene, stage, start, scene.sides, dict(settings(config), timeout_s=10.0))
            except (ValueError, TimeoutError) as error:
                retreat_record = dict(status="failed", reason=str(error))
            else:
                path = np.asarray(report["execution_path_q56"])
                retreat_record = dict(
                    status="passed",
                    direction="execution_forward",
                    scope=(
                        "Whole-path hand/object separation and base collision policy; "
                        "original tail-table report retained"
                    ),
                    search_dimension=report.get("search_dimension", 6 * len(scene.sides)),
                    thumb_travel_range_rad=np.ptp(path[:, mapping.thumb], axis=0).tolist(),
                    original_tail_table_policy=report.get("hand_table_policy"),
                )
                fixed_stage = deepcopy(stage)
                for side in scene.sides:
                    names = fixed_stage["arms"][side]["joint_names"]
                    for index in mapping.thumb:
                        name = scene.robot.joint_names[index]
                        if name not in names:
                            continue
                        local = names.index(name)
                        for waypoint in fixed_stage["waypoints_rad"]:
                            waypoint[side][local] = float(start[index])
                        fixed_stage["arms"][side]["positions_rad"][local] = float(start[index])
                try:
                    check_retreat(scene, fixed_stage, start, scene.sides, dict(settings(config), timeout_s=10.0))
                except (ValueError, TimeoutError) as error:
                    retreat_record["same_arm_path_fixed_thumb"] = dict(status="rejected", reason=str(error))
                else:
                    retreat_record["same_arm_path_fixed_thumb"] = dict(status="passed")
        return dict(
            scene_id=result.name,
            policy="current_minimum_clearance_counterfactual" if baseline else "selected_final_clearance",
            approach=records,
            retreat=retreat_record,
        )


def main() -> None:
    """Audit only completed scene artifacts, keeping planning failures in the main report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runtime-results", type=Path)
    parser.add_argument("--baseline", action="store_true", help="Check old references under the new minimum clearance")
    args = parser.parse_args()
    records = []
    for result in sorted(args.results.iterdir()):
        if not (result / "execution_report.json").exists():
            continue
        try:
            runtime = args.runtime_results / result.name if args.runtime_results else None
            records.append(audit(args.inputs / result.name, result, runtime, baseline=args.baseline))
        except (ValueError, KeyError) as error:
            records.append(dict(scene_id=result.name, status="audit_error", reason=str(error)))
    args.output.write_text(json.dumps(dict(schema_version=1, scenes=records), indent=2, allow_nan=False) + "\n")
    print("Audited", len(records), "executed plans")


if __name__ == "__main__":
    main()
