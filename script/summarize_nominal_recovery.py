"""Summarize paired recovery runs and measure saved references and actual traces offline."""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch  # noqa: F401 -- initialize shared libraries before Pinocchio
import numpy as np
import pinocchio as pin
import yaml

from ada_grasp_ctrl.pipeline.simulation_plan import reference
from ada_grasp_ctrl.pipeline.validation_replay import load_trace
from ada_grasp_ctrl.robot_environment.model import DualArmModel
from summarize_nominal_motion import aggregate, read, scene_report


def trajectory_metrics(robot: DualArmModel, values: list, sides: list[str]) -> dict:
    """Measure raw actual states without clipping physical soft-limit excursions."""
    if not values:
        return dict(samples=0)
    q = np.asarray([robot.configuration(v, check_limits=False) for v in values])
    positions = {s: [] for s in sides}
    frames = {s: robot.pin_model.getFrameId(robot.frame_name(s, "hand_flange")) for s in sides}
    state = pin.neutral(robot.pin_model)
    for value in q:
        state[robot.pin_q] = value
        pin.framesForwardKinematics(robot.pin_model, robot.pin_data, state)
        for side in sides:
            positions[side].append(robot.pin_data.oMf[frames[side]].translation.copy())
    names = list(robot.joint_names)
    arms = [names.index(f"{s}_J{i}") for s in sides for i in range(1, 7)]
    thumbs = [names.index(f"{s}_thumb_{j}") for s in sides for j in ("CMC_FE", "CMC_AA", "MCP_FE")]
    delta = np.diff(q, axis=0)
    arm_travel = float(np.linalg.norm(delta[:, arms], axis=1).sum())
    thumb_travel = float(np.linalg.norm(delta[:, thumbs], axis=1).sum())
    return dict(
        samples=len(q),
        norm="sum_of_edge_L2_radians_across_all_active_coordinates",
        crx_travel_rad=arm_travel,
        thumb_travel_rad=thumb_travel,
        weighted_cost=arm_travel + 0.2 * thumb_travel,
        per_wrist_translation_m={
            s: float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) for s, p in positions.items()
        },
        raw_limit_excursion_max_rad=float(np.maximum(robot.limits[:, 0] - q, q - robot.limits[:, 1]).clip(0).max()),
    )


def motion_metrics(robot: DualArmModel, directory: Path) -> dict:
    """Keep planned and actually reached phase metrics separate, including failed prefixes."""
    plan = read(directory / "simulation_plan.json", {})
    if not plan:
        return {}
    execution = read(directory / "execution_report.json", {})
    sides = plan["active_arms"]
    trace = next((directory / n for n in ("replay.jsonl.gz", "physics.jsonl") if (directory / n).exists()), None)
    rows = load_trace(trace) if trace else []
    stages = list(plan["schedule"]["stages"])
    for key in ("runtime_release", "runtime_retreat"):
        tail = execution.get(key, {})
        stages.extend(tail.get("stages", []))
        if tail.get("stage"):
            stages.append(tail["stage"])
    records = []
    for stage in stages:
        phase, duration = stage["phase"], stage["duration_s"]
        times = np.unique(np.r_[np.arange(0, duration, 1 / plan["reference_hz"]), duration])
        planned = trajectory_metrics(robot, [reference(plan, stage, t) for t in times], sides)
        planned["duration_s"] = duration
        planned["waypoint_count"] = len(stage.get("waypoints_rad", [])) + 1
        actual_rows = [r for r in rows if r["phase"] == phase]
        actual = trajectory_metrics(robot, [r["q56"] for r in actual_rows], sides)
        event = next((e for e in execution.get("phase_events", []) if e["phase"] == phase), {})
        if actual_rows:
            actual["recorded_duration_s"] = actual_rows[-1]["time_s"] - actual_rows[0]["time_s"]
            actual["phase_duration_s"] = event.get("actual_duration_s")
            actual["arrival_reached"] = event.get("arrival_reached")
            if "start_s" in event:
                errors = np.array(
                    [
                        np.asarray(r["q56"]) - reference(plan, stage, max(0, r["time_s"] - event["start_s"]))
                        for r in actual_rows
                    ]
                )
                actual["tracking_max_abs_rad"] = {
                    s: float(np.abs(errors[:, (0 if s == "left" else 28) : (6 if s == "left" else 34)]).max())
                    for s in sides
                }
        records.append(dict(phase=phase, planned=planned, actual=actual))
    return dict(
        phases=records,
        actual_sampling="Recorded cadence only; travel is a sampled lower bound. Raw measured joints are not clipped.",
        approach_reports=[
            r for r in plan.get("planning_reports", []) if r.get("segment") in ("approach", "pregrasp_endpoint")
        ],
        retreat_report=execution.get("runtime_retreat", {}).get("planning"),
    )


def summarize(manifest: Path, evidence: Path, output: Path, final_directory: str = "final_v4") -> dict:
    """Use every frozen scene and only explicitly named authoritative revision directories."""
    scenes = read(manifest)["scenes"]
    config = yaml.safe_load((evidence / "inputs50" / scenes[0]["id"] / "scene_config.yaml").read_text())
    robot = DualArmModel.load(config["scene"]["robot_snapshot"])
    result = dict(schema_version=1, manifest=str(manifest.resolve()), revisions={}, paired={})
    replay = read(evidence / "replay" / "index.json", {}).get("cases", [])
    labels = {r["id"]: r for r in replay}
    for revision, folder in (("baseline", "baseline"), ("current", "current"), ("final", final_directory)):
        rows = []
        for scene in scenes:
            directory = evidence / "validation50" / folder / scene["id"]
            row = scene_report(scene, directory, revision != "final")
            execution = read(directory / "execution_report.json", {})
            events = execution.get("phase_events", [])
            row.update(
                place_reached=any(e["phase"] == "place" for e in events),
                release_reached=any(e["phase"] == "release_2" for e in events),
                release_completed=any(e["phase"] == "release_2" and e.get("arrival_reached") for e in events),
                cleanup_only=row["cleanup_completed"] and not row["full_motion_completed"],
                metrics=motion_metrics(robot, directory),
            )
            planning = row["metrics"].get("approach_reports", [])
            retreat = row["metrics"].get("retreat_report")
            if retreat:
                planning = [*planning, dict(retreat, segment="retreat")]
            row["selected_motion_methods"] = {
                r["segment"]: dict(method=r.get("method"), dimension=r.get("search_dimension"))
                for r in planning
                if r.get("segment") in ("approach", "retreat")
            }
            row["rrt_search_dimensions"].extend(
                level["dimension"] for r in planning for level in r.get("levels", []) if "dimension" in level
            )
            label = labels.get(f"{revision}/{scene['id']}")
            row["physical_placement_success_runtime"] = row["physical_placement_success"]
            row["physical_placement_success"] = label.get("physical_placement_success") if label else None
            row["physical_evaluation"] = label.get("physical_evaluation") if label else None
            row["physical_metric_limit"] = (
                "Acquisition and retention use contact evidence; placement is a separate conservative offline label."
            )
            rows.append(row)
        result["revisions"][revision] = dict(
            scenes=rows,
            single=aggregate([r for r in rows if len(r["active_arms"]) == 1]),
            dual=aggregate([r for r in rows if len(r["active_arms"]) == 2]),
            reached_counts={
                k: sum(r[k] for r in rows) for k in ("place_reached", "release_reached", "release_completed")
            },
        )
    final = {r["scene_id"]: r for r in result["revisions"]["final"]["scenes"]}
    for revision in ("baseline", "current"):
        pairs = []
        for before in result["revisions"][revision]["scenes"]:
            after = final[before["scene_id"]]
            pairs.append(
                dict(
                    scene_id=before["scene_id"],
                    active_arms=before["active_arms"],
                    before=before["status"],
                    after=after["status"],
                    regression=before["full_motion_completed"] and not after["full_motion_completed"],
                    improvement=after["full_motion_completed"] and not before["full_motion_completed"],
                    after_failure_phase=after["failure_phase"],
                    after_failure_reason=after["failure_reason"],
                )
            )
        result["paired"][revision] = pairs
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for revision, run in result["revisions"].items():
        print(revision, {mode: run[mode]["full_motion_completion"] for mode in ("single", "dual")})
    for revision, pairs in result["paired"].items():
        print(revision, "regressions", [r["scene_id"] for r in pairs if r["regression"]])
    print("Outcomes", Counter(r["status"] for r in result["revisions"]["final"]["scenes"]))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--final-directory", default="final_v4")
    args = parser.parse_args()
    summarize(args.manifest, args.evidence, args.output, args.final_directory)


if __name__ == "__main__":
    main()
