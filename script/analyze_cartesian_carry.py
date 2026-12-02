"""Measure saved nominal references and actual physics without changing artifacts."""

import argparse
import json
from pathlib import Path

import torch  # noqa: F401 -- maintained Pinocchio initialization order
import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation, Slerp

from ada_grasp_ctrl.grasp_selection.adapters.dexlearn import file_hash
from ada_grasp_ctrl.pipeline.simulation_plan import reference
from ada_grasp_ctrl.placement.session import write_json
from ada_grasp_ctrl.robot_environment.model import DualArmModel, side_slice

CARRY = ("lift", "reorient", "transport", "place")


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def rows(path: Path) -> list:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def metrics(robot: object, side: str, qs: np.ndarray, start: np.ndarray, goal: np.ndarray) -> dict:
    """Use raw measured angles for FK, including documented dynamic bound violations."""
    poses, heights = [], []
    for q in qs:
        state = pin.neutral(robot.pin_model)
        state[robot.pin_q] = robot.configuration(q, check_limits=False)
        pin.framesForwardKinematics(robot.pin_model, robot.pin_data, state)
        poses.append(robot.pin_data.oMf[robot.pin_model.getFrameId(side + "_hand_flange")].homogeneous.copy())
        shoulder, elbow, wrist = [
            robot.pin_data.oMf[robot.pin_model.getFrameId(side + "_J" + str(i))].translation.copy() for i in (2, 3, 5)
        ]
        axis = wrist - shoulder
        projection = shoulder + axis * ((elbow - shoulder) @ axis / (axis @ axis)) if axis @ axis > 1e-15 else shoulder
        heights.append(float((elbow - projection)[2]))
    poses = np.asarray(poses)
    xyz = poses[:, :3, 3]
    line = goal[:3, 3] - start[:3, 3]
    distance = float(np.linalg.norm(line))
    progress = (
        np.clip((xyz - start[:3, 3]) @ line / (line @ line), 0, 1) if distance > 1e-10 else np.linspace(0, 1, len(qs))
    )
    nearest = start[:3, 3] + progress[:, None] * line
    expected = Slerp([0, 1], Rotation.from_matrix([start[:3, :3], goal[:3, :3]]))(progress)
    errors = (Rotation.from_matrix(poses[:, :3, :3]) * expected.inv()).magnitude()
    length = float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum())
    arm = qs[:, side_slice(side, True)]
    travel = np.abs(np.diff(arm, axis=0))
    return dict(
        samples=len(qs),
        requested_displacement_m=distance,
        endpoint_displacement_m=float(np.linalg.norm(xyz[-1] - xyz[0])),
        fk_path_length_m=length,
        path_ratio=length / distance if distance > 1e-10 else None,
        max_line_deviation_m=float(np.max(np.linalg.norm(xyz - nearest, axis=1))),
        max_orientation_error_rad=float(max(errors)),
        joint_travel_deg=np.rad2deg(travel.sum(axis=0)).tolist(),
        max_adjacent_joint_step_rad=float(np.max(travel)) if len(travel) else 0,
        elbow_height_range_m=[min(heights), max(heights)],
        max_posture_penalty_m2=max(max(0, -h) ** 2 for h in heights),
    )


def analyze(directory: Path, robot: object) -> dict:
    """Report identity, per-stage geometry, measured retention and simultaneous forces."""
    plan = read(directory / "simulation_plan.json")
    side = plan["active_arms"][0]
    physics = rows(directory / "physics.jsonl")
    evidence = rows(directory / "force_evidence.jsonl")
    execution = read(directory / "execution_report.json") if (directory / "execution_report.json").exists() else {}
    nominal, measured = {}, {}
    for stage in plan["schedule"]["stages"]:
        if stage["phase"] not in CARRY:
            continue
        phase = stage["phase"]
        start_q = reference(plan, stage, 0)
        end_q = reference(plan, stage, stage["duration_s"])
        start, goal = robot.fk(start_q, side), robot.fk(end_q, side)
        if phase == "reorient":
            goal[:3, 3] = start[:3, 3]
        # Include both reference ticks and every waypoint, retaining its exact clock.
        times = sorted(
            set(
                [
                    0.0,
                    stage["duration_s"],
                    *np.arange(0, stage["duration_s"], 1 / plan["reference_hz"]),
                    *np.cumsum(stage.get("segment_durations_s", [stage["duration_s"]])),
                ]
            )
        )
        qs = np.array([reference(plan, stage, float(t)) for t in times])
        nominal[phase] = dict(duration_s=stage["duration_s"], **metrics(robot, side, qs, start, goal))
        points = [
            stage["arms"][side]["start_positions_rad"],
            *[p[side] for p in stage.get("waypoints_rad", [{side: stage["arms"][side]["positions_rad"]}])],
        ]
        nominal[phase]["waypoint_max_joint_step_rad"] = float(
            np.max(np.abs(np.diff(np.asarray(points)[:, :6], axis=0)))
        )
        observations = [r for r in physics if r["phase"] == phase]
        if observations:
            measured[phase] = metrics(robot, side, np.array([r["q56"] for r in observations]), start, goal)
            measured[phase]["hand_contact_fraction"] = float(np.mean([r["contact_retained"] for r in observations]))
    valid = [e for e in evidence if not e["errors"]]
    discrepancies = [abs(e["totals"][s] - e["mpc_equivalent"][s]) for e in valid for s in ("left", "right")]
    actual = [e for e in valid if e.get("actual_mpc")]
    differences = [abs(e["totals"][side] - e["actual_mpc"]["current_sum_force"]) for e in actual]
    native = [e for e in actual if e["actual_mpc"].get("termination") == "native_complete"]
    truth = rows(directory / "truth.jsonl")
    final = {}
    if truth:
        desired = np.asarray(plan["target"]["Delta_T"]) @ np.asarray(truth[0]["object_pose"])
        actual_pose = np.asarray(truth[-1]["object_pose"])
        final = dict(
            target_position_error_m=float(np.linalg.norm(actual_pose[:3, 3] - desired[:3, 3])),
            table_contacts=truth[-1]["table_contacts"],
            support_force_n=truth[-1]["table_force_n"],
            bottom_tilt_deg=truth[-1]["bottom_tilt_deg"],
        )
    force_by_phase = {}
    for phase in ("grasp", "lift", "reorient", "transport", "place", "settle", "release_1", "release_2", "retreat"):
        times = {r["time_s"] for r in physics if r["phase"] == phase}
        values = [e for e in valid if e["timestamp"] in times]
        if values:
            force_by_phase[phase] = {
                key: dict(
                    mean=float(np.mean([e["totals"][key] for e in values])),
                    min=min(e["totals"][key] for e in values),
                    max=max(e["totals"][key] for e in values),
                )
                for key in values[0]["totals"]
            }
    return dict(
        directory=str(directory),
        plan_sha256=file_hash(directory / "simulation_plan.json"),
        candidate_id=plan["candidate_id"],
        seed_index=plan.get("seed_index"),
        preparation_s=plan.get("preparation_s"),
        status=execution.get("status"),
        error=execution.get("error"),
        nominal=nominal,
        measured=measured,
        final_object=final,
        force_by_phase=force_by_phase,
        force_samples=len(evidence),
        failed_force_samples=len(evidence) - len(valid),
        max_mpc_equivalent_difference_n=max(discrepancies, default=0),
        max_actual_mpc_difference_n=max(differences, default=0),
        native_completion=native,
        methods=[
            {k: r[k] for k in ("segment", "method", "wall_s") if k in r} for r in plan.get("planning_reports", [])
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    first = read(args.runs[0] / "simulation_plan.json")
    snapshot = next(Path(p).parent for p in first["references"] if Path(p).name == "model.urdf")
    robot = DualArmModel(snapshot)
    write_json(args.output, dict(runs=[analyze(p, robot) for p in args.runs]))


if __name__ == "__main__":
    main()
