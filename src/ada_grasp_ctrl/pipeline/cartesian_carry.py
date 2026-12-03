"""Sampled Cartesian continuation for the default single-arm simulation route."""

import time
from collections.abc import Callable

import numpy as np

from ada_grasp_ctrl.grasp_selection.multi_arm import SEEDS, forbidden_contacts
from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure
from ada_grasp_ctrl.motion_planning.progress import report_progress
from ada_grasp_ctrl.motion_planning.placement_collision import PlanningScene, contacts
from ada_grasp_ctrl.robot_environment.kinematics import residual
from ada_grasp_ctrl.robot_environment.model import side_slice
from ada_grasp_ctrl.robot_environment.posture import branch_score, posture
from ada_grasp_ctrl.ros_execution.settings import DEFAULTS
from .bimanual_placement import interpolate_pose
from .rrt_placement import arm_path

# Reuse the paired continuation geometry and branch-jump criterion.
POSITION_STEP = 0.005
ROTATION_STEP = 0.03
MAX_JOINT_STEP = 0.5
SOLUTION_ATOL = 1e-5  # Numerical repeat-solution equivalence, not a joint-limit allowance.


def checked_edge(robot: object, static: object, side: str, a: np.ndarray, b: np.ndarray, canceled: object) -> bool:
    """Check the actual linear joint edge with the incumbent static carry policy."""
    count = max(1, int(np.ceil(np.max(np.abs(b - a)) / DEFAULTS["arm_step"])))
    for alpha in np.linspace(0, 1, count + 1):
        if canceled():
            raise InterruptedError("Cartesian carry canceled")
        q = robot.configuration(a + alpha * (b - a))
        if forbidden_contacts(
            static.check_static_contacts(q),
            side,
            phase="squeeze",
            simulation_planning=getattr(static, "simulation_planning", False),
        ):
            return False
    return True


def continuations(
    robot: object,
    static: object,
    side: str,
    start: np.ndarray,
    goal: np.ndarray,
    phase: str,
    canceled: object,
    *,
    endpoint: np.ndarray | None = None,
    edge_checker: Callable[[np.ndarray, np.ndarray], bool] | None = None,
    thumb_goal: np.ndarray | None = None,
) -> tuple[list[list[np.ndarray]], dict]:
    """Keep bounded seed lanes, warm-start each, and require the exact retained branch.

    All existing seeds are tried at the first sample and when a lane cannot
    continue. Distinct viable lanes survive, bounded by the existing seed count.
    No angle wrapping, solver-error swallowing, or unchecked terminal snap occurs.
    """
    began = time.monotonic()
    report_progress(phase=phase, method="Cartesian")
    arm = side_slice(side, True)
    frozen = np.ones(56, dtype=bool)
    frozen[arm] = False
    if thumb_goal is not None:
        from ada_grasp_ctrl.motion_planning.reduced_space import ReducedSpace

        thumb = ReducedSpace(robot, [side], start).thumb
    origin = robot.fk(start, side)
    distance = residual(origin, goal)
    count = max(
        1, int(np.ceil(max(distance["position_m"] / POSITION_STEP, distance["orientation_rad"] / ROTATION_STEP)))
    )
    paths, attempts = [[start.copy()]], []
    record = dict(
        segment=phase,
        method="cartesian",
        spacing_m=POSITION_STEP,
        spacing_rad=ROTATION_STEP,
        branch_jump_rad=MAX_JOINT_STEP,
        attempts=attempts,
    )
    for step in range(1, count + 1):
        report_progress(waypoint=step, waypoints=count)
        target = interpolate_pose(origin, goal, step / count)
        next_paths = []
        for path in paths:
            previous = path[-1]
            seeds = [previous[arm], *SEEDS]
            for index, seed in enumerate(seeds):
                if canceled():
                    raise InterruptedError("Cartesian carry canceled")
                trial = previous.copy()
                trial[arm] = seed
                if np.any(seed < robot.limits[arm, 0]) or np.any(seed > robot.limits[arm, 1]):
                    continue
                q, diagnostic = robot.solve_arm_ik(robot.configuration(trial), side, target)
                q = robot.configuration(q)
                if not np.array_equal(q[frozen], previous[frozen]):
                    raise ValueError("Carry IK changed held fingers or passive state")
                jump = float(np.max(np.abs(q[arm] - previous[arm])))
                accepted = diagnostic["accepted"] and jump <= MAX_JOINT_STEP
                reason = "accepted" if accepted else "ik_rejected_or_discontinuous"
                if accepted and endpoint is not None and step == count:
                    # A 0.5-rad jump criterion alone does not identify a branch.
                    # Use the same numerical equivalence as branch deduplication;
                    # only its exact retained value is ever put in the reference.
                    if not np.allclose(q[arm], endpoint[arm], atol=SOLUTION_ATOL, rtol=0):
                        accepted, reason = False, "wrong_endpoint_branch"
                    else:
                        q = robot.configuration(endpoint)
                        accepted = np.max(np.abs(q[arm] - previous[arm])) <= MAX_JOINT_STEP
                if accepted:
                    if thumb_goal is not None:
                        q[thumb] = start[thumb] + (thumb_goal[thumb] - start[thumb]) * (step / count)
                    clear = (
                        edge_checker(previous, q)
                        if edge_checker is not None
                        else checked_edge(robot, static, side, previous, q, canceled)
                    )
                    if not clear:
                        accepted, reason = (
                            False,
                            "edge_collision" if edge_checker is not None else "static_edge_collision",
                        )
                attempts.append(
                    dict(
                        step=step,
                        seed_index=index,
                        accepted=bool(accepted),
                        reason=reason,
                        max_joint_change_rad=jump,
                        ik=diagnostic,
                    )
                )
                if accepted and not any(np.allclose(q, p[-1], atol=SOLUTION_ATOL, rtol=0) for p in next_paths):
                    next_paths.append([*path, q])
                if accepted and index == 0 and step > 1:
                    break
        if not next_paths:
            record.update(status="failed", failed_progress=step / count, wall_s=time.monotonic() - began)
            raise CandidatePlanningFailure(phase, record)
        next_paths.sort(
            key=lambda p: (
                sum(float(np.sum((b[arm] - a[arm]) ** 2)) for a, b in zip(p, p[1:])),
                branch_score(robot, p[-1], start, side),
            )
        )
        paths = next_paths[: len(SEEDS) + 1]
    record.update(status="success", retained_paths=len(paths), wall_s=time.monotonic() - began)
    return paths, record


def transport(
    robot: object,
    static: object,
    sim: object,
    side: str,
    start: np.ndarray,
    goal: np.ndarray,
    pose: np.ndarray,
    squeeze: np.ndarray,
    source: np.ndarray,
    options: dict,
    canceled: object,
) -> tuple[list, dict]:
    """Try a Cartesian branch connection, then checked attached-object arm search."""
    try:
        paths, record = continuations(robot, static, side, start, pose, "transport", canceled, endpoint=goal)
        return paths[0], record
    except CandidatePlanningFailure as error:
        failure = error.reason
    scene = PlanningScene(sim, side, static=static, simulation_planning=True)
    scene.configure(squeeze, "squeeze", source)
    pairs = contacts(scene.query(squeeze).hand)
    attachment = np.linalg.solve(robot.fk(squeeze, side), source)
    scene.configure(start, "carry", source, attachment=attachment, allowed_pairs=pairs)
    checked_options = {**options, "resolution": min(options["resolution"], DEFAULTS["arm_step"])}
    path, record = arm_path(scene, goal, checked_options, canceled, time.monotonic())
    record.update(
        segment="transport",
        cartesian_failure=failure,
        attachment=attachment.tolist(),
        geometry="nominal attached object plus robot/table",
        allowed_pairs=sorted(pairs),
    )
    if canceled() or record["status"] == "canceled":
        raise InterruptedError("Transport canceled")
    if not path or record["status"] != "success":
        raise CandidatePlanningFailure("transport", record)
    if not np.array_equal(path[0], start) or not np.array_equal(path[-1], goal):
        raise ValueError("Transport changed retained endpoint")
    return path, record


def path_metrics(robot: object, side: str, path: list, start_pose: np.ndarray, goal_pose: np.ndarray) -> dict:
    """Measure FK on executed linear edges; these finite samples are not a proof."""
    samples, errors = [], []
    arm = side_slice(side, True)
    for index, (a, b) in enumerate(zip(path, path[1:])):
        count = max(1, int(np.ceil(np.max(np.abs(b[arm] - a[arm])) / DEFAULTS["arm_step"])))
        for alpha in np.linspace(0, 1, count + 1):
            pose = robot.fk(a + alpha * (b - a), side)
            samples.append(pose)
            desired = interpolate_pose(start_pose, goal_pose, (index + alpha) / (len(path) - 1))
            errors.append(residual(pose, desired))
    positions = np.array([p[:3, 3] for p in samples])
    line = goal_pose[:3, 3] - start_pose[:3, 3]
    displacement = float(np.linalg.norm(line))
    length = float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
    projection = (
        np.clip((positions - start_pose[:3, 3]) @ line / (line @ line), 0, 1)
        if displacement
        else np.zeros(len(positions))
    )
    deviations = np.linalg.norm(positions - start_pose[:3, 3] - projection[:, None] * line, axis=1)
    travel = np.sum(np.abs(np.diff(np.asarray(path)[:, arm], axis=0)), axis=0)
    return dict(
        endpoint_displacement_m=displacement,
        fk_path_length_m=length,
        path_ratio=length / displacement if displacement > 1e-10 else None,
        max_line_deviation_m=float(max(deviations)),
        max_cartesian_error_m=max(e["position_m"] for e in errors),
        max_orientation_error_rad=max(e["orientation_rad"] for e in errors),
        joint_travel_rad=travel.tolist(),
        max_adjacent_joint_step_rad=float(np.max(np.abs(np.diff(np.asarray(path)[:, arm], axis=0)))),
        endpoint_posture=posture(robot, path[-1], side),
        samples=len(samples),
    )
