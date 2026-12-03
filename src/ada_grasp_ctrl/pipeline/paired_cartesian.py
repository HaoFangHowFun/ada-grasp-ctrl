"""Bounded paired continuation on a common Cartesian progress clock."""

import time
from collections.abc import Callable

import numpy as np

from ada_grasp_ctrl.grasp_selection.multi_arm import SEEDS
from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure
from ada_grasp_ctrl.motion_planning.progress import report_progress
from ada_grasp_ctrl.robot_environment.kinematics import residual
from ada_grasp_ctrl.robot_environment.model import side_slice
from ada_grasp_ctrl.robot_environment.posture import branch_score
from .bimanual_placement import interpolate_pose
from .cartesian_carry import MAX_JOINT_STEP, POSITION_STEP, ROTATION_STEP, SOLUTION_ATOL


def paired_continuations(
    robot: object,
    start: np.ndarray,
    targets: Callable[[float], dict],
    count: int,
    phase: str,
    canceled: Callable[[], bool],
    deadline: float,
    edge_checker: Callable[[int, np.ndarray, np.ndarray], bool],
    thumb_goal: np.ndarray | None = None,
) -> tuple[list, dict]:
    """Warm-start both wrists and retain bounded jointly checked alternatives.

    Args:
        robot: Canonical 56-axis model with the existing per-arm IK solver.
        start: Full state including frozen finger commands.
        targets: Both wrist transforms at common normalized progress.
        count: Existing Cartesian sampling count.
        phase: Diagnostic phase name.
        canceled: Owner cancellation callback.
        deadline: Shared absolute search deadline.
        edge_checker: Checks the actual full joint connector for a waypoint index.

    Returns:
        Bounded complete paths and IK/jump diagnostics, without a terminal snap.

    Raises:
        CandidatePlanningFailure: No continuous jointly checked branch survives.
        InterruptedError: Canceled by the owner.
        TimeoutError: Existing search budget exhausted.
    """
    began = time.monotonic()
    paths, attempts = [[start.copy()]], []
    width = len(SEEDS) + 1
    sides = ["left", "right"]
    arms = np.r_[0:6, 28:34]
    if thumb_goal is not None:
        from ada_grasp_ctrl.motion_planning.reduced_space import ReducedSpace

        thumb = ReducedSpace(robot, sides, start).thumb

    def guard() -> None:
        if canceled():
            raise InterruptedError("Paired Cartesian planning canceled")
        if time.monotonic() >= deadline:
            raise TimeoutError("Paired Cartesian planning deadline")

    def score(q: np.ndarray, previous: np.ndarray) -> float:
        return sum(branch_score(robot, q, previous, s) for s in sides)

    for step in range(1, count + 1):
        report_progress(waypoint=step, waypoints=count)
        poses, next_paths = targets(step / count), []
        for path in paths:
            previous = path[-1]
            # Bound the intermediate beam after each arm; never enumerate an
            # unbounded Cartesian product of the independently solved wrists.
            partial = [previous]
            for side in sides:
                arm = side_slice(side, True)
                frozen = np.ones(56, dtype=bool)
                frozen[arm] = False
                solved = []
                for base in partial:
                    for index, seed in enumerate([previous[arm], *SEEDS]):
                        guard()
                        if np.any(seed < robot.limits[arm, 0]) or np.any(seed > robot.limits[arm, 1]):
                            continue
                        trial = base.copy()
                        trial[arm] = seed
                        q, diagnostic = robot.solve_arm_ik(robot.configuration(trial), side, poses[side])
                        guard()
                        q = robot.configuration(q)
                        if not np.array_equal(q[frozen], base[frozen]):
                            raise ValueError("Paired IK changed joints outside its arm")
                        jump = float(np.max(np.abs(q[arm] - previous[arm])))
                        accepted = bool(diagnostic["accepted"] and jump <= MAX_JOINT_STEP)
                        attempts.append(
                            dict(
                                step=step,
                                side=side,
                                seed_index=index,
                                accepted=accepted,
                                max_joint_change_rad=jump,
                                ik=diagnostic,
                            )
                        )
                        if accepted and not any(np.allclose(q, p, atol=SOLUTION_ATOL, rtol=0) for p in solved):
                            solved.append(q)
                partial = sorted(solved, key=lambda q: score(q, previous))[:width]
            for q in partial:
                guard()
                if thumb_goal is not None:
                    q[thumb] = start[thumb] + (thumb_goal[thumb] - start[thumb]) * (step / count)
                if edge_checker(step - 1, previous, q) and not any(
                    np.allclose(q, p[-1], atol=SOLUTION_ATOL, rtol=0) for p in next_paths
                ):
                    next_paths.append([*path, q])
        if not next_paths:
            raise CandidatePlanningFailure(
                phase, dict(reason="no_continuous_paired_branch", progress=step / count, attempts=attempts)
            )
        next_paths.sort(
            key=lambda p: (sum(float(np.sum((b[arms] - a[arms]) ** 2)) for a, b in zip(p, p[1:])), score(p[-1], start))
        )
        paths = next_paths[:width]
    return paths, dict(
        segment=phase,
        method="cartesian",
        status="success",
        attempts=attempts,
        retained_paths=len(paths),
        wall_s=time.monotonic() - began,
    )


def wrist_paths(
    robot: object,
    start: np.ndarray,
    goals: dict,
    phase: str,
    canceled: Callable[[], bool],
    deadline: float,
    edge_checker: Callable[[np.ndarray, np.ndarray], bool],
    thumb_goal: np.ndarray | None = None,
) -> tuple[list, dict]:
    """Interpolate each wrist's own travel with the same progress and arrival time.

    Args:
        robot: Canonical robot and existing IK solver.
        start: Initial full configuration, including held fingers.
        goals: World wrist transforms keyed by the two canonical sides.
        phase: Existing phase name for failure attribution.
        canceled: Owner cancellation callback.
        deadline: Shared absolute search deadline.
        edge_checker: Existing full-state collision policy for executed connectors.

    Returns:
        Bounded continuous paired paths and their search diagnostics.

    Raises:
        CandidatePlanningFailure: No checked continuation survives.
        InterruptedError: The owner cancels the search.
        TimeoutError: The shared deadline expires.
    """
    origins = {s: robot.fk(start, s) for s in goals}
    distances = [residual(origins[s], goals[s]) for s in goals]
    count = max(
        1,
        int(
            np.ceil(max(max(d["position_m"] / POSITION_STEP, d["orientation_rad"] / ROTATION_STEP) for d in distances))
        ),
    )
    return paired_continuations(
        robot,
        start,
        lambda u: {s: interpolate_pose(origins[s], goals[s], u) for s in goals},
        count,
        phase,
        canceled,
        deadline,
        lambda _, a, b: edge_checker(a, b),
        thumb_goal=thumb_goal,
    )
