"""Cartesian-first single-arm approach using the incumbent checked RRT fallback."""

import time
from collections.abc import Callable

import numpy as np

from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure
from ada_grasp_ctrl.motion_planning.placement_collision import EdgePolicy
from ada_grasp_ctrl.ros_execution.settings import DEFAULTS
from .cartesian_carry import continuations, path_metrics
from .rrt_placement import arm_path


def approach_path(
    scene: object, static: object, goal: np.ndarray, options: dict, canceled: Callable[[], bool]
) -> tuple[list, dict]:
    """Connect the target pose with continuous IK before the checked RRT fallback.

    Args:
        scene: Configured simulation approach collision scene.
        static: Existing static robot/table planning checker.
        goal: Target pose hint and RRT endpoint, including passive and finger joints.
        options: Existing planner budget, seed and edge-resolution settings.
        canceled: Existing owner's cancellation callback.

    Returns:
        Checked Cartesian or RRT path and its diagnostic report. Failure retains
        the existing empty-path/status convention; unexpected errors propagate.
    """
    began = time.monotonic()
    start = scene.fixed.copy()
    side = scene.sides[0]
    target = scene.robot.fk(goal, side)
    policy = EdgePolicy(
        scene,
        start,
        goal,
        full=True,
        resolution=min(options["resolution"], DEFAULTS["arm_step"]),
        deadline=began + options["timeout_s"],
        canceled=canceled,
    )

    def guarded_cancel() -> bool:
        policy.guard()
        return False

    before = scene.queries
    try:
        if len(scene.sides) == 2:
            from .paired_cartesian import wrist_paths

            paths, report = wrist_paths(
                scene.robot,
                start,
                {s: scene.robot.fk(goal, s) for s in scene.sides},
                "approach",
                canceled,
                began + options["timeout_s"],
                policy,
            )
        else:
            paths, report = continuations(
                scene.robot,
                static,
                side,
                start,
                target,
                "approach",
                guarded_cancel,
                edge_checker=policy,
            )
        path = paths[0]
        report.update(collision_queries=scene.queries - before)
    except (CandidatePlanningFailure, TimeoutError) as error:
        # Cartesian work shares the original search deadline; no new retry budget.
        path, report = arm_path(scene, goal, options, canceled, began)
        report["cartesian_failure"] = error.reason if isinstance(error, CandidatePlanningFailure) else str(error)
        report["cartesian_collision"] = policy.last_failure
    if path:
        report["geometry_metrics"] = (
            {
                s: path_metrics(scene.robot, s, path, scene.robot.fk(start, s), scene.robot.fk(goal, s))
                for s in scene.sides
            }
            if len(scene.sides) == 2
            else path_metrics(scene.robot, side, path, scene.robot.fk(start, side), target)
        )
    report.pop("segment", None)
    report["wall_s"] = time.monotonic() - began
    return path, report
