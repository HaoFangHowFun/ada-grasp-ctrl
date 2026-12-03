"""Cartesian-first approach with independent checked RRT time and scoped result reuse."""

import time
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from collections.abc import Callable
from typing import Iterator

import numpy as np

from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure
from ada_grasp_ctrl.motion_planning.progress import report_progress, failure_summary
from ada_grasp_ctrl.motion_planning.placement_collision import EdgePolicy
from ada_grasp_ctrl.ros_execution.settings import DEFAULTS
from .cartesian_carry import continuations, path_metrics
from .rrt_placement import arm_path


_cache = ContextVar("approach_results", default=None)


@contextmanager
def approach_results() -> Iterator[None]:
    """Reuse exact approach queries only within one immutable target evaluation."""
    token = _cache.set({})
    try:
        yield
    finally:
        _cache.reset(token)


def approach_path(
    scene: object, static: object, goal: np.ndarray, options: dict, canceled: Callable[[], bool]
) -> tuple[list, dict]:
    """Connect the target pose with continuous IK before the checked RRT fallback.

    Args:
        scene: Configured simulation approach collision scene.
        static: Existing static robot/table planning checker.
        goal: Target pose hint and RRT endpoint, including passive and finger joints.
        options: Per-method planner budget, seed and edge-resolution settings.
        canceled: Existing owner's cancellation callback.

    Returns:
        Checked Cartesian or RRT path and its diagnostic report. Failure retains
        the existing empty-path/status convention; unexpected errors propagate.
    """
    if canceled():
        raise InterruptedError("Approach canceled")
    cache = _cache.get()
    key = None
    if cache is not None:
        # The owner supplies a fixed robot/object scene for the entire evaluation.
        # Include every varying approach input, including fingers and passive arms.
        key = (
            tuple(scene.sides),
            scene.mode,
            scene.pregrasp_approach,
            getattr(scene, "hand_object_clearance", 0),
            getattr(scene, "thumb_search", False),
            scene.fixed.tobytes(),
            np.asarray(goal).tobytes(),
            scene.pose.tobytes(),
            tuple(sorted(options.items())),
        )
        if key in cache:
            path, report = deepcopy(cache[key])
            report.update(cache_hit=True, original_wall_s=report["wall_s"], wall_s=0.0)
            report_progress(phase="approach", method="Cached approach", cache_hit=True)
            return path, report
    path, report = _search_approach(scene, static, goal, options, canceled)
    if cache is not None and report.get("status") != "canceled":
        cache[key] = deepcopy((path, report))
    return path, report


def _search_approach(
    scene: object, static: object, goal: np.ndarray, options: dict, canceled: Callable[[], bool]
) -> tuple[list, dict]:
    """Give Cartesian continuation and its checked RRT fallback separate budgets."""
    began = time.monotonic()
    report_progress(phase="approach", method="Cartesian", budget_s=options["timeout_s"], cache_hit=False)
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

    scene.approach_validation_deadline = policy.deadline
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
                **({"thumb_goal": goal} if getattr(scene, "thumb_search", False) else {}),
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
                **({"thumb_goal": goal} if getattr(scene, "thumb_search", False) else {}),
            )
        path = paths[0]
        validator = getattr(scene, "approach_endpoint_validator", None)
        if validator is not None and not validator(path[-1]):
            raise CandidatePlanningFailure("approach", dict(reason="adopted_endpoint_connector"))
        executable = getattr(scene, "nominal_reference_validator", None)
        if executable is not None:
            validation_began = time.monotonic()
            scene.nominal_reference_method = "cartesian"
            if not executable(path, validation_began + 3.0):
                raise CandidatePlanningFailure("approach_reference", scene.reference_failure)
            report["final_validation_s"] = time.monotonic() - validation_began
        report["branch_delta_rad"] = (path[-1][scene.arm] - goal[scene.arm]).tolist()
        report["forced_branch_connector_rad"] = 0.0
        report.update(collision_queries=scene.queries - before)
    except (CandidatePlanningFailure, TimeoutError) as error:
        reason = error.reason if isinstance(error, CandidatePlanningFailure) else str(error)
        cartesian_s = time.monotonic() - began
        cartesian_queries = scene.queries - before
        report_progress(
            phase="approach",
            method="RRT-Connect",
            budget_s=options["timeout_s"],
            last_failure="Cartesian: " + failure_summary(reason),
        )
        # A Cartesian timeout must not consume the fallback's search budget.
        path, report = arm_path(scene, goal, options, canceled, time.monotonic())
        report.update(cartesian_failure=reason, cartesian_s=cartesian_s, cartesian_collision_queries=cartesian_queries)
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
    report.setdefault(
        "search_dimension", 9 * len(scene.sides) if getattr(scene, "thumb_search", False) else 6 * len(scene.sides)
    )
    report["wall_s"] = time.monotonic() - began
    return path, report
