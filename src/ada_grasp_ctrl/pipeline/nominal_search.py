"""Nominal simulation hierarchy over the existing reduced RRT-Connect planner."""

import time
from typing import Callable

import numpy as np

from ada_grasp_ctrl.motion_planning.placement_collision import EdgePolicy
from ada_grasp_ctrl.motion_planning.progress import report_progress
from ada_grasp_ctrl.motion_planning.reduced_space import ReducedSpace
from ada_grasp_ctrl.motion_planning.rrt_connect import plan, shortcut_path
from ada_grasp_ctrl.motion_planning.separation import ContactHistory, ForwardSeparation


def path_cost(path: list, arm: np.ndarray, thumb: np.ndarray) -> dict:
    """Report summed per-edge L2 travel in radians, with a 0.2 thumb cost weight."""
    delta = np.diff(np.asarray(path), axis=0)
    a = float(np.linalg.norm(delta[:, arm], axis=1).sum())
    t = float(np.linalg.norm(delta[:, thumb], axis=1).sum())
    return dict(cost=a + 0.2 * t, crx_travel_rad=a, thumb_travel_rad=t, norm="sum_of_edge_L2")


def hierarchical_path(scene: object, goal: np.ndarray, options: dict, canceled: Callable) -> tuple[list, dict]:
    """Check direct, arm-only and then arm/thumb, sharing one stochastic budget."""
    began = time.monotonic()
    start = scene.fixed.copy()
    mapping = ReducedSpace(scene.robot, scene.sides, start)
    frozen = np.ones(56, dtype=bool)
    frozen[mapping.indices] = False
    if not np.array_equal(start[frozen], goal[frozen]):
        raise ValueError("Path goal changes non-searchable joints")
    arm = np.asarray(np.arange(56)[scene.arm])
    retreat = scene.mode == "retreat"
    total, first = (10.0, 3.0) if retreat else (3.0, 1.0)
    validation_budget = total if retreat else 3.0
    policy = EdgePolicy(scene, start, goal, full=True, resolution=options["resolution"], canceled=canceled)
    forward = ForwardSeparation(scene, options["resolution"], float("inf"), canceled)
    attempts = []
    report = dict(
        status="no_solution",
        method="hierarchical",
        levels=attempts,
        budget_s=total,
        search_dimension=len(arm),
        search_s=0.0,
        shortcut_s=0.0,
        final_validation_s=0.0,
    )
    shortcut_remaining = min(1.0, options.get("shortcut_s", 1.0))
    before = scene.queries

    def deadline(value: float) -> None:
        policy.deadline = forward.deadline = value
        scene.approach_validation_deadline = value

    def validate(points: list) -> bool:
        if retreat:
            return forward.path(points)
        valid = all(policy(a, b) for a, b in zip(points, points[1:]))
        if len(points) == 1:
            valid = policy(points[0], points[0])
        validator = getattr(scene, "approach_endpoint_validator", None)
        return valid and (validator is None or validator(points[-1]))

    def finish(path: list, method: str, dimension: int) -> tuple:
        nonlocal shortcut_remaining
        original = list(path)
        scene.nominal_reference_method = method
        report.update(method=method, search_dimension=dimension)
        report["cost_before"] = path_cost(path, arm, mapping.thumb)
        shortcut_began = time.monotonic()
        deadline(shortcut_began + max(0.0, shortcut_remaining))
        # Greedy ordered shortcutting, as in RRT-Connect. Validate the complete
        # proposed path so prefix history cannot be lost at a new stitch.
        try:
            path = shortcut_path(
                path,
                policy,
                forward.deadline,
                path_valid=validate,
                cost=lambda points: path_cost(points, arm, mapping.thumb)["cost"],
                preserve_final_connector=method == "arm_only"
                and not np.array_equal(start[mapping.thumb], goal[mapping.thumb]),
            )
        except TimeoutError:
            pass
        elapsed_shortcut = time.monotonic() - shortcut_began
        shortcut_remaining -= elapsed_shortcut
        report["shortcut_s"] += elapsed_shortcut
        final_began = time.monotonic()
        deadline(final_began + validation_budget)
        try:
            valid = validate(path)
            executable = getattr(scene, "nominal_reference_validator", None)
            if valid and executable is not None:
                valid = executable(path, forward.deadline)
                if not valid and len(original) != len(path) and validate(original):
                    path = original
                    valid = executable(path, forward.deadline)
        except TimeoutError:
            valid = False
            report["failure_stage"] = "final_validation_timeout"
        report["final_validation_s"] += time.monotonic() - final_began
        if not valid:
            report.update(
                status="final_validation_failed",
                last_collision=getattr(scene, "reference_failure", None)
                or (forward.last_failure if retreat else policy.last_failure),
            )
            return [], report
        from .cartesian_carry import path_metrics

        if hasattr(scene.robot, "fk"):
            report["geometry_metrics"] = {
                side: path_metrics(
                    scene.robot, side, path, scene.robot.fk(path[0], side), scene.robot.fk(path[-1], side)
                )
                for side in scene.sides
            }
        report.pop("failure_stage", None)
        report["last_collision"] = None
        report.update(
            status="success",
            cost_after=path_cost(path, arm, mapping.thumb),
            simplified_waypoints=len(path),
            wall_s=time.monotonic() - began,
            collision_queries=scene.queries - before,
        )
        return path, report

    deadline(time.monotonic() + validation_budget)
    direct_began = time.monotonic()
    goal_observation = scene.query(goal)
    if goal_observation.forbidden or (retreat and not ContactHistory.initial(goal_observation).clear):
        report.update(
            status="invalid_goal",
            failure_stage="goal",
            last_collision=goal_observation.forbidden,
            goal_hand_contacts=[dict(pair=k, distance_m=v) for k, v in goal_observation.hand.items()],
            wall_s=time.monotonic() - began,
        )
        return [], report
    try:
        direct = validate([start, goal])
    except TimeoutError:
        direct = False
    report["direct_validation_s"] = time.monotonic() - direct_began
    if direct:
        path, result_report = finish(
            [start, goal],
            "direct",
            len(mapping.indices) if np.any(start[mapping.thumb] != goal[mapping.thumb]) else len(arm),
        )
        if path:
            return path, result_report
    report["direct_failure"] = forward.last_failure if retreat else policy.last_failure
    remaining = total
    levels = (("arm_only", arm, first), ("arm_thumb", mapping.indices, total))
    if getattr(scene, "nominal_search_levels", None) == "thumb_only":
        levels = (("arm_thumb", mapping.indices, total),)
    for level, indices, allowance in levels:
        if canceled():
            raise InterruptedError("Nominal search canceled")
        level_began = time.monotonic()
        level_end = level_began + min(remaining, allowance)
        if remaining <= 0:
            break
        deadline(level_end)
        level_goal = start.copy()
        level_goal[indices] = goal[indices]

        def decode(value: np.ndarray) -> np.ndarray:
            q = start.copy()
            q[indices] = value
            return q

        row = dict(level=level, dimension=len(indices), budget_s=min(remaining, allowance))
        attempts.append(row)
        report_progress(method=level, search_dimension=len(indices), budget_s=row["budget_s"])
        try:
            prefix = [start]
            if retreat:
                row["failure_stage"] = "separation"
                separation_began = time.monotonic()
                prefix = separation_prefix(scene, forward, start, level_goal, indices, options, level_end, canceled)
                row.update(separation_s=time.monotonic() - separation_began, separation_waypoints=len(prefix))
                if not prefix:
                    row.update(status="separation_failed", last_collision=forward.last_failure)
                    continue

            def edge(a: np.ndarray, b: np.ndarray) -> bool:
                if retreat:
                    # Both return trees are strictly clear. No history-dependent
                    # predicate is used in reverse expansion or stitching.
                    initial_history = forward.sample(decode(a), None)
                    return (
                        initial_history is not None and initial_history.clear and forward.path([decode(a), decode(b)])
                    )
                return policy(decode(a), decode(b))

            row["failure_stage"] = "return" if retreat else "search"
            remaining_level = level_end - time.monotonic()
            if remaining_level <= 0:
                raise TimeoutError("return search budget")
            result = plan(
                prefix[-1][indices],
                level_goal[indices],
                scene.robot.limits[indices],
                edge,
                extension=options["extension"],
                max_iterations=options["max_iterations"],
                timeout_s=remaining_level,
                deadline=level_end,
                shortcut_s=0.0,
                seed=options.get("seed"),
                canceled=canceled,
                check_direct=retreat or not np.array_equal(level_goal, goal),
                validate_path=False,
            )
            row.update(status=result.status, return_s=result.search_s)
            if result.status == "success":
                row.pop("failure_stage", None)
            if result.status == "canceled":
                raise InterruptedError("Nominal RRT canceled")
            if not result.path:
                row["failure_stage"] = "return" if retreat else "search"
                continue
            path = prefix[:-1] + [decode(q) for q in result.path]
            if not np.array_equal(level_goal, goal):
                path.append(goal.copy())
        except TimeoutError as error:
            row.update(status="timeout", reason=str(error))
            continue
        finally:
            elapsed = time.monotonic() - level_began
            remaining -= elapsed
            row["search_s"] = elapsed
            report["search_s"] += elapsed
        path, result_report = finish(path, level, len(indices))
        if path:
            return path, result_report
        row["validation_failure"] = result_report.get("last_collision")
    report.update(
        status="no_solution",
        wall_s=time.monotonic() - began,
        collision_queries=scene.queries - before,
        last_collision=forward.last_failure if retreat else policy.last_failure,
    )
    return [], report


def separation_prefix(
    scene: object,
    policy: ForwardSeparation,
    start: np.ndarray,
    goal: np.ndarray,
    indices: np.ndarray,
    options: dict,
    deadline: float,
    canceled: Callable,
) -> list:
    """Bounded forward tree with per-node contact history, followed by clear return."""
    history = policy.sample(start, None)
    if history is None:
        return []
    if history.clear:
        return [start]
    nodes, histories, parents = [start], [history], [-1]
    rng = np.random.default_rng(options.get("seed"))
    for iteration in range(options["max_iterations"]):
        policy.guard()
        target = goal[indices] if iteration % 3 == 0 else rng.uniform(*scene.robot.limits[indices].T)
        index = int(np.argmin(np.sum((np.asarray(nodes)[:, indices] - target) ** 2, axis=1)))
        delta = target - nodes[index][indices]
        length = float(np.linalg.norm(delta))
        if length == 0:
            continue
        q = nodes[index].copy()
        q[indices] += delta * min(1.0, options["extension"] / length)
        updated = policy.edge(nodes[index], q, histories[index])
        if updated is None:
            continue
        nodes.append(q)
        histories.append(updated)
        parents.append(index)
        if updated.clear:
            branch, cursor = [], len(nodes) - 1
            while cursor >= 0:
                branch.append(nodes[cursor])
                cursor = parents[cursor]
            return branch[::-1]
    return []
