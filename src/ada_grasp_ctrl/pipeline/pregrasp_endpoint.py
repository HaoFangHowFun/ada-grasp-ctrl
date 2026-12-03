"""Simulation endpoint-first radial search, followed by exactly one path attempt."""

import time
from collections.abc import Callable

import numpy as np

from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure
from ada_grasp_ctrl.motion_planning.progress import report_progress
from ada_grasp_ctrl.motion_planning.reduced_space import ReducedSpace
from .bimanual_placement import solve_waypoint
from .rrt_placement import transition

OFFSETS_MM = (0, 10, 20, 30, 40, 50)
CLEARANCES_M = (0.002, 0.001, 0.0005)


def select_endpoint(
    scene: object, original: np.ndarray, source: np.ndarray, options: dict, canceled: Callable[[], bool]
) -> tuple[np.ndarray, dict]:
    """Cache IK and distances per offset; rank clearance before retreat distance.

    Only IK, limits and full configuration geometry are queried here. No edge
    search is performed, and original fingers and wrist orientations are retained.
    """
    began, before = time.monotonic(), scene.queries
    wrists = {s: scene.robot.fk(original, s) for s in scene.sides}
    attempts, solutions = [], {}
    scene.hand_object_clearance = CLEARANCES_M[-1]
    for clearance in CLEARANCES_M:
        for offset in OFFSETS_MM:
            if canceled():
                raise InterruptedError("Pregrasp endpoint search canceled")
            report_progress(
                phase="pregrasp_endpoint",
                method="Endpoint IK and signed distance",
                offset_mm=offset,
                clearance_m=clearance,
                endpoint_status="checking",
                active_arms=scene.sides,
                search_dimension=9 * len(scene.sides),
            )
            if offset not in solutions:
                row = dict(offset_mm=offset, status="infeasible")
                attempts.append(row)
                try:
                    goal = original.copy()
                    if offset:
                        poses = {}
                        for side, wrist in wrists.items():
                            direction = wrist[:3, 3] - source[:3, 3]
                            length = float(np.linalg.norm(direction))
                            if length <= np.finfo(float).eps:
                                raise CandidatePlanningFailure("pregrasp_endpoint", "undefined_centroid_direction")
                            poses[side] = wrist.copy()
                            poses[side][:3, 3] += offset / 1000 * direction / length
                        goal, row["ik"] = solve_waypoint(
                            scene.robot,
                            original,
                            poses,
                            canceled,
                            deadline=time.monotonic() + options["timeout_s"],
                            propagate_errors=True,
                        )
                    goal = scene.robot.configuration(goal)
                    scene.configure(goal, "pregrasp", source)
                    observation = scene.query(goal)
                    distances = observation.hand_clearance
                    minimum = min(distances.values(), default=float("inf"))
                    row.update(
                        goal_q56=goal.tolist(), minimum_clearance_m=minimum, last_collision=observation.forbidden
                    )
                    solutions[offset] = (goal, minimum, not observation.forbidden)
                except (CandidatePlanningFailure, TimeoutError) as error:
                    row["reason"] = error.reason if isinstance(error, CandidatePlanningFailure) else str(error)
                    solutions[offset] = (None, 0.0, False)
            goal, minimum, valid = solutions[offset]
            if valid and minimum >= clearance:
                scene.hand_object_clearance = clearance
                report = dict(
                    segment="pregrasp_endpoint",
                    status="success",
                    method="endpoint_first",
                    selected_offset_mm=offset,
                    selected_clearance_m=clearance,
                    selected_q56=goal.tolist(),
                    attempts=attempts,
                    collision_queries=scene.queries - before,
                    wall_s=time.monotonic() - began,
                    search_dimension=9 * len(scene.sides),
                    path_searches=0,
                )
                attempts[list(OFFSETS_MM).index(offset)]["status"] = "selected"
                report_progress(
                    endpoint_status="valid", pregrasp_goal_q56=goal.tolist(), offset_mm=offset, clearance_m=clearance
                )
                return goal.copy(), report
    reason = dict(
        reason="endpoint_infeasible",
        attempts=attempts,
        path_searches=0,
        collision_queries=scene.queries - before,
        wall_s=time.monotonic() - began,
        search_dimension=9 * len(scene.sides),
        clearance_levels_m=CLEARANCES_M,
    )
    report_progress(
        endpoint_status="infeasible", pregrasp_goal_q56=None, last_failure="Pregrasp endpoint infeasible at 0–50 mm"
    )
    raise CandidatePlanningFailure("pregrasp_endpoint", reason)


def approach_to_endpoint(
    scene: object,
    start: np.ndarray,
    original: np.ndarray,
    source: np.ndarray,
    options: dict,
    canceled: Callable[[], bool],
    search: Callable,
) -> tuple:
    """Adopt one valid endpoint; never retry expensive paths across offsets."""
    endpoint, report = select_endpoint(scene, original, source, options, canceled)
    scene.thumb_search = True
    mapping = ReducedSpace(scene.robot, scene.sides, start)
    goal = mapping.decode(mapping.encode(endpoint))
    scene.configure(start, "approach", source)
    try:
        path = search(goal, "approach")
        scene.configure(goal, "pregrasp", source)
        transition(scene, goal, endpoint, options, canceled)
    except CandidatePlanningFailure as error:
        raise CandidatePlanningFailure(
            error.stage,
            dict(
                reason=error.reason,
                pregrasp_endpoint=report,
                selected_offset_mm=report["selected_offset_mm"],
                selected_clearance_m=report["selected_clearance_m"],
                search_dimension=len(mapping.indices),
            ),
        ) from error
    return goal, endpoint, path, report
