"""Simulation endpoint-first radial search, followed by exactly one path attempt."""

import time
from collections.abc import Callable

import numpy as np

from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure
from ada_grasp_ctrl.motion_planning.progress import report_progress
from ada_grasp_ctrl.motion_planning.reduced_space import ReducedSpace
from ada_grasp_ctrl.robot_environment.kinematics import residual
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
    previous = scene.fixed.copy()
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
                    # A nearby endpoint is a hint, not a path or a dense-IK step.
                    # Preserve the original legal candidate as a fallback seed.
                    cached_observation = None
                    if hasattr(scene.robot, "solve_arm_ik"):
                        nearby = goal.copy()
                        diagnostics = {}
                        for side in scene.sides:
                            from ada_grasp_ctrl.robot_environment.model import side_slice

                            arm = side_slice(side, True)
                            trial = nearby.copy()
                            trial[arm] = previous[arm]
                            candidate, diagnostic = scene.robot.solve_arm_ik(trial, side, scene.robot.fk(goal, side))
                            diagnostics[side] = diagnostic
                            if diagnostic["accepted"]:
                                nearby[arm] = candidate[arm]
                        scene.configure(nearby, "pregrasp", source)
                        nearby_observation = scene.query(nearby)
                        if not nearby_observation.forbidden:
                            goal = nearby
                            cached_observation = nearby_observation
                        elif np.array_equal(nearby, goal):
                            cached_observation = nearby_observation
                        row["nearby_ik"] = diagnostics
                    previous = goal.copy()
                    scene.configure(goal, "pregrasp", source)
                    observation = cached_observation if cached_observation is not None else scene.query(goal)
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
    scene.nominal_hierarchy = True
    mapping = ReducedSpace(scene.robot, scene.sides, start)
    goal = mapping.decode(mapping.encode(endpoint))
    scene.configure(start, "approach", source)
    target_poses = {side: scene.robot.fk(endpoint, side) for side in scene.sides}

    def resolve(reached: np.ndarray) -> np.ndarray:
        adopted = endpoint.copy()
        adopted[scene.arm] = reached[scene.arm]
        for side, target in target_poses.items():
            error = residual(scene.robot.fk(adopted, side), target)
            if error["position_m"] > 1e-3 or error["orientation_rad"] > 1e-2:
                raise CandidatePlanningFailure("pregrasp", dict(reason="adopted_pose_residual", side=side, **error))
        return scene.robot.configuration(adopted)

    def connector(reached: np.ndarray) -> bool:
        from ada_grasp_ctrl.motion_planning.placement_collision import EdgePolicy

        adopted = resolve(reached)
        scene.configure(reached, "pregrasp", source)
        try:
            policy = EdgePolicy(
                scene,
                reached,
                adopted,
                full=True,
                resolution=options["resolution"],
                deadline=min(time.monotonic() + 3.0, getattr(scene, "approach_validation_deadline", float("inf"))),
                canceled=canceled,
            )
            return policy(reached, adopted)
        finally:
            scene.configure(start, "approach", source)

    def executable(points: list, deadline: float) -> bool:
        from .placement_execution import check_reference
        from .placement_schedule import planned_stage
        from ada_grasp_ctrl.ros_execution.settings import DEFAULTS

        initial = getattr(scene, "approach_initial_q56", start)
        static = getattr(scene, "approach_static", None)
        if static is None:
            return connector(points[-1])
        cartesian = getattr(scene, "nominal_reference_method", "cartesian") == "cartesian"
        stages = [
            planned_stage(
                scene.sides,
                "above_object",
                [initial, *points],
                0.0,
                dwell=DEFAULTS["settle_time"],
                continuous_motion=cartesian,
                continuous_motion_start=1 if cartesian else 0,
                coupled_motion=True,
            )
        ]
        stages.append(
            planned_stage(
                scene.sides,
                "pregrasp",
                [points[-1], resolve(points[-1])],
                stages[0]["settled_time"],
                dwell=DEFAULTS["settle_time"],
            )
        )
        minimal = dict(
            initial_q56=initial.tolist(),
            active_arms=scene.sides,
            schedule=dict(stages=stages),
            source_object_pose=source.tolist(),
            reference_hz=getattr(scene, "reference_hz", 25),
        )

        def guard() -> bool:
            if canceled():
                raise InterruptedError("Approach reference validation canceled")
            if time.monotonic() >= deadline:
                raise TimeoutError("Approach reference validation deadline")
            return False

        try:
            check_reference(scene.robot, static, minimal, guard, {}, scene=scene)
            guard()
            return True
        except CandidatePlanningFailure as error:
            scene.reference_failure = error.reason
            return False
        finally:
            scene.configure(start, "approach", source)

    scene.approach_endpoint_validator = connector
    scene.nominal_reference_validator = executable
    try:
        path = search(goal, "approach")
        goal = path[-1].copy()
        adopted = resolve(goal)
        scene.configure(goal, "pregrasp", source)
        transition(scene, goal, adopted, options, canceled)
        report.update(
            preselected_q56=endpoint.tolist(),
            selected_q56=adopted.tolist(),
            branch_delta_rad=(adopted[scene.arm] - endpoint[scene.arm]).tolist(),
            connector_length_rad=float(np.linalg.norm(adopted - goal)),
            pose_residuals={
                side: residual(scene.robot.fk(adopted, side), target) for side, target in target_poses.items()
            },
        )
        endpoint = adopted
        report_progress(pregrasp_goal_q56=endpoint.tolist(), endpoint_status="adopted")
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
