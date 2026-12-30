"""Strict offline full-path planning from a captured state and fixed nominal attachment.

This module has no executor, ROS, live observation or physics-stepping dependency.
Its output is a planning artifact, not an accepted hardware transport packet.
"""

from copy import deepcopy
from contextlib import contextmanager
import time
from typing import Callable, Iterator

import numpy as np

from ada_grasp_ctrl.grasp_selection.types import jsonable
from ada_grasp_ctrl.motion_planning.placement_collision import PlanningScene, contacts
from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure
from ada_grasp_ctrl.motion_planning.progress import report_progress, failure_summary
from ada_grasp_ctrl.motion_planning.corner_blend import smooth_checked_path
from ada_grasp_ctrl.placement.target import digest
from ada_grasp_ctrl.robot_environment.kinematics import residual, rigid
from ada_grasp_ctrl.robot_environment.model import side_slice
from ada_grasp_ctrl.ros_execution.settings import DEFAULTS
from .bimanual_placement import interpolate_pose, solve_waypoint
from .placement_schedule import parameters, planned_stage
from .rrt_placement import LIFT_CLEARANCE_M, TRANSPORT_CLEARANCE_M, arm_path, settings, transition

PHASES = (
    "hand_preshape",
    "approach",
    "pregrasp",
    "grasp",
    "squeeze",
    "lift",
    "transport",
    "place",
    "settle",
    "release_1",
    "release_2",
    "retreat",
)
TRANSPORT_BLOCKER = (
    "Existing ROS streams replace reviewed starts with feedback and independently bound joint outputs; "
    "the resulting path is not the collision-checked nominal path. Shared packets also restrict phases "
    "and waypoints to the legacy grasp cycle. Nominal placement artifacts are not executable packets."
)


@contextmanager
def planning_stage(phase: str) -> Iterator[None]:
    """Attribute only explicit search failures and deadlines to a retryable stage."""
    report_progress(phase=phase)
    try:
        yield
    except CandidatePlanningFailure as error:
        raise CandidatePlanningFailure(phase, error.reason) from error
    except TimeoutError as error:
        raise CandidatePlanningFailure(phase, str(error)) from error


def paired_path(
    scene: PlanningScene,
    start: np.ndarray,
    pose: np.ndarray,
    goal: np.ndarray,
    attachments: dict,
    options: dict,
    canceled: Callable[[], bool],
    *,
    continuous: bool = False,
) -> tuple[list[np.ndarray], dict]:
    """Reuse object interpolation and per-arm IK; strictly check executable linear connectors."""
    deadline = time.monotonic() + options["timeout_s"]
    distance = residual(pose, goal)
    count = max(1, int(np.ceil(max(distance["position_m"] / 0.005, distance["orientation_rad"] / 0.03))))
    path, poses = [start.copy()], [pose.copy()]
    diagnostics = []
    if continuous:
        from .paired_cartesian import paired_continuations

        poses = [interpolate_pose(pose, goal, float(u)) for u in np.linspace(0, 1, count + 1)]

        rejected_edges = []

        def edge(index: int, a: np.ndarray, b: np.ndarray) -> bool:
            try:
                check_paired_connectors(
                    scene, [a, b], poses[index : index + 2], attachments, options, canceled, deadline
                )
            except CandidatePlanningFailure as error:
                rejected_edges.append(dict(edge=index, reason=error.reason))
                return False
            return True

        try:
            paths, continuation = paired_continuations(
                scene.robot,
                start,
                lambda u: {s: interpolate_pose(pose, goal, u) @ attachments[s] for s in scene.sides},
                count,
                "carry",
                canceled,
                deadline,
                edge,
            )
        except CandidatePlanningFailure as error:
            raise CandidatePlanningFailure(
                "carry", dict(continuation=error.reason, connectors=rejected_edges)
            ) from error
        path = paths[0]
        diagnostics = continuation["attempts"]
    else:
        for progress in np.linspace(0, 1, count + 1)[1:]:
            target = interpolate_pose(pose, goal, float(progress))
            solved, diagnostic = solve_waypoint(
                scene.robot,
                path[-1],
                {s: target @ attachments[s] for s in scene.sides},
                canceled,
                deadline=deadline,
                propagate_errors=True,
            )
            path.append(solved)
            poses.append(target)
            diagnostics.append(diagnostic)
    maximum, relative_max, checked = check_paired_connectors(
        scene,
        path,
        poses,
        attachments,
        options,
        canceled,
        deadline,
    )
    return path, dict(
        status="success",
        method="object_interpolation_dual_ik",
        ik=diagnostics,
        object_waypoints=[p.tolist() for p in poses],
        sampled_configurations=checked,
        maximum_wrist_residual=maximum,
        maximum_relative_wrist_residual=relative_max,
    )


def check_paired_connectors(
    scene: PlanningScene,
    path: list,
    poses: list,
    attachments: dict,
    options: dict,
    canceled: Callable[[], bool],
    deadline: float,
) -> tuple[dict, dict, int]:
    """Check actual paired linear edges under the existing wrist/relative bounds.

    Args:
        scene: Configured attached-object collision scene for both arms.
        path: Full joint configurations on the executable linear curve.
        poses: Corresponding world object poses.
        attachments: Fixed object-to-wrist transforms for both sides.
        options: Existing joint sampling resolution.
        canceled: Owner cancellation callback.
        deadline: Shared absolute planning deadline.

    Returns:
        Maximum wrist error, relative-wrist error and checked sample count.

    Raises:
        CandidatePlanningFailure: A collision or either residual bound is violated.
        InterruptedError: Canceled by the owner.
        TimeoutError: The shared planning deadline expires.
    """
    maximum = dict(position_m=0.0, orientation_rad=0.0)
    relative_max = maximum.copy()
    expected_relative = np.linalg.solve(attachments["left"], attachments["right"])
    checked = 0
    try:
        for index, (a, b) in enumerate(zip(path, path[1:])):
            samples = max(2, int(np.ceil(np.max(np.abs(b[scene.arm] - a[scene.arm])) / options["resolution"])) + 1)
            for alpha in np.linspace(0, 1, samples):
                if canceled():
                    raise InterruptedError("Nominal paired carry canceled")
                if time.monotonic() >= deadline:
                    raise TimeoutError("Nominal paired carry validation deadline")
                q = scene.robot.configuration(a + alpha * (b - a))
                target = interpolate_pose(poses[index], poses[index + 1], float(alpha))
                scene.object_path_pose = target
                observed = scene.query(q)
                if observed.forbidden:
                    raise CandidatePlanningFailure("carry", f"Nominal paired carry collision: {observed.forbidden}")
                wrists = {s: scene.robot.fk(q, s) for s in scene.sides}
                for side in scene.sides:
                    errors = residual(wrists[side], target @ attachments[side])
                    maximum = {k: max(maximum[k], errors[k]) for k in maximum}
                errors = residual(np.linalg.solve(wrists["left"], wrists["right"]), expected_relative)
                relative_max = {k: max(relative_max[k], errors[k]) for k in relative_max}
                checked += 1
        # Existing paired planner residual bounds, promoted from warnings to failure.
        if any(e["position_m"] > 0.001 or e["orientation_rad"] > 0.01 for e in (maximum, relative_max)):
            raise CandidatePlanningFailure(
                "carry", f"Nominal paired reference drift: {maximum}; relative: {relative_max}"
            )
    finally:
        scene.object_path_pose = None
    return maximum, relative_max, checked


def default_approach_path(
    scene: PlanningScene,
    start: np.ndarray,
    pregrasp: np.ndarray,
    source: np.ndarray,
    options: dict,
    canceled: Callable[[], bool],
    search: Callable[[np.ndarray, str], list],
    *,
    resolve_pregrasp: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, list, dict]:
    """Find a checked default-hand approach and joint-linear Pregrasp connector.

    Args:
        scene: Full robot/object collision scene, with hardware Approach policy enabled.
        start: Checked default-hand state at the captured arm position.
        pregrasp: Immutable selected endpoint, already checked under Pregrasp policy.
        source: Observed object frame, whose origin is the point-cloud centroid.
        options: Existing IK/search and transition validation settings.
        canceled: Cancellation callback; cancellation always propagates.
        search: Checked arm-only search from the configured scene start.
        resolve_pregrasp: Simulation-only forward endpoint adoption, when supplied.

    Returns:
        Default-hand goal, checked Approach path, and all bounded offset attempts.

    Raises:
        CandidatePlanningFailure: No complete connection exists at 0 through 50 mm.
        InterruptedError: Planning was canceled.
        ValueError: An input or solver contract is invalid.
    """
    base = start.copy()
    base[scene.arm] = pregrasp[scene.arm]
    wrists = {side: scene.robot.fk(pregrasp, side) for side in scene.sides}
    previous = base.copy()
    attempts = []
    for offset_mm in range(0, 51, 10):
        if canceled():
            raise InterruptedError("Default Approach canceled")
        report_progress(phase="approach", offset_mm=offset_mm, method="Approach goal IK")
        attempt = dict(offset_mm=offset_mm)
        attempts.append(attempt)
        try:
            goal = base.copy()
            if offset_mm:
                poses = {}
                for side, wrist in wrists.items():
                    direction = wrist[:3, 3] - source[:3, 3]
                    length = float(np.linalg.norm(direction))
                    if length <= np.finfo(float).eps:
                        raise CandidatePlanningFailure("approach", f"{side}: undefined outward centroid direction")
                    poses[side] = wrist.copy()
                    poses[side][:3, 3] += (offset_mm / 1000) * direction / length
                goal, attempt["ik"] = solve_waypoint(
                    scene.robot,
                    previous,
                    poses,
                    canceled,
                    deadline=time.monotonic() + options["timeout_s"],
                    propagate_errors=True,
                )
                previous = goal.copy()
            attempt["goal_q56"] = goal.tolist()
            if resolve_pregrasp is not None:
                # Adopt the forward IK branch before validating its actual connector.
                scene.configure(start, "approach", source)
                path = search(goal, "approach")
                goal = path[-1].copy()
                connected = resolve_pregrasp(goal)
                attempt["resolved_pregrasp_q56"] = connected.tolist()
                attempt["goal_q56"] = goal.tolist()
            else:
                connected = pregrasp
            # Check both hands together, including the complete finger/arm connector.
            scene.configure(goal, "pregrasp", source)
            with planning_stage("pregrasp_connector"):
                report_progress(method="Connector collision checks", budget_s=options["timeout_s"])
                transition(scene, goal, connected, options, canceled)
            if resolve_pregrasp is None:
                scene.configure(start, "approach", source)
                path = search(goal, "approach")
        except (CandidatePlanningFailure, TimeoutError) as error:
            report_progress(
                last_failure=failure_summary(error.reason if isinstance(error, CandidatePlanningFailure) else error)
            )
            attempt.update(
                status="failed",
                stage=error.stage if isinstance(error, CandidatePlanningFailure) else "approach_ik",
                reason=error.reason if isinstance(error, CandidatePlanningFailure) else str(error),
            )
            continue
        attempt["status"] = "success"
        return (
            goal,
            path,
            dict(
                segment="default_approach_goal",
                status="success",
                method="centroid_radial_retreat",
                step_mm=10,
                maximum_offset_mm=50,
                selected_offset_mm=offset_mm,
                attempts=attempts,
            ),
        )
    raise CandidatePlanningFailure("approach", dict(reason="default_retreat_exhausted", attempts=attempts))


def checked_arm_path(
    scene: PlanningScene, goal: np.ndarray, phase: str, options: dict, canceled: Callable[[], bool]
) -> tuple[list, dict, float | None]:
    """Reuse nominal hardware search and checked smoothing with frozen joints."""
    radius = None
    path, report = arm_path(scene, goal, options, canceled, time.monotonic(), direct_only=phase == "place")
    if report["status"] == "canceled" or canceled():
        raise InterruptedError("Nominal placement planning canceled")
    if report["status"] != "success" or not path:
        raise CandidatePlanningFailure(phase, report)
    frozen = np.ones(56, dtype=bool)
    frozen[scene.arm] = False
    if not np.array_equal(path[-1], goal) or any(
        not np.array_equal(point[frozen], scene.fixed[frozen]) for point in path
    ):
        raise ValueError("Arm path changed its selected endpoint or frozen joints")
    if phase in ("approach", "retreat"):
        path, radius, blend = smooth_checked_path(scene, path, options, canceled)
        report["corner_blend"] = blend
    return path, report, radius


def plan_retreat(
    scene: PlanningScene,
    start: np.ndarray,
    initial: np.ndarray,
    destination: np.ndarray,
    options: dict,
    canceled: Callable[[], bool],
) -> tuple[list, dict, float | None]:
    """Return to captured arm joints under the hardware static-object separation policy."""
    scene.configure(start, "grasp", destination)
    pairs = set(contacts(scene.query(start).hand))
    scene.configure(start, "retreat", destination, allowed_pairs=pairs)
    goal = start.copy()
    goal[scene.arm] = initial[scene.arm]
    return checked_arm_path(scene, goal, "retreat", options, canceled)


def plan_nominal(
    scene: PlanningScene,
    selected: dict,
    target: dict,
    source_pose: object,
    initial: object,
    config: dict,
    *,
    canceled: Callable[[], bool] = lambda: False,
) -> dict:
    """Pre-plan one endpoint branch; failures return no partial artifact.

    Args:
        scene: Existing collision checker over the captured hull and calibrated robot/table.
        selected: Existing endpoint selector winner, including its accepted placement endpoint.
        target: Confirmed revision-bound nominal placement target.
        source_pose: Immutable centroid frame of the original observation.
        initial: Captured canonical 56-joint configuration.
        config: Pipeline settings, including optional hardware_placement.clearance_m.
        canceled: Existing owner cancellation callback.

    Returns:
        Complete nominal preview/export artifact, explicitly ineligible for ROS execution.

    Raises:
        CandidatePlanningFailure: On checked motion/IK failure or an exhausted deadline.
        ValueError: On malformed state, configuration or changed target identity.
        InterruptedError: On cancellation.
    """
    robot, sides = scene.robot, scene.sides
    if selected["required_arms"] != sides or sides not in (["left"], ["right"], ["left", "right"]):
        raise ValueError("Selected candidate active arms differ from planning scene")
    place = selected["placement"]
    if not place["accepted"] or any(place[k] != target[k] for k in ("target_revision", "target_sha256")):
        raise ValueError("Selected placement endpoint differs from confirmed target")
    if digest({k: v for k, v in target.items() if k != "target_sha256"}) != target["target_sha256"]:
        raise ValueError("Confirmed target identity changed")
    initial = robot.configuration(initial)
    source = rigid(source_pose)
    expected_source = np.eye(4)
    expected_source[:3, 3] = target["original_centroid_world_m"]
    if not np.array_equal(source, expected_source):
        raise ValueError("Source frame differs from the immutable observation centroid")
    destination = rigid(target["Delta_T"]) @ source
    options, values = settings(config), parameters(config.get("simulation", {}).get("placement", {}))
    clearance = config.get("hardware_placement", {}).get("clearance_m")
    if clearance is not None and (
        isinstance(clearance, bool)
        or not isinstance(clearance, (int, float))
        or not np.isfinite(clearance)
        or clearance < LIFT_CLEARANCE_M
    ):
        raise ValueError(f"hardware_placement.clearance_m must be finite and >= {LIFT_CLEARANCE_M} m")
    lift_clearance = LIFT_CLEARANCE_M if clearance is None else float(clearance)
    endpoints = {p: robot.configuration(selected["stages"][p]["q56"]) for p in ("pregrasp", "grasp", "squeeze")}
    passive = np.ones(56, dtype=bool)
    for side in sides:
        passive[side_slice(side)] = False
    if any(not np.array_equal(q[passive], initial[passive]) for q in endpoints.values()):
        raise ValueError("Selected endpoint changed inactive joints")
    if not np.array_equal(endpoints["squeeze"], place["source_held_q56"]):
        raise ValueError("Placement endpoint did not use the selected Squeeze state")
    fingers = np.concatenate([np.arange(56)[side_slice(s)][6:] for s in sides])
    stages, reports = [], []
    cursor = 0.0
    rounded = {}

    def append(phase: str, path: list, *, object_start: np.ndarray, object_end: np.ndarray, **timing: float) -> None:
        nonlocal cursor
        if canceled():
            raise InterruptedError("Nominal placement planning canceled")
        stage = planned_stage(sides, phase, path, cursor, **timing)
        if phase in rounded:
            stage["rounding_radius_rad"] = rounded[phase]
        stage.update(
            nominal_object_start=object_start.tolist(),
            nominal_object_end=object_end.tolist(),
            object_attached=phase in ("lift", "reorient", "transport", "place", "settle"),
        )
        cursor = stage["settled_time"]
        stages.append(stage)

    def searched(goal: np.ndarray, phase: str) -> list:
        path, report, radius = checked_arm_path(scene, goal, phase, options, canceled)
        if radius is not None:
            rounded[phase] = radius
        reports.append(dict(segment=phase, **report))
        return path

    def checked_transition(start: np.ndarray, goal: np.ndarray, phase: str) -> set:
        began, before = time.monotonic(), scene.queries
        with planning_stage(phase):
            pairs = transition(scene, start, goal, options, canceled)
        reports.append(
            dict(
                segment=phase,
                status="success",
                method="sampled_transition",
                wall_s=time.monotonic() - began,
                collision_queries=scene.queries - before,
            )
        )
        return pairs

    scene.pregrasp_approach = True
    scene.configure(endpoints["pregrasp"], "pregrasp", source)
    observed = scene.query(endpoints["pregrasp"])
    if observed.forbidden:
        raise CandidatePlanningFailure("pregrasp", dict(reason="invalid_endpoint", contacts=observed.forbidden))
    simplified = config.get("simplified", False)
    if simplified:
        q = endpoints["pregrasp"].copy()
    else:
        q = initial.copy()
        preshape = q.copy()
        preshape[fingers] = 0.0
        scene.configure(q, "pregrasp", source)
        checked_transition(q, preshape, "hand_preshape")
        append("hand_preshape", [q, preshape], object_start=source, object_end=source)
        q = preshape
        approach, path, approach_report = default_approach_path(
            scene, q, endpoints["pregrasp"], source, options, canceled, searched
        )
        reports.append(approach_report)
        append(
            "approach",
            path,
            object_start=source,
            object_end=source,
        )
        q = approach
    pairs = set()
    for phase in ("pregrasp", "grasp", "squeeze"):
        scene.configure(q, phase, source)
        pairs = checked_transition(q, endpoints[phase], phase)
        append(
            phase,
            [q, endpoints[phase]],
            object_start=source,
            object_end=source,
            dwell=DEFAULTS["settle_time"],
        )
        q = endpoints[phase]
    # Nominal FK attachment does not assert observed contact or grasp retention.
    attachments = {s: np.linalg.solve(source, robot.fk(q, s)) for s in sides}
    hand_object = np.linalg.solve(attachments[sides[0]], np.eye(4))
    scene.configure(q, "squeeze", source)
    pairs.update(contacts(scene.query(q).hand))
    plane = np.asarray(target["table_plane_world"])
    scene.query(q)
    lift = scene.clearance_pose(scene.data, plane, lift_clearance, pose=source)
    preplace = scene.clearance_pose(scene.data, plane, lift_clearance, pose=destination)
    pose = source
    carry = [("lift", lift)]
    if simplified or not np.allclose(lift[:3, :3], destination[:3, :3], rtol=0, atol=1e-12):
        rotation = lift.copy()
        rotation[:3, :3] = destination[:3, :3]
        carry.append(("reorient", scene.clearance_pose(scene.data, plane, lift_clearance, pose=rotation)))
    carry.extend([("transport", preplace), ("place", destination)])
    for phase, goal_pose in carry:
        margin = TRANSPORT_CLEARANCE_M if phase in ("reorient", "transport") else 0.0
        scene.configure(
            q,
            "carry",
            pose,
            attachment=hand_object,
            allowed_pairs=pairs,
            table_plane=plane if margin else None,
            table_clearance=margin,
            object_table_clearance=float(clearance) if clearance is not None and margin else 0.0,
        )
        if len(sides) == 2:
            with planning_stage(phase):
                path, record = paired_path(scene, q, pose, goal_pose, attachments, options, canceled)
            reports.append(dict(segment=phase, **record))
        else:
            began = time.monotonic()
            seed = q.copy()
            if phase == "transport":
                seed[scene.arm] = np.asarray(place["q56"])[scene.arm]
            with planning_stage(phase):
                goal, diagnostic = robot.solve_arm_ik(seed, sides[0], goal_pose @ attachments[sides[0]])
            if canceled():
                raise InterruptedError("Nominal placement planning canceled")
            goal = robot.configuration(goal)
            if not diagnostic["accepted"]:
                raise CandidatePlanningFailure(phase, f"rejected nominal IK: {diagnostic}")
            if time.monotonic() >= began + options["timeout_s"]:
                raise CandidatePlanningFailure(phase, "nominal IK deadline")
            fixed = np.ones(56, dtype=bool)
            fixed[scene.arm] = False
            if not np.array_equal(goal[fixed], q[fixed]):
                raise ValueError("Carry IK changed held fingers or inactive joints")
            path, record = arm_path(scene, goal, options, canceled, began, direct_only=phase == "place")
            if record["status"] == "canceled" or canceled():
                raise InterruptedError("Nominal placement planning canceled")
            if record["status"] != "success" or not path:
                raise CandidatePlanningFailure(phase, record)
            reports.append(dict(segment=phase, ik=diagnostic, **record))
        append(
            phase,
            path,
            object_start=pose,
            object_end=goal_pose,
            dwell=DEFAULTS["settle_time"] if phase != "place" else 0.0,
        )
        if len(sides) == 2:
            stages[-1]["object_waypoints"] = record["object_waypoints"]
        q, pose = path[-1], goal_pose
    scene.configure(q, "settle", destination, allowed_pairs=pairs)
    checked_transition(q, q, "settle")
    append("settle", [q, q], object_start=pose, object_end=pose, fixed_duration=values["settle_s"])
    for phase, endpoint in (("release_1", "grasp"), ("release_2", None)):
        goal = q.copy()
        # Sharpa's default target is zero for all 22 joints of each active hand.
        goal[fingers] = endpoints[endpoint][fingers] if endpoint is not None else 0.0
        scene.configure(q, "release", destination)
        checked_transition(q, goal, phase)
        append(phase, [q, goal], object_start=pose, object_end=pose, fixed_duration=values[phase + "_s"])
        if phase == "release_2":
            stages[-1]["hand_arrival_required"] = True
        q = goal
    if simplified:
        append("post_release_observation", [q, q], object_start=pose, object_end=pose, fixed_duration=2.0)
    else:
        path, report, radius = plan_retreat(scene, q, initial, destination, options, canceled)
        reports.append(dict(segment="retreat", **report))
        if radius is not None:
            rounded["retreat"] = radius
        append("retreat", path, object_start=pose, object_end=pose)
    result = jsonable(
        dict(
            schema_version=1,
            kind="ada_nominal_hardware_placement_preview",
            environment="hardware",
            execution_ready=False,
            hardware_ready=False,
            transport_blocker=TRANSPORT_BLOCKER,
            candidate_id=selected["candidate_id"],
            seed_index=selected.get("seed_index"),
            active_arms=sides,
            effort=selected["effort"],
            initial_q56=endpoints["pregrasp"] if simplified else initial,
            full_joint_names=list(robot.joint_names),
            target=deepcopy(target),
            source_object_pose=source,
            target_object_pose=destination,
            attachments=attachments,
            attachment_convention="T_object_hand; fixed at planned Squeeze FK",
            nominal_endpoints=endpoints,
            planner_settings=options,
            clearance_settings=dict(
                lift_and_preplace_m=lift_clearance,
                transport_object_min_m=float(clearance) if clearance is not None else TRANSPORT_CLEARANCE_M,
                transport_robot_min_m=TRANSPORT_CLEARANCE_M,
            ),
            planning_reports=reports,
            pending_segments=[],
            execution_phases=[stage["phase"] for stage in stages],
            schedule=dict(active_arms=sides, stages=stages, end_time=cursor),
            object_pose_semantics="nominal/predicted; never measured",
            physical_validation=False,
        )
    )
    if simplified:
        result.update(pipeline_mode="simplified", selector_initial_q56=initial.tolist())
    result["plan_sha256"] = digest(result)
    return result


def connect_manual_start(scene: PlanningScene, intent: dict, measured: object, canceled: Callable[[], bool]) -> dict:
    """Join a measured start to the fixed Pregrasp without reselecting or changing the manipulation."""
    if intent.get("pipeline_mode") != "simplified" or intent["schedule"]["stages"][0]["phase"] != "pregrasp":
        raise ValueError("Expected a simplified Pregrasp preview")
    if digest({k: v for k, v in intent.items() if k != "plan_sha256"}) != intent["plan_sha256"]:
        raise ValueError("Manipulation preview changed; replan the target")
    start = scene.robot.configuration(measured)
    goal = scene.robot.configuration(intent["initial_q56"])
    plan = deepcopy(intent)
    stages = plan["schedule"]["stages"]
    for side in {"left", "right"} - set(scene.sides):
        passive = side_slice(side)
        if not np.array_equal(start[passive], goal[passive]):
            from .mpc_handoff import check_single_placement_stages

            # The packet commands only active waypoints. Record the new stationary
            # geometry and prove those same waypoints valid before reusing them.
            goal[passive] = start[passive]
            try:
                checks = check_single_placement_stages(
                    scene, intent, scene.sides[0], goal, stages, intent["planner_settings"], canceled
                )
            except (ValueError, TimeoutError) as error:
                raise ValueError(
                    f"Inactive robot invalidates saved manipulation; recapture and replan: {error}"
                ) from error
            for stage in stages:
                stage["fixed_q56"][passive] = start[passive].tolist()
            plan["planning_reports"].append(dict(segment="inactive_state_refresh", checks=checks))
    source = np.array(intent["source_object_pose"])
    options = intent["planner_settings"]
    scene.pregrasp_approach = True
    scene.configure(start, "pregrasp", source)
    preshape = start.copy()
    for side in scene.sides:
        preshape[side_slice(side)][6:] = 0
    transition(scene, start, preshape, options, canceled)
    scene.configure(preshape, "pregrasp", source)
    try:
        transition(scene, preshape, goal, options, canceled)
        path = [preshape, goal]
        report = dict(method="checked_linear")
    except (CandidatePlanningFailure, TimeoutError) as direct_error:
        # Search only CRX joints with the checked preshape held fixed.
        arm_goal = preshape.copy()
        arm_goal[scene.arm] = goal[scene.arm]
        path, report, _ = checked_arm_path(scene, arm_goal, "short_approach", options, canceled)
        scene.configure(arm_goal, "pregrasp", source)
        transition(scene, arm_goal, goal, options, canceled)
        path = [*path, goal]
        report["direct_failure"] = str(direct_error)
    prefix = []
    offset = 0.0
    for phase, points in (("hand_preshape", [start, preshape]), ("short_approach", path)):
        stage = planned_stage(scene.sides, phase, points, offset)
        stage.update(nominal_object_start=source.tolist(), nominal_object_end=source.tolist(), object_attached=False)
        prefix.append(stage)
        offset = stage["settled_time"]
    for stage in stages:
        for key in ("stage_start_time", "stage_end_time", "settled_time"):
            stage[key] += offset
    stages[:0] = prefix
    plan["schedule"].update(end_time=stages[-1]["settled_time"], pipeline_mode="simplified")
    plan.update(initial_q56=start.tolist(), execution_phases=[s["phase"] for s in stages])
    plan["planning_reports"].append(dict(segment="short_approach", **report))
    del plan["plan_sha256"]
    plan["plan_sha256"] = digest(plan)
    return plan


def preview_nominal(plan: dict, robot: object, progress: float) -> tuple[np.ndarray, np.ndarray]:
    """Scrub the complete checked path and its nominal object pose using existing interpolation."""
    from .simulation_plan import preview_stage, reference

    if plan.get("kind") != "ada_nominal_hardware_placement_preview" or (
        digest({k: v for k, v in plan.items() if k != "plan_sha256"}) != plan.get("plan_sha256")
    ):
        raise ValueError("Nominal preview plan identity changed")
    if not np.isfinite(progress) or not 0 <= progress <= 100:
        raise ValueError("Preview progress must be finite and within 0..100")
    stage, elapsed = preview_stage(plan, progress)
    q = reference(plan, stage, elapsed)
    if "object_waypoints" in stage:
        cursor = max(0.0, elapsed)
        poses = stage["object_waypoints"]
        for index, duration in enumerate(stage["segment_durations_s"]):
            if cursor <= duration:
                return q, interpolate_pose(np.array(poses[index]), np.array(poses[index + 1]), cursor / duration)
            cursor -= duration
        return q, np.array(poses[-1])
    if stage["object_attached"]:
        side = plan["active_arms"][0]
        return q, robot.fk(q, side) @ np.linalg.solve(np.array(plan["attachments"][side]), np.eye(4))
    return q, np.array(stage["nominal_object_end"])
