"""Strict offline full-path planning from a captured state and fixed nominal attachment.

This module has no executor, ROS, live observation or physics-stepping dependency.
Its output is a planning artifact, not an accepted hardware transport packet.
"""

from copy import deepcopy
import time
from typing import Callable

import numpy as np

from ada_grasp_ctrl.grasp_selection.types import jsonable
from ada_grasp_ctrl.motion_planning.placement_collision import PlanningScene, contacts
from ada_grasp_ctrl.motion_planning.corner_blend import smooth_checked_path
from ada_grasp_ctrl.placement.target import digest
from ada_grasp_ctrl.robot_environment.kinematics import residual, rigid
from ada_grasp_ctrl.robot_environment.model import side_slice
from ada_grasp_ctrl.ros_execution.settings import DEFAULTS
from .bimanual_placement import interpolate_pose, solve_waypoint
from .placement_schedule import parameters, planned_stage
from .rrt_placement import LIFT_CLEARANCE_M, TRANSPORT_CLEARANCE_M, arm_path, settings, transition

PHASES = (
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


def paired_path(
    scene: PlanningScene,
    start: np.ndarray,
    pose: np.ndarray,
    goal: np.ndarray,
    attachments: dict,
    options: dict,
    canceled: Callable[[], bool],
) -> tuple[list[np.ndarray], dict]:
    """Reuse object interpolation and per-arm IK; strictly check executable linear connectors."""
    deadline = time.monotonic() + options["timeout_s"]
    distance = residual(pose, goal)
    count = max(1, int(np.ceil(max(distance["position_m"] / 0.005, distance["orientation_rad"] / 0.03))))
    path, poses = [start.copy()], [pose.copy()]
    diagnostics = []
    for progress in np.linspace(0, 1, count + 1)[1:]:
        target = interpolate_pose(pose, goal, float(progress))
        solved, diagnostic = solve_waypoint(
            scene.robot,
            path[-1],
            {s: target @ attachments[s] for s in scene.sides},
            canceled,
            deadline=deadline,
        )
        path.append(solved)
        poses.append(target)
        diagnostics.append(diagnostic)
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
                    raise ValueError(f"Nominal paired carry collision: {observed.forbidden}")
                wrists = {s: scene.robot.fk(q, s) for s in scene.sides}
                for side in scene.sides:
                    errors = residual(wrists[side], target @ attachments[side])
                    maximum = {k: max(maximum[k], errors[k]) for k in maximum}
                errors = residual(np.linalg.solve(wrists["left"], wrists["right"]), expected_relative)
                relative_max = {k: max(relative_max[k], errors[k]) for k in relative_max}
                checked += 1
        # Existing paired planner residual bounds, promoted from warnings to failure.
        if any(e["position_m"] > 0.001 or e["orientation_rad"] > 0.01 for e in (maximum, relative_max)):
            raise ValueError(f"Nominal paired reference drift: {maximum}; relative: {relative_max}")
    finally:
        scene.object_path_pose = None
    return path, dict(
        status="success",
        method="object_interpolation_dual_ik",
        ik=diagnostics,
        object_waypoints=[p.tolist() for p in poses],
        sampled_configurations=checked,
        maximum_wrist_residual=maximum,
        maximum_relative_wrist_residual=relative_max,
    )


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
    """Pre-plan the selected candidate exactly once; failures return no partial artifact.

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
        ValueError: On target identity, IK, collision or joint-limit failure.
        TimeoutError: On an exhausted planner deadline.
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
            object_attached=phase in ("lift", "transport", "place", "settle"),
        )
        cursor = stage["settled_time"]
        stages.append(stage)

    def searched(goal: np.ndarray, phase: str) -> list:
        path, report = arm_path(scene, goal, options, canceled, time.monotonic(), direct_only=phase == "place")
        if report["status"] != "success" or not path:
            raise ValueError(f"{phase}: {report}; no fallback or candidate retry")
        if phase in ("approach", "retreat"):
            path, radius, blend = smooth_checked_path(scene, path, options, canceled)
            report["corner_blend"] = blend
            if radius is not None:
                rounded[phase] = radius
        reports.append(dict(segment=phase, **report))
        return path

    q = initial.copy()
    approach = q.copy()
    approach[scene.arm] = endpoints["pregrasp"][scene.arm]
    scene.configure(q, "approach", source)
    append(
        "approach",
        searched(approach, "approach"),
        object_start=source,
        object_end=source,
        dwell=DEFAULTS["settle_time"],
    )
    q = approach
    pairs = set()
    for phase in ("pregrasp", "grasp", "squeeze"):
        scene.configure(q, phase, source)
        pairs = transition(scene, q, endpoints[phase], options, canceled)
        append(phase, [q, endpoints[phase]], object_start=source, object_end=source, dwell=DEFAULTS["settle_time"])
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
    for phase, goal_pose in (("lift", lift), ("transport", preplace), ("place", destination)):
        margin = TRANSPORT_CLEARANCE_M if phase == "transport" else 0.0
        scene.configure(
            q,
            "carry",
            pose,
            attachment=hand_object,
            allowed_pairs=pairs,
            table_plane=plane if margin else None,
            table_clearance=margin,
            object_table_clearance=float(clearance) if clearance is not None and phase == "transport" else 0.0,
        )
        if len(sides) == 2:
            path, record = paired_path(scene, q, pose, goal_pose, attachments, options, canceled)
            reports.append(dict(segment=phase, **record))
        else:
            began = time.monotonic()
            seed = q.copy()
            if phase == "transport":
                seed[scene.arm] = np.asarray(place["q56"])[scene.arm]
            goal, diagnostic = robot.solve_arm_ik(seed, sides[0], goal_pose @ attachments[sides[0]])
            goal = robot.configuration(goal)
            if not diagnostic["accepted"]:
                raise ValueError(f"{phase}: rejected nominal IK: {diagnostic}")
            if time.monotonic() >= began + options["timeout_s"]:
                raise TimeoutError(f"{phase}: nominal IK deadline")
            fixed = np.ones(56, dtype=bool)
            fixed[scene.arm] = False
            if not np.array_equal(goal[fixed], q[fixed]):
                raise ValueError("Carry IK changed held fingers or inactive joints")
            path, record = arm_path(scene, goal, options, canceled, began, direct_only=phase == "place")
            if record["status"] != "success" or not path:
                raise ValueError(f"{phase}: {record}; no fallback")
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
    transition(scene, q, q, options, canceled)
    append("settle", [q, q], object_start=pose, object_end=pose, fixed_duration=values["settle_s"])
    for phase, endpoint in (("release_1", "grasp"), ("release_2", None)):
        goal = q.copy()
        # Sharpa's default target is zero for all 22 joints of each active hand.
        goal[fingers] = endpoints[endpoint][fingers] if endpoint is not None else 0.0
        scene.configure(q, "release", destination)
        transition(scene, q, goal, options, canceled)
        append(phase, [q, goal], object_start=pose, object_end=pose, fixed_duration=values[phase + "_s"])
        if phase == "release_2":
            stages[-1]["hand_arrival_required"] = True
        q = goal
    scene.configure(q, "grasp", destination)
    pairs = set(contacts(scene.query(q).hand))
    scene.configure(q, "retreat", destination, allowed_pairs=pairs)
    goal = q.copy()
    goal[scene.arm] = initial[scene.arm]
    append("retreat", searched(goal, "retreat"), object_start=pose, object_end=pose)
    result = jsonable(
        dict(
            schema_version=1,
            kind="ada_nominal_hardware_placement_preview",
            environment="hardware",
            execution_ready=False,
            hardware_ready=False,
            transport_blocker=TRANSPORT_BLOCKER,
            candidate_id=selected["candidate_id"],
            active_arms=sides,
            effort=selected["effort"],
            initial_q56=initial,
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
            execution_phases=list(PHASES),
            schedule=dict(active_arms=sides, stages=stages, end_time=cursor),
            object_pose_semantics="nominal/predicted; never measured",
            physical_validation=False,
        )
    )
    result["plan_sha256"] = digest(result)
    return result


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
