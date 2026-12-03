"""Retreat-only runtime planning using the nominal observation and retained policies."""

from copy import deepcopy
from pathlib import Path
import time

import numpy as np

from ada_grasp_ctrl.robot_environment.model import side_slice
from .mpc_handoff import check_retreat
from .nominal_placement import plan_retreat
from .placement_schedule import planned_stage
from .rrt_placement import transition


def runtime_retreat(
    scene: object,
    measured: np.ndarray,
    commanded: np.ndarray,
    initial: np.ndarray,
    destination: np.ndarray,
    options: dict,
    canceled: object,
    *,
    packet: dict | None = None,
    limits: dict | None = None,
) -> tuple[dict, dict]:
    """Plan active measured arm joints, reconcile the command boundary, and check execution.

    Fixed fingers hold their existing release command. Nominal searchable thumbs
    start and finish at the measured Release-completed values. Reconciliation is
    checked under the release policy before constructing that planning copy.
    No geometry comes from physical object truth and no unchecked fallback exists.
    """
    from ada_grasp_ctrl.motion_planning.placement_collision import contacts

    began = time.monotonic()
    robot, sides = scene.robot, scene.sides
    side = sides[0]
    block = np.concatenate([np.arange(56)[side_slice(s)] for s in sides])
    fingers = np.concatenate([np.arange(56)[side_slice(s)][6:] for s in sides])
    measured, commanded, initial = map(robot.configuration, (measured, commanded, initial))
    start = measured.copy()
    start[fingers] = commanded[fingers]
    if getattr(scene, "thumb_search", False):
        from ada_grasp_ctrl.motion_planning.reduced_space import ReducedSpace

        thumbs = ReducedSpace(robot, sides, measured).thumb
        start[thumbs] = measured[thumbs]
    scene.configure(measured, "grasp", destination)
    pairs = set(contacts(scene.query(measured).hand))
    scene.configure(measured, "release", destination, allowed_pairs=pairs)
    if not np.array_equal(measured, start):
        transition(scene, measured, start, options, canceled)
    connected = time.monotonic()
    path, report, radius = plan_retreat(scene, start, initial, destination, options, canceled)

    planned = time.monotonic()
    # Retain the checked measured arm as the first waypoint. The actual stream
    # starts from its last bounded command, never from uncommanded feedback.
    command_start = commanded.copy()
    execution = []
    for point in path:
        q = commanded.copy()
        q[block] = point[block]
        execution.append(q)
    if not np.array_equal(command_start, execution[0]):
        execution.insert(0, command_start)
    stage = planned_stage(sides, "retreat", execution, 0.0)
    stage["completion"] = "arrival"
    if packet is not None:
        from ada_grasp_ctrl.ros_execution.trajectory import retime_stages, verify_samples

        if radius is not None:
            stage["rounding_radius_rad"] = radius
        # Use the intersection of the project and observed bounds for timing;
        # verify the result under each original model as well.
        block = side_slice(side)
        combined = deepcopy(limits)
        for key, combine in (("lower", np.maximum), ("upper", np.minimum), ("velocity", np.minimum)):
            combined[side][key] = combine(limits[side][key], packet["model_limits"][side][key]).tolist()
        source = dict(active_arms=[side], stages=[stage], policies_by_arm=packet["schedule"]["policies_by_arm"])
        starts = {side: command_start[block].tolist()}
        timed = retime_stages(
            source, starts, combined, task="placement", speed_scale=packet["schedule"].get("speed_scale", 1.0)
        )
        for model in (limits, packet["model_limits"]):
            verify_samples(timed, starts, model)
        stage = timed["stages"][0]
    retimed = time.monotonic()
    # Validate the *executed* connection and path with both passive geometries,
    # retaining whole-path initial-contact separation and exact command bounds.
    for passive in (measured, commanded):
        boundary = passive.copy()
        boundary[block] = command_start[block]
        scene.configure(boundary, "grasp", destination)
        pairs = set(contacts(scene.query(boundary).hand))
        scene.configure(boundary, "retreat", destination, allowed_pairs=pairs)
        check_retreat(scene, stage, boundary, sides, options, canceled)
    finished = time.monotonic()
    report.update(
        measured_start_q56=measured.tolist(),
        planning_start_q56=start.tolist(),
        commanded_start_q56=command_start.tolist(),
        goal_q56=execution[-1].tolist(),
        planning_goal_q56=path[-1].tolist(),
        thumb_endpoint_source="measured_release_completed" if getattr(scene, "thumb_search", False) else None,
        path_q56=[q.tolist() for q in path],
        execution_path_q56=[q.tolist() for q in execution],
        object_pose=destination.tolist(),
        attachment="static_nominal_placed_object",
        object_pose_uncertainty="Observation-based nominal placement; actual released object pose is unobserved",
        timing_s=dict(
            measured_reconciliation=connected - began,
            planning=planned - connected,
            retiming=retimed - planned,
            execution_validation=finished - retimed,
            total=finished - began,
        ),
    )
    return stage, report


def simulation_retreat(executor: object) -> dict:
    """Prepare a runtime stage while the sole simulation owner pauses at Release 2."""
    from ada_grasp_ctrl.motion_planning.placement_collision import PlanningScene
    from ada_grasp_ctrl.placement.observation import ObjectObservation, collision_scene
    from .observation import read_observation
    from .rrt_placement import settings
    from .simulation_planning_state import planning_state

    began = time.monotonic()
    measured = planning_state(
        executor.scene.robot,
        executor.sim.configuration(),
        phase="retreat",
        caller="simulation_retreat",
        records=executor.result.setdefault("planning_state_adjustments", []),
    )
    actual_pose = executor.plan.get("runtime_tail") is not None
    if actual_pose:
        from ada_grasp_ctrl.motion_planning.simulation_tail_collision import SimulationTailScene

        scene = SimulationTailScene(executor.sim, executor.plan["active_arms"])
        destination = scene.pose.copy()
        scene.thumb_search = executor.mpc is None
    else:
        source = next(Path(p).parent for p in executor.plan["references"] if Path(p).name == "settled_state.npz")
        _, points, _ = read_observation(source / "object")
        observation = ObjectObservation.from_points(points)
        target = executor.plan["target"]
        plane = dict(normal_xyz=target["table_plane_world"][:3], d=target["table_plane_world"][3])
        sim = collision_scene(executor.scene.robot, measured, observation, plane, target["table"])
        scene = PlanningScene(sim, executor.mpc.side, simulation_planning=True)
        destination = np.asarray(target["Delta_T"]) @ observation.source_pose
    setup = time.monotonic()
    executor.result["runtime_retreat"] = dict(
        planning=dict(
            status="planning",
            budget_s=10.0 if getattr(scene, "thumb_search", False) else settings(executor.config)["timeout_s"],
        )
    )
    executor.result["planning_segment"] = "retreat"
    try:
        stage, report = runtime_retreat(
            scene,
            measured,
            executor.sim.targets,
            np.asarray(executor.plan["initial_q56"]),
            destination,
            settings(executor.config),
            executor.cancel.is_set,
        )
    except (ValueError, TimeoutError, InterruptedError) as error:
        executor.result["runtime_retreat"]["planning"].update(
            status="failed",
            reason=getattr(error, "reason", str(error)),
            measured_start_q56=measured.tolist(),
            commanded_start_q56=executor.sim.targets.tolist(),
            object_pose=destination.tolist(),
            elapsed_s=time.monotonic() - setup,
            collision_queries=scene.queries,
            search_dimension=9 * len(scene.sides) if getattr(scene, "thumb_search", False) else 6 * len(scene.sides),
        )
        raise
    if actual_pose:
        scene.require_clear_goal(report["goal_q56"])
        report.update(
            hand_table_policy=scene.policy_report(),
            attachment="static_actual_placed_object",
            object_pose_source="actual_simulation_body_pose",
            object_pose_uncertainty="Actual simulation pose at post-release boundary",
        )
    report["timing_s"].update(scene_setup=setup - began, boundary_total=time.monotonic() - began)
    executor.result["runtime_retreat"] = dict(stage=stage, planning=report)
    if getattr(scene, "thumb_search", False):
        from ada_grasp_ctrl.motion_planning.placement_collision import contacts
        from ada_grasp_ctrl.motion_planning.reduced_space import ReducedSpace

        executor.nominal_retreat_monitor = dict(
            scene=scene,
            contacts=contacts(scene.observe(executor.sim.data).hand),
            start=executor.sim.configuration().copy(),
            indices=ReducedSpace(scene.robot, scene.sides, measured).indices,
            radius=settings(executor.config)["extension"],
        )
    return stage


def hardware_retreat(checks: object, feedback: dict, command: list, limits: dict) -> tuple[dict, dict]:
    """Worker-owned boundary; hardware feedback retains exact numerical validation."""
    began = time.monotonic()
    measured = np.concatenate([feedback[s]["positions_rad"] for s in ("left", "right")])
    commanded = np.concatenate([checks.packet["snapshot"][s]["positions_rad"] for s in ("left", "right")])
    commanded[side_slice(checks.side)] = command
    nominal = checks.nominal
    stage, report = runtime_retreat(
        checks.scene,
        measured,
        commanded,
        np.asarray(nominal["initial_q56"]),
        np.asarray(nominal["target"]["Delta_T"]) @ np.asarray(nominal["source_object_pose"]),
        checks.options,
        lambda: False,
        packet=checks.packet,
        limits=limits,
    )
    report["timing_s"].update(scene_setup=0.0, boundary_total=time.monotonic() - began)
    return stage, report
