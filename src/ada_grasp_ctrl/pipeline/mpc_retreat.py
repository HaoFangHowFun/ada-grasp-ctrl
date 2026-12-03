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

    if getattr(scene, "nominal_actual_start", False):
        return nominal_actual_retreat(scene, measured, commanded, initial, destination, options, canceled)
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
    if executor.mpc is None and executor.plan.get("runtime_tail"):
        save_retreat_boundary(executor)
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
        scene.nominal_actual_start = executor.mpc is None
        scene.nominal_hierarchy = executor.mpc is None
        scene.reference_interval_s = executor.reference_interval_s
        scene.command_settings = dict(executor.settings)
        if executor.plan["schedule"].get("retreat_policy") == "initial_arm_rrt_connect":
            # Reuse the existing Release 2 arrival allowance; do not introduce a
            # stricter startup test after that same boundary has been accepted.
            scene.command_settings["hand_tolerance"] = max(scene.command_settings["hand_tolerance"], 0.15)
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
            failure_stage=getattr(error, "stage", "retreat"),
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
    report["raw_measured_start_q56"] = executor.sim.configuration().tolist()
    report["measured_velocity_q56"] = executor.sim.data.qvel[executor.sim.qvel].tolist()
    report["timing_s"].update(scene_setup=setup - began, boundary_total=time.monotonic() - began)
    executor.result["runtime_retreat"] = dict(stage=stage, planning=report)
    if getattr(scene, "thumb_search", False):
        from ada_grasp_ctrl.motion_planning.separation import ContactHistory

        executor.nominal_retreat_monitor = dict(
            scene=scene,
            history=ContactHistory.initial(scene.observe(executor.sim.data)),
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


def save_retreat_boundary(executor: object) -> None:
    """Save complete MuJoCo integration state before projecting the planning copy."""
    import mujoco
    from ada_grasp_ctrl.placement.session import write_json

    sim = executor.sim
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(sim.model, spec))
    mujoco.mj_getState(sim.model, sim.data, state, spec)
    np.savez_compressed(
        executor.root / "release_boundary.npz",
        integration_state=state,
        state_spec=int(spec),
        targets=sim.targets,
        measured_q56=sim.configuration(),
        qpos=sim.data.qpos,
        qvel=sim.data.qvel,
        ctrl=sim.data.ctrl,
        time=float(sim.data.time),
    )
    write_json(
        executor.root / "release_boundary.json",
        dict(
            schema_version=1,
            state_spec=int(spec),
            mujoco_version=mujoco.__version__,
            plan=executor.plan,
            config=executor.config,
            result=executor.result,
            initial_targets=executor.initial_targets.tolist(),
            warning_start=executor.warning_start.tolist(),
            settled_pose=executor.settled_pose.tolist(),
            pre_lift_pose=None if executor.pre_lift_pose is None else executor.pre_lift_pose.tolist(),
        ),
    )


def nominal_actual_retreat(
    scene: object,
    measured: np.ndarray,
    commanded: np.ndarray,
    initial: np.ndarray,
    destination: np.ndarray,
    options: dict,
    canceled: object,
) -> tuple[dict, dict]:
    """Adopt measured active references with a checked bounded command switch."""
    from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure
    from ada_grasp_ctrl.motion_planning.separation import ForwardSeparation
    from ada_grasp_ctrl.ros_execution.table_clearance import check_command_step
    from ada_grasp_ctrl.pipeline.plan import check_start
    from ada_grasp_ctrl.mpc.baseline_stream import BaselineStream
    from ada_grasp_ctrl.mpc.contracts import JointFeedback, MPCProposal
    from ada_grasp_ctrl.experiments.right_ros_contract import JOINT_NAMES

    began = time.monotonic()
    measured, commanded, initial = map(scene.robot.configuration, (measured, commanded, initial))
    difference = measured - commanded
    handoff = dict(
        measured_minus_command_rad=difference.tolist(),
        maximum_difference_rad=float(np.max(np.abs(difference))),
        reference_source="measured_release_completed",
        passive_commands="unchanged",
    )
    try:
        for side in scene.sides:
            block = side_slice(side)
            # Reuse the existing fresh-state stage initialization. This is a
            # reference-origin change, not an actuator trajectory back to the
            # previous Release target. The previous command delta remains logged.
            check_start(
                measured[block].tolist(),
                commanded[block].tolist(),
                hand_tolerance=scene.command_settings["hand_tolerance"],
            )
            bounds = scene.robot.limits[block]
            speeds = tuple([scene.command_settings["arm_speed"]] * 6 + [scene.command_settings["hand_speed"]] * 22)
            guard = BaselineStream(tuple(bounds[:, 0]), tuple(bounds[:, 1]), speeds, config=scene.command_settings)
            feedback = JointFeedback(tuple(JOINT_NAMES), tuple(measured[block]), 0.0, 0.0, "simulation")
            guard.start(feedback, 0.0, owner="baseline")
            dt = scene.reference_interval_s
            guard.accept(MPCProposal(tuple(JOINT_NAMES), tuple(measured[block]), True, dt, 0.0, "linear"), dt)
            anchor = guard.tick(dt, JointFeedback(tuple(JOINT_NAMES), tuple(measured[block]), dt, dt, "simulation"))
            if anchor is None or not np.array_equal(anchor, measured[block]):
                raise ValueError("Bounded reference initialization did not retain measured state")
    except (RuntimeError, ValueError) as error:
        raise CandidatePlanningFailure("retreat_command_handoff", dict(reason=str(error), **handoff)) from error
    handoff.update(
        status="bounded_measured_reference_initialized",
        start_policy="existing_check_start_and_BaselineStream.start",
        hand_start_tolerance_rad=scene.command_settings["hand_tolerance"],
        previous_command_is_path_waypoint=False,
    )
    from .simulation_plan import reference

    validated_stage = None
    validation_s = 0.0

    def validate_executable(points: list, deadline: float) -> bool:
        nonlocal validated_stage, validation_s
        check_began = time.monotonic()
        candidate = planned_stage(scene.sides, "retreat", points, 0.0, coupled_motion=True)
        candidate["completion"] = "arrival"
        policy = ForwardSeparation(scene, min(options["resolution"], 0.01), deadline, canceled)
        reference_plan = dict(initial_q56=measured.tolist(), active_arms=scene.sides)
        samples = [
            reference(reference_plan, candidate, min(t, candidate["duration_s"]))
            for t in np.arange(0, candidate["duration_s"] + scene.reference_interval_s, scene.reference_interval_s)
        ]
        try:
            if not policy.path(samples):
                scene.reference_failure = policy.last_failure
                return False
            previous = measured.copy()
            for q in samples:
                policy.guard()
                for side in scene.sides:
                    block = side_slice(side)
                    check_command_step(previous[block], q[block], scene.reference_interval_s, scene.command_settings)
                previous = q
            validated_stage = candidate
            return True
        except RuntimeError as error:
            scene.reference_failure = str(error)
            return False
        finally:
            validation_s += time.monotonic() - check_began

    scene.nominal_reference_validator = validate_executable
    path, report, _ = plan_retreat(scene, measured, initial, destination, options, canceled)
    if validated_stage is None and not validate_executable(path, time.monotonic() + 10.0):
        raise CandidatePlanningFailure("retreat_reference", scene.reference_failure)
    stage = validated_stage
    report.update(
        measured_start_q56=measured.tolist(),
        planning_start_q56=measured.tolist(),
        commanded_start_q56=commanded.tolist(),
        goal_q56=path[-1].tolist(),
        planning_goal_q56=path[-1].tolist(),
        path_q56=[q.tolist() for q in path],
        execution_path_q56=[q.tolist() for q in path],
        command_handoff=handoff,
        object_pose=destination.tolist(),
        thumb_endpoint_source="measured_release_completed",
        reference_duration_s=stage["duration_s"],
        timing_s=dict(execution_validation=validation_s, total=time.monotonic() - began),
    )
    return stage, report
