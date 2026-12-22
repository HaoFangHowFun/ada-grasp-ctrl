"""Checked simulation branches and nominal carry with a genuinely pending runtime tail."""

from copy import deepcopy
from pathlib import Path
import time
from typing import Callable

import numpy as np

from ada_grasp_ctrl.grasp_selection.adapters.dexlearn import file_hash
from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure
from ada_grasp_ctrl.motion_planning.placement_collision import PlanningScene
from ada_grasp_ctrl.robot_environment.model import side_slice
from ada_grasp_ctrl.ros_execution.settings import DEFAULTS
from .cartesian_carry import continuations, transport, path_metrics
from .cartesian_approach import approach_path
from .continuous_branch import grasp_endpoint, forward_placement, resolved_branch, check_placement_fallback
from .dual_scene import SideAdapter
from .lift import LiftTargetError, lift_target
from .nominal_placement import default_approach_path, planning_stage
from .placement_execution import check_reference, endpoint_poses
from .placement_schedule import PHASES, parameters, planned_stage
from .rrt_placement import settings, transition

PENDING = ["release_1", "release_2", "retreat"]
POLICY = "measured_release_aware"
LABEL = (
    "Checked object-aware approach; nominal carry preview through Settle. "
    "Release / Retreat pending runtime planning. Finite collision samples are not a continuous guarantee."
)


VERTICAL_CLOCK = {"lift": 5.0, "hold": 2.0, "place": 5.5}


def vertical_path(
    robot: object,
    side: str,
    q: np.ndarray,
    tilt: bool,
    canceled: Callable[[], bool],
    *,
    tilt_deg: float = 5.0,
    lift_only: bool = False,
) -> dict:
    """Replace only carry geometry with uniform IK samples, including 10 mm support search."""
    from scipy.spatial.transform import Rotation

    base = robot.fk(q, side)
    carry = {}
    for phase, duration in VERTICAL_CLOCK.items():
        if lift_only and phase == "place":
            break
        path = [q]
        if phase == "hold":
            path.append(q)
        else:
            for i in range(1, round(duration * 10) + 1):
                if canceled():
                    raise InterruptedError("Vertical planning canceled")
                target = base.copy()
                target[2, 3] += i * 0.002 if phase == "lift" else 0.1 - i * 0.002
                if tilt and phase == "place":
                    target[:3, :3] = (
                        Rotation.from_euler("x", tilt_deg * min(i / 20, 1), degrees=True).as_matrix() @ base[:3, :3]
                    )
                q, report = robot.solve_arm_ik(q, side, target)
                if not report["accepted"]:
                    raise CandidatePlanningFailure(phase, report)
                path.append(q)
        carry[phase] = path
    return carry


def prepare_branch(engine: object, chosen: dict, target: dict, sim: object, canceled: Callable[[], bool]) -> dict:
    """Prepare one retained branch without publishing or checking a nominal release.

    Raises:
        CandidatePlanningFailure: A checked path or existing endpoint solve failed.
        InterruptedError: The owner canceled preparation.
        ValueError: An input or solver contract is malformed.
    """
    vertical = engine.config.get("me231a", False)
    if chosen["required_arms"] == ["left", "right"]:
        if vertical or (engine.config.get("simplified") and engine.config.get("mpc", {}).get("enabled")):
            raise CandidatePlanningFailure("grasp", "Paired simplified MPC or vertical placement is unsupported")
        from .paired_simulation_placement import prepare_paired_branch

        return prepare_paired_branch(engine, chosen, target, sim, canceled)
    began = time.monotonic()
    robot, config = engine.robot, engine.config
    engine.static.simulation_planning = True
    side = chosen["selected_side"]
    if chosen["required_arms"] != [side]:
        raise ValueError("Deferred release requires a single active arm")
    q = robot.configuration(engine.state["full_positions_rad"])
    block = side_slice(side)
    fingers = slice(block.start + 6, block.stop)
    endpoints = {p: robot.configuration(chosen["stages"][p]["q56"]) for p in ("pregrasp", "grasp", "squeeze")}
    place = robot.configuration(chosen["placement"]["q56"])
    endpoint_targets = {phase: robot.fk(value, side) for phase, value in endpoints.items()}
    passive = side_slice("right" if side == "left" else "left")
    if any(not np.array_equal(v[passive], q[passive]) for v in [place, *endpoints.values()]):
        raise ValueError("Selected endpoints changed the passive side")
    if not np.array_equal(place[fingers], endpoints["squeeze"][fingers]):
        raise ValueError("Place changed the held hand")
    options, values = settings(config), parameters(config.get("simulation", {}).get("placement", {}))
    scene = PlanningScene(sim, side, simulation_planning=True)
    simplified = config.get("simplified", False)
    scene.pregrasp_approach = True
    source = scene.pose.copy()
    reports = []
    checks = dict(continuous_path_verified=False, geometry="actual robot/object/table; isolated MuJoCo data")
    if not simplified:
        preshape = q.copy()
        preshape[fingers] = endpoints["pregrasp"][fingers]
        if config["above_object_open_hand"]:
            preshape[fingers] = 0.0
        else:
            factor = config["above_object_hand_factor"]
            preshape[fingers] = endpoints["grasp"][fingers] + factor * (
                endpoints["pregrasp"][fingers] - endpoints["grasp"][fingers]
            )
        robot.configuration(preshape)
        scene.configure(q, "pregrasp", source)
        with planning_stage("hand_preshape"):
            transition(scene, q, preshape, options, canceled)

    def search(goal: np.ndarray, phase: str) -> list:
        path, record = approach_path(scene, engine.static, goal, options, canceled)
        reports.append(dict(segment=phase, **record))
        if canceled() or record["status"] == "canceled":
            raise InterruptedError("Approach canceled")
        if record["status"] != "success" or not path:
            raise CandidatePlanningFailure(phase, record)
        if any(
            not np.array_equal(p[fingers], preshape[fingers]) or not np.array_equal(p[passive], q[passive])
            for p in path
        ):
            raise ValueError("Approach changed fixed joints")
        return path

    grasp_reports = {}

    def resolve_pregrasp(start: np.ndarray) -> np.ndarray:
        endpoint, report = grasp_endpoint(
            scene,
            engine.static,
            start,
            endpoints["pregrasp"],
            endpoint_targets["pregrasp"],
            "pregrasp",
            source,
            options,
            canceled,
        )
        endpoints["pregrasp"] = endpoint
        grasp_reports["pregrasp"] = report
        return endpoint

    if simplified:
        # Check the accepted endpoint under the existing full-scene policy, without a connector from home.
        scene.configure(endpoints["pregrasp"], "pregrasp", source)
        with planning_stage("pregrasp"):
            transition(scene, endpoints["pregrasp"], endpoints["pregrasp"], options, canceled)
    else:
        approach, path, diagnostic = default_approach_path(
            scene,
            preshape,
            endpoints["pregrasp"],
            source,
            options,
            canceled,
            search,
            resolve_pregrasp=resolve_pregrasp,
        )
        reports.append(diagnostic)
    previous = endpoints["pregrasp"]
    for phase in ("grasp", "squeeze"):
        with planning_stage(phase):
            endpoints[phase], grasp_reports[phase] = grasp_endpoint(
                scene,
                engine.static,
                previous,
                endpoints[phase],
                endpoint_targets[phase],
                phase,
                source,
                options,
                canceled,
            )
        previous = endpoints[phase]
    reports.extend(grasp_reports.values())
    approach_done = time.monotonic()
    adapter = SideAdapter(robot, engine.static, q, side)
    lift_height = 0.10 if vertical else config.get("simulation", {}).get("placement_lift_height_m", 0.15)
    lift_pose = robot.fk(endpoints["squeeze"], side)
    lift_pose[:3, 3] += [0, 0, lift_height]
    if not vertical and config.get("endpoint_inward_offset_m", 0.0):
        try:
            lift = lift_target(
                adapter,
                endpoints["squeeze"][block],
                lift_height,
                max_inward_offset_m=config["endpoint_inward_offset_m"],
                base_position_world=adapter.base_position_world,
            )
        except LiftTargetError as error:
            raise CandidatePlanningFailure("lift", str(error)) from error
        # Preserve the requested target, rather than the endpoint solver residual.
        lift_pose[:3, 3] += [*lift["horizontal_adjustment"]["offset_world_xy_m"], 0]
    endpoint = dict(arm=side, placement=chosen["placement"], target=target)
    poses = endpoint_poses(endpoint, chosen["candidate"], values, legacy_retreat=False)
    rotation = lift_pose.copy()
    rotation[:3, :3] = poses["preplace"][:3, :3]
    if vertical:
        carry = vertical_path(
            robot, side, endpoints["squeeze"], config.get("tilt", False), canceled, tilt_deg=config.get("tilt_deg", 5.0)
        )
        place = carry["place"][-1]
        lift_paths = []
    else:
        lift_paths, lift_report = continuations(
            robot, engine.static, side, endpoints["squeeze"], lift_pose, "lift", canceled
        )
        reports.append(lift_report)
        carry = None
    backward_paths = None
    failures = []
    for lift_path in lift_paths:
        try:
            rotation_paths, rotation_report = continuations(
                robot, engine.static, side, lift_path[-1], rotation, "reorient", canceled
            )
        except CandidatePlanningFailure as error:
            failures.append(dict(phase=error.stage, reason=error.reason))
            continue
        for rotation_path in rotation_paths:
            try:
                forward, forward_reports = forward_placement(
                    scene,
                    engine.static,
                    rotation_path[-1],
                    poses["preplace"],
                    np.asarray(chosen["placement"]["T_world_hand_place"]),
                    endpoints["squeeze"],
                    source,
                    options,
                    canceled,
                )
            except (CandidatePlanningFailure, TimeoutError) as error:
                failures.append(
                    dict(
                        phase=error.stage if isinstance(error, CandidatePlanningFailure) else "carry",
                        method="forward_cartesian",
                        reason=error.reason if isinstance(error, CandidatePlanningFailure) else str(error),
                    )
                )
            else:
                carry = dict(lift=lift_path, reorient=rotation_path, **forward)
                place = forward["place"][-1]
                reports.extend([rotation_report, *forward_reports])
                break
            # A blocked Cartesian route may still use the incumbent checked RRT.
            # The old Place branch is only a fallback, never a prerequisite for IK.
            if backward_paths is None:
                try:
                    backward_paths, place_report = continuations(
                        robot, engine.static, side, place, poses["preplace"], "place", canceled
                    )
                except CandidatePlanningFailure as error:
                    failures.append(dict(phase=error.stage, reason=error.reason))
                    backward_paths = []
                else:
                    reports.append(place_report)
            for backward in backward_paths:
                try:
                    connection, connection_report = transport(
                        robot,
                        engine.static,
                        sim,
                        side,
                        rotation_path[-1],
                        backward[-1],
                        poses["preplace"],
                        endpoints["squeeze"],
                        source,
                        options,
                        canceled,
                    )
                    with planning_stage("carry"):
                        check_placement_fallback(
                            scene,
                            dict(transport=connection, place=backward[::-1]),
                            endpoints["squeeze"],
                            source,
                            options,
                            canceled,
                        )
                except CandidatePlanningFailure as error:
                    failures.append(dict(phase=error.stage, reason=error.reason))
                    continue
                carry = dict(lift=lift_path, reorient=rotation_path, transport=connection, place=backward[::-1])
                reports.extend([rotation_report, connection_report])
                break
            if carry is not None:
                break
        if carry is not None:
            break
    if carry is None:
        raise CandidatePlanningFailure("carry", dict(reason="no_connected_branch", attempts=failures))
    checks["carry_branch_failures"] = failures
    for phase, points in carry.items():
        endpoints[phase] = points[-1]
    endpoints.update(place=place, settle=place)
    place_method = (
        "forward_cartesian"
        if any(r.get("segment") == "place" and r.get("endpoint_policy") == "forward_cartesian" for r in reports)
        else "retained_rrt_fallback"
    )
    if vertical:
        place_method = "vertical_support_search"
        chosen = deepcopy(chosen)
        chosen["placement"]["T_world_hand_place"] = robot.fk(place, side).tolist()
    resolved = resolved_branch(robot, engine.static, chosen, endpoints, q, side, place_method)
    desired = dict(
        lift=(robot.fk(endpoints["squeeze"], side), lift_pose),
        reorient=(lift_pose, rotation),
        transport=(rotation, poses["preplace"]),
        place=(poses["preplace"], np.asarray(chosen["placement"]["T_world_hand_place"])),
    )
    if vertical:
        desired.update(hold=(lift_pose, lift_pose), place=(lift_pose, robot.fk(place, side)))
    checks["cartesian_metrics"] = {
        phase: path_metrics(robot, side, points, *desired[phase]) for phase, points in carry.items()
    }
    if simplified:
        stages = []
        previous = endpoints["pregrasp"]
    else:
        cartesian_approach = (
            next(r for r in reversed(reports) if r.get("segment") == "approach" and r.get("status") == "success")[
                "method"
            ]
            == "cartesian"
        )
        stages = [
            planned_stage(
                side,
                "above_object",
                [q, *path],
                0.0,
                dwell=DEFAULTS["settle_time"],
                continuous_motion=cartesian_approach,
                continuous_motion_start=1 if cartesian_approach else 0,
            )
        ]
        previous = approach
    phases = PHASES[2:9] if simplified else PHASES[1:9]
    if vertical:
        phases = ("grasp", "squeeze", *VERTICAL_CLOCK)
    for phase in phases:
        stage = planned_stage(
            side,
            phase,
            carry.get(phase, [previous, endpoints[phase]]),
            stages[-1]["settled_time"] if stages else 0.0,
            continuous_motion=phase in carry,
            fixed_duration=VERTICAL_CLOCK.get(phase) if vertical else values["settle_s"] if phase == "settle" else None,
            dwell=0.0 if vertical or phase in ("place", "settle") else DEFAULTS["settle_time"],
        )
        stages.append(stage)
        previous = endpoints[phase]
    plan = dict(
        schema_version=1,
        kind="ada_simulation_reference",
        environment="simulation",
        workflow="grasp_to_place",
        runtime_tail=POLICY,
        pending_segments=PENDING[:2] if simplified else PENDING.copy(),
        reference_hz=config.get("simulation", {}).get("reference_hz", 25),
        stage_completion="timed",
        schedule=dict(
            active_arms=[side],
            stages=stages,
            end_time=stages[-1]["settled_time"],
            parameters=values,
            retreat_policy=None if simplified else "initial_arm_rrt_connect",
        ),
        execution_phases=[s["phase"] for s in stages],
        initial_q56=endpoints["pregrasp"].tolist() if simplified else q.tolist(),
        full_joint_names=list(robot.joint_names),
        references={},
        candidate_id=chosen["candidate_id"],
        seed_index=chosen["seed_index"],
        active_arms=[side],
        effort=resolved["effort"],
        resolved_branch=resolved,
        source_mode=chosen["candidate"].get("mode", side + "_full"),
        execution_mode=chosen["candidate"].get("execution_mode", side + "_full"),
        pose_adjustment=chosen["candidate"]["provenance"].get("simulation_pose_adjustment"),
        target=deepcopy(target),
        target_revision=target["target_revision"],
        target_sha256=target["target_sha256"],
        source_sha256=engine.source_hash,
        T_world_hand_source_held=resolved["placement"]["T_world_hand_source_held"],
        accepted_place_q56=place.tolist(),
        nominal_endpoints={p: v.tolist() for p, v in endpoints.items()},
        release_grasp_fingers=endpoints["grasp"][fingers].tolist(),
        planning_reports=reports,
        placement_lift_height_m=lift_height,
        label=LABEL,
    )
    if vertical:
        plan.update(reference_hz=50, me231a=True, tilt=config.get("tilt", False))
        if "tilt_deg" in config:
            plan["tilt_deg"] = config["tilt_deg"]
    # Preserve the existing static carry check, but sample every actual waypoint edge.
    check_reference(robot, engine.static, plan, canceled, checks)
    plan["preparation_s"] = time.monotonic() - began
    checks.update(
        approach=reports,
        preparation_s=plan["preparation_s"],
        timing_s=dict(approach=approach_done - began, carry=time.monotonic() - approach_done),
        release="pending_runtime",
        retreat="pending_runtime",
    )
    plan["path_checks"] = checks
    if simplified:
        plan.update(
            pipeline_mode="simplified",
            start_stage="pregrasp",
            end_stage="release_2",
            skipped_stages=["hand_preshape", "above_object", "approach", "retreat"],
            post_release_observation_s=2.0,
            selector_initial_q56=q.tolist(),
            label="Simplified — Pregrasp to Release; Release 1 / Release 2 pending measured-state planning.",
        )
        if vertical:
            plan["label"] = "ME231A vertical return to source; stop at measured support."
        checks["retreat"] = "skipped"
        checks["approach"] = "skipped"
    validate_pending(plan)
    return plan


def bind_plan(engine: object, plan: dict, endpoint: dict, destination: Path) -> dict:
    """Bind only the accepted branch to its final published selection and source files."""
    from ada_grasp_ctrl.placement.session import write_json
    from ada_grasp_ctrl.grasp_selection.types import jsonable
    from .simulation_plan import verify_plan

    # Preview and Execute must compare the same representation that is written to JSON.
    plan = jsonable(plan)
    endpoint = deepcopy(endpoint)
    if "resolved_branch" in plan:
        from ada_grasp_ctrl.grasp_selection.adapters.dexlearn import read_json

        selection_path = destination / "placement_selection_report.json"
        selection = read_json(selection_path)
        selection["selected"].update(deepcopy(plan["resolved_branch"]))
        hierarchy = selection.get("hierarchical_report")
        if hierarchy is not None and hierarchy.get("selected") is not None:
            hierarchy["selected"].update(deepcopy(plan["resolved_branch"]))
            hierarchy["effort"] = plan["effort"]
        write_json(selection_path, selection)
        place = plan["resolved_branch"]["placement"]
        endpoint.update(
            placement=place,
            grasp_q56=place["source_held_q56"],
            place_q56=place["q56"],
            effort=plan["effort"],
            endpoint_resolution=plan["resolved_branch"]["endpoint_resolution"],
        )
        write_json(destination / "placement_endpoint_preview.json", endpoint)
    plan["references"] = deepcopy(endpoint["references"])
    for path in (
        destination / "placement_endpoint_preview.json",
        destination / "placement_selection_report.json",
        engine.root / "object/object.json",
        engine.root / "scene_config.yaml",
        engine.robot.urdf_path,
        engine.robot.directory / "manifest.json",
        Path(engine.config["table_plane"]),
    ):
        plan["references"][str(path)] = file_hash(path)
    verify_plan(plan)
    write_json(destination / "path_checks.json", plan["path_checks"])
    write_json(destination / "simulation_plan.json", plan)
    return plan


def validate_pending(plan: dict) -> None:
    """Validate only the explicitly opted-in simulation contract, preserving legacy readers."""
    from .simulation_plan import reference

    sides = plan["active_arms"]
    simplified = plan.get("pipeline_mode") == "simplified"
    phases = list(PHASES[2:9] if simplified else PHASES[:9])
    vertical = plan.get("me231a", False)
    if vertical:
        phases = ["grasp", "squeeze", *VERTICAL_CLOCK]
        if not simplified or len(sides) != 1:
            raise ValueError("ME231A requires single-arm simplified placement")
    if (
        plan.get("runtime_tail") != POLICY
        or plan.get("workflow") != "grasp_to_place"
        or plan.get("environment") != "simulation"
        or sides not in (["left"], ["right"], ["left", "right"])
        or plan["pending_segments"] != (PENDING[:2] if simplified else PENDING)
        or plan["stage_completion"] != "timed"
    ):
        raise ValueError("Invalid deferred simulation tail")
    schedule, previous, cursor = plan["schedule"], np.asarray(plan["initial_q56"]), 0.0
    stages = schedule["stages"]
    if (
        plan["execution_phases"] != phases
        or [s["phase"] for s in stages] != phases
        or schedule["active_arms"] != sides
        or schedule.get("retreat_policy") != (None if simplified else "initial_arm_rrt_connect")
    ):
        raise ValueError("Pending review must end at Settle")
    if simplified:
        if (
            plan["initial_q56"] != plan["nominal_endpoints"]["pregrasp"]
            or plan.get("post_release_observation_s") != 2.0
            or plan.get("start_stage") != "pregrasp"
            or plan.get("end_stage") != "release_2"
            or plan.get("skipped_stages") != ["hand_preshape", "above_object", "approach", "retreat"]
        ):
            raise ValueError("Invalid simplified execution boundary")
        original = np.asarray(plan["selector_initial_q56"])
        if original.shape != (56,) or not np.isfinite(original).all():
            raise ValueError("Invalid simplified selector reference")
        for side in set(("left", "right")) - set(sides):
            if not np.array_equal(original[side_slice(side)], previous[side_slice(side)]):
                raise ValueError("Simplified initialization changed passive robot")
    for stage in stages:
        if not np.array_equal(stage["fixed_q56"], previous):
            raise ValueError("Reviewed path discontinuity")
        points = [previous.copy()]
        for row in stage["waypoints_rad"]:
            if set(row) != set(sides):
                raise ValueError("Waypoint changed active side")
            q = previous.copy()
            for side in sides:
                q[side_slice(side)] = row[side]
            points.append(q)
        phase = stage["phase"]
        fingers = np.concatenate([np.arange(56)[side_slice(s)][6:] for s in sides])
        if phase == "above_object" and any(
            not np.array_equal(point[fingers], points[1][fingers]) for point in points[2:]
        ):
            raise ValueError("Arm approach changed the preshaped hand")
        if phase in ("lift", "hold", "reorient", "transport", "place", "settle") and any(
            not np.array_equal(point[fingers], np.asarray(plan["nominal_endpoints"]["squeeze"])[fingers])
            for point in points
        ):
            raise ValueError("Nominal carry changed held fingers")
        expected = planned_stage(
            sides,
            phase,
            points,
            cursor,
            continuous_motion=stage.get("continuous_motion", False),
            continuous_motion_start=stage.get("continuous_motion_start", 0),
            fixed_duration=VERTICAL_CLOCK.get(phase)
            if vertical
            else schedule["parameters"]["settle_s"]
            if phase == "settle"
            else None,
            dwell=0.0 if vertical or phase in ("place", "settle") else DEFAULTS["settle_time"],
        )
        if expected != stage:
            raise ValueError("Reviewed path timing or endpoint changed")
        if phase != "above_object" and points[-1].tolist() != plan["nominal_endpoints"][phase]:
            raise ValueError("Selected nominal endpoint changed")
        previous, cursor = points[-1], stage["settled_time"]
    if (
        cursor != schedule["end_time"]
        or previous.tolist() != plan["accepted_place_q56"]
        or plan["release_grasp_fingers"]
        != np.asarray(plan["nominal_endpoints"]["grasp"])[
            np.concatenate([np.arange(56)[side_slice(s)][6:] for s in sides])
        ].tolist()
    ):
        raise ValueError("Pending release target or Place changed")
    if not np.array_equal(reference(plan, stages[-1], stages[-1]["duration_s"]), previous):
        raise ValueError("Settle reference changed")
