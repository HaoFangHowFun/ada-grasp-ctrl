"""Thin paired adapter for the checked simulation prefix and deferred shared tail."""

from copy import deepcopy
import time
from collections.abc import Callable

import numpy as np

from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure
from ada_grasp_ctrl.motion_planning.progress import report_progress
from ada_grasp_ctrl.motion_planning.placement_collision import PlanningScene, EdgePolicy, contacts
from .paired_cartesian import wrist_paths
from ada_grasp_ctrl.robot_environment.model import side_slice
from ada_grasp_ctrl.ros_execution.settings import DEFAULTS
from .cartesian_approach import approach_path
from .cartesian_carry import path_metrics
from .continuous_branch import resolved_branch
from .nominal_placement import paired_path, planning_stage
from .pregrasp_endpoint import approach_to_endpoint
from ada_grasp_ctrl.motion_planning.reduced_space import ReducedSpace
from .placement_execution import check_reference
from .placement_schedule import PHASES, parameters, planned_stage
from .rrt_placement import settings, transition


def continuation_settings(config: dict, options: dict) -> dict:
    """Allow both-arm IK and connector validation a separate simulation-only budget."""
    timeout = config.get("simulation", {}).get("cartesian_timeout_s", 60.0)
    if isinstance(timeout, bool) or not isinstance(timeout, (float, int)) or not np.isfinite(timeout) or timeout <= 0:
        raise ValueError("simulation.cartesian_timeout_s must be positive and finite")
    return dict(options, timeout_s=float(timeout))


def prepare_paired_branch(
    engine: object,
    chosen: dict,
    target: dict,
    sim: object,
    canceled: Callable[[], bool],
) -> dict:
    """Prepare both arms through Settle using existing geometry, timing and policies.

    Args:
        engine: Cached source observation, robot, configuration and static checker.
        chosen: One retained paired endpoint branch.
        target: Confirmed revision-bound placement target.
        sim: Paused simulation used only for isolated collision data.
        canceled: Existing owner's cancellation callback.

    Returns:
        Full checked prefix with adopted endpoints and a pending measured-state tail.

    Raises:
        CandidatePlanningFailure: A checked phase or bounded IK continuation failed.
        InterruptedError: The owner canceled preparation.
        ValueError: A solver or input contract is malformed.
    """
    from .simulation_placement import PENDING, POLICY, validate_pending

    began = time.monotonic()
    robot, config, sides = engine.robot, engine.config, chosen["required_arms"]
    engine.static.simulation_planning = True
    q = robot.configuration(engine.state["full_positions_rad"])
    fingers = np.concatenate([np.arange(56)[side_slice(s)][6:] for s in sides])
    endpoints = {p: robot.configuration(chosen["stages"][p]["q56"]) for p in ("pregrasp", "grasp", "squeeze")}
    targets = {phase: {side: robot.fk(value, side) for side in sides} for phase, value in endpoints.items()}
    options = settings(config)
    options["resolution"] = min(options["resolution"], DEFAULTS["arm_step"])
    cartesian_options = continuation_settings(config, options)
    values = parameters(config.get("simulation", {}).get("placement", {}))
    scene = PlanningScene(sim, sides, simulation_planning=True)
    scene.nominal_support_witness = True
    scene.pregrasp_approach = True
    source = scene.pose.copy()
    reports = []
    preshape = q.copy()
    preshape[fingers] = (
        0.0
        if config["above_object_open_hand"]
        else endpoints["grasp"][fingers]
        + config["above_object_hand_factor"] * (endpoints["pregrasp"][fingers] - endpoints["grasp"][fingers])
    )
    robot.configuration(preshape)
    scene.configure(q, "pregrasp", source)
    phase_began, before = time.monotonic(), scene.queries
    with planning_stage("hand_preshape"):
        transition(scene, q, preshape, options, canceled)
    reports.append(
        dict(
            segment="hand_preshape",
            status="success",
            method="linear_connector",
            wall_s=time.monotonic() - phase_began,
            collision_queries=scene.queries - before,
        )
    )

    fixed_fingers = np.setdiff1d(fingers, ReducedSpace(robot, sides, preshape).thumb)

    def search(goal: np.ndarray, phase: str) -> list:
        path, report = approach_path(scene, engine.static, goal, options, canceled)
        reports.append(dict(segment=phase, **report))
        if canceled() or report["status"] == "canceled":
            raise InterruptedError("Paired approach canceled")
        if report["status"] != "success" or not path:
            raise CandidatePlanningFailure(phase, report)
        if any(not np.array_equal(p[fixed_fingers], preshape[fixed_fingers]) for p in path):
            raise ValueError("Paired approach changed preshaped hands")
        return path

    scene.approach_initial_q56 = q.copy()
    scene.approach_static = engine.static
    scene.reference_hz = config.get("simulation", {}).get("reference_hz", 25)
    approach, endpoints["pregrasp"], path, diagnostic = approach_to_endpoint(
        scene, preshape, endpoints["pregrasp"], source, options, canceled, search
    )
    reports.append(diagnostic)
    previous = endpoints["pregrasp"]
    for phase in ("grasp", "squeeze"):
        scene.configure(previous, phase, source)
        deadline = time.monotonic() + cartesian_options["timeout_s"]
        policy = EdgePolicy(
            scene,
            previous,
            endpoints[phase],
            full=True,
            resolution=options["resolution"],
            deadline=deadline,
            canceled=canceled,
        )
        with planning_stage(phase):
            paths, record = wrist_paths(robot, previous, targets[phase], phase, canceled, deadline, policy)
            failures = []
            for candidate_path in paths:
                endpoint = candidate_path[-1].copy()
                endpoint[fingers] = endpoints[phase][fingers]
                try:
                    transition(scene, previous, endpoint, cartesian_options, canceled)
                except CandidatePlanningFailure as error:
                    failures.append(error.reason)
                    continue
                endpoints[phase] = endpoint
                reports.append(dict(**record, endpoint_policy="forward_cartesian"))
                break
            else:
                raise CandidatePlanningFailure(phase, dict(reason="paired_grasp_connector", attempts=failures))
        previous = endpoints[phase]
    approach_done = time.monotonic()
    held = endpoints["squeeze"]
    attachments = {s: np.linalg.solve(source, robot.fk(held, s)) for s in sides}
    scene.configure(held, "squeeze", source)
    pairs = contacts(scene.query(held).hand)
    destination = np.asarray(target["Delta_T"]) @ source
    normal = np.asarray(target["table_plane_world"][:3])
    normal = normal / np.linalg.norm(normal)
    lift_height = config.get("simulation", {}).get("placement_lift_height_m", 0.15)
    lift = source.copy()
    lift[:3, 3] += [0, 0, lift_height]
    rotation = lift.copy()
    rotation[:3, :3] = destination[:3, :3]
    preplace = destination.copy()
    preplace[:3, 3] += values["preplace_height_m"] * normal
    carry, metrics, pose, previous = {}, {}, source, held
    for phase, goal in (("lift", lift), ("reorient", rotation), ("transport", preplace), ("place", destination)):
        scene.configure(previous, "carry", pose, attachment=np.linalg.inv(attachments[sides[0]]), allowed_pairs=pairs)
        phase_began = time.monotonic()
        with planning_stage(phase):
            report_progress(method="Cartesian + connector checks", budget_s=cartesian_options["timeout_s"])
            points, report = paired_path(
                scene, previous, pose, goal, attachments, cartesian_options, canceled, continuous=True
            )
        carry[phase] = points
        endpoints[phase] = previous = points[-1]
        metrics[phase] = {
            s: path_metrics(robot, s, points, pose @ attachments[s], goal @ attachments[s]) for s in sides
        }
        reports.append(
            dict(segment=phase, endpoint_policy="forward_cartesian", wall_s=time.monotonic() - phase_began, **report)
        )
        pose = goal
    endpoints["settle"] = endpoints["place"]
    scene.configure(previous, "settle", destination, allowed_pairs=pairs)
    with planning_stage("settle"):
        transition(scene, previous, previous, options, canceled)
    adopted = deepcopy(chosen)
    adopted["placement"]["T_world_hand_place"] = {s: (destination @ attachments[s]).tolist() for s in sides}
    resolved = resolved_branch(robot, engine.static, adopted, endpoints, q, sides, "forward_cartesian")
    resolved["endpoint_resolution"]["original_place_targets"] = deepcopy(chosen["placement"]["T_world_hand_place"])
    cartesian_approach = next(r for r in reversed(reports) if r.get("segment") == "approach")["method"] == "cartesian"
    stages = [
        planned_stage(
            sides,
            "above_object",
            [q, *path],
            0.0,
            dwell=DEFAULTS["settle_time"],
            continuous_motion=cartesian_approach,
            continuous_motion_start=1 if cartesian_approach else 0,
            coupled_motion=True,
        )
    ]
    previous = approach
    for phase in PHASES[1:9]:
        stages.append(
            planned_stage(
                sides,
                phase,
                carry.get(phase, [previous, endpoints[phase]]),
                stages[-1]["settled_time"],
                continuous_motion=phase in carry,
                fixed_duration=values["settle_s"] if phase == "settle" else None,
                dwell=0.0 if phase in ("place", "settle") else DEFAULTS["settle_time"],
            )
        )
        previous = endpoints[phase]
    plan = dict(
        schema_version=1,
        kind="ada_simulation_reference",
        environment="simulation",
        workflow="grasp_to_place",
        runtime_tail=POLICY,
        pending_segments=PENDING.copy(),
        reference_hz=config.get("simulation", {}).get("reference_hz", 25),
        stage_completion="timed",
        schedule=dict(
            active_arms=sides,
            stages=stages,
            end_time=stages[-1]["settled_time"],
            parameters=values,
            retreat_policy="initial_arm_rrt_connect",
        ),
        execution_phases=[s["phase"] for s in stages],
        initial_q56=q.tolist(),
        full_joint_names=list(robot.joint_names),
        references={},
        candidate_id=chosen["candidate_id"],
        seed_index=chosen["seed_index"],
        active_arms=sides,
        effort=resolved["effort"],
        resolved_branch=resolved,
        source_mode=chosen["candidate"]["mode"],
        execution_mode=chosen["candidate"].get("execution_mode", chosen["candidate"]["mode"]),
        pose_adjustment=chosen["candidate"]["provenance"].get("simulation_pose_adjustment"),
        target=deepcopy(target),
        target_revision=target["target_revision"],
        target_sha256=target["target_sha256"],
        source_sha256=engine.source_hash,
        T_world_hand_source_held=resolved["placement"]["T_world_hand_source_held"],
        accepted_place_q56=endpoints["place"].tolist(),
        nominal_endpoints={p: v.tolist() for p, v in endpoints.items()},
        release_grasp_fingers=endpoints["grasp"][fingers].tolist(),
        planning_reports=reports,
        planning_budgets_s=dict(
            approach_per_method=options["timeout_s"], paired_cartesian=cartesian_options["timeout_s"]
        ),
        attachments={s: a.tolist() for s, a in attachments.items()},
        source_object_pose=source.tolist(),
        target_object_pose=destination.tolist(),
        placement_lift_height_m=lift_height,
        label=(
            "Checked paired approach and nominal object-space carry through Settle. "
            "Release / Retreat pending measured-state planning. "
            "Finite collision samples are not a continuous guarantee."
        ),
    )
    checks = dict(
        continuous_path_verified=False,
        geometry="actual robot/object/table; isolated MuJoCo data",
        cartesian_metrics=metrics,
        release="pending_runtime",
        retreat="pending_runtime",
    )
    check_reference(robot, engine.static, plan, canceled, checks, scene=scene)
    plan["preparation_s"] = time.monotonic() - began
    checks.update(
        preparation_s=plan["preparation_s"],
        timing_s=dict(approach=approach_done - began, carry=time.monotonic() - approach_done),
    )
    plan["path_checks"] = checks
    validate_pending(plan)
    return plan
