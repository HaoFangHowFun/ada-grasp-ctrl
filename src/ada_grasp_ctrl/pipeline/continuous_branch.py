"""Forward simulation IK adoption and publication of its actual endpoint branch."""

from copy import deepcopy
from collections.abc import Callable
import time

import numpy as np

from ada_grasp_ctrl.grasp_selection.multi_arm import forbidden_contacts
from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure
from ada_grasp_ctrl.motion_planning.placement_collision import EdgePolicy, contacts
from ada_grasp_ctrl.robot_environment.kinematics import residual
from ada_grasp_ctrl.robot_environment.model import side_slice
from ada_grasp_ctrl.robot_environment.posture import branch_score, posture
from ada_grasp_ctrl.ros_execution.settings import DEFAULTS
from .cartesian_carry import continuations
from .rrt_placement import transition


def grasp_endpoint(
    scene: object,
    static: object,
    start: np.ndarray,
    original: np.ndarray,
    pose: np.ndarray,
    phase: str,
    source: np.ndarray,
    options: dict,
    canceled: Callable[[], bool],
) -> tuple[np.ndarray, dict]:
    """Continue the arm from the preceding endpoint, then check the commanded hand connector.

    Finger endpoint values and the existing joint-linear phase timing are retained.
    The Cartesian continuation identifies a connected arm solution; the actual
    joint-linear arm/finger connector is checked separately before it is scheduled.

    Args:
        scene: Existing full robot/object planning scene.
        static: Existing static robot/table checker.
        start: Actual preceding full configuration.
        original: Original endpoint supplying unchanged fingers.
        pose: Required hand-flange transform in world coordinates.
        phase: Existing grasp-phase collision policy.
        source: Observed object transform.
        options: Existing resolution and search budget.
        canceled: Owner cancellation callback.

    Returns:
        Connected full endpoint and continuation diagnostics.

    Raises:
        CandidatePlanningFailure: IK or the commanded connector is infeasible.
        TimeoutError: The existing planning deadline expired.
        InterruptedError: The owner canceled planning.
    """
    side = scene.sides[0]
    scene.configure(start, phase, source)
    policy = EdgePolicy(
        scene,
        start,
        original,
        full=True,
        resolution=min(options["resolution"], DEFAULTS["arm_step"]),
        deadline=time.monotonic() + options["timeout_s"],
        canceled=canceled,
    )

    def guarded_cancel() -> bool:
        policy.guard()
        return False

    paths, report = continuations(scene.robot, static, side, start, pose, phase, guarded_cancel, edge_checker=policy)
    endpoint = paths[0][-1].copy()
    endpoint[side_slice(side)][6:] = original[side_slice(side)][6:]
    transition(scene, start, endpoint, options, canceled)
    return endpoint, report


def forward_placement(
    scene: object,
    static: object,
    start: np.ndarray,
    preplace_pose: np.ndarray,
    place_pose: np.ndarray,
    held: np.ndarray,
    source: np.ndarray,
    options: dict,
    canceled: Callable[[], bool],
) -> tuple[dict, list[dict]]:
    """Continue to Preplace and Place without constraining their joint-space branch.

    All arm edges use the existing attached-object collision scene and resolutions.
    A failed continuation is reported to the owner's existing checked RRT fallback.

    Args:
        scene: Existing full robot/object planning scene.
        static: Existing static robot/table checker.
        start: Actual reorientation endpoint.
        preplace_pose: Required Preplace hand-flange transform.
        place_pose: Required Place hand-flange transform.
        held: Resolved Squeeze configuration and finger posture.
        source: Original object transform for the grasp attachment.
        options: Existing resolution and search budget.
        canceled: Owner cancellation callback.

    Returns:
        Transport/Place paths and their continuation reports.

    Raises:
        CandidatePlanningFailure: A Cartesian route is infeasible.
        TimeoutError: The existing planning deadline expired.
        InterruptedError: The owner canceled planning.
    """
    robot, side = scene.robot, scene.sides[0]
    scene.configure(held, "squeeze", source)
    pairs = contacts(scene.query(held).hand)
    attachment = np.linalg.solve(robot.fk(held, side), source)
    paths = {"transport": None, "place": None}
    reports = []
    previous = start
    for phase, pose in (("transport", preplace_pose), ("place", place_pose)):
        scene.configure(previous, "carry", source, attachment=attachment, allowed_pairs=pairs)
        policy = EdgePolicy(
            scene,
            previous,
            previous,
            full=True,
            resolution=min(options["resolution"], DEFAULTS["arm_step"]),
            deadline=time.monotonic() + options["timeout_s"],
            canceled=canceled,
        )

        def guarded_cancel() -> bool:
            policy.guard()
            return False

        options_paths, report = continuations(
            robot, static, side, previous, pose, phase, guarded_cancel, edge_checker=policy
        )
        paths[phase] = options_paths[0]
        previous = paths[phase][-1]
        report.update(endpoint_policy="forward_cartesian", attachment=attachment.tolist(), allowed_pairs=sorted(pairs))
        reports.append(report)
    return paths, reports


def resolved_branch(
    robot: object,
    static: object,
    chosen: dict,
    endpoints: dict,
    current: np.ndarray,
    side: str | list[str],
    place_method: str,
) -> dict:
    """Refresh actual endpoint records while retaining original seed provenance.

    Args:
        robot: Canonical dual-arm model.
        static: Existing endpoint collision checker.
        chosen: Unmodified source branch selection.
        endpoints: Actual newly connected full configurations.
        current: Captured initial configuration for effort scoring.
        side: Active arm.
        place_method: Forward Cartesian or retained RRT fallback provenance.

    Returns:
        Selection fields to publish only after complete planning succeeds.

    Raises:
        CandidatePlanningFailure: A resolved endpoint fails the existing collision policy.
    """
    sides = [side] if isinstance(side, str) else side
    paired = len(sides) == 2
    arm = np.concatenate([np.arange(56)[side_slice(s, True)] for s in sides])

    def wrists(q: np.ndarray) -> object:
        values = {s: robot.fk(q, s).tolist() for s in sides}
        return values if paired else values[sides[0]]

    def diagnostics(q: np.ndarray, target: object, method: str) -> dict:
        values = {
            s: dict(
                accepted=True,
                **residual(robot.fk(q, s), np.asarray(target[s] if paired else target)),
                method=method,
                collision_checked=True,
            )
            for s in sides
        }
        return values if paired else values[sides[0]]

    def postures(q: np.ndarray) -> dict:
        values = {s: posture(robot, q, s) for s in sides}
        return values if paired else values[sides[0]]

    result = dict(stages={})
    for phase in ("pregrasp", "grasp", "squeeze"):
        q = endpoints[phase]
        rows = static.check_static_contacts(q)
        bad = forbidden_contacts(rows, side, phase=phase, simulation_planning=True)
        if bad:
            raise CandidatePlanningFailure(phase, dict(reason="resolved_endpoint_collision", contacts=bad))
        target = wrists(np.asarray(chosen["stages"][phase]["q56"]))
        result["stages"][phase] = dict(
            q56=q.tolist(),
            contacts=rows,
            forbidden_contacts=bad,
            ik=diagnostics(q, target, "forward_cartesian"),
        )
    place = deepcopy(chosen["placement"])
    q = endpoints["place"]
    rows = static.check_static_contacts(q)
    bad = forbidden_contacts(rows, side, phase="squeeze", simulation_planning=True)
    if bad:
        raise CandidatePlanningFailure("place", dict(reason="resolved_endpoint_collision", contacts=bad))
    entry = dict(
        q56=q.tolist(),
        arm_positions_rad=q[arm].tolist(),
        seed_index=place.get("seed_index"),
        posture=postures(q),
        ik=diagnostics(q, place["T_world_hand_place"], place_method),
    )
    place.update(
        **entry,
        source_held_q56=endpoints["squeeze"].tolist(),
        T_world_hand_source_held=wrists(endpoints["squeeze"]),
        attempts=[dict(**entry, accepted=True, reason="accepted", contacts=rows, forbidden_contacts=bad)],
        feasible_branches=[entry],
        endpoint_policy=place_method,
    )
    delta = endpoints["grasp"][arm] - current[arm]
    result.update(
        placement=place,
        effort=float(delta @ delta),
        delta_rad=(
            {s: (endpoints["grasp"][side_slice(s, True)] - current[side_slice(s, True)]).tolist() for s in sides}
            if paired
            else delta.tolist()
        ),
        crx_target_rad=(
            {s: endpoints["grasp"][side_slice(s, True)].tolist() for s in sides}
            if paired
            else endpoints["grasp"][arm].tolist()
        ),
        branch_score=sum(branch_score(robot, endpoints["grasp"], current, s) for s in sides),
        posture=postures(endpoints["grasp"]),
        endpoint_resolution=dict(
            method="forward_cartesian",
            original_seed_index=chosen["seed_index"],
            original_place_seed_index=chosen["placement"].get("seed_index"),
            original_grasp_q56=chosen["stages"]["grasp"]["q56"],
            original_place_q56=chosen["placement"]["q56"],
            original_effort=chosen["effort"],
        ),
    )
    return result


def check_placement_fallback(
    scene: object,
    paths: dict,
    held: np.ndarray,
    source: np.ndarray,
    options: dict,
    canceled: Callable[[], bool],
) -> None:
    """Check a retained fallback with the same attachment policy as forward IK.

    Args:
        scene: Existing full robot/object planning scene.
        paths: Actual Transport and Place waypoint sequences.
        held: Resolved Squeeze configuration.
        source: Original object transform.
        options: Existing edge resolution and planning budget.
        canceled: Owner cancellation callback.

    Raises:
        CandidatePlanningFailure: A fallback edge violates the existing scene policy.
        TimeoutError: The existing validation budget expires.
        InterruptedError: The owner cancels planning.
    """
    side = scene.sides[0]
    scene.configure(held, "squeeze", source)
    pairs = contacts(scene.query(held).hand)
    attachment = np.linalg.solve(scene.robot.fk(held, side), source)
    for phase, points in paths.items():
        scene.configure(points[0], "carry", source, attachment=attachment, allowed_pairs=pairs)
        policy = EdgePolicy(
            scene,
            points[0],
            points[-1],
            full=True,
            resolution=min(options["resolution"], DEFAULTS["arm_step"]),
            deadline=time.monotonic() + options["timeout_s"],
            canceled=canceled,
        )
        for start, end in zip(points, points[1:]):
            if not policy(start, end):
                raise CandidatePlanningFailure(
                    phase, dict(reason="fallback_edge_collision", collision=policy.last_failure)
                )
