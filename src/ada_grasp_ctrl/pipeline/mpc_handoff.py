"""Checked runtime stage copies and adaptive Retreat through the existing planner."""

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

import numpy as np


def carry_stages(packet: dict, side: str, goal: list, limits: dict) -> list[dict]:
    """Prepare runtime timing outside the publication clock, preserving source geometry."""
    from .mpc_episode import runtime_stage

    previous, held = np.asarray(goal), np.asarray(goal[6:])
    stages = packet["schedule"]["stages"]
    end = next(i for i, stage in enumerate(stages) if stage["phase"] == "squeeze")
    result = []
    for original in stages[end + 1 :]:
        if any(s["phase"] == "place" for s in stages) and original["phase"].startswith(("release", "retreat")):
            break
        stage = runtime_stage(original, side, previous, held, packet=packet, limits=limits)
        result.append(stage)
        previous = np.asarray(stage["arms"][side]["positions_rad"])
    return result


def release_stages(packet: dict, side: str, goal: list, limits: dict) -> list[dict]:
    """Connect release from the bounded placement command; Retreat awaits feedback."""
    from .mpc_episode import runtime_stage

    previous = np.asarray(goal)
    stages = packet["schedule"]["stages"]
    begin = next(i for i, stage in enumerate(stages) if stage["phase"] in ("release", "release_1"))
    result = []
    for original in stages[begin:]:
        if not original["phase"].startswith("release"):
            break
        stage = runtime_stage(
            original, side, previous, previous[6:], packet=packet, limits=limits, adaptive_release=True
        )
        result.append(stage)
        previous = np.asarray(stage["arms"][side]["positions_rad"])
    return result


class CarryChecks:
    """Worker-owned collision data, separate from the command and physics owners."""

    def __init__(self, packet: dict, robot: object, table_plane: str) -> None:
        from ada_grasp_ctrl.grasp_selection.adapters.dexlearn import read_json
        from ada_grasp_ctrl.ros_execution.start_alignment import placement_scene
        from .dual_scene import live_scene

        self.packet, self.robot = packet, robot
        self.side = packet["plan_identity"]["active_arms"][0]
        self.nominal = packet.get("nominal_plan")
        if self.nominal:
            self.robot, self.scene, _, self.options = placement_scene(packet, lambda: False)
        else:
            state = dict(
                full_joint_names=list(robot.joint_names),
                full_positions_rad=sum((packet["snapshot"][s]["positions_rad"] for s in ("left", "right")), []),
            )
            _, self.static = live_scene(robot.directory, state, read_json(Path(table_plane)))

    def validate(self, stages: list[dict], feedback: dict) -> dict:
        """Check measured/commanded passive geometry and the retained nominal attachment.

        Failure uses the incumbent collision exception; no search or fallback is run.
        """
        from ada_grasp_ctrl.robot_environment.model import side_slice
        from .placement_execution import check_reference

        initial = np.concatenate([self.packet["snapshot"][s]["positions_rad"] for s in ("left", "right")])
        reports = []
        for passive_measured in (True, False):
            q = initial.copy()
            for side in ("left", "right"):
                if passive_measured or side == self.side:
                    q[side_slice(side)] = feedback[side]["positions_rad"]
            if not self.nominal:
                checked = {}
                # Use the same static robot/table policy as nominal grasp planning.
                check_reference(
                    self.robot,
                    self.static,
                    dict(active_arms=[self.side], initial_q56=q.tolist(), schedule=dict(stages=stages)),
                    lambda: False,
                    checked,
                )
                reports.append(checked)
                continue
            checked = check_single_placement_stages(
                self.scene, self.nominal, self.side, q, stages, self.options, lambda: False
            )
            reports.extend(dict(item, passive_measured=passive_measured) for item in checked)
        return dict(
            status="success",
            method="existing_connection_checks",
            reports=reports,
            attachment="unchanged_nominal",
            replanned=False,
        )


def check_single_placement_stages(
    scene: object,
    nominal: dict,
    side: str,
    q: np.ndarray,
    stages: list[dict],
    options: dict,
    canceled: Callable[[], bool],
) -> list[dict]:
    """Check retained single-arm waypoints with a fixed passive configuration and the original phase policies."""
    from ada_grasp_ctrl.robot_environment.model import side_slice
    from ada_grasp_ctrl.motion_planning.placement_collision import contacts
    from .rrt_placement import transition

    block = side_slice(side)
    reports = []
    source = np.asarray(nominal["source_object_pose"])
    squeeze = np.asarray(nominal["nominal_endpoints"]["squeeze"])
    scene.configure(squeeze, "squeeze", source)
    pairs = set(contacts(scene.query(squeeze).hand))
    attachment = np.linalg.solve(np.asarray(nominal["attachments"][side]), np.eye(4))
    for stage in stages:
        phase = stage["phase"]
        start = q.copy()
        start[block] = stage["arms"][side]["start_positions_rad"]
        pose = np.asarray(stage["nominal_object_start"])
        if phase in ("lift", "reorient", "transport", "place"):
            clearance = nominal["clearance_settings"]
            scene.configure(
                start,
                "carry",
                pose,
                attachment=attachment,
                allowed_pairs=pairs,
                table_plane=np.asarray(nominal["target"]["table_plane_world"]),
                table_clearance=clearance["transport_robot_min_m"] if phase in ("transport", "reorient") else 0,
                object_table_clearance=clearance["transport_object_min_m"] if phase in ("transport", "reorient") else 0,
            )
        else:
            if phase == "retreat":
                scene.configure(start, "grasp", pose)
                pairs = set(contacts(scene.query(start).hand))
            mode = "release" if phase.startswith("release") or phase == "post_release_observation" else phase
            scene.configure(start, mode, pose, allowed_pairs=pairs)
        before = scene.queries
        # Validate the changed actual-state boundary, avoiding a fictitious
        # stationary retreat edge (the original policy requires separation).
        if not np.array_equal(q, start):
            transition(scene, q, start, options, canceled)
        if phase == "retreat":
            q = check_retreat(scene, stage, start, side, options)
        else:
            q = start
            for point in stage["waypoints_rad"]:
                goal = q.copy()
                goal[block] = point[side]
                transition(scene, q, goal, options, canceled)
                q = goal
        reports.append(dict(phase=phase, collision_queries=scene.queries - before))
    return reports


def check_retreat(
    scene: object,
    stage: dict,
    start: np.ndarray,
    side: str | list[str],
    options: dict,
    canceled: object = lambda: False,
) -> np.ndarray:
    """Retain the existing whole-path initial separation rule and curve sample bounds."""
    import time
    from ada_grasp_ctrl.motion_planning.placement_collision import EdgePolicy
    from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure
    from ada_grasp_ctrl.robot_environment.model import side_slice
    from ada_grasp_ctrl.ros_execution.rounded_path import point_at
    from ada_grasp_ctrl.ros_execution.settings import DEFAULTS

    sides = [side] if isinstance(side, str) else side
    goal = start.copy()
    for active in sides:
        goal[side_slice(active)] = stage["arms"][active]["positions_rad"]
    policy = EdgePolicy(
        scene,
        start,
        goal,
        full=True,
        resolution=min(options["resolution"], DEFAULTS["hand_step"]),
        deadline=time.monotonic() + options["timeout_s"],
        canceled=canceled,
    )
    primitives = stage.get("rounded_path")
    if primitives is None:
        previous = {s: start[side_slice(s)].tolist() for s in sides}
        primitives = []
        for point in stage["waypoints_rad"]:
            primitives.append(dict(controls={s: [previous[s], point[s]] for s in sides}))
            previous = point
    samples = [start]
    for primitive in primitives:
        count = max(
            1,
            max(
                int(np.ceil((len(controls) - 1) * np.max(np.abs(np.diff(controls, axis=0))) / policy.resolution))
                for controls in primitive["controls"].values()
            ),
        )
        for index in range(1, count + 1):
            q = start.copy()
            for active in sides:
                q[side_slice(active)] = point_at(primitive["controls"][active], index / count)
            samples.append(q)
    if not policy.check_samples(samples):
        raise CandidatePlanningFailure(
            "retreat", f"retained transition collision/separation failure: {policy.last_failure}"
        )
    return goal


def simulation_grasp_state(executor: object) -> tuple[np.ndarray, np.ndarray]:
    """Keep measured planning geometry distinct from the applied motor deflection."""
    from .simulation_planning_state import planning_state
    from ada_grasp_ctrl.robot_environment.model import side_slice

    measured = planning_state(
        executor.scene.robot,
        executor.sim.configuration(),
        phase="lift",
        caller="mpc_grasp_handoff",
        records=executor.result.setdefault("planning_state_adjustments", []),
    )
    block = side_slice(executor.mpc.side)
    applied = executor.sim.targets[block].copy()
    previous = applied.copy()
    previous[:6] = measured[block][:6]
    executor.result["mpc_grasp_handoff"] = dict(
        measured_q56=measured.tolist(),
        applied_command=applied.tolist(),
        planning_geometry="measured",
        control_hand="last_applied_command",
    )
    return previous, measured


def simulation_stage(executor: object, stage: dict) -> None:
    """Reuse nominal static checks on each changed simulation carry/release stage."""
    from .placement_execution import check_reference

    checked = {}
    plan = deepcopy(executor.plan)
    plan["schedule"]["stages"] = [stage]
    check_reference(executor.scene.robot, executor.mpc_static, plan, executor.cancel.is_set, checked)
    if executor.mpc.full_placement and not executor.mpc.completed:
        # Retain commanded/reference checks above, and use the measured held
        # snapshot for planning geometry without resetting motor deflection.
        from ada_grasp_ctrl.robot_environment.model import side_slice

        held = executor.mpc_held_geometry[side_slice(executor.mpc.side)][6:]
        geometry = deepcopy(plan)
        measured_stage = geometry["schedule"]["stages"][0]
        arm = measured_stage["arms"][executor.mpc.side]
        arm["start_positions_rad"][6:] = held.tolist()
        arm["positions_rad"][6:] = held.tolist()
        for point in measured_stage.get("waypoints_rad", []):
            point[executor.mpc.side][6:] = held.tolist()
        actual_checks = {}
        check_reference(executor.scene.robot, executor.mpc_static, geometry, executor.cancel.is_set, actual_checks)
        checked["measured_held_geometry"] = actual_checks
    if (
        executor.mpc.full_placement
        and executor.mpc.completed
        and stage["phase"] in ("release", "release_1", "release_2", "retreat", "retreat_lift", "return")
    ):
        from ada_grasp_ctrl.motion_planning.placement_collision import PlanningScene, contacts
        from ada_grasp_ctrl.placement.observation import ObjectObservation, collision_scene
        from ada_grasp_ctrl.robot_environment.model import side_slice
        from .observation import read_observation
        from .rrt_placement import settings, transition

        # Use the same observation/nominal target scene as prepare_retreat. Actual
        # object truth stays out of control and runtime collision geometry.
        source = next(Path(p).parent for p in executor.plan["references"] if Path(p).name == "settled_state.npz")
        _, points, _ = read_observation(source / "object")
        observation = ObjectObservation.from_points(points)
        target = executor.plan["target"]
        plane = dict(normal_xyz=target["table_plane_world"][:3], d=target["table_plane_world"][3])
        from .simulation_planning_state import planning_state

        measured = planning_state(
            executor.scene.robot,
            executor.sim.configuration(),
            phase=stage["phase"],
            caller="simulation_stage",
            records=executor.result.setdefault("planning_state_adjustments", []),
        )
        sim = collision_scene(executor.scene.robot, measured, observation, plane, target["table"])
        scene = PlanningScene(sim, executor.mpc.side, simulation_planning=True)
        destination = np.asarray(target["Delta_T"]) @ observation.source_pose
        options = settings(executor.config)
        start = measured.copy()
        block = side_slice(executor.mpc.side)
        start[block] = stage["arms"][executor.mpc.side]["start_positions_rad"]
        scene.configure(start, "grasp", destination)
        pairs = set(contacts(scene.query(start).hand))
        scene.configure(
            start, "release" if stage["phase"].startswith("release") else "retreat", destination, allowed_pairs=pairs
        )
        if not np.array_equal(measured, start):
            transition(scene, measured, start, options, executor.cancel.is_set)
        if stage["phase"] in ("retreat", "retreat_lift", "return"):
            check_retreat(scene, stage, start, executor.mpc.side, options)
        else:
            cursor = start
            for point in stage["waypoints_rad"]:
                goal = cursor.copy()
                goal[block] = point[executor.mpc.side]
                transition(scene, cursor, goal, options, executor.cancel.is_set)
                cursor = goal
        checked["adaptive_connection"] = dict(
            status="success", attachment="unchanged_nominal", collision_queries=scene.queries
        )
    executor.result.setdefault("mpc_runtime_stages", []).append(dict(stage=stage, checks=checked))
