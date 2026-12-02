"""Stage-aware single-arm episode; execution/physics and publication stay external."""

from copy import deepcopy
import math

import numpy as np

from ada_grasp_ctrl.experiments.right_ros_contract import side_names
from ada_grasp_ctrl.ros_execution.shared_packet import stage_reference


def scheduled_stage(phase: str) -> int | None:
    """Map the existing carry/place schedule to isolated controller stages."""
    if phase in ("lift", "reorient", "transport", "preplace"):
        return 3
    if phase in ("place", "settle"):
        return 4
    return None


def settings(config: dict, override: dict | None = None) -> dict:
    """Resolve the isolated target with its existing validation, once per execution."""
    from ada_grasp_ctrl.dual_mpc.config import load_config
    from ada_grasp_ctrl.dual_mpc.grasp_controller import GraspControllerParameters

    values = {**config.get("mpc", {}), **(override or {})}
    overrides = list(values.get("overrides", ()))
    if "target_normal_force" in values:
        overrides.append(f"task.control.final_sum_force={values['target_normal_force']}")
    resolved = load_config(overrides)
    parameters = GraspControllerParameters.from_config(resolved.task.control)
    return dict(
        enabled=bool(values.get("enabled", False)), target_normal_force=parameters.final_sum_force, overrides=overrides
    )


def dispatch(plan: dict, requested: dict) -> dict:
    """Select first; bimanual selections retain nominal execution."""
    identity = plan.get("plan_identity", plan)
    sides = identity["active_arms"]
    active = requested["enabled"] and len(sides) == 1
    nominal = plan.get("nominal_plan", plan)
    offset = next(
        (r["selected_offset_mm"] for r in nominal.get("planning_reports", []) if "selected_offset_mm" in r), 0
    )
    return dict(
        requested=bool(requested["enabled"]),
        active=active,
        mode=identity.get("mode", plan.get("execution_mode")),
        side=sides[0] if len(sides) == 1 else None,
        target_normal_force=requested["target_normal_force"],
        start_stage="pregrasp" if offset else "grasp",
        selected_offset_mm=offset,
        status="pending" if active else "nominal",
        reason="single_arm" if active else "bimanual_nominal" if requested["enabled"] else "disabled",
    )


def validate_execution(plan: dict, requested: dict) -> dict:
    """Require an existing full nominal carry path for active simulation MPC.

    The optional online RRT simulation prefix needs carry replanning and a new
    attachment. The operator explicitly deferred that combination for Phase 2.
    """
    info = dispatch(plan, requested)
    if info["active"] and plan.get("placement_planner") == "rrt_connect":
        raise ValueError(
            "Single-arm MPC with simulation --placement-planner rrt_connect is not supported in Phase 2: "
            "it requires online carry replanning and an updated attachment. "
            "Use the default fully planned simulation path, or disable MPC."
        )
    return info


def episode_references(plan: dict, side: str, start_stage: str) -> tuple[np.ndarray, np.ndarray]:
    """Sample selected nominal geometry at 10 Hz, retaining the Squeeze ramp length."""
    stages = plan["schedule"]["stages"]
    begin = next(i for i, s in enumerate(stages) if s["phase"] == start_stage)
    end = next(i for i, s in enumerate(stages) if s["phase"] == "squeeze")
    approach, squeeze = [], []
    for stage in stages[begin : end + 1]:
        target = squeeze if stage["phase"] == "squeeze" else approach
        duration = stage["duration_s"]
        for index in range(max(1, math.ceil(duration / 0.1))):
            target.append(
                stage_reference(stage, side, stage["arms"][side]["start_positions_rad"], (index + 1) * 0.1, duration)
            )
    return np.asarray(approach), np.asarray(squeeze)


class Episode:
    """One persistent isolated controller, driven only by the caller's control clock."""

    def __init__(self, scene: object, plan: dict, requested: dict, q56: np.ndarray) -> None:
        from ada_grasp_ctrl.robot_environment.model import side_slice
        from ada_grasp_ctrl.dual_mpc import Controller, make_runner
        from ada_grasp_ctrl.experiments.dual_arm_native_control import ActiveKinematics, ActiveRobot
        from ada_grasp_ctrl.utils.robot_adaptor import RobotAdaptor

        self.info = dispatch(plan, requested)
        self.side = self.info["side"]
        self.names = tuple(sum(side_names(self.side), ()))
        self.block = side_slice(self.side)
        robot = ActiveRobot(scene, self.side)
        model = ActiveKinematics(scene.robot, self.side, q56)
        adaptor = RobotAdaptor(model, robot.dof_names, robot.doa_names, robot.doa2dof_matrix)
        approach, squeeze = episode_references(plan, self.side, self.info["start_stage"])
        overrides = [
            *requested.get("overrides", ()),
            f"task.control.final_sum_force={requested['target_normal_force']}",
        ]
        self.runner = make_runner(robot, adaptor, approach, squeeze, overrides=overrides)
        self.controller = Controller("ours")
        self.controller.reset(self.runner)
        self.index = 0
        self.completed = False
        self.grasp_complete = False
        self.full_placement = any(s["phase"] == "place" for s in plan["schedule"]["stages"])
        self.previous_command = None
        self.last = None

    def step(
        self,
        now: float,
        measured: np.ndarray,
        commanded: np.ndarray,
        observation: object,
        *,
        hardware: bool = False,
        phase: str | None = None,
        reference: np.ndarray | None = None,
        reference_time: float | None = None,
    ) -> dict:
        """Evaluate real contacts and retain core completion, budget and failure decisions."""
        from ada_grasp_ctrl.tasks.control_eval_func.episode_runner import EpisodeStep

        contacts = observation.controller_contacts(observation.timestamp)
        if any(c["hand_side"] != self.side for c in contacts):
            raise ValueError("MPC contact side differs from selected side")
        forces = np.asarray([c["contact_force"][:3] for c in contacts]).reshape(-1, 3)
        stage = scheduled_stage(phase) if self.full_placement and self.grasp_complete else None
        extended_stage2 = stage == 3 and not hardware
        if extended_stage2:
            stage = 2
        waypoint = min(self.index, len(self.runner.qpos_path) - 1)
        state = EpisodeStep(
            self.index,
            waypoint,
            self.runner.qpos_path[waypoint] if stage is None else np.asarray(reference),
            measured,
            commanded,
            contacts,
            np.full(7, np.nan),
            forces,
            float(forces[:, 0].sum()),
        )
        diagnostic = dict(
            phase=phase,
            reference_time_s=reference_time,
            index=self.index,
            time_s=now,
            current_sum_force=state.current_sum_force,
            contact_count=len(contacts),
            contact_source=observation.source,
            reference_index=waypoint,
            native_stage=self.controller.policy.stage,
            path_length=len(self.runner.qpos_path),
            max_steps=self.controller.max_steps(),
            final_sum_force=self.controller.policy.final_sum_force,
        )
        if not self.grasp_complete and self.controller.should_stop(state):
            self.grasp_complete = True
            self.completed = not self.full_placement
            self.previous_command = commanded.copy()
            if self.completed:
                self.info["end_s"] = now
            self.info.update(
                status="grasp_complete" if self.full_placement else "completed",
                grasp_end_s=now,
                final_measured=measured.tolist(),
            )
            return dict(
                complete=self.completed,
                grasp_complete=True,
                command=None,
                diagnostics={**diagnostic, "termination": "native_complete"},
            )
        if self.grasp_complete and stage is None:
            return dict(complete=self.completed, grasp_complete=True, command=None, diagnostics=diagnostic)
        if not self.grasp_complete and self.index >= self.controller.max_steps():
            raise ValueError("Ours native timeout: native termination not achieved")
        offset = len(self.runner.grasp_ctrl.r_data["solver_diagnostics"])
        if (stage is not None or not hardware) and self.previous_command is not None:
            self.controller.policy.last_delta_qpos_a = commanded - self.previous_command
        self.previous_command = commanded.copy()
        control = self.controller.step(
            state, observation, 0.1, timestamp=observation.timestamp, stage=stage, extended_stage2=extended_stage2
        )
        outcomes = self.runner.grasp_ctrl.r_data["solver_diagnostics"][offset:]
        diagnostic.update(
            control.diagnostics, solver_outcomes=outcomes, solver_degraded=self.runner.grasp_ctrl.solver_degraded
        )
        # Preserve the existing native hardware boundary's rejection of degraded solves.
        if hardware and any(not d["accepted"] for d in outcomes):
            raise ValueError("Native solver rejected/degraded; execution boundary rejects candidate")
        self.last = control.target_qpos_a.copy()
        self.index += 1
        self.info.update(status="active", solver_degraded=self.runner.grasp_ctrl.solver_degraded)
        return dict(
            complete=False, grasp_complete=self.grasp_complete, command=self.last.tolist(), diagnostics=diagnostic
        )

    def finish_placement(self, now: float, commanded: np.ndarray, measured: np.ndarray) -> None:
        """End at the executor's Place/Settle boundary, with no force/arrival gate."""
        self.runner.grasp_ctrl.reset_placement_warm_start("stage_exit")
        self.completed = True
        self.info.update(
            status="completed",
            end_s=now,
            final_command=commanded.tolist(),
            final_measured=measured.tolist(),
            termination="placement_schedule_complete",
        )


def runtime_stage(
    original: dict,
    side: str,
    previous: np.ndarray,
    held: np.ndarray,
    *,
    packet: dict | None = None,
    limits: dict | None = None,
    adaptive_release: bool = False,
) -> dict:
    """Connect to retained nominal arm waypoints and keep fingers until normal Release.

    Only a runtime copy changes. Existing timing helpers retime the boundary and
    release; nominal arm geometry, object attachment and reviewed identity stay intact.
    """
    from ada_grasp_ctrl.ros_execution.start_alignment import alignment_stage

    stage = deepcopy(original)
    phase = stage["phase"]
    holding = phase not in ("release", "release_1", "release_2", "retreat", "retreat_lift", "return")
    data = stage["arms"][side]
    data["start_positions_rad"] = list(previous)
    points = stage.get("waypoints_rad", [{side: data["positions_rad"].copy()}])
    for point in points:
        if adaptive_release and phase in ("release", "release_1", "release_2"):
            point[side][:6] = list(previous[:6])
        if holding:
            point[side][6:] = list(held)
    data["positions_rad"] = list(points[-1][side])
    stage["waypoints_rad"] = points
    # Constant held-finger offsets do not change velocities. Retime only segments
    # whose displacement changed, preserving nominal dwell and all other timing.
    old_cursor = original["arms"][side]["start_positions_rad"]
    cursor = list(previous)
    old_points = original.get("waypoints_rad", [{side: original["arms"][side]["positions_rad"]}])
    durations = list(original.get("segment_durations_s", [original["duration_s"]]))
    if "rounded_path" in stage:
        # Existing rounded paths occur only after release (retreat). Preserve the
        # arm control polygon and change only the actual boundary, if necessary.
        from ada_grasp_ctrl.ros_execution.rounded_path import required_duration
        from ada_grasp_ctrl.ros_execution.trajectory import bounds

        primitives = stage["rounded_path"]
        primitives[0]["controls"][side][0] = list(previous)
        if holding:
            for primitive in primitives:
                for point in primitive["controls"][side]:
                    point[6:] = list(held)
        policy = packet["schedule"]["policies_by_arm"][side]
        required = max(
            required_duration(primitives, side, bounds(model[side], policy), 0.01)
            for model in (limits, packet["model_limits"])
        )
        ticks = [max(original["segment_ticks"][0], math.ceil(required / 0.01))]
    else:
        ticks = list(original.get("segment_ticks", []))
        for index, (point, old_point) in enumerate(zip(points, old_points)):
            delta = np.asarray(point[side]) - cursor
            old_delta = np.asarray(old_point[side]) - old_cursor
            if not np.allclose(delta, old_delta, atol=1e-12, rtol=0):
                if packet is not None:
                    segment = alignment_stage({side: cursor}, {side: point[side]}, [side], limits, packet)
                    ticks[index] = max(ticks[index], segment["segment_ticks"][0])
                else:
                    import argparse
                    from ada_grasp_ctrl.experiments.right_ros_sender import motion_duration
                    from ada_grasp_ctrl.ros_execution.settings import DEFAULTS

                    durations[index] = max(
                        durations[index],
                        motion_duration(cursor, point[side], argparse.Namespace(**DEFAULTS, minimum_duration=0.0)),
                    )
            cursor, old_cursor = point[side], old_point[side]
    if packet is not None:
        # Retain the original final stationary tick and existing stage minimum.
        extra = original.get("ticks", round(original["duration_s"] / 0.01)) - sum(original["segment_ticks"])
        stage.update(
            segment_ticks=ticks,
            ticks=sum(ticks) + extra,
            duration_s=(sum(ticks) + extra) * 0.01,
            segment_durations_s=[t * 0.01 for t in ticks],
        )
    else:
        stage.update(duration_s=sum(durations), segment_durations_s=durations)
    dwell = original["settled_time"] - original["stage_end_time"]
    stage["stage_end_time"] = stage["stage_start_time"] + stage["duration_s"]
    stage["settled_time"] = stage["stage_end_time"] + dwell
    return stage
