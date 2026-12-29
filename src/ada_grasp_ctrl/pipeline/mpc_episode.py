"""Stage-aware single-arm episode; execution/physics and publication stay external."""

from copy import deepcopy
import math

import numpy as np

from ada_grasp_ctrl.dual_mpc.controller import CONTROL_DT
from ada_grasp_ctrl.experiments.right_ros_contract import side_names
from ada_grasp_ctrl.ros_execution.shared_packet import stage_reference

from .closing import ClosingClock, DEFAULT_SPEED, WAIT_SECONDS, ticks
from .shared_timing import _number

DEFAULT_LIFT_POSTURE_GROUP = "E"


def scheduled_stage(phase: str) -> int | None:
    """Map the existing carry/place schedule to isolated controller stages."""
    if phase in ("lift", "reorient", "transport", "preplace"):
        return 3
    if phase in ("place", "settle"):
        return 4
    return None


def required_contact_fingers(mode: str, side: str) -> frozenset[str]:
    """Resolve verified HUGS mode digits on the selected physical Sharpa hand.

    Args:
        mode: Effective execution mode after candidate mirroring.
        side: Selected physical hand side.

    Returns:
        Side-qualified required digit identities.

    Raises:
        ValueError: On an unknown mode or a mode inconsistent with the active side.
    """
    from ada_grasp_ctrl.contact.force_display import FINGERS

    modes = {f"{side}_{family}": FINGERS[:count] for family, count in (("two", 2), ("three", 3), ("full", 5))}
    if side not in ("left", "right") or mode not in modes:
        raise ValueError(f"Unsupported or ambiguous simulation MPC contact mapping: mode={mode!r}, side={side!r}")
    return frozenset(f"{side}_{finger}" for finger in modes[mode])


def object_contact_fingers(contacts: list[dict], side: str) -> frozenset[str]:
    """Classify canonical whole-hand adapter contacts, including proximal links.

    Args:
        contacts: Validated contacts from the selected object's whole-hand adapter.
        side: Selected physical hand side.

    Returns:
        Deduplicated side-qualified digits in this observation.

    The adapter already excludes self, table, arm and other-object contacts and
    canonicalizes body1 as the hand. Use its valid physical contacts directly,
    without the force display's compressive-load cutoff or contact accumulation.
    """
    from ada_grasp_ctrl.contact.force_display import FINGERS

    return frozenset(
        f"{side}_{finger}"
        for contact in contacts
        if contact["hand_side"] == side
        for finger in FINGERS
        if contact["body1_name"].startswith(f"{side}_{finger}_")
    )


def settings(config: dict, override: dict | None = None, *, plan: dict | None = None) -> dict:
    """Resolve the isolated target with its existing validation, once per execution."""
    from ada_grasp_ctrl.dual_mpc.config import load_config
    from ada_grasp_ctrl.dual_mpc.grasp_controller import GraspControllerParameters

    values = {**config.get("mpc", {}), **(override or {})}
    overrides = list(values.get("overrides", ()))
    policy = {}
    if config.get("simplified") and config.get("environment", "simulation") == "simulation":
        mode = values.get("mode", "load_adaptive")
        if mode not in ("coorgrasp", "load_adaptive"):
            raise ValueError(f"Unknown simplified MPC mode: {mode}")
        values.setdefault("target_normal_force", 5.0 if mode == "load_adaptive" else 15.0)
        policy = dict(mode=mode, lock_rp=bool(values.get("lock_rp", False)))
        native = False
        if mode == "load_adaptive" and "squeeze_strategy" in values:
            if values["squeeze_strategy"] not in ("A", "B", "C"):
                raise ValueError("Unknown squeeze_strategy")
            policy["squeeze_strategy"] = values["squeeze_strategy"]
            if "squeeze_reference_ratio" in values:
                policy["squeeze_reference_ratio"] = float(values["squeeze_reference_ratio"])
        if mode == "load_adaptive":
            # Only the single-arm vertical grasp workflow ends at Hold. Placement
            # schedules and explicit historical search experiments stay isolated.
            eligible = (
                values.get("enabled")
                and plan is not None
                and plan.get("workflow") == "me231a_grasp"
                and plan.get("environment") == "simulation"
                and len(plan.get("active_arms", ())) == 1
            )
            if eligible:
                default = "legacy" if values.get("squeeze_strategy", "A") != "A" else "WR-REF-NATIVE"
                profile = values.get("adaptive_profile", default)
                if profile not in ("legacy", "WR-REF-NATIVE"):
                    raise ValueError(f"Unknown adaptive profile: {profile}")
                policy["adaptive_profile"] = profile
                native = profile == "WR-REF-NATIVE"
                if native:
                    group = values.get("lift_posture_group", DEFAULT_LIFT_POSTURE_GROUP)
                    if group not in ("A", "E"):
                        raise ValueError(f"Unknown Lift posture group: {group}")
                    speed = values.get("closing_speed", DEFAULT_SPEED)
                    adjustment = plan.get("pose_adjustment") or {}
                    ratio = adjustment.get("squeeze_extrapolate_ratio", values.get("squeeze_reference_ratio", 1.0))
                    policy.update(
                        squeeze_strategy="A",
                        squeeze_reference_ratio=_number(ratio, "mpc.squeeze_reference_ratio", positive=True),
                        closing_speed=_number(speed, "mpc.closing_speed", positive=True),
                        lift_posture_group=group,
                    )
            overrides.extend(
                [
                    "task.control.solver_failure_policy=hold_current",
                    f"task.control.stage2_Ks_hand_only={str(native).lower()}",
                    f"task.control.stage2_tan_force_constraint={str(not native).lower()}",
                    "task.control.use_multi_contact_model=true",
                    "task.control.jaco_reference_frame=true",
                ]
            )
        # The viewer can disable MPC after scene creation. Preserve that scene's contact law.
        if native or config.get("grasp_only"):
            physical = config.get("simulation", {}).get("physical_friction", 0.6)
            policy["physical_friction"] = _number(physical, "simulation.physical_friction", positive=True)
        # Keep legacy contact laws isolated. The native cone override is also
        # the single source of friction for load estimation during carry.
        if not native:
            overrides.append("task.control.friction_cone_mu=0.5")
        elif not any(item.startswith("task.control.friction_cone_mu=") for item in overrides):
            overrides.append("task.control.friction_cone_mu=0.6")
    if "target_normal_force" in values:
        overrides.append(f"task.control.final_sum_force={values['target_normal_force']}")
    if policy:
        overrides = list(dict.fromkeys(overrides))
    resolved = load_config(overrides)
    parameters = GraspControllerParameters.from_config(resolved.task.control)
    return dict(
        enabled=bool(values.get("enabled", False)),
        target_normal_force=parameters.final_sum_force,
        overrides=overrides,
        **policy,
    )


def dispatch(plan: dict, requested: dict) -> dict:
    """Select first; bimanual selections retain nominal execution."""
    identity = plan.get("plan_identity", plan)
    sides = identity["active_arms"]
    simple = plan.get("nominal_plan", plan).get("pipeline_mode") == "simplified"
    if requested["enabled"] and simple:
        if (
            plan.get("environment") != "simulation"
            or plan.get("workflow") not in ("grasp_to_place", "me231a_grasp")
            or "plan_identity" in plan
        ):
            raise ValueError("Simplified placement outside simulation does not support MPC")
        if len(sides) != 1:
            raise ValueError("Paired simplified MPC is unsupported")
    active = requested["enabled"] and len(sides) == 1
    nominal = plan.get("nominal_plan", plan)
    offset = next(
        (r["selected_offset_mm"] for r in nominal.get("planning_reports", []) if "selected_offset_mm" in r), 0
    )
    mode = identity.get("mode", plan.get("execution_mode"))
    if "plan_identity" in plan and len(sides) == 1 and mode in ("right_two", "right_three", "right_full"):
        # Native single-hand ranking keeps the training mode, including for mirrored left candidates.
        mode = sides[0] + mode.removeprefix("right")
    return dict(
        requested=bool(requested["enabled"]),
        active=active,
        mode=mode,
        side=sides[0] if len(sides) == 1 else None,
        target_normal_force=requested["target_normal_force"],
        start_stage="pregrasp" if offset and not simple else "grasp",
        **(dict(controller=requested.get("mode", "load_adaptive") if active else "position") if simple else {}),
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


def episode_references(
    plan: dict, side: str, start_stage: str, *, clock: ClosingClock | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Sample selected nominal geometry at 10 Hz, retaining the Squeeze ramp length."""
    stages = plan["schedule"]["stages"]
    begin = next(i for i, s in enumerate(stages) if s["phase"] == start_stage)
    end = next(i for i, s in enumerate(stages) if s["phase"] == "squeeze")
    approach, squeeze = [], []
    for stage in stages[begin : end + 1]:
        if clock is not None:
            stage = clock.retime(stage)
        target = squeeze if stage["phase"] == "squeeze" else approach
        duration = stage["duration_s"]
        count = ticks(duration) if clock else max(1, math.ceil(duration / CONTROL_DT))
        for index in range(count):
            target.append(
                stage_reference(
                    stage, side, stage["arms"][side]["start_positions_rad"], (index + 1) * CONTROL_DT, duration
                )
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
        self.completion_mode = plan.get("execution_mode", self.info["mode"])
        self.pose_adjustment = deepcopy(plan.get("pose_adjustment"))
        self.names = tuple(sum(side_names(self.side), ()))
        self.block = side_slice(self.side)
        robot = ActiveRobot(scene, self.side)
        model = ActiveKinematics(scene.robot, self.side, q56)
        adaptor = RobotAdaptor(model, robot.dof_names, robot.doa_names, robot.doa2dof_matrix)
        self.closing = None
        if (
            self.info.get("controller") == "load_adaptive"
            and requested.get("adaptive_profile") == "WR-REF-NATIVE"
            and plan.get("workflow") == "me231a_grasp"
        ):
            self.closing = ClosingClock.from_stages(
                plan["schedule"]["stages"], requested.get("closing_speed", DEFAULT_SPEED)
            )
        approach, squeeze = episode_references(plan, self.side, self.info["start_stage"], clock=self.closing)
        overrides = [
            *requested.get("overrides", ()),
            f"task.control.final_sum_force={requested['target_normal_force']}",
        ]
        self.runner = make_runner(robot, adaptor, approach, squeeze, overrides=overrides)
        self.native = None
        if self.info.get("controller") == "load_adaptive":
            if self.closing is not None:
                from .native_adaptive import NativeAdaptive

                self.native = NativeAdaptive(
                    requested["target_normal_force"],
                    requested.get("lift_posture_group", DEFAULT_LIFT_POSTURE_GROUP),
                    mu=self.runner.grasp_ctrl.mu,
                    clock=self.closing,
                )
            else:
                self.runner.grasp_ctrl.contact_establishment_only = True
        self.controller = Controller("ours", wait_steps=ticks(WAIT_SECONDS) if self.closing else None)
        self.controller.reset(self.runner)
        self.search = None
        self.index = 0
        self.completed = False
        self.grasp_complete = False
        self.full_placement = plan.get("workflow") == "me231a_grasp" or any(
            s["phase"] == "place" for s in plan["schedule"]["stages"]
        )
        self.previous_command = None
        self.last = None
        self.hand_posture_reference = None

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
        squeeze_decision: object | None = None,
    ) -> dict:
        """Scope mode-aware completion and bounded timeout-to-Lift to simulation placement."""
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
        termination = None
        if not self.grasp_complete:
            native_complete = self.controller.should_stop(state)
            if self.full_placement and not hardware:
                required = required_contact_fingers(self.completion_mode, self.side)
                contacting = object_contact_fingers(contacts, self.side)
                fingers_complete = required.issubset(contacting)
                diagnostic.update(
                    resolved_mode=self.completion_mode,
                    active_hand_side=self.side,
                    required_fingers=sorted(required),
                    contacting_fingers=sorted(contacting),
                    missing_fingers=sorted(required - contacting),
                    reference_complete=self.index >= len(self.runner.qpos_path),
                    force_complete=state.current_sum_force > self.controller.policy.final_sum_force,
                    fingers_complete=fingers_complete,
                    contact_timestamp=observation.timestamp,
                    pose_adjustment=self.pose_adjustment,
                )
                if self.info.get("controller"):
                    if self.info["controller"] == "load_adaptive":
                        opposed = f"{self.side}_thumb" in contacting and len(contacting) >= min(3, len(required))
                        diagnostic.update(
                            fingers_complete=opposed,
                            force_complete=state.current_sum_force >= self.controller.policy.final_sum_force - 0.25,
                        )
                        native_complete = diagnostic["reference_complete"] and opposed and diagnostic["force_complete"]
                        if squeeze_decision is not None:
                            diagnostic.update(
                                squeeze_reason=squeeze_decision.reason,
                                fingers_complete=squeeze_decision.full,
                                force_complete=squeeze_decision.force_ok,
                            )
                            native_complete = squeeze_decision.lift
                            if not native_complete:
                                self.info["native_completion"] = diagnostic
                                raise TimeoutError(
                                    "missing_grasp" if not squeeze_decision.legacy else "squeeze_timeout"
                                )
                    if not native_complete and self.index >= self.controller.max_steps():
                        self.info["native_completion"] = diagnostic
                        raise TimeoutError("missing_grasp" if not diagnostic["fingers_complete"] else "squeeze_timeout")
                else:
                    native_complete = native_complete and fingers_complete
                    if not native_complete and self.index >= self.controller.max_steps():
                        termination = "native_timeout_lift"
            if native_complete:
                termination = "native_complete"
        if termination is not None:
            # This flag ends the native phase; it does not certify physical grasp success.
            self.grasp_complete = True
            self.completed = not self.full_placement
            self.previous_command = commanded.copy()
            if self.full_placement and not hardware:
                arm = self.runner.robot.arm.n_dof
                actual = getattr(self, "native", None) is not None and self.native.lift_posture_group == "E"
                # Capture at the Squeeze handoff, before the first Lift interpolation.
                if actual:
                    self.hand_posture_reference = measured[arm:].copy()
                else:
                    mapping = self.runner.robot_adaptor.doa2dof_matrix[arm:, :]
                    self.hand_posture_reference = (mapping @ commanded).copy()
                self.hand_posture_reference.setflags(write=False)
                self.info["hand_posture_capture"] = dict(
                    source="measured_lift_entry" if actual else "last_applied_actuator_target",
                    time_s=now,
                    reference=self.hand_posture_reference.tolist(),
                )
            if self.completed:
                self.info["end_s"] = now
            self.info.update(
                status="grasp_complete" if self.full_placement else "completed",
                grasp_end_s=now,
                native_termination=termination,
                native_completion=deepcopy(diagnostic),
                final_measured=measured.tolist(),
            )
            return dict(
                complete=self.completed,
                grasp_complete=True,
                command=None,
                diagnostics={**diagnostic, "termination": termination},
            )
        if self.grasp_complete and stage is None:
            return dict(complete=self.completed, grasp_complete=True, command=None, diagnostics=diagnostic)
        if not self.grasp_complete and self.index >= self.controller.max_steps():
            raise ValueError("Ours native timeout: native termination not achieved")
        offset = len(self.runner.grasp_ctrl.r_data["solver_diagnostics"])
        if (stage is not None or not hardware) and self.previous_command is not None:
            self.controller.policy.last_delta_qpos_a = commanded - self.previous_command
        self.previous_command = commanded.copy()
        hold = self.hand_posture_reference if not hardware and stage in (2, 4) and self.grasp_complete else None
        control = (
            self.native.approach(self, state)
            if getattr(self, "native", None) and not hardware
            else self.controller.step(
                state,
                observation,
                0.1,
                timestamp=observation.timestamp,
                stage=stage,
                extended_stage2=extended_stage2,
                hand_posture_reference=hold,
            )
        )
        if hold is not None:
            mapping = self.runner.robot_adaptor.doa2dof_matrix[self.runner.robot.arm.n_dof :, :]
            diagnostic["hand_posture_reference"] = hold.tolist()
            for name, positions in (
                ("applied", mapping @ commanded),
                ("measured", measured[self.runner.robot.arm.n_dof :]),
            ):
                error = positions - hold
                diagnostic[f"{name}_hand_posture"] = dict(
                    positions=positions.tolist(),
                    rms_rad=float(np.sqrt(np.mean(error**2))),
                    max_abs_rad=float(np.max(np.abs(error))),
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
        if self.hand_posture_reference is not None:
            self.info["hand_posture_released_s"] = now
        self.hand_posture_reference = None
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
