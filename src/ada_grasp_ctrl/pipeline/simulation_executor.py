"""One actual MuJoCo owner for reviewed single/paired linear simulation schedules."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import threading
import time

import mujoco
import numpy as np

from ada_grasp_ctrl.experiments.simulated_object_cloud import body_pose
from ada_grasp_ctrl.experiments.dual_arm_grasp_episode import live_contacts
from ada_grasp_ctrl.grasp_selection.multi_arm import forbidden_contacts
from ada_grasp_ctrl.placement.session import write_json
from ada_grasp_ctrl.robot_environment.model import side_slice
from ada_grasp_ctrl.robot_environment.kinematics import residual
from ada_grasp_ctrl.ros_execution.settings import DEFAULTS
from ada_grasp_ctrl.ros_execution.motion import arrival_reached
from .simulation_plan import reference, verify_plan
from ada_grasp_ctrl.contact.simulation_forces import SimulationForceSource, unavailable


class SimulationExecutor:
    """Own simulation physics, with optional one-time robot initialization at accepted Pregrasp."""

    def __init__(
        self,
        scene: object,
        plan: dict,
        config: dict,
        root: Path,
        lock: threading.RLock | None = None,
        *,
        mpc_settings: dict | None = None,
    ) -> None:
        verify_plan(plan)
        self.config = config
        self.scene, self.sim, self.plan, self.root = scene, scene.sim, deepcopy(plan), root
        self.placement = plan.get("workflow") == "grasp_to_place"
        self.grasp_only = plan.get("workflow") == "me231a_grasp"
        self.simplified = plan.get("pipeline_mode") == "simplified"
        self.lock = lock or threading.RLock()
        self.cancel = threading.Event()
        # Older reviewed plans retain their recorded arrival-gated semantics.
        self.stage_completion = plan.get("stage_completion", "arrival")
        self.settings = {
            **DEFAULTS,
            "hand_tolerance": config["hand_tolerance"],
            "hand_arrival_required": config["hand_arrival_required"],
        }
        self.dt = float(self.sim.model.opt.timestep)
        self.reference_hz = float(plan.get("reference_hz", 100))
        self.reference_interval_s = 1 / self.reference_hz
        self.substeps = round(self.reference_interval_s / self.dt)
        if self.substeps < 1 or not np.isclose(self.substeps * self.dt, self.reference_interval_s, atol=1e-12, rtol=0):
            raise ValueError("Physics timestep must divide the reviewed reference interval")
        if self.simplified and not np.isclose(round(2.0 / self.dt) * self.dt, 2.0, atol=1e-12, rtol=0):
            raise ValueError("Physics timestep must divide the post-release observation")
        snapshot_path = next(
            (Path(p) for p in plan["references"] if Path(p).name == "settled_state.npz"), root / "settled_state.npz"
        )
        if snapshot_path.exists():
            with np.load(snapshot_path, allow_pickle=False) as snapshot:
                for field in ("qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied"):
                    if field not in snapshot and field.endswith("applied"):
                        continue
                    if not np.array_equal(getattr(self.sim.data, field), snapshot[field]):
                        raise ValueError(f"Settled {field} changed after review")
        self.initial_targets = self.sim.targets
        self.warning_start = self.sim.data.warning.number.copy()
        self.settled_pose = body_pose(self.sim)
        self.pre_lift_pose = None
        self.result = dict(
            schema_version=1,
            status="ready",
            gravity_environment=deepcopy(scene.metadata.get("gravity_environment", {})),
            stage_completion=self.stage_completion,
            pose_adjustment=deepcopy(plan.get("pose_adjustment", {})),
            pipeline_completed=False,
            scheduled_hold_success=None,
            post_hold_retained=None,
            post_hold_drop_latched=False,
            post_hold_retention_failure_latched=False,
            phase_events=[],
            timestep_s=self.dt,
            reference_hz=self.reference_hz,
            contact_profile=deepcopy(scene.metadata.get("contact_profile", {})),
            substeps=self.substeps,
            success_criterion=dict(
                minimum_lift_m=0.03,
                maximum_object_speed_m_s=0.02,
                contact_policy="Every active side must contact the object at every hold sample",
                baseline="Actual object mesh origin immediately before lift; world Z",
            ),
            selected_source_mode=plan["source_mode"],
            execution_mode=plan["execution_mode"],
            active_arms=plan["active_arms"],
            candidate_id=plan["candidate_id"],
            effort=plan["effort"],
        )
        from .mpc_episode import settings, validate_execution

        self.mpc_settings = settings(
            {**config, "simplified": self.simplified, "environment": "simulation"}, mpc_settings, plan=plan
        )
        if self.simplified:
            self.result.update(
                {
                    key: deepcopy(plan[key])
                    for key in (
                        "pipeline_mode",
                        "start_stage",
                        "end_stage",
                        "skipped_stages",
                        "post_release_observation_s",
                    )
                }
            )
        self.mpc_info = validate_execution(plan, self.mpc_settings)
        self.result["mpc"] = self.mpc_info
        self.recording = None
        self.trial = None
        if self.simplified and (plan.get("me231a") or self.mpc_info["active"]):
            from .load_feedback import Feedback

            self.trial = Feedback(self)
            if plan.get("me231a") and config.get("record_me231a"):
                from .me231a_recording import Recording

                self.recording = Recording(self)
        self.mpc = self.mpc_contacts = None
        self.mpc_running = False
        self.mpc_next = None
        self.mpc_target = self.mpc_anchor = self.mpc_held = None
        self.mpc_records = []
        self.mpc_runtime_stages = {}
        self.latest = {}
        self.force_source = None
        self.force_snapshot = None
        self.force_error = ""
        try:
            self.force_source = SimulationForceSource(self.sim)
        except Exception as error:
            self.force_error = f"Contact forces: {type(error).__name__}: {str(error)[:180]}"
        if self.grasp_only:
            self.result["success_criterion"] = "ME231A lift and hold evaluated offline"
        if self.placement:
            self.result.pop("success_criterion")
            self.result["hold_evaluation"] = "not_evaluated_no_hold_stage"
        self.hold_min, self.hold_speed, self.hold_contact = float("inf"), 0.0, True
        self.peak_lift = 0.0
        self.ever_retained = False
        self.planner = None
        if plan.get("placement_planner") == "rrt_connect":
            from .dual_scene import live_scene
            from .rrt_placement import PlacementPlanner
            from ada_grasp_ctrl.grasp_selection.adapters.dexlearn import read_json

            _, static = live_scene(
                self.scene.robot.directory,
                dict(full_joint_names=list(self.scene.robot.joint_names), full_positions_rad=self.sim.configuration()),
                read_json(Path(config["table_plane"])),
                simulation_planning=True,
            )
            self.planner = PlacementPlanner(self, static)

    def tick(
        self,
        stage: dict,
        elapsed: float,
        stream: object,
        *,
        post_hold: bool = False,
        observation_steps: int | None = None,
    ) -> bool:
        """Set every active target before the common step and record actual physical state."""
        q = self.sim.targets if observation_steps is not None else reference(self.plan, stage, elapsed)
        phase = stage["phase"]
        nominal_q = q.copy()
        with self.lock:
            if not self.trial and not self.mpc_running and observation_steps is None:
                for side in self.plan["active_arms"]:
                    self.sim.set_target(q[side_slice(side)], side=side)
            for index in range(self.substeps if observation_steps is None else observation_steps):
                if self.trial and not self.mpc_running and observation_steps is None:
                    q = reference(self.plan, stage, elapsed + (index + 1) * self.dt)
                    self.sim.set_target(q[self.trial.block], side=self.trial.side)
                if self.mpc_running:
                    self.mpc_solve()
                    self.apply_mpc_command(nominal_q, nominal_tick=index == 0)
                    q = self.sim.targets.copy()
                    if not self.trial and not (self.mpc.grasp_complete and self.mpc.full_placement):
                        phase = "squeeze" if self.mpc.index >= len(self.mpc.runner.path_approach) else stage["phase"]
                for side in set(("left", "right")) - set(self.plan["active_arms"]):
                    block = side_slice(side)
                    if not np.array_equal(self.sim.targets[block], self.initial_targets[block]):
                        raise ValueError("Passive command changed")
                self.scene.apply_forces()
                if self.trial:
                    self.trial.step(phase)
                    slow = self.trial.slow if phase == "place" else None
                    sample_elapsed = elapsed + (index + 1) * self.dt
                    if slow:
                        slow.sample(
                            sample_elapsed, self.trial.table > self.trial.options["support_n"], self.trial.support
                        )
                    if phase == "place" and self.trial.support and "v6" in self.trial.options:
                        from .me231a_v6 import latch

                        latch(self, reference(self.plan, stage, float(self.sim.data.time) - self.mpc_stage_began))
                    if self.recording:
                        self.recording.capture(
                            "post_release_observation" if observation_steps is not None else phase,
                            q
                            if observation_steps is not None
                            else slow.reference()
                            if slow and sample_elapsed >= slow.start - 1e-9
                            else reference(self.plan, stage, sample_elapsed),
                        )
                else:
                    self.sim.step()
                if np.any(self.sim.data.warning.number != self.warning_start):
                    raise FloatingPointError("MuJoCo numerical warning")
                if self.trial and phase == "place" and (self.trial.support or (slow and slow.failure)):
                    break
            if self.trial:
                self.trial.forward()
                self.trial.sample(phase, 0.0)
            else:
                mujoco.mj_forward(self.sim.model, self.sim.data)
            actual = self.sim.configuration()
            overshoot = max(
                0, np.max(self.scene.robot.limits[:, 0] - actual), np.max(actual - self.scene.robot.limits[:, 1])
            )
            # Simulation measurement tolerance; source and command limits stay unchanged.
            if overshoot > np.deg2rad(5.0):
                raise ValueError(f"live_joint_limit_overshoot: {overshoot}")
            rows = live_contacts(self.sim)
            contact_phase = "pregrasp" if phase == "above_object" else phase
            if self.placement and phase in (
                "reorient",
                "transport",
                "place",
                "settle",
                "release_1",
                "release_2",
                "retreat_lift",
                "retreat",
            ):
                contact_phase = "squeeze"
            if self.planner and phase == "pregrasp_fingers":
                contact_phase = "pregrasp"
            if forbidden_contacts(rows, self.plan["active_arms"], phase=contact_phase):
                if self.planner and self.planner.completion_first:
                    self.planner.warn("live_collision", rows)
                else:
                    raise ValueError("live_collision")
            if self.planner:
                try:
                    self.planner.check_live(actual, q, elapsed)
                except ValueError:
                    self.result["collision_failure"] = dict(
                        time_s=float(self.sim.data.time),
                        phase=phase,
                        q56=actual.tolist(),
                        object_pose=body_pose(self.sim).tolist(),
                        contacts=rows,
                    )
                    raise
            errors = {
                side: (
                    actual[side_slice(side)]
                    - (q[side_slice(side)] if self.trial and self.mpc_running else stage["arms"][side]["positions_rad"])
                ).tolist()
                for side in self.plan["active_arms"]
            }
            arrival_settings = {
                **self.settings,
                "hand_arrival_required": stage.get("hand_arrival_required", self.settings["hand_arrival_required"]),
            }
            if phase == "release_2" and (
                self.simplified or self.plan["schedule"].get("retreat_policy") == "initial_arm_rrt_connect"
            ):
                # Simulation-only allowance for the observed thumb/palm zero-pose contact.
                arrival_settings["hand_tolerance"] = max(arrival_settings["hand_tolerance"], 0.15)
            arrived = all(arrival_reached(e, arrival_settings) for e in errors.values())
            pose = body_pose(self.sim)
            baseline = self.pre_lift_pose if self.pre_lift_pose is not None else self.settled_pose
            lift = float(pose[2, 3] - baseline[2, 3])
            dof = int(self.sim.model.joint("object_free").dofadr[0])
            speed = float(np.linalg.norm(self.sim.data.qvel[dof : dof + 3]))
            contact = all(
                any(c["category"] == "robot_object" and side in c["sides"] for c in rows)
                for side in self.plan["active_arms"]
            )
            retained = None if self.placement else lift >= 0.03 and speed <= 0.02 and contact
            if phase == "hold" and not post_hold:
                self.hold_min = min(self.hold_min, lift)
                self.hold_speed = max(self.hold_speed, speed)
                self.hold_contact &= contact
            self.peak_lift = max(self.peak_lift, lift)
            if post_hold and not self.placement:
                self.result["post_hold_retained"] = retained
                self.result["post_hold_retention_failure_latched"] |= not retained
                self.result["post_hold_drop_latched"] |= self.ever_retained and (lift < 0.03 or not contact)
            if phase == "hold":
                self.ever_retained |= bool(retained)
            wrists = {}
            for side in self.plan["active_arms"]:
                body = self.sim.data.body(side + "_hand_flange")
                matrix = np.eye(4)
                matrix[:3, :3], matrix[:3, 3] = body.xmat.reshape(3, 3), body.xpos
                wrists[side] = matrix
            relative_actual = relative_expected = relative_error = None
            if len(wrists) == 2:
                relative_actual = np.linalg.inv(wrists["left"]) @ wrists["right"]
                relative_expected = np.linalg.inv(self.scene.robot.fk(q, "left")) @ self.scene.robot.fk(q, "right")
                relative_error = residual(relative_actual, relative_expected)
            attachment_errors = None
            if self.planner and self.planner.attachments:
                attachment_errors = {
                    side: residual(np.linalg.solve(pose, wrists[side]), self.planner.attachments[side])
                    for side in self.plan["active_arms"]
                }
            self.latest = dict(
                time_s=float(self.sim.data.time),
                phase="post_release_observation" if observation_steps is not None else phase,
                post_hold=post_hold,
                lift_height_m=lift,
                slip_from_peak_m=max(0.0, self.peak_lift - lift),
                object_speed_m_s=speed,
                contact_retained=contact,
                retained=retained,
                object_pose=pose.tolist(),
                arrival_reached=arrived,
                hand_arrival_tolerance_rad=arrival_settings["hand_tolerance"],
                joint_errors=errors,
                q56=actual.tolist(),
                reference_q56=q.tolist(),
                target_q56=self.sim.targets.tolist(),
                contacts=rows,
                relative_wrist=(np.linalg.inv(wrists["left"]) @ wrists["right"]).tolist() if len(wrists) == 2 else None,
                relative_wrist_reference=relative_expected.tolist() if relative_expected is not None else None,
                relative_wrist_error=relative_error,
                **({"attachment_errors": attachment_errors} if attachment_errors is not None else {}),
                numerical_warning_counts=self.sim.data.warning.number.tolist(),
            )
            # Display-only sampling shares this exact measured state and clock.
            # Keep failures outside safety checks and force payloads outside logs.
            try:
                self.force_snapshot = (
                    self.force_source.sample()
                    if self.force_source is not None
                    else unavailable(float(self.sim.data.time), self.force_error)
                )
            except Exception as error:
                self.force_snapshot = unavailable(
                    float(self.sim.data.time), f"Contact forces: {type(error).__name__}: {str(error)[:180]}"
                )
            if self.trial:
                if observation_steps is None:
                    nominal_q = reference(self.plan, stage, elapsed + (index + 1) * self.dt)
                    if phase == "place" and self.trial.slow and sample_elapsed >= self.trial.slow.start - 1e-9:
                        nominal_q = self.trial.slow.reference()
                    if phase == "release_1" and self.mpc_running:
                        nominal_q[self.trial.block] = self.mpc_records[-1]["diagnostics"]["nominal_reference"]
                self.trial.record(self, nominal_q, wrists[self.trial.side])
            stream.write(json.dumps(self.latest, allow_nan=False) + "\n")
            return arrived

    def apply_mpc_command(self, nominal: np.ndarray, *, nominal_tick: bool) -> None:
        """Interpolate simplified MPC at physics rate and retain the full-mode schedule.

        Full mode composes independent 25 Hz arm and 50 Hz MPC targets.

        Five increments each hold for five 4 ms steps. The endpoint is therefore
        applied for the last 20 ms before the next 10 Hz observation/solve.
        """
        from .mpc_episode import scheduled_stage

        if self.mpc_target is None:
            return
        steps = round((float(self.sim.data.time) - self.mpc_started) / self.dt)
        if getattr(self, "trial", None):
            # Interpolate the complete actuator vector up to the next physical sample.
            fraction = min(1.0, (steps + 1) * self.dt / 0.1)
            command = (
                self.mpc_anchor + fraction * (self.mpc_target - self.mpc_anchor) if fraction < 1 else self.mpc_target
            )
            slow = getattr(self.trial, "slow", None)
            if (
                slow
                and self.mpc_stage["phase"] == "place"
                and self.mpc_started - self.mpc_stage_began >= slow.start - 1e-9
            ):
                if steps == 0:
                    slow.arm_steps = 0
                if not slow.paused:
                    slow.arm_steps += 1
                arm_fraction = min(1.0, slow.arm_steps * self.dt / 0.1)
                command = command.copy()
                command[:6] = self.mpc_anchor[:6] + arm_fraction * (self.mpc_target[:6] - self.mpc_anchor[:6])
            self.sim.set_target(command, side=self.mpc.side)
            return
        group_steps = round(0.02 / self.dt)
        increment = min(5, steps // group_steps + 1)
        command_tick = steps % group_steps == 0 and steps < round(0.1 / self.dt)
        carry = self.mpc.grasp_complete and self.mpc.full_placement and scheduled_stage(self.mpc_stage["phase"]) == 3
        if not command_tick and not (carry and nominal_tick):
            return
        block = side_slice(self.mpc.side)
        command = self.sim.targets[block].copy()
        if command_tick:
            command = (
                self.mpc_target.copy()
                if increment == 5
                else self.mpc_anchor + (increment / 5) * (self.mpc_target - self.mpc_anchor)
            )
        if carry:
            # The nominal clock owns arms; the MPC clock owns fingers.
            command[:6] = nominal[block][:6]
        self.sim.set_target(command, side=self.mpc.side)

    def _bounded_mpc_target(self, value: object) -> np.ndarray:
        """Snap solver roundoff to source bounds before interpolation and handoff.

        Use the existing controller command tolerance (1e-8 rad), not the larger
        measured-physics tolerance. Preserve raw solver records and exact model
        validation; malformed targets and substantive violations still fail.
        """
        target = np.asarray(value, dtype=float)
        if target.shape != (28,) or not np.isfinite(target).all():
            raise ValueError("Invalid MPC target: expected a finite 28-joint command")
        block = side_slice(self.mpc.side)
        limits = self.scene.robot.limits[block]
        bounded = np.clip(target, limits[:, 0], limits[:, 1])
        violation = np.abs(target - bounded)
        if np.any(violation > 1e-8):
            index = int(np.argmax(violation))
            name = self.scene.robot.joint_names[block][index]
            raise ValueError(
                f"MPC target exceeds source joint limits: {name}, value={target[index]:.17g}, "
                f"bounds={limits[index].tolist()}, excess_rad={violation[index]:.17g}"
            )
        for index in np.flatnonzero(violation):
            self.result.setdefault("mpc_target_adjustments", []).append(
                dict(
                    joint=self.scene.robot.joint_names[block][index],
                    time_s=float(self.sim.data.time),
                    phase=self.mpc_stage["phase"],
                    raw_rad=float(target[index]),
                    bounded_rad=float(bounded[index]),
                    signed_violation_rad=float(target[index] - bounded[index]),
                )
            )
        return bounded

    def mpc_solve(self) -> None:
        """Run 10 Hz decisions on simulation time, independently of reference/viewer rates."""
        now = float(self.sim.data.time)
        if self.mpc.completed or now < self.mpc_next - 1e-9:
            return
        block = side_slice(self.mpc.side)
        phase = self.mpc_stage["phase"]
        trial = getattr(self, "trial", None)
        adaptive = trial and trial.method == "load_adaptive"
        ready = (
            adaptive
            and self.mpc.index >= len(self.mpc.runner.qpos_path)
            and trial.grip >= self.mpc_settings["target_normal_force"] - 0.25
        )
        if ready:
            from .mpc_episode import object_contact_fingers, required_contact_fingers

            digits = object_contact_fingers(trial.last, self.mpc.side)
            required = required_contact_fingers(self.mpc.completion_mode, self.mpc.side)
            ready = f"{self.mpc.side}_thumb" in digits and len(digits) >= min(3, len(required))
        decision = observation = None
        strategy = self.mpc_settings.get("squeeze_strategy") if adaptive else None
        if strategy and phase == "squeeze" and self.mpc.index >= len(self.mpc.runner.qpos_path):
            from .squeeze_contact import observe_end

            observation = self.mpc_contacts.observe()
            check = observe_end(self, observation, now)
            if strategy in ("B", "C"):
                decision = check
        if (
            decision.reason == "wait"
            if decision is not None
            else adaptive
            and (
                self.mpc.grasp_complete
                or (phase == "squeeze" and not ready and self.mpc.index < self.mpc.controller.max_steps())
            )
        ):
            trial.forward()
            trial.sample(phase, 0.0)
            result = trial.control(self, now, phase)
        else:
            result = self.mpc.step(
                now,
                self.sim.configuration()[block],
                self.sim.targets[block],
                observation if observation is not None else self.mpc_contacts.observe(),
                **({"squeeze_decision": decision} if decision is not None else {}),
                phase=phase,
                reference=reference(self.plan, self.mpc_stage, now - self.mpc_stage_began + 0.1)[block],
                reference_time=now - self.mpc_stage_began + 0.1,
            )
        result.setdefault("diagnostics", {}).update(
            applied_command=self.sim.targets[block].tolist(),
            measured_configuration=self.sim.configuration()[block].tolist(),
        )
        if trial and self.mpc_records and self.mpc_records[-1].get("command") is not None:
            last = self.mpc_records[-1]
            last["diagnostics"]["endpoint_error_rad"] = float(np.max(np.abs(self.sim.targets[block] - last["command"])))
        self.mpc_records.append(result)
        self.mpc_info.update(self.mpc.info)
        if result["complete"] or (result.get("grasp_complete") and result["command"] is None):
            self.mpc_held = self.sim.targets[block][6:].copy()
            if getattr(self.mpc, "native", None) and phase == "squeeze":
                self.mpc.native.reanchor(self)
            self.mpc_info.update(
                final_reference=self.mpc_target.tolist(), final_command=self.sim.targets[block].tolist()
            )
        else:
            target = self._bounded_mpc_target(result["command"])
            self.mpc_anchor = self.sim.targets[block].copy()
            self.mpc_target = target
            if getattr(self.mpc, "native", None):
                result["diagnostics"]["bounded_command"] = target.tolist()
            self.mpc_started = now
        self.mpc_next += 0.1

    def begin_mpc(self) -> None:
        """Bind actual selected-side kinematics and genuine live MuJoCo contacts."""
        from .mpc_episode import Episode
        from ada_grasp_ctrl.contact.mujoco_adapter import MuJoCoContactAdapter, simulation_body_sets

        from .dual_scene import live_scene
        from ada_grasp_ctrl.grasp_selection.adapters.dexlearn import read_json

        _, self.mpc_static = live_scene(
            self.scene.robot.directory,
            dict(full_joint_names=list(self.scene.robot.joint_names), full_positions_rad=self.sim.configuration()),
            read_json(Path(self.config["table_plane"])),
            simulation_planning=True,
        )
        self.mpc = Episode(
            self.scene, self.plan, self.mpc_settings, self.sim.targets if self.trial else self.sim.configuration()
        )
        if self.trial and "range_test" in self.trial.meta:
            test = self.trial.meta["range_test"]
            index = self.mpc.names.index(test["joint"])
            bounds = self.mpc.runner.robot_adaptor.joint_limits_f[:, index]
            if not np.allclose(bounds, test["active_rad"], rtol=0, atol=1e-12):
                raise ValueError("MPC bounds differ from the active simulation range")
            test["mpc_rad"] = bounds.tolist()
        self.mpc_contacts = MuJoCoContactAdapter(
            self.sim.model,
            self.sim.data,
            **simulation_body_sets(self.sim, self.mpc.side),
        )
        self.mpc_running = True
        self.mpc_next = float(self.sim.data.time)
        self.mpc_info.update(start_s=self.mpc_next, status="active")

    def run(self, *, realtime: bool = True, continue_hold: bool = True) -> dict:
        """Execute the reviewed motion; simplified episodes stop after the final two-second observation."""
        verify_plan(self.plan)
        expected = self.plan["selector_initial_q56"] if self.simplified else self.plan["initial_q56"]
        with self.lock:
            if not np.allclose(self.sim.configuration(), expected, atol=1e-10, rtol=0):
                raise ValueError("Settled robot changed after review")
            if self.simplified:
                self.sim.initialize_robot(self.plan["initial_q56"])
                self.initial_targets = self.sim.targets
                if self.trial:
                    self.trial.initialize(self)
                    if self.recording:
                        self.trial.sample("pregrasp", 0.0)
                        self.recording.start()
        continue_hold = continue_hold and not self.simplified
        wall, start = time.monotonic(), float(self.sim.data.time)
        self.result["status"] = "executing"

        def pace() -> None:
            if realtime:
                self.cancel.wait(max(0, wall + float(self.sim.data.time) - start - time.monotonic()))

        try:
            with (self.root / "physics.jsonl").open("w", buffering=1) as stream:
                from .release_aware import runtime_stages

                stages = (
                    runtime_stages(self)
                    if self.plan.get("runtime_tail")
                    else self.planner.stages()
                    if self.planner
                    else iter(self.plan["schedule"]["stages"][: len(self.plan["execution_phases"])])
                )
                for stage in stages:
                    if self.cancel.is_set():
                        break
                    generated_tail = self.plan.get("runtime_tail") and stage["phase"] in (
                        "release_1",
                        "release_2",
                        "retreat",
                    )
                    if self.trial and self.mpc_info["active"]:
                        if stage["phase"] == "grasp":
                            self.begin_mpc()
                        elif stage["phase"] == "lift":
                            from .mpc_handoff import simulation_grasp_state

                            _, self.mpc_held_geometry = simulation_grasp_state(self)
                            if self.trial.method == "coorgrasp":
                                block = side_slice(self.mpc.side)
                                self.mpc.finish_placement(
                                    float(self.sim.data.time), self.sim.targets[block], self.sim.configuration()[block]
                                )
                                self.mpc_info.update(self.mpc.info)
                                self.mpc_running = False
                            else:
                                self.mpc_next = float(self.sim.data.time)
                        if self.mpc_held is not None and not generated_tail:
                            side = self.mpc.side
                            stage = deepcopy(stage)
                            if stage["phase"] == "lift" and not self.mpc_running:
                                stage["arms"][side]["start_positions_rad"] = self.sim.targets[self.trial.block].tolist()
                            for row in stage["waypoints_rad"]:
                                row[side][6:] = self.mpc_held.tolist()
                            for key in ("positions_rad", "start_positions_rad"):
                                stage["arms"][side][key][6:] = self.mpc_held.tolist()
                        if stage["phase"] == "place" and self.mpc_settings.get("adaptive_placement"):
                            from .native_adaptive import descent_from_hold

                            stage = descent_from_hold(self.sim.robot, side, self.sim.targets, stage)
                            if self.config.get("slow_descent"):
                                from .slow_descent import SlowDescent

                                self.trial.slow = SlowDescent.from_stage(
                                    self.sim.robot, stage, side, self.sim.targets, self.dt
                                )
                                self.trial.meta["slow_start_elapsed_s"] = self.trial.slow.start
                            self.trial.meta["descent_reference"] = stage
                            self.mpc_next = float(self.sim.data.time)
                        if stage["phase"] == "release_1" and self.mpc_running and "v6" not in self.trial.options:
                            self.mpc_next = float(self.sim.data.time)
                    elif self.mpc_info["active"] and not generated_tail:
                        if self.mpc is None and stage["phase"] == self.mpc_info["start_stage"]:
                            self.begin_mpc()
                        elif self.mpc is not None and self.mpc.grasp_complete:
                            if stage["phase"] in ("pregrasp", "grasp", "squeeze"):
                                continue
                            from .mpc_episode import runtime_stage, scheduled_stage

                            if (
                                self.mpc.full_placement
                                and not self.mpc.completed
                                and scheduled_stage(stage["phase"]) is None
                            ):
                                block = side_slice(self.mpc.side)
                                self.mpc.finish_placement(
                                    float(self.sim.data.time), self.sim.targets[block], self.sim.configuration()[block]
                                )
                                self.mpc_info.update(self.mpc.info)
                                self.mpc_running = False
                                self.mpc_held = self.sim.targets[block][6:].copy()
                            if self.mpc.full_placement and not self.mpc.completed:
                                if not self.mpc_runtime_stages:
                                    from .mpc_handoff import simulation_grasp_state

                                    previous, self.mpc_held_geometry = simulation_grasp_state(self)
                                    scheduled = self.plan["schedule"]["stages"]
                                    end = next(i for i, item in enumerate(scheduled) if item["phase"] == "squeeze")
                                    for original in scheduled[end + 1 :]:
                                        if scheduled_stage(original["phase"]) is None:
                                            break
                                        adapted = runtime_stage(original, self.mpc.side, previous, self.mpc_held)
                                        self.mpc_runtime_stages[original["phase"]] = adapted
                                        previous = np.asarray(adapted["arms"][self.mpc.side]["positions_rad"])
                                stage = self.mpc_runtime_stages[stage["phase"]]
                                if scheduled_stage(stage["phase"]) == 4 and self.mpc.controller.policy.stage in (2, 3):
                                    # An interrupted carry interval ends at the actual command.
                                    # Keep the solver clock and Stage 4 warm-start lifecycle.
                                    applied = self.sim.targets[side_slice(self.mpc.side)].copy()
                                    self.mpc_anchor = self.mpc_target = applied
                                    self.mpc_started = float(self.sim.data.time)
                            elif self.mpc.full_placement and self.mpc.completed and stage["phase"] == "retreat":
                                from .mpc_retreat import simulation_retreat

                                stage = simulation_retreat(self)
                            else:
                                stage = runtime_stage(
                                    stage,
                                    self.mpc.side,
                                    self.sim.targets[side_slice(self.mpc.side)],
                                    self.mpc_held,
                                    adaptive_release=self.mpc.full_placement and self.mpc.completed,
                                )
                            from .mpc_handoff import simulation_stage

                            if not (self.mpc.full_placement and self.mpc.completed and stage["phase"] == "retreat"):
                                simulation_stage(self, stage)
                    if stage["phase"] == "lift":
                        self.pre_lift_pose = body_pose(self.sim)
                    began = float(self.sim.data.time)
                    self.mpc_stage, self.mpc_stage_began = stage, began
                    if self.planner or generated_tail or (self.mpc is not None and self.mpc.completed):
                        # Paused planning wall time must not cause a physics catch-up burst.
                        wall = time.monotonic() - (began - start)
                    settled = None
                    completion = stage.get("completion", self.stage_completion)
                    # The existing nominal settle interval becomes a fixed endpoint dwell.
                    timed_duration = stage["settled_time"] - stage["stage_start_time"]
                    event = dict(
                        phase=stage["phase"],
                        start_s=began,
                        reviewed_duration_s=stage["duration_s"],
                        scheduled_total_s=timed_duration,
                        completion_policy=completion,
                    )
                    self.result["phase_events"].append(event)
                    while not self.cancel.is_set():
                        elapsed = float(self.sim.data.time) - began
                        arrived = self.tick(stage, elapsed, stream)
                        elapsed = float(self.sim.data.time) - began
                        if (
                            self.planner
                            and self.planner.cleanup_requested()
                            and stage["phase"] in ("lift", "transport", "place")
                        ):
                            event["interrupted_for_cleanup"] = True
                            break
                        if self.trial and stage["phase"] == "place":
                            if self.trial.support:
                                if "v6" in self.trial.options:
                                    self.trial.meta["forward_grip_n"] = self.trial.grip
                                else:
                                    self.trial.meta["support_s"] = float(self.sim.data.time)
                                    self.trial.frozen = (
                                        self.sim.targets if self.trial.slow else reference(self.plan, stage, elapsed)
                                    )[self.trial.block].copy()
                                break
                            if self.trial.slow:
                                if self.trial.slow.failure:
                                    raise TimeoutError(self.trial.slow.failure)
                                pace()
                                continue
                            if elapsed >= timed_duration - 1e-9:
                                raise TimeoutError("table_support_timeout")
                        if self.trial and self.mpc_running:
                            if stage["phase"] == "grasp" and elapsed >= len(self.mpc.runner.path_approach) * 0.1 - 1e-9:
                                break
                            if stage["phase"] == "squeeze" and self.mpc.index >= len(self.mpc.runner.qpos_path):
                                self.mpc_solve()
                            if stage["phase"] == "release_1":
                                if self.trial.release_done(elapsed):
                                    break
                                pace()
                                continue
                        if self.mpc_running:
                            if stage["phase"] in ("pregrasp", "grasp", "squeeze"):
                                if self.mpc.grasp_complete:
                                    self.mpc_running = not self.mpc.completed
                                    break
                                pace()
                                continue
                            # Carry and Place/Settle use their existing time schedule.
                            if elapsed >= timed_duration - 1e-9:
                                event["scheduled_completion_s"] = float(self.sim.data.time)
                                break
                            pace()
                            continue
                        if elapsed >= timed_duration - 1e-9:
                            event.setdefault("scheduled_completion_s", float(self.sim.data.time))
                        if completion == "timed":
                            if elapsed >= timed_duration - 1e-9:
                                break
                        elif elapsed >= stage["duration_s"]:
                            settled = (elapsed if settled is None else settled) if arrived else None
                            if settled is not None and elapsed - settled >= self.settings["settle_time"] - 1e-9:
                                break
                            if elapsed > stage["duration_s"] + self.settings["settle_timeout"]:
                                raise ValueError("stage_arrival_timeout")
                        pace()
                    event.update(
                        end_s=float(self.sim.data.time),
                        actual_duration_s=float(self.sim.data.time) - began,
                        maximum_arm_error_rad={
                            s: max(abs(v) for v in e[:6]) for s, e in self.latest.get("joint_errors", {}).items()
                        },
                        joint_errors=self.latest.get("joint_errors"),
                        arrival_reached=self.latest.get("arrival_reached"),
                    )
                if self.grasp_only and self.mpc_running and not self.cancel.is_set():
                    block = self.trial.block
                    self.mpc.finish_placement(
                        float(self.sim.data.time), self.sim.targets[block], self.sim.configuration()[block]
                    )
                    self.mpc.info.update(termination="hold_complete")
                    self.mpc_running = False
                if self.simplified and not self.grasp_only and not self.cancel.is_set():
                    began = float(self.sim.data.time)
                    steps = round(2.0 / self.dt)
                    record = dict(start_s=began, completed=False)
                    self.result["post_release_observation"] = record
                    while steps and not self.cancel.is_set():
                        count = min(steps, self.substeps)
                        self.tick(stage, stage["duration_s"], stream, observation_steps=count)
                        steps -= count
                        pace()
                    record.update(
                        end_s=float(self.sim.data.time),
                        actual_duration_s=float(self.sim.data.time) - began,
                        completed=steps == 0,
                    )
                if not self.cancel.is_set():
                    if self.placement or self.grasp_only:
                        self.result.update(status="completed", pipeline_completed=True)
                        if self.planner and self.planner.cleanup_requested():
                            self.result.update(pipeline_completed=False, cleanup_completed=True)
                    else:
                        success = self.hold_min >= 0.03 and self.hold_speed <= 0.02 and self.hold_contact
                        self.result.update(
                            status="holding",
                            pipeline_completed=True,
                            scheduled_hold_success=bool(success),
                            minimum_retained_lift_m=self.hold_min,
                            maximum_hold_speed_m_s=self.hold_speed,
                            retained_contact_every_hold_sample=bool(self.hold_contact),
                        )
                    if self.mpc is not None and self.mpc.runner.grasp_ctrl.solver_degraded:
                        self.result.update(
                            status="solver_degraded",
                            exit_code=1,
                            error="MPC completed under the configured degraded-solver policy",
                        )
                    write_json(self.root / "execution_report.json", self.result)
                    count = 0
                    while continue_hold and not self.cancel.is_set():
                        self.tick(stage, stage["duration_s"], stream, post_hold=not self.placement)
                        count += 1
                        if count % 100 == 0:
                            write_json(self.root / "execution_report.json", self.result)
                        pace()
                if self.cancel.is_set():
                    self.result["status"] = "canceled"
        except FloatingPointError as error:
            self.result.update(status="sim_numerical_failure", error=str(error))
        except (RuntimeError, ValueError, TimeoutError, InterruptedError) as error:
            if self.planner:
                self.planner.failure(error)
            self.result.update(status="motion_failed", error=str(error))
        finally:
            if self.result["phase_events"] and "end_s" not in self.result["phase_events"][-1]:
                event = self.result["phase_events"][-1]
                event.update(
                    end_s=float(self.sim.data.time),
                    actual_duration_s=float(self.sim.data.time) - event["start_s"],
                    joint_errors=self.latest.get("joint_errors"),
                    arrival_reached=self.latest.get("arrival_reached"),
                    maximum_arm_error_rad={
                        s: max(abs(v) for v in e[:6]) for s, e in self.latest.get("joint_errors", {}).items()
                    },
                )
            if self.plan["schedule"].get("retreat_policy") == "initial_arm_rrt_connect":
                actual = self.sim.configuration()
                initial = np.asarray(self.plan["initial_q56"])
                errors = {
                    s: float(np.max(np.abs(actual[side_slice(s, True)] - initial[side_slice(s, True)])))
                    for s in self.plan["active_arms"]
                }
                self.result["return_to_initial"] = dict(
                    maximum_arm_error_rad=errors,
                    arm_tolerance_rad=self.settings["arm_tolerance"],
                    arrival_reached=all(e <= self.settings["arm_tolerance"] for e in errors.values()),
                )
            if self.mpc is not None:
                from ada_grasp_ctrl.mpc.offline import json_value

                if self.trial:
                    self.mpc_info.update(self.mpc.info)
                self.mpc_info["solver_degraded"] = self.mpc.runner.grasp_ctrl.solver_degraded
                if self.mpc_info["solver_degraded"]:
                    self.result["exit_code"] = 1
                if not self.mpc.completed:
                    self.mpc_info.update(
                        status="canceled" if self.cancel.is_set() else "failed", reason=self.result.get("error")
                    )
                write_json(
                    self.root / "mpc_episode.json",
                    json_value(
                        dict(
                            settings=self.mpc_settings,
                            summary=self.mpc_info,
                            steps=self.mpc_records,
                            solver_diagnostics=self.mpc.runner.grasp_ctrl.r_data["solver_diagnostics"],
                        )
                    ),
                )
            if self.trial:
                self.trial.close(self.root)
            if self.planner:
                self.planner.save()
            if self.cancel.is_set():
                self.result["status"] = "canceled"
            with self.lock:
                if not (self.simplified and self.result["pipeline_completed"]):
                    self.force_snapshot = None
            self.result.update(
                final_object_pose=body_pose(self.sim).tolist(),
                last_observation=self.latest,
                pre_lift_pose=self.pre_lift_pose.tolist() if self.pre_lift_pose is not None else None,
            )
            write_json(self.root / "execution_report.json", self.result)
            if self.recording:
                self.recording.finish(self.root)
        return self.result
