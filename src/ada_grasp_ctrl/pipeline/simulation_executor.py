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
    """Step position actuators with a simulation clock; never assign object or robot poses."""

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
            planning_success=True,
            cleanup_completed=False,
            physical_grasp_acquisition=None,
            object_retention=None,
            physical_placement_success=None,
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

        self.mpc_settings = settings(config, mpc_settings)
        self.mpc_info = validate_execution(plan, self.mpc_settings)
        self.result["mpc"] = self.mpc_info
        self.mpc = self.mpc_contacts = None
        self.mpc_running = False
        self.mpc_next = None
        self.mpc_target = self.mpc_anchor = self.mpc_held = None
        self.mpc_records = []
        self.mpc_runtime_stages = {}
        self.latest = {}
        self.force_source = None
        self.force_snapshot = None
        from .validation_replay import TraceWriter

        self.replay_trace = TraceWriter(self)
        self.force_error = ""
        try:
            self.force_source = SimulationForceSource(self.sim)
        except Exception as error:
            self.force_error = f"Contact forces: {type(error).__name__}: {str(error)[:180]}"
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

    def capture_failure(
        self, phase: str, elapsed: float, reference_q: np.ndarray, rows: list, rejected: list, policy: str
    ) -> None:
        """Capture the actual rejected frame before propagating any collision error."""
        actual = self.sim.configuration()
        evidence = dict(
            candidate_id=self.plan["candidate_id"],
            active_grasp_mode=self.plan["execution_mode"],
            active_arms=self.plan["active_arms"],
            phase=phase,
            subphase=phase,
            time_s=float(self.sim.data.time),
            phase_elapsed_s=elapsed,
            policy=policy,
            q56=actual.tolist(),
            reference_q56=np.asarray(reference_q).tolist(),
            object_pose=body_pose(self.sim).tolist(),
            contacts=rows,
            rejected_contacts=rejected,
            tracking_error_rad=(actual - reference_q).tolist(),
            maximum_tracking_error_rad=float(np.max(np.abs(actual - reference_q))),
        )
        if hasattr(self, "replay_trace"):
            self.replay_trace.append(evidence, terminal=True)
        self.result["collision_failure"] = evidence
        self.latest.update(phase=phase, collision_failure=evidence)
        write_json(self.root / "collision_failure.json", evidence)
        np.savez(
            self.root / "failure_state.npz",
            time=float(self.sim.data.time),
            **{
                key: getattr(self.sim.data, key).copy()
                for key in ("qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied")
            },
        )

    def check_retreat_contacts(self, actual: np.ndarray, commanded: np.ndarray, elapsed: float, rows: list) -> None:
        """Apply the existing directed separation rule to measured thumb/arm motion."""
        from ada_grasp_ctrl.motion_planning.placement_collision import ROBOT_TOLERANCE

        monitor = getattr(self, "nominal_retreat_monitor", None)
        if monitor is None:
            return
        observation = monitor["scene"].observe(self.sim.data)
        history, violations = monitor["history"].advance(observation, ROBOT_TOLERANCE)
        bad = []
        for violation in violations:
            pair = violation["pair"]
            bad.append(
                dict(
                    **violation,
                    geom_ids=list(pair),
                    geoms=[self.sim.model.geom(g).name for g in pair],
                    bodies=[self.sim.model.body(int(self.sim.model.geom_bodyid[g])).name for g in pair],
                    penetration_m=max(0.0, -violation["distance_m"]),
                    rejected=True,
                    policy="directed_retreat_separation",
                )
            )
        if bad:
            self.capture_failure("retreat", elapsed, commanded, rows, bad, "directed_retreat_separation")
            raise ValueError("live_separation: " + bad[0]["reason"])
        monitor["history"] = history

    def tick(self, stage: dict, elapsed: float, stream: object, *, post_hold: bool = False) -> bool:
        """Set every active target before the common step and record actual physical state."""
        q = reference(self.plan, stage, elapsed)
        phase = stage["phase"]
        nominal_q = q.copy()
        with self.lock:
            if not self.mpc_running:
                for side in self.plan["active_arms"]:
                    self.sim.set_target(q[side_slice(side)], side=side)
            for index in range(self.substeps):
                if self.mpc_running:
                    self.mpc_solve()
                    self.apply_mpc_command(nominal_q, nominal_tick=index == 0)
                    q = self.sim.targets.copy()
                    if not (self.mpc.grasp_complete and self.mpc.full_placement):
                        phase = "squeeze" if self.mpc.index >= len(self.mpc.runner.path_approach) else stage["phase"]
                for side in set(("left", "right")) - set(self.plan["active_arms"]):
                    block = side_slice(side)
                    if not np.array_equal(self.sim.targets[block], self.initial_targets[block]):
                        raise ValueError("Passive command changed")
                self.scene.apply_forces()
                self.sim.step()
                if np.any(self.sim.data.warning.number != self.warning_start):
                    raise FloatingPointError("MuJoCo numerical warning")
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
            rejected = forbidden_contacts(
                rows, self.plan["active_arms"], phase=contact_phase, simulation_execution=True
            )
            if rejected:
                self.capture_failure(phase, elapsed, q, rows, rejected, "simulation_execution")
                raise ValueError("live_collision")
            if phase == "retreat" and self.mpc is None:
                self.check_retreat_contacts(actual, q, elapsed, rows)
            if self.planner:
                try:
                    self.planner.check_live(actual, q, elapsed)
                except ValueError:
                    self.capture_failure(phase, elapsed, q, rows, rows, "planner_live_check")
                    raise
            if phase == "squeeze":
                acquired = all(
                    any(r["category"] == "robot_object" and s in r["sides"] for r in rows)
                    for s in self.plan["active_arms"]
                )
                self.result["physical_grasp_acquisition"] = bool(acquired)
            if phase in ("lift", "reorient", "transport", "place"):
                retained_contact = any(r["category"] == "robot_object" for r in rows)
                previous_retention = self.result["object_retention"]
                self.result["object_retention"] = bool(retained_contact and previous_retention is not False)
            errors = {
                side: (actual[side_slice(side)] - stage["arms"][side]["positions_rad"]).tolist()
                for side in self.plan["active_arms"]
            }
            arrival_settings = {
                **self.settings,
                "hand_arrival_required": stage.get("hand_arrival_required", self.settings["hand_arrival_required"]),
            }
            if phase == "release_2" and self.plan["schedule"].get("retreat_policy") == "initial_arm_rrt_connect":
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
                self.ever_retained |= retained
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
                phase=phase,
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
            self.replay_trace.append(self.latest, self.force_snapshot)
            stream.write(json.dumps(self.latest, allow_nan=False) + "\n")
            return arrived

    def apply_mpc_command(self, nominal: np.ndarray, *, nominal_tick: bool) -> None:
        """Compose independent 25 Hz arm and 50 Hz MPC targets before physics.

        Five increments each hold for five 4 ms steps. The endpoint is therefore
        applied for the last 20 ms before the next 10 Hz observation/solve.
        """
        from .mpc_episode import scheduled_stage

        if self.mpc_target is None:
            return
        steps = round((float(self.sim.data.time) - self.mpc_started) / self.dt)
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
        result = self.mpc.step(
            now,
            self.sim.configuration()[block],
            self.sim.targets[block],
            self.mpc_contacts.observe(),
            phase=self.mpc_stage["phase"],
            reference=reference(self.plan, self.mpc_stage, now - self.mpc_stage_began + 0.1)[block],
            reference_time=now - self.mpc_stage_began + 0.1,
        )
        result.setdefault("diagnostics", {}).update(
            applied_command=self.sim.targets[block].tolist(),
            measured_configuration=self.sim.configuration()[block].tolist(),
        )
        self.mpc_records.append(result)
        self.mpc_info.update(self.mpc.info)
        if result["complete"] or (result.get("grasp_complete") and result["command"] is None):
            self.mpc_held = self.sim.targets[block][6:].copy()
            self.mpc_info.update(
                final_reference=self.mpc_target.tolist(), final_command=self.sim.targets[block].tolist()
            )
        else:
            target = self._bounded_mpc_target(result["command"])
            self.mpc_anchor = self.sim.targets[block].copy()
            self.mpc_target = target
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
        self.mpc = Episode(self.scene, self.plan, self.mpc_settings, self.sim.configuration())
        self.mpc_contacts = MuJoCoContactAdapter(
            self.sim.model,
            self.sim.data,
            **simulation_body_sets(self.sim, self.mpc.side),
        )
        self.mpc_running = True
        self.mpc_next = float(self.sim.data.time)
        self.mpc_info.update(start_s=self.mpc_next, status="active")

    def run(self, *, realtime: bool = True, continue_hold: bool = True, restored_boundary: Path | None = None) -> dict:
        """Execute the reviewed prefix, then retain final targets until explicitly canceled."""
        verify_plan(self.plan)
        if restored_boundary is not None:
            if self.mpc_info["active"] or not self.plan.get("runtime_tail"):
                raise ValueError("Boundary replay requires nominal simulation runtime tail")
            with np.load(restored_boundary, allow_pickle=False) as saved:
                spec = mujoco.mjtState(int(saved["state_spec"]))
                actual = np.empty(mujoco.mj_stateSize(self.sim.model, spec))
                mujoco.mj_getState(self.sim.model, self.sim.data, actual, spec)
                if not np.array_equal(actual, saved["integration_state"]) or not np.array_equal(
                    self.sim.targets, saved["targets"]
                ):
                    raise ValueError("Restored boundary differs from exact integration state or command")
            self.result["restored_boundary"] = str(restored_boundary)
        elif not np.allclose(self.sim.configuration(), self.plan["initial_q56"], atol=1e-10, rtol=0):
            raise ValueError("Settled robot changed after review")
        wall, start = time.monotonic(), float(self.sim.data.time)
        self.result["status"] = "executing"

        def pace() -> None:
            if realtime:
                self.cancel.wait(max(0, wall + float(self.sim.data.time) - start - time.monotonic()))

        try:
            with (self.root / "physics.jsonl").open("w", buffering=1) as stream:
                from .release_aware import runtime_stages

                def retreat_only():
                    from .mpc_retreat import simulation_retreat

                    yield simulation_retreat(self)

                stages = (
                    retreat_only()
                    if restored_boundary is not None
                    else runtime_stages(self)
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
                    if self.mpc_info["active"] and not generated_tail:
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
                    self.result["planning_segment"] = None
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
                if not self.cancel.is_set():
                    if self.placement:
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
            self.result.update(
                status="sim_numerical_failure",
                error=str(error),
                numerical_warnings=[
                    dict(index=i, count=int(w.number), last_info=int(w.lastinfo))
                    for i, w in enumerate(self.sim.data.warning)
                    if w.number
                ],
            )
        except (RuntimeError, ValueError, TimeoutError, InterruptedError) as error:
            if self.planner:
                self.planner.failure(error)
            self.result.update(status="motion_failed", error=str(error))
        finally:
            if self.result["status"] in ("motion_failed", "sim_numerical_failure"):
                self.result["failed_phase"] = (
                    self.result["planning_segment"] + "_planning"
                    if self.result.get("planning_segment")
                    else self.result["phase_events"][-1]["phase"]
                    if self.result["phase_events"]
                    else "initial"
                )
                self.result["failure_state"] = dict(
                    q56=self.sim.configuration().tolist(),
                    reference_q56=self.sim.targets.tolist(),
                    object_pose=body_pose(self.sim).tolist(),
                    time_s=float(self.sim.data.time),
                )
                np.savez(
                    self.root / "failure_state.npz",
                    time=float(self.sim.data.time),
                    **{
                        key: getattr(self.sim.data, key).copy()
                        for key in ("qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied")
                    },
                )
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
            if self.planner:
                self.planner.save()
            if self.cancel.is_set():
                self.result["status"] = "canceled"
            with self.lock:
                self.force_snapshot = None
            self.result.update(
                final_object_pose=body_pose(self.sim).tolist(),
                last_observation=self.latest,
                pre_lift_pose=self.pre_lift_pose.tolist() if self.pre_lift_pose is not None else None,
            )
            self.replay_trace.append(
                dict(
                    time_s=float(self.sim.data.time),
                    phase=self.result.get("failed_phase") or self.latest.get("phase", "unknown"),
                    q56=self.sim.configuration().tolist(),
                    object_pose=body_pose(self.sim).tolist(),
                    contacts=self.result.get("collision_failure", {}).get("contacts", self.latest.get("contacts", [])),
                ),
                terminal=True,
            )
            self.replay_trace.close()
            write_json(self.root / "execution_report.json", self.result)
        return self.result
