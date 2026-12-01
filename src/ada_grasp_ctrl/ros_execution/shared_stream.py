"""One clock and one completion decision for paired, bounded non-MPC references."""

from __future__ import annotations

import math
from typing import Callable

from ada_grasp_ctrl.experiments.right_ros_contract import JOINT_NAMES, finite_vector, side_names
from ada_grasp_ctrl.mpc.baseline_stream import BaselineStream
from ada_grasp_ctrl.mpc.contracts import JointFeedback, MPCProposal, fresh
from ada_grasp_ctrl.pipeline.plan import check_start
from .motion import arrival_reached
from .shared_packet import SIDES, number, receiver_config, validate_shared_packet, stage_reference


class SharedStageStream:
    """Prepare complete paired frames before publication; any fault latches combined silence.

    BaselineStream is reused as an unchanged 28-coordinate numerical guard. Its
    legacy right-name template is internal only: side names and model limits are
    checked here before adaptation, and every emitted name uses the actual side.
    No MPC solver, independent side timer, ROS publisher or driver lives here.
    """

    def __init__(
        self,
        packet: dict,
        limits: dict,
        event: Callable[..., None] | None = None,
        *,
        start_validator: Callable[[dict, dict], dict] | None = None,
        mpc: object | None = None,
    ) -> None:
        if packet.get("environment") == "hardware":
            from .shared_hardware import validate_hardware_packet

            self.packet = validate_hardware_packet(packet)
        else:
            self.packet = validate_shared_packet(packet)
        self.timed = self.packet["schema_version"] == 2
        self.arms = self.packet["plan_identity"]["active_arms"]
        self.schedule = self.packet["schedule"]
        self.configs = {side: receiver_config(self.packet, side) for side in SIDES}
        self.event = event or (lambda kind, **data: None)
        if set(limits) != set(SIDES):
            raise ValueError("Both side model limits are required")
        self.limits = {}
        for side in SIDES:
            if limits[side]["joint_names"] != list(sum(side_names(side), ())):
                raise ValueError(f"{side}: model joint order differs")
            self.limits[side] = {
                key: finite_vector(limits[side][key], 28, f"{side}.{key}") for key in ("lower", "upper", "velocity")
            }
            if any(lo >= hi or v <= 0 for lo, hi, v in zip(*self.limits[side].values())):
                raise ValueError(f"{side}: invalid model limits")
        self.mpc = mpc
        if mpc is not None:
            mpc.limits = self.limits
        self.active_stage = None
        self.start_validator = start_validator
        self.alignment = None
        self.index = 0
        self.guards = {}
        self.fault = None
        self.done = False
        self.last_tick = None
        self.sources = {}
        self.settled = None
        if self.timed:
            from .trajectory import verify_samples

            # Hardware accepts different model metadata, but every sample must
            # satisfy both the reviewed project limits and observed driver limits.
            if self.packet["environment"] != "hardware" and limits != self.packet["model_limits"]:
                raise ValueError("Timed packet differs from live model limits")
            verify_samples(self.schedule, {s: self.packet["snapshot"][s]["positions_rad"] for s in SIDES}, limits)
        # Reject every endpoint before creating a command publisher.
        for side in SIDES:
            self._limits(side, self.packet["snapshot"][side]["positions_rad"])
        for stage in self.schedule["stages"]:
            for side, target in stage["arms"].items():
                self._limits(side, target["positions_rad"])
                previous = target["start_positions_rad"]
                for point, duration in zip(stage.get("waypoints_rad", []), stage.get("segment_durations_s", [])):
                    self._limits(side, point[side])
                    if not self.timed and duration + 1e-6 < self._minimum(side, previous, point[side]):
                        raise ValueError(f"lift.{side}: waypoint violates model duration limits")
                    previous = point[side]
                if not self.timed and stage["duration_s"] + 1e-6 < self._minimum(
                    side, target["start_positions_rad"], target["positions_rad"]
                ):
                    raise ValueError(f"{stage['phase']}.{side}: schedule violates model duration limits")

    def _limits(self, side: str, positions: list[float]) -> None:
        values = finite_vector(positions, 28, side)
        limits = self.limits[side]
        if any(not lo - 1e-9 <= q <= hi + 1e-9 for q, lo, hi in zip(values, limits["lower"], limits["upper"])):
            raise ValueError(f"{side}: joint-limit violation")

    def _minimum(self, side: str, start: list[float], end: list[float], *, include_hand: bool = True) -> float:
        """Use the receiver's existing quintic-derived minimum, including model speed caps."""
        c, times = self.configs[side], []
        for group, sl in (("arm", slice(0, 6)), ("hand", slice(6, 28))):
            if group == "hand" and not include_hand:
                continue
            delta = max(abs(a - b) for a, b in zip(start[sl], end[sl]))
            speed = min(c[group + "_speed"], min(self.limits[side]["velocity"][sl]))
            times.extend([1.875 * delta / speed, math.sqrt(5.774 * delta / c[group + "_acceleration"])])
        return max(times)

    def _feedback(self, feedback: dict, now: float) -> dict[str, list[float]]:
        if set(feedback) != set(SIDES):
            raise ValueError("Both side feedback streams are required")
        actual = {}
        for side in SIDES:
            sample = feedback[side]
            if sample.get("fault"):
                raise ValueError(f"{side}: {sample['fault']}")
            if sample["joint_names"] != list(sum(side_names(side), ())):
                raise ValueError(f"{side}: feedback routing/names differ")
            source = number(sample["source_timestamp"], f"{side}.source_timestamp")
            received = number(sample["receive_timestamp"], f"{side}.receive_timestamp")
            fresh(source, received, now, self.configs[side]["feedback_timeout"])
            if source < self.sources.get(side, source):
                raise ValueError(f"{side}: reordered feedback")
            self.sources[side] = source
            actual[side] = finite_vector(sample["positions_rad"], 28, f"{side}.feedback")
            self._limits(side, actual[side])
            if side not in self.arms:
                check_start(actual[side], self.packet["snapshot"][side]["positions_rad"])
        return actual

    @staticmethod
    def _numeric_feedback(sample: dict, side: str) -> JointFeedback:
        return JointFeedback(
            tuple(JOINT_NAMES),
            tuple(sample["positions_rad"]),
            sample["source_timestamp"],
            sample["receive_timestamp"],
            f"validated_{side}_coordinates",
        )

    def start(self, feedback: dict, now: float) -> None:
        """Bind measured starts and model limits before the first paired frame."""
        if self.last_tick is not None or self.fault or self.done:
            raise ValueError("Shared stream cannot restart")
        try:
            now = number(now, "now")
            actual = self._feedback(feedback, now)
            for side in SIDES:
                check_start(actual[side], self.packet["snapshot"][side]["positions_rad"])
            expected = {s: self.packet["snapshot"][s]["positions_rad"].copy() for s in SIDES}
            self.event(
                "start_bound",
                monotonic_time=now,
                actual=actual,
                reviewed=expected,
                delta_rad={s: [a - b for a, b in zip(actual[s], expected[s])] for s in SIDES},
            )
            if self.timed and any(actual[s] != expected[s] for s in self.arms):
                if self.start_validator is None:
                    raise ValueError("Measured start differs: a collision-checked start alignment is required")
                from .start_alignment import alignment_stage

                self.alignment = alignment_stage(actual, expected, self.arms, self.limits, self.packet)
                diagnostic = self.start_validator(actual, expected)
                if not isinstance(diagnostic, dict) or diagnostic.get("status") != "success":
                    raise ValueError("Start alignment collision validation did not succeed")
                self.event("start_alignment_checked", duration_s=self.alignment["duration_s"], **diagnostic)
            self._begin(actual, feedback, now)
        except Exception as error:
            self.abort(str(error))
            raise

    def _begin(self, actual: dict, feedback: dict, now: float) -> None:
        stage = self.alignment or self.schedule["stages"][self.index]
        if self.mpc is not None and self.alignment is None:
            self.mpc.begin(stage["phase"], now)
            if self.mpc.complete or getattr(self.mpc, "grasp_complete", False):
                stage = self.mpc.adapt(stage, list(self.guards[self.mpc.side].q), self.limits)
        self.active_stage = stage
        duration = stage["duration_s"]
        if self.timed:
            self.starts = {s: stage["arms"][s]["start_positions_rad"].copy() for s in self.arms}
            for side in self.arms:
                if side not in self.guards:
                    limits = self.limits[side]
                    config = {
                        k: v
                        for k, v in self.configs[side].items()
                        if k not in ("side", "active_arms", "tip_frame", "mode", "path_verified")
                    }
                    guard = BaselineStream(
                        tuple(limits["lower"]),
                        tuple(limits["upper"]),
                        tuple(limits["velocity"]),
                        config=config,
                        hardware_enabled=self.packet["environment"] == "hardware",
                    )
                    guard.start(self._numeric_feedback(feedback[side], side), now, owner="baseline")
                    self.guards[side] = guard
                elif list(self.guards[side].q) != self.starts[side]:
                    from ada_grasp_ctrl.pipeline.mpc_episode import scheduled_stage

                    continuous = (
                        self.mpc is not None
                        and self.mpc.running
                        and getattr(self.mpc, "grasp_complete", False)
                        and side == self.mpc.side
                        and scheduled_stage(stage["phase"]) is not None
                    )
                    if not continuous:
                        raise ValueError("Reviewed stage starts differ from last commands")
            self.reference_elapsed = 0.0
            self.began = self.last_tick = now
            self.duration, self.settled = duration, None
            self.event(
                "start_alignment_started" if self.alignment is not None else "stage_started",
                phase=stage["phase"],
                index=-1 if self.alignment is not None else self.index,
                stage_start_time=now,
                reviewed_duration_s=duration,
                duration_s=duration,
                active_arms=self.arms,
            )
            return
        for side in self.arms:
            check_start(actual[side], stage["arms"][side]["start_positions_rad"], ignore_hand_error=self.index > 0)
            if duration + 1e-6 < self._minimum(
                side, actual[side], stage["arms"][side]["positions_rad"], include_hand=False
            ):
                raise ValueError(f"{side}: fresh arm state requires a longer reviewed duration")
            # Preserve legacy nonblocking-hand policy: refresh starts and extend one
            # shared duration if contact left fingers away from their previous targets.
            duration = max(duration, self._minimum(side, actual[side], stage["arms"][side]["positions_rad"]))
            if "waypoints_rad" in stage:
                first = self._minimum(side, actual[side], stage["waypoints_rad"][0][side])
                duration = max(duration, first * stage["duration_s"] / stage["segment_durations_s"][0])
        if duration > 300:
            raise ValueError("Fresh state requires more than the existing 300 second bound")
        self.starts = {side: actual[side].copy() for side in self.arms}
        for side in self.arms:
            limits = self.limits[side]
            config = {
                k: v
                for k, v in self.configs[side].items()
                if k not in ("side", "active_arms", "tip_frame", "mode", "path_verified")
            }
            guard = BaselineStream(
                tuple(limits["lower"]),
                tuple(limits["upper"]),
                tuple(limits["velocity"]),
                config=config,
                hardware_enabled=self.packet["environment"] == "hardware",
            )
            guard.start(self._numeric_feedback(feedback[side], side), now, owner="baseline")
            self.guards[side] = guard
        self.began = self.last_tick = now
        self.duration, self.settled = duration, None
        self.event(
            "stage_started",
            phase=stage["phase"],
            index=self.index,
            stage_start_time=now,
            reviewed_duration_s=stage["duration_s"],
            duration_s=duration,
            active_arms=self.arms,
        )

    def abort(self, reason: str) -> None:
        """Latch whole-stage silence; the ROS owner requests existing bounded arm stops."""
        if self.fault is None:
            self.fault = reason
            if self.mpc is not None and self.mpc.info["active"]:
                self.mpc.info.update(status="failed", error=reason)
            for guard in self.guards.values():
                guard.stop(reason)
            self.event("shared_abort", index=self.index, reason=reason)

    def tick(self, now: float, feedback: dict, *, transport_ok: bool = True) -> dict | None:
        """Prepare all sides atomically at 100 Hz; emit no partial frame on a guard failure.

        Returns:
            One paired command/audit frame, or None before the next cadence tick or after completion.

        Raises:
            ValueError: On any side's fault, stale feedback, unsafe output or shared timeout.
        """
        if self.fault:
            raise ValueError(self.fault)
        if self.done:
            return None
        try:
            now = number(now, "now")
            if self.last_tick is None or not transport_ok:
                raise ValueError("Stream not started or command routing/ownership failed")
            actual = self._feedback(feedback, now)
            dt = now - self.last_tick
            if not 0 <= dt <= 0.05 + 1e-9:
                raise ValueError("Command-rate stall or clock regression")
            if dt < 0.01 - 1e-9:
                return None
            stage = self.active_stage
            elapsed = now - self.began
            if self.timed:
                # Sample with the same elapsed time used by the output guard.
                # Stop exactly at each geometric corner; discard overshoot rather
                # than skipping a waypoint or emitting a catch-up burst.
                reference_elapsed = self.reference_elapsed + dt
                boundary = 0.0
                for ticks in stage["segment_ticks"]:
                    boundary += ticks * 0.01
                    if boundary > self.reference_elapsed + 1e-9:
                        reference_elapsed = min(reference_elapsed, boundary)
                        break
            else:
                reference_elapsed = elapsed
            progress = min(1.0, reference_elapsed / self.duration)
            commands, references, errors = {}, {}, {}
            mpc_running = self.mpc is not None and self.mpc.running
            mpc_desired = None
            if mpc_running:
                mpc_desired = self.mpc.reference(
                    now, feedback, list(self.guards[self.mpc.side].q), stage=stage, elapsed=reference_elapsed
                )
                from ada_grasp_ctrl.pipeline.mpc_episode import scheduled_stage

                if scheduled_stage(stage["phase"]) == 3 and self.mpc.grasp_complete:
                    nominal = stage_reference(
                        stage, self.mpc.side, self.starts[self.mpc.side], reference_elapsed, self.duration
                    )
                    mpc_desired[:6] = nominal[:6]
            adaptive_release = (
                self.mpc is not None
                and self.mpc.info["active"]
                and getattr(self.mpc, "release_checked", False)
                and stage["phase"] in ("release", "release_1", "release_2")
            )
            bounded_mpc = mpc_running or adaptive_release
            for side in self.arms:
                target = stage["arms"][side]["positions_rad"]
                desired = (
                    mpc_desired
                    if mpc_running
                    else stage_reference(stage, side, self.starts[side], reference_elapsed, self.duration)
                )
                guard = self.guards[side]
                previous, velocity = guard.q, guard.velocity
                acceleration_dt = (
                    (guard.previous_dt + dt) / 2
                    if self.timed and not bounded_mpc and guard.previous_dt is not None
                    else dt
                )
                guard.accept(MPCProposal(tuple(JOINT_NAMES), tuple(desired), True, now, 0, "linear"), now)
                try:
                    bounded = guard.tick(
                        now, self._numeric_feedback(feedback[side], side), reviewed=self.timed and not bounded_mpc
                    )
                except ValueError as error:
                    self.event(
                        "command_rejected",
                        side=side,
                        phase=stage["phase"],
                        index=-1 if self.alignment is not None else self.index,
                        monotonic_time=now,
                        command_dt_s=dt,
                        reference_elapsed_s=reference_elapsed,
                        reason=str(error),
                        previous_command_rad=list(previous),
                        desired_command_rad=desired,
                        actual_positions_rad=actual[side],
                    )
                    raise ValueError(f"{side}: {error}") from error
                if bounded is None:
                    raise ValueError("Side cadence differs from common stage cadence")
                self._limits(side, list(bounded))
                for q, old, old_v, speed, acceleration, step in zip(
                    bounded, previous, velocity, guard.speed, guard.acceleration, guard.step
                ):
                    v = (q - old) / dt
                    if (
                        abs(v) > speed + 1e-8
                        or abs(v - old_v) > acceleration * acceleration_dt + 1e-8
                        or abs(q - old) > step + 1e-8
                    ):
                        raise ValueError(f"{side}: bounded output violates speed/acceleration/step limits")
                if bounded_mpc:
                    guard.previous_dt = dt
                commands[side], references[side] = list(bounded), desired
                errors[side] = [t - q for t, q in zip(target, actual[side])]
            stationary = self.packet["snapshot"]
            arm_positions = [(commands[s] if s in self.arms else stationary[s]["positions_rad"])[:6] for s in SIDES]
            frame = dict(
                phase=stage["phase"],
                index=-1 if self.alignment is not None else self.index,
                monotonic_time=now,
                stage_start_time=self.began,
                stage_end_time=self.began + self.duration,
                progress=progress,
                duration_s=self.duration,
                command_dt_s=dt,
                reference_elapsed_s=reference_elapsed,
                arm=dict(
                    joint_names=list(side_names("left")[0] + side_names("right")[0]),
                    positions_rad=sum(arm_positions, []),
                ),
                hands={s: dict(joint_names=list(side_names(s)[1]), positions_rad=commands[s][6:]) for s in self.arms},
                reference=references,
                commands=commands,
                feedback=feedback,
                target_error_rad=errors,
            )
            self.last_tick = now
            if self.timed:
                self.reference_elapsed = reference_elapsed
            timed_complete = self.timed and stage["completion"] == "timed"
            hand_arrival = stage.get("hand_arrival_required", False)
            reached = reference_elapsed >= self.duration and all(
                (timed_complete or arrival_reached(errors[s], self.configs[s]))
                and (not hand_arrival or max(abs(v) for v in errors[s][6:]) <= self.configs[s]["hand_tolerance"])
                and max(abs(q - t) for q, t in zip(commands[s], stage["arms"][s]["positions_rad"])) < 1e-8
                for s in self.arms
            )
            scheduled_mpc = mpc_running and stage["phase"] not in ("pregrasp", "grasp", "squeeze")
            if mpc_running:
                reached = (
                    reference_elapsed >= self.duration
                    if scheduled_mpc
                    else self.mpc.ready_for_carry(self.guards[self.mpc.side])
                )
            self.settled = (now if self.settled is None else self.settled) if reached else None
            self.event("prepared_frame", **frame)
            dwell = (
                (stage["dwell_s"] if scheduled_mpc else 0.0)
                if mpc_running
                else (stage["dwell_s"] if self.timed else self.schedule["settle_time_s"])
            )
            if scheduled_mpc and reached and self.settled is not None and now - self.settled >= dwell:
                following = self.schedule["stages"][self.index + 1 :]
                if following and scheduled_stage(following[0]["phase"]) is None:
                    self.mpc.finish_placement(now, commands[self.mpc.side])
                    if not self.mpc.release_checked:
                        return frame
            if (
                self.settled is not None
                and now - self.settled >= dwell
                and (timed_complete or all(feedback[s]["source_timestamp"] > self.settled for s in SIDES))
            ):
                if (
                    self.mpc is not None
                    and self.mpc.info["active"]
                    and self.mpc.complete
                    and self.mpc.full_placement
                    and stage["phase"] == "release_2"
                    and not self.mpc.prepare_retreat(now, feedback, commands[self.mpc.side])
                ):
                    return frame
                if self.alignment is not None:
                    self.event("start_alignment_completed", monotonic_time=now)
                    self.alignment = None
                    self._begin(actual, feedback, now)
                    return frame
                self.event(
                    "stage_completed",
                    phase=stage["phase"],
                    index=self.index,
                    monotonic_time=now,
                    target_error_rad=errors,
                    hand_arrival_required=hand_arrival,
                )
                if not self.timed:
                    for guard in self.guards.values():
                        guard.stop("stage_complete")
                if mpc_running:
                    self.mpc.running = not self.mpc.complete
                    if not scheduled_mpc:
                        self.index = next(
                            i for i, item in enumerate(self.schedule["stages"]) if item["phase"] == "squeeze"
                        )
                self.index += 1
                if self.index == len(self.schedule["stages"]):
                    self.done = True
                    for guard in self.guards.values():
                        guard.stop("completed")
                else:
                    self._begin(actual, feedback, now)
            elif (
                not mpc_running
                and (reference_elapsed if self.timed else elapsed)
                > self.duration + self.configs[self.arms[0]]["settle_timeout"]
            ):
                raise ValueError("Shared stage arrival timeout")
            return frame
        except Exception as error:
            self.abort(str(error))
            raise
