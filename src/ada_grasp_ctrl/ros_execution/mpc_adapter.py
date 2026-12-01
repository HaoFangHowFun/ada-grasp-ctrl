"""Shared publisher's asynchronous MPC reference source; owns no command publishers."""

from copy import deepcopy
from pathlib import Path
from uuid import uuid4

from ada_grasp_ctrl.experiments.right_ros_contract import JOINT_NAMES
from ada_grasp_ctrl.mpc.contracts import MPCProposal, fresh
from ada_grasp_ctrl.mpc.ipc import MPCWorker
from ada_grasp_ctrl.mpc.live_execution import LiveFeed
from ada_grasp_ctrl.mpc.reference import linear_reference
from ada_grasp_ctrl.pipeline.mpc_episode import dispatch, scheduled_stage
from ada_grasp_ctrl.ros_execution.shared_packet import stage_reference


class HardwareMPC:
    """Run one isolated episode across active stages while the shared stream continues."""

    def __init__(self, packet: dict, config: dict, runtimes: dict, log: object) -> None:
        self.packet, self.settings, self.log = packet, deepcopy(config["settings"]), log
        self.info = dispatch(packet, self.settings)
        self.side = self.info["side"]
        self.worker = self.feed = None
        self.running = self.complete = self.carry_checked = False
        self.grasp_complete = False
        self.full_placement = any(s["phase"] == "place" for s in packet["schedule"]["stages"])
        self.release_pending = False
        self.release_checked = False
        self.retreat_pending = self.retreat_checked = False
        self.request_prefix, self.request_sequence, self.pending_request = uuid4().hex, 0, None
        self.solve_phase = None
        self.pending_solve: dict | None = None
        self.last_solve_submit: float | None = None
        self.checking = False
        self.runtime_stages = {}
        self.goal = self.anchor = None
        self.next_solve = self.segment_started = None
        if self.info["active"]:
            self.feed = LiveFeed(runtimes[self.side], side=self.side)
            self.worker = MPCWorker(
                config["python"],
                dict(
                    schema_version=1,
                    plan=packet,
                    settings=self.settings,
                    robot_snapshot=config["robot_snapshot"],
                    package_share=config["package_share"],
                    table_plane=config["table_plane"],
                ),
                Path(log.path).parent / "isolated-worker.log",
                module="ada_grasp_ctrl.dual_mpc.worker",
            )
        log.result["mpc"] = self.info

    def submit(self, request: dict) -> None:
        """Associate each bounded mailbox response with its episode and operation."""
        self.request_sequence += 1
        request = {**request, "request_id": f"{self.request_prefix}:{self.request_sequence}"}
        self.worker.submit_state(request)
        self.pending_request = (request["request_id"], request.get("operation", "solve"))
        if self.pending_request[1] == "solve":
            now = request["now"]
            interval = None if self.last_solve_submit is None else now - self.last_solve_submit
            self.pending_solve = dict(
                request_id=request["request_id"],
                operation="solve",
                phase=request.get("phase"),
                reference_time_s=request.get("reference_time_s"),
                submitted_at=now,
                feedback_source_timestamp=request["feedback"]["source_timestamp"],
                feedback_receive_timestamp=request["feedback"]["receive_timestamp"],
                soft_deadline=self.grasp_complete and scheduled_stage(request.get("phase")) == 4,
                soft_deadline_miss=False,
                submit_interval_s=interval,
                hold_started_at=now if self.goal is None else max(now, self.segment_started + 0.1),
            )
            self.last_solve_submit = now

    def _solve_timing(self, now: float, outcome: str, result: dict | None = None) -> None:
        """Record once per request outcome, using the original submit clock."""
        pending = self.pending_solve
        hold = max(0.0, now - pending["hold_started_at"])
        self.log.event(
            "mpc_solve_timing",
            **pending,
            outcome=outcome,
            observed_at=now,
            received_at=now if result is not None else None,
            request_age_s=now - pending["submitted_at"],
            result_age_s=now - result["computed_at"] if result and "computed_at" in result else None,
            solve_duration_s=result.get("solve_duration_s") if result else None,
            held_reference=hold > 0,
            hold_duration_s=hold,
        )

    def _poll_result(self, now: float, phase: str | None) -> dict | None:
        """Expire Stage 4 at the existing result horizon; never extend input timestamps.

        The worker's computed_at is the request's now, not its completion time.
        Planning keeps its separate budget. Request metadata, rather than the
        current publisher phase, determines whether the 100 ms deadline is soft.
        """
        pending = getattr(self, "pending_solve", None)
        soft = pending is not None and pending["soft_deadline"]
        outcome = "failure"
        try:
            if soft:
                outcome = "stale_discarded"
                fresh(pending["submitted_at"], pending["submitted_at"], now, 0.25)
                outcome = "failure"
            result = self.worker.poll(raw=True, timeout=None if self.checking or soft else 0.1)
            if (
                soft
                and not pending["soft_deadline_miss"]
                and (
                    now - pending["submitted_at"] > 0.1
                    or (result is None and now - pending["submitted_at"] >= 0.1)
                    or (result is not None and result.get("solve_duration_s", 0) > 0.1)
                )
            ):
                pending["soft_deadline_miss"] = True
                self._solve_timing(now, "soft_deadline_miss", result)
            if result is None:
                return None
            if (result.get("request_id"), result.get("operation")) != self.pending_request:
                raise ValueError("MPC worker response ownership mismatch")
            self.pending_request = None
            self.log.event("mpc_proposal", **result)
            if result.get("error"):
                self.info["solver_degraded"] = result.get("solver_degraded", False)
                raise ValueError(result["error"])
            if not self.checking:
                computed_at = result["computed_at"]
                outcome = "stale_discarded"
                fresh(computed_at, computed_at, now, 0.25)
                outcome = "failure"
                # Reuse the publisher's numeric contract before recording acceptance.
                # Its 28-coordinate name template is internal, as in SharedStageStream.
                MPCProposal(
                    JOINT_NAMES,
                    result["command"],
                    not (result["complete"] or (result.get("grasp_complete") and result["command"] is None)),
                    computed_at,
                    result["solve_duration_s"],
                    "isolated_worker",
                )
                if not soft and result["solve_duration_s"] > 0.1:
                    raise ValueError("MPC solve deadline missed")
                if soft and (self.complete or pending["phase"] != phase):
                    self._solve_timing(now, "obsolete_discarded", result)
                    self.pending_solve = None
                    return None
                if pending is not None:
                    self._solve_timing(
                        now, "late_accepted" if pending["soft_deadline_miss"] else "on_time_accepted", result
                    )
                    self.pending_solve = None
            return result
        except Exception:
            if pending is not None:
                self._solve_timing(now, outcome)
                self.pending_solve = None
            raise

    def begin(self, phase: str, now: float) -> None:
        if self.info["active"] and not self.running and not self.complete and phase == self.info["start_stage"]:
            self.running = True
            self.next_solve = now
            self.info.update(status="active", start_s=now)

    def reference(
        self, now: float, feedback: dict, command: list, *, stage: dict | None = None, elapsed: float = 0.0
    ) -> list:
        """Poll without blocking; continue the existing 100 ms linear segment during solves."""
        result = self._poll_result(now, stage["phase"] if stage else None)
        if result is not None:
            if self.checking:
                self.runtime_stages.update({s["phase"]: s for s in result["stages"]})
                self.carry_checked = True
                self.checking = False
                if self.retreat_pending:
                    self.retreat_checked = True
                    self.retreat_pending = False
                    self.info["runtime_retreat"] = dict(stages=result["stages"], planning=result["retreat_planning"])
                elif self.release_pending:
                    self.release_checked = True
                    self.release_pending = False
                    self.info["release_validation"] = result["carry_checked"]
                else:
                    self.info["carry_validation"] = result["carry_checked"]
                return list(self.goal)
            if self.release_pending:
                # A final in-flight solve may finish after the scheduled boundary.
                # Its proposal cannot replace the captured bounded release command.
                pass
            elif result["complete"] or (result.get("grasp_complete") and result["command"] is None):
                self.grasp_complete = True
                self.complete = result["complete"]
                if self.complete:
                    self.info["end_s"] = now
                self.info.update(
                    status="completed" if self.complete else "grasp_complete",
                    grasp_end_s=now,
                    final_reference=list(self.goal),
                    final_measured=feedback[self.side]["positions_rad"],
                    completion=result["diagnostics"],
                )
                self.submit(
                    dict(operation="validate_carry", now=now, feedback=feedback, goal=self.goal, limits=self.limits)
                )
                self.checking = True
            else:
                if scheduled_stage(self.solve_phase) == 3:
                    result["command"][:6] = list(command[:6])
                self.anchor, self.goal, self.segment_started = list(command), result["command"], now
        if self.release_pending and not self.checking and self.worker.pending is None:
            self.submit(
                dict(operation="validate_release", now=now, feedback=feedback, goal=self.goal, limits=self.limits)
            )
            self.checking = True
        scheduled = stage is not None and scheduled_stage(stage["phase"]) is not None and self.grasp_complete
        if (
            not self.complete
            and not self.checking
            and (not self.grasp_complete or scheduled)
            and now >= self.next_solve
            and self.worker.pending is None
        ):
            _, tactile = self.feed.sample()
            self.solve_phase = stage["phase"] if stage else None
            self.submit(
                dict(
                    schema_version=1,
                    now=now,
                    feedback=feedback[self.side],
                    q_cmd=list(command),
                    tactile=tactile,
                    phase=stage["phase"] if stage else None,
                    reference=(
                        stage_reference(
                            stage,
                            self.side,
                            stage["arms"][self.side]["start_positions_rad"],
                            elapsed + 0.1,
                            stage["duration_s"],
                        )
                        if scheduled
                        else None
                    ),
                    reference_time_s=elapsed + 0.1 if scheduled else None,
                    full_positions_rad=sum((feedback[s]["positions_rad"] for s in ("left", "right")), []),
                )
            )
            self.next_solve = now + 0.1
        if self.goal is None:
            return list(command)
        return linear_reference(self.anchor, self.goal, now - self.segment_started, 0.1)

    def ready_for_carry(self, guard: object) -> bool:
        """Finish the final bounded reference using the stream's existing endpoint tolerance."""
        return (
            (self.complete or self.grasp_complete)
            and self.carry_checked
            and max(abs(a - b) for a, b in zip(guard.q, self.goal)) < 1e-8
            and all(v == 0 for v in guard.velocity)
        )

    def prepare_retreat(self, now: float, feedback: dict, command: list) -> bool:
        """Keep the completed Release hold while its worker prepares a checked return."""
        if self.retreat_checked:
            return True
        if not self.retreat_pending:
            self.goal = self.anchor = list(command)
            self.segment_started = now
            self.submit(dict(operation="plan_retreat", now=now, feedback=feedback, goal=command, limits=self.limits))
            self.retreat_pending = self.checking = True
        else:
            self.reference(now, feedback, command)
        return self.retreat_checked

    def finish_placement(self, now: float, command: list) -> None:
        """Capture the timed boundary; retained connection checks run in the worker."""
        if self.complete:
            return
        self.complete = True
        self.release_pending = True
        self.goal = self.anchor = list(command)
        self.segment_started = now
        self.info.update(
            status="completed", end_s=now, final_command=list(command), termination="placement_schedule_complete"
        )

    def adapt(self, stage: dict, previous: list, limits: dict) -> dict:
        # Timing and collision sampling run in the worker, never on the 100 Hz
        # publisher clock. Use the final bounded command as the exact boundary.
        result = deepcopy(self.runtime_stages[stage["phase"]])
        if self.full_placement and not self.complete and scheduled_stage(stage["phase"]) is not None:
            # These are the checked timed nominal references. Adaptive feedback
            # must not redefine the next phase's palm reference or settle dwell.
            return result
        result["arms"][self.side]["start_positions_rad"] = list(previous)
        if "rounded_path" in result:
            result["rounded_path"][0]["controls"][self.side][0] = list(previous)
        return result

    def close(self) -> None:
        if self.worker is not None:
            if getattr(self, "pending_solve", None) is not None:
                self.log.event("mpc_solve_cancelled", **self.pending_solve)
                self.pending_solve = None
            if self.info["status"] == "active":
                self.info["status"] = "stopped"
            self.worker.close()
