"""Shared publisher's asynchronous MPC reference source; owns no command publishers."""

from copy import deepcopy
from pathlib import Path

from ada_grasp_ctrl.mpc.contracts import fresh
from ada_grasp_ctrl.mpc.ipc import MPCWorker
from ada_grasp_ctrl.mpc.live_execution import LiveFeed
from ada_grasp_ctrl.mpc.reference import linear_reference
from ada_grasp_ctrl.pipeline.mpc_episode import dispatch


class HardwareMPC:
    """Run one isolated episode across active stages while the shared stream continues."""

    def __init__(self, packet: dict, config: dict, runtimes: dict, log: object) -> None:
        self.packet, self.settings, self.log = packet, deepcopy(config["settings"]), log
        self.info = dispatch(packet, self.settings)
        self.side = self.info["side"]
        self.worker = self.feed = None
        self.running = self.complete = self.carry_checked = False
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

    def begin(self, phase: str, now: float) -> None:
        if self.info["active"] and not self.running and not self.complete and phase == self.info["start_stage"]:
            self.running = True
            self.next_solve = now
            self.info.update(status="active", start_s=now)

    def reference(self, now: float, feedback: dict, command: list) -> list:
        """Poll without blocking; continue the existing 100 ms linear segment during solves."""
        # Only solves have the historical 100 ms deadline. Connection checks use
        # their existing per-edge planning deadlines; cancellation still kills the worker.
        result = self.worker.poll(raw=True, timeout=None if self.checking else 0.1)
        if result is not None:
            self.log.event("mpc_proposal", **result)
            if result.get("error"):
                self.info["solver_degraded"] = result.get("solver_degraded", False)
                raise ValueError(result["error"])
            if self.checking:
                self.runtime_stages = {s["phase"]: s for s in result["stages"]}
                self.carry_checked = True
                self.checking = False
                self.info["carry_validation"] = result["carry_checked"]
                return list(self.goal)
            fresh(result["computed_at"], result["computed_at"], now, 0.25)
            if result["solve_duration_s"] > 0.1:
                raise ValueError("MPC solve deadline missed")
            if result["complete"]:
                self.complete = True
                self.info.update(
                    status="completed",
                    end_s=now,
                    final_reference=list(self.goal),
                    final_measured=feedback[self.side]["positions_rad"],
                    completion=result["diagnostics"],
                )
                self.worker.submit_state(
                    dict(operation="validate_carry", now=now, feedback=feedback, goal=self.goal, limits=self.limits)
                )
                self.checking = True
            else:
                self.anchor, self.goal, self.segment_started = list(command), result["command"], now
        if not self.complete and now >= self.next_solve and self.worker.pending is None:
            _, tactile = self.feed.sample()
            self.worker.submit_state(
                dict(
                    schema_version=1,
                    now=now,
                    feedback=feedback[self.side],
                    q_cmd=list(command),
                    tactile=tactile,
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
            self.complete
            and self.carry_checked
            and max(abs(a - b) for a, b in zip(guard.q, self.goal)) < 1e-8
            and all(v == 0 for v in guard.velocity)
        )

    def adapt(self, stage: dict, previous: list, limits: dict) -> dict:
        # Timing and collision sampling run in the worker, never on the 100 Hz
        # publisher clock. Use the final bounded command as the exact boundary.
        result = deepcopy(self.runtime_stages[stage["phase"]])
        result["arms"][self.side]["start_positions_rad"] = list(previous)
        if "rounded_path" in result:
            result["rounded_path"][0]["controls"][self.side][0] = list(previous)
        return result

    def close(self) -> None:
        if self.worker is not None:
            if self.info["status"] == "active":
                self.info["status"] = "stopped"
            self.worker.close()
