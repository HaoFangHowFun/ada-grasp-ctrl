"""Reference and force clocks for simulated adaptive closing."""

from dataclasses import dataclass
import math

from ada_grasp_ctrl.dual_mpc.controller import CONTROL_DT

DEFAULT_SPEED = 3.0
WAIT_SECONDS = 4.4


def ticks(seconds: float) -> int:
    """Round up to complete MPC intervals, allowing for accumulated segment roundoff."""
    return max(1, math.ceil(seconds / CONTROL_DT - 1e-12))


@dataclass(frozen=True)
class ClosingPhase:
    """A reviewed phase compressed in time, with dwell only after the endpoint."""

    duration: float
    speed: float

    @property
    def nominal(self) -> float:
        return self.duration / self.speed

    @property
    def updates(self) -> int:
        return ticks(self.nominal)

    def increment(self, index: int, goal: float) -> float:
        """Integrate one phase-local interval. Waiting resumes the full slope."""
        span = self.duration / CONTROL_DT
        progress = self.speed
        if index == self.updates - 1:
            progress = span - index * self.speed
        return goal / span * progress

    def retime(self, stage: dict) -> dict:
        """Keep linear waypoints and relative segment lengths on the private simulation clock."""
        start = stage["stage_start_time"]
        result = dict(
            stage,
            duration_s=self.nominal,
            stage_end_time=start + self.nominal,
            settled_time=start + self.updates * CONTROL_DT,
        )
        if "segment_durations_s" in stage:
            result["segment_durations_s"] = [d / self.speed for d in stage["segment_durations_s"]]
        if "required_durations_s" in stage:
            result["required_durations_s"] = {k: d / self.speed for k, d in stage["required_durations_s"].items()}
        return result


@dataclass(frozen=True)
class ClosingClock:
    """Share a single time scale between the two samplers and the force controller."""

    grasp: ClosingPhase
    squeeze: ClosingPhase

    @classmethod
    def from_stages(cls, stages: list[dict], speed: float) -> "ClosingClock":
        """Use the independently planned durations, including multi-segment phases."""
        durations = {s["phase"]: s["duration_s"] for s in stages}
        return cls(ClosingPhase(durations["grasp"], speed), ClosingPhase(durations["squeeze"], speed))

    def increment(self, index: int, goal: float) -> float:
        """Change the progress origin at Squeeze without resetting force state."""
        if index < self.grasp.updates:
            return self.grasp.increment(index, goal)
        return self.squeeze.increment(index - self.grasp.updates, goal)

    def retime(self, stage: dict) -> dict:
        """Leave Pregrasp and every post-closing reference untouched."""
        if stage["phase"] == "grasp":
            return self.grasp.retime(stage)
        if stage["phase"] == "squeeze":
            return self.squeeze.retime(stage)
        return stage
