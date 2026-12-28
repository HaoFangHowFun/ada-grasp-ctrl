"""Simulation-only, physics-clock extension of the reviewed mug descent."""

from dataclasses import dataclass
import numpy as np

from ada_grasp_ctrl.robot_environment.model import side_slice


@dataclass
class SlowDescent:
    """Advance a world-Z reference only on unloaded physics steps."""

    path: np.ndarray
    start: float
    dt: float
    steps: int = 0
    paused: bool = False
    interruptions: int = 0
    arm_steps: int = 0
    failure: str | None = None

    @classmethod
    def from_stage(cls, robot: object, stage: dict, side: str, command: np.ndarray, dt: float) -> "SlowDescent":
        """Start at the first occurrence of the endpoint, before Round 1's dwell."""
        q = command.copy()
        block = side_slice(side)
        end = stage["arms"][side]["positions_rad"]
        q[block] = end
        first = next(i for i, row in enumerate(stage["waypoints_rad"]) if row[side][:6] == end[:6])
        start = sum(stage["segment_durations_s"][: first + 1])
        origin = robot.fk(q, side)
        path = [q.copy()]
        for i in range(1, 31):
            pose = origin.copy()
            pose[2, 3] -= i * 0.0005
            q, report = robot.solve_arm_ik(q, side, pose)
            if not report["accepted"]:
                raise ValueError(f"Slow descent IK failed at {i / 2} mm: {report}")
            path.append(q.copy())
        return cls(np.array(path), start, dt)

    @property
    def travel(self) -> float:
        return min(3.0, self.steps * self.dt)

    def reference(self, ahead: float = 0.0) -> np.ndarray:
        """Interpolate 10 Hz IK knots from the active motion clock."""
        x = min(30.0, (self.travel + (0 if self.paused else ahead)) * 10)
        i = min(int(x), 29)
        return self.path[i] + (x - i) * (self.path[i + 1] - self.path[i])

    def sample(self, elapsed: float, loaded: bool, confirmed: bool) -> None:
        """Latch after integration. A threshold crossing stops the very next increment."""
        if elapsed < self.start - 1e-9:
            return
        if elapsed > self.start + 1e-9 and not self.paused:
            self.steps += 1
        if self.paused and not loaded:
            self.interruptions += 1
        self.paused = loaded
        if not confirmed:
            if self.travel >= 3.0 and not loaded:
                self.failure = "slow_descent_travel_exhausted"
            elif elapsed - self.start >= 4.0 - 1e-9:
                self.failure = "slow_descent_timeout"
