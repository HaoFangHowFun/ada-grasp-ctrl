"""Isolated experiment settings and nominal progress in mm and seconds."""

from copy import deepcopy

STEP = dict(I=2, L=4, M=2, N=4)


def progress(g: str, t: float) -> float:
    t = max(0.0, t)
    return min(100.0, 20 * t - (10 * min(2.0, t) if g in "MN" else 0.0))


def elapsed(g: str, z: float) -> float:
    return z / 20 + (min(20.0, z) / 20 if g in "MN" else 0.0)


def speed(g: str, t: float) -> int:
    return 0 if t < 0 or t >= elapsed(g, 100) else 10 if g in "MN" and t < 2 else 20


def schedule(plan: dict, g: str) -> dict:
    """Keep the original spatial samples and change only the runtime segment clock."""
    plan = deepcopy(plan)
    lift, hold = plan["schedule"]["stages"][-2:]
    assert lift["phase"] == "lift" and hold["phase"] == "hold" and hold["duration_s"] == 2
    assert lift["segment_durations_s"] == [0.1] * 50 and len(lift["waypoints_rad"]) == 50
    if g in "MN":
        lift["segment_durations_s"][:10] = [0.2] * 10
        lift["duration_s"] = lift["required_durations_s"]["right"] = 6.0
        lift["settled_time"] = lift["stage_end_time"] = hold["stage_start_time"] = lift["stage_start_time"] + 6.0
        hold["settled_time"] = hold["stage_end_time"] = hold["stage_start_time"] + 2.0
    return plan
