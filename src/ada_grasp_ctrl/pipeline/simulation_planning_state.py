"""Numerical accommodation only for copies of MuJoCo planning boundary feedback."""

import numpy as np

from ada_grasp_ctrl.robot_environment.model import JOINT_NAMES

MEASURED_BOUNDARY_TOLERANCE_RAD = 1e-6


def planning_state(robot: object, measured: object, *, phase: str, caller: str, records: list) -> np.ndarray:
    """Project tiny measured excursions on a copy, then use the exact model validator.

    Raw physics/diagnostic data and commanded states are never changed. Larger
    excursions and malformed states retain the model's existing rejection.
    """
    if tuple(robot.joint_names) != JOINT_NAMES:
        raise ValueError("MuJoCo planning feedback must use canonical joint order")
    q = robot.configuration(measured, check_limits=False)
    for index, (lower, upper) in enumerate(robot.limits):
        raw = float(q[index])
        bound = lower if raw < lower else upper if raw > upper else None
        if bound is None:
            continue
        violation = raw - bound
        adjusted = bool(abs(violation) <= MEASURED_BOUNDARY_TOLERANCE_RAD)
        records.append(
            dict(
                joint=robot.joint_names[index],
                index=index,
                raw_rad=raw,
                bound_rad=float(bound),
                signed_violation_rad=float(violation),
                phase=phase,
                caller=caller,
                projected=adjusted,
            )
        )
        if adjusted:
            q[index] = bound
    return robot.configuration(q)
