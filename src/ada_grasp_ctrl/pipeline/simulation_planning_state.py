"""Approved measured-joint allowance for copies of MuJoCo planning boundary feedback."""

import numpy as np

from ada_grasp_ctrl.robot_environment.model import JOINT_NAMES

# Match the operator-approved simulation allowance on both sides of each limit.
MEASURED_BOUNDARY_TOLERANCE_RAD = np.deg2rad(5.0)
MEASURED_LOWER_BOUNDARY_TOLERANCE_RAD = MEASURED_BOUNDARY_TOLERANCE_RAD


def planning_state(robot: object, measured: object, *, phase: str, caller: str, records: list) -> np.ndarray:
    """Project measured excursions up to five degrees on a copy, then validate exactly.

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
        tolerance = MEASURED_LOWER_BOUNDARY_TOLERANCE_RAD if raw < lower else MEASURED_BOUNDARY_TOLERANCE_RAD
        adjusted = bool(abs(violation) <= tolerance)
        records.append(
            dict(
                joint=robot.joint_names[index],
                index=index,
                raw_rad=raw,
                bound_rad=float(bound),
                signed_violation_rad=float(violation),
                tolerance_rad=tolerance,
                phase=phase,
                caller=caller,
                projected=adjusted,
            )
        )
        if adjusted:
            q[index] = bound
    return robot.configuration(q)
