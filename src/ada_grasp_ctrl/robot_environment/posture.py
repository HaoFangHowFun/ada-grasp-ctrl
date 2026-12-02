"""Opt-in branch preference using actual world-frame CRX joint centers."""

import numpy as np

from .model import side_slice

POSTURE_WEIGHT = 4.0  # rad^2/m^2: a 0.25 m low elbow costs 0.25 rad^2.


def posture(robot: object, q: np.ndarray, side: str) -> dict:
    """Measure J2 shoulder, J3 elbow and J5 wrist joint origins in world coordinates.

    These are exported URDF joint frames, not visual mesh origins. A coincident
    shoulder/wrist uses the shoulder itself as the projection (no rejection).
    """
    shoulder, elbow, wrist = [robot.fk(q, side, side + "_J" + str(i))[:3, 3] for i in (2, 3, 5)]
    axis = wrist - shoulder
    length2 = float(axis @ axis)
    projection = shoulder if length2 <= np.finfo(float).eps else shoulder + axis * ((elbow - shoulder) @ axis / length2)
    height = float((elbow - projection)[2])
    return dict(elbow_height_m=height, penalty_m2=max(0.0, -height) ** 2, weight_rad2_per_m2=POSTURE_WEIGHT)


def branch_score(robot: object, q: np.ndarray, reference: np.ndarray, side: str) -> float:
    """Rank alternatives of one candidate only; never replace candidate effort."""
    arm = side_slice(side, True)
    return float(np.sum((q[arm] - reference[arm]) ** 2)) + POSTURE_WEIGHT * posture(robot, q, side)["penalty_m2"]


def order_branches(robot: object, branches: list[dict], current: np.ndarray) -> list[dict]:
    """Preserve candidate minimum-effort order, then prefer posture within each candidate."""
    groups = {}
    for branch in branches:
        groups.setdefault(branch["candidate_id"], []).append(branch)
    result = []
    for name in sorted(groups, key=lambda key: (min(b["effort"] for b in groups[key]), key)):
        rows = groups[name]
        for row in rows:
            q = np.asarray(row["stages"]["grasp"]["q56"])
            sides = row.get("required_arms", [row["selected_side"]])
            row["branch_score"] = sum(branch_score(robot, q, current, s) for s in sides)
            row["posture"] = (
                posture(robot, q, sides[0]) if len(sides) == 1 else {s: posture(robot, q, s) for s in sides}
            )
            row["candidate_minimum_effort"] = min(b["effort"] for b in rows)
        unique = []
        for row in sorted(rows, key=lambda b: (b["branch_score"], b["seed_index"])):
            # Repeated seeds often converge to the same complete endpoint branch.
            # Keep the first authoritative record and its own Place alternatives.
            if any(
                all(
                    np.allclose(row["stages"][p]["q56"], other["stages"][p]["q56"], atol=1e-5, rtol=0)
                    for p in row["stages"]
                )
                and same_placements(row, other)
                for other in unique
            ):
                continue
            unique.append(row)
        result.extend(unique)
    return result


def same_placements(first: dict, second: dict) -> bool:
    """Deduplicate only when all retained Place alternatives are represented."""
    a, b = first.get("placement", {}), second.get("placement", {})
    left = a.get("feasible_branches", [a])
    right = b.get("feasible_branches", [b])
    return len(left) == len(right) and all(
        any(np.allclose(x.get("q56", []), y.get("q56", []), atol=1e-5, rtol=0) for y in right) for x in left
    )
