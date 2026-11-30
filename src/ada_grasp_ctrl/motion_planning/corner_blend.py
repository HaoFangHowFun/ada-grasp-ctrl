"""Budgeted, strictly checked local rounding of already accepted arm paths."""

import time
from typing import Callable

import numpy as np

from ada_grasp_ctrl.robot_environment.model import side_slice
from ada_grasp_ctrl.ros_execution.rounded_path import geometry, point_at
from .placement_collision import EdgePolicy


def merge_collinear(path: list) -> list[np.ndarray]:
    """Remove redundant forward points only; retain genuine corners and reversals."""
    result = []
    for row in path:
        q = np.array(row, dtype=float)
        if result and np.array_equal(q, result[-1]):
            continue
        while len(result) >= 2:
            a, b = result[-2:]
            direction = q - a
            length2 = float(direction @ direction)
            if length2 == 0:
                break
            fraction = float((b - a) @ direction / length2)
            if not 0 < fraction < 1 or np.max(np.abs(b - (a + fraction * direction))) > 1e-12:
                break
            result.pop()
        result.append(q)
    return result if len(result) > 1 else [result[0], result[0].copy()]


def smooth_checked_path(
    scene: object, path: list, options: dict, canceled: Callable[[], bool], *, budget_s: float = 0.2
) -> tuple[list, float | None, dict]:
    """Merge straight edges and check only changed curves within one cooperative budget.

    Unchanged line portions inherit the original path checks. Retreat curves must
    be fully contact-free; the original initial separation connector is retained.
    Timeout/rejection keeps the accepted polyline. Cancellation always propagates.
    """
    began = time.monotonic()
    before = scene.queries
    points = merge_collinear(path)
    record = dict(original_segments=len(path) - 1, merged_segments=len(points) - 1, budget_s=budget_s)
    radius = None
    if canceled():
        raise InterruptedError("Corner blending canceled")
    record["status"] = "straight" if len(points) == 2 else "rejected"
    if len(points) > 2:
        policy = EdgePolicy(
            scene,
            points[0][scene.arm],
            points[-1][scene.arm],
            resolution=options["resolution"],
            deadline=began + budget_s,
            canceled=canceled,
        )
        named = [{s: p[side_slice(s)].tolist() for s in scene.sides} for p in points]
        try:
            for candidate in (0.05, 0.025, 0.0125):
                policy.guard()
                primitives = geometry(named, candidate)
                accepted = True
                for primitive in primitives:
                    controls = primitive["controls"]
                    if len(controls[scene.sides[0]]) == 2:
                        continue
                    full = []
                    for i in range(3):
                        q = points[0].copy()
                        for side in scene.sides:
                            q[side_slice(side)] = controls[side][i]
                        full.append(q[scene.arm])
                    # The Bezier derivative lies in the hull of its control differences.
                    count = max(2, int(np.ceil(2 * np.max(np.abs(np.diff(full, axis=0))) / policy.resolution)))
                    samples = [np.array(point_at([q.tolist() for q in full], i / count)) for i in range(count + 1)]
                    if not policy.check_samples(samples):
                        accepted = False
                        record["reason"] = policy.last_failure
                        break
                policy.guard()
                if accepted:
                    radius = candidate
                    record.update(status="rounded", radius_rad=radius)
                    record.pop("reason", None)
                    break
        except TimeoutError:
            record.update(status="timeout", reason="Corner validation budget exhausted")
        except ValueError as error:
            record.update(status="rejected", reason=str(error))
    record["wall_s"] = time.monotonic() - began
    record["collision_queries"] = scene.queries - before
    return points, radius, record
