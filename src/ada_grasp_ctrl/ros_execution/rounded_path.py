"""Pure joint-space corner blends shared by planning, preview and execution."""

import math


def point_at(controls: list[list[float]], u: float) -> list[float]:
    """Evaluate a line or quadratic Bezier with exact endpoints."""
    if u <= 0:
        return controls[0].copy()
    if u >= 1:
        return controls[-1].copy()
    if len(controls) == 2:
        return [a + u * (b - a) for a, b in zip(*controls)]
    return [a if a == b == c else (1 - u) ** 2 * a + 2 * u * (1 - u) * b + u**2 * c for a, b, c in zip(*controls)]


def geometry(points: list[dict], radius: float) -> list[dict]:
    """Build tangent-continuous blends, keeping all coordinates inside the control hull.

    Args:
        points: Canonically ordered per-side 28-joint waypoints including the start.
        radius: Maximum joint-space trim distance, at most 0.05 rad.
    Returns:
        Lines and quadratic blends with a common differentiable path parameter.
    Raises:
        ValueError: For degenerate paths, reversals or invalid radii.
    """
    if isinstance(radius, bool) or not math.isfinite(radius) or not 0 < radius <= 0.05:
        raise ValueError("Invalid corner radius")
    sides = list(points[0])
    vectors = [[v for s in sides for v in p[s]] for p in points]
    lengths = [math.dist(a, b) for a, b in zip(vectors, vectors[1:])]
    if len(lengths) < 2 or min(lengths) <= 1e-12:
        raise ValueError("Rounding requires nonzero segments and a corner")
    result = []

    def add(controls: list[dict], span: float) -> None:
        result.append(dict(span=span, controls={s: [p[s] for p in controls] for s in sides}))

    previous = points[0]
    previous_trim = 0.0
    for i in range(1, len(points) - 1):
        incoming = [(b - a) / lengths[i - 1] for a, b in zip(vectors[i - 1], vectors[i])]
        outgoing = [(b - a) / lengths[i] for a, b in zip(vectors[i], vectors[i + 1])]
        if sum(a * b for a, b in zip(incoming, outgoing)) <= -0.99:
            raise ValueError("Reversal requires a stop")
        trim = min(radius, lengths[i - 1] / 4, lengths[i] / 4)
        entry = {s: point_at([points[i - 1][s], points[i][s]], 1 - trim / lengths[i - 1]) for s in sides}
        leave = {s: point_at([points[i][s], points[i + 1][s]], trim / lengths[i]) for s in sides}
        add([previous, entry], lengths[i - 1] - previous_trim - trim)
        # Derivatives at both ends equal the adjacent unit line tangents.
        add([entry, points[i], leave], 2 * trim)
        previous, previous_trim = leave, trim
    add([previous, points[-1]], lengths[-1] - previous_trim)
    return result


def sample_path(primitives: list[dict], side: str, progress: float) -> list[float]:
    """Evaluate common path progress without stopping at primitive boundaries."""
    if progress >= 1.0:
        return primitives[-1]["controls"][side][-1].copy()
    cursor = max(0.0, progress) * sum(p["span"] for p in primitives)
    for primitive in primitives:
        if cursor <= primitive["span"]:
            return point_at(primitive["controls"][side], cursor / primitive["span"])
        cursor -= primitive["span"]
    return primitives[-1]["controls"][side][-1].copy()


def required_duration(primitives: list[dict], side: str, caps: tuple, dt: float) -> float:
    """Conservatively bound continuous velocity, acceleration and per-tick displacement.

    The quintic clock is global. Local progress intervals bound its derivatives,
    avoiding a full-path worst-case curvature bound at a distant endpoint corner.
    """
    total = sum(p["span"] for p in primitives)

    def inverse(progress: float) -> float:
        lo, hi = 0.0, 1.0
        for _ in range(50):
            mid = (lo + hi) / 2
            value = mid**3 * (10 + mid * (-15 + 6 * mid))
            if value < progress:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    required, cursor = dt, 0.0
    for primitive in primitives:
        span = primitive["span"]
        lo, hi = inverse(cursor / total), inverse((cursor + span) / total)
        mid = min(hi, max(lo, 0.5))
        clock_v = 30 * mid**2 * (1 - mid) ** 2
        extrema = [lo, hi, *[t for t in ((3 - math.sqrt(3)) / 6, (3 + math.sqrt(3)) / 6) if lo <= t <= hi]]
        clock_a = max(abs(60 * t * (1 - t) * (1 - 2 * t)) for t in extrema)
        controls = primitive["controls"][side]
        degree = len(controls) - 1
        for i, (speed, accel, step) in enumerate(zip(*caps)):
            d1 = degree * max(abs(b[i] - a[i]) for a, b in zip(controls, controls[1:])) * total / span
            d2 = (
                0
                if degree == 1
                else 2 * abs(controls[2][i] - 2 * controls[1][i] + controls[0][i]) * (total / span) ** 2
            )
            required = max(
                required,
                d1 * clock_v / speed,
                math.sqrt((d2 * clock_v**2 + d1 * clock_a) / accel),
                d1 * clock_v * dt / step,
            )
        cursor += span
    return required
