"""A1 local reverse search and C2 trajectory certification for simulation."""

import time
import numpy as np
import mujoco as mj
from scipy.interpolate import BPoly, PPoly
from .palm_approach import ARM, V, ACC, JERK, EPS, DT, Rejected, violation, smooth, motion_peaks, rrt_candidate

OPTIONS = dict(
    lengths_mm=[16, 26, 10, 38, 6, 48],
    random_directions=160,
    local_candidates=23,
    rrt_attempts=22,
    success_budget=3,
    via_fraction=0.48,
    detour_ratio=1.5,
    connector_limit=0.1,
    validation_step_s=0.002,
)
LIMIT = np.array([V, ACC, JERK])


def polynomial(points, seconds):
    """Quintic Hermite spans. The incoming and outgoing tangent at the via point is shared."""
    slopes = np.diff(points, axis=0) / seconds[:, None]
    v = np.zeros_like(points)
    v[1:-1] = 0.16 * (slopes[:-1] + slopes[1:])
    v[-2] = OPTIONS["via_fraction"] * slopes[-1]
    # Avoid a long incoming span overshooting the short connector.
    v[-2] *= min(1.0, 2.0 * seconds[-1] / seconds[-2])
    acc = np.zeros_like(v)
    acc[1:-1] = 0.3 * (slopes[1:] - slopes[:-1]) / (seconds[1:] + seconds[:-1])[:, None]
    acc[-2] = 0.8 * v[-2] / max(seconds[-1], seconds[-2])
    return BPoly.from_derivatives(np.r_[0, np.cumsum(seconds)], np.stack([points, v, acc], axis=1))


def extrema(curve):
    """Inspect both ends and all real interior stationary points of each derivative."""
    p = PPoly.from_bernstein_basis(curve)
    result = []
    for k in range(1, 4):
        y = p.derivative(k)
        peak = np.zeros(6)
        for j, h in enumerate(np.diff(y.x)):
            for ax in range(6):
                c = y.c[:, j, ax]
                roots = np.roots(np.polyder(c))
                x = np.r_[0, h, roots.real[(abs(roots.imag) < 1e-8) & (roots.real > 0) & (roots.real < h)]]
                peak[ax] = max(peak[ax], max(abs(np.polyval(c, x))))
        result.append(peak)
    return np.array(result)


def fit(g, arm):
    points = np.vstack((arm, g.goal[ARM]))
    delta = abs(np.diff(points, axis=0))
    if np.any(delta.max(1) < 1e-10):
        raise Rejected("duplicate knot")
    seconds = np.maximum.reduce(
        [
            np.full(len(delta), 0.16),
            (1.875 * delta / V).max(1),
            np.sqrt(5.78 * delta / ACC).max(1),
            np.cbrt(60 * delta / JERK).max(1),
        ]
    )
    # Jacobian norm along the final straight joint segment bounds its useful rate.
    slope = points[-1] - points[-2]
    jac = np.empty((3, g.m.nv))
    for u in np.linspace(0, 1, 15):
        g.d.qpos[ARM] = points[-2] + u * slope
        mj.mj_kinematics(g.m, g.d)
        mj.mj_comPos(g.m, g.d)
        mj.mj_jacBody(g.m, g.d, jac, None, g.wrist)
        seconds[-1] = max(seconds[-1], 1.90 * np.linalg.norm(jac[:, ARM] @ slope) / OPTIONS["connector_limit"])
    for _ in range(6):
        ticks = np.ceil(seconds / 0.02 - 1e-10).astype(int) * 5
        seconds = ticks * DT
        curve = polynomial(points, seconds)
        factor = np.max((extrema(curve) / LIMIT) ** (1 / np.arange(1, 4)[:, None]))
        if factor <= 1:
            return dict(points=points, ticks=ticks, bound=int(sum(ticks[:-1])), outer=int(sum(ticks[:-1])), a1=True)
        seconds *= factor * 1.002
    raise Rejected("timing")


def clock(ref, t):
    """Map physical seconds to the original spline clock with a single C2 time law.

    Quantize the new via and end to the 50 Hz grid. The small quadratic correction
    keeps the entire joint path, including preshape, identical between knots.
    """
    ticks = ref["ticks"]
    via = sum(ticks[:-1]) * DT
    if "duration_ticks" not in ref:
        return t, np.ones_like(t), 0.0, via
    end = int(ref["duration_ticks"]) * DT
    b = int(ref["bound"]) * DT
    if not 0 < b < end or int(ref["duration_ticks"]) % 5 or int(ref["bound"]) % 5:
        raise Rejected("invalid retiming grid")
    scale = sum(ticks) * DT / end
    correction = (via - scale * b) / (b * (end - b))
    if not 0 < scale - abs(correction) * end or scale + abs(correction) * end > 1:
        raise Rejected("invalid slowdown")
    return scale * t + correction * t * (end - t), scale + correction * (end - 2 * t), -2 * correction, via


def generate(g, ref, sub):
    ticks = ref["ticks"]
    b = int(ref["bound"])
    c = polynomial(ref["points"], ticks * DT)
    t = np.arange(int(ref.get("duration_ticks", sum(ticks))) * sub + 1) * (DT / sub)
    u, _, _, via = clock(ref, t)
    start = ref["q"][0] if "q" in ref else g.start
    y = np.tile(start, (len(t), 1))
    y[:, ARM] = c(u)
    y[: b * sub, 34:] += smooth(u[: b * sub] / via)[:, None] * (g.goal[34:] - start[34:])
    y[b * sub :, 34:] = g.goal[34:]
    y[0] = start
    y[-1] = g.goal
    return y, c, t


def certify(g, ref):
    ticks = ref["ticks"]
    b = int(ref["bound"])
    if not (
        np.all(ticks > 0) and np.all(ticks % 5 == 0) and b > 0 and ("duration_ticks" in ref or sum(ticks[:-1]) == b)
    ):
        raise Rejected("invalid time grid")
    y, c, t = generate(g, ref, 2)
    q = y[::2]
    if "q" in ref:
        if not np.allclose(q, ref["q"], rtol=0, atol=1e-10):
            raise Rejected("stored reference mismatch")
        q = ref["q"]
        y[::2] = q
    if (
        not np.isfinite(y).all()
        or not np.array_equal(q[-1], g.goal)
        or not np.allclose(q[0], g.scene.start, atol=1e-10, rtol=0)
    ):
        raise Rejected("endpoint")
    if not np.array_equal(ref["points"][[0, -1]], np.stack([q[0, ARM], g.goal[ARM]])):
        raise Rejected("knot endpoint")
    if np.any(y[:, :28] != g.goal[:28]) or np.any(y[b * 2 :, 34:] != g.goal[34:]):
        raise Rejected("fixed side or preshape")
    lo, hi = g.scene.robot.limits.T
    if np.any(y < lo - EPS) or np.any(y > hi + EPS):
        raise Rejected("joint limits")
    u, rate, curvature, via = clock(ref, t)
    if abs(u[2 * b] - via) > EPS or abs(u[-1] - c.x[-1]) > EPS:
        raise Rejected("retiming endpoint")
    # Chain rule bounds over the entire spline, including one-sided knot values.
    v, a, j = extrema(c)
    r = max(rate)
    peaks = np.array([v * r, a * r**2 + v * abs(curvature), j * r**3 + 3 * a * r * abs(curvature)])
    if np.any(peaks > LIMIT + EPS) or np.any(motion_peaks(q) > LIMIT + EPS):
        raise Rejected("motion limits")
    # One-sided polynomial evaluations include both sides of every internal knot.
    pp = PPoly.from_bernstein_basis(c)
    gaps = []
    for k in range(3):
        part = pp.derivative(k)
        left = np.stack([np.polyval(part.c[:, j, :], h) for j, h in enumerate(np.diff(c.x)[:-1])])
        right = part.c[-1, 1:, :]
        gaps.append(float(np.max(abs(left - right))))
    if max(gaps) > 1e-8 or max(abs(c(c.x[-1], 1))) > EPS or max(abs(c(c.x[-1], 2))) > EPS:
        raise Rejected("discontinuous join or moving endpoint")
    speeds = np.linalg.norm(c(c.x[1:-1], 1), axis=1)
    if min(speeds) * min(rate) < 1e-8:
        raise Rejected("internal stop")
    z = np.empty((len(y), 13))
    w = np.empty((len(y), 3))
    speed = np.zeros(len(y))
    jac = np.empty((3, g.m.nv))
    dq = c(u, 1) * rate[:, None]
    ddq = c(u, 2) * rate[:, None] ** 2 + c(u, 1) * curvature
    for i, pt in enumerate(y):
        if i and np.max(abs(pt - y[i - 1])) > 0.01:
            n = int(np.ceil(np.max(abs(pt - y[i - 1])) / 0.01))
            for j in range(1, n):
                tt = t[i - 1] + j * (DT / 2) / n
                tt = clock(ref, tt)[0]
                mid = g.goal.copy()
                mid[ARM] = c(tt)
                mid[34:] = q[0, 34:] + smooth(min(1.0, tt / via)) * (g.goal[34:] - q[0, 34:])
                issue = violation(g.sample(mid)[0], i > 2 * b)
                if issue:
                    raise Rejected("substep " + issue)
        z[i], w[i] = g.sample(pt)
        issue = violation(z[i], i > 2 * b)
        if issue:
            raise Rejected(f"sample {i}/{2 * b} {issue}")
        mj.mj_jacBody(g.m, g.d, jac, None, g.wrist)
        speed[i] = np.linalg.norm(jac[:, ARM] @ dq[i])
    peak = max(speed[2 * b - 1 :].max(), np.linalg.norm(np.diff(w[2 * b - 1 :], axis=0), axis=1).max() / (DT / 2))
    if peak > OPTIONS["connector_limit"] + EPS:
        raise Rejected("wrist speed")
    length = np.linalg.norm(np.diff(w, axis=0), axis=1).sum()
    info = dict(
        frames=len(q),
        duration_s=t[-1],
        connector_s=(len(q) - 1 - b) * DT,
        via_s=b * DT,
        offset_mm=np.linalg.norm(w[b * 2] - w[-1]) * 1000,
        via_xyz_m=w[b * 2],
        via_dps=np.degrees(dq[b * 2]),
        via_ddq=ddq[b * 2],
        via_speed_mm_s=speed[b * 2] * 1000,
        join_errors=gaps,
        stop=False,
        end_speed_mm_s=speed[-1] * 1000,
        connector_peak_mm_s=peak * 1000,
        length_m=length,
        ratio=length / np.linalg.norm(w[-1] - w[0]),
        arm_peak_dps=np.degrees(peaks[0]),
        acc_peak=peaks[1],
        jerk_peak=peaks[2],
        depth_mm=z.max(0) * 1000,
        fast_max_mm=z[: 2 * b + 1, :10].max() * 1000,
        joint_travel_rad=np.sum(abs(np.diff(q[:, ARM], axis=0)), axis=0),
    )
    return info, dict(q=q, wrist=w[::2], speed=speed[::2], depth=z[::2], dq=dq[::2], ddq=ddq[::2])


def local(g, seed):
    """Sample reverse arm motions in task and joint space without refitting the goal."""
    rng = np.random.default_rng(seed)
    g.sample(g.goal)
    jac = np.empty((3, g.m.nv))
    rot = np.empty_like(jac)
    mj.mj_jacBody(g.m, g.d, jac, rot, g.wrist)
    j = jac[:, ARM]
    inv = np.linalg.pinv(np.vstack([j, rot[:, ARM] * 0.18]), rcond=0.015)[:, :3]
    dirs = [g.start[ARM] - g.goal[ARM], inv @ g.direction, inv @ np.array([0.0, 0.0, 1.0])]
    for k in range(OPTIONS["random_directions"]):
        dirs.append(inv @ rng.normal(size=3) if k % 2 else rng.normal(size=6))
    lo, hi = g.scene.robot.limits[ARM].T
    count = 0
    for cycle in range(len(OPTIONS["lengths_mm"])):
        for idx, step in enumerate(dirs):
            length = OPTIONS["lengths_mm"][(idx + cycle) % len(OPTIONS["lengths_mm"])]
            step = step * (length * 0.001 / max(np.linalg.norm(j @ step), 1e-6))
            if max(abs(step)) > 0.25:
                continue
            q = g.goal.copy()
            q[ARM] += step
            if np.any(q[ARM] < lo) or np.any(q[ARM] > hi):
                continue
            z, w = g.sample(q)
            if violation(z, False):
                continue
            size = np.linalg.norm(w - g.target[:3, 3])
            if not 0.002 < size < 0.065:
                continue
            n = max(8, int(np.ceil(max(abs(step)) / 0.003)), int(size / 0.001))
            if any(violation(g.sample(g.goal + (q - g.goal) * (i / n))[0], True) for i in range(1, n)):
                continue
            yield q
            count += 1
            if count >= OPTIONS["local_candidates"]:
                return


def search(g, seed):
    g.collision_only = True
    began = time.perf_counter()
    attempts = []
    best = None
    initial = False
    successes = 0
    count = 0
    for k, via in enumerate(local(g, seed)):
        for method in (["Cartesian"] if k < 2 else []) + ["direct", "RRT-Connect"]:
            record = dict(method=method, via=k, angles=via[ARM].tolist(), seed=seed + k + 1)
            st = time.perf_counter()
            try:
                if method == "Cartesian":
                    full = g.cartesian(via)
                    arm = full[np.unique(np.linspace(0, len(full) - 1, min(5, len(full)), dtype=int))]
                elif method == "direct":
                    arm = np.stack((g.start[ARM], via[ARM]))
                else:
                    if count >= OPTIONS["rrt_attempts"] or (best and best[0]["ratio"] < OPTIONS["detour_ratio"]):
                        continue
                    count += 1
                    arm, stats = rrt_candidate(g, via[None], seed + k + 1, a1=True)
                    record.update(stats)
                ref = fit(g, arm)
                record["duration_s"] = sum(ref["ticks"]) * DT
                if best and record["duration_s"] >= best[0]["duration_s"]:
                    record["skipped"] = "slower"
                    continue
                info, samples = certify(g, ref)
                record.update(ratio=info["ratio"], accepted=True)
                info.update(status="pass", method=method, error="")
                if method != "RRT-Connect":
                    initial = True
                successes += 1
                best = info, dict(**ref, **samples)
            except Rejected as exc:
                record.update(error=str(exc))
            finally:
                record.update(wall_s=time.perf_counter() - st)
                attempts.append(record)
        if best and (successes >= OPTIONS["success_budget"] or k >= 3):
            break
    if best:
        row, data = best
    else:
        z, w = g.sample(g.goal)
        row = dict(status="fail", method="diagnostic", error="no certified path", offset_mm=0.0)
        data = dict(q=g.goal[None], bound=0, outer=0, wrist=w[None], speed=np.zeros(1), depth=z[None])
    row.update(wall_s=time.perf_counter() - began, initial_direct=int(initial), attempts=attempts, queries=g.calls)
    return row, data
