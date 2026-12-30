"""Simulation-only time scaling and forward validation of fixed Palm187 goals."""

import time
import numpy as np
import mujoco as mj
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation
from ada_grasp_ctrl.motion_planning.rrt_connect import plan as connect
from ada_grasp_ctrl.pipeline.bimanual_placement import interpolate_pose

DT = 0.004
V = np.deg2rad([120, 120, 144, 180, 180, 180])
ACC = np.array([16.3624, 16.3624, 19.6349, 24.5436, 24.5436, 24.5436])
JERK = np.array([68.1087, 68.1087, 81.7304, 102.1631, 102.1631, 102.1631])
ARM = slice(28, 34)
EPS = 1e-9
DIGITS = ("thumb", "index", "middle", "ring", "pinky")
CHANNELS = (*DIGITS, "palm", "table", "arm", "cross", "left_external", "left_self", "right_self", "support")


class Rejected(ValueError):
    """An infeasible path with a repeatable diagnostic."""


class Contacts:
    """Map compiled geometry pairs to the contact categories of this task."""

    def __init__(self, sim):
        m = sim.model
        labels = []
        for b in m.geom_bodyid:
            label = sim.body_labels[b]
            if label in ("left", "right"):
                if b in sim.hand_body_ids:
                    digit = m.body(b).name.split("_")[1]
                    part = digit if digit in DIGITS else "palm"
                else:
                    part = "arm"
            else:
                part = label
            labels.append((label, part))
        self.labels = labels
        self.mask = np.asarray([s in ("left", "right") for s, _ in labels])
        self.model = m
        self.cache = {}

    def group(self, a, b):
        (u, p), (v, q) = self.labels[a], self.labels[b]
        if u not in ("left", "right"):
            u, p, v, q = v, q, u, p
        if u not in ("left", "right"):
            if {u, v} == {"table", "object"}:
                return 12
            raise Rejected(f"Unknown pair: {a} {b}")
        if v in ("left", "right") and v != u:
            return 8
        if "arm" in (p, q):
            return 7
        if u == v:
            return 10 if u == "left" else 11
        if u == "left":
            return 9
        if v == "table":
            return 6
        if v != "object":
            raise Rejected(f"Unknown environment: {a} {b}")
        return DIGITS.index(p) if p in DIGITS else 5

    def observe(self, d):
        z = np.zeros(len(CHANNELS))
        if not d.ncon:
            return z
        pairs = d.contact.geom
        dist = d.contact.dist
        robot = self.mask[pairs[:, 0]] | self.mask[pairs[:, 1]]
        z[-1] = max(0.0, -np.min(dist[~robot], initial=0))
        for i in np.flatnonzero(robot):
            k = tuple(pairs[i])
            if k not in self.cache:
                self.cache[k] = self.group(*k)
            ix = self.cache[k]
            z[ix] = max(z[ix], -dist[i])
        return z


def violation(z, slow):
    caps = np.zeros(len(CHANNELS))
    if slow:
        caps[:5] = 0.002
    caps[10:12] = np.inf  # Same-hand contacts are retained separately under simulation policy.
    caps[12] = 0.002
    over = np.flatnonzero(z > caps + EPS)
    if len(over):
        i = over[0]
        return f"{CHANNELS[i]} {1000 * z[i]:.9f} mm > {1000 * caps[i]:.3f} mm"
    return ""


class Geometry:
    def __init__(self, scene):
        self.scene = scene
        self.m = scene.sim.model
        self.d = mj.MjData(self.m)
        mj.mj_copyData(self.d, self.m, scene.sim.data)
        self.d.qvel[:] = 0
        self.policy = Contacts(scene.sim)
        self.wrist = self.m.body("right_hand_flange").id
        self.goal = scene.goal
        self.start = scene.start.copy()
        self.start[:28] = self.goal[:28]
        self.target = scene.robot.fk(self.goal, "right")
        vec = self.target[:3, 3] - scene.pose[:3]
        self.direction = vec / np.linalg.norm(vec)
        self.calls = 0

    def sample(self, q):
        self.calls += 1
        self.d.qpos[:56] = q
        if getattr(self, "collision_only", False):
            mj.mj_kinematics(self.m, self.d)
            mj.mj_comPos(self.m, self.d)
            mj.mj_collision(self.m, self.d)
            if self.d.warning.number.any():
                raise Rejected("collision warning")
        else:
            mj.mj_forward(self.m, self.d)
        return self.policy.observe(self.d), self.d.xpos[self.wrist].copy()

    def cartesian(self, goal):
        robot = self.scene.robot
        a = robot.fk(self.start, "right")
        b = robot.fk(goal, "right")
        count = int(
            np.ceil(
                max(
                    np.linalg.norm(a[:3, 3] - b[:3, 3]) / 0.005,
                    Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude() / 0.03,
                )
            )
        )
        q = self.start.copy()
        path = [q[ARM]]
        for k in range(1, count + 1):
            n, diag = robot.solve_arm_ik(q, "right", interpolate_pose(a, b, k / count), max_nfev=60)
            if not diag["accepted"] or max(abs(n[ARM] - q[ARM])) > 0.5:
                raise Rejected(f"Cartesian IK {k}/{count}")
            q = n
            path.append(q[ARM])
        if max(abs(q[ARM] - goal[ARM])) > 1e-5:
            raise Rejected("Cartesian endpoint differs from reverse branch")
        path[-1] = goal[ARM]
        return np.array(path)


def motion_peaks(q):
    x = np.pad(q[:, ARM], ((3, 3), (0, 0)), mode="edge")
    out = []
    for _ in range(3):
        x = np.diff(x, axis=0) / DT
        out.append(np.max(abs(x), axis=0))
    return np.array(out)


def smooth(u):
    return u**3 * (10 + u * (-15 + 6 * u))


def timed(points, minimum=0.0, uniform=False):
    """Scale a continuous spline with a quintic rest-to-rest path clock."""
    x = np.asarray(points)
    lengths = np.linalg.norm(np.diff(x[:, ARM], axis=0), axis=1)
    if np.any(lengths < 1e-12):
        raise Rejected("Repeated waypoint")
    arc = np.linspace(0, 1, len(x)) if uniform else np.r_[0, np.cumsum(lengths)] / sum(lengths)
    spline = CubicSpline(arc, x, axis=0)
    t = max(minimum, 0.2, 1.875 * max(abs(x[0, ARM] - x[-1, ARM]) / V))
    for _ in range(10):
        steps = int(np.ceil(t / 0.02)) * 5
        progress = smooth(np.linspace(0, 1, steps + 1))
        y = spline(progress)
        y[:, 34:] = x[0, 34:] + progress[:, None] * (x[-1, 34:] - x[0, 34:])
        y[:, :28] = x[0, :28]
        y[0], y[-1] = x[0], x[-1]
        peaks = motion_peaks(y)
        factor = np.max((peaks / np.array([V, ACC, JERK])) ** (1 / np.arange(1, 4)[:, None]))
        if factor <= 1:
            return y
        t = steps * DT * factor * 1.005
    raise Rejected("timing failed")


def make_reference(g, arm, tail):
    x = np.tile(g.start, (len(arm), 1))
    x[:, ARM] = arm
    x[-1] = tail[0]
    fast = timed(x, minimum=0.5)
    outer = timed(tail[:-30], minimum=0.22, uniform=True) if len(tail) > 31 else tail[:1]
    slow = timed(tail[-31:], minimum=0.58, uniform=True)
    y = np.vstack((fast, outer[1:], slow[1:]))
    return y, len(y) - len(slow), len(fast) - 1


def check(g, q, bound, outer, save_samples=False):
    if q.ndim != 2 or q.shape[1] != 56 or len(q) % 5 != 1 or outer % 5 or bound % 5:
        raise Rejected("invalid command grid")
    if not (0 < outer <= bound < len(q) - 1 and np.isfinite(q).all()):
        raise Rejected("invalid trajectory")
    if not np.array_equal(q[-1], g.goal) or not np.allclose(q[0], g.scene.start, atol=1e-10, rtol=0):
        raise Rejected("endpoint")
    if np.any(q[:, :28] != g.goal[:28]) or np.any(q[bound:, 34:] != g.goal[34:]):
        raise Rejected("passive side or preshape")
    limits = g.scene.robot.limits
    if np.any(q < limits[:, 0] - EPS) or np.any(q > limits[:, 1] + EPS):
        raise Rejected("joint limits")
    peaks = motion_peaks(q)
    if np.any(peaks > np.array([V, ACC, JERK]) + EPS):
        raise Rejected("motion limits")
    z = np.empty((len(q), len(CHANNELS)))
    wrist = np.empty((len(q), 3))
    for i, pt in enumerate(q):
        if i:
            count = int(np.ceil(np.max(abs(pt - q[i - 1])) / 0.01))
            for k in range(1, count):
                deps, _ = g.sample(q[i - 1] + (pt - q[i - 1]) * k / count)
                reason = violation(deps, i > bound)
                if reason:
                    raise Rejected(f"substep {i}/{bound}: {reason}")
        z[i], wrist[i] = g.sample(pt)
        # The continuous incoming zero-penetration segment includes its limiting pose.
        reason = violation(z[i], i > bound)
        if reason:
            raise Rejected(f"frame {i}/{bound}: {reason}")
        if i >= outer and np.linalg.norm(g.d.xmat[g.wrist].reshape(3, 3) - g.target[:3, :3]) > 1e-4:
            raise Rejected("connector orientation")
    speed = np.r_[0, np.linalg.norm(np.diff(wrist, axis=0), axis=1) / DT]
    distance = np.linalg.norm(wrist - wrist[-1], axis=1)
    line = np.linalg.norm(wrist[outer:] - wrist[-1] - distance[outer:, None] * g.direction, axis=1)
    if min(abs(distance[outer] - d) for d in (0.03, 0.04, 0.05)) > 1e-6:
        raise Rejected("connector offset")
    if max(line) > 1e-5 or abs(distance[bound] - 0.03) > 1e-6 or np.max(np.diff(distance[outer:])) > 1e-8:
        raise Rejected("connector shape")
    if np.min(distance[:bound]) < 0.03 - 1e-7:
        raise Rejected(f"early entry {min(distance[:bound]) * 1000:.4f} mm")
    if max(speed[bound:]) > 0.1 + EPS:
        raise Rejected("connector speed")
    vec = wrist[-1] - wrist[0]
    dev = wrist - wrist[0] - np.clip((wrist - wrist[0]) @ vec / (vec @ vec), 0, 1)[:, None] * vec
    length = sum(speed) * DT
    info = dict(
        frames=len(q),
        duration_s=(len(q) - 1) * DT,
        connector_s=(len(q) - 1 - bound) * DT,
        length_m=length,
        ratio=length / np.linalg.norm(vec),
        deviation_mm=max(np.linalg.norm(dev, axis=1)) * 1e3,
        joint_travel_rad=np.sum(abs(np.diff(q[:, ARM], axis=0)), axis=0).tolist(),
        connector_peak_mm_s=max(speed[bound:]) * 1e3,
        arm_peak_dps=np.degrees(peaks[0]).tolist(),
        acc_peak=peaks[1].tolist(),
        jerk_peak=peaks[2].tolist(),
        fast_max_mm=z[:bound, :10].max() * 1e3,
        depth_mm=(z.max(axis=0) * 1e3).tolist(),
        line_error_mm=max(line) * 1e3,
    )
    return info, (dict(depth=z, wrist=wrist, speed=speed) if save_samples else {})


def rrt_candidate(g, tail, seed, *, a1=False):
    """Search the right arm only. Recompute hand progress after both trees join."""
    a, b = g.start[ARM], tail[0, ARM]
    q = g.start.copy()

    def valid(left, right):
        for u in np.linspace(0, 1, max(1, int(np.ceil(max(abs(right - left)) / 0.028))) + 1):
            arm = left + u * (right - left)
            d1, d2 = np.linalg.norm(arm - a), np.linalg.norm(arm - b)
            progress = d1 / (d1 + d2)
            q[ARM] = arm
            q[34:] = g.start[34:] + progress * (g.goal[34:] - g.start[34:])
            depth, pos = g.sample(q)
            if violation(depth, False) or (not a1 and np.linalg.norm(pos - g.target[:3, 3]) < 0.03 - 1e-7):
                return False
        return True

    result = connect(
        a,
        b,
        g.scene.robot.limits[ARM],
        valid,
        extension=0.22,
        max_iterations=1200,
        timeout_s=12,
        seed=seed,
        shortcut_s=0.0,
    )
    if result.status != "success":
        raise Rejected(result.status)
    raw = np.array(result.path)
    path = list(raw)
    i = 0
    began = time.perf_counter()
    while i + 2 < len(path):
        for j in range(len(path) - 1, i + 1, -1):
            if valid(path[i], path[j]):
                del path[i + 1 : j]
                break
        i += 1

    def length(x):
        return np.linalg.norm(np.diff(x, axis=0), axis=1).sum()

    def duration(arm):
        x = np.tile(g.start, (len(arm), 1))
        x[:, ARM] = arm
        x[-1] = tail[0]
        return (len(timed(x, minimum=0.5)) - 1) * DT

    record = dict(
        search_s=result.search_s,
        iterations=result.iterations,
        seed=seed,
        shortcut_s=time.perf_counter() - began,
        before_rad=length(raw),
        after_rad=length(path),
        before_s=duration(raw),
        after_s=duration(path),
    )
    return np.array(path), record


def diagnostic(g, mm):
    """Return a playable, explicitly unapproved witness if the mandatory segment fails."""
    q = g.goal.copy()
    path = [q]
    failure = ""
    for i in range(1, mm + 1):
        t = g.target.copy()
        t[:3, 3] += i * 0.001 * g.direction
        n, diag = g.scene.robot.solve_arm_ik(q, "right", t)
        if not diag["accepted"] or np.max(abs(n[ARM] - q[ARM])) > 0.5:
            failure = (
                f"reverse IK at {i} mm: residual {1000 * diag['position_m']:.6f} mm, {diag['orientation_rad']:.8f} rad"
            )
            break
        path.append(n)
        q = n
    tail = np.array(path[::-1])
    last = tail[-31:]
    slow = timed(last, minimum=0.58, uniform=True) if len(last) > 1 else last
    first = timed(tail[:-30], minimum=0.22, uniform=True) if len(tail) > 31 else tail[:1]
    ref = np.vstack((first[:-1], slow))
    z, w = map(np.array, zip(*(g.sample(pt) for pt in ref)))
    i, j = np.unravel_index(z[:, :10].argmax(), z[:, :10].shape)
    speed = np.r_[0, np.linalg.norm(np.diff(w, axis=0), axis=1) / DT]
    bound = len(first) - 1
    reason = violation(z[bound:].max(axis=0), True) or violation(z[: bound + 1].max(axis=0), False)
    if not failure and reason:
        failure = "connector " + reason
    info = dict(
        peak_mm=z[i, j] * 1e3,
        part=CHANNELS[j] if z[i, j] > 0 else "",
        peak_at_mm=np.linalg.norm(w[i] - w[-1]) * 1e3,
        outer_depth_mm=z[0, :10].max() * 1e3,
        endpoint_mm=z[-1, :10].max() * 1e3,
        boundary_mm=np.linalg.norm(w[bound] - w[-1]) * 1e3,
        ik_steps=len(tail) - 1,
    )
    return tail, dict(q=ref, depth=z, wrist=w, speed=speed, bound=bound, outer=0), info, failure


def search(g, seed):
    began = time.perf_counter()
    attempts = []
    best = None
    initial = False
    for mm in (30, 40, 50):
        before = time.perf_counter()
        tail, witness, details, failure = diagnostic(g, mm)
        attempts.append(dict(mm=mm, method="reverse", wall_s=time.perf_counter() - before, error=failure, **details))
        if mm == 30:
            saved = witness, details, failure
        if failure:
            continue
        for method in ["Cartesian", "direct", "RRT-Connect", "RRT-Connect", "RRT-Connect", "RRT-Connect"]:
            record = dict(method=method, mm=mm)
            attempts.append(record)
            t = time.perf_counter()
            try:
                if method == "Cartesian":
                    arm = g.cartesian(tail[0])
                elif method == "direct":
                    arm = np.array([g.start[ARM], tail[0, ARM]])
                else:
                    if best and best[0]["ratio"] <= 1.5:
                        attempts.pop()
                        break
                    seed += 1
                    arm, stats = rrt_candidate(g, tail, seed)
                    record.update(stats)
                y, b, o = make_reference(g, arm, tail)
                info, samples = check(g, y, b, o, True)
                info.update(method=method, offset_mm=mm)
                record.update(duration_s=info["duration_s"], ratio=info["ratio"])
                if mm == 30 and method in ("direct", "Cartesian"):
                    initial = True
                if not best or info["duration_s"] < best[0]["duration_s"]:
                    best = info, dict(q=y, bound=b, outer=o, **samples)
            except Rejected as e:
                record.update(error=str(e))
            finally:
                record.update(wall_s=time.perf_counter() - t)
        if best:
            break
    if best:
        row, data = best
        row.update(status="pass", error="")
    else:
        data, row, error = saved
        row.update(status="fail", method="connector diagnostic", offset_mm=30, error=error or "no verified approach")
    row.update(initial_direct=int(initial), wall_s=time.perf_counter() - began, queries=g.calls, attempts=attempts)
    return row, data
