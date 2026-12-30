"""Check optimized A1 clocks independently on spline spans and the command lattice."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
from scipy.interpolate import BSpline, CubicSpline, PPoly
from scipy.optimize import brentq
from ada_grasp_ctrl.motion_planning.palm_approach import DT, ARM, Geometry, violation, motion_peaks, EPS
from ada_grasp_ctrl.motion_planning.continuous_approach import LIMIT
from .cruise_geometry import PathData, ROOT, read, save, checked, augmented, METHODS
from .cruise_clock import derivatives
from .batch import archive


def inverse(r: BSpline, t: np.ndarray) -> np.ndarray:
    """Invert the monotone integrated clock with safeguarded Newton updates."""
    f = r.antiderivative()
    grid = r.t[2:-2]
    s = np.interp(t, f(grid), grid)
    for _ in range(9):
        s = np.clip(s - (f(s) - t) / r(s), 0, grid[-1])
    np.testing.assert_allclose(f(s), t, atol=1e-10, rtol=0)
    return s


def extrema(p: PathData, r: BSpline) -> tuple:
    """Find interior extrema of rational derivatives, keeping both sides of knots."""
    grid = r.t[2:-2]
    half = np.diff(grid) / 2
    mid = grid[:-1] + half
    u = np.polynomial.chebyshev.chebpts1(9)
    s = mid + u[:, None] * half
    z = s.ravel()
    speed = r(z)
    v, a, j = derivatives(p, z, speed, r(z, 1), r(z, 2))
    powers = np.repeat([1, 3, 5], 6)
    # Each numerator has degree <= 6 in a local coordinate on this span.
    y = np.column_stack([v, a, j]) * speed[:, None] ** powers
    coeff = np.polynomial.polynomial.polyfit(u, y.reshape(9, -1), 6).reshape(7, len(mid), 18)
    den = np.array([r(mid), r(mid, 1) * half, r(mid, 2) * half**2 / 2])
    num = np.zeros((8, len(mid), 18))
    for k in range(7):
        for power in range(3):
            if k + power:
                num[k + power - 1] += coeff[k] * den[power, :, None] * (k - power * powers)
    pos = []
    for i, part in enumerate(num.transpose(1, 2, 0)):
        for c in part:
            roots = np.roots(c[::-1])
            ok = roots.real[(abs(roots.imag) < 1e-6) & (abs(roots.real) < 1)]
            pos.extend(mid[i] + half[i] * ok)
    # Cartesian speed extrema on the independent 0.125 ms FK interpolant.
    samp = np.unique(np.r_[p.speed.x, grid, p.lo, p.hi, np.linspace(grid[:-1], grid[1:], 41).ravel()])

    def slope(x: float) -> float:
        return p.speed(x, 1) * r(x) - p.speed(x) * r(x, 1)

    val = slope(samp)
    roots = [brentq(slope, samp[i], samp[i + 1]) for i in np.flatnonzero(val[:-1] * val[1:] < 0)]
    s = np.unique(np.r_[grid, np.nextafter(grid[1:], -np.inf), pos, roots, samp])
    v, a, j = derivatives(p, s, r(s), r(s, 1), r(s, 2))
    peaks = np.array([abs(x).max(0) for x in (v, a, j)])
    w = p.speed(s) / r(s)
    return peaks, w[s >= p.via].max(), w[(s >= p.lo) & (s <= p.hi)], s, np.r_[roots, p.lo, p.hi, p.via]


def certify(args: tuple) -> str:
    row, method = args
    p = PathData(row)
    dest = ROOT / method / "plans" / p.name
    # Interpolate FK speed independently on each geometric span so jerk jumps
    # do not contaminate the adjacent speed samples. Keep frozen window boundaries.
    with np.load(p.path) as data:
        zs, vs = data["s"], data["speed"]
    # Resolve near-stationary geometries on a finer independent Jacobian mesh.
    geom = Geometry(augmented(row))
    zs = np.linspace(0, p.end, (len(zs) - 1) * 4 + 1)
    vs = np.empty_like(zs)
    jac = np.zeros((3, geom.m.nv))
    for i, (q, dq) in enumerate(zip(p.curve(zs), p.curve(zs, 1))):
        geom.d.qpos[ARM] = q
        mj.mj_kinematics(geom.m, geom.d)
        mj.mj_comPos(geom.m, geom.d)
        mj.mj_jacBody(geom.m, geom.d, jac, None, geom.wrist)
        vs[i] = 1000 * np.linalg.norm(jac[:, ARM] @ dq)
    breaks = np.rint(p.curve.x / 0.000125).astype(int)
    seg = [CubicSpline(zs[a : b + 1], vs[a : b + 1]) for a, b in zip(breaks[:-1], breaks[1:])]
    p.speed = PPoly(np.concatenate([f.c for f in seg], axis=1), zs)
    assert abs(p.speed.integrate(p.lo, p.hi) - p.window) < 1e-5
    meta = read(dest / "plan.json")
    with np.load(checked(dest / "clock.npz", meta["hash"])) as f:
        x = f["x"]
        assert np.isfinite(x).all() and min(x) > 0
        r = BSpline(np.r_[0, 0, f["grid"], p.end, p.end], x, 2)
    clock = r.antiderivative()
    assert set(p.curve.x) <= set(r.t)
    b, end = np.rint(clock([p.via, p.end]) / DT).astype(int)
    assert b % 5 == end % 5 == 0
    peaks, conn, band, s, stationary = extrema(p, r)
    vc = p.window / (clock(p.hi) - clock(p.lo))
    peak_error = abs(band / vc - 1).max()
    assert method != "cruise" or peak_error < 0.100000001, (p.name, peak_error)
    assert np.max(peaks / LIMIT) <= 1 + EPS and conn <= 100 + 1e-6, (p.name, peaks / LIMIT, conn)
    hand = (p.hand_ratio(s) / r(s)).max()
    assert hand <= 1 + EPS
    knots = np.unique(r.t)[1:-1]
    left = np.nextafter(knots, -np.inf)
    assert min(np.linalg.norm(p.curve(p.curve.x[1:-1], 1), axis=1) / r(p.curve.x[1:-1])) > 1e-8

    def state(z: np.ndarray) -> np.ndarray:
        v, a, _ = derivatives(p, z, r(z), r(z, 1), r(z, 2))
        return np.column_stack([p.configuration(z), v, a])

    gap = abs(state(left) - state(knots)).max()
    assert gap < 1e-8
    dense_t = np.arange(2 * end + 1) * DT / 2
    u = inverse(r, dense_t)
    u[[0, 2 * b, -1]] = [0, p.via, p.end]
    y = p.configuration(u)
    q = y[::2]
    assert np.all(np.diff(u) > 0) and np.all(y[2 * b :, 34:] == p.goal[34:])
    assert np.array_equal(q[0], p.start) and np.array_equal(q[-1], p.goal)
    assert np.all(y[:, :28] == p.goal[:28])
    dq, ddq, _ = derivatives(p, u[::2], r(u[::2]), r(u[::2], 1), r(u[::2], 2))
    np.testing.assert_allclose([dq[[0, -1]], ddq[[0, -1]]], 0, rtol=0, atol=1e-8)
    dq[[0, -1]] = ddq[[0, -1]] = 0
    discrete = motion_peaks(q)
    assert (discrete <= LIMIT + EPS).all()
    scene = augmented(row)
    g = Geometry(scene)
    g.collision_only = True
    limits = scene.robot.limits
    assert np.all(y >= limits[:, 0] - EPS) and np.all(y <= limits[:, 1] + EPS)
    assert abs(np.diff(y, axis=0)).max() <= 0.01
    w = np.empty((len(y), 3))
    z = np.empty((len(y), 13))
    jac = np.zeros((3, g.m.nv))
    fk_speed = []
    for i, pt in enumerate(y):
        z[i], w[i] = g.sample(pt)
        assert not violation(z[i], i > 2 * b), (p.name, i, violation(z[i], i > 2 * b))
        mj.mj_jacBody(g.m, g.d, jac, None, g.wrist)
        fk_speed.append(1000 * np.linalg.norm(jac[:, ARM] @ p.curve(u[i], 1)) / r(u[i]))
    error = max(abs(fk_speed - p.speed(u) / r(u)))
    for pt in stationary:
        g.d.qpos[ARM] = p.curve(pt)
        mj.mj_kinematics(g.m, g.d)
        mj.mj_comPos(g.m, g.d)
        mj.mj_jacBody(g.m, g.d, jac, None, g.wrist)
        error = max(error, abs(1000 * np.linalg.norm(jac[:, ARM] @ p.curve(pt, 1)) - p.speed(pt)) / r(pt))
    assert error < 1e-4, error
    assert max(fk_speed[2 * b :]) <= 100 + 1e-6
    step = np.linalg.norm(np.diff(w, axis=0), axis=1) * 2000 / DT
    assert step[2 * b :].max() <= 100 + 1e-6
    old_s = np.linspace(0, p.end, len(p.ref["q"]))
    original = p.configuration(inverse(r, clock(old_s)))
    geo = abs(original - p.ref["q"])
    world = []
    for pt in original:
        g.d.qpos[:56] = pt
        mj.mj_kinematics(g.m, g.d)
        world.append(g.d.xpos[g.wrist].copy())
    delta = 1000 * np.linalg.norm(world - p.ref["wrist"], axis=1).max()
    assert geo.max() < 1e-10 and delta < 1e-8
    arr = dict(
        q=q,
        dq=dq,
        ddq=ddq,
        wrist=w[::2],
        depth=z[::2],
        speed=np.array(fk_speed[::2]) * 0.001,
        s=u[::2],
        time=dense_t[::2],
        bound=b,
        outer=b,
        a1=True,
    )
    sha = archive(arr, dest / "ref.npz")
    result = dict(
        name=p.name,
        method=method,
        source=row["trajectory"],
        new_sha=sha,
        join_gap=gap,
        peaks=peaks,
        discrete=discrete,
        ratio=peaks / LIMIT,
        connector_mm_s=conn,
        via_mm_s=fk_speed[2 * b],
        max_hand_ratio=hand,
        ref_min=band.min(),
        ref_max=band.max(),
        vc=vc,
        relative_peak=peak_error,
        fk_interpolation_error_mm_s=error,
        max_joint_rad=geo[:, ARM].max(),
        max_hand_rad=geo[:, 34:].max(),
        max_wrist_mm=delta,
        pre_depth_mm=z[: 2 * b + 1, :10].max() * 1000,
        finger_mm=z[2 * b + 1 :, :5].max() * 1000,
        static_checks=len(y),
        before_via_mm_s=step[2 * b - 1],
        via_tick=b,
        end_tick=end,
    )
    save(dest / "certificate.json", result)
    return f"{p.name} {method} {end} {vc:.3f} {peak_error:.7f}"


if __name__ == "__main__":
    import traceback

    with ProcessPoolExecutor(8) as pool:
        jobs = [pool.submit(certify, (row, m)) for row in read(ROOT / "population.json") for m in METHODS]
        for job in jobs:
            try:
                print(job.result(), flush=True)
            except Exception:
                traceback.print_exc()
