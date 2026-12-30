"""Local path timing via a positive C1 quadratic B-spline for dt/ds."""

import casadi as ca
import numpy as np
from scipy.interpolate import BSpline
from scipy.sparse import csc_matrix
from ada_grasp_ctrl.motion_planning.palm_approach import ACC, V, JERK
from .cruise_geometry import PathData


class Timing:
    def __init__(self, p: PathData, cruise: bool, step: float = 0.045):
        self.p = p
        self.cruise = cruise
        grid = []
        for a, b in zip(p.curve.x[:-1], p.curve.x[1:]):
            grid.extend(np.linspace(a, b, max(8, int(np.ceil((b - a) / step))) + 1)[:-1])
        self.grid = g = np.r_[grid, p.end]
        if cruise:
            for _ in range(4):
                mid = (g[1:] + g[:-1]) / 2
                knots = np.stack([g[:-1], mid, g[1:]])
                speed = p.speed(knots)
                mask = (g[1:] >= p.lo) & (g[:-1] <= p.hi) & (speed.max(0) > 1.5 * speed.min(0))
                self.grid = g = np.sort(np.r_[g, mid[mask]])
        self.knots = k = np.r_[0, 0, g, p.end, p.end]
        self.size = len(g) + 1
        self.basis = BSpline(k, np.eye(self.size), 2)
        self.integral = self.basis.antiderivative()
        self.lengths = np.diff(self.integral([0, p.via, p.end]), axis=0)
        self.window = self.integral(p.hi) - self.integral(p.lo)
        self.history = []
        self.samples = np.unique(np.r_[p.lo, p.hi, self.nodes(3)])

    def nodes(self, n: int) -> np.ndarray:
        s = np.linspace(self.grid[:-1], self.grid[1:], n + 1, axis=1)
        s[:, -1] = np.nextafter(s[:, -1], -np.inf)
        return s.ravel()

    def clock(self, x: np.ndarray) -> BSpline:
        return BSpline(self.knots, x, 2)

    def values(self, s: np.ndarray, x: np.ndarray) -> tuple:
        r = self.clock(x)
        return derivatives(self.p, s, r(s), r(s, 1), r(s, 2))

    def ratios(self, s: np.ndarray, x: np.ndarray) -> np.ndarray:
        p = self.p
        r = self.clock(x)(s)
        v, a, j = self.values(s, x)
        speed = p.speed(s) / r
        vc = p.window / (self.window @ x)
        mask = (s >= p.lo) & (s <= p.hi) & self.cruise
        return np.column_stack(
            [
                abs(v) / V,
                abs(a) / ACC,
                abs(j) / JERK,
                p.hand_ratio(s) / r,
                np.where(s >= p.via - 1e-12, speed / 100, 0),
                np.where(mask, speed / (1.1 * vc), 0),
                np.where(mask, 0.9 * vc / np.maximum(speed, 1e-15), 0),
            ]
        )

    def solve(
        self, start: np.ndarray, stage: str, period: float | None = None, grid: np.ndarray | None = None
    ) -> np.ndarray:
        p = self.p
        s = self.samples
        x = ca.SX.sym("x", self.size)
        r, d, h = [ca.mtimes(ca.DM(csc_matrix(self.basis(s, i))), x) for i in range(3)]
        T = ca.mtimes(ca.DM(self.lengths), x)
        tc = ca.dot(self.window, x)
        cond = []
        lows = []
        highs = []

        def bound(expr: ca.SX, lo: object, hi: object) -> None:
            cond.append(ca.vec(expr))
            lows.extend(np.broadcast_to(lo, expr.numel()))
            highs.extend(np.broadcast_to(hi, expr.numel()))

        cap = np.maximum.reduce(
            [np.max(abs(p.curve(s, 1)) / V, axis=1), p.hand_ratio(s), np.where(s >= p.via - 1e-12, p.speed(s) / 100, 0)]
        )
        bound(r, cap * 1.00018, np.inf)
        if self.cruise:
            ii = np.flatnonzero((s >= p.lo) & (s <= p.hi))
            target = p.speed(s[ii]) / p.window * tc
            bound(r[ii] - target / 1.09982, 0, np.inf)
            bound(r[ii] - target / 0.90018, -np.inf, 0)
            if period is not None:
                bound(tc, period, period)
        if grid is not None:
            bound(T, grid, grid)
        q1, q2, q3 = [p.curve(s, i) for i in (1, 2, 3)]
        for j in range(6):
            v = q1[:, j] / r
            a = (q2[:, j] - v * d) / r**2
            jerk = (q3[:, j] - 3 * r * d * a - v * h) / r**3
            bound(a / ACC[j], -0.9995, 0.9995)
            bound(jerk / JERK[j], -0.9994, 0.9994)
        obj = tc if stage == "max_cruise" else ca.sum1(T) if grid is None else ca.sumsqr(x - start)
        solver = ca.nlpsol(
            "local",
            "ipopt",
            dict(x=x, g=ca.vertcat(*cond), f=obj),
            {
                "print_time": False,
                "ipopt.print_level": 0,
                "ipopt.sb": "yes",
                "ipopt.tol": 2e-8,
                "ipopt.acceptable_tol": 2e-7,
                "ipopt.max_iter": 180,
                "ipopt.mu_strategy": "adaptive",
                "ipopt.bound_relax_factor": 0.0,
            },
        )
        lower, upper = 1e-5, np.inf
        if self.cruise and stage != "grid":
            lower, upper = start / 2.5, start * 2.5
        sol = solver(x0=start, lbx=lower, ubx=upper, lbg=lows, ubg=highs)
        out = np.asarray(sol["x"]).ravel()
        g = np.asarray(sol["g"]).ravel()
        err = float(max((lows - g).max(), (g - highs).max()))
        st = solver.stats()
        ok = bool(st["success"] and np.isfinite(out).all() and np.isfinite(g).all() and out.min() > 0 and err < 1e-7)
        self.history.append(
            dict(
                stage=stage,
                status=st["return_status"],
                accepted=ok,
                iterations=st["iter_count"],
                points=len(s),
                violation=err,
            )
        )
        if not ok:
            raise ValueError(str(self.history[-1]))
        return out

    def refine(self, x: np.ndarray) -> bool:
        s = self.nodes(100)
        ratio = self.ratios(s, x).max(axis=1)
        ix = np.arange(len(self.grid) - 1) * 101 + ratio.reshape(-1, 101).argmax(1)
        self.history[-1].update(
            max_ratio=float(ratio.max()),
            time_s=float(sum(self.lengths @ x)),
            vc=float(self.p.window / (self.window @ x)),
        )
        bad = ix[ratio[ix] > 0.99996]
        if not len(bad):
            return True
        self.samples = np.unique(np.r_[self.samples, s[bad]])
        return False

    def optimize(self) -> np.ndarray:
        x = np.ones(self.size)
        p = self.p
        if self.cruise:
            u = (self.knots[1:-2] + self.knots[2:-1]) / 2
            # Initialize the window from inverse arc length, respecting geometric bottlenecks.
            mask = (u > p.lo - 0.045) & (u < p.hi + 0.045)
            target = np.clip(u[mask], p.lo, p.hi)
            x[mask] = p.speed(target) / np.mean(p.speed(target))
            z = self.nodes(12)
            ratios = self.ratios(z, x)
            inside = (z >= p.lo) & (z <= p.hi)
            factor = max(
                ratios[inside, :6].max(), np.sqrt(ratios[inside, 6:12].max()), np.cbrt(ratios[inside, 12:18].max())
            )
            x[mask] *= factor
            for side in (np.flatnonzero(~mask & (u < p.lo))[::-1], np.flatnonzero(~mask & (u > p.hi))):
                for idx in side:
                    x[idx] = max(1.0, x[idx + (1 if u[idx] < p.lo else -1)] * 0.62)
        for _ in range(10):
            if self.cruise:
                for _ in range(8):
                    old = x
                    x = self.solve(old, "max_cruise")
                    if np.min(x / old) > 0.401 or (self.window @ x) > (self.window @ old) * 0.999999:
                        break
                if not self.refine(x):
                    continue
                period = float(self.window @ x) * 1.000002
            else:
                period = None
            for _ in range(12):
                old = x
                x = self.solve(old, "min_time", period)
                if not self.cruise or np.min(x / old) > 0.401:
                    break
            if not self.refine(x):
                continue
            grid = np.ceil((self.lengths @ x) / 0.02 - 1e-9) * 0.02
            saved = x.copy()
            for _ in range(6):
                try:
                    x = self.solve(saved, "grid", period, grid)
                except ValueError:
                    if not self.cruise:
                        raise
                    x = self.solve(saved, "max_cruise", None, grid)
                    period = self.window @ x
                    self.history[-1]["fixed_grid_reoptimization"] = True
                if self.refine(x):
                    assert np.max(abs(self.lengths @ x - grid)) < 1e-10
                    return x
            break
        raise ValueError("No certified timing")


def derivatives(p: PathData, s: np.ndarray, r: np.ndarray, d: np.ndarray, h: np.ndarray) -> tuple:
    """Return the three physical derivatives of the original arm spline."""
    r, d, h = r[:, None], d[:, None], h[:, None]
    v = p.curve(s, 1) / r
    a = (p.curve(s, 2) - v * d) / r**2
    j = (p.curve(s, 3) - 3 * r * d * a - v * h) / r**3
    return v, a, j
