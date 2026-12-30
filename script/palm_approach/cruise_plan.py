"""Solve one clock per path, retaining numerical diagnostics for each grid."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import traceback
import sys
import numpy as np
from .cruise_geometry import PathData, ROOT, read, save
from .cruise_clock import Timing
from .batch import digest


def fit(args: tuple) -> str:
    r, method = args
    name = r["candidate"]
    dest = ROOT / method / "plans" / name
    if (dest / "plan.json").exists():
        return name + " existing"
    dest.mkdir(exist_ok=True, parents=True)
    p = PathData(r)
    before = time.perf_counter()
    history = []
    for step in [0.045, 0.033, 0.0225]:
        model = Timing(p, method == "cruise", step)
        history.append(dict(grid=step, history=model.history))
        try:
            x = model.optimize()
            grid = model.grid
            status = "solved"
            if method == "timeopt" and sum(model.lengths @ x) >= p.end - 1e-9:
                x = np.ones(model.size)
                status = "original_tied_or_faster"
            T = model.clock(x).antiderivative()
            np.savez(dest / "clock.npz", grid=grid, x=x)
            report = dict(
                name=name,
                method=method,
                status=status,
                planning_s=time.perf_counter() - before,
                attempts=history,
                reference_s=T(p.end),
                via_s=T(p.via),
                lo=T(p.lo),
                hi=T(p.hi),
                mean_ref=p.window / (T(p.hi) - T(p.lo)),
                hash=digest(dest / "clock.npz"),
                source=digest(Path(sys.modules[Timing.__module__].__file__)),
            )
            save(dest / "plan.json", report)
            return f"{name} {method} {status} {T(p.end):.3f} {report['mean_ref']:.2f} {step} {report['planning_s']:.2f}"
        except (ValueError, AssertionError, RuntimeError):
            history[-1]["error"] = traceback.format_exc()
            save(dest / "attempts.json", history)
    return name + " unconverged"


if __name__ == "__main__":
    method = sys.argv[1]
    rows = read(ROOT / "population.json")
    if len(sys.argv) > 2:
        rows = [rows[int(a)] for a in sys.argv[2:]]
    with ProcessPoolExecutor(7) as pool:
        for result in pool.map(fit, [(r, method) for r in rows]):
            print(result, flush=True)
