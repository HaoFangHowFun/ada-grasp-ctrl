"""Audit active references, applied slip and hold timing against the original path."""

import os
from pathlib import Path
import numpy as np
from ada_grasp_ctrl.pipeline.simulation_plan import reference
from frames import Run, read
from legacy import OLD
from timing import elapsed, progress, STEP, schedule


def verify(r: Run) -> None:
    g = r.group
    plan = read(OLD / "plans/P" / f"mug_{r.info['pose']}.json")
    if g != "I":
        assert read(r.path / "runtime_schedule.json") == schedule(plan, g)["schedule"]
    slip = 0
    e = 0.0
    duration = elapsed(g, 100)
    hold = (r.f["phase"] == "hold").sum()
    if hold:
        assert (r.f["phase"] == "lift").sum() == duration * 250
        if r.info["status"] == "completed":
            assert hold == 500
    for i, t in zip(r.starts, r.ticks):
        if t["phase"] not in ("lift", "hold"):
            assert not t.get("slip_n")
            continue
        ts = r.rel(i)
        assert (i - r.home) % 25 == 0
        assert t["phase"] == ("lift" if ts < duration else "hold")
        if t["valid_events"]:
            slip = min(20, slip + STEP[g])
        assert t["slip_n"] == slip and t["wf"] == 1
        with np.load(r.path / "matrices" / f"{t['tick_id']:03}.npz") as z:
            a, b = [reference(plan, plan["schedule"]["stages"][-2], progress(g, s) / 20)[28:34] for s in (ts, ts + 0.1)]
            for val, expected in [(z["current"][:6], a), (z["ref"][:6], b), (z["b"][:6], b - a)]:
                e = max(e, abs(val - expected).max())
    if r.lift is not None:
        for i in range(r.home + 1, r.end + 1):
            arm = reference(plan, plan["schedule"]["stages"][-2], progress(g, r.rel(i)) / 20)[28:34]
            e = max(e, abs(r.f["nominal"][i, 28:34] - arm).max())
    assert e < 1e-10, (r.info, e)
    print(
        r.info["run_id"],
        "max_ref_err",
        e,
        "lift_steps",
        (r.f["phase"] == "lift").sum(),
        "hold_steps",
        hold,
        "slip",
        slip,
        "clear",
        r.clear,
        flush=True,
    )


if __name__ == "__main__":
    root = Path(os.environ["LMN_ROOT"])
    for row in read(root / "manifest.json")["rows"]:
        if row["status"] in ("historical", "new"):
            verify(Run(Path(row["run_path"])))
