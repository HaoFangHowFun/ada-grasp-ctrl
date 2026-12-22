"""Physical samples, decision events and nominal clock conversions."""

import numpy as np
from frames import Run, read, first
from timing import progress, speed, STEP, elapsed


def events(r: Run) -> dict:
    """Find first events. Time indices are integer replay frames."""
    mem = read(r.path / "memory.json")

    def stamp(kind: str, key: str = "time_s") -> int | None:
        return next((r.index(e[key]) for e in mem if e["kind"] == kind), None)

    def hit(key: str) -> int | None:
        return next(
            (int(i) for i, t in zip(r.starts, r.ticks) if t["phase"] in ("lift", "hold") and t[key] >= 20), None
        )

    carry = np.isin(r.f["phase"], ["lift", "hold"])
    return dict(
        onset=stamp("confirm", "onset"),
        confirm=stamp("confirm"),
        add=stamp("raise"),
        target20=hit("target"),
        actual20=first(carry & (r.f["grip"] >= 20)),
        cap20=hit("slip_n"),
        clear=r.clear,
        loss=first(carry & (r.f["grip"] <= 0)),
        peak=int(r.f["grip"].argmax()),
    )


def sample(r: Run, i: int) -> dict:
    """Use matching native wrist and cup COM states, never nominal height for either."""
    t = r.rel(i)
    if t is None or t < 0:
        return {}
    wrist = 1000 * (r.wrist[i, 2] - r.wrist[r.home, 2])
    cup = 1000 * (r.com[i, 2] - r.com[r.home, 2])
    tick = r.tick(i)
    return dict(
        nominal_mm=progress(r.group, t),
        speed_mm_s=speed(r.group, t),
        wrist_dz_mm=wrist,
        com_dz_mm=cup,
        gap_mm=wrist - cup,
        step_n=STEP[r.group],
        added_n=STEP[r.group] if tick.get("raised") else 0,
    )


def clock(g: str, frames: int, reverse: bool = False) -> int:
    """Map physical frames to a common 10 mm/s first segment and back."""
    if frames <= 0 or g in "MN":
        return frames
    src, dst = ("M", g) if reverse else (g, "M")
    t = frames / 250
    return round(250 * (elapsed(dst, progress(src, t)) + max(0, t - elapsed(src, 100))))
