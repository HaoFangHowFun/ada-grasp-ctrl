"""Read indexed case aliases and measured decision timelines for reporting and replay."""

import csv
from pathlib import Path
import numpy as np
from provenance import check, read


def reused(d: Path) -> list[dict]:
    """Return fresh dictionaries with display names separate from archived case identity."""
    rows = []
    for ref in read(d / "reuse.json"):
        path = Path(ref["path"])
        check(path / "done.json", ref["done_sha256"])
        done = read(path / "done.json")
        check(path / "trial.json", done["sha256"]["trial.json"])
        r = read(path / "trial.json")
        assert r["fingerprint"] == ref["fingerprint"] and r["id"] == ref["id"]
        check(path / "case.json", done["sha256"]["case.json"])
        j = read(path / "case.json")
        e = j["exp"]
        r.update(
            group=ref["alias"],
            source_group=j["group"],
            exp=e,
            path=str(path),
            original=j["original"],
            ratio=e["ratio"],
            physical_mu=e["physical_mu"],
            hand_mu=e["physical_mu"],
            mpc_mu=e.get("mpc_mu"),
            overrides=e.get("overrides", {}),
            done_sha256=ref["done_sha256"],
        )
        rows.append(r)
    return rows


def targets(root: Path, t: np.ndarray, phases: np.ndarray) -> np.ndarray:
    """Hold each active request over subsequent physics steps of that phase only."""
    demand = np.full(len(t), np.nan)
    if not (root / "decisions.csv").exists():
        return demand
    with (root / "decisions.csv").open() as f:
        decisions = list(csv.DictReader(f))
    for phase in ("grasp", "squeeze", "lift", "hold"):
        steps = [r for r in decisions if r["phase"] == phase]
        if not steps:
            continue
        times = np.array([float(r["time_s"]) for r in steps])
        values = np.array([float(r["target_N"] or "nan") for r in steps])
        indices = np.searchsorted(times, t - 1e-9, side="right") - 1
        valid = (indices >= 0) & (phases == phase)
        demand[valid] = values[indices[valid]]
    return demand
