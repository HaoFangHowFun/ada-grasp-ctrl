"""Capture the four preselected reserve plans before v5 diversity pruning."""

import os
from pathlib import Path
import sys
from unittest.mock import patch

import run_me231a_v5 as v5
from mug_fixed_sweep import V5, PRIMARY, RESERVE, ROOT, read, sha


def freeze_reserves(out: Path) -> None:
    """Repeat v5 screening and check that its primary selection is unchanged."""
    candidates = {}
    make = v5.make_plan

    def capture(*args: object, **kwargs: object) -> dict:
        plan = make(*args, **kwargs)
        candidates[plan["fixture"]] = plan
        return plan

    with patch.object(v5, "make_plan", capture):
        logs, selected = v5.one_shape(("mug", v5.MUG))
    assert {p["fixture"] for p in selected} == {"mug_" + pose for pose in PRIMARY}
    for plan in selected:
        assert v5.jsonable(plan) == read(out / "plans" / (plan["fixture"] + ".json"))
    v5.freeze(out / "screening.json", logs)
    original = {r["fixture"]: r for r in read(V5 / "eligibility.json")}
    plans = {}
    for pose in RESERVE:
        name = "mug_" + pose
        row = next(r for r in logs if r["fixture"] == name)
        assert row["reason"] == original[name]["reason"] == "diversity_reserve"
        path = out / "plans" / (name + ".json")
        v5.freeze(path, candidates[name])
        plans[pose] = sha(path)
    v5.freeze(out / "reserves.json", plans)


if __name__ == "__main__":
    os.chdir(ROOT)
    freeze_reserves(Path(sys.argv[1]))
