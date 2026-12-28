"""Read-only numerical validation and measurement of closing-speed records."""

import gzip
import pickle
from pathlib import Path
import numpy as np
from closing import clock
from measure import masks, measure
from provenance import read


def inspect_case(path: Path, label: str, out: Path) -> dict:
    """Reconstruct each closing decision and validate the exact commands, ramp and limits."""
    for name in ("cases", "traces"):
        (out / name).mkdir(exist_ok=True, parents=True)
    j = read(path / "case.json")
    row = measure((path, label, masks(j["key"])), out)
    timing = j.get("closing", clock(1))
    n = timing["updates"]
    with gzip.open(path / "control.pkl.gz") as f:
        raw = pickle.load(f)
    ep = read(path / "mpc_episode.json")
    with np.load(path / "replay.npz") as z:
        t, phase, cmd = [z[k] for k in ("time_s", "phase", "command")]
    limits = np.array(read(path / "replay.json")["active_rad"][28:])
    v = np.r_[np.deg2rad([15, 15, 18, 22.5, 22.5, 22.5]), np.full(22, 0.2)]
    prev = 0.2
    i = 0
    for dec in raw["decisions"]:
        if dec["phase"] not in ("grasp", "squeeze"):
            continue
        solves = [s for s in raw["solves"][dec["solve_start"] : dec["solve_end"]] if s["solver"] != "wrench_balance"]
        if not solves:
            continue
        assert len(solves) == 1
        s = solves[0]
        a = ep["steps"][dec["record_start"]]["diagnostics"]
        assert a["index"] == i and a["ns"] == n and a["previous_d"] == prev
        assert a["stage"] == (2 if (a["mode"] and a["metric"] < 0.2) or i > 2 * n else 1)
        inc = timing["increments"][i]
        assert abs(a["inc"] - inc) < 1e-14
        prev = max(0.2, a["obs"] - inc) if a["stage"] == 1 else min(5.2, max(a["obs"], prev) + inc)
        assert abs(prev - a["desired"]) < 1e-12
        start, end = np.array(a["applied_command"]), np.array(a["bounded_command"])
        expected = np.c_[-v, v]
        if a["stage"] == 2:
            expected[:, 0] = np.maximum(-v, limits[:, 0] - start)
            expected[:, 1] = np.minimum(v, limits[:, 1] - start)
            assert max(abs(end[:6] - start[:6])) < 1e-8
        else:
            assert s["weights_and_inputs"]["use_arm_motion"]
        assert np.max(abs(expected - np.array(s["bounds"][:28]))) < 1e-8
        k = int(np.argmin(abs(t - dec["time"])))
        size = min(25, len(t) - 1 - k)
        assert np.all(phase[k + 1 : k + 1 + size] == dec["phase"])
        if size:
            assert np.max(abs(cmd[k + 1 : k + 1 + size, 28:] - np.linspace(start, end, 26)[1 : size + 1])) < 1e-8
        i += 1
    assert i <= timing["max_steps"]
    gates = ep["summary"].get("squeeze_search", [])
    if gates:
        assert gates[0]["index"] == gates[0]["path_length"] == 2 * n
    if row["lift_entered"]:
        assert gates and ep["summary"]["native_completion"]["force_complete"]
        assert ep["summary"]["hand_posture_capture"]["source"] == "measured_lift_entry"
    return row
