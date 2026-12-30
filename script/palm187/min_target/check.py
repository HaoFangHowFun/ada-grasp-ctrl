"""Validate recorded physical loads, clocks, controller gates and the closing-to-lift boundary."""

import numpy as np
from experiment import root
from runner import case, completed
from provenance import read


def audit(j: dict, smoke: bool = False) -> dict:
    """Return control audit fields without imposing a grasp outcome."""
    done = completed(root(j), j)
    p = case(root(j), j)
    trial = read(p / "trial.json")
    assert done and done["clean"] == trial["v5_clean"] and trial["initial_sha256"] == j["initial_sha256"]
    assert done["runtime_mu"] == 0.6
    with np.load(p / "replay.npz") as z, np.load(p / "contacts.npz") as c:
        assert (c["friction"] == [0.6, 0.6, 0.02, 0.0001, 0.0001]).all()
        assert (z["object_force_n"] == [0, 0, -j["mass_g"] / 100]).all()
        ph = z["phase"]
        ii = np.flatnonzero(np.isin(ph, ["lift", "hold"]))
        cmd = z["command"]
    ep = read(p / "mpc_episode.json")
    steps = [s["diagnostics"] for s in ep["steps"]]
    ex = read(p / "execution_report.json")
    gate = ex["mpc"].get("native_completion", {})
    result = dict(
        id=j["id"],
        threshold_N=j["settings"]["target_normal_force"],
        load_N=j["mass_g"] / 100,
        frames=len(ii),
        measured_gate_N=gate.get("current_sum_force"),
        index_gate=gate.get("index"),
        termination=ex["mpc"].get("native_termination"),
    )
    if j["method"] == "coorgrasp":
        t = j["settings"]["target_normal_force"]
        assert all(r["phase"] in ("grasp", "squeeze") for r in steps)
        previous = 0.2
        ramp = [s for s in steps if "desired_sum_force" in s]
        for s in ramp:
            i = s["index"]
            delta = t / 22 * (1 if i in (7, 15) else 3)
            assert abs(s["increment_N"] - delta) < 1e-12 and s["max_steps"] == 60 and s["final_sum_force"] == t
            observed = s["current_sum_force"]
            expected = max(0.2, observed - delta) if s["stage"] == 1 else min(t + 0.2, max(observed, previous) + delta)
            previous = s["desired_sum_force"]
            assert abs(previous - expected) < 1e-10
        if gate:
            assert gate["final_sum_force"] == t and gate["path_length"] == 16 and gate["max_steps"] == 60
            assert gate["force_complete"] == (gate["current_sum_force"] > t)
        if len(ii):
            assert gate["force_complete"] and gate["reference_complete"] and 16 <= gate["index"] <= 60
            assert np.max(np.abs(cmd[ii, 34:] - cmd[ii[0] - 1, 34:])) < 1e-12
        result.update(
            endpoint_N=previous if ramp else None,
            endpoint_stage=ramp[-1]["stage"] if ramp else None,
            reached=int(bool(gate.get("force_complete"))),
            ready=int(bool(len(ii))),
            fingers_complete=int(bool(gate.get("fingers_complete"))),
            updates=len(ramp),
        )
    else:
        slip = 0
        count = 0
        for v in steps:
            if "load_ref" not in v:
                continue
            count += 1
            slip = min(20, slip + 2) if v["valid_events"] else slip
            assert slip == v["slip_n"] and not v.get("excess_weight") and "decay_mode" not in v
            assert v["fmin"] == max(5.0, 1.2 * max(abs(v["hand_fz"]), v["memory"] or 0.0) / 0.6) + slip
        result.update(updates=count)
        if smoke:
            assert count == 70 and np.max(np.abs(cmd[ii, 34:] - cmd[ii[0] - 1, 34:])) > 0
    if smoke:
        assert len(ii) > 0
    return result
