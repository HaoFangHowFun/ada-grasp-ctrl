"""Single-step paired re-solves on stored states, never fed back to simulation."""

import time
import csv
import os
from types import SimpleNamespace as NS
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from formula import build, convert
from ada_grasp_ctrl.dual_mpc import grasp_controller as gc
from ada_grasp_ctrl.paths import project_root
from adaptive_contact_sweep import sha

ROOT = Path(os.environ["ATOG_ROOT"])
DE = project_root() / "output/adaptive_force_cost_de/20261221_115340"


def compare(z: dict) -> dict:
    convert(z)
    n = len(z["qd"])
    r = {}
    kw = build(z, "S0")
    joint = build(z, "S1")
    u = kw["initial_variables"]
    f = z["f"] + z["B"] @ (u - z["b"])
    x = np.r_[u, f]
    g = joint["jacobian"](x)
    r["chain_err"] = max(abs(kw["jacobian"](u) - g[:n] - z["B"].T @ g[n:]))
    r["value_err"] = abs(kw["objective"](u) - joint["objective"](x))

    def values(p, v):
        return np.concatenate([c["fun"](v) for c in p["constraints"]])

    r["slack_err"] = max(abs(values(kw, u) - values(joint, x)[len(f) :]))
    assert max(r.values()) < 1e-5, r
    raw = {}
    for name in ("S0", "S1", "S1m", "S2"):
        args = build(z, name)
        diag = {}
        env = NS(
            _require_parameters=lambda: NS(command_solver=NS(ftol=float(z["ftol"]), maxiter=int(z["maxiter"]))),
            solver_failure_policy="hold_current",
            _record_solver_diagnostic=lambda name, info, stage: diag.update(info),
        )
        start = time.perf_counter()
        sol = gc.GraspController._solve_control_problem(env, **args)
        ms = 1000 * (time.perf_counter() - start)
        v = sol["dq_a"]
        pred = z["f"] + z["B"] @ (v - z["b"])
        h = pred if name == "S0" else sol["cf"]
        raw[name] = (v, h, diag["accepted"])

        def diff(base):
            a, c, ok = raw[base]
            return (np.linalg.norm(v - a), np.linalg.norm(h - c)) if ok and diag["accepted"] else ("NA", "NA")

        du, df = diff("S0")
        a, c = diff("S1" if name in ("S1m", "S2") else "S0")
        metrics = dict(
            ok=int(diag["accepted"]),
            status=diag["status"],
            nit=diag["nit"],
            ms=ms,
            violation=max(
                diag["max_equality_residual"],
                -diag["min_inequality_slack"],
                diag["joint_limit_violation"],
                diag["bound_violation"],
            ),
            du0=du,
            df0=df,
            du_prev=a,
            df_prev=c,
            tangent=np.linalg.norm((h - pred).reshape(-1, 3)[:, 1:]) if diag["accepted"] else "NA",
        )
        r.update({name + "_" + k: v for k, v in metrics.items()})
    return r


def one(record: dict) -> dict:
    pose, i = record["pose"], int(record["tick"])
    path = DE / f"runs/B/P/{pose}/600/A/matrices/{i:03}.npz"
    with np.load(path) as data:
        z = dict(data)
    assert int(z["accepted"]) == 1 - int(record["B"]) and abs(z["sim_s"] - float(record["sim_s"])) < 1e-6
    return dict(
        pose=pose,
        tick=i,
        phase=record["phase"],
        sim_s=record["sim_s"],
        original=int(z["accepted"]),
        old_C=1 - int(record["C"]),
        matrix=str(path),
        sha256=sha(path),
        **compare(z),
    )


if __name__ == "__main__":
    tasks = [x for x in csv.DictReader((DE / "fixed.csv").open()) if x["source"] == "B"]
    assert len(tasks) == 360
    with ProcessPoolExecutor(5) as pool:
        rows = list(pool.map(one, tasks))
    with (ROOT / "fixed_solver.csv").open("w") as out:
        w = csv.DictWriter(out, rows[0])
        w.writeheader()
        w.writerows(rows)
    for key in ["original", "old_C", "S0_ok", "S1_ok", "S1m_ok", "S2_ok"]:
        print(key, sum(t[key] for t in rows))
