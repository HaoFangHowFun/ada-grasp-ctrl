"""Offline feasibility, force cancellation and solver-pair evidence."""

import csv
from types import SimpleNamespace as NS
from collections import Counter, defaultdict
import numpy as np
from scipy.optimize import linprog
from frames import Run, POSES, folder
from analyze import ROOT, save
from fixed import gc
from formula import build


def bounds(z):
    # In S2 the tangent is free in the cone (zero is feasible). Only normal and wrist rows remain.
    b = z["B"][::3]
    d = z["f"][::3] - b @ z["b"]
    a = -b
    rhs = d
    if "C" in z:
        c = z["C"]
        a = np.vstack([a, -z["D"]])
        rhs = np.r_[rhs, np.tile(z["limits"], 2) + z["D"] @ z["error"]]
    else:
        c = np.eye(6, len(z["qd"]))
    obj = b.sum(0)

    def lp(sign):
        result = linprog(
            sign * obj, a, rhs, c, -c @ z["error"], bounds=list(zip(z["lower"], z["upper"])), method="highs"
        )
        if result.success:
            return result.fun * sign + sum(d)
        return None

    return lp(1), lp(-1)


def solve_floor(z):
    d = {}
    env = NS(
        _require_parameters=lambda: NS(command_solver=NS(ftol=float(z["ftol"]), maxiter=int(z["maxiter"]))),
        solver_failure_policy="hold_current",
        _record_solver_diagnostic=lambda name, info, stage: d.update(info),
    )
    gc.GraspController._solve_control_problem(env, **build(z, "S2", ">="))
    return d["accepted"]


def fixed_summary():
    data = list(csv.DictReader((ROOT / "fixed_solver.csv").open()))
    result = []
    for sub, ds in [("all", data), ("original_ok", [d for d in data if int(d["original"])])]:
        for dim, value in [("all", "all")] + [(k, v) for k in ["pose", "phase"] for v in sorted({d[k] for d in ds})]:
            q = [d for d in ds if dim == "all" or d[dim] == value]
            for a, b in [("old_C", "S0"), ("S0", "S1"), ("S1", "S1m"), ("S1", "S2"), ("S0", "S2")]:
                key = a if a == "old_C" else a + "_ok"
                c = Counter((int(d[key]), int(d[b + "_ok"])) for d in q)
                row = dict(
                    subset=sub,
                    dimension=dim,
                    value=value,
                    left=a,
                    right=b,
                    n=len(q),
                    both=c[1, 1],
                    new_reject=c[1, 0],
                    rescue=c[0, 1],
                    neither=c[0, 0],
                    status=dict(Counter(d[b + "_status"] for d in q)),
                    accepted=sum(int(d[b + "_ok"]) for d in q),
                )
                for k in ("nit", "ms", "violation", "tangent", "du0", "df0", "du_prev", "df_prev"):
                    values = [float(d[b + "_" + k]) for d in q if d[b + "_" + k] != "NA"]
                    if values:
                        row.update({k + "_mean": np.mean(values), k + "_max": max(values)})
                result.append(row)
                if dim == "all":
                    print(sub, a, b, len(q), dict(c), row["status"], round(row["ms_mean"], 2))
    save("fixed_summary", result)


def main():
    fixed_summary()
    lp = []
    counter = []
    agg = defaultdict(list)
    for p in POSES:
        for m in (400, 600, 800):
            for g in "DEFG":
                r = Run(folder(ROOT, p, m, g))
                hist = {}
                hand = 1.2
                for j, t in enumerate(r.ticks):
                    if t["phase"] not in ("lift", "hold"):
                        continue
                    if g in "FG":
                        if t["solver"]["accepted"] and r.starts[j] != r.lift:
                            continue
                        with np.load(r.path / "matrices" / f"{j:03}.npz") as a:
                            z = dict(a)
                        lo, hi = bounds(z)
                        lp.append(
                            dict(
                                run=r.info["run_id"],
                                group=g,
                                tick=j,
                                lift_s=r.rel(r.starts[j]),
                                target=t["target"],
                                accepted=t["solver"]["accepted"],
                                minimum=lo,
                                maximum=hi,
                                eq_reachable=lo is not None and lo - 1e-6 <= t["target"] <= hi + 1e-6,
                                floor_accepted=solve_floor(z),
                            )
                        )
                        continue
                    now = t["time_s"]
                    added = False
                    tracks = t["tracks"]
                    for k in tracks:
                        hist.setdefault(k, [1.2, 0.0, 0.0])
                        for ev in r.slips:
                            if ev["track"] == k and now - 0.1 + 1e-8 < ev["time_s"] <= now + 1e-8:
                                added = True
                                hist[k] = [min(2.0, hist[k][0] + 0.2), ev["pre_shear"], now + 0.5]
                    if added:
                        hand = min(2.0, round(hand + 0.2, 1))
                    if g == "E":
                        assert t["hand_gamma"] == hand
                    shear = np.array(t["shear"])
                    local = np.array([hist[k] for k in tracks])
                    base = 2.4 * sum(shear)
                    margin = 2 * sum(shear * (local[:, 0] - 1.2))
                    mem = 2 * sum(local[:, 0] * np.where(now < local[:, 2], np.maximum(local[:, 1] - shear, 0), 0))
                    d4 = max(5, base + margin + mem)
                    net = max(5, 2 * hand * abs(t["fz"]))
                    np.testing.assert_allclose(t["target"], d4 if g == "D" else net, atol=1e-6)
                    counter.append(
                        dict(
                            run=r.info["run_id"],
                            group=g,
                            tick=j,
                            sim_s=now,
                            lift_s=r.rel(r.starts[j]),
                            shear=sum(shear),
                            fz=t["fz"],
                            base=base,
                            margin=margin,
                            memory=mem,
                            source="same track slip replay",
                            hand_gamma=hand,
                            d4=d4,
                            net=net,
                            applied_target=t["target"],
                        )
                    )
    save("equality_check", lp)
    save("offline_load", counter)
    print(Counter((r["group"], r["eq_reachable"], r["floor_accepted"]) for r in lp if not r["accepted"]))
    for row in csv.DictReader((ROOT / "decisions.csv").open()):
        if row["phase"] in ("lift", "hold"):
            agg[row["group"]].append(row)
    for g, v in sorted(agg.items()):
        print(
            g,
            len(v),
            [sum(float(t[k]) >= i for t in v) for k in ["target", "actual"] for i in [60, 80]],
            sum(float(t["fz"]) < 0 for t in v),
        )


if __name__ == "__main__":
    main()
