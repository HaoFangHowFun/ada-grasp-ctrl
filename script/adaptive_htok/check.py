"""Fixed-state and synthetic tests. Never count these as closed-loop cases."""

from types import SimpleNamespace as NS
from pathlib import Path
import os
import csv
import numpy as np
from ada_grasp_ctrl.paths import project_root
from ada_grasp_ctrl.dual_mpc import grasp_controller as gc
from ada_grasp_ctrl.pipeline.load_feedback import Track
from control import Memory, Recontact, target, problem, parts, WEIGHTS
from formula import build, State, world_z

root = Path(os.environ["HTOK_ROOT"])
base = project_root() / "output/adaptive_mpc_atog/20261221_125057/runs/E/P/c0249/800/A/matrices"


def tests() -> None:
    np.testing.assert_allclose([target(x, None, 0) for x in (0, 1, 4, 6, 8)], [5, 5, 9.6, 14.4, 19.2])
    np.testing.assert_allclose([target(1, None, 8), target(2, 8, 8), target(2, None, 8)], [13, 27.2, 13])
    assert world_z([np.eye(3)] * 2, np.array([1, 2, 3, 1, 2, -5])) == -2
    a = State()
    a.ramp(1, 10, 22, 0.3, 3, True)
    assert a.ramp(1, 10, 22, 0.1, 5, True)["stage"] == 1
    assert a.ramp(2, 10, 22, 0.1, 5, True)["desired"] == 5.2
    assert a.ramp(3, 10, 22, 0.25, 3, True)["back"]
    mem = Memory()
    ts = [Track(i, (), np.zeros(3)) for i in range(2)]
    for i in range(1, 275):
        for t in ts:
            t.update(0.01 if i > 25 else 0.0, 1, 0.004, 0.004 * i)
        mem.sample(0.004 * i, ts, 800 if i == 20 else 8 if i <= 25 else 2)
        if i % 25 == 0:
            for _ in range(2):
                x = mem.decision(i * 0.004, ts, 2)
                assert x["slip_n"] == (i // 25 - 1) * 2
            if i > 25:
                assert x["memory"] == 8
    assert mem.decision(1.2, ts, 2)["cap_hit"]
    mem.sample(1.6, [], 0)
    assert not mem.active and mem.slip == 20
    assert not Memory().decision(2, [], 0)["raised"]
    for count in (2, 3, 5):
        zero = np.zeros(28)
        one = np.ones(28)
        for switch in (False, True):
            rc = Recontact(
                set(range(count)),
                {i: np.array([6 + i]) for i in range(5)},
                zero,
                one * 2,
                zero,
                2,
                np.tile([-3, 3], (28, 1)),
                switch,
            )

            def u(t, loaded):
                return rc.update(t, set(loaded), zero, zero, one)

            u(0, [0, 0, 1])
            assert not u(0.1, [0, 1])[1][0]["lost"]
            assert not u(0.2, [1])[1][0]["triggered"]
            assert u(0.3, [0, 1])[1][0]["reacquired"]
            u(0.4, [5])
            ref, rows = u(0.5, [5])
            assert rows[0]["would_trigger"] and rows[1]["would_trigger"] and not rows[2]["eligible"]
            assert ref[6] == ref[7] == 0.05 * switch and np.count_nonzero(ref) == 2 * switch
            rc.commit(False, zero)
            assert not rc.offset[0]
            assert u(0.6, [])[1][0]["blocked_reason"] == "drop"
            u(0.7, [0])
            rc.room[0] = 0
            assert u(0.8, [1])[1][0]["lost_again"]
            assert u(0.9, [1])[1][0]["blocked_reason"] == "joint_reference_cap"
    print("PASS units, signed load, ramp, memory, tracking, cap, 2/3/5 digits, reject, drop")


def numerical(z: dict, group: str, label: str) -> None:
    kw = problem(z, group)
    x = z["candidate"].copy()
    assert len(kw["constraints"]) == (3 if "C" in z else 2) + int(z["stage"] == 2) + 1
    g = kw["jacobian"](x)
    eye = np.eye(len(x)) * 1e-6
    fd = np.array([(kw["objective"](x + d) - kw["objective"](x - d)) / 2e-6 for d in eye])
    err = max(abs(g - fd) / (1 + abs(g)))
    value = abs(sum(parts(z, x).values()) - kw["objective"](x))
    print(label, "dim", len(x), "cost error", value, "max abs grad", max(abs(g - fd)), "scaled", err)
    assert err < 2e-5 and value < 1e-7
    np.testing.assert_array_equal(z["velocity_mask"], z["contact_jac"].any(axis=0))
    np.testing.assert_allclose(z["G"][:3], np.hstack([z["rot"] @ frame for frame in z["frame"]]), atol=1e-8)


def fixed() -> None:
    z = dict(np.load(base / "050.npz"))
    z["wf"] = 0.0
    z["contact_jac"] = z["B"].copy()
    assert np.array_equal(z["B"].any(axis=0)[6:], z["jn"].any(axis=0))
    for group, weight in WEIGHTS.items():
        test = z.copy()
        args = problem(test, group)
        for n in [3.0, 5.0, 8.0]:
            candidate = test["candidate"].copy()
            candidate[28] = n
            np.testing.assert_allclose(parts(test, candidate)["grip"], weight * max(0, 5 - n) ** 2)
            grad = args["jacobian"](candidate)
            test["wf"] = 0.0
            penalty = grad - args["jacobian"](candidate)
            expected = np.zeros(31)
            expected[28] = -2 * weight * max(0, 5 - n)
            np.testing.assert_allclose(penalty, expected, atol=1e-10)
            test["wf"] = weight
            unit = np.eye(31)[28] * 1e-6
            fd = (args["objective"](candidate + unit) - args["objective"](candidate - unit)) / 2e-6
            assert abs(fd - grad[28]) < 2e-5
    print("PASS H/I/J/K deficit gradients at 3, 5 and 8 N")
    rows = []
    for g in "EHIJK":
        if g == "K":
            continue
        args = build(z) if g == "E" else problem(z, g)
        if g != "E":
            for n in (3, 5, 8):
                x = z["candidate"].copy()
                x[28] = n
                np.testing.assert_allclose(parts(z, x)["grip"], WEIGHTS[g] * max(0, 5 - n) ** 2)
                for j, v in [(15, 4), (7, 0.04)]:
                    y = x.copy()
                    y[:28] = 0
                    y[j] = 0.2
                    np.testing.assert_allclose(parts(z, y)["velocity"], v)
                y[:28] = z["previous"]
                y[7] += 0.2
                np.testing.assert_allclose(parts(z, y)["smooth"], 0.4)
        diag = {}
        env = NS(
            _require_parameters=lambda: NS(command_solver=NS(ftol=1e-6, maxiter=200)),
            solver_failure_policy="hold_current",
            _record_solver_diagnostic=lambda name, info, stage: diag.update(info),
        )
        sol = gc.GraspController._solve_control_problem(env, **args)
        x = np.r_[sol["dq_a"], sol["cf"]]
        assert diag["accepted"]
        if g == "E":
            np.testing.assert_allclose(x, z["candidate"], atol=1e-10, rtol=0)
        else:
            assert x[28] < 5 and len(args["constraints"]) == 4
            numerical(dict(z, candidate=x), g, "Lift " + g)
        costs = parts(z, x)
        if g == "E":
            costs.update(grip=0, smooth=costs["smooth"] * 0.01)
        row = dict(
            group=g,
            middle=x[15:19].tolist(),
            pred=x[28],
            deficit=max(0, 5 - x[28]),
            total=args["objective"](x),
            eq=diag["max_equality_residual"],
            slack=diag["min_inequality_slack"],
            **costs,
        )
        rows.append(row)
        print(row)
    with (root / "fixed.csv").open("w") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for k in [48, 50, 51]:
        z = dict(np.load(base / f"{k:03}.npz"))
        z["contact_jac"] = z["B"]
        if k == 51:
            z["phase"] = "hold"
            for key in ["C", "D", "limits"]:
                z.pop(key)
            z["candidate"][28::3] = 8
        numerical(z, "I", ["Stage 2", "Lift", "synthetic Hold"][[48, 50, 51].index(k)])


if __name__ == "__main__":
    tests()
    fixed()
