"""Replay one-step native SLSQP problems, with no MuJoCo or controller writes."""

from pathlib import Path
from multiprocessing import get_context
import csv
import gzip
import pickle
import json
import sys
import pinocchio as pin
import numpy as np
from scipy.optimize import minimize
from ada_grasp_ctrl.dual_mpc.optimization import friction_cone_slack, friction_cone_jacobian

root = Path(__file__).resolve().parents[3]
out = root / "output/palm187_hold200_01/analysis"


def read(p):
    return json.loads(p.read_text())


paths = {r["pair"]: Path(r["B"]) for r in read(out.parent / "verified.json")}
replay = read(next(iter(paths.values())) / "replay.json")
names = replay["joint_names"]
robot = pin.buildModelFromUrdf(replay["urdf"])
robot = pin.buildReducedModel(robot, [robot.getJointId(n) for n in names[:28]], pin.neutral(robot))
ix = [robot.joints[robot.getJointId(n)].idx_q for n in names[28:]]


def arm(prob):
    data = robot.createData()
    q = np.zeros(28)
    q[ix] = prob["current_qpos_a"]
    pin.computeJointJacobians(robot, data, q)
    pin.updateFramePlacements(robot, data)
    return pin.getFrameJacobian(robot, data, robot.getFrameId("right_hand_flange"), pin.LOCAL_WORLD_ALIGNED)[
        :, ix
    ].copy()[:, :6]


def run(s, prob, row):
    phase = row["phase"]
    w = s["weights_and_inputs"]
    B, b, f, floor, n = [s["split"][key] for key in ["B", "b", "f", "floor", "n"]]
    e, previous, actual, command_weights, measured_entry, wplus = [
        w[key] for key in ["e", "previous", "actual", "command_weights", "measured_entry", "wplus"]
    ]
    assert wplus == 0 and n == 28
    if actual:
        q, compliance = s["predict"]["q"], s["predict"]["compliance"]
    J = arm(prob)
    if actual:
        np.testing.assert_allclose(J.T @ (np.array([500] * 3 + [10] * 3)[:, None] * J), w["Q"][:6, :6], atol=1e-10)
    options = {"z_limit_m": 0.003}
    mu = 0.6
    carry = True
    k = len(f)
    jn = prob["contact_jacobian"][::3, 6:].copy()
    E = np.zeros_like(w["H"])
    E[::3, ::3] = 0.01 * (jn @ jn.T)
    xref = s["result"]["x"]
    np.testing.assert_allclose(xref[n:] @ E @ xref[n:], float(row["equal"]), atol=1e-6)
    cs = []
    if k:
        rows = slice(None, None, 3)
        A = np.hstack([-B, np.eye(k)])[rows]
        cs.append(dict(type="eq", fun=lambda x: (x[n:] - f - B @ (x[:n] - b))[rows], jac=lambda x: A))
        eye = np.eye(k)
        sn = eye[::3]
        normal = np.pad(sn, ((0, 0), (n, 0)))

        def cone(x):
            return np.concatenate([x[n::3], friction_cone_slack(x[n:], mu)])

        def cone_jac(x):
            return np.pad(np.vstack((sn, friction_cone_jacobian(x[n:], mu))), ((0, 0), (n, 0)))

        cs.append(dict(type="ineq", fun=cone, jac=cone_jac))
        if not carry:
            cs.append(
                dict(
                    type="eq",
                    fun=lambda x: np.array([x[n::3].sum() - floor]),
                    jac=lambda x: normal.sum(axis=0, keepdims=True),
                )
            )

    dim = n + k
    if phase == "lift":
        C = np.pad(np.delete(J, [2], axis=0), ((0, 0), (0, n - 6)))
        D = np.pad(np.vstack((J[[2]], -J[[2]])), ((0, 0), (0, n - 6)))
        cs.extend(
            [
                dict(type="eq", fun=lambda x: C @ (e + x[:n]), jac=lambda x: np.pad(C, ((0, 0), (0, k)))),
                dict(
                    type="ineq",
                    fun=lambda x: np.tile([options["z_limit_m"]], 2) + D @ (e + x[:n]),
                    jac=lambda x: np.pad(D, ((0, 0), (0, k))),
                ),
            ]
        )
    else:
        cs.append(dict(type="eq", fun=lambda x: (e + x[:n])[:6], jac=lambda x: np.eye(6, dim)))

    def split(x: np.ndarray) -> tuple:
        u, h = x[:n], x[n:]
        r = h - f - B @ (u - b)
        r[::3] = 0.0
        return u, h, r, max(0.0, floor - h[::3].sum())

    def predict(u: np.ndarray, h: np.ndarray) -> np.ndarray:
        # The native Sharpa hand has one position actuator per joint.
        return q[6:] + u[6:] - compliance @ (h - f)

    def obj(x: np.ndarray) -> float:
        u, h, r, d = split(x)
        a, v = e + u, u - previous
        cost = a @ Q @ a + u @ R @ u + sm * (v @ v) + h @ H @ h + tg * (r @ r) + wf * d * d
        if actual:
            error = predict(u, h) - measured_entry
            # Match the validated ablation's evaluation order. Removing the
            # command block before summation changes SLSQP rounding and can
            # shift later contact transitions in closed-loop simulation.
            cost -= command_weights @ (a[6:] ** 2)
            cost += weights @ (error * error)
        if wplus:
            excess = max(0.0, h[::3].sum() - floor)
            cost += wplus * excess * excess
        return float(cost)

    def jac(x: np.ndarray) -> np.ndarray:
        u, h, r, d = split(x)
        gh = 2 * (H @ h) + (2 * tg) * r
        gh[::3] -= 2 * wf * d
        gu = 2 * (Q @ (e + u) + R @ u) + (2 * sm) * (u - previous) - (2 * tg) * (B.T @ r)
        if actual:
            gradient = 2 * weights * (predict(u, h) - measured_entry)
            gu[6:] -= 2 * command_weights * (e[6:] + u[6:])
            gu[6:] += gradient
            gh -= compliance.T @ gradient
        if wplus:
            gh[::3] += 2 * wplus * max(0.0, h[::3].sum() - floor)
        return np.concatenate([gu, gh])

    results = []
    for term in [
        "none",
        "grip",
        "wrench",
        "equal",
        "posture" if actual else "hand",
        "arm",
        "tangential",
        "increment",
        "smooth",
    ]:
        Q, R, H, weights = [w[h].copy() for h in ("Q", "R", "H", "weights")]
        sm = 0 if term == "smooth" else 10
        tg = 0 if term == "tangential" else 0.1
        wf = 0 if term == "grip" else w["wf"]
        if term == "wrench":
            H = E.copy()
        if term == "equal":
            H -= E
        if term == "posture":
            weights[:] = 0
        if term == "hand":
            Q[6:, 6:] = 0
        if term == "arm":
            Q[:6, :6] = 0
        if term == "increment":
            R[:] = 0
        sol = minimize(
            obj,
            s["x0"].copy(),
            method="SLSQP",
            jac=jac,
            bounds=s["bounds"],
            constraints=cs,
            options=s["options"].copy(),
        )
        residual = max(max(0, -min(c["fun"](sol.x))) if c["type"] == "ineq" else abs(c["fun"](sol.x)).max() for c in cs)

        def size(y):
            return np.linalg.norm(np.degrees(y[6:n]))

        if term == "none":
            err = abs(sol.x - xref).max()
            assert err == 0 and sol.success and residual < 1e-5, (
                row["pair"],
                phase,
                err,
                sol.message,
                sol.fun,
                s["result"]["fun"],
            )
            logged = xref
            xref = sol.x
            np.testing.assert_allclose(size(logged), float(row["proposed"]), atol=1e-6)
        results.append(
            dict(
                pair=row["pair"],
                phase=phase,
                time=row["time"],
                solve_id=row["solve_id"],
                removed=term,
                valid=int(sol.success and residual < 1e-5),
                residual=residual,
                replay_error=err,
                replay_cmd_error=size(xref - logged),
                replay_obj_error=abs(obj(logged) - s["result"]["fun"]) if term == "none" else None,
                base_deg=size(xref),
                without_deg=size(sol.x),
                reduction_deg=size(xref) - size(sol.x),
                vector_change_deg=size(xref - sol.x),
                target=row["T"],
                actual=row["F"],
                pred=row["P"],
                deficit=row["deficit"],
                cost=row[term] if term != "none" else row["objective"],
                without_pred=sol.x[n::3].sum(),
            )
        )
    return results


def task(pair):
    x = pickle.load(gzip.open(paths[pair] / "control.pkl.gz"))
    byid = {d["solve_end"] - 1: d for d in x["decisions"]}
    res = []
    for phase in ("lift", "hold"):
        if (pair, phase) not in picks:
            continue
        row = picks[pair, phase]
        i = int(row["solve_id"])
        res += run(x["solves"][i], byid[i]["problem"], row)
    return res


if __name__ == "__main__":
    pilot = "pilot" in sys.argv
    picks = {}
    for r in csv.DictReader(open((out.parent / "pilot_analysis" if pilot else out) / "decisions.csv")):
        if (r["group"], r["common"], r["stable"], r["accepted"]) != ("B", "1", "1", "1"):
            continue
        key = (r["pair"], r["phase"])

        def dist(v):
            return abs(float(v["time"]) - (4 if v["phase"] == "lift" else 6))

        if key not in picks or dist(r) < dist(picks[key]):
            picks[key] = r
    with get_context("fork").Pool(5) as pool:
        rows = [r for part in pool.map(task, sorted({k[0] for k in picks})) for r in part]
    print(len(picks), len(rows), max(r["replay_error"] for r in rows), sum(1 - r["valid"] for r in rows))
    with open((out.parent / "pilot_analysis" if pilot else out) / "offline.csv", "w") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
