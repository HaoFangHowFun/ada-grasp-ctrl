"""Opt-in Adaptive A–G problems, with torques in N cm only in the world wrench."""

from dataclasses import dataclass
import numpy as np
from ada_grasp_ctrl.dual_mpc import load_adaptive as la
from legacy import costs


def world_z(frames: np.ndarray, f: np.ndarray) -> float:
    return float(np.einsum("ik,ik->", np.asarray(frames).reshape(-1, 3, 3)[:, 2], f.reshape(-1, 3)))


def carry(group: str, fz: float, gamma: float, shear: np.ndarray, required: np.ndarray, mu: float) -> tuple:
    if group in "ABCD":
        return ">=", max(5.0, float(np.sum(required))), shear * 1.2 / mu
    if group == "E":
        return ">=", max(5.0, gamma * abs(fz) / mu), np.zeros_like(shear)
    return "=", {"F": 5.0, "G": 15.0}[group], np.zeros_like(shear)


@dataclass
class State:
    stage: int = 1
    desired: float = 0.2
    gamma: float = 1.2
    last: int = -1
    info: dict | None = None

    def ramp(
        self,
        index: int,
        length: int,
        ns: int,
        metric: float,
        obs: float,
        has: bool,
        after: bool = True,
        free: bool = True,
    ) -> dict:
        if self.last == index:
            return self.info
        prev, old = self.desired, self.stage
        reason = (
            "balance" if has and metric < 0.2 else "path" if after and index > length else "free" if free else "keep"
        )
        if reason in ("balance", "path"):
            self.stage = 2
        elif free:
            self.stage = 1
        inc = 5.0 / ns
        self.desired = max(0.2, obs - inc) if self.stage == 1 else min(5.2, max(obs, prev) + inc)
        self.last = index
        self.info = dict(
            stage=self.stage,
            reason=reason,
            back=old > self.stage,
            desired=self.desired,
            previous_d=prev,
            ns=ns,
            inc=inc,
            index=index,
            metric=metric,
            obs=obs,
            mode=("<=" if self.stage == 1 else "=") if has else None,
        )
        return self.info

    def consume(self, tracks: list, now: float, active: bool) -> dict:
        events = [e for t in tracks for e in t.pending]
        old = self.gamma
        if events and active:
            self.gamma = min(2.0, round(self.gamma + 0.2, 1))
        for e in events:
            e.update(seen_s=now, action_s=now if active else None, gamma=self.gamma if active else None)
        for t in tracks:
            t.pending.clear()
        return dict(
            hand_gamma=self.gamma if active else None,
            raised_gamma=self.gamma > old,
            cap_hit=bool(active and events and old == 2.0),
            valid_events=[e["track"] for e in events],
        )


def convert(z: dict, legacy: bool = False) -> None:
    z["G"] = z["G"].copy()
    z["G"][3:] *= 100
    sq = z["phase"] in ("squeeze", "grasp")
    if legacy:
        z["W"] = z["W"].copy()
        z["W"][3:] /= 10000
    else:
        z["W"] = np.array([1.0, 1.0, float(sq), 1.0, 1.0, 1.0])


def build(z: dict, kind: str = "S2", mode: str = ">=") -> dict:
    """Build a problem for the original command solver, independent of trial metadata."""
    Q, e, G, W, B, f, b, prev, R, jn, qd, lo, hi, mu, minimum, total = [
        z[k] for k in "Q error G W B f b previous R jn qd lo hi mu minimum floor".split()
    ]
    n, k = len(qd), len(f)
    explicit = kind != "S0"
    dim = n + (k if explicit else 0)
    u0 = z["seed"][:n]
    seed = u0.copy()
    bounds = list(zip(z["lower"], z["upper"]))
    cs = []
    if not explicit:
        obj, jac = costs(Q, e, G, W, B, f, b, prev, R, jn)
        if k:
            cs.append(la.force_constraints(B, f, b, minimum, total, mu))
    else:
        seed = np.r_[u0, f + B @ (u0 - b) if kind == "S1m" else f]
        bounds += [(None, None)] * k
        soft = kind == "S2"
        H = G.T @ (W[:, None] * G)
        H[::3, ::3] += 0.01 * (jn @ jn.T)

        def zt(x):
            r = x[n:] - f - B @ (x[:n] - b)
            r[::3] = 0
            return r if soft else np.zeros_like(f)

        def obj(x):
            u, h = x[:n], x[n:]
            a, d, r = e + u, u - prev, zt(x)
            return float(a @ Q @ a + u @ R @ u + 0.1 * (d @ d) + h @ H @ h + 0.1 * (r @ r))

        def jac(x):
            u = x[:n]
            r = zt(x)
            return np.concatenate(
                [2 * (Q @ (e + u) + R @ u) + 0.2 * (u - prev) - 0.2 * (B.T @ r), 2 * (H @ x[n:]) + 0.2 * r]
            )

        if k:
            rows = slice(None, None, 3 if soft else 1)
            A = np.hstack([-B, np.eye(k)])[rows]
            cs.append(dict(type="eq", fun=lambda x: (x[n:] - f - B @ (x[:n] - b))[rows], jac=lambda x: A))
            eye = np.eye(k)
            sn = eye[::3]
            normal = np.pad(sn, ((0, 0), (n, 0)))

            def cone(x):
                return np.concatenate([x[n::3] - minimum, la.friction_cone_slack(x[n:], mu)])

            def cone_jac(x):
                return np.pad(np.vstack((sn, la.friction_cone_jacobian(x[n:], mu))), ((0, 0), (n, 0)))

            cs.append(dict(type="ineq", fun=cone, jac=cone_jac))
            if mode != "soft":
                cs.append(
                    dict(
                        type="eq" if mode == "=" else "ineq",
                        fun=lambda x: np.array([x[n::3].sum() - total]),
                        jac=lambda x: normal.sum(axis=0, keepdims=True),
                    )
                )
    if "C" in z:
        C, D, limits = z["C"], z["D"], z["limits"]
        cs.extend(
            [
                dict(type="eq", fun=lambda x: C @ (e + x[:n]), jac=lambda x: np.pad(C, ((0, 0), (0, dim - n)))),
                dict(
                    type="ineq",
                    fun=lambda x: np.tile(limits, 2) + D @ (e + x[:n]),
                    jac=lambda x: np.pad(D, ((0, 0), (0, dim - n))),
                ),
            ]
        )
    else:
        cs.append(dict(type="eq", fun=lambda x: (e + x[:n])[:6], jac=lambda x: np.eye(6, dim)))
    return dict(
        solver_name="load_adaptive",
        stage=2 if z["phase"] in ("grasp", "squeeze") else 3,
        objective=obj,
        jacobian=jac,
        constraints=cs,
        bounds=bounds,
        initial_variables=seed,
        joint_limit_constraint=lambda x: np.r_[x[:n] - lo, hi - x[:n]],
        current_qpos_a=qd.copy(),
        current_contact_forces=f.copy() if explicit else np.empty(0),
        num_dof=n,
        print_details=False,
    )
