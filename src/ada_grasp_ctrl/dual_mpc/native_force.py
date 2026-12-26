"""Joint command and contact-force optimization for WR-REF-NATIVE."""

import numpy as np
from .load_adaptive import grasp_map
from .optimization import friction_cone_jacobian, friction_cone_slack


def joint_solve(
    ctrl: object,
    qd: np.ndarray,
    q: np.ndarray,
    contacts: list,
    com: np.ndarray | None,
    ref: np.ndarray,
    current: np.ndarray,
    previous: np.ndarray,
    phase: str,
    floor: float,
    options: dict,
) -> tuple:
    """Use contact-centred N cm in S2 and a transported COM map in carry."""
    carry = phase in ("lift", "hold")
    stage = 3 if carry else 2
    model = ctrl._prepare_control_problem(
        stage=stage,
        dt=0.1,
        current_qpos_a=qd,
        current_qpos_f=q,
        target_qpos_f=ref,
        contacts=contacts,
        hand_only=not carry,
    )
    B, f = model.stiffness_jacobian, model.contact_forces
    n, k = len(qd), len(f)
    b = np.zeros_like(qd)
    adapter = ctrl.robot_adaptor
    frame = ctrl.robot.hand.base_name.split("_")[0] + "_hand_flange"
    adapter.compute_jaco_a(qd)
    J = adapter.get_frame_jaco(frame)[:, :6]
    if carry:
        b[:6] = ref[:6] - current[:6]
        adapter.compute_fk_a(current)
        origin = adapter.get_frame_pose(frame)[:3, :3].copy()
        adapter.compute_fk_a(ref)
        rot = adapter.get_frame_pose(frame)[:3, :3] @ origin.T
        G = grasp_map(contacts, com, rot)
        G[3:] *= 100
    else:
        G = ctrl.compute_grasp_matrix(contacts) if contacts else np.empty((6, 0))
    W = np.array([1.0, 1.0, float(not carry), 1.0, 1.0, 1.0])
    pose = np.array([500.0, 500.0, 500.0, 10.0, 10.0, 10.0])
    mask = model.contact_jacobian.any(axis=0)
    R = np.diag(np.where(mask, 100.0, 1.0))
    Q = np.eye(n)
    Q[:6, :6] = J.T @ (pose[:, None] * J)
    Q[6:, 6:] = np.diag((~mask[6:]) * (0.01 if carry else 1.0))
    jn = model.contact_jacobian[::3, 6:].copy()
    e = qd - ref
    wf = float(carry)
    mu = ctrl.mu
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
    lo, hi = model.joint_limits - qd
    lower = np.maximum(lo, -model.max_delta_qpos)
    upper = np.minimum(hi, model.max_delta_qpos)
    seed = b.copy()
    seed[:6] = -e[:6]
    H = G.T @ (W[:, None] * G)
    H[::3, ::3] += 0.01 * (jn @ jn.T)

    def split(x: np.ndarray) -> tuple:
        u, h = x[:n], x[n:]
        r = h - f - B @ (u - b)
        r[::3] = 0.0
        return u, h, r, max(0.0, floor - h[::3].sum())

    def obj(x: np.ndarray) -> float:
        u, h, r, d = split(x)
        a, v = e + u, u - previous
        return float(a @ Q @ a + u @ R @ u + 10 * (v @ v) + h @ H @ h + 0.1 * (r @ r) + wf * d * d)

    def jac(x: np.ndarray) -> np.ndarray:
        u, h, r, d = split(x)
        gh = 2 * (H @ h) + 0.2 * r
        gh[::3] -= 2 * wf * d
        return np.concatenate([2 * (Q @ (e + u) + R @ u) + 20 * (u - previous) - 0.2 * (B.T @ r), gh])

    result = ctrl._solve_control_problem(
        solver_name="load_adaptive",
        stage=stage,
        objective=obj,
        jacobian=jac,
        constraints=cs,
        bounds=list(zip(lower, upper)) + [(None, None)] * k,
        initial_variables=np.r_[np.clip(seed, lower, upper), f],
        joint_limit_constraint=lambda x: np.r_[x[:n] - lo, hi - x[:n]],
        current_qpos_a=qd.copy(),
        current_contact_forces=f.copy(),
        num_dof=n,
        print_details=False,
    )
    valid = ctrl.r_data["solver_diagnostics"][-1]["accepted"] and contacts
    return result, dict(
        fmin=floor,
        measured=f,
        predicted_wrench=G @ result["cf"] if valid else None,
        wrench_origin="COM" if carry else "centroid",
        W=W,
        B_arm_norm=np.linalg.norm(B[:, :6]),
        velocity_weights=np.diag(R),
        position_weights=np.diag(Q),
        grip_weight=wf,
    )
