"""Single-step contact MPC with exact elimination of the three-axis force model."""

from __future__ import annotations
import time
import numpy as np

from .optimization import friction_cone_jacobian, friction_cone_slack


def grasp_map(contacts: list[dict], com: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """World wrench in N and N m about the translated COM (common translation cancels)."""
    blocks = []
    for c in contacts:
        axes = rotation @ c["contact_frame"]
        arm = rotation @ (c["contact_pos"] - com)
        blocks.append(np.vstack((axes, np.cross(arm, axes.T).T)))
    return np.hstack(blocks) if blocks else np.empty((6, 0))


def force_constraints(
    B: np.ndarray, force: np.ndarray, b: np.ndarray, minimum: np.ndarray, floor: float, mu: float
) -> dict:
    """Use independent measured-load and predicted cone constraints."""

    def slack(u: np.ndarray) -> np.ndarray:
        f = force + B @ (u - b)
        return np.r_[f[::3] - minimum, friction_cone_slack(f, mu), f[::3].sum() - floor]

    def jac(u: np.ndarray) -> np.ndarray:
        f = force + B @ (u - b)
        return np.vstack((B[::3], friction_cone_jacobian(f, mu) @ B, B[::3].sum(axis=0)))

    return dict(type="ineq", fun=slack, jac=jac)


def quadratic(
    Q: np.ndarray,
    error: np.ndarray,
    G: np.ndarray,
    W: np.ndarray,
    B: np.ndarray,
    f: np.ndarray,
    b: np.ndarray,
    previous: np.ndarray,
    R: np.ndarray,
    grip_target: float | None = None,
    grip_weight: float = 0.0,
) -> tuple:
    """Assemble the constant Hessian once for the linearized single-step problem."""
    A = G @ B
    w = G @ (f - B @ b)
    H = Q + A.T @ (W[:, None] * A) + R + 0.1 * np.eye(len(error))
    g = Q @ error + A.T @ (W * w) - 0.1 * previous
    const = error @ Q @ error + w @ (W * w) + 0.1 * (previous @ previous)
    if grip_target is not None:
        slope = B[::3].sum(axis=0)
        offset = f[::3].sum() - slope @ b - grip_target
        H += grip_weight * np.outer(slope, slope)
        g += grip_weight * offset * slope
        const += grip_weight * offset**2
    return lambda u: float(u @ H @ u + 2 * g @ u + const), lambda u: 2 * (H @ u + g)


def solve(
    ctrl: object,
    qd: np.ndarray,
    q: np.ndarray,
    contacts: list[dict],
    com: np.ndarray,
    ref: np.ndarray,
    current: np.ndarray,
    previous: np.ndarray,
    phase: str,
    floor: float,
    minimum: np.ndarray,
    options: dict,
    lock_rp: bool,
    *,
    grip_target: float | None = None,
    grip_weight: float = 0.0,
    finger_factor: float = 1.0,
) -> tuple[np.ndarray, dict]:
    """Solve with the native stiffness, SLSQP validation and failure policy."""
    started = time.monotonic()
    release = phase == "release_1"
    loading = phase == "lift"
    squeeze = phase == "squeeze"
    stage = 4 if release else 2 if squeeze else 3
    model = ctrl._prepare_control_problem(
        stage=stage, dt=0.1, current_qpos_a=qd, current_qpos_f=q, target_qpos_f=ref, contacts=contacts
    )
    B, f = model.stiffness_jacobian, model.contact_forces
    b = np.zeros_like(qd)
    adapter = ctrl.robot_adaptor
    frame = ctrl.robot.hand.base_name.split("_")[0] + "_hand_flange"
    adapter.compute_jaco_a(qd)
    J = adapter.get_frame_jaco(frame)[:, :6]
    rot = np.eye(3)
    if not (release or squeeze):
        b[:6] = ref[:6] - current[:6]
        adapter.compute_fk_a(current)
        origin = adapter.get_frame_pose(frame)[:3, :3].copy()
        adapter.compute_fk_a(ref)
        rot = adapter.get_frame_pose(frame)[:3, :3] @ origin.T
    G = grasp_map(contacts, com, rot)
    W = (0.0005 if squeeze else 0.002 if release else 0.00002) * np.array(
        [1.0, 1.0, float(squeeze or release), 400.0, 400.0, 400.0]
    )
    pose = np.array([500.0, 500.0, 500.0, 10.0, 10.0, 10.0])
    if release:
        pose[3:5] *= 0.05
        W[3:5] *= 10
        if options.get("v4", "").startswith("B"):
            from ada_grasp_ctrl.pipeline.me231a_v4 import WEIGHTS

            moment_scale, tracking_scale = WEIGHTS[options["v4"]]
            W[3:5] *= moment_scale
            pose[3:5] *= tracking_scale
    Q = np.eye(len(qd))
    if not (release or squeeze):
        Q[6:, 6:] *= 0.01
    Q[:6, :6] = J.T @ (pose[:, None] * J)
    error = qd - ref
    R = np.eye(len(qd))
    if not (release or squeeze):
        # Scale finger increments by their local shear sensitivity, excluding rigid arm transport.
        tangent = B.reshape(-1, 3, len(qd))[:, 1:, 6:].reshape(-1, 22)
        R[6:, 6:] += 0.01 * (tangent.T @ tangent)
    if release:
        Q[6:, 6:] *= finger_factor
    objective, gradient = quadratic(Q, error, G, W, B, f, b, previous, R, grip_target, grip_weight)
    constraints = []
    if contacts:
        constraints.append(force_constraints(B, f, b, minimum, floor, ctrl.mu))
    if loading or release:
        free = [2, 3, 4] if release and not lock_rp else [2]
        limits = np.array([0.0, 0.0, options["z_limit_m"], options["rp_limit_rad"], options["rp_limit_rad"], 0.0])[free]
        fixed = np.delete(J, free, axis=0)
        moving = J[free]
        C = np.pad(fixed, ((0, 0), (0, 22)))
        D = np.pad(np.vstack((moving, -moving)), ((0, 0), (0, 22)))
        constraints.extend(
            [
                dict(type="eq", fun=lambda u: C @ (error + u), jac=lambda u: C),
                dict(type="ineq", fun=lambda u: np.tile(limits, 2) + D @ (error + u), jac=lambda u: D),
            ]
        )
    else:
        constraints.append(dict(type="eq", fun=lambda u: (error + u)[:6], jac=lambda u: np.eye(6, len(qd))))
    if release and "v6" in options:
        from ada_grasp_ctrl.pipeline.me231a_v6 import wrist_bounds

        constraints.append(wrist_bounds(adapter, frame, qd, ref, options))
    lo, hi = model.joint_limits - qd
    lower = np.maximum(lo, -model.max_delta_qpos)
    upper = np.minimum(hi, model.max_delta_qpos)
    seed = b.copy()
    seed[:6] = -error[:6]
    # f_next is eliminated, so the only decision variables passed to the shared solver are increments.
    result = ctrl._solve_control_problem(
        solver_name="load_adaptive",
        stage=stage,
        objective=objective,
        jacobian=gradient,
        constraints=constraints,
        bounds=list(zip(lower, upper)),
        initial_variables=np.clip(seed, lower, upper),
        joint_limit_constraint=lambda u: np.r_[u - lo, hi - u],
        current_qpos_a=qd,
        current_contact_forces=np.empty(0),
        num_dof=len(qd),
        print_details=False,
    )
    u = result["dq_a"]
    predicted = f + B @ (u - b)
    diagnostics = dict(
        phase=phase,
        t_ctrl_opt=time.monotonic() - started,
        solver=ctrl.r_data["solver_diagnostics"][-1],
        fmin=floor,
        minimum=minimum,
        measured=f,
        predicted=predicted,
        b=b,
        previous_increment=previous,
        nominal_reference=ref,
        wrist_error=J @ (error + u)[:6],
        predicted_wrench=G @ predicted,
        tracks=[c["track"].key for c in contacts],
    )
    if grip_target is not None:
        diagnostics.update(
            grip_target=grip_target,
            grip_weight=grip_weight,
            finger_factor=finger_factor,
            predicted_grip=predicted[::3].sum(),
            finger_error_rad=np.linalg.norm((error + u)[6:]),
        )
    if release and options.get("v4", "").startswith("B"):
        from ada_grasp_ctrl.pipeline.me231a_v4 import audit_solve

        diagnostics["audit"] = audit_solve(
            u,
            J,
            Q,
            pose,
            error,
            W,
            G,
            B,
            f,
            predicted,
            previous,
            R,
            grip_target,
            grip_weight,
            objective,
            gradient,
            constraints,
            lower,
            upper,
            lock_rp,
        )
    return result["q_a"], diagnostics
