"""Opt-in ME231A experiments and independent measurements. No control feedback from truth."""

import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation

DIGITS = ("thumb", "index", "middle", "ring", "pinky", "palm")
GAINS = dict(A0=(1, 1, 1, 1, 1), A1=(1.2, 1.2, 1.2, 1, 1), A2=(1.5, 1.5, 1.5, 1, 1), A3=(1.5, 1.5, 1.5, 1.2, 0.8))
WEIGHTS = dict(B0=(1, 1), B1=(1, 1), B2=(10, 1), B3=(100, 1), B4=(100, 0.1))


# B1 control settings are shared. Only the release gate and ramp vary.
RELEASE_CASES = {
    "C0": dict(release_n=1.0, dwell_s=0.0, ramp_s=1.0),
    "C1": dict(release_n=0.5, dwell_s=0.0, ramp_s=1.0),
    "C2": dict(release_n=1.0, dwell_s=0.2, ramp_s=1.0),
    "C3": dict(release_n=0.5, dwell_s=0.2, ramp_s=1.0),
    "C4": dict(release_n=1.0, dwell_s=0.0, ramp_s=1.5),
    "C5": dict(release_n=1.0, dwell_s=0.0, ramp_s=2.0),
}


def configure_trial(trial: object, row: str) -> None:
    """Set compiled gains once before ActiveRobot reads them for the new episode."""
    sim = trial.sim
    m = sim.model
    factors = dict(zip(DIGITS, GAINS.get(row, GAINS["A0"])))
    entries = []
    for name in sim.robot.joint_names[trial.block][6:]:
        j = m.joint(name)
        a = m.actuator(name + "_position")
        factor = factors[name.split("_")[1]]
        old = float(a.gainprm[0])
        kd = float(-a.biasprm[2])
        if a.trnid[0] != j.id or a.gear[0] != 1 or a.biasprm[1] != -old or a.biasprm[0] != 0:
            raise ValueError(f"Unexpected position servo for {name}")
        a.gainprm[0] *= factor
        a.biasprm[1] *= factor
        a.biasprm[2] *= np.sqrt(factor)
        entries.append(
            dict(
                joint=name,
                joint_id=j.id,
                actuator=a.id,
                gear=float(a.gear[0]),
                original_kp=old,
                original_kd=kd,
                factor=factor,
                kp=float(a.gainprm[0]),
                bias=a.biasprm[:3].tolist(),
                damping=float(m.dof_damping[j.dofadr[0]]),
                limit_rad=j.range.tolist(),
                ctrl_rad=a.ctrlrange.tolist(),
                force_nm=a.forcerange.tolist(),
                joint_force_nm=m.jnt_actfrcrange[j.id].tolist(),
            )
        )
    trial.meta.update(v4=row, gains=entries, dt_s=m.opt.timestep, digits=DIGITS)
    if row in RELEASE_CASES:
        trial.options.update(v4="B1", **RELEASE_CASES[row])
    else:
        trial.options.update(v4=row)


def verify_controller(trial: object, episode: object) -> None:
    """Check the realized controller after its standard clipping and inverse construction."""
    c = episode.runner.grasp_ctrl
    gains = trial.meta["gains"]
    if [x["joint"] for x in gains] != list(episode.names[6:]) or len(gains) != 22:
        raise ValueError("Unexpected active hand mapping")
    np.testing.assert_allclose(c.Kp[6:, 6:], np.diag([x["kp"] for x in gains]))
    np.testing.assert_allclose(c.Kp @ c.Kp_inv, np.eye(28), atol=1e-12)
    trial.meta.update(
        mpc_kp=c.Kp.diagonal().tolist(),
        mpc_inverse=c.Kp_inv.diagonal().tolist(),
        kp_clip=[c.parameters.kp_clip_min, c.parameters.kp_clip_max],
        contact_k=c.Ke_scalar,
    )


def world_contact(frame: np.ndarray, raw: np.ndarray, arm: np.ndarray, second: bool) -> tuple:
    """Return force, point moment and full moment on the mug in world axes."""
    f, couple = (raw.reshape(2, 3) @ frame.reshape(3, 3)) * (1 if second else -1)
    point = np.cross(arm, f)
    return f, point, point + couple


def moments(trial: object, locations: bool = False) -> dict:
    """Re-read the native constraints independently of the MPC contact adapter."""
    m, d = trial.sim.model, trial.sim.data
    com = d.xipos[trial.obj]
    sums = np.zeros((2, 3, 3))
    records = []
    for i, c in enumerate(d.contact):
        a, b = m.geom_bodyid[c.geom]
        if trial.obj not in (a, b):
            continue
        other = a if b == trial.obj else b
        if other in trial.adapter.hand_ids:
            group = 0
        elif trial.sim.body_labels[other] == "table":
            group = 1
        else:
            continue
        raw = np.empty(6)
        mj.mj_contactForce(m, d, i, raw)
        f, point, full = world_contact(c.frame, raw, c.pos - com, b == trial.obj)
        sums[group] += np.array([f, point, full])
        if locations:
            records.append(
                dict(
                    body=m.body(other).name,
                    geom=c.geom.tolist(),
                    mug_second=bool(b == trial.obj),
                    position_m=c.pos.tolist(),
                    force_n=f.tolist(),
                    couple_nm=(full - point).tolist(),
                )
            )
    result = dict(
        hand_nm=sums[0, 2],
        table_nm=sums[1, 2],
        hand_point_nm=sums[0, 1],
        table_point_nm=sums[1, 1],
        hand_n=sums[0, 0],
        table_n=sums[1, 0],
    )
    if locations:
        result.update(com_m=com.copy(), contacts=records)
    return result


def measurements(trial: object) -> dict:
    """Record post-step angles and last integration forces on the same clock as v3."""
    m, d = trial.sim.model, trial.sim.data
    row = dict(tilt_deg=trial.angle())
    if trial.options["v4"].startswith("B"):
        row.update(moments(trial))
        return row
    j = m.joint("right_pinky_CMC")
    v = j.dofadr[0]
    torques = np.empty(m.nv)
    for label, mask in (
        ("contact", d.efc_type >= int(mj.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)),
        ("limit", d.efc_type == int(mj.mjtConstraint.mjCNSTR_LIMIT_JOINT)),
    ):
        mj.mj_mulJacTVec(m, d, torques, np.where(mask, d.efc_force, 0.0))
        row[label + "_nm"] = torques[v]
    forces = np.zeros((6, 2))
    for c in trial.last:
        name = c["body1_name"].split("_")[1]
        k = DIGITS.index(name) if name in DIGITS else 5
        forces[k] += [c["normal_force"], c["contact_frame"][2] @ c["contact_force"][:3]]
    row.update(passive_nm=d.qfrc_passive[v], normal_n=forces[:, 0], vertical_n=forces[:, 1])
    return row


def add_fk(trial: object, frames: dict) -> None:
    """Compute world-aligned FK from exact recorded qpos, using a separate data buffer."""
    m = trial.sim.model
    data = mj.MjData(m)
    flange = data.body("right_hand_flange")
    obj = data.body("object")
    q = frames["qpos"]
    data.qpos[:] = q[0]
    if hasattr(trial, "frozen"):
        data.qpos[trial.sim.qpos[trial.block]] = trial.frozen
        trial.meta["frozen_rad"] = trial.frozen.tolist()
    mj.mj_kinematics(m, data)
    rot = flange.xmat.reshape(3, 3).copy()
    origin = flange.xpos.copy()
    trial.meta.update(reference_xyz_m=origin.tolist(), reference_rotation=rot.tolist())
    values = []
    for state in q:
        data.qpos[:] = state
        mj.mj_kinematics(m, data)
        delta = Rotation.from_matrix(flange.xmat.reshape(3, 3) @ rot.T).as_rotvec()
        tilt = np.degrees(np.arccos(np.clip(trial.normal @ obj.xmat.reshape(3, 3) @ trial.base, -1, 1)))
        values.append([*delta, flange.xpos[2] - origin[2], tilt, obj.xpos[2]])
    a = np.array(values)
    frames.update(wrist_rad=a[:, :3], wrist_z_m=a[:, 3], tilt_deg=a[:, 4], height_m=a[:, 5])


def audit_solve(
    u: np.ndarray,
    J: np.ndarray,
    Q: np.ndarray,
    pose: np.ndarray,
    error: np.ndarray,
    W: np.ndarray,
    G: np.ndarray,
    B: np.ndarray,
    f: np.ndarray,
    predicted: np.ndarray,
    previous: np.ndarray,
    R: np.ndarray,
    target: float | None,
    weight: float,
    objective: object,
    gradient: object,
    constraints: list,
    lower: np.ndarray,
    upper: np.ndarray,
    locked: bool,
) -> dict:
    """Measure the existing objective, moment slopes and small feasible wrist perturbations."""
    x = error + u
    wrist = J @ x[:6]
    wrench = G @ predicted
    A = G @ B
    cost = dict(
        wrist_rp=pose[3:5] @ wrist[3:5] ** 2,
        wrist_other=pose[[0, 1, 2, 5]] @ wrist[[0, 1, 2, 5]] ** 2,
        finger=x[6:] @ Q[6:, 6:] @ x[6:],
        increment=u @ R @ u,
        smooth=0.1 * np.sum((u - previous) ** 2),
        force=W[:3] @ wrench[:3] ** 2,
        mxy=W[3:5] @ wrench[3:5] ** 2,
        mz=W[5] * wrench[5] ** 2,
        grip=weight * (predicted[::3].sum() - target) ** 2 if target is not None else 0.0,
    )
    dirs = np.zeros((len(u), 2))
    dirs[:6] = np.linalg.solve(J, np.eye(6)[:, 3:5])
    slope = A[3:5] @ dirs
    feasible = []
    fd = []
    for v in dirs.T:
        step = 1e-7
        fd.append((objective(u + step * v) - objective(u - step * v)) / (2 * step))

        def valid(y: np.ndarray) -> bool:
            return bool(
                np.all(y >= lower - 1e-9)
                and np.all(y <= upper + 1e-9)
                and all(
                    np.max(np.abs(c["fun"](y))) <= 1e-7 if c["type"] == "eq" else np.min(c["fun"](y)) >= -1e-7
                    for c in constraints
                )
            )

        feasible.append([not locked and valid(u + sign * 1e-6 * v) for sign in (-1, 1)])
    return dict(
        J=J,
        pose_weights=pose,
        wrench_weights=W,
        measured_wrench=G @ f,
        cost=cost,
        objective=objective(u),
        wrist_slope_nm_rad=slope,
        feasible_pm=feasible,
        moment_grad=2 * (W[3:5] * wrench[3:5]) @ slope,
        tracking_grad=2 * pose[3:5] * wrist[3:5],
        objective_grad=gradient(u) @ dirs,
        fd_grad=fd,
        moment_arm=A[3:5, :6] @ u[:6],
        moment_fingers=A[3:5, 6:] @ u[6:],
    )
