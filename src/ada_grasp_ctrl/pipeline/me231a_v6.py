"""Opt-in alignment experiment for the simplified placement simulator."""

import numpy as np

from .me231a_v4 import DIGITS, configure_trial

ROWS = ("N3", "N10", "H3", "H10", "L")


def configure(trial: object, row: str) -> None:
    """Use B1 as the unchanged base for both phases and the existing solve audit."""
    configure_trial(trial, "B1")
    limit = 0.0 if row == "L" else 0.06 if row.endswith("3") else np.deg2rad(10.0)
    trial.options.update(dt_s=trial.meta["dt_s"], v6=row, align_s=1.0, rp_limit_rad=limit)
    trial.meta.update(v6=row, active_hold=not row.startswith("N"))


def latch(executor: object, nominal: np.ndarray) -> None:
    """Freeze at the first confirmed integration sample before the next forward pass."""
    t = executor.trial
    if "support_s" in t.meta:
        return
    sim = t.sim
    now = float(sim.data.time)
    t.frozen = nominal[t.block].copy()
    held = sim.targets[t.block].copy()
    executor.mpc_held = held[6:].copy()
    # Stop interpolation of the outstanding descent command until the regular 10 Hz tick.
    executor.mpc_target = None
    for track in t.tracks:
        track.pending.clear()
        track.gamma, track.until, track.retained = 1.2, 0.0, 0.0
    address = sim.model.jnt_qposadr[sim.model.body(t.obj).jntadr[0]]
    t.meta.update(
        support_s=now,
        g0_n=t.grip,
        q_hold=held[6:].tolist(),
        hand_fz_n=sum(float(c["contact_frame"][2] @ c["contact_force"][:3]) for c in t.last),
        table_fz_n=t.table,
        nominal_wrist=sim.robot.fk(nominal, t.side).tolist(),
        measured_wrist=sim.robot.fk(sim.configuration(), t.side).tolist(),
        mug_qpos=sim.data.qpos[address : address + 7].tolist(),
    )
    if t.meta["active_hold"]:
        t.initial_grip = t.grip
        t.meta.update(grip_latch_n=t.grip, grip_latch_elapsed_s=0.0)


def schedule(trial: object, elapsed: float) -> tuple[float, dict]:
    """Use a single elapsed-time fraction for the floor, fingers and normal target."""
    opts = trial.options
    ramp = elapsed >= opts["align_s"] - 1e-9
    a = float(np.clip((elapsed - opts["align_s"]) / opts["ramp_s"], 0, 1))
    if ramp:
        trial.meta.setdefault("first_ramp_elapsed_s", elapsed)
    if a >= 1 - 1e-9:
        a = 1.0
        trial.meta.setdefault("first_zero_elapsed_s", elapsed)
    return a, dict(opts, v4="B1" if ramp else "B4")


def capture(trial: object, info: dict) -> dict:
    """Add measured digit forces and last issued predictions to the 4 ms trace."""
    forces = np.zeros((len(DIGITS), 2))
    for c in trial.last:
        digit = c["body1_name"].split("_")[1]
        forces[DIGITS.index(digit) if digit in DIGITS else -1] += [c["normal_force"], c["track"].shear]
    return dict(
        normal_n=forces[:, 0],
        shear_n=forces[:, 1],
        contact_count=len(trial.last),
        g0_n=trial.meta.get("g0_n", np.nan),
        predicted_n=info.get("predicted_grip", np.nan),
        floor_n=info.get("fmin", np.nan),
    )


def wrist_bounds(adapter: object, frame: str, q: np.ndarray, ref: np.ndarray, options: dict) -> dict:
    """Constrain world FK at every interpolated command in addition to the linear MPC bounds.

    Args:
        adapter: Active hand and arm kinematics with LOCAL_WORLD_ALIGNED Jacobians.
        frame: Wrist flange.
        q: Last applied command.
        ref: Frozen nominal arm with the current finger reference.
        options: Trial bounds and integration step in seconds.

    Returns:
        SLSQP inequality and analytic derivative with respect to the single increment.
    """
    from scipy.spatial.transform import Rotation

    adapter.compute_fk_a(ref)
    base = adapter.get_frame_pose(frame).copy()
    fractions = np.minimum(1.0, np.arange(1, round(0.1 / options["dt_s"]) + 1) * options["dt_s"] / 0.1)
    rp = options["rp_limit_rad"]
    # Locked axes are equality constraints in the original Jacobian coordinates.
    limits = np.array([options["z_limit_m"], rp, rp] if rp else [options["z_limit_m"]])
    count = len(limits)

    def evaluate(u: np.ndarray, derivative: bool) -> np.ndarray:
        rows = []
        for a in fractions:
            adapter.compute_jaco_a(q + a * u)
            pose = adapter.get_frame_pose(frame)
            rot = Rotation.from_matrix(pose[:3, :3] @ base[:3, :3].T).as_rotvec()
            if not derivative:
                delta = np.array([pose[2, 3] - base[2, 3], *rot[:2]])[:count]
                rows.extend((limits + delta, limits - delta))
                continue
            # Inverse SO(3) left Jacobian maps world angular velocity to d(log R).
            x, y, z = rot
            skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            theta = np.linalg.norm(rot)
            factor = 1 / 12 if theta < 1e-5 else (1 - theta / 2 / np.tan(theta / 2)) / theta**2
            inv = np.eye(3) - 0.5 * skew + factor * skew @ skew
            jac = adapter.get_frame_jaco(frame)
            slope = a * np.vstack((jac[2], (inv @ jac[3:])[:2]))[:count]
            rows.extend((slope, -slope))
        return np.concatenate(rows)

    return dict(type="ineq", fun=lambda u: evaluate(u, False), jac=lambda u: evaluate(u, True))
