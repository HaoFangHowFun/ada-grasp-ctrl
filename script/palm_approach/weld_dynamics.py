"""Offline numerical diagnostics from recorded dynamics and the original kinematic model."""

import numpy as np
import mujoco as mj
from .weld_analysis import table
from .weld_scene import RUN, BY_ID, FrozenScene, read, ARM
from ada_grasp_ctrl.motion_planning.palm_approach import DT


def metrics(r: dict) -> dict:
    """Record joint and wrist extrema without advancing physics."""
    key = r["candidate"] + "_100"
    scene = FrozenScene(BY_ID[key])
    m = scene.sim.model
    d = mj.MjData(m)
    h = int(r["frames"])
    with np.load(RUN / "trials" / key / "replay.npz") as z:
        err = z["error"][:h]
        q = z["qpos"][:h]
        v = z["qvel"][:h, ARM]
        tau = z["eq_force"][1:h]
        ctrl = z["arm_force"]
        t = z["time_s"] - z["time_s"][0]
        assert np.all(np.isfinite(tau)) and np.all(np.isfinite(v))
        acc = np.diff(v, axis=0) / np.diff(t[:h])[:, None]
        out = dict(
            path_id=r["candidate"],
            max_dv_dt_rad_s2=abs(acc).max(),
            max_jerk_fd_rad_s3=abs(np.diff(acc, axis=0)).max() / DT,
            peak_weld_linear_multiplier=np.linalg.norm(tau[:, :3], axis=1).max(),
            peak_weld_rotational_multiplier=np.linalg.norm(tau[:, 3:], axis=1).max(),
            weld_arm_actuator_Nm=abs(ctrl[1:h]).max(),
            pd_arm_actuator_Nm=abs(ctrl[h:]).max(),
            max_angular_step_deg=np.degrees(np.linalg.norm(z["angular"][1:h], axis=1)).max() * DT,
            peak_qvel_step_dps=np.degrees(abs(np.diff(v, axis=0)).max()),
        )
    for k, unit in [(2, "deg"), (8, "dps")]:
        y = abs(err[:, k : k + 6])
        i, j = np.unravel_index(np.argmax(y), y.shape)
        d.qpos[:] = q[i]
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        J = np.empty((6, m.nv))
        mj.mj_jacBody(m, d, J[:3], J[3:], m.body("right_hand_flange").id)
        for name, val in dict(
            axis=f"J{j + 1}",
            error=y.max(),
            time_s=t[i],
            wrist_mm=err[i, 0],
            wrist_deg=err[i, 1],
            J5_deg=np.degrees(q[i, 32]),
            jac_condition_m_rad=np.linalg.cond(J[:, ARM]),
        ).items():
            out[unit + "_" + name] = val
    return out


if __name__ == "__main__":
    rows = [metrics(r) for r in read(RUN / "verified.json")]
    table("dynamics_50.csv", rows)
    print(max(rows, key=lambda r: r["deg_error"]))
    for k in [
        "max_dv_dt_rad_s2",
        "max_jerk_fd_rad_s3",
        "peak_weld_linear_multiplier",
        "peak_qvel_step_dps",
        "deg_jac_condition_m_rad",
    ]:
        v = [r[k] for r in rows]
        print(k, np.percentile(v, [50, 95, 100]), rows[np.argmax(v)]["path_id"])
