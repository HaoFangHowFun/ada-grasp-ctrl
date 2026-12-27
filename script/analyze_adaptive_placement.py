"""Extract measured geometry and plot one Adaptive Placement replay without stepping."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull


def vertices(model: mj.MjModel, obj: int) -> np.ndarray:
    """Collect collision vertices in the object's local coordinates."""
    points = []
    for g in np.flatnonzero((model.geom_bodyid == obj) & (model.geom_contype != 0)):
        mesh = model.geom_dataid[g]
        if mesh < 0:
            raise ValueError("Expected the mug's collision meshes")
        start = model.mesh_vertadr[mesh]
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, model.geom_quat[g])
        points.append(
            model.mesh_vert[start : start + model.mesh_vertnum[mesh]] @ rot.reshape(3, 3).T + model.geom_pos[g]
        )
    cloud = np.vstack(points)
    return cloud[ConvexHull(cloud).vertices]


def geometry(model: mj.MjModel, frames: dict) -> dict:
    """Compute signed normal gaps, palm-relative drift and flange Z at every saved state."""
    d = mj.MjData(model)
    mj.mj_forward(model, d)
    obj = model.body("object").id
    hand = model.body("right_hand_C_MC").id
    wrist = model.body("right_hand_flange").id
    table = model.geom("simulation_table_surface").id
    normal = d.geom_xmat[table].reshape(3, 3)[:, 2].copy()
    origin = d.geom_xpos[table] + normal * model.geom_size[table, 2]
    cloud = vertices(model, obj)
    ref = np.flatnonzero(frames["phase"] == "lift")[0] - 1
    rows = []
    for i, q in enumerate(frames["qpos"]):
        d.qpos[:] = q
        mj.mj_kinematics(model, d)
        rotation = d.xmat[obj].reshape(3, 3)
        palm = d.xmat[hand].reshape(3, 3).T
        gap = (d.xpos[obj] - origin) @ normal + (cloud @ (rotation.T @ normal)).min()
        link = palm @ (d.xpos[obj] - d.xpos[hand])
        relative = palm @ rotation
        if i == ref:
            p0, r0 = link, relative
        z = [d.xpos[wrist, 2]]
        for name in ("nominal", "command"):
            d.qpos[:56] = frames[name][i]
            mj.mj_kinematics(model, d)
            z.append(d.xpos[wrist, 2])
        rows.append((gap, link, relative, z))
    dp = 1000 * (np.array([r[1] for r in rows]) - p0)
    dr = Rotation.from_matrix(np.array([r[2] for r in rows]) @ r0.T).as_rotvec(degrees=True)
    z = 1000 * np.array([r[3] for r in rows])
    return dict(
        gap_mm=1000 * np.array([r[0] for r in rows]),
        actual_mm=z[:, 0],
        nominal_mm=z[:, 1],
        command_mm=z[:, 2],
        **{f"palm_d{axis}_mm": dp[:, i] for i, axis in enumerate("xyz")},
        **{f"palm_r{axis}_deg": dr[:, i] for i, axis in enumerate("xyz")},
        drift_mm=np.linalg.norm(dp, axis=1),
        drift_deg=np.linalg.norm(dr, axis=1),
    )


def analyze(run: Path) -> None:
    """Write time-aligned CSV and a four-panel figure alongside the source replay."""
    model = mj.MjModel.from_binary_path(str(run / "scene.mjb"))
    report = json.loads((run / "execution_report.json").read_text())
    ids = [model.actuator(f"right_J{i}_position").id for i in range(1, 7)]
    kp = model.actuator_gainprm[ids, 0]
    np.testing.assert_allclose(kp, [500, 500, 500, 1000, 1000, 200])
    np.testing.assert_allclose(-model.actuator_biasprm[ids, 1], kp)
    np.testing.assert_allclose(-model.actuator_biasprm[ids, 2], [75, 75, 70, 60, 60, 26.8328])
    np.testing.assert_allclose(report["experiment"]["mpc_kp"][:6], kp)
    keys = (
        "time_s phase grip_target grip hand_fz slip_n sliding slips hand_contacts "
        "tilt_deg table_contacts table_fz support solver_status"
    )
    with np.load(run / "replay.npz") as a:
        data = {k: a[k] for k in keys.split()}
        data.update(geometry(model, dict(a)))
    with (run / "trace.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(data)
        writer.writerows(zip(*data.values(), strict=True))
    t = data["time_s"]
    fig, axes = plt.subplots(4, 1, figsize=(13, 9), sharex=True)
    fig.subplots_adjust(top=0.86, left=0.09, right=0.97, hspace=0.19)
    fig.text(0.09, 0.94, "Adaptive Placement   /   Round 1", size=19, weight="bold", color="#193251")
    fig.text(
        0.09,
        0.901,
        f"400 g mug    +10°    |    250 Hz replay    |    {report.get('error') or report['status']}",
        size=12,
    )
    for j, ax in enumerate(axes):
        for i, event in enumerate(report["phase_events"]):
            x, y = event["start_s"], event.get("end_s", t[-1])
            ax.axvspan(x, y, color=("#ecf2f6", "#fbf5ec")[i % 2], zorder=0)
            if not j and y - x > 0.5:
                ax.text(
                    (x + y) / 2,
                    1.03,
                    event["phase"].replace("place", "descent"),
                    ha="center",
                    transform=ax.get_xaxis_transform(),
                )
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dce2e7")
        ax.set_ylabel(["Grip (N)", "Object tilt (°)", "Table Fz (N)", "Wrist Z (mm)"][j])
        for k, key in enumerate(
            [["grip", "grip_target"], ["tilt_deg"], ["table_fz"], ["actual_mm", "nominal_mm", "command_mm"]][j]
        ):
            ax.plot(
                t,
                data[key],
                ["-", "--", ":"][k],
                color=["#126899", "#c8540c", "#4a268d"][k],
                lw=1.6,
                label=key.replace("_mm", "").replace("_", " "),
            )
        if j in (0, 3):
            ax.legend(loc="upper left", ncols=3, fontsize=9)
    axes[-1].set(xlim=(t[0], t[-1]), xlabel="Simulation time (s)")
    fig.savefig(run / "round1.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    analyze(parser.parse_args().run)
