"""Produce Round 2 event tables, wrenches and synchronized full and contact-window plots."""

import argparse
import csv
import json
from pathlib import Path

from analyze_adaptive_placement import geometry
import matplotlib.pyplot as plt
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


def events(a: dict) -> dict:
    """Return completed event indices only, including the pre-open integration sample."""
    ph = a["control_phase"]
    descent = np.isin(ph, ["place", "slow_descent"])
    result = {}

    def edge(key: str, mask: np.ndarray, last: bool = False, offset: int = 0) -> None:
        indices = np.flatnonzero(mask)
        if len(indices):
            result[key] = int(indices[-1 if last else 0]) + offset

    edge("Slow start", ph == "slow_descent", offset=-1)
    edge("Contact", descent & (a["table_contacts"] > 0))
    edge("Above threshold", descent & (a["table_fz"] > 0.2))
    edge("Confirmed", descent & a["support"])
    if "unloading" in ph:
        edge("Aligned", ph == "alignment", True)
        ramp_end = a["time_s"][result["Aligned"]] + 1
        edge("Ramp end", (ph == "unloading") & (a["time_s"] >= ramp_end - 1e-8))
    edge("Pre-open", ph == "release_2", offset=-1)
    edge("Open", ph == "post_release_observation", offset=-1)
    if "Open" in result:
        edge("Open + 2 s", a["time_s"] >= a["time_s"][result["Open"]] + 2 - 1e-8)
    return result


def plot(run: Path, d: dict, marks: dict, start: float, zoom: bool) -> None:
    """Use phase boundaries at the previous interval end and mark the first contact."""
    t = d["time_s"]
    idx = t >= start - 1e-9
    ph = d["control_phase"]
    edges = np.r_[0, np.flatnonzero(ph[1:] != ph[:-1]) + 1, len(ph)]
    labels = dict(
        place="Descent",
        slow_descent="Slow",
        alignment="Align",
        unloading="Unload",
        release_2="Release",
        post_release_observation="Observe",
    )
    panels = [
        ("Grip (N)", [("grip_target", "Target"), ("grip", "Measured")]),
        ("Vertical force (N)", [("hand_fz", "Hand"), ("table_fz", "Table")]),
        ("Mug tilt (°)", [("tilt_deg", "Tilt")]),
        ("Wrist Z (mm)", [("nominal_mm", "Nominal"), ("command_mm", "Command"), ("actual_mm", "Measured")]),
        ("Wrist Δ (°)", [("roll", "Roll"), ("pitch", "Pitch")]),
        ("COM torque (N·m)", [("hand_torque", "Hand magnitude"), ("table_torque", "Table magnitude")]),
    ]
    fig, axes = plt.subplots(6, 1, figsize=(14, 12), sharex=True)
    fig.subplots_adjust(left=0.10, right=0.975, top=0.865, bottom=0.055, hspace=0.17)
    fig.text(0.10, 0.953, "Adaptive Placement    /    Slow Descent", size=21, weight="bold", color="#143353")
    fig.text(
        0.10,
        0.917,
        ("Contact window" if zoom else "Full run")
        + "    ·    400 g mug    /    +10°    /    250 Hz    |    Red line: first contact during descent",
        size=12,
    )
    for j, (ax, (title, lines)) in enumerate(zip(axes, panels)):
        for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
            x, y = max(start, t[max(lo - 1, 0)]), t[hi - 1]
            if y <= x:
                continue
            ax.axvspan(x, y, color=["#eaf3f5", "#fbf3e6"][i % 2], zorder=0)
            ax.axvline(x, color="#92a7b5", lw=0.7)
            if not j and (y - x) / (t[-1] - start) > 0.019:
                ax.text(
                    (x + y) / 2,
                    1.05,
                    labels.get(ph[lo], ph[lo].title()),
                    ha="center",
                    fontsize=9,
                    transform=ax.get_xaxis_transform(),
                )
        if "Contact" in marks:
            ax.axvline(t[marks["Contact"]], ls=":", color="#c5334b", lw=1.5)
        ax.grid(axis="y", color="#cfdbe2", alpha=0.8)
        ax.spines[:].set_visible(False)
        ax.set_ylabel(title)
        for k, (key, label) in enumerate(lines):
            ax.plot(
                t[idx],
                d[key][idx],
                ["--", "-", ":"][k] if len(lines) > 1 else "-",
                color=["#165b8d", "#cf5810", "#7137a3"][k],
                lw=1.65,
                label=label,
            )
        if len(lines) > 1:
            ax.legend(loc="upper right", ncols=len(lines), fontsize=8)
        ax.margins(y=0.18)
    axes[-1].set(xlim=(start, t[-1]), xlabel="Simulation time (s)")
    fig.savefig(run / ("contact.png" if zoom else "full.png"), dpi=150)
    plt.close(fig)


def analyze(run: Path) -> None:
    """Read recorded forces; use kinematics only for geometry and wrist corrections."""
    with np.load(run / "replay.npz") as raw:
        a = dict(raw)
    model = mj.MjModel.from_binary_path(str(run / "scene.mjb"))
    exp = json.loads((run / "replay.json").read_text())["experiment"]
    marks = events(a)
    keys = (
        "time_s control_phase grip_target grip hand_fz table_fz slip_n sliding slips hand_contacts tilt_deg "
        "table_contacts support support_ms solver_status extra_mm interrupted paused table_points"
    )
    data = {k: a[k] for k in keys.split()}
    data.update(geometry(model, a))
    data["roll"], data["pitch"] = np.degrees(a["wrist_rad"][:, :2]).T
    origin = np.array(exp["reference_rotation"])
    buffer = mj.MjData(model)
    command = []
    for q in a["command"]:
        buffer.qpos[:56] = q
        mj.mj_kinematics(model, buffer)
        command.append(buffer.body("right_hand_flange").xmat.reshape(3, 3).copy())
    data["command_roll"], data["command_pitch"] = (
        Rotation.from_matrix(np.array(command) @ origin.T).as_rotvec(degrees=True)[:, :2].T
    )
    for side in ("hand", "table"):
        for unit in ("n", "nm"):
            key = f"{side}_{unit}"
            for axis, column in zip("xyz", a[key].T):
                data[key + "_" + axis] = column
        data[side + "_torque"] = np.linalg.norm(a[side + "_nm"], axis=1)
    for name, rows in [("trace", enumerate(range(len(a["time_s"])))), ("milestones", marks.items())]:
        with (run / (name + ".csv")).open("w", newline="") as stream:
            w = csv.writer(stream)
            w.writerow(["event" if name == "milestones" else "index", *data])
            for label, i in rows:
                w.writerow([label, *(v[i] for v in data.values())])
    plot(run, data, marks, a["time_s"][0], False)
    if "Contact" in marks:
        plot(run, data, marks, a["time_s"][marks["Contact"]] - 0.5, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    analyze(parser.parse_args().run)
