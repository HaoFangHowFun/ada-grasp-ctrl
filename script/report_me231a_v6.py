"""Audit the frozen ME231A V6 matrix and export event-aligned evidence."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco as mj
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from plot_me231a import summarize, read
from report_me231a_v4 import write_rows
from ada_grasp_ctrl.pipeline.me231a_v4 import DIGITS
from ada_grasp_ctrl.pipeline.me231a_v6 import ROWS

LEGACY = {"P": "position", "C": "coorgrasp", "R": "B1"}
PLAN = "47d4647370e00985bc488f59ef0935bac59583490851806e7f18953f480fb425"
DT = 0.004
COLORS = dict(H10="#057963", N10="#c75113", H3="#3562a2", L="#79558e")


def geometry(folder: Path, meta: dict, plan: dict, f: dict, start: int) -> np.ndarray:
    """Measure flange corrections from FK and mug tilt from the calibrated base axis."""
    model = mj.MjModel.from_binary_path(str(folder / "scene.mjb"))
    d = mj.MjData(model)
    obj = d.body("object")
    flange = d.body("right_hand_flange")
    e = meta["experiment"]
    normal = np.array(plan["target"]["table_plane_world"][:3])
    np.testing.assert_allclose(e["base_axis"], [0, 1, 0])
    idx = meta["qpos_indices"]

    def pose(q: np.ndarray) -> np.ndarray:
        d.qpos[idx[28:]] = q
        mj.mj_kinematics(model, d)
        return flange.xmat.reshape(3, 3).copy()

    stage = plan["schedule"]["stages"][-1]
    initial = pose(stage["arms"]["right"]["start_positions_rad"])
    last = pose(stage["arms"]["right"]["positions_rad"])
    rot = Rotation.from_matrix(last @ initial.T).as_rotvec(degrees=True)
    np.testing.assert_allclose(rot, [10, 0, 0], atol=1e-6)
    base = pose(e.get("frozen_rad", f["nominal"][start, 28:]))
    origin = flange.xpos.copy()
    values = []
    for q, u in zip(f["qpos"], f["command"]):
        d.qpos[:] = q
        mj.mj_kinematics(model, d)
        axis = obj.xmat.reshape(3, 3) @ e["base_axis"]
        angle = np.arccos(np.clip(axis @ normal, -1, 1))
        cross = np.cross(normal, axis)
        signed = np.rad2deg(angle) * cross / max(np.linalg.norm(cross), 1e-14)
        actual = Rotation.from_matrix(flange.xmat.reshape(3, 3) @ base.T).as_rotvec(degrees=True)
        row = [np.rad2deg(angle), *signed[:2], obj.xpos[2], *actual, *(flange.xpos - origin) * 1000]
        cmd = Rotation.from_matrix(pose(u[28:]) @ base.T).as_rotvec(degrees=True)
        values.append([*row, *cmd, *(flange.xpos - origin) * 1000])
    values = np.array(values)
    if "tilt_deg" in f:
        np.testing.assert_allclose(f["tilt_deg"], values[:, 0], atol=1e-6)
    for key, col in zip(
        (
            "tilt_deg",
            "tilt_x_deg",
            "tilt_y_deg",
            "height_m",
            "roll_deg",
            "pitch_deg",
            "yaw_deg",
            "x_mm",
            "y_mm",
            "z_mm",
            "cmd_roll_deg",
            "cmd_pitch_deg",
            "cmd_yaw_deg",
            "cmd_x_mm",
            "cmd_y_mm",
            "cmd_z_mm",
        ),
        values.T,
    ):
        f[key] = col
    return rot


def verify_solves(folder: Path, e: dict, f: dict, idx: int, opening: int, solves: list) -> dict:
    """Check the actual weights, gate prerequisites, solve times and fixed references."""
    name = folder.name
    steps = [x["diagnostics"] for x in read(folder / "mpc_episode.json")["steps"] if "alpha" in x["diagnostics"]]
    np.testing.assert_allclose(np.diff([x["time_s"] for x in steps]), 0.1)
    np.testing.assert_array_equal(e["q_hold"], f["command"][idx, 34:])
    assert e["g0_n"] == f["grip"][idx]
    assert e["grip_latch_elapsed_s"] == (0 if e["active_hold"] else e["first_ramp_elapsed_s"])
    end = read(folder / "simulation_plan.json")["release_grasp_fingers"]
    for d in steps:
        a = d["alpha"]
        elapsed = d["elapsed_s"]
        audit = d["audit"]
        align = elapsed < 1 - 1e-9
        np.testing.assert_allclose(a, np.clip(elapsed - 1, 0, 1))
        np.testing.assert_allclose(d["b"], 0)
        np.testing.assert_allclose(d["fmin"], 5 * (1 - a))
        np.testing.assert_allclose(d["nominal_reference"][:6], e["frozen_rad"][:6])
        np.testing.assert_allclose(d["nominal_reference"][6:], (1 - a) * np.array(e["q_hold"]) + a * np.array(end))
        np.testing.assert_allclose(audit["wrench_weights"][3:5], 800 if align else 8)
        np.testing.assert_allclose(audit["pose_weights"][3:5], 0.05 if align else 0.5)
        if not align or e["active_hold"]:
            np.testing.assert_allclose(d["grip_target"], e["grip_latch_n"] * (1 - a))
            np.testing.assert_allclose([d["grip_weight"], d["finger_factor"]], [0.002, 1 - 0.9 * a])
        else:
            assert "grip_target" not in d
        solver = d["solver"]
        solves.append(
            dict(
                row=name,
                t=elapsed,
                alpha=a,
                weights=d["weights"],
                G0=e["g0_n"],
                measured=d["current_sum_force"],
                predicted=d["predicted_grip"],
                target=d.get("grip_target"),
                floor=d["fmin"],
                contacts=len(d["tracks"]),
                decision=solver["decision"],
                accepted=solver["accepted"],
                message=solver["message"],
                min_slack=solver["min_inequality_slack"],
                max_eq=solver["max_equality_residual"],
                cmd_roll_rad=d["wrist_error"][3],
                cmd_pitch_rad=d["wrist_error"][4],
                cmd_z_m=d["wrist_error"][2],
                fd_error=max(abs(np.subtract(audit["objective_grad"], audit["fd_grad"]))),
                **{"J_" + k: v for k, v in audit["cost"].items()},
            )
        )
    phase = slice(idx + 1, opening + 1)
    f["first_ramp"] = e["first_ramp_elapsed_s"]
    f["decision"] = np.full(len(f["t"]), "", dtype="U32")
    f["weight_stage"] = np.full(len(f["t"]), "", dtype="U12")
    for d in steps:
        j = idx + round(d["elapsed_s"] / DT) + 1
        f["decision"][j : opening + 1] = d["solver"]["decision"]
        f["weight_stage"][j : opening + 1] = d["weights"]
    f["force_error_n"] = f["grip"] - f["grip_target"]
    f["vertical_residual_n"] = f["table_fz"] + f["hand_fz"] - 4.0
    rp = max(max(abs(f[k][phase])) for k in ["cmd_roll_deg", "cmd_pitch_deg"])
    z = max(abs(f["cmd_z_mm"][phase]))
    limit = e["settings"]["rp_limit_rad"]
    linear = max(max(abs(np.array(d["wrist_error"][3:5]))) for d in steps)
    assert linear <= limit + 1e-7 and z <= 3.00001
    if name != "L":
        assert rp <= np.degrees(limit) + 1e-6
    caps = np.array([min(g["force_nm"][1], g["joint_force_nm"][1]) for g in e["gains"]])
    sat = np.any(abs(f["torque"][phase, 34:]) >= caps - 1e-8, axis=1)
    f["saturated"] = np.zeros(len(f["t"]), dtype=bool)
    f["saturated"][phase] = sat
    f["at_z_bound"] = np.isclose(abs(f["cmd_z_mm"]), 3.0, atol=1e-6, rtol=0)
    return dict(
        max_fk_cmd_rp_deg=rp,
        max_fk_cmd_z_mm=z,
        max_linear_cmd_rp_rad=linear,
        max_actual_rp_deg=max(max(abs(f[k][phase])) for k in ["roll_deg", "pitch_deg"]),
        max_actual_z_mm=max(abs(f["z_mm"][phase])),
        saturated_steps=int(sum(sat)),
        first_solve_s=steps[0]["elapsed_s"],
        first_ramp_s=e["first_ramp_elapsed_s"],
        first_zero_s=e.get("first_zero_elapsed_s"),
        legacy_gate_s=e.get("legacy_gate_elapsed_s"),
    )


def dump_trace(folder: Path, row: str, f: dict, begin: int, stop: int) -> None:
    """Export support-relative physics samples, with contact couples separated."""
    data = {
        k: f[k]
        for k in (
            "t",
            "phase",
            "support",
            "tilt_deg",
            "tilt_x_deg",
            "tilt_y_deg",
            "height_m",
            "grip",
            "grip_target",
            "hand_fz",
            "table_fz",
            "roll_deg",
            "pitch_deg",
            "yaw_deg",
            "z_mm",
            "cmd_roll_deg",
            "cmd_pitch_deg",
            "cmd_yaw_deg",
            "cmd_x_mm",
            "cmd_y_mm",
            "cmd_z_mm",
            "g0_n",
            "predicted_n",
            "floor_n",
            "contact_count",
            "decision",
            "weight_stage",
            "force_error_n",
            "vertical_residual_n",
            "saturated",
            "at_z_bound",
        )
        if k in f
    }
    for group in ["hand", "table"]:
        if group + "_nm" in f:
            f[group + "_couple_nm"] = f[group + "_nm"] - f[group + "_point_nm"]
            for kind in ("_nm", "_point_nm", "_couple_nm"):
                for axis, x in zip("xyz", f[group + kind].T):
                    data[group + kind + "_" + axis] = x
    if "normal_n" in f:
        for k in ("normal_n", "shear_n"):
            for digit, x in zip(DIGITS, f[k].T):
                data[digit + "_" + k] = x
    write_rows(
        folder / f"{row}_physics.csv",
        [
            {k: ("" if isinstance(x[i], float) and np.isnan(x[i]) else x[i]) for k, x in data.items()}
            for i in range(begin, stop)
        ],
    )


def analyze(root: Path, out: Path, name: str, events: list, solves: list, manifest: dict) -> tuple:
    """Verify reset and baseline identity before comparing held and opened phases."""
    p = root / name
    row, logs, _, case = summarize(p)
    meta = read(p / "replay.json")
    e = meta["experiment"]
    assert case["plan_sha256"] == PLAN and case["candidate_id"] == "right:right_full:c0263" and case["seed"] == 4
    assert case["input_hashes"] == manifest.setdefault("inputs", case["input_hashes"])
    assert meta["active_rad"] == meta["original_rad"] and meta["mass_g"] == 400
    with np.load(p / "replay.npz") as raw:
        f = dict(raw)
    np.testing.assert_allclose(np.diff(f["time_s"]), DT)
    f["t"] = t = f["time_s"] - e["support_s"]
    idx = int(np.argmin(abs(t)))
    opening = int(np.flatnonzero(f["phase"] == "release_1")[-1]) if row["opened"] else None
    stop = opening if opening else len(t) - 1
    state = hashlib.sha256()
    keys = ["time_s", "qpos", "qvel", "command", "torque", "grip", "table_fz", "hand_fz", "support"]
    for k in keys:
        state.update(f[k][: idx + 1].tobytes())
    if name in LEGACY:
        with np.load(root.parents[1] / "me231a_v4" / "compare10_20261213_152303" / LEGACY[name] / "replay.npz") as old:
            for k in keys:
                np.testing.assert_array_equal(f[k], old[k])
    if name not in ("P", "C"):
        assert state.hexdigest() == manifest.setdefault("adaptive_prefix_sha256", state.hexdigest())
    axis = geometry(p, meta, read(p / "simulation_plan.json"), f, idx)
    manifest["rows"][name] = dict(
        argv=case["argv"],
        prefix_sha256=state.hexdigest(),
        rotation_deg=axis.tolist(),
        revision=case["revision"],
        case_written_utc=datetime.fromtimestamp((p / "case.json").stat().st_mtime, timezone.utc).isoformat(),
        recording_sha256=hashlib.sha256((p / "replay.npz").read_bytes()).hexdigest(),
        settings=case["settings"],
        experiment=e,
        frames=len(t),
        mujoco=case["mujoco"],
    )
    g = f["grip"]
    tilt = f["tilt_deg"]
    stats = dict(
        row=name,
        status=case["status"],
        drop=row["drop"],
        hold_ok=row["hold_ok"],
        support_s=e["support_s"],
        first_contact_s=e.get("first_contact_s"),
        first_threshold_s=e["first_support"]["time_s"],
        initial_deg=tilt[idx],
        g0_n=g[idx],
        loss_s=DT * int(sum(~f["support"][idx : stop + 1])),
        zero_table_s=DT * int(sum(f["table_fz"][idx : stop + 1] <= 0)),
    )
    targets = {"support": idx, "half_second": idx + 125}
    if name in ROWS:
        stats.update(verify_solves(p, e, f, idx, stop, solves))
        j = idx + 249
        a = idx + round(e["first_ramp_elapsed_s"] / DT)
        targets.update(
            scheduled_1_minus=j, at_one_second=idx + 250, last_before_ramp=a - 1, first_ramp=a, ramp_end=idx + 500
        )
        if e.get("first_zero_elapsed_s"):
            targets["first_zero"] = idx + round(e["first_zero_elapsed_s"] / DT)
        ratio = g[idx : j + 1] / g[idx]
        stats.update(
            before_deg=tilt[j],
            reduction_deg=tilt[idx] - tilt[j],
            retained=ratio[-1],
            minimum_ratio=min(ratio),
            rmse_to_g0_n=np.sqrt(np.mean((g[idx : j + 1] - g[idx]) ** 2)),
            mean_table_n=np.mean(f["table_fz"][idx : j + 1]),
            roll_delta_deg=f["roll_deg"][j] - f["roll_deg"][idx],
            pitch_delta_deg=f["pitch_deg"][j] - f["pitch_deg"][idx],
            ramp_delta_grip_n=g[a + 1] - g[a],
            ramp_delta_torque_nm=max(abs(f["torque"][a + 1] - f["torque"][a])),
            ramp_delta_cmd_deg=max(abs(f[k][a + 1] - f[k][a]) for k in ("cmd_roll_deg", "cmd_pitch_deg")),
        )
    if name == "R":
        targets.update(last_before_ramp=idx + 124, ramp_end=idx + 375)
    if opening:
        peak = opening + 1 + int(np.argmax(tilt[opening + 1 : opening + 501]))
        targets.update(preopen=opening, peak=peak, after_two_seconds=opening + 500)
        gate = next(x for x in logs if abs(x["time_s"] - f["time_s"][opening]) < 1e-7)
        if name in ROWS:
            assert t[opening] >= 2 - 1e-9 and gate["supported"] and gate["grip"] < 1
        stats.update(
            open_s=t[opening],
            preopen_deg=tilt[opening],
            gate_grip_n=gate["grip"],
            peak_deg=tilt[peak],
            rebound_deg=tilt[peak] - tilt[opening],
            peak_after_s=t[peak] - t[opening],
            post_loss_s=DT * int(sum(~f["support"][opening + 1 : opening + 501])),
        )
        f["open"] = t[opening]
    for threshold in [3, 1]:
        hits = np.flatnonzero(tilt[idx:] < threshold)
        stats[f"first_under_{threshold}_s"] = t[idx + hits[0]] if len(hits) else None
    for label, i in targets.items():
        if i >= len(t):
            continue
        events.append(
            dict(
                row=name,
                event=label,
                time_s=f["time_s"][i],
                elapsed_s=t[i],
                index=i,
                tilt_deg=tilt[i],
                grip_n=g[i],
                hand_n=f["hand_fz"][i],
                table_n=f["table_fz"][i],
                roll_deg=f["roll_deg"][i],
                pitch_deg=f["pitch_deg"][i],
                support=f["support"][i],
            )
        )
    stats["rejections"] = (
        sum(not x["diagnostics"].get("solver", {}).get("accepted", True) for x in read(p / "mpc_episode.json")["steps"])
        if case["mpc"]
        else 0
    )
    dump_trace(out, name, f, idx - 100, len(t))
    return stats, f


def plots(out: Path, runs: dict) -> None:
    """Plot paired channels on the same support clock and mark individual openings."""
    groups = {
        "alignment": [
            ("tilt_deg", "Base tilt (°)"),
            ("grip", "Normal grip (N)"),
            ("hand_fz", "Hand Fz (N)"),
            ("table_fz", "Table Fz (N)"),
        ],
        "wrist": [("roll_deg", "Roll (°)"), ("pitch_deg", "Pitch (°)"), ("z_mm", "Height correction (mm)")],
        "moments": [
            ("hand_point_nm", "Hand point moment"),
            ("hand_nm", "Hand total moment"),
            ("table_nm", "Table total moment"),
        ],
    }
    for title, keys in groups.items():
        fig, axes = plt.subplots(len(keys), 2, figsize=(13, 2.15 * len(keys) + 1.7), sharex="col", squeeze=False)
        for j, (key, label) in enumerate(keys):
            for col, ax in enumerate(axes[j]):
                ax.axvspan(0, 1, color="#e4f2eb")
                ax.axvspan(1, 2, color="#fff0d9")
                ax.axvline(runs["H10"]["first_ramp"], color="#756446", ls=":", lw=1)
                for name, color in COLORS.items():
                    f = runs[name]
                    t = f["t"]
                    y = f[key]
                    if title == "moments":
                        y = y[:, col]
                    ax.plot(t, y, c=color, lw=1.25, label=name if name != "L" else "L · degraded")
                    if title == "wrist" or key == "grip":
                        ax.plot(t, f["cmd_" + key if title == "wrist" else "grip_target"], c=color, ls="--", lw=1.05)
                    if "open" in f:
                        ax.axvline(f["open"], color=color, alpha=0.65, lw=1, ls="-.")
                        i = np.argmin(abs(t - f["open"]))
                        ax.scatter(t[i], y[i], s=24, zorder=5, c=color, edgecolor="white", linewidth=0.6)
                ax.set_xlim((-0.12, 4.4) if col or title == "moments" else (-0.05, 1.12))
                if not col and key == "tilt_deg":
                    ax.set_ylim(7, 8.7)
                if not col and key == "grip":
                    ax.set_ylim(29, 40)
                ax.grid(alpha=0.22)
                ax.spines[["top", "right"]].set_visible(False)
                if not col:
                    ax.set_ylabel(label + (" (N m)" if title == "moments" else ""))
                if j == 0:
                    ax.set_title(
                        (
                            ["World X", "World Y"]
                            if title == "moments"
                            else ["Alignment detail", "Release and observation"]
                        )[col],
                        loc="left",
                        fontsize=11,
                    )
                if j == len(keys) - 1:
                    ax.set_xlabel("Time from confirmed table support (s)")
        fig.suptitle(
            "V6   /   "
            + {
                "alignment": "Mug tilt and load transfer",
                "wrist": "Wrist motion relative to frozen flange",
                "moments": "Contact moments about the mug COM",
            }[title],
            x=0.065,
            ha="left",
            fontsize=16,
            fontweight="bold",
        )
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", ncol=4, frameon=False)
        note = {
            "alignment": "Dashed grip = issued target",
            "wrist": "Dashed = command FK, solid = measured FK",
            "moments": "Totals include contact couples",
        }[title]
        fig.text(
            0.065,
            0.91,
            "Green = alignment  /  Sand = unloading  /  Dotted = first ramp solve  /  Dots = openings  /  " + note,
            fontsize=9,
        )
        fig.tight_layout(rect=(0.015, 0, 1, 0.9))
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{title}.{ext}", dpi=170)
        plt.close(fig)


def main(root: Path) -> None:
    """Create a report for one local matrix and keep the raw recordings in place."""
    out = root / "report"
    out.mkdir(exist_ok=True)
    events, solves, stats, runs = [], [], [], {}
    manifest = dict(schema_version=1, plan_sha256=PLAN, root=str(root), rows={})
    for name in (*LEGACY, *ROWS):
        summary, runs[name] = analyze(root, out, name, events, solves, manifest)
        stats.append(summary)
        print(name, summary["status"], summary.get("reduction_deg"), flush=True)
    write_rows(out / "summary.csv", stats)
    write_rows(out / "events.csv", events)
    write_rows(out / "solves.csv", solves)
    failures = [s for s in solves if not s["accepted"]]
    (out / "failures.jsonl").write_text("".join(json.dumps(s) + "\n" for s in failures))
    (out / "run_report.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    (out / "run_manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    (out / "commands.sh").write_text(
        "\n".join(shlex.join(["python", *s["argv"]]) for s in manifest["rows"].values()) + "\n"
    )
    plots(out, runs)
    guide = Path(__file__).resolve().parent.parent / "docs" / "me231a-v6.md"
    (out / "REPRODUCE.md").write_text(guide.read_text())
    (out / "results.md").write_text(
        "# Alignment before unloading\n\n"
        "|Row|Tilt at support|Tilt at 0.996 s|Grip retained|Pre-open tilt|Peak tilt|Open delay|Status|\n"
        "|---|---:|---:|---:|---:|---:|---:|---|\n"
        + "".join(
            f"|{x['row']}|{x['initial_deg']:.2f}°|"
            + (f"{x['before_deg']:.2f}°|{x['retained']:.1%}|" if "before_deg" in x else "—|—|")
            + (f"{x['preopen_deg']:.2f}°|{x['peak_deg']:.2f}°|{x['open_s']:.3f} s|" if "open_s" in x else "—|—|—|")
            + f"{x['status']}|\n"
            for x in stats
        )
        + "\nRead events.csv for scheduled and actual boundaries. Each row contains one simulated placement.\n"
    )
    with zipfile.ZipFile(root / "report.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(out.iterdir()):
            archive.write(file, file.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root.resolve())
