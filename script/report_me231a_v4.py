"""Summarize the thirteen named runs, retaining failed and censored observations."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shlex
import sys
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import mujoco as mj
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from plot_me231a import summarize, read
from ada_grasp_ctrl.pipeline.me231a_v4 import DIGITS, GAINS, WEIGHTS

NAMES = [f"{k}_{mass}" for k in GAINS for mass in (600, 800)] + list(WEIGHTS)
COLORS = ["#344866", "#128174", "#be651f", "#95457e", "#3369c5"]
DT = 0.004


def write_rows(path: Path, rows: list) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def longest(mask: np.ndarray) -> float:
    edges = np.diff(np.r_[0, mask.astype(int), 0])
    return float(max(np.flatnonzero(edges < 0) - np.flatnonzero(edges > 0), default=0) * DT)


def load_run(p: Path) -> tuple:
    row, logs, _, case = summarize(p)
    meta = read(p / "replay.json")
    with np.load(p / "replay.npz", allow_pickle=False) as record:
        f = dict(record)
    steps = [s["diagnostics"] for s in read(p / "mpc_episode.json")["steps"] if "solver" in s["diagnostics"]]
    e = meta["experiment"]
    assert case["seed"] == 4 and case["candidate_id"] == "right:right_full:c0263"
    assert case["plan_sha256"] == (
        "0793be566849f5bc2c3e5fe5d48fa3306e96cd0fcb049caad0e747f0c5090837"
        if p.name.startswith("A")
        else "8b6d47957bddee220ebfcfbbfedd2fe6aeace2a43e0dfc47fb1d7d173a6e81d9"
    )
    assert len(e["gains"]) == 22 and e["v4"] == p.name[:2] and e["dt_s"] == DT and row["extension_deg"] == 0
    assert meta["original_rad"] == meta["active_rad"] and row["max_command_excess_deg"] < 1e-8
    np.testing.assert_allclose(np.diff(f["time_s"]), DT)
    assert np.isfinite(f["qpos"]).all() and len(f["time_s"]) == meta["frames"]
    assert e["sliding_friction"] == [0.5] and row["weight_n"] == 10 * e["mass_kg"]
    for i, gain in enumerate(e["gains"]):
        assert gain["original_kp"] == 7.5 and gain["damping"] == 0.05 and gain["bias"] == [0, -gain["kp"], 0]
        assert gain["kp"] == e["mpc_kp"][6 + i] == gain["original_kp"] * gain["factor"]
        if gain["joint"] == "right_pinky_CMC":
            assert gain["limit_rad"] == [0, 0.2618] and gain["force_nm"] == [-0.5285, 0.5285]
    model = mj.MjModel.from_binary_path(str(p / "scene.mjb"))
    case["replay_sha256"] = hashlib.sha256((p / "replay.npz").read_bytes()).hexdigest()
    case["command"] = shlex.join(["python", *case["argv"]])
    case["failure_endpoint_s"] = row["last_s"] if row["error"] else None
    case["failed_solves"] = [
        dict(
            t_s=d.get("time_s"), phase=d.get("phase"), message=d["solver"]["message"], decision=d["solver"]["decision"]
        )
        for d in steps
        if not d["solver"]["accepted"]
    ]
    return row, case, logs, meta, f, steps, model


def analyze_a(p: Path, baseline: Path, run: tuple, window: float) -> list:
    row, case, logs, meta, f, steps, m = run
    if p.name.startswith("A0"):
        with np.load(baseline / ("load_adaptive_" + p.name[-3:]) / "replay.npz") as b:
            for k in ("time_s", "qpos", "qvel", "command", "torque", "phase", "slips"):
                np.testing.assert_array_equal(f[k], b[k])
        row["v3_identical"] = True
    ids = np.flatnonzero(f["phase"] == "lift")
    start = f["time_s"][ids[0] - 1]
    t = f["time_s"][ids] - start
    match = t <= window + 1e-9
    j = meta["joint_names"].index("right_pinky_CMC")
    deg = np.rad2deg(f["qpos"][ids, meta["qpos_indices"][j]])
    torque = f["torque"][ids, j]
    sat = abs(torque) >= 0.5285 - 1e-9
    z = 1000 * (f["height_m"][ids] - f["height_m"][ids[0] - 1])
    d = mj.MjData(m)
    obj = m.body("object").id
    table = m.body("simulation_table").id
    free = []
    for q in f["qpos"][ids]:
        d.qpos[:] = q
        mj.mj_fwdPosition(m, d)
        free.append(not any(set(m.geom_bodyid[c.geom]) == {obj, table} and c.dist <= 0 for c in d.contact))

    def first(mask: np.ndarray) -> float | None:
        return float(t[mask][0]) if mask.any() else None

    rel = np.array([s["relative"] for s in logs if s["phase"] == "lift" and s["time_s"] <= start + window + 1e-8])
    drift = 1000 * np.linalg.norm(rel[:, :3, 3] - rel[0, :3, 3], axis=1)
    residual = f["constraint_torque"][ids, j] - f["contact_nm"][ids] - f["limit_nm"][ids]
    row.update(
        min_cmc_deg=min(deg),
        peak_physics_mm=max(z),
        max_clear_s=longest(np.array(free)),
        never_clear=not any(free),
        first_sat_s=first(sat),
        negative_s=first(deg < 0),
        first_rejection_s=next(
            (s["time_s"] - start for s in steps if s.get("phase") == "lift" and not s["solver"]["accepted"]), None
        ),
        sat_fraction=sat.mean(),
        longest_sat_s=longest(sat),
        match_s=window,
        match_peak_drift_mm=max(drift),
        match_sat_fraction=sat[match].mean(),
        match_longest_sat_s=longest(sat[match]),
        max_other_constraint_nm=max(abs(residual)),
        end_contact_nm=f["contact_nm"][ids[-1]],
        end_limit_nm=f["limit_nm"][ids[-1]],
        end_torque_nm=torque[-1],
        end_passive_nm=f["passive_nm"][ids[-1]],
    )
    result = []
    for k, i in enumerate(ids):
        rec = dict(
            trial=p.name,
            lift_s=t[k],
            time_s=f["time_s"][i],
            common=bool(match[k]),
            height_mm=z[k],
            clear=free[k],
            cmc_deg=deg[k],
            command_deg=np.degrees(f["command"][i, j]),
            velocity_rad_s=f["qvel"][i, meta["qvel_indices"][j]],
            low_rad=0,
            high_rad=0.2618,
            actuator_nm=torque[k],
            saturated=int(sat[k]),
            passive_nm=f["passive_nm"][i],
            contact_nm=f["contact_nm"][i],
            limit_nm=f["limit_nm"][i],
            other_nm=residual[k],
            slip_count=f["slips"][i],
            table_n=f["table_fz"][i],
            grip_n=f["grip"][i],
        )
        for digit, normal, vertical in zip(DIGITS, f["normal_n"][i], f["vertical_n"][i]):
            rec.update(
                {
                    digit + "_normal_n": normal,
                    digit + "_fz_n": vertical,
                    digit + "_weight_share": vertical / row["weight_n"],
                }
            )
        result.append(rec)
    return result


def analyze_b(run: tuple, common: float, reference: dict) -> tuple:
    row, case, logs, meta, f, steps, m = run
    e = meta["experiment"]
    t = f["time_s"]
    support = e["support_s"]

    def ix(s: float) -> int:
        return int(np.argmin(abs(t - s)))

    i = ix(support)
    stop = np.where(f["phase"] == "release_1")[0][-1]
    end = t[stop] - support
    tilt = f["tilt_deg"]
    first = np.flatnonzero((f["phase"] == "place") & (f["table_fz"] > 0))[0]
    assert e["support_s"] == reference["support_s"] and e["frozen_rad"] == reference["frozen_rad"]
    for k in ("qpos", "qvel", "command", "grip", "table_fz", "time_s"):
        np.testing.assert_array_equal(reference[k][: i + 1], f[k][: i + 1])
    s = [d for d in steps if "audit" in d]
    data = mj.MjData(m)
    flange = m.body("right_hand_flange").id
    idx = meta["qpos_indices"][28:]
    vel = meta["qvel_indices"][28:34]

    def fk(q: np.ndarray) -> np.ndarray:
        data.qpos[idx] = q
        mj.mj_fwdPosition(m, data)
        return data.xmat[flange].reshape(3, 3).copy()

    frozen = fk(e["frozen_rad"])
    q0 = f["nominal"][np.flatnonzero(f["phase"] == "hold")[-1], 28:]
    nominal = Rotation.from_matrix(frozen @ fk(q0).T).as_rotvec(degrees=True)
    row.update(
        initial_deg=tilt[0],
        nominal_roll_deg=nominal[0],
        first_contact_s=t[first],
        contact_deg=tilt[first],
        confirmed_s=support,
        confirmed_deg=tilt[i],
        align_deg=tilt[i + 125],
        align_change_deg=tilt[i + 125] - tilt[i],
        ramp_end_deg=tilt[i + 375],
        ramp_change_deg=tilt[i + 375] - tilt[i + 125],
        common_s=common,
        common_deg=tilt[ix(support + common)],
        end_delay_s=end,
        end_deg=tilt[stop],
        post_ramp_change_deg=tilt[stop] - tilt[i + 375],
        best_deg=min(tilt[i : stop + 1]),
        rebound_deg=max(tilt[i : stop + 1] - np.minimum.accumulate(tilt[i : stop + 1])),
        best_s=t[i + np.argmin(tilt[i : stop + 1])] - support,
        post_2s_deg=tilt[-1]
        if row["post_release_observation_s"] and row["post_release_observation_s"] >= 2 - 1e-8
        else None,
    )
    traces = []
    for k in range(max(0, first - 50), len(t)):
        traces.append(
            dict(
                trial=row["trial"],
                from_support_s=t[k] - support,
                time_s=t[k],
                phase=f["phase"][k],
                tilt_deg=tilt[k],
                roll_deg=np.degrees(f["wrist_rad"][k, 0]),
                pitch_deg=np.degrees(f["wrist_rad"][k, 1]),
                z_mm=1000 * f["wrist_z_m"][k],
                grip_n=f["grip"][k],
                support=f["support"][k],
                table_n=f["table_fz"][k],
                hand_n=f["hand_fz"][k],
                **{
                    f"{key}_{axis}_nm": f[key + "_nm"][k, axis_id]
                    for key in ("hand", "hand_point", "table", "table_point")
                    for axis_id, axis in enumerate("xy")
                },
            )
        )
    solves = []
    for k, d in enumerate(s):
        a = d["audit"]
        phys = a["physical"]
        fk(d["applied_command"])
        J = np.zeros((6, m.nv))
        mj.mj_jacBody(m, data, J[:3], J[3:], flange)
        jac_err = np.max(abs(J[:, vel] - a["J"]))
        point = np.array(phys["hand_point_nm"])
        full = np.array(phys["hand_nm"])
        pred = np.array(d["predicted_wrench"][3:])
        now = ix(d["time_s"])
        wrist = np.array(d["wrist_error"])
        check = np.max(abs(point - a["measured_wrench"][3:]))
        w, r = WEIGHTS[row["trial"]]
        assert a["wrench_weights"][3:5] == [8 * w] * 2 and a["pose_weights"][3:5] == [0.5 * r] * 2
        rec = dict(
            trial=row["trial"],
            time_s=d["time_s"],
            from_support_s=d["time_s"] - support,
            accepted=d["solver"]["accepted"],
            decision=d["solver"]["decision"],
            min_slack=d["solver"]["min_inequality_slack"],
            requested_z_mm=wrist[2] * 1000,
            actual_z_mm=f["wrist_z_m"][now] * 1000,
            z_bound=abs(wrist[2]) >= 0.003 - 1e-7,
            rp_bound=max(abs(wrist[3:5])) >= 0.06 - 1e-7,
            tilt_deg=tilt[now],
            grip_n=d["current_sum_force"],
            supported=bool(f["support"][now]),
            weight_xy=8 * w,
            weight_rp=0.5 * r,
            weight_grip=d.get("grip_weight", 0),
            finger_factor=d.get("finger_factor", 1),
            feasible_roll_minus=a["feasible_pm"][0][0],
            feasible_roll_plus=a["feasible_pm"][0][1],
            feasible_pitch_minus=a["feasible_pm"][1][0],
            feasible_pitch_plus=a["feasible_pm"][1][1],
            jac_error=jac_err,
            signal_error_nm=check,
            cost_error=abs(a["objective"] - sum(a["cost"].values())),
            fd_error=np.max(abs(np.subtract(a["objective_grad"], a["fd_grad"]))),
            total_cost=a["objective"],
            **{key + "_cost": v for key, v in a["cost"].items()},
        )
        for axis_id, axis in enumerate("xy"):
            rp = ["roll", "pitch"][axis_id]
            rec.update(
                {
                    f"request_{rp}_deg": np.degrees(wrist[3 + axis_id]),
                    f"actual_{rp}_deg": np.degrees(f["wrist_rad"][now, axis_id]),
                    f"mpc_{axis}_nm": a["measured_wrench"][3 + axis_id],
                    f"pred_{axis}_nm": pred[axis_id],
                    f"point_{axis}_nm": point[axis_id],
                    f"hand_{axis}_nm": full[axis_id],
                    f"couple_{axis}_nm": full[axis_id] - point[axis_id],
                    f"table_{axis}_nm": phys["table_nm"][axis_id],
                    f"arm_delta_{axis}_nm": a["moment_arm"][axis_id],
                    f"finger_delta_{axis}_nm": a["moment_fingers"][axis_id],
                }
            )
            for name in ["tracking_grad", "moment_grad", "objective_grad", "fd_grad"]:
                rec[name + "_" + rp] = a[name][axis_id]
            for b, angle in enumerate(["roll", "pitch"]):
                rec[f"dM{axis}_d{angle}_nm_rad"] = a["wrist_slope_nm_rad"][axis_id][b]
            if k + 1 < len(s):
                nxt = s[k + 1]["audit"]["physical"]
                for kind in ("hand", "hand_point"):
                    rec[f"error_next_{kind}_{axis}_nm"] = pred[axis_id] - nxt[kind + "_nm"][axis_id]
        solves.append(rec)
    row.update(
        z_bound_solves=sum(r["z_bound"] for r in solves),
        rp_bound_solves=sum(r["rp_bound"] for r in solves),
        release_solves=len(solves),
        max_req_rp_deg=max(abs(r[f"request_{k}_deg"]) for r in solves for k in ["roll", "pitch"]),
        max_actual_rp_deg=np.max(abs(np.degrees(f["wrist_rad"][i : stop + 1, :2]))),
        max_actual_z_mm=np.max(abs(f["wrist_z_m"][i : stop + 1])) * 1000,
    )
    for key in ["jac_error", "signal_error_nm", "cost_error", "fd_error"]:
        row["max_" + key] = max(r[key] for r in solves)
    for key in ["couple", "error_next_hand", "error_next_hand_point", "pred", "hand", "point", "table"]:
        row[key + "_rms_nm"] = np.sqrt(
            np.mean([sum(r[f"{key}_{axis}_nm"] ** 2 for axis in "xy") for r in solves if f"{key}_x_nm" in r])
        )
    return traces, solves


def collect(root: Path, report: Path, baseline: Path) -> tuple:
    runs = {n: load_run(root / n) for n in NAMES}
    base = runs["B0"]
    ref = dict(**base[4], **base[3]["experiment"])
    common = min(runs[n][0]["release_1_s"] for n in WEIGHTS)
    a, b, c = {}, {}, {}
    rows = []
    manifest = dict(
        schema_version=1, python=sys.version, root=str(root.resolve()), v3=str(baseline.resolve()), cases={}
    )
    for name, r in runs.items():
        row, case, logs, meta, f, steps, m = r
        if name.startswith("A"):
            window = min(runs[k + name[2:]][0]["lift_s"] for k in GAINS)
            a[name] = analyze_a(root / name, baseline, r, window)
        else:
            b[name], c[name] = analyze_b(r, common, ref)
        rows.append(row)
        manifest["cases"][name] = case
        (root / name / "run_manifest.yaml").write_text(yaml.safe_dump(case, sort_keys=False))
    for suffix in ("_600", "_800"):
        ranked = sorted(
            [runs[k + suffix][0] for k in GAINS],
            key=lambda row: (
                not (row["outcome"] == "completed" and not row["rejected_adaptive"]),
                not row["hold_ok"],
                row["match_peak_drift_mm"],
                row["match_sat_fraction"],
            ),
        )
        for i, r in enumerate(ranked, 1):
            r["rank_by_mass"] = i
    for filename, series in [("A_lift", a), ("B_touchdown", b), ("B_solves", c)]:
        write_rows(report / (filename + ".csv"), [r for v in series.values() for r in v])
    write_rows(report / "summary.csv", rows)
    write_rows(
        report / "gains.csv",
        [
            dict(trial=n, mpc_kp=e["mpc_kp"][i + 6], mpc_inverse=e["mpc_inverse"][i + 6], **g)
            for n, run in runs.items()
            for e in (run[3]["experiment"],)
            for i, g in enumerate(e["gains"])
        ],
    )
    write_rows(
        report / "contact_locations.csv",
        [
            dict(trial=n, time_s=d["time_s"], com_m=d["audit"]["physical"]["com_m"], **contact)
            for n in WEIGHTS
            for d in runs[n][5]
            if "audit" in d
            for contact in d["audit"]["physical"]["contacts"]
        ],
    )
    write_rows(
        report / "events.csv", [dict(trial=n, **event) for n in NAMES for event in read(root / n / "events.json")]
    )
    failures = []
    for r in rows:
        if r["outcome"] != "completed":
            case = manifest["cases"][r["trial"]]
            failures.append(
                dict(
                    trial=r["trial"],
                    error=r["error"],
                    endpoint_s=r["last_s"],
                    violation=case["first_violation"],
                    rejections=case["failed_solves"],
                )
            )
    (report / "failures.jsonl").write_text("".join(json.dumps(x) + "\n" for x in failures))
    (report / "run_manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    (report / "run_report.json").write_text(
        json.dumps(dict(schema_version=1, rows=rows), allow_nan=False, indent=2, default=lambda v: v.item())
    )
    return a, b, c, rows


def figures(folder: Path, a: dict, b: dict, c: dict, rows: list) -> None:
    """Plot unpadded measurements on physical clocks. Mark the last available sample."""
    info = {r["trial"]: r for r in rows}
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#9badbd",
            "axes.labelcolor": "#294357",
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "text.color": "#182e42",
            "axes.grid": True,
            "grid.alpha": 0.18,
            "axes.axisbelow": True,
            "lines.linewidth": 1.45,
        }
    )

    def values(rs: list, key: str) -> np.ndarray:
        return np.array([x[key] for x in rs])

    def finish(fig: object, title: str, subtitle: str, filename: str, handles: list) -> None:
        fig.text(0.065, 0.953, title, size=18, weight="bold")
        fig.text(0.065, 0.916, subtitle, size=10)
        fig.legend(handles=handles, ncol=len(handles), loc="upper left", bbox_to_anchor=(0.055, 0.903), frameon=False)
        fig.tight_layout(rect=(0.035, 0.02, 0.99, 0.858), h_pad=1.1)
        fig.savefig(folder / (filename + ".png"), dpi=160)
        pdf.savefig(fig)
        plt.close(fig)

    def stages(ax: object) -> None:
        ax.axvspan(0, 0.5, color="#ddede9", alpha=0.5)
        ax.axvspan(0.5, 1.5, color="#fff0d0", alpha=0.5)
        for x in (0, 0.5, 1.5):
            ax.axvline(x, ls=":", color="#69788a", lw=1)

    with PdfPages(folder / "v4_figures.pdf") as pdf:
        fig, axes = plt.subplots(3, 2, figsize=(12, 8.5), sharex="col")
        for col, mass in enumerate([600, 800]):
            handles = []
            for j, k in enumerate(GAINS):
                rs = a[f"{k}_{mass}"]
                x = values(rs, "lift_s")
                for i, key in enumerate(["cmc_deg", "actuator_nm", "height_mm"]):
                    y = values(rs, key)
                    (line,) = axes[i, col].plot(x, y, color=COLORS[j], label=k)
                    axes[i, col].scatter(x[-1], y[-1], s=24, marker="x", color=COLORS[j])
                    if i == 0:
                        handles.append(line)
                    if i == 1:
                        mask = values(rs, "saturated") == 1
                        axes[i, col].scatter(
                            x[mask], np.full(mask.sum(), 0.58 + j * 0.048), color=COLORS[j], s=3, marker="|"
                        )
            axes[0, col].set_title(f"{mass} g")
            axes[0, col].axhline(0, ls="--", color="#777", lw=1)
            axes[1, col].axhline(0.5285, ls="--", color="#777", lw=1)
            axes[2, col].set_xlabel("Time from lift start (s)")
            for ax in axes[:, col]:
                ax.axvline(info[f"A0_{mass}"]["match_s"], ls=":", color="#777")
        for axis, label in zip(axes[:, 0], ["CMC angle (°)", "Actuator torque (N·m)", "Height change (mm)"]):
            axis.set_ylabel(label)
        finish(
            fig,
            "A  /  All eight lifts ended at the pinky CMC limit",
            "Crosses mark failure. Strips show saturation at +0.5285 N·m. Dotted lines end the shared windows.",
            "A_saturation",
            handles,
        )
        fig, axes = plt.subplots(4, 2, figsize=(12, 9), sharex="col")
        for col, mass in enumerate([600, 800]):
            for i, k in enumerate(GAINS):
                ax = axes[i, col]
                handles = []
                rs = a[f"{k}_{mass}"]
                x = values(rs, "lift_s")
                bins = np.arange(0, len(rs), 10)
                for j, digit in enumerate((*DIGITS, "table")):
                    key = digit + "_weight_share" if digit != "table" else "table_n"
                    y = values(rs, key) * (100 if digit != "table" else 10000 / mass)
                    mean = np.add.reduceat(y, bins) / np.diff(np.r_[bins, len(y)])
                    (line,) = ax.plot(
                        x[np.minimum(bins + 9, len(x) - 1)],
                        mean,
                        label=digit.capitalize(),
                        color=(*COLORS, "#a68635", "#768695")[j],
                        ls="--" if j == 6 else "-",
                    )
                    handles.append(line)
                ax.axvline(x[-1], color="#a44332", ls=":", lw=1)
                ax.set_ylabel(k + "  ·  % weight")
                if i == 0:
                    ax.set_title(f"{mass} g")
            axes[-1, col].set_xlabel("Time from lift start (s)")
        finish(
            fig,
            "A  /  Vertical load sharing during lift",
            "Signed Fz / weight, averaged over up to 40 ms. Negative means downward. Dotted lines mark failure.",
            "A_shares",
            handles,
        )
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        handles = []
        for ax, key, title in zip(
            axes.flat,
            ["tilt_deg", "grip_n", "roll_deg", "pitch_deg"],
            ["Mug tilt (°)", "Normal grip (N)", "Actual wrist roll (°)", "Actual wrist pitch (°)"],
        ):
            stages(ax)
            for j, k in enumerate(WEIGHTS):
                rs = [r for r in b[k] if r["from_support_s"] <= info[k]["end_delay_s"] + 1e-9]
                x, y = values(rs, "from_support_s"), values(rs, key)
                (line,) = ax.plot(
                    x, y, color=COLORS[j], label=k + (" · locked" if j == 0 else " · degraded" if j == 3 else "")
                )
                ax.scatter(x[-1], y[-1], s=24, color=COLORS[j])
                if key == "tilt_deg":
                    handles.append(line)
            ax.set_title(title)
            ax.set_xlabel("Time from support confirmation (s)")
        finish(
            fig,
            "B  /  Before the hand opens",
            "Green marks alignment, gold marks the grip ramp. Dots mark the last pre-open sample.",
            "B_alignment",
            handles,
        )
        fig, axes = plt.subplots(5, 3, figsize=(12, 11), sharex=True, sharey="col")
        for j, k in enumerate(WEIGHTS):
            for col, field in enumerate(("roll_deg", "pitch_deg", "z_mm")):
                ax = axes[j, col]
                stages(ax)
                req = "requested_z_mm" if col == 2 else "request_" + field
                limit = 3 if col == 2 else np.degrees(0.06)
                rs = [d for d in b[k] if -1e-9 <= d["from_support_s"] <= info[k]["end_delay_s"] + 1e-9]
                (actual,) = ax.plot(values(rs, "from_support_s"), values(rs, field), color=COLORS[0], label="Actual FK")
                (asked,) = ax.plot(
                    values(c[k], "from_support_s"), values(c[k], req), ".--", color=COLORS[2], label="MPC at solve time"
                )
                for sign in (-1, 1):
                    bound = ax.axhline(sign * limit, color="#ae5960", ls=":", label="Free command bounds")
                if not col:
                    ax.set_ylabel(k)
                if not j:
                    ax.set_title(["Roll (°)", "Pitch (°)", "Z (mm)"][col])
                if j == 4:
                    ax.set_xlabel("From support (s)")
        finish(
            fig,
            "B  /  Wrist correction relative to the frozen reference",
            "B0 locks roll and pitch requests. Tracking error is already present at support. Shading ends at 1.5 s.",
            "B_wrist",
            [actual, asked, bound],
        )
        fig, axes = plt.subplots(5, 2, figsize=(12, 11), sharex=True)
        for j, k in enumerate(WEIGHTS):
            for axis_id, axis in enumerate("xy"):
                ax = axes[j, axis_id]
                stages(ax)
                handles = []
                for i, (field, label) in enumerate(
                    [
                        ("hand", "Hand · full"),
                        ("table", "Table · full"),
                        ("mpc", "MPC · point forces"),
                        ("pred", "Predicted next tick"),
                    ]
                ):
                    x = values(c[k], "from_support_s")
                    y = values(c[k], field + "_" + axis + "_nm")
                    if field == "pred":
                        x, y = x[1:], y[:-1]
                    (line,) = ax.plot(
                        x, y, color=COLORS[i], ls="--" if i == 2 else "-", marker="." if i == 3 else None, label=label
                    )
                    handles.append(line)
                ax.set_ylabel(k + "  ·  N·m")
                if j == 0:
                    ax.set_title("World M" + axis)
                if j == 4:
                    ax.set_xlabel("Time from support confirmation (s)")
        finish(
            fig,
            "B  /  Signed contact moments about the mug COM",
            "Full moments include couples. Predictions shift to the next solve. B3 includes two holds.",
            "B_moments",
            handles,
        )
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        for i, (keys, labels, title) in enumerate(
            [
                (
                    ["mxy_cost", "wrist_rp_cost", "finger_cost", "increment_cost", "grip_cost", "force_cost"],
                    ["Mx + My", "Roll + pitch", "Fingers", "Increments", "Grip", "Force"],
                    "Mean weighted contribution per accepted solve",
                ),
                (
                    [
                        "pred_rms_nm",
                        "point_rms_nm",
                        "hand_rms_nm",
                        "couple_rms_nm",
                        "error_next_hand_point_rms_nm",
                        "error_next_hand_rms_nm",
                    ],
                    ["Predicted", "Point", "Full", "Couple", "Next error · point", "Next error · full"],
                    "RMS of XY moment vectors across all solves (N·m)",
                ),
            ]
        ):
            handles = []
            for j, k in enumerate(WEIGHTS):
                y = [np.mean([r[key] for r in c[k] if r["accepted"]]) if not i else info[k][key] for key in keys]
                if not i and j == 0:
                    y[1] = 0
                bar = axes[i].bar(np.arange(len(y)) + (j - 2) * 0.16, y, width=0.15, color=COLORS[j], label=k)
                handles.append(bar)
            axes[i].set_xticks(range(len(keys)), labels)
            axes[i].set_title(title)
            if not i:
                axes[i].set_yscale("log")
        finish(
            fig,
            "B  /  Cost and one-step prediction error",
            "Log costs omit zero B0 tracking. Errors include holds and use only matched predictions.",
            "B_cost",
            handles,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("baseline", type=Path, help="v3 comparison directory")
    args = parser.parse_args()
    folder = args.root / "report"
    folder.mkdir(exist_ok=True)
    data = collect(args.root, folder, args.baseline)
    figures(folder, *data)
    with zipfile.ZipFile(args.root / "report.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(folder.iterdir()):
            if p.is_file():
                z.write(p, p.name)


if __name__ == "__main__":
    main()
