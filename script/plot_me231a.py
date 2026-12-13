"""Summarize one fresh ME231A simulation batch, retaining failed and censored trials."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

METHODS = {"position": "Position", "coorgrasp": "CoorGrasp", "load_adaptive": "Adaptive"}
MASSES = (200, 400, 600, 800)
COLORS = ["#315682", "#c55b26", "#008270", "#86539c"]
PHASES = {
    "pregrasp": "Start",
    "grasp": "Grasp",
    "squeeze": "Squeeze",
    "lift": "Lift",
    "hold": "Hold",
    "place": "Descent",
    "release_1": "Unload",
    "release_2": "Open",
    "post_release_observation": "Observe",
}


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def summarize(root: Path) -> tuple:
    case = read(root / "case.json")
    result = read(root / "execution_report.json")
    meta = result["experiment"]
    case["runtime"] = meta
    data = [json.loads(line) for line in (root / "measurements.jsonl").read_text().splitlines()]
    events = [e for e in read(root / "events.json") if e["kind"] == "slip"]
    steps = read(root / "mpc_episode.json")["steps"] if case["mpc"] and (root / "mpc_episode.json").exists() else []
    diag = [r["diagnostics"] for r in steps if r["command"] is not None]
    times = [r["t_ctrl_opt"] for r in diag if "t_ctrl_opt" in r]
    solves = [r["solver"] for r in diag if "solver" in r]
    durations = {s["phase"]: s["actual_duration_s"] for s in result["phase_events"]}
    if "post_release_observation" in result:
        durations["post_release_observation"] = result["post_release_observation"]["actual_duration_s"]
    lift = [r for r in data if r["phase"] == "lift"]
    hold = [r for r in data if r["phase"] == "hold"]
    carry = [r for r in data if r["phase"] in ("lift", "hold", "place")]
    pre = [r for r in data if r["phase"] == "release_1"]

    def retained(r: dict) -> bool:
        return r["lift"] >= 0.03 and r["grip"] > 0 and not r["supported"]

    raised = bool(lift and retained(lift[-1]))
    held = raised and bool(hold) and durations.get("hold", 0) >= 2 - 1e-8 and all(map(retained, hold))
    dropped = False
    above = False
    for r in lift + hold:
        if above and not retained(r):
            dropped = True
        above |= retained(r)
    drift = rotation = None
    if carry:
        rel = np.array([r["relative"] for r in carry])
        drift = float(1000 * np.linalg.norm(rel[:, :3, 3] - rel[0, :3, 3], axis=1).max())
        rotation = float(np.degrees(Rotation.from_matrix(rel[:, :3, :3] @ rel[0, :3, :3].T).magnitude()).max())
    opened = "release_2" in durations
    error = result.get("error") or ""
    dropped = (
        dropped
        or error.startswith("drop:")
        or any(not r["grip"] and not r["supported"] for r in carry if r["phase"] == "place")
    )
    lost = bool(lift and lift[0]["grip"] > 0 and any(r["grip"] == 0 for r in lift + hold))
    outcome = result["status"]
    if error:
        outcome = error.split(":")[0]
    elif dropped:
        outcome = "drop"
    elif lost:
        outcome = "grasp_lost"
    elif not held:
        outcome = "hold_failed"
    gravity = result["gravity_environment"]
    weight = -gravity["object_force_world_n"][2] if gravity["mode"] == "object_only" else 9.81 * meta["mass_kg"]
    rejected = sum(not r["accepted"] for r in solves)
    row = dict(
        trial=root.name,
        method=case["controller"],
        mass_g=round(meta["mass_kg"] * 1000),
        candidate=case["candidate_id"],
        outcome=outcome,
        error=error or None,
        drop=dropped,
        grasp_lost=lost,
        lift_ok=raised,
        hold_ok=held,
        opened=opened,
        peak_lift_mm=max((1000 * r["lift"] for r in lift), default=None),
        hold_min_mm=min((1000 * r["lift"] for r in hold), default=None),
        grip_hold_n=float(np.mean([r["grip"] for r in hold])) if held else None,
        drift_mm=drift,
        drift_deg=rotation,
        slip_events=len(events),
        feedback_events=sum(e["action_s"] is not None for e in events),
        grip_pre_open_n=pre[-1]["grip"] if pre and opened else None,
        grip_unload_end_n=pre[-1]["grip"] if pre else None,
        support_deg=meta.get("first_support", {}).get("angle_deg"),
        unload_end_deg=pre[-1]["angle_deg"] if pre else None,
        pre_open_deg=pre[-1]["angle_deg"] if opened and pre else None,
        weight_n=weight,
        static_balance_error_n=float(np.mean([r["hand_fz"] + r["table_fz"] - weight for r in hold[len(hold) // 2 :]]))
        if held
        else None,
        solver_degraded=result["mpc"].get("solver_degraded"),
        adaptive_solves=len(solves),
        rejected_adaptive=rejected,
        mean_solve_ms=1000 * float(np.mean(times)) if times else None,
        **{phase + "_s": durations.get(phase) for phase in PHASES},
    )
    if (root / "replay.json").exists():
        replay = read(root / "replay.json")
        case["recording"] = str(root.resolve() / "replay.npz")
        case["first_violation"] = replay["first_violation"]
        end = [r for r in data if r["phase"] == "post_release_observation"]
        unloaded = [r for r in diag if r.get("phase") == "release_1" and "wrist_error" in r]
        row.update(
            replay=case["recording"],
            frames=replay["frames"],
            last_s=replay["end_s"],
            extension_deg=replay["extension_deg"],
            max_command_excess_deg=replay["command_excess_deg"],
            cmc_original_excess_deg=replay["peak_original_deg"][replay["joint_names"].index("right_pinky_CMC")],
            first_joint=(replay["first_violation"] or {}).get("joint"),
            first_violation_s=(replay["first_violation"] or {}).get("time_s"),
            gamma_cap_solves=sum(bool(r.get("cap_hits")) for r in diag),
            grip_latch_n=meta.get("grip_latch_n"),
            peak_z_unload_mm=max((1000 * abs(r["wrist_error"][2]) for r in unloaded), default=None),
            final_finger_error_rad=unloaded[-1].get("finger_error_rad") if unloaded else None,
            unload_hand_n=pre[-1]["hand_fz"] if pre else None,
            unload_table_n=pre[-1]["table_fz"] if pre else None,
            final_hand_n=end[-1]["hand_fz"] if end else None,
            final_table_n=end[-1]["table_fz"] if end else None,
            observation_height_span_mm=1000 * np.ptp([r["height"] for r in end]) if end else None,
        )
    return row, data, events, case


def shade(ax: object, data: list) -> None:
    for i, (phase, label) in enumerate(PHASES.items()):
        t = [r["time_s"] for r in data if r["phase"] == phase]
        if t:
            ax.axvspan(t[0], t[-1], color=("#e4eef5", "#f6efdf")[i % 2], alpha=0.7, zorder=-1)
            if t[-1] - t[0] > 1.0:
                ax.text(
                    (t[0] + t[-1]) / 2,
                    1.012,
                    label,
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    fontsize=8,
                    color="#365066",
                )


def figure(title: str, subtitle: str) -> tuple:
    fig, ax = plt.subplots(figsize=(10.8, 5.6))
    fig.subplots_adjust(left=0.095, right=0.965, bottom=0.15, top=0.77)
    fig.text(0.064, 0.916, title, fontsize=19, weight="bold", color="#142e45")
    fig.text(0.064, 0.851, subtitle, fontsize=10, color="#42596b")
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_xlabel("Simulation time (s)")
    return fig, ax


def diagnostics(batch: Path, output: Path) -> None:
    """Keep diagnostics outside the matched cohort. Include the last raw frames before each abort."""
    rows = []
    manifest = {}
    for index in sorted(batch.parent.glob("*/replay.json")):
        run = index.parent
        row, _, _, case = summarize(run)
        manifest[run.name] = case
        rows.append(row)
        if not run.name.startswith("trace_"):
            continue
        meta = read(index)
        first = meta["first_violation"]
        j = first["index"]
        stages = read(run / "execution_report.json")["phase_events"]
        lift = next(s["start_s"] for s in stages if s["phase"] == "lift")
        steps = [
            x["diagnostics"] for x in read(run / "mpc_episode.json")["steps"] if x["diagnostics"].get("phase") == "lift"
        ]
        times = np.array([d["time_s"] for d in steps])
        with np.load(run / "replay.npz") as f:
            t = f["time_s"]
            q = f["qpos"][:, meta["qpos_indices"][j]]
            vel = f["qvel"][:, meta["qvel_indices"][j]]
            cmd, ref, chosen = f["command"], f["nominal"], f["optimizer"]
            raw = f["candidate"]
            with (output / (run.name + ".csv")).open("w") as stream:
                w = csv.writer(stream)
                w.writerow(
                    [
                        "joint",
                        "time_s",
                        "lift_s",
                        "lower_rad",
                        "upper_rad",
                        "original_lower_rad",
                        "original_upper_rad",
                        "nominal_rad",
                        "slsqp_rad",
                        "policy_rad",
                        "command_rad",
                        "actual_rad",
                        "velocity_rad_s",
                        "actuator_nm",
                        "constraint_nm",
                        "arm_ref_step_rad",
                        "arm_command_step_rad",
                        "solver_decision",
                        "min_slack",
                        "cap_contacts",
                    ]
                )
                effort, external = f["torque"], f["constraint_torque"]
                for i in np.flatnonzero(t > lift + 1e-9):
                    k = max(0, np.searchsorted(times, t[i] - 1e-9) - 1)
                    step = steps[k]
                    w.writerow(
                        [
                            first["joint"],
                            t[i],
                            t[i] - lift,
                            *first["active_rad"],
                            *first["original_rad"],
                            ref[i, j],
                            raw[i, j],
                            chosen[i, j],
                            cmd[i, j],
                            q[i],
                            vel[i],
                            effort[i, j],
                            external[i, j],
                            np.linalg.norm(ref[i, 28:34] - ref[i - 1, 28:34]),
                            np.linalg.norm(cmd[i, 28:34] - cmd[i - 1, 28:34]),
                            step["solver"]["decision"],
                            step["solver"]["min_inequality_slack"],
                            len(step["cap_hits"]),
                        ]
                    )
    (output / "diagnostic_manifest.yaml").write_text(yaml.safe_dump(manifest))
    with (output / "diagnostics.csv").open("w") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def diagnostic_plots(batch: Path, adaptive: tuple, save: object) -> None:
    original = summarize(batch.parent / "original_400")
    fig, ax = figure(
        "Grip after the table supports the mug",
        "400 g   ·   Original joint ranges in both runs. Points mark the last measured grip before opening or timeout.",
    )
    for (row, series, _, case), label, color in zip((original, adaptive), ("Original", "v3"), (COLORS[1], COLORS[2])):
        start = case["runtime"]["support_s"]
        samples = [s for s in series if s["phase"] == "release_1"]
        t = [s["time_s"] - start for s in samples]
        grip = [s["grip"] for s in samples]
        ax.plot(t, grip, color=color, lw=2, label=label)
        ax.scatter(t[-1], grip[-1], color=color, s=40)
        end = "open" if row["opened"] else "timeout"
        ax.annotate(
            f"{grip[-1]:.3f} N · {end}",
            (t[-1], grip[-1]),
            xytext=(6, 13) if row["opened"] else (-4, 12),
            textcoords="offset points",
            ha="left" if row["opened"] else "right",
            color=color,
        )
    settings = adaptive[3]["runtime"]["settings"]
    a = settings["align_s"]
    ax.plot(
        [a, a + settings["ramp_s"], t[-1]],
        [adaptive[3]["runtime"]["grip_latch_n"], 0, 0],
        ls="--",
        color=COLORS[0],
        label="v3 grip target",
    )
    ax.axhline(settings["release_n"], ls=":", color="#555", label="Opening threshold")
    ax.set(xlabel="Time from confirmed support (s)", ylabel="Normal force (N)", ylim=(-1, None))
    ax.legend(frameon=False, ncol=2)
    save(fig, "release")
    fig, ax = figure(
        "Right pinky CMC during lift",
        "Original range 0–15°   ·   Commands stay in range. Measured excursions over 5° stop execution.",
    )
    ax.axhspan(0, 15, color="#dcefe7", alpha=0.6)
    ax.axhline(-5, color="#9a3534", ls=":", label="Lower stop threshold")
    for g, color in zip((600, 800), COLORS):
        run = batch.parent / f"trace_{g}"
        meta = read(run / "replay.json")
        lift = next(s["start_s"] for s in read(run / "execution_report.json")["phase_events"] if s["phase"] == "lift")
        with np.load(run / "replay.npz") as f:
            j = meta["first_violation"]["index"]
            time = f["time_s"] - lift
            mask = time >= -1e-9
            q = np.degrees(f["qpos"][:, meta["qpos_indices"][j]])
            ax.plot(time[mask], q[mask], color=color, lw=1.7, label=f"{g} g measured")
            ax.plot(time[mask], np.degrees(f["command"][mask, j]), ls="--", lw=1.4, color=color, label=f"{g} g applied")
            ax.scatter(time[-1], q[-1], color=color)
    ax.set(xlabel="Time since lift began (s)", ylabel="Joint angle (degrees)", ylim=(-7, 17))
    ax.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.38))
    fig.subplots_adjust(bottom=0.24)
    save(fig, "joint_diagnostics")


def plots(results: dict, output: Path, batch: Path | None = None) -> None:
    adaptive = [results[f"load_adaptive_{g}"] for g in MASSES]
    row, data, events, _ = adaptive[1]
    with PdfPages(output / "ME231A.pdf") as pdf:

        def save(fig: object, name: str) -> None:
            pdf.savefig(fig)
            fig.savefig(output / (name + ".png"), dpi=180)
            plt.close(fig)

        fig, ax = figure(
            "How the hand and table share the load",
            "Adaptive controller  /  400 g     ·     MuJoCo contact forces in world Z. "
            "Compare with weight only during static intervals.",
        )
        shade(ax, data)
        for c, k, label in zip(COLORS, ("hand_fz", "table_fz"), ("Hand on mug", "Table on mug")):
            ax.plot([r["time_s"] for r in data], [r[k] for r in data], color=c, lw=1.5, label=label)
        ax.axhline(row["weight_n"], ls="--", color="#49575c", lw=1, label="Weight")
        ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.31), frameon=False)
        ax.set_ylabel("Vertical force (N)")
        fig.subplots_adjust(bottom=0.22)
        save(fig, "support")
        if batch:
            diagnostic_plots(batch, adaptive[1], save)
        fig, ax = figure(
            "Grip through lift and placement",
            "Adaptive controller     ·     Curves end at the last measured sample. Shading follows the 400 g trial.",
        )
        shade(ax, data)
        for color, (r, series, _, _) in zip(COLORS, adaptive):
            ax.plot(
                [x["time_s"] for x in series],
                [x["grip"] for x in series],
                color=color,
                label=f"{r['mass_g']} g",
                lw=1.55,
            )
        ax.legend(frameon=False, ncol=4, loc="upper left")
        ax.set_ylabel("Total normal force (N)")
        ax.margins(y=0.16)
        ax.set_ylim(bottom=0)
        save(fig, "adaptive_grip")
        fig, ax = figure(
            "Grip during the two-second hold",
            "Mean force for retained holds only. Crosses in the lower band mark missing or failed holds. "
            "See the table for release outcomes.",
        )
        for i, ((method, label), color) in enumerate(zip(METHODS.items(), COLORS)):
            values = [results[f"{method}_{g}"][0]["grip_hold_n"] for g in MASSES]
            ax.plot(MASSES, values, color=color, label=label, marker="o", lw=2)
            for g, v in zip(MASSES, values):
                if v is None:
                    ax.scatter(g + (i - 1) * 17, -3, marker="x", s=75, color=color)
        ax.axhline(0, color="#708898", lw=0.7)
        ax.set(xticks=MASSES, xlabel="Mug mass (g)", ylabel="Mean normal force (N)")
        ax.set_ylim(bottom=-6, top=1.23 * ax.dataLim.ymax)
        ax.legend(frameon=False, ncol=3, loc="upper left")
        save(fig, "hold_by_mass")
        selected = max(adaptive, key=lambda item: len(item[2])) if any(a[2] for a in adaptive) else adaptive[1]
        r, series, ev, _ = selected
        fig, ax = figure(
            "Where the hand applies force",
            f"Adaptive controller  /  {r['mass_g']} g     ·     {len(ev)} local slip events. "
            "Each red tick marks a debounced event from simulation kinematics.",
        )
        shade(ax, series)
        for name, color in zip(series[0]["fingers"], [*COLORS, "#af820a", "#687884"]):
            ax.plot(
                [z["time_s"] for z in series],
                [z["fingers"][name] for z in series],
                color=color,
                label=name.title(),
                lw=1.4,
            )
        for event in ev:
            ax.axvline(event["time_s"], ymin=0.92, ymax=0.99, color="#bd2333", lw=0.8)
        ax.set_ylabel("Normal force (N)")
        ax.legend(frameon=False, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.31))
        fig.subplots_adjust(bottom=0.22)
        save(fig, "fingers")
        if "tilt_free" in results and "tilt_locked" in results:
            fig, ax = figure(
                "Base angle during tilted placement",
                "400 g   ·   5° nominal tilt during descent. Z correction enabled for both. "
                "Traces end before opening or at timeout.",
            )
            for key, label, color in zip(
                ("tilt_free", "tilt_locked"), ("Roll/pitch free", "Roll/pitch locked"), COLORS
            ):
                row, series, _, case = results[key]
                first = case["runtime"].get("first_support")
                if not first:
                    ax.plot([], [], color=color, label=label + "  /  no support")
                    continue
                samples = [s for s in series if s["phase"] in ("place", "release_1")]
                status = "pre-open" if row["opened"] else "no opening"
                ax.plot(
                    [s["time_s"] - first["time_s"] for s in samples],
                    [s["angle_deg"] for s in samples],
                    color=color,
                    lw=1.5,
                    ls="-" if key == "tilt_free" else "--",
                    label=f"{label}  /  {status}",
                )
                ax.scatter(0, first["angle_deg"], color=color, s=24)
            ax.axvline(0, color="#607483", lw=1, ls=":")
            ax.set(
                xlabel="Time from first table support (s)", ylabel="Mug base angle to table (degrees)", ylim=(0, None)
            )
            ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.31))
            fig.subplots_adjust(bottom=0.22)
            save(fig, "tilt")
        fig, ax = figure(
            "Single-trial results",
            "One fixed right-hand HUGS grasp per condition. Force targets differ during grasp establishment. "
            "All sensing is simulation ground truth.",
        )
        ax.axis("off")
        fig.subplots_adjust(left=0.055, right=0.945, bottom=0.16, top=0.81)

        def fmt(x: float | None) -> str:
            return "—" if x is None else f"{x:.1f}"

        rows = []
        for r, *_ in results.values():
            name = METHODS[r["method"]] if not r["trial"].startswith("tilt") else r["trial"].replace("_", " ").title()
            reason = r["outcome"].replace("_", " ")
            if r["solver_degraded"]:
                reason += " *"
            rows.append(
                [
                    name,
                    r["mass_g"],
                    fmt(r["hold_min_mm"]),
                    fmt(r["grip_hold_n"]),
                    fmt(r["drift_mm"]),
                    r["slip_events"],
                    f"{r['grip_unload_end_n']:.3f}"
                    if batch and r["grip_unload_end_n"] is not None
                    else fmt(r["grip_unload_end_n"]),
                    reason,
                ]
            )
        table = ax.table(
            cellText=rows,
            colLabels=["Method", "g", "Min mm", "Hold N", "Drift mm", "Slips", "End N", "Outcome"],
            colWidths=[0.14, 0.06, 0.09, 0.09, 0.1, 0.07, 0.08, 0.29],
            cellLoc="center",
            bbox=[0, 0, 1, 1],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        for (i, j), cell in table.get_celld().items():
            cell.set_edgecolor("white")
            cell.set_facecolor("#17374d" if not i else "#f0f5f8" if i % 2 else "#e4edf3")
            if not i:
                cell.set_text_props(color="white", weight="bold")
        fig.text(
            0.055,
            0.09,
            "Min mm = lowest hold height above pre-lift. Drift = peak translation relative to palm during carry. "
            "End N = residual at end of unloading.",
            fontsize=9,
        )
        fig.text(
            0.055,
            0.045,
            "— unavailable     * solver degradation     v3 uses original limits here. Range tests are separate."
            if batch
            else "— unavailable     * solver degradation     Tilt trials are separate 5° references. "
            "A release timeout prevents position opening.",
            fontsize=9,
        )
        save(fig, "table")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--v3", action="store_true", help="Include separate v3 release and range diagnostics")
    args = parser.parse_args()
    names = [f"{method}_{g}" for g in MASSES for method in METHODS]
    results = {n: summarize(args.batch / n) for n in names}
    if len({v[3]["plan_sha256"] for v in results.values()}) != 1:
        raise ValueError("The main comparison used different plans")
    for name in ("tilt_free", "tilt_locked"):
        if (args.batch / name / "execution_report.json").exists():
            results[name] = summarize(args.batch / name)
    args.output.mkdir(parents=True, exist_ok=False)
    report = [item[0] for item in results.values()]
    with (args.output / "summary.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    (args.output / "run_report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    (args.output / "run_manifest.yaml").write_text(yaml.safe_dump({n: v[3] for n, v in results.items()}))
    (args.output / "failures.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in report if r["outcome"] != "completed" or r["solver_degraded"])
    )
    if args.v3:
        if len({row["extension_deg"] for row in report}) != 1:
            raise ValueError("Range configuration differs between matched trials")
        diagnostics(args.batch, args.output)
    plots(results, args.output, args.batch if args.v3 else None)


if __name__ == "__main__":
    main()
