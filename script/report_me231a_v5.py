"""Audit ME231A v5 outcomes and publish the paired comparisons."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter

import numpy as np

if __package__:
    from .plot_me231a import summarize, read, METHODS, COLORS
else:
    from plot_me231a import summarize, read, METHODS, COLORS


def mean(seq):
    values = [x for x in seq if x is not None]
    return float(np.mean(values)) if values else None


def csvfile(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def airborne(f, base):
    mask = f["phase"] == "hold"
    if base is None or not np.any(mask):
        return False
    return bool(
        mask.sum() == 500
        and np.all(f["table_contacts"][mask] == 0)
        and np.all(f["grip"][mask] > 0)
        and np.all(f["height_m"][mask] >= base + 0.03)
    )


def evaluate(folder, signals=None):
    row, data, events, case = summarize(folder)
    result = read(folder / "execution_report.json")
    meta = result["experiment"]
    mpc = result["mpc"]
    rep = read(folder / "replay.json")
    episode = read(folder / "mpc_episode.json") if (folder / "mpc_episode.json").exists() else {}
    decisions = episode.get("solver_diagnostics", [])
    failures = [s for s in decisions if not s["accepted"]]
    diag = [s["diagnostics"] for s in episode.get("steps", []) if "minimum" in s["diagnostics"]]
    hold = [x for x in diag if x["phase"] == "hold"]
    carry = [x for x in diag if x["phase"] in ("hold", "lift")]
    pre = result["pre_lift_pose"]
    base = pre[2][3] if pre else None
    with np.load(folder / "replay.npz") as f:
        free = airborne(f, base)
        h = f["phase"] == "hold"
        loss = bool(np.any((f["grip"] <= 0) & np.isin(f["phase"], ["lift", "hold"])))
        table_frames = int(np.sum(f["table_contacts"][h] > 0))
        sat = int(f["saturated"].any(axis=1).sum())
        times = f["time_s"]
        start = times[0]
        if signals:
            f = {
                k: f[k]
                for k in (
                    "phase",
                    "grip",
                    "height_m",
                    "table_contacts",
                    "hand_contacts",
                    "hand_fz",
                    "table_fz",
                    "saturated",
                    "slips",
                    "normal_n",
                    "qpos",
                    "command",
                )
            }
            indices = rep["qpos_indices"][34:56]
            trace = []
            for i in range(len(times)):
                trace.append(
                    dict(
                        time_s=times[i],
                        phase=f["phase"][i],
                        grip_n=f["grip"][i],
                        height_m=f["height_m"][i],
                        table_contacts=f["table_contacts"][i],
                        hand_contacts=f["hand_contacts"][i],
                        hand_z_n=f["hand_fz"][i],
                        table_z_n=f["table_fz"][i],
                        saturated_joints=int(f["saturated"][i].sum()),
                        slips=f["slips"][i],
                        **{k + "_n": v for k, v in zip(meta["digits"], f["normal_n"][i])},
                        hand_tracking_rms_rad=float(
                            np.sqrt(np.mean((f["qpos"][i, indices] - f["command"][i, 34:56]) ** 2))
                        ),
                    )
                )
            csvfile(signals / "physics.csv", trace)
            csvfile(
                signals / "contacts.csv",
                [dict(time_s=x["time_s"], phase=x["phase"], **c) for x in data for c in x["contacts"]],
            )
            csvfile(
                signals / "measured.csv",
                [{k: v for k, v in x.items() if k not in ("contacts", "nominal_wrist", "wrist")} for x in data],
            )
            if diag:
                csvfile(
                    signals / "adaptive.csv",
                    [
                        dict(
                            time_s=x["time_s"],
                            phase=x["phase"],
                            floor_n=x["fmin"],
                            sum_bounds_n=sum(x["minimum"]),
                            per_contact_n=x["minimum"],
                            measured_n=x["current_sum_force"],
                            predicted_n=sum(x["predicted"][::3]),
                            shear_n=x["shear"],
                            gamma=x["gamma"],
                            tracks=x["tracks"],
                            decision=x["solver"]["decision"],
                        )
                        for x in diag
                    ],
                )
            if decisions:
                csvfile(
                    signals / "solver.csv", [{k: v for k, v in x.items() if k != "candidate_rad"} for x in decisions]
                )
    degraded = bool(mpc.get("solver_degraded") or failures or row["rejected_adaptive"])
    gate = mpc.get("native_termination", "not_reached" if case["mpc"] else "nominal")
    clean = bool(
        row["hold_ok"]
        and free
        and not degraded
        and not loss
        and result["status"] == "completed"
        and gate in ("native_complete", "nominal")
    )
    reason = (result.get("error") or "").split(":")[0]
    if result["status"] == "solver_degraded":
        reason = "solver_degraded"
    outcome = "clean" if clean else reason or ("grasp_lost" if loss else "degraded" if degraded else "hold_failed")
    fixture = case["fixture"]
    assert rep["extension_deg"] == 0 and rep["active_rad"] == rep["original_rad"]
    assert not any(x["phase"] not in ("pregrasp", "grasp", "squeeze", "lift", "hold") for x in result["phase_events"])
    assert case["actual_kg"] == row["mass_g"] / 1000 and meta["v4"] == "A0"
    if diag:
        np.testing.assert_allclose(meta["mpc_kp"][6:], [x["kp"] for x in meta["gains"]])
    assert all(x["fmin"] == 5 for x in carry)
    assert result["gravity_environment"]["global_gravity_enabled"] is False
    if mpc["controller"] == "coorgrasp":
        assert mpc["target_normal_force"] == 15
        cmds = np.array([x["command"][6:] for x in data if x["phase"] in ("lift", "hold")])
        if len(cmds):
            assert np.max(np.ptp(cmds, axis=0)) < 1e-10
    check = dict(
        plan=case["plan_sha256"],
        reset=case["reset"],
        gains=digest(meta["gains"]),
        settings=digest(case["settings"]),
        config=digest({k: v for k, v in case["config"].items() if k not in ("mass_kg", "mpc")}),
        unit_inertia=digest(case["unit_inertia"]),
        com=digest(meta["com"]),
        actual_kg=case["actual_kg"],
        mu=meta["sliding_friction"],
        inertia=meta["inertia"],
        gravity_n=result["gravity_environment"]["object_force_world_n"][2],
    )
    summary = dict(
        group=folder.parent.parent.name,
        shape=fixture.split("_")[0],
        fixture=fixture,
        candidate=row["candidate"],
        mass_g=row["mass_g"],
        method=row["method"],
        clean=clean,
        outcome=outcome,
        gate=gate,
        gate_digits=mpc.get("native_completion", {}).get("contacting_fingers"),
        lift_ok=row["lift_ok"],
        v3_hold=row["hold_ok"],
        airborne=free,
        table_frames=table_frames,
        grasp_loss=loss,
        degraded=degraded,
        rejected=len(failures),
        joint_abort=reason == "live_joint_limit_overshoot",
        first_joint=row["first_joint"],
        error=row["error"],
        saturated_frames=sat,
        grip_n=row["grip_hold_n"] if clean else None,
        drift_mm=row["drift_mm"],
        drift_deg=row["drift_deg"],
        hold_min_mm=row["hold_min_mm"],
        peak_lift_mm=row["peak_lift_mm"],
        floor_n=mean(x["fmin"] for x in hold),
        bound_sum_n=mean(sum(x["minimum"]) for x in hold),
        predicted_n=mean(sum(x["predicted"][::3]) for x in hold),
        shear_sum_n=mean(sum(x["shear"]) for x in hold),
        carry_peak_gamma=max((g for x in carry for g in x["gamma"]), default=None),
        cap_hits=row["gamma_cap_solves"],
        slip_events=len(events),
        feedback=row["feedback_events"],
        start_s=start,
        elapsed_s=times[-1] - start,
        hold_s=row["hold_s"],
        end_s=row["last_s"],
        frames=row["frames"],
        raw=str(folder.resolve()),
        **check,
    )
    return summary


def aggregate(rows):
    groups = []
    for shape in ["All", *sorted({r["shape"] for r in rows})]:
        for mass in sorted({r["mass_g"] for r in rows}):
            for method in METHODS:
                cases = [
                    r for r in rows if r["mass_g"] == mass and r["method"] == method and shape in ("All", r["shape"])
                ]
                clean = [r for r in cases if r["clean"]]
                groups.append(
                    dict(
                        shape=shape,
                        mass_g=mass,
                        method=method,
                        n=len(cases),
                        clean=len(clean),
                        lifts=sum(r["lift_ok"] for r in cases),
                        v3_holds=sum(r["v3_hold"] for r in cases),
                        degraded=sum(r["degraded"] for r in cases),
                        joint_aborts=sum(r["joint_abort"] for r in cases),
                        grip_n=mean(r["grip_n"] for r in clean),
                        mm=mean(r["drift_mm"] for r in clean),
                        deg=mean(r["drift_deg"] for r in clean),
                        failures=dict(Counter(r["outcome"] for r in cases if not r["clean"])),
                    )
                )
    return groups


def paired(rows):
    pairs = []
    for name, mass in sorted({(x["fixture"], x["mass_g"]) for x in rows}):
        group = {r["method"]: r for r in rows if r["fixture"] == name and r["mass_g"] == mass}
        adaptive = group["load_adaptive"]
        for method in ("position", "coorgrasp"):
            ref = group[method]
            both = adaptive["clean"] and ref["clean"]
            pairs.append(
                dict(
                    fixture=name,
                    mass_g=mass,
                    baseline=method,
                    paired_clean=both,
                    adaptive=adaptive["outcome"],
                    reference=ref["outcome"],
                    **{
                        "adaptive_minus_" + k: adaptive[k] - ref[k] if both else None
                        for k in ("grip_n", "drift_mm", "drift_deg")
                    },
                )
            )
    return pairs


def audit(root, group):
    manifest = read(root / ("eligible.json" if group != "followup" else "selected.json"))
    rows = []
    for name, sha in manifest.items():
        assert hashlib.sha256((root / "plans" / (name + ".json")).read_bytes()).hexdigest() == sha
        for mass in {"primary": [200, 600], "extra": [300, 500], "followup": [400, 800]}[group]:
            for method in METHODS:
                path = root / group / name / f"{method}_{mass}"
                assert (path / "done.json").exists(), path
                row = evaluate(path)
                assert (row["fixture"], row["mass_g"], row["method"], row["plan"]) == (name, mass, method, sha)
                rows.append(row)
    verify(rows)
    dest = root / "report"
    csvfile(dest / (group + ".csv"), rows)
    csvfile(dest / (group + "_pairs.csv"), paired(rows))
    counts = aggregate(rows)
    csvfile(dest / (group + "_counts.csv"), counts)
    for r in counts:
        print(r["shape"], r["mass_g"], r["method"], r["clean"], "/", r["n"], r["failures"])
    print("Fixture   mass     Position / CoorGrasp / Adaptive   (N, mm, deg) ")
    for a, b, c in zip(rows[::3], rows[1::3], rows[2::3]):
        print(
            a["fixture"],
            a["mass_g"],
            *[
                f"{r['grip_n']:.2f},{r['drift_mm']:.2f},{r['drift_deg']:.1f}" if r["clean"] else r["outcome"][:13]
                for r in (a, b, c)
            ],
        )
    (root / (group + "_audit.json")).write_text(json.dumps(rows, indent=2, allow_nan=False))
    return rows


def verify(rows):
    assert len({r["gains"] for r in rows}) == len({r["config"] for r in rows}) == 1
    for name in {r["fixture"] for r in rows}:
        group = [r for r in rows if r["fixture"] == name]
        for key in ("plan", "reset", "com", "unit_inertia"):
            assert len({r[key] for r in group}) == 1, (name, key)
    for method in METHODS:
        assert len({r["settings"] for r in rows if r["method"] == method}) == 1


def signals(root, selected):
    for r in selected:
        p = Path(r["raw"])
        d = root / "report" / "signals" / r["fixture"] / p.name
        if not (d / "index.json").exists():
            result = evaluate(p, d)
            assert result == r
            (d / "index.json").write_text(json.dumps(r, indent=2))
    csvfile(root / "report" / "series.csv", selected)


def thumbnails(root, primary):
    if __package__:
        from .video_me231a_v5 import Camera
    else:
        from video_me231a_v5 import Camera
    folder = root / "report" / "thumbnails"
    folder.mkdir(exist_ok=True)
    for shape in ("book", "mug", "bowl", "detergent"):
        rows = [r for r in primary if r["shape"] == shape and r["method"] == "position" and r["mass_g"] == 200]
        camera = Camera(Path(rows[0]["raw"]), 330, 300)
        for r in rows:
            p = Path(r["raw"])
            with np.load(p / "replay.npz") as f:
                i = np.flatnonzero(f["phase"] == "grasp")[-1]
                q = f["qpos"][i]
            camera.center(q)
            camera.cam.lookat[2] -= 0.04
            camera.cam.distance = 0.54 if shape == "detergent" else 0.40
            camera.cam.elevation = -18
            hand = camera.data.body("right_hand_flange").xpos - camera.data.body("object").xpos
            camera.cam.azimuth = np.degrees(np.arctan2(hand[1], hand[0])) + 60
            camera.render(q).save(folder / (r["fixture"] + ".jpg"), quality=91)
        camera.renderer.close()


def select(root):
    """Freeze the two examples from primary outcomes alone."""
    rows = read(root / "primary_audit.json")
    pairs = paired(rows)
    heavy = [
        r
        for r in pairs
        if r["baseline"] == "coorgrasp"
        and r["mass_g"] == 600
        and r["adaptive"] == "clean"
        and r["reference"] != "clean"
    ]
    mug = heavy[0]["fixture"]
    light = [
        r
        for r in pairs
        if r["baseline"] == "position"
        and r["mass_g"] == 200
        and r["paired_clean"]
        and r["fixture"].split("_")[0] != mug.split("_")[0]
    ]
    bowl = min(light, key=lambda r: r["adaptive_minus_grip_n"])["fixture"]
    frozen = read(root / "eligible.json")
    selection = {k: frozen[k] for k in (bowl, mug)}
    path = root / "selected.json"
    if path.exists():
        assert read(path) == selection
    else:
        path.write_text(json.dumps(selection, indent=2))


def report(root):
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    import shutil
    import zipfile

    dest = root / "report"
    primary = read(root / "primary_audit.json")
    follow = read(root / "followup_audit.json")
    extra = read(root / "extra_audit.json") if (root / "extra_audit.json").exists() else []
    verify(primary + follow + extra)
    fixtures = read(root / "selected.json")
    assert list(fixtures) == ["bowl_c0234", "mug_c0245"]
    selected = sorted(
        [r for r in primary + follow + extra if r["fixture"] in fixtures],
        key=lambda r: (r["fixture"], r["mass_g"], list(METHODS).index(r["method"])),
    )
    assert len(selected) == (36 if extra else 24)
    regression = [evaluate(path.parent) for path in sorted((root / "regression").glob("*/*/done.json"))]
    verify(primary + follow + extra + regression)
    (root / "regression_audit.json").write_text(json.dumps(regression, indent=2))
    csvfile(dest / "regression.csv", regression)
    comparisons = []
    groups = {}
    for row in primary + follow + extra + regression:
        key = (row["group"], row["fixture"], row["mass_g"])
        groups.setdefault(key, {})[row["method"]] = row
    for (group, name, mass), trials in groups.items():
        position, base, adaptive = (trials[m] for m in METHODS)
        less = position["clean"] and adaptive["clean"] and adaptive["grip_n"] < position["grip_n"]
        comparisons.append(
            dict(
                group=group,
                fixture=name,
                mass_g=mass,
                position_n=position["grip_n"],
                coorgrasp_n=base["grip_n"],
                adaptive_n=adaptive["grip_n"],
                coorgrasp_slips=base["slip_events"],
                coorgrasp_lost=base["grasp_loss"],
                adaptive_clean_and_lower=less,
                all_three=less and base["grasp_loss"],
            )
        )
    csvfile(dest / "three_way.csv", comparisons)
    signals(root, selected)
    thumbnails(root, primary)
    logs = read(root / "eligibility.json")
    csvfile(dest / "screening.csv", logs)
    for file in ("eligible.json", "selected.json", "regression.json"):
        shutil.copyfile(root / file, dest / file)
    shutil.copytree(root / "plans", dest / "plans", dirs_exist_ok=True)
    fixture_dir = root / "primary/mug_c0245/load_adaptive_600"
    gains = read(fixture_dir / "replay.json")["experiment"]["gains"]
    csvfile(dest / "A0_gains.csv", gains)
    settings = {m: read(fixture_dir.with_name(m + "_600") / "case.json")["settings"] for m in METHODS}
    (dest / "controllers.json").write_text(json.dumps(settings, indent=2))
    (dest / "effective_config.json").write_text(json.dumps(read(fixture_dir / "case.json")["config"], indent=2))
    csvfile(dest / "failures.csv", [r for r in primary + follow + extra if not r["clean"]])
    colors = COLORS[:3]
    ink = "#132d46"
    gray = "#465e74"
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": gray,
            "text.color": ink,
            "axes.titlecolor": ink,
            "axes.edgecolor": "#ccdae3",
            "xtick.color": gray,
            "ytick.color": gray,
            "pdf.fonttype": 42,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.18,
        }
    )
    pdf = PdfPages(dest / "ME231A_grasp.pdf")
    pages = []

    def page(title, sub):
        fig = plt.figure(figsize=(13, 8))
        fig.text(
            0.052,
            0.945,
            "ME231A     /     A     •     GRASPING                                      MUJOCO     /     V5",
            fontsize=10,
            weight="bold",
            color=colors[2],
        )
        fig.text(0.05, 0.874, title, fontsize=22, weight="bold")
        fig.text(0.052, 0.826, sub, fontsize=11, color=gray)
        return fig

    def save(fig, name, note):
        pages.append(name)
        fig.text(0.052, 0.04, note, fontsize=9, color=gray)
        fig.text(0.95, 0.04, f"{len(pages):02}", ha="right", weight="bold")
        pdf.savefig(fig)
        fig.savefig(dest / (name + ".png"), dpi=145)
        plt.close(fig)

    def key(fig):
        for x, c, m in zip((0.56, 0.675, 0.81), colors, METHODS.values()):
            fig.text(x, 0.94, "●  " + m, color=c, weight="bold")

    def table(fig, box, data, widths):
        ax = fig.add_axes(box)
        ax.axis("off")
        t = ax.table(cellText=data[1:], colLabels=data[0], colWidths=widths, cellLoc="center", bbox=[0, 0, 1, 1])
        t.auto_set_font_size(False)
        t.set_fontsize(10)
        for (i, j), cell in t.get_celld().items():
            cell.set_edgecolor("white")
            cell.set_facecolor(ink if not i else "#ebf2f6" if i % 2 else "#f7f9fa")
            cell.set_text_props(color="white" if not i else ink, weight="bold" if not i or not j else "normal")

    counts = aggregate(primary)
    fig = page(
        "Position retained the most 600 g loads",
        "19 frozen grasps across four meshes   /   114 primary trials   /   Clean airborne holds per attempted grasp",
    )
    data = [["Shape", "Mass", "Position", "CoorGrasp", "Adaptive"]]
    for a, b, c in zip(counts[::3], counts[1::3], counts[2::3]):
        data.append([a["shape"].title(), f"{a['mass_g']} g", *[f"{r['clean']} / {r['n']}" for r in (a, b, c)]])
    table(fig, [0.05, 0.17, 0.48, 0.59], data, [0.23, 0.15, 0.2, 0.23, 0.19])

    def paragraph(y, title, lines):
        fig.text(0.565, y, title, weight="bold", fontsize=13)
        fig.text(0.565, y - 0.04, lines, va="top", linespacing=1.48, fontsize=10.5, color=gray)

    paragraph(
        0.73,
        "Light loads    /    Six matched holds",
        "Adaptive used less grip than Position in four of six pairs.\nMean paired differences were −12.21"
        " N, +0.88 mm and\n+0.42° of peak drift. CoorGrasp held 14 of 19 grasps.",
    )
    paragraph(
        0.50,
        "Heavy loads    /    One adaptive hold",
        "CoorGrasp retained none. Position retained six and\nperformed better on the one grasp Adaptive "
        "retained.\nNo single grasp demonstrated both hypotheses.",
    )
    paragraph(
        0.28,
        "Where Adaptive stopped at 600 g",
        "Seven missed the grasp gate, five crossed joint limits,\nfive ended degraded and one lost "
        "contact. Solver issues\noverlap these outcomes in 15 of 19 trials.",
    )
    save(
        fig,
        "01_coverage",
        "Screening denominators exclude three regression checks and twelve follow-up trials. Grip means "
        "use clean holds only.",
    )
    fig = page(
        "Eligibility was frozen before the controller comparison",
        "400 cached right_full samples   /   Each tile shows the end of Grasp in the 200 g Position recording.",
    )
    for i, shape in enumerate(("book", "mug", "bowl", "detergent")):
        items = [x for x in logs if x["reason"] == "eligible" and x["fixture"].startswith(shape)]
        y = 0.615 - 0.177 * i
        fig.text(0.055, y + 0.09, shape.title(), fontsize=13, weight="bold")
        fig.text(0.055, y + 0.048, f"Scale {items[0]['scale']:.3f}   •   {len(items)} / 100", fontsize=9, color=gray)
        for j, item in enumerate(items):
            ax = fig.add_axes([0.215 + 0.146 * j, y, 0.136, 0.154])
            ax.imshow(plt.imread(dest / "thumbnails" / (item["fixture"] + ".jpg")))
            ax.axis("off")
            ax.text(
                0.04,
                0.92,
                item["fixture"].split("_")[-1],
                transform=ax.transAxes,
                color="white",
                va="top",
                weight="bold",
                bbox=dict(color=ink, pad=2),
            )
    save(
        fig,
        "02_grasps",
        "Book substitutes for the oversized box. Bowl is inverted. The preserved mug control c0263 starts"
        " with 1.12 mm overlap. All new grasps start clear.",
    )
    fig = page(
        "Force savings varied with grasp geometry",
        "Adaptive minus Position at 200 g   /   Only identical grasps with clean holds from both methods "
        "enter this comparison.",
    )
    light = [r for r in paired(primary) if r["mass_g"] == 200 and r["baseline"] == "position" and r["paired_clean"]]
    csvfile(dest / "light_matched.csv", light)
    for i, (field, label) in enumerate(
        zip(("grip_n", "drift_mm", "drift_deg"), ("Mean grip  (N)", "Peak displacement  (mm)", "Peak rotation  (deg)"))
    ):
        ax = fig.add_axes([0.155 + 0.28 * i, 0.25, 0.235, 0.48])
        vals = [r["adaptive_minus_" + field] for r in light]
        ax.barh(range(len(vals)), vals, height=0.56, color=[colors[2] if x < 0 else colors[1] for x in vals])
        ax.axvline(0, color=ink, lw=1)
        ax.set_yticks(range(len(vals)), [r["fixture"] if i == 0 else "" for r in light])
        ax.invert_yaxis()
        ax.set_title(label, pad=12)
        ax.set_xlabel(f"Mean change   {mean(vals):+.2f}", weight="bold")
    fig.text(
        0.155,
        0.12,
        "Negative values favor Adaptive. The largest paired saving was on mug c0249, which ended degraded at 600 g.",
        fontsize=11,
    )
    save(
        fig,
        "03_drift",
        "Drift is the maximum palm-relative translation or rotation change from the first Lift sample "
        "through Hold, sampled at 50 Hz.",
    )
    fig = page(
        "Grip across masses for the two selected grasps",
        "Selected examples only   /   Dots show clean mean grip. Crosses in the lower bands indicate "
        "failed or degraded trials.",
    )
    key(fig)
    for i, fixture in enumerate(fixtures):
        x = 0.095 + 0.47 * i
        ax = fig.add_axes([x, 0.34, 0.38, 0.39])
        fail = fig.add_axes([x, 0.16, 0.38, 0.125], sharex=ax)
        ax.set_title(fixture.replace("_", "  /  ").title(), pad=12)
        ax.set_ylabel("Total normal force  (N)")
        ax.set_ylim(0, max(82, 1.1 * max(r["grip_n"] or 0 for r in selected)))
        ax.set_xticks(sorted({r["mass_g"] for r in selected}))
        ax.set_xlim(150, 850)
        ax.tick_params(labelbottom=False)
        fail.set_xlabel("Mass  (g)")
        fail.set_yticks([2, 1, 0], ["Pos.", "Coor.", "Adapt."])
        fail.set_ylim(-0.5, 2.5)
        for j, method in enumerate(METHODS):
            trial = [r for r in selected if r["fixture"] == fixture and r["method"] == method]
            ax.plot(
                [r["mass_g"] for r in trial],
                [r["grip_n"] if r["clean"] else np.nan for r in trial],
                "o-",
                ms=8,
                c=colors[j],
            )
            for r in trial:
                if not r["clean"]:
                    fail.scatter(r["mass_g"], 2 - j, marker="x", color=colors[j], s=76, lw=2)
    save(
        fig,
        "04_grip_mass",
        "200 and 600 g were screened first. The 400 and 800 g trials were added only after selection. "
        "Position alone held both 800 g examples.",
    )
    for page_num, (fixture, mass) in enumerate(zip(fixtures, (200, 600)), 5):
        bowl = mass == 200
        fig = page(
            "Less grip, slightly more translation" if bowl else "Retention with a higher force cost",
            f"{fixture}    /    {mass} g    /    Measured force and height on the same elapsed simulation clock",
        )
        key(fig)
        rows = [r for r in selected if r["fixture"] == fixture and r["mass_g"] == mass]
        ax = fig.add_axes([0.09, 0.49, 0.51, 0.25])
        lower = fig.add_axes([0.09, 0.17, 0.51, 0.25])
        for j, r in enumerate(rows):
            p = Path(r["raw"])
            measured = [json.loads(line) for line in (p / "measurements.jsonl").read_text().splitlines()]
            t = np.array([s["time_s"] for s in measured]) - r["start_s"]
            ax.plot(t, [s["grip"] for s in measured], c=colors[j], lw=1.6)
            lower.plot(t, [(s["height"] - measured[0]["height"]) * 1000 for s in measured], c=colors[j], lw=1.7)
            fig.text(0.65, 0.73 - 0.145 * j, list(METHODS.values())[j], color=colors[j], fontsize=13, weight="bold")
            body = (
                f"{r['grip_n']:.2f} N mean grip\n{r['drift_mm']:.2f} mm   /   {r['drift_deg']:.2f}° peak drift"
                if r["clean"]
                else "Grasp lost during lift\nTable carried the full load by Hold"
            )
            fig.text(0.65, 0.69 - 0.145 * j, body, va="top", fontsize=11, linespacing=1.45)
        ax.set_ylabel("Normal force  (N)")
        lower.set_ylabel("Height change  (mm)")
        lower.set_xlabel("Elapsed time  (s)")
        for a in (ax, lower):
            a.axvspan(9.8, 11.8, color=colors[2], alpha=0.08)
            a.set_xlim(0, 12.05)
        fig.text(
            0.65,
            0.23,
            "No slip events in this adaptive run.\nThe margin stayed at 1.2.",
            weight="bold",
            color=gray,
            linespacing=1.5,
        )
        save(
            fig,
            f"0{page_num}_{fixture}",
            "Shading marks Adaptive Hold. Height uses the initial mesh origin here. The retention gate uses "
            "the pre-lift origin.",
        )
    fig = page(
        "Why can Position hold the mug with less grip?",
        "Mug c0245  /  600 g  /  Both successful hands supply about 6 N upward. Contact normal forces add"
        " as magnitudes.",
    )
    ax = fig.add_axes([0.083, 0.24, 0.43, 0.5])
    force = []
    for j, method in enumerate(("position", "load_adaptive")):
        path = fixture_dir.with_name(method + "_600")
        rows = [json.loads(line) for line in (path / "measurements.jsonl").read_text().splitlines()]
        h = [r for r in rows if r["phase"] == "hold"]
        digits = ("thumb", "index", "middle", "ring", "pinky")
        vals = [mean(r["fingers"][k] for r in h) for k in digits]
        ax.bar(np.arange(5) + j * 0.36 - 0.18, vals, width=0.35, color=colors[2 * j], label=METHODS[method])
        force.append(
            dict(
                method=method,
                **dict(zip(digits, vals)),
                up_n=mean(r["hand_fz"] for r in h),
                sum_shear_n=mean(sum(c["shear"] for c in r["contacts"]) for r in h),
            )
        )
    csvfile(dest / "mug_600g_loads.csv", force)
    ax.set_xticks(np.arange(5), [k.title() for k in digits])
    ax.set_ylabel("Mean normal force  (N)")
    ax.legend(frameon=False)
    paragraph(
        0.735,
        "Measured contact loads",
        "Five digits shared the load under Position. Adaptive\nloaded three. Summed shear magnitudes were"
        " 10.61 N\nand 20.48 N respectively. Components can cancel.",
    )
    paragraph(
        0.51,
        "Controller response",
        "Adaptive required at least 1.2 × local shear / 0.5 at\neach contact. These bounds summed to "
        "49.13 N on\naverage. The independent global floor stayed at 5 N.",
    )
    paragraph(
        0.285,
        "Torque limits and interpretation",
        "Thumb CMC AA, index PIP and middle DIP saturated\nthroughout Adaptive Hold. No Position joint "
        "saturated.\nThis association alone cannot establish causality.",
    )
    save(
        fig,
        "07_mug_forces",
        "Adaptive predicted 73.51 N on average and measured 73.46 N. Bounds constrain predictions. They "
        "do not specify the realized total.",
    )
    fig = page(
        "Local force bounds and measured grip",
        "Adaptive only   /   Clean mean grip, mean sum of local lower bounds at Hold solves, and carry feedback events",
    )
    data = [["Fixture", "Mass", "Clean grip", "Σ bounds", "Peak γ", "Slips / applied", "Outcome"]]
    for r in selected:
        if r["method"] != "load_adaptive":
            continue

        def fmt(v):
            return "—" if v is None else f"{v:.2f} N"

        data.append(
            [
                r["fixture"],
                f"{r['mass_g']} g",
                fmt(r["grip_n"]),
                fmt(r["bound_sum_n"]),
                f"{r['carry_peak_gamma']:.1f}" if r["carry_peak_gamma"] is not None else "—",
                f"{r['slip_events']} / {r['feedback']}",
                {
                    "clean": "Held",
                    "solver_degraded": "Degraded",
                    "live_joint_limit_overshoot": "Joint abort",
                    "missing_grasp": "Gate failed",
                    "drop": "Contact lost",
                    "grasp_lost": "Grasp lost",
                }.get(r["outcome"], "Failed"),
            ]
        )
    table(fig, [0.052, 0.295, 0.89, 0.49], data, [0.16, 0.09, 0.13, 0.13, 0.10, 0.18, 0.21])
    fig.text(
        0.055,
        0.22,
        "Bowl, 200 to 400 g     /     Mean grip rose by 21.46 N. Summed bounds rose by 21.49 N without a "
        "margin change.",
        weight="bold",
        fontsize=12,
    )
    fig.text(
        0.055,
        0.15,
        "A slip event requires local tangential speed above 5 mm/s for 30 ms. A surviving track can raise"
        " γ by 0.2 up to 2.0.\nThe controller keeps the pre-onset shear as a minimum for 0.5 s. Events on"
        " lost tracks may never affect a solve.",
        fontsize=11,
        linespacing=1.45,
    )
    save(
        fig,
        "08_bounds",
        "All Lift and Hold solves used the 5 N global floor. Bounds can be logged even when a solve is "
        "rejected. Missing Hold values remain blank.",
    )
    if extra:
        fig = page(
            "Additional trials at 300 and 500 g",
            "Same 19 grasps   /   114 additional trials   /   These trials did not influence the original selection.",
        )
        data = [["Shape", "Mass", "Position", "CoorGrasp", "Adaptive"]]
        counts = aggregate(extra)
        for a, b, c in zip(counts[::3], counts[1::3], counts[2::3]):
            data.append([a["shape"].title(), f"{a['mass_g']} g", *[f"{r['clean']} / {r['n']}" for r in (a, b, c)]])
        table(fig, [0.05, 0.17, 0.48, 0.59], data, [0.23, 0.15, 0.2, 0.23, 0.19])
        matches = [r for r in comparisons if r["all_three"]]
        paragraph(
            0.73,
            "Three conditions on one grasp",
            "Position and Adaptive must both hold. Adaptive must\nuse less mean force. CoorGrasp "
            "must lose hand contact.\nLocal slip events alone do not qualify.",
        )
        paragraph(
            0.50,
            "Matched results",
            f"{len(matches)} of {len(comparisons)} groups met all three conditions.\n"
            + (
                "\n".join(f"{r['fixture']}   /   {r['mass_g']} g" for r in matches[:3])
                if matches
                else "The full set includes the regression and follow-ups.\nSee three_way.csv for every outcome."
            ),
        )
        paragraph(
            0.28,
            "Mug c0249 at 300 g",
            "All three held. Adaptive used 11.71 N vs 44.85 N for\nPosition. Its peak translation "
            "increased from 0.58 to\n1.58 mm. CoorGrasp used 13.93 N with 2.06 mm drift.",
        )
        save(
            fig,
            "09_extra",
            "All mean forces use clean holds. The original two examples and 20 s comparison remain unchanged.",
        )

        fig = page(
            "Mug grip depends on mass and contact geometry",
            "Five grasps at each of four common masses   /   Position and Adaptive compared only "
            "on matched clean holds",
        )
        data = [
            [
                "Mass",
                "Position",
                "CoorGrasp",
                "Adaptive",
                "Pairs",
                "Pos. grip",
                "Adap. grip",
                "Pos. drift",
                "Adap. drift",
            ]
        ]
        summaries = []
        for mass in (200, 300, 500, 600, "200 + 600", "All four"):
            rows = [
                r
                for r in primary + extra
                if r["shape"] == "mug"
                and (mass == "All four" or (mass == "200 + 600" and r["group"] == "primary") or r["mass_g"] == mass)
            ]
            group = {
                k: {(r["fixture"], r["mass_g"]): r for r in rows if r["method"] == k and r["clean"]} for k in METHODS
            }
            common = sorted(set(group["position"]) & set(group["load_adaptive"]))
            numbers = [
                mean(group[method][k][field] for k in common)
                for field in ("grip_n", "drift_mm")
                for method in ("position", "load_adaptive")
            ]
            totals = [len(v) for v in group.values()]
            data.append(
                [
                    f"{mass} g" if mass != "All four" else mass,
                    *[f"{n} / {len(rows) // 3}" for n in totals],
                    str(len(common)),
                    *["—" if v is None else f"{v:.2f} " + ("N" if j < 2 else "mm") for j, v in enumerate(numbers)],
                ]
            )
            summaries.append(
                dict(
                    mass=mass,
                    n=len(rows) // 3,
                    position=totals[0],
                    coorgrasp=totals[1],
                    adaptive=totals[2],
                    pairs=len(common),
                    position_n=numbers[0],
                    adaptive_n=numbers[1],
                    position_mm=numbers[2],
                    adaptive_mm=numbers[3],
                )
            )
        csvfile(dest / "mug_pairs.csv", summaries)
        table(fig, [0.052, 0.415, 0.89, 0.335], data, [0.13, 0.105, 0.12, 0.11, 0.075, 0.11, 0.11, 0.12, 0.12])
        fig.text(0.055, 0.325, "What the average means", weight="bold", fontsize=14)
        fig.text(
            0.055,
            0.255,
            "Each matched grasp and mass receives equal weight. The original 200 and 600 g screen "
            "had three matched holds.\n"
            "Adaptive used 8.5% less mean force in those pairs, but its mean peak drift was "
            "higher. Neither average includes failures.",
            fontsize=11,
            linespacing=1.5,
        )
        fig.text(
            0.055,
            0.155,
            "At 500 g none of the five Adaptive trials passed. The missing force and drift entries"
            " have no measured clean hold.",
            fontsize=11,
            color=gray,
        )
        save(
            fig,
            "10_mug_pairs",
            "The 400 and 800 g examples had different coverage. They remain in the separate series"
            " and regression files.",
        )

    pdf.close()
    shutil.copyfile(root / "eligibility.json", dest / "eligibility.json")
    (dest / "README.md").write_text(instructions(root))
    with zipfile.ZipFile(root / "report.zip", "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for file in sorted(dest.rglob("*")):
            if file.is_file():
                z.write(file, file.relative_to(dest))


def instructions(root):
    return f"""# ME231A v5 grasp comparison

Read ME231A_grasp.pdf first. The primary and followup CSVs use separate denominators.
Each primary row is one scene, grasp, mass and method. The raw column gives the absolute recording directory.
See three_way.csv for same-grasp comparisons. Local slip alone is insufficient to establish loss.
The extra CSVs record the later 300 and 500 g extension across all frozen grasps.
The separate extra_check folder records a repeat of the 400 g smoke test and the package snapshot it used.
Each paired row is Adaptive minus the indicated baseline on the same fixture and mass, only if both held cleanly.

## Protocol and limits

- This is a simulated, geometry-selected set of 19 grasps. It does not estimate population performance.
- Each shape uses one complete-mesh snapshot with convex collision pieces and all 100 right_full HUGS samples
  in original_auto.npz. Decoding was checked against the exported top ten. The standard squeeze extrapolation
  is 2.0.
- The book (116 × 157 × 31 mm mesh extents) replaces the smallest cached box (246 × 75 × 343 mm). Mug,
  inverted bowl and detergent mesh extents are 99 × 132 × 134, 126 × 95 × 126 and 182 × 90 × 260 mm. No
  required mesh was missing.
- Selection checks source joint limits, endpoint IK, sampled collision policy on the approach and vertical
  lift, and opposing thumb and other finger contact normals at Squeeze. Finite samples cannot guarantee
  continuous clearance. New grasps reject hand/object or hand/table overlap at Pregrasp. The original c0263
  control preserves its 1.12 mm overlap and original V3 lift reference.
- The control or highest likelihood feasible pose seeds farthest-point selection. Distance uses flange xyz in
  meters and 0.05 times the flattened rotation matrix. Distances below 0.01 are considered near duplicates.
  There were only four eligible detergent grasps. See screening.csv for every exclusion and reserve.
- A fresh ObjectScene and SimulationExecutor restore the same settled snapshot and pregrasp for every trial.
  Three original 400 g regression traces agree exactly through Hold on timestamps, phase, qpos, commands and
  grip.
- Pregrasp lasts 0.4 s. The nominal Grasp and Squeeze timing is shared. The existing MPC completion gate can
  extend Squeeze. Lift is a 100 mm vertical reference over 5 s and Hold lasts 2 s. No descent, release or
  placement planning. No assisted attachment.
- Position follows the plan. CoorGrasp targets 15 N in Grasp and Squeeze, then fixes the final finger command.
  Adaptive uses a 5 N floor and contact-specific predicted normal minima of γ times shear reference divided by
  0.5 in Lift and Hold. Its original single-step solver runs at 10 Hz. Wrist correction stays enabled. No
  object mass or weight enters the solver.
- All 22 right finger servos use A0. See A0_gains.csv, controllers.json and the representative
  effective_config.json. Reset hashes cover initial measured qpos, qvel, control and time. Per-fixture plan
  hashes, reset, inertia per kg and COM match. All measured contact coefficients equal 0.5. MuJoCo global
  gravity is off. The object alone receives −10 N/kg vertically, checked every 4 ms. Mass and scaled inertia
  were checked after execution.
- V3 Lift requires the final sample to have mesh origin height gain ≥30 mm from just before Lift, positive
  summed normal force, and no sustained support (table upward force >0.2 N for ≥30 ms). Hold requires Lift,
  duration ≥2 s and each 50 Hz Hold sample passing the same test. Clean completion also requires all 500 Hold
  physics steps to have positive grip, ≥30 mm height gain and zero table contacts, no grip loss during carry,
  no solver degradation or rejected solve, successful gate for MPC and normal termination. A motion abort is
  separate from solver degradation. The existing live joint guard aborts at >5° outside an original limit at a
  50 Hz check. Four of five 600 g Adaptive joint aborts first crossed the right pinky CMC tolerance and one
  the ring DIP.
- Drift is maximum palm-relative mesh-origin displacement and rotation angle from the first Lift sample
  through Hold at 50 Hz. Failed runs record only observed drift. Clean mean grip uses 50 Hz Hold readings.
  Missing metrics are empty. The selected examples were frozen after primary comparison. The sole clean heavy
  Adaptive advantage over CoorGrasp was mug c0245. Bowl c0234 gave the largest light grip reduction on another
  shape. Follow-ups used identical settings.

## Evidence

- Raw root is `{root.resolve()}`. Use the primary, followup and extra CSVs for paths. Under each run,
  replay.npz stores 250 Hz full qpos, velocities, applied commands, nominal and optimizer signals, contact
  loads, saturation and table contact counts. scene.mjb is the compiled model. replay.json maps joints, active
  and source limits. execution_report.json gives the gate and termination. case.json includes config and plan
  ID. mpc_episode.json records decisions and predictions. measurements.jsonl gives 50 Hz measured contact,
  palm pose and command data. events.json tracks slips and applications.
- Times in CSVs are absolute simulation seconds. Videos use seconds elapsed since the first recorded frame,
  1.5× playback and frozen terminal frames. Each 10 s panel uses a common camera and clock for all methods.
  See `{root.resolve()}/video` for the combined film, individual comparisons and three unlabeled tracks per
  example.
- signals contains all selected mass/method trials. physics.csv gives 250 Hz integration forces and post-
  step poses, measured.csv and contacts.csv give 50 Hz measurements. adaptive.csv gives 10 Hz lower bounds,
  prediction, track IDs and solver action. solver.csv gives ordered solver decisions. Position has no solver.
  Contact normal, shear and world loads are N, point and relative translation are m, speed is m/s, relative
  rotation is a matrix, angles are rad unless marked deg, torque is N m and γ is dimensionless. Saturation
  uses absolute applied torque at the compiled servo or joint cap. Force signs are on the object with positive
  Z up.

## Local commands

Run from `{Path.cwd()}` with the same local assets and working tree. Use a fresh root for a new run. The
current root resumes completed cases.

```bash
export PATH="$PWD/.conda/bin:$PATH" PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl
root="{root}"
python script/run_me231a_v5.py "$root" smoke
python script/run_me231a_v5.py "$root" screen
python script/run_me231a_v5.py "$root" primary --workers 7
python script/report_me231a_v5.py "$root" primary
python script/report_me231a_v5.py "$root" select
python script/run_me231a_v5.py "$root" followup
python script/report_me231a_v5.py "$root" followup
python script/run_me231a_v5.py "$root" extra --workers 8
python script/report_me231a_v5.py "$root" extra
MUJOCO_GL=egl python script/report_me231a_v5.py "$root" report
MUJOCO_GL=egl python script/video_me231a_v5.py "$root"
MUJOCO_GL=egl python script/video_me231a_v5.py "$root" --extra
python script/replay_me231a.py "$root" --port 8090
```

Use http://127.0.0.1:8090 for the v5 comparison when port 8089 is busy.
Previous V4 10-degree recordings remain at output/me231a_v4/compare10_20261213_152303.

## Validation and code

The full unit suite before the additional masses ran 1,036 tests with 90 skips and no failures.
The separate quick release gate still reports the pre-existing Shadow expected-status mismatch.
The comparison therefore makes no release-readiness claim. V5 is simulation only.

- New scripts are run_me231a_v5.py, report_me231a_v5.py and video_me231a_v5.py under script.
- The shared viewer is script/replay_me231a.py. The opt-in pipeline hooks are in simulation_plan.py,
  simulation_placement.py, simulation_executor.py, mpc_episode.py, load_feedback.py and me231a_recording.py.
- The v5 tests are in tests/test_me231a_v5.py.

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_me231a_v*.py'
PYTHONPATH=src python -m unittest discover -s tests -v
python -m compileall -q src tests script
ruff check src tests script
PYTHON_BIN=python bash script/run_release_gate.sh quick
```

"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("group", choices=["primary", "followup", "extra", "select", "report"])
    args = parser.parse_args()
    if args.group == "select":
        select(args.root)
    elif args.group == "report":
        report(args.root)
    else:
        audit(args.root, args.group)
