"""Self-contained charts and tables for local readers and the Notion research log."""

from pathlib import Path
import io
import html
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from closing_report import OUT
from provenance import read
from evaluation import csvfile

COLORS = ["#12645e", "#3669ba", "#bb4c1d"]
LABELS = ["1× · LA06", "2×", "3× · 2.75× effective"]
plt.rcParams.update(
    {
        "font.size": 10,
        "font.family": "DejaVu Sans",
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#ccd6d7",
        "axes.titleweight": "bold",
        "axes.titlepad": 13,
        "text.color": "#182f37",
        "xtick.color": "#345060",
        "ytick.color": "#345060",
        "axes.labelcolor": "#345060",
        "axes.axisbelow": True,
        "ytick.major.size": 0,
        "xtick.major.size": 0,
        "svg.hashsalt": "closing",
    }
)
STYLE = """<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<style>*{box-sizing:border-box}
body{font:15px/1.5 system-ui,sans-serif;color:#18323b;background:#fff;
margin:auto;padding:2%;max-width:1110px;font-variant-numeric:tabular-nums}

h1,h2,h3{line-height:1.2;letter-spacing:-.02em}h1{font-size:32px}h2{margin-top:2em}p{max-width:91ch}
a{color:#106763}svg,img{max-width:100%;height:auto;display:block;margin:auto}small,figcaption{color:#47636c}
table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}
td,th{padding:7px;text-align:right;border-bottom:1px solid #d7e3e3}

td:first-child,th:first-child{text-align:left}th{background:#edf4f4}.scroll{overflow:auto;margin:15px auto}
header{padding:15px;background:#eef6f6;border-left:4px solid #12645e}
select{font:inherit;padding:5px 10px;margin-right:10px}

section{margin:26px 0}nav{padding:10px 0;position:sticky;top:0;background:white;border-bottom:1px solid #ddd;z-index:1}
figure{margin:20px 0}summary{cursor:pointer;font-weight:bold}h4{margin-bottom:4px}</style>"""


def bars(ax: object, data: list, labels: list, title: str, fmt: str = ".2f") -> None:
    """Draw three side-by-side series from a group-by-metric matrix."""
    x = np.arange(len(labels))
    for i, values in enumerate(data):
        rect = ax.bar(x + (i - 1) * 0.26, values, width=0.237, color=COLORS[i])
        ax.bar_label(rect, labels=[format(v, fmt) for v in values], padding=3, fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_title(title, loc="left")
    ax.set_ylim(0, max(np.max(data) * 1.22, 0.01))


def graph(filename: str, fig: object, caption: str, dest: Path) -> None:
    """Publish scalable graphics and a complete stand-alone HTML block."""
    for ax in fig.axes:
        ax.grid(axis="y", color="#e3ebed")
    fig.legend(
        handles=[Patch(color=c, label=label) for c, label in zip(COLORS, LABELS)],
        loc="upper center",
        ncol=3,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.01, 1, 0.90), w_pad=2)
    buf = io.StringIO()
    fig.savefig(buf, format="svg", metadata={"Date": None})
    plt.close(fig)
    svg = buf.getvalue().split("<svg", 1)[1]
    svg = "<svg" + svg
    (dest / (filename + ".svg")).write_text(svg)
    (dest / (filename + ".html")).write_text(
        "<!doctype html>" + STYLE + "<figure>" + svg + "<figcaption>" + caption + "</figcaption></figure>"
    )


def draw(summary: list, rows: list, dest: Path) -> None:
    """Compare success, timing, forces, movement and tails at one cohort definition."""
    dest.mkdir(exist_ok=True)
    overall = [r for r in summary if r["split"] == "overall"]

    def matrix(keys: str) -> list:
        return [[r[k] for k in keys.split()] for r in overall]

    def panels() -> tuple:
        return plt.subplots(1, 2, figsize=(11, 4))

    fig, (a, b) = panels()
    rates = [
        [
            next(x["success_pct"] for x in summary if x["group"] == g and x["split"] == "mass_g" and x["value"] == m)
            for m in (100, 400, 600, 800)
        ]
        for g in "ABC"
    ]
    bars(a, rates, ["100 g", "400 g", "600 g", "800 g"], "Strict success (%)", ".1f")
    bars(
        b,
        matrix("grasp_seconds_mean squeeze_seconds_mean establishment_s_mean"),
        ["Grasp", "Squeeze", "Combined"],
        "Actual closing time (s)",
    )
    graph(
        "success",
        fig,
        "Recorded phase durations include additional waiting. Combined time starts at Grasp. Each group has "
        + str(overall[0]["n"])
        + " trials.",
        dest,
    )
    fig, (a, b) = panels()
    bars(a, matrix("ready_pct wait_pct"), ["Ready", "Waited"], "At the nominal endpoint (%)", ".1f")
    bars(
        b,
        matrix("wait_s_mean conditional_wait_s_mean wait_s_p95"),
        ["All", "Waiters", "P95 · all"],
        "Extra Squeeze time (s)",
    )
    graph(
        "waiting",
        fig,
        "Readiness requires immediate Lift entry at the first complete MPC interval. Every speed "
        "allows 44 more updates.",
        dest,
    )
    fig, (a, b) = panels()
    bars(a, matrix("grasp_N_mean squeeze_N_mean"), ["Grasp", "Squeeze"], "Mean measured grip (N)")
    bars(
        b,
        matrix("lift_N_mean hold_N_mean carry_N_mean episode_N_mean"),
        ["Lift", "Hold", "Both", "Episode"],
        "Mean measured grip (N)",
        ".1f",
    )
    graph(
        "force",
        fig,
        "Each observed trial window has equal weight. Episode includes Pregrasp. Missing phases "
        "contribute no estimate.",
        dest,
    )
    fig, (a, b) = panels()
    for ax, suffix, units in [(a, "mm", "Translation (mm)"), (b, "deg", "Rotation (°)")]:
        bars(
            ax,
            matrix(" ".join(p + "_" + suffix + "_mean" for p in ["pre", "final", "inhand"])),
            ["Pre-lift", "Final", "In-hand max"],
            units,
            ".2f",
        )
    graph(
        "motion",
        fig,
        "World errors use the initial object pose and 100 mm final rise. In-hand maxima are "
        "relative to the palm at Lift entry and include observed drops.",
        dest,
    )
    fig, (a, b) = panels()
    for ax, bound, title in [(a, "finger", "Finger"), (b, "arm", "Stage 1 arm")]:
        bars(
            ax, matrix(bound + "_pct_p95 " + bound + "_pct_max"), ["P95", "Maximum"], title + " increment (% of limit)"
        )
    graph(
        "bounds",
        fig,
        "Each command contributes its most utilized joint. Stage 2 locks the arm. No Cartesian "
        "velocity bound was added.",
        dest,
    )
    fig, (a, b) = panels()
    for ax, field, title in [(a, "peak_N", "Peak grip (N)"), (b, "penetration_mm", "Maximum penetration (mm)")]:
        for i, g in enumerate("ABC"):
            x = np.array([r[field] for r in rows if r["group"] == g])
            ax.scatter(i + np.random.default_rng(4).uniform(-0.19, 0.19, len(x)), x, alpha=0.5, s=9, color=COLORS[i])
            ax.plot([i - 0.22, i + 0.22], [np.median(x)] * 2, color="#192e39", lw=2)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_xticks(range(3), ["1×", "2×", "3×"])
        ax.set_title(title, loc="left")
    b.axhline(10, color="#963426", linestyle="--", lw=1)
    graph(
        "tails",
        fig,
        "One dot per attempt, with median bars and a logarithmic scale above 1. The dashed line "
        "marks 10 mm. Severe penetration makes physical interpretation uncertain.",
        dest,
    )
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    curves = []
    for i, (g, ax) in enumerate(zip("ABC", axes)):
        traces = []
        for r in rows:
            if r["group"] == g:
                with np.load(OUT / "traces" / (r["id"] + ".npz")) as f:
                    traces.append(np.array([f["grip"], f["target"]]))
        length = max(z.shape[1] for z in traces)
        stack = np.full((len(traces), 2, length), np.nan)
        for k, z in enumerate(traces):
            stack[k, :, : z.shape[1]] = z
        count = np.isfinite(stack).sum(axis=0)
        avg = np.nansum(stack, axis=0) / np.where(count, count, np.nan)
        for k in range(1, length):
            curves.append(
                dict(
                    group=g,
                    seconds=k * 0.004,
                    measured_N=avg[0, k],
                    measured_n=count[0, k],
                    target_N=avg[1, k] if count[1, k] else None,
                    target_n=count[1, k],
                )
            )
        for j, ls in [(0, "-"), (1, "--")]:
            ax.plot(np.arange(length) * 0.004, avg[j], ls, color=COLORS[i] if not j else "#202e36", lw=1.3)
        ax.set_title(LABELS[i], loc="left")
        ax.set_xlabel("Episode time (s)")
    axes[0].set_ylabel("Grip (N)")
    csvfile(dest / "force_time.csv", curves)
    graph(
        "trace",
        fig,
        "Solid lines show mean measured force and dashed lines show active requests. Each 4 ms "
        "sample includes only episodes still recorded. Late tails may represent just one trial.",
        dest,
    )


def table(rows: list, columns: dict) -> str:
    """Format a compact scrollable results table."""

    def fmt(v: object) -> str:
        if v is None:
            return "—"
        if isinstance(v, float):
            return f"{v:.5g}"
        return html.escape(str(v))

    return (
        '<div class="scroll"><table><tr>'
        + "".join(f"<th>{v}</th>" for v in columns.values())
        + "</tr>"
        + "".join("<tr>" + "".join(f"<td>{fmt(r.get(k))}</td>" for k in columns) + "</tr>" for r in rows)
        + "</table></div>"
    )


def render() -> None:
    """Build a local report, with a separate chart set for each paired population."""
    data = read(OUT / "summary.json")
    rows = read(OUT / "trials.json")
    overall = [r for r in data if r["split"] == "overall"]
    all_trials = [r for r in overall if r["cohort"] == "attempted"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    for ax, k, title in [(a, "success_pct", "Strict success (%)"), (b, "peak_N_mean", "Mean trial peak (N)")]:
        bars(ax, [[x[k] for x in all_trials if x["group"] == g] for g in "ABC"], ["Complete", "Excluding Jar"], title)
    graph(
        "sensitivity",
        fig,
        "Only Jar c0212 at 600 g is excluded in the sensitivity analysis. All other cases remain.",
        OUT,
    )
    page = """<!doctype html><html lang="en"><title>Palm187 | Closing speed</title>""" + STYLE
    page += "<small>PALM187 · LA06 · SIMULATION · 28 DEC 2026</small><h1>How much time does faster closing save?</h1>"
    a, b, c = all_trials[:3]
    findings = [
        f"Mean closing time fell by {a['establishment_s_mean'] - b['establishment_s_mean']:.4f} s at 2× and "
        f"{a['establishment_s_mean'] - c['establishment_s_mean']:.4f} s at 3× relative to LA06. "
        f"Strict successes fell by {a['success'] - b['success']} and {a['success'] - c['success']} out of 200.",
        f"2× had the most trials ready at the nominal endpoint ({b['ready']}/200). "
        "No closing command reached 95% of an applicable joint velocity bound.",
        f"Penetration exceeded 10 mm in {a['severe']}, {b['severe']} and {c['severe']} trials. "
        f"Of these, {b['new_severe']} at 2× and {c['new_severe']} at 3× had no such flag at baseline. "
        "Treat the recorded force extremes as simulation artifacts pending review.",
        "The full comparison retains all five solver-degraded attempts. Three also ended in drops. "
        "Timing measures simulation time. Shared host load affected solver wall times.",
    ]
    (OUT / "findings.txt").write_text("\n".join(findings))
    page += "<header>" + (OUT / "findings.txt").read_text().replace("\n", "<br>") + "</header>"
    page += """<p>Ten objects, five frozen grasps each and four masses. A reuses LA06 at 1×. B requests 2×
    and C requests 3×.
    Each phase samples the original path over 2.2, 1.1 or 0.7333 s. C holds its endpoint through the eighth
    100 ms command,
    giving a minimum execution speed of 2.75×. All groups retain the same speed limits and allow another 4.4
    s for Squeeze.</p>
    <p>Simulation runs at 250 Hz with 50 Hz references and 10 Hz MPC. The two phases share force state.
    Each phase advances the 5 N ramp by the fraction of reference traversed, with a final 0.2273 N increment at 3×.
    Lift requires the thumb plus two other digits and 4.75 N. Group E, μ = 0.6, 100 mm Lift at 20 mm/s,
    2 s Hold and slip compensation are unchanged.</p>"""
    base = dict(
        group="Group",
        n="Trials",
        success="Strict",
        success_pct="%",
        ready_pct="Ready %",
        wait_pct="Wait %",
        establishment_s_mean="Closing s",
        episode_seconds_mean="Episode s",
        episode_N_mean="Grip N",
        peak_N_mean="Peak N",
        severe="&gt;10 mm",
    )
    page += table(all_trials, dict(analysis="Set", **base))
    page += '<img alt="Complete and matched exclusion" src="sensitivity.svg">'
    page += (
        '<nav><select id="set"><option value="complete">Complete</option><option '
        'value="sensitivity">Without Jar c0212 / 600 g</option></select><select '
        'id="cohort"><option value="attempted">All attempts</option><option '
        'value="matched">Matched strict successes</option></select></nav>'
    )
    for analysis in ("complete", "sensitivity"):
        for cohort in ("attempted", "matched"):
            sub = [r for r in data if r["analysis"] == analysis and r["cohort"] == cohort]
            values = [r for r in sub if r["split"] == "overall"]
            sel = [
                r
                for r in rows
                if (analysis == "complete" or r["sensitivity"]) and (cohort == "attempted" or r["matched"])
            ]
            name = analysis + "_" + cohort
            dest = OUT / name
            draw(sub, sel, dest)
            page += f'<section id="{name}" hidden><h2>{analysis.title()} · {cohort} · {values[0]["n"]} per group</h2>'
            if cohort == "matched":
                page += (
                    "<p>This subset requires strict success at every speed. Its 100% rate follows from "
                    "selection. Compare force and movement within this subset.</p>"
                )
            for filename in ("success", "waiting", "force", "trace", "motion", "bounds", "tails"):
                caption = (dest / (filename + ".html")).read_text().split("<figcaption>")[1].split("</figcaption>")[0]
                page += (
                    f'<figure><img src="{name}/{filename}.svg" alt="{caption}">'
                    f"<figcaption>{caption}</figcaption></figure>"
                )
            page += "<h3>Timing and stage changes</h3>" + table(
                values,
                dict(
                    group="Group",
                    first_contact_s_mean="First contact s",
                    first_s2_s_mean="First S2 s",
                    nominal_s_mean="Nominal s",
                    squeeze_seconds_mean="Squeeze s",
                    wait_s_mean="Wait s",
                    lift_entry_s_mean="To Lift s",
                    stage1="S1",
                    stage2="S2",
                    transitions="1→2",
                    reversals="2→1",
                ),
            )
            page += table(
                values,
                dict(
                    group="Group",
                    bounded="S1 with contact",
                    s1_target_N="Bound N",
                    s1_predicted_N="Predicted N",
                    s1_tight="Tight fraction",
                    s1_tightening_N="Reduction N",
                    nominal_force_N_mean="Gate N",
                    observed_last_squeeze_N_mean="Last Squeeze N",
                ),
            )
            page += (
                "<p>Reduction compares the Stage 1 bound with a 5/22 N decrement at the same "
                "observation. Tight means within 10⁻⁶ N on accepted solves. This does not isolate a "
                "causal effect of the ramp.</p>"
            )
            page += "<h3>Force and stability</h3>" + table(
                values,
                dict(
                    group="Group",
                    episode_N_mean="Episode N",
                    time_weighted_N="Pooled N",
                    carry_N_mean="Lift + Hold N",
                    p95_N_mean="Mean P95 N",
                    peak_N_max="Max N",
                    integral_Ns_mean="N·s",
                    slip_events_mean="Slip events",
                ),
            )
            page += table(
                values,
                dict(
                    group="Group",
                    pre_mm_n="Pre n",
                    pre_mm_mean="Pre mm",
                    pre_deg_mean="Pre °",
                    final_mm_n="Final n",
                    final_mm_mean="Final mm",
                    final_deg_mean="Final °",
                    inhand_mm_mean="In-hand mm",
                    inhand_deg_mean="In-hand °",
                ),
            )
            page += "<h3>Control and safety</h3>" + table(
                values,
                dict(
                    group="Group",
                    command_solves="Solves",
                    accept_pct="Accepted %",
                    solver_degraded="Degraded trials",
                    solve_mean_ms="Mean ms",
                    solve_p95_ms="P95 ms",
                    solve_max_ms="Max ms",
                    torque_frames="At torque cap",
                    limit_max_deg_max="Overshoot °",
                ),
            )
            page += table(
                values,
                dict(
                    group="Group",
                    finger_tracking_rad_mean="Finger RMS rad",
                    arm_tracking_rad_mean="Arm RMS rad",
                    wrist_mm_p95="Cmd P95 mm",
                    wrist_deg_p95="Cmd P95 °",
                    actual_mm_p95="Measured P95 mm",
                    actual_deg_p95="Measured P95 °",
                ),
            )
            bounds = []
            for v in values:
                for k in ("finger", "arm", "j12", "j3", "j456"):
                    bounds.append(
                        dict(
                            group=v["group"],
                            axis=k,
                            n=v[k + "_pct_n"],
                            p95=v[k + "_pct_p95"],
                            maximum=v[k + "_pct_max"],
                            near=v[k + "_pct_near_pct"],
                        )
                    )
            page += table(
                bounds,
                dict(group="Group", axis="Axes", n="Commands", p95="P95 %", maximum="Maximum %", near="At ≥95% (%)"),
            )
            page += table(values, dict(group="Group", failures="Strict failures"))
            for split in ("mass_g", "key"):
                page += table(
                    sorted([r for r in sub if r["split"] == split], key=lambda r: r["value"]), dict(value=split, **base)
                )
            page += f'<a href="{name}/force_time.csv">Force series with sample counts</a></section>'
    page += """<script>
    function show(){
      const id=document.querySelector("#set").value+"_"+document.querySelector("#cohort").value
      document.querySelectorAll("section").forEach(s=>s.hidden=s.id!==id)
    }
    document.querySelectorAll("select").forEach(el=>el.onchange=show)
    show()
    </script>
    <h2>Physical validity flags</h2><p>All trials above 10 mm hand–object penetration are shown below. New
    means this matched condition was below or at the cutoff in LA06. These are simulation artifacts to
    investigate, even when strict scoring passes. No additional condition was removed. High force flags use
    the original within-group 1.5 IQR upper fence.</p>"""
    page += table(
        sorted([r for r in rows if r["severe"]], key=lambda x: -x["penetration_mm"]),
        dict(
            id="Case",
            reason="Strict outcome",
            new_severe="New",
            penetration_mm="Depth mm",
            depth_phase="Phase",
            severe_from_lift_s="First >10 mm from Lift s",
            peak_N="Peak N",
            peak_from_lift_s="Peak from Lift s",
        ),
    )
    page += """<h3>Definitions and files</h3><p>Each force sample sums positive normal forces for both
    hand–object geometry orders. The mean of trial means weights attempts equally. The pooled mean divides
    total impulse by recorded time. First contact is the first recorded grip above 10⁻⁶ N from episode
    start, including any initial contact. Closing time includes waits and ends at termination for failures.
    Time to Lift only covers trials reaching Lift. Final error requires completed Hold. Observed in-hand
    maxima include failures. Joint tracking uses the right side from Grasp onward. Torque frames count any
    right actuator at its cap. Solver wall times reflect concurrent jobs and host load.</p>"""
    page += " · ".join(
        f'<a href="{f}">{f}</a>'
        for f in [
            "summary.csv",
            "updates.csv",
            "trials.csv",
            "commands.csv",
            "pairs.csv",
            "abnormal_force.csv",
            "severe.csv",
            "raw_index.csv",
            "overall.json",
        ]
    )
    (OUT / "index.html").write_text(page + "</html>")


if __name__ == "__main__":
    render()
