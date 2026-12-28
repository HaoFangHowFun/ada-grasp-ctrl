"""Portable vector charts for the Palm187 nine-group ablation."""

from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from position_compare import FAMILIES, GROUPS, OUT, include
from provenance import read

COLORS = ["#116c66", "#385aa7", "#bd5026"]
NAMES = ["P100  ·  Position 1.0", "P200  ·  Position 2.0", "LA06  ·  Adaptive 1.0"]
SPEEDS = ["1×", "2×", "3×"]
MASSES = [100, 400, 600, 800]
TITLES = {
    "attempted": "All attempts",
    "strict": "Group-specific strict successes",
    "common9": "Strict success at all nine settings",
    "common3": "Strict at all speeds within each controller",
}
CAPTIONS = {
    "success": "Strict successes divided by all attempts. Each mass has 50 conditions before exclusion.",
    "mass": "Each panel holds closing speed fixed. All three controllers use the same conditions.",
    "time": "Only Adaptive can extend Squeeze. Full episode time includes Pregrasp and early stops.",
    "pre": "Last pose before Lift relative to the initial pose. Missing Lift gives no estimate.",
    "final": "Final error from the initial pose raised 100 mm. Only completed Holds contribute.",
    "inhand": "Largest change relative to the palm since Lift entry. An observed drop can dominate the mean.",
    "phase": "Trial means over each observed phase. A missing Lift or Hold is left undefined.",
    "grip": "Left panel uses the last frame before Lift. Right panel integrates every post-step force sample at 4 ms.",
    "peaks": "Log scale. Boxes show quartiles, whiskers P5 and P95, dots maxima. Dashed line at 10 mm.",
    "trace": "Means from episode start use active trials only. A single trial can determine the tail.",
    "lift_trace": "Time zero is the last pre-Lift sample. Only Lift entrants contribute. No zero padding.",
    "sensitivity": "Each bar is a mean trial peak. Only Jar c0212 at 600 g is excluded at right.",
}
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#ccdbdf",
        "axes.axisbelow": True,
        "axes.titleweight": "bold",
        "axes.titlepad": 13,
        "text.color": "#183440",
        "xtick.color": "#395660",
        "ytick.color": "#395660",
        "axes.labelcolor": "#395660",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "svg.fonttype": "none",
        "svg.hashsalt": "palm187-position",
    }
)


def panels(n: int = 2) -> tuple:
    """Create one row of aligned panels with room for legend and numbers."""
    return plt.subplots(1, n, figsize=(11.6, 3.9), squeeze=True)


def finish(fig: object, dest: Path, name: str, context: str) -> None:
    """Save the same SVG for local use and Notion attachment."""
    for ax in fig.axes:
        ax.grid(axis="y", color="#e4ebed", lw=0.8)
    fig.legend(
        handles=[Patch(color=c, label=label) for c, label in zip(COLORS, NAMES)],
        loc="upper center",
        ncol=3,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=2)
    buf = StringIO()
    fig.savefig(buf, format="svg", metadata={"Date": None})
    plt.close(fig)
    svg = "<svg" + buf.getvalue().split("<svg", 1)[1]
    (dest / (name + ".svg")).write_text(svg)
    style = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <style>body{max-width:1100px;margin:auto;padding:12px;color:#23434e;font:14px/1.5 system-ui,sans-serif}
    svg{width:100%;height:auto}p{margin:2px 0}</style>"""
    (dest / (name + ".html")).write_text(style + svg + f"<p><b>{context}</b> · {CAPTIONS[name]}</p>")


def values(records: dict, field: str) -> np.ndarray:
    """Return three controller rows by three requested speeds."""
    return np.array([records[g][field] for g in GROUPS], dtype=float).reshape(3, 3)


def bars(ax: object, series: np.ndarray, title: str, fmt: str = ".2f", ticks: list = SPEEDS) -> None:
    """Keep a fixed family order and a zero baseline for all bars."""
    ax.set_title(title, loc="left")
    x = np.arange(len(ticks))
    for i, (row, color) in enumerate(zip(series, COLORS)):
        rects = ax.bar(x + (i - 1) * 0.27, row, width=0.24, color=color)
        ax.bar_label(rects, labels=[format(v, fmt) for v in row], fontsize=8, padding=3)
    ax.set_xticks(x, ticks)
    ax.set_ylim(0, 1.2 * max(np.max(series), 0.001))


def trajectories(dest: Path, name: str, cohort: str, alignment: str) -> None:
    """Draw all observed samples with equal axis scales for controller comparisons."""
    fig, axes = panels(3)
    for speed, ax in enumerate(axes, 1):
        for color, controller in zip(COLORS, FAMILIES):
            with np.load(OUT / "curves" / f"{controller}x{speed}_{alignment}.npz") as z:
                t = z["time_s"]
                f = z[name + "_" + cohort + "_N"]
            ax.plot(t, f, lw=1.35, color=color)
        if alignment == "lift":
            ax.axvline(0, color="#70828c", ls="--", lw=0.9)
        ax.set_title(f"{speed}×   ·   measured grip (N)", loc="left")
        ax.set_xlabel("Episode time (s)" if alignment == "episode" else "Time from Lift (s)")
    limit = max(a.get_ylim()[1] for a in axes)
    for ax in axes:
        ax.set_ylim(0, limit)
    finish(fig, dest, "trace" if alignment == "episode" else "lift_trace", TITLES[cohort])


def draw(rows: list, summary: list, name: str, cohort: str) -> None:
    """Render a complete set of vector graphics for one selection."""
    dest = OUT / (name + "_" + cohort)
    dest.mkdir(exist_ok=True)
    sub = [r for r in summary if r["analysis"] == name and r["cohort"] == cohort]
    records = {r["group"]: r for r in sub if r["split"] == "overall"}
    context = TITLES[cohort] + (" · without Jar c0212 / 600 g" if name == "sensitivity" else "")
    if cohort == "attempted":
        fig, (a, b) = panels()
        bars(a, values(records, "success_pct"), "Strict success (%)", ".1f")
        bars(b, values(records, "closing_s_mean"), "Grasp + Squeeze (s)")
        finish(fig, dest, "success", context)
        fig, axes = panels(3)
        for s, ax in enumerate(axes, 1):
            for i, c in enumerate(FAMILIES):
                block = {
                    r["value"]: r["success_pct"] for r in sub if r["split"] == "mass_g" and r["group"] == f"{c}x{s}"
                }
                ax.plot(
                    MASSES, [block[m] for m in MASSES], marker=["o", "s", "^"][i], markersize=5, color=COLORS[i], lw=2
                )
            ax.set_xticks(MASSES)
            ax.set_xlabel("Mass (g)")
            ax.set_ylim(0, 105)
            ax.set_title(f"{s}×   ·   strict success (%)", loc="left")
        finish(fig, dest, "mass", context)
    for file, attrs, fmt in [
        ("pre", [("pre_mm", "Pre-lift translation (mm)"), ("pre_deg", "Pre-lift rotation (°)")], ".3f"),
        ("final", [("final_mm", "Final position error (mm)"), ("final_deg", "Final rotation error (°)")], ".2f"),
        (
            "inhand",
            [("inhand_mm", "Maximum in-hand translation (mm)"), ("inhand_deg", "Maximum in-hand rotation (°)")],
            ".2f",
        ),
        (
            "time",
            [("grasp_seconds", "Grasp (s)"), ("squeeze_seconds", "Squeeze (s)"), ("episode_seconds", "Episode (s)")],
            ".2f",
        ),
        ("grip", [("end_N", "Squeeze endpoint (N)"), ("integral_Ns", "Integrated grip force (N·s)")], ".1f"),
    ]:
        fig, axes = panels(len(attrs))
        for ax, (field, title) in zip(axes, attrs):
            bars(ax, values(records, field + "_mean"), title, fmt)
        finish(fig, dest, file, context)
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 6.3))
    for ax, ph in zip(axes.flat, ("grasp", "squeeze", "lift", "hold")):
        bars(ax, values(records, ph + "_N_mean"), ph.title() + " mean (N)", ".2f")
    finish(fig, dest, "phase", context)
    fig, (a, b) = panels()
    for ax, k, title in [(a, "peak_N", "Peak grip (N)"), (b, "penetration_mm", "Maximum penetration (mm)")]:
        for i, g in enumerate(GROUPS):
            y = [r[k] for r in rows if r["group"] == g and include(r, name, cohort)]
            loc = (i % 3) * 4 + i // 3
            color = COLORS[i // 3]
            box = ax.boxplot(
                y,
                positions=[loc],
                widths=0.68,
                showfliers=False,
                patch_artist=True,
                whis=(5, 95),
                medianprops={"color": "#122632"},
                manage_ticks=False,
            )
            box["boxes"][0].set(facecolor=color, alpha=0.74)
            ax.scatter([loc], [max(y)], s=17, color=color)
        ax.set_yscale("log")
        ax.set_xticks([1, 5, 9], SPEEDS)
        ax.set_title(title, loc="left")
    b.axhline(10, ls="--", lw=1, color="#9f3628")
    finish(fig, dest, "peaks", context)
    for alignment in ("episode", "lift"):
        trajectories(dest, name, cohort, alignment)


def render() -> None:
    """Generate group and sensitivity charts independently of the interactive table."""
    summary = read(OUT / "summary.json")
    rows = read(OUT / "trials.json")
    for name in ("complete", "sensitivity"):
        for cohort in TITLES:
            draw(rows, summary, name, cohort)
    fig, (a, b) = panels()
    for ax, name, title in [
        (a, "complete", "Complete · 200 per group"),
        (b, "sensitivity", "Jar excluded · 199 per group"),
    ]:
        records = {
            r["group"]: r
            for r in summary
            if r["split"] == "overall" and r["analysis"] == name and r["cohort"] == "attempted"
        }
        bars(ax, values(records, "peak_N_mean"), title + " (N)", ".1f")
    finish(fig, OUT, "sensitivity", "All attempts")


if __name__ == "__main__":
    render()
