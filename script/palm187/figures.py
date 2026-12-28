"""Render portable plots with common colors and separate observation populations."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from measure import OUT, GROUPS, groups, key

COLORS = ["#34486a", "#3986b5", "#cb6c22", "#008573", "#944998"]
MASSES = [100, 400, 600, 800]
INK = "#152b42"
FIG = OUT / "figures"


def canvas(title: str, subtitle: str, n: int = 2, height: float = 4.7, ratios: tuple | None = None) -> tuple:
    fig, axes = plt.subplots(1, n, figsize=(12, height), squeeze=False, width_ratios=ratios)
    fig.subplots_adjust(left=0.068, right=0.975, top=0.715, bottom=0.16, wspace=0.23)
    fig.text(0.035, 0.905, title, fontsize=18, weight="bold", color=INK)
    fig.text(0.035, 0.84, subtitle, fontsize=11, color="#465772")
    fig.legend(
        handles=[Patch(color=c, label=g) for g, c in zip(GROUPS, COLORS)],
        frameon=False,
        ncol=5,
        loc="lower left",
        bbox_to_anchor=(0.026, 0.715),
        handlelength=1.45,
    )
    for ax in axes[0]:
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dde5ec", lw=0.9)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
    return fig, axes[0]


def output(fig: object, name: str) -> None:
    fig.savefig(FIG / f"{name}.png", dpi=160)
    fig.savefig(FIG / f"{name}.svg")
    plt.close(fig)
    s = (FIG / f"{name}.svg").read_text()
    svg = s[s.index("<svg") :].replace("<svg ", '<svg style="width:100%;height:auto" ', 1)
    (FIG / f"{name}.html").write_text(
        '<!doctype html><html><meta charset="utf-8"><title>Palm187</title>'
        '<body style="margin:0;background:white">' + svg + "</body></html>"
    )


def bars(ax: object, labels: list, values: list, unit: str) -> None:
    x = np.arange(len(labels))
    for i, (y, c) in enumerate(zip(values, COLORS)):
        ax.bar(x + (i - 2) * 0.164, y, width=0.149, color=c)
    ax.set_xticks(x, labels)
    ax.set_ylabel(unit)
    ax.set_ylim(bottom=0)


def mean(rows: list, field: str) -> float:
    v = [r[field] for r in rows if r.get(field) is not None]
    return np.mean(v) if v else np.nan


def draw(rows: list, curves: dict) -> None:
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "font.family": "DejaVu Sans",
            "axes.labelcolor": INK,
            "text.color": INK,
            "ytick.color": INK,
            "xtick.color": INK,
            "svg.fonttype": "none",
        }
    )
    data = groups(rows, "group")
    strict = {g: [r for r in v if r["v5_clean"]] for g, v in data.items()}
    common = set.intersection(*[{key(r) for r in v} for v in strict.values()])
    matched = {g: [r for r in v if key(r) in common] for g, v in strict.items()}
    fig, (a, b) = canvas(
        "Strict grasp success",
        "200 trials per controller   /   50 per mass   /   all attempts, including solver degradation",
        ratios=(0.85, 1.45),
    )
    total = [100 * mean(data[g], "v5_clean") for g in GROUPS]
    boxes = a.bar(GROUPS, total, color=COLORS, width=0.72)
    a.bar_label(boxes, labels=[f"{x:g}%" for x in total], padding=3, fontsize=10)
    a.set_ylabel("Overall success (%)")
    bars(
        b,
        [f"{m} g" for m in MASSES],
        [[100 * mean([r for r in data[g] if r["mass_g"] == m], "v5_clean") for m in MASSES] for g in GROUPS],
        "Success by mass (%)",
    )
    for ax in (a, b):
        ax.set_ylim(0, 110)
    output(fig, "success")
    for sample, name, desc in [
        (data, "attempted", "All attempts   /   observed windows only, including partial phases"),
        (matched, "matched", f"Same {len(common)} successful cases per group   /   equal trial weight"),
    ]:
        fig, (a, b) = canvas("Grip through the episode", desc, ratios=(1.35, 1))
        for ax, fields, labels in [
            (a, ["grasp_N", "squeeze_N", "lift_N", "hold_N"], ["Grasp", "Squeeze", "Lift", "Hold"]),
            (b, ["end_N", "last100_N", "peak_N"], ["Squeeze end", "Last 100 ms", "Trial peak"]),
        ]:
            bars(ax, labels, [[mean(sample[g], k) for k in fields] for g in GROUPS], "Mean force (N)")
        output(fig, "phase_" + name)
        fig, axes = canvas("Grip force by mass", desc)
        for ax, field, title in zip(axes, ("carry_N", "episode_N"), ("Lift + Hold", "Full episode")):
            for g, c in zip(GROUPS, COLORS):
                ax.plot(
                    MASSES,
                    [mean([r for r in sample[g] if r["mass_g"] == m], field) for m in MASSES],
                    lw=2.4,
                    color=c,
                    marker="o",
                    ms=6,
                )
            ax.set_xticks(MASSES, [f"{m} g" for m in MASSES])
            ax.set_ylim(bottom=0)
            ax.set_ylabel(title + " mean (N)")
        output(fig, "mass_" + name)
        fig, (a, b) = canvas("Measured grip aligned at Lift onset", desc + "   /   4 ms sampling", ratios=(2.35, 1))
        for g, c in zip(GROUPS, COLORS):
            v = curves[g, name]
            t = [r["time_s"] for r in v]
            a.plot(t, [r["mean_N"] for r in v], c=c, lw=1.5)
            b.plot(t, [r["n"] for r in v], c=c, lw=1.8)
        for ax in (a, b):
            for x in (0, 5):
                ax.axvline(x, c="#66788a", ls="--", lw=1)
            ax.set_ylim(bottom=0)
            ax.set_xlabel("Seconds from Lift onset")
            ax.set_xticks([-6, -4, -2, 0, 2, 5, 7])
        a.set_ylabel("Mean force (N)")
        b.set_ylabel("Observed trials")
        output(fig, "trajectory_" + name)
    for sample, name, desc in [
        (strict, "strict", "Strict successes in each group"),
        (matched, "matched", f"Same {len(common)} successful cases per group"),
    ]:
        fig, axes = canvas(
            "Object movement",
            desc + "   /   first three measures in world coordinates   /   in-hand peaks relative to the palm",
        )
        for ax, unit, label in zip(axes, ["mm", "deg"], ["Mean translation (mm)", "Mean rotation (degrees)"]):
            bars(
                ax,
                ["Pre-lift", "Lift end", "Hold end", "In-hand max"],
                [[mean(sample[g], k + "_" + unit) for k in ["pre", "lift", "final", "inhand"]] for g in GROUPS],
                label,
            )
        output(fig, "movement_" + name)
    fig, axes = canvas(
        "MPC demand and measured force",
        "Active commands only   /   CoorGrasp holds the last finger command after Squeeze",
        n=3,
    )
    for ax, g, c in zip(axes, GROUPS[2:], COLORS[2:]):
        x = np.arange(4)
        for shift, field, color, legend in [
            (-0.18, "request_N", "#aebcc9", "Demand"),
            (0.18, "on_request_N", c, "Measured"),
        ]:
            ax.bar(
                x + shift,
                [mean(data[g], p + "_" + field) for p in ("grasp", "squeeze", "lift", "hold")],
                0.34,
                color=color,
                label=legend,
            )
        ax.set_xticks(x, ["Grasp", "Squeeze", "Lift", "Hold"])
        ax.set_ylabel(g + " (N)")
        ax.legend(frameon=False, fontsize=8)
    output(fig, "demand")
