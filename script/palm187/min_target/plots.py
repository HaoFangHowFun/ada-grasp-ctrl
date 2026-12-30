"""Render matched points at their true coordinates with size nesting for coincident observations."""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
from freeze import D, KEYS, GRID

COLORS = dict(zip(GRID, ["#0072B2", "#C75200", "#008463", "#AA508C", "#B87900"]))
MARKERS = dict(zip(KEYS, ["o", "s", "^", "D", "P"]))
INK = "#142E43"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def render(rows: list, force: bool) -> dict:
    """Share equal scales, preserve outliers, and include color and shape keys."""
    phases = ["hold"] if force else ["off", "lift", "hold"]
    names = {"off": "01    Lift-off", "lift": "02    Lift  /  final 0.5 s", "hold": "03    Hold  /  final 0.5 s"}
    name = "hold_force" if force else "targets"
    data = [r for r in rows if r["valid"]]
    xkey = "CG_hold_force" if force else "T_min"
    ykeys = ["A_hold_force" if force else "A_" + p + "_target" for p in phases]
    top = max(r[k] for r in data for k in [xkey, *ykeys])
    limit = max(10, 5 * np.ceil((top + 1) / 5))
    fig, axes = plt.subplots(1, len(phases), figsize=(9, 8.7) if force else (16, 7.25), squeeze=False)
    if force:
        fig.subplots_adjust(left=0.115, right=0.78, bottom=0.18, top=0.84)
    else:
        fig.subplots_adjust(left=0.055, right=0.985, bottom=0.235, top=0.80, wspace=0.145)
    fig.text(
        0.05,
        0.94,
        "PALM187    /    COORGRASP   ×   ADAPTIVE A                                      3× CLOSING     •     μ = 0.6",
        size=10,
        weight="bold",
        color="#1B736B",
    )
    fig.text(
        0.05,
        0.878,
        "Measured grip  /  final 0.5 s of Hold"
        if force
        else "How does Adaptive A compare with the lowest successful CoorGrasp setting?",
        fontsize=18 if force else 20,
        weight="bold",
    )
    counts = []
    for ax, yk, phase in zip(axes.flat, ykeys, phases):
        x = np.array([r[xkey] for r in data])
        y = np.array([r[yk] for r in data])
        ax.set(xlim=(0, limit), ylim=(0, limit), aspect="equal")
        step = 5 if limit <= 50 else 10
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_ticks(np.arange(0, limit + 1, step))
        ax.tick_params(length=0, pad=6, labelsize=10)
        ax.grid(True, color="#DFE6EC", lw=0.7, zorder=0)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color("#9AADB9")
        ax.plot([0, limit], [0, limit], ls=(0, (5, 4)), lw=1.2, color="#697D8C", zorder=1)
        ax.set_title("" if force else names[phase], loc="left", fontsize=13, pad=13, weight="bold")
        ax.text(
            0.04,
            0.956,
            f"n = {len(data)}/25\nMedian Δ = {np.median(y - x):+.2f} N",
            transform=ax.transAxes,
            va="top",
            fontsize=11,
            linespacing=1.45,
            bbox=dict(boxstyle="round,pad=.36", fc="#F0F5F7", ec="none"),
        )
        for i, r in enumerate(data):
            close = np.hypot(x - x[i], y - y[i]) < limit * 0.028
            rank = int(close[i + 1 :].sum())
            size = 8.7 + rank * 4.5
            color = COLORS[r["mass_g"]]
            if r["deep"]:
                ax.plot(x[i], y[i], "o", mfc="none", mec="#CF1A32", mew=1.9, ms=size + 6, zorder=3)
            ax.plot(
                x[i],
                y[i],
                ls="none",
                marker=MARKERS[r["object"]],
                ms=size,
                mec=color if rank else "white",
                mew=1.55 if rank else 0.85,
                mfc="none" if rank else color,
                zorder=4 + i / 100,
            )
        assert len(ax.lines) == 1 + len(data) + sum(int(r["deep"]) for r in data)
        counts.append(len(data))
    axes[0, 0].set_ylabel(
        "Adaptive A measured grip (N)" if force else "Adaptive A target (N)", labelpad=9, weight="bold"
    )
    if force:
        axes[0, 0].set_xlabel("CoorGrasp measured grip at minimum successful setting (N)", labelpad=11, weight="bold")
    else:
        fig.text(0.52, 0.147, "CoorGrasp minimum tested successful target (N)", ha="center", weight="bold", fontsize=12)
    handles = [
        Line2D([], [], ls="none", marker="o", ms=9, mec="none", mfc=c, label=f"{g} g") for g, c in COLORS.items()
    ]
    shapes = [Line2D([], [], ls="none", marker=m, ms=8, color=INK, label=k.capitalize()) for k, m in MARKERS.items()]
    extra = [Line2D([], [], ls="--", lw=1.2, color="#697D8C", label="y = x")]
    if any(r["deep"] for r in data):
        extra.append(Line2D([], [], ls="none", marker="o", mfc="none", mec="#CF1A32", ms=10, label="Depth > 10 mm"))
    if force:
        for group, y0 in [(handles, 0.815), (shapes, 0.555), (extra, 0.29)]:
            fig.legend(
                handles=group,
                loc="upper left",
                bbox_to_anchor=(0.79, y0),
                frameon=False,
                handlelength=1.1,
                labelspacing=0.9,
            )
    else:
        fig.legend(
            handles=handles + shapes + extra,
            ncol=12,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.064),
            frameon=False,
            handlelength=1.4,
            columnspacing=1.3,
            handletextpad=0.4,
            fontsize=10,
        )
    note = (
        "Force is the sum of positive normal contact forces. A fixed setting does not fix measured grip."
        if force
        else (
            "Outlines mark overlaps. Box at 100 and 200 g passed in Stage 1 at a 1 N setting. "
            "The last demands were 11.85 and 15.55 N."
        )
    )
    fig.text(0.05, 0.028 if not force else 0.06, note, fontsize=10, color="#496175")
    fig.canvas.draw()
    for artist in [*fig.texts, *fig.legends]:
        bbox = artist.get_window_extent()
        assert bbox.x0 >= 0 and bbox.y0 >= 0 and bbox.x1 <= fig.bbox.width and bbox.y1 <= fig.bbox.height
    for ext in ["png", "pdf"]:
        fig.savefig(D / (name + "." + ext), dpi=300, facecolor="white")
    with Image.open(D / (name + ".png")) as im:
        size = im.size
        im.verify()
    plt.close(fig)
    return dict(valid=counts, dimensions=size, ids=[p["pair"] for p in data], axis_max=limit)


if __name__ == "__main__":
    pairs = json.loads((D / "pairs.json").read_text())
    report = {name: render(pairs, flag) for name, flag in [("targets", False), ("hold_force", True)]}
    (D / "plot_check.json").write_text(json.dumps(report, indent=2))
