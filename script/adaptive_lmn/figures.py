"""Render data from actual recorded intervals only, with the same color key throughout."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from frames import Run, folder, GROUPS
from timing import progress
from transfer import ROOT, load

OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
COLORS = dict(I="#2451a4", L="#008778", M="#e17719", N="#903f89")
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.edgecolor": "#c3ced8",
        "text.color": "#112f47",
        "axes.labelcolor": "#254561",
        "xtick.color": "#375265",
        "ytick.color": "#375265",
        "axes.titleweight": "bold",
    }
)


def save(fig: object, name: str) -> None:
    fig.savefig(OUT / (name + ".png"), dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def traces(pose: str, mass: int, by_z: bool = False) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(12, 8.6), layout="constrained", sharex=True)
    anomaly = pose == "c0255"
    titles = [
        "Grip demand  /  N",
        "Measured normal force  /  N",
        "Hand Fz  /  N",
        "Table support  /  N",
        "Wrist rise minus cup COM rise  /  mm",
        "Contact depth  /  mm" if anomaly else "Slip compensation  /  N",
    ]
    for g, label in GROUPS.items():
        r = Run(folder(ROOT, pose, mass, g))
        sl = slice(r.home, r.end + 1)
        t = np.arange(r.end - r.home + 1) * 0.004
        x = [progress(g, s) for s in t] if by_z else t
        ticks = [r.tick(i) for i in range(r.home, r.end + 1)]
        d = (r.wrist[sl, 2] - r.wrist[r.home, 2]) - (r.com[sl, 2] - r.com[r.home, 2])
        with np.load(r.path / "geometry_stats.npz") as z:
            depth = z["hand"][sl]
        series = [
            [u["target"] for u in ticks],
            r.f["grip"][sl],
            r.f["hand_fz"][sl],
            r.f["table_fz"][sl],
            d * 1000,
            depth if anomaly else [u["slip_n"] for u in ticks],
        ]
        for ax, y in zip(axes.flat, series):
            ax.plot(x, y, color=COLORS[g], lw=1.65, label=f"{g}   {label}")
            ax.scatter(x[-1], y[-1], color=COLORS[g], s=16, zorder=4)
    for ax, title in zip(axes.flat, titles):
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(axis="y", color="#e1e8ee")
        ax.set_xlim(left=0)
        if by_z:
            ax.axvline(20, color="#8191a5", ls=":", lw=1)
    axes[1, 0].axhline(mass / 100, color="#525c69", ls="--", lw=1)
    axes[0, 0].legend(fontsize=8.5, frameon=False, loc="upper left", ncol=2, bbox_to_anchor=(0, 1.47))
    for ax in axes[-1]:
        ax.set_xlabel("Nominal rise (mm)" if by_z else "Time from Lift (s)")
    fig.suptitle(
        f"{pose}   /   {mass} g     •     {'Matched displacement' if by_z else 'Load transfer'}",
        fontsize=16,
        fontweight="bold",
        x=0.04,
        ha="left",
    )
    save(fig, pose + ("_distance" if by_z else "_time"))


def overview() -> None:
    rows = load("trials")
    fig, axes = plt.subplots(1, 3, figsize=(12, 6.6), layout="constrained", sharey=True)
    poses = ["c0263", "c0245", "c0233", "c0249", "c0255"]
    items = [(p, m) for m in (400, 600, 800) for p in poses]
    for j, (ax, title) in enumerate(zip(axes, ["Outcome", "Clear (s)", "Peak force (N)"])):
        ax.set_title(title, pad=12)
        for k, g in enumerate(GROUPS):
            for i, (p, m) in enumerate(items):
                r = next(x for x in rows if x["group"] == g and x["pose"] == p and int(x["mass"]) == m)
                v = [
                    ("clean" if r["clean"] == "True" else "pre" if r["lift"] == "False" else "drop"),
                    r["clear_lift_s"],
                    r["max_actual"],
                ][j]
                val = v if j == 0 or v == "NA" else f"{float(v):.2f}" if j == 1 else f"{float(v):.1f}"
                c = {"clean": "#d4f2e8", "pre": "#e4e9ef", "drop": "#fce4d8"}.get(
                    val, "#f2f6fa" if i % 2 == 0 else "#e7edf4"
                )
                if j == 2 and float(v) > 60:
                    c = "#ffbf9c"
                ax.add_patch(plt.Rectangle((k - 0.48, i - 0.47), 0.96, 0.94, color=c))
                ax.text(k, i, val, ha="center", va="center", fontsize=10)
        ax.set(
            xticks=range(4),
            xticklabels=list(GROUPS),
            yticks=range(15),
            yticklabels=[f"{m} g   {p}" for p, m in items],
            xlim=(-0.5, 3.5),
            ylim=(14.5, -0.5),
        )
        ax.xaxis.tick_top()
        for label, g in zip(ax.get_xticklabels(), GROUPS):
            label.set_color(COLORS[g])
            label.set_fontweight("bold")
        for y in [4.5, 9.5]:
            ax.axhline(y, color="#526783")
        ax.tick_params(length=0, pad=5)
        ax.spines[["left", "bottom"]].set_visible(False)
    fig.suptitle("Paired trials    /    15 cases per group", fontweight="bold", fontsize=16)
    save(fig, "overview")


if __name__ == "__main__":
    overview()
    traces("c0263", 800)
    traces("c0263", 800, True)
    traces("c0255", 400)
