"""Render the fixed matrix and data-selected trajectory examples from the audit."""

import csv
import io
import re
import numpy as np
import matplotlib.pyplot as plt
from penalty_metrics import OUT, GROUPS, MASSES, csvfile

COLORS = ["#7c8797", "#25496e", "#008674", "#c17610", "#ad405c"]
X = np.arange(5)
LABEL = ["A  off", "B  0", "C  0.01", "D  0.1", "E  1"]
NAMES = ["Baseline", "Decay", "λ 0.01", "λ 0.1", "λ 1"]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#c0ccd5",
        "axes.labelcolor": "#33495d",
        "text.color": "#19324c",
        "xtick.color": "#30465b",
        "ytick.color": "#30465b",
        "svg.fonttype": "none",
        "svg.hashsalt": "187",
        "axes.axisbelow": True,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e3e9ef",
        "ytick.major.size": 0,
        "xtick.major.size": 0,
        "axes.titleweight": "bold",
    }
)
rows = list(csv.DictReader((OUT / "trials.csv").open()))
by = {(r["group"], r["pair"]): r for r in rows}
common = [r["pair"] for r in rows if r["group"] == "A" and int(r["common"])]
pools = [[r for r in rows if r["group"] == g] for g in GROUPS]
aligned = [[by[g, i] for i in common] for g in GROUPS]
caption = f"Same {len(common)} strict successes in all five groups   /   A has decay off   /   B–E have decay on"


def values(sub, k):
    return np.array([float(r[k]) for r in sub if r.get(k)])


def means(k, groups=aligned):
    return np.array([values(sub, k).mean() for sub in groups])


def chart(title, subtitle, n=1, h=4.8):
    fig, axes = plt.subplots(1, n, figsize=(11, h), squeeze=False)
    fig.subplots_adjust(left=0.075, bottom=0.14, right=0.977, top=0.755, wspace=0.29)
    fig.text(0.036, 0.9, title, fontsize=17, weight="bold")
    fig.text(0.037, 0.83, subtitle, fontsize=10, color="#4a6278")
    return fig, axes[0]


def save(f, name):
    f.savefig(OUT / (name + ".png"), dpi=155)
    b = io.StringIO()
    f.savefig(b, format="svg", metadata={"Date": None})
    s = b.getvalue()
    s = re.sub(
        'width=".*?pt" height=".*?pt"', 'style="width:100%;height:auto;display:block"', s[s.index("<svg") :], count=1
    )
    (OUT / (name + ".html")).write_text(
        '<!doctype html><html><head><meta charset="utf-8"><title>Palm187 · '
        + name
        + '</title></head><body style="margin:0">'
        + s
        + "</body></html>"
    )
    plt.close(f)


def bars(ax, v, title="", fmt=".2f"):
    b = ax.bar(X, v, 0.65, color=COLORS)
    ax.set_xticks(X, LABEL)
    ax.bar_label(b, labels=[format(y, fmt) for y in v], padding=3)
    ax.set_title(title, fontsize=11, loc="left")
    ax.margins(y=0.2)


def paired():
    f, (a, b) = chart(
        "Strict grasp success by weight and mass",
        "All 200 conditions per group   /   λ is the excess-to-deficit ratio   /   50 attempts per mass",
        2,
    )
    bars(a, means("v5_clean", pools) * 100, "Strict success (%)", ".1f")
    a.set_ylim(0, 100)
    for j, sub in enumerate(pools):
        m = [100 * values([r for r in sub if int(r["mass_g"]) == w], "v5_clean").mean() for w in MASSES]
        b.bar(np.arange(4) + 0.16 * (j - 2), m, width=0.15, label=GROUPS[j], color=COLORS[j])
    b.set_xticks(range(4), [str(w) + " g" for w in MASSES])
    b.set_ylim(0, 118)
    b.set_yticks(np.arange(0, 101, 20))
    b.legend(ncol=5, frameon=False, loc="upper center", fontsize=9)
    b.set_title("Strict success (%) by mass", fontsize=11, loc="left")
    save(f, "success")
    for phase in ["hold", "lift"]:
        f, (a, b) = chart(phase.title() + "  /  Final 0.5 seconds", caption, 2)
        for j, (k, name, c) in enumerate(
            zip(
                ["ideal", "load", "target", "predicted", "actual"],
                ["Ideal", "Load", "Target", "Predicted", "Actual"],
                ["#bdc8d4", "#748da6", "#c17610", "#008674", "#253e60"],
            )
        ):
            a.bar(X + (j - 2) * 0.16, means(phase + "_" + k), 0.15, color=c, label=name)
        a.set_xticks(X, LABEL)
        a.set_ylabel("Mean force (N)")
        a.margins(y=0.29)
        a.legend(ncol=3, frameon=False, fontsize=9, loc="upper center")
        bars(b, means(phase + "_residual"), "Measured minus target (N)")
        b.axhline(0, c="#8091a0", lw=0.7)
        save(f, phase)
    f, axes = chart("Retained compensation and in-hand stability", caption, 3)
    for a, k, name in zip(
        axes,
        ["hold_S", "inhand_mm", "inhand_deg"],
        ["Final Hold S (N)", "Mean max. shift (mm)", "Mean max. rotation (°)"],
    ):
        bars(a, means(k), name)
        a.tick_params(axis="x", labelsize=8)
    save(f, "stability")
    f, axes = chart(
        "Contact extremes across all attempts",
        "Episode maxima   /   Log scale   /   Box spans the middle 50%   /   Points beyond 1.5 IQR are retained",
        2,
    )
    for a, key, title in zip(axes, ["peak_N", "penetration_mm"], ["Measured grip (N)", "Hand–object penetration (mm)"]):
        box = a.boxplot(
            [values(sub, key) for sub in pools],
            patch_artist=True,
            widths=0.49,
            medianprops={"color": "white", "linewidth": 1.7},
            flierprops={"markersize": 4, "markeredgecolor": "#8c3248"},
        )
        for patch, c in zip(box["boxes"], COLORS):
            patch.set_facecolor(c)
        a.set_xticks(X + 1, LABEL)
        a.set_yscale("log")
        a.set_title(title, loc="left", fontsize=11)
        if key == "penetration_mm":
            a.axhline(10, ls="--", color="#ad405c", lw=1)
    save(f, "peaks")
    f, axes = chart(
        "Weighted objective per accepted controller update",
        f"{len(common)} matched successes · Trial means (log) · Zeros omitted · Hold uses command posture",
        2,
        5.4,
    )
    f.subplots_adjust(bottom=0.23)
    for ph, a in zip(["lift", "hold"], axes):
        for j, sub in enumerate(aligned):
            v = np.array(
                [
                    values(sub, ph + "_obj_" + k).mean()
                    for k in [
                        "deficit",
                        "excess",
                        "posture" if ph == "lift" else "hand",
                        "wrench",
                        "tangential",
                        "increment",
                        "smooth",
                    ]
                ]
            )
            good = v > 0
            a.scatter(np.arange(7)[good] + (j - 2) * 0.14, v[good], s=26, label=GROUPS[j], color=COLORS[j])
        a.set_yscale("log")
        a.set_xticks(
            range(7), ["Deficit", "Excess", "Posture", "Wrench", "Tangent", "Step", "Smooth"], rotation=30, ha="right"
        )
        a.set_title(ph.title(), loc="left", fontsize=11)
    axes[1].legend(
        ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(0.46, 1), handletextpad=0, columnspacing=0.8
    )
    save(f, "objective")


def trajectory(i, g, name, title):
    f, axes = plt.subplots(3, 1, figsize=(11, 6.6), sharex=True, gridspec_kw={"height_ratios": [2, 2, 1]})
    f.subplots_adjust(left=0.09, bottom=0.11, right=0.97, top=0.84, hspace=0.36)
    f.text(0.043, 0.93, title, weight="bold", size=16)
    f.text(
        0.043,
        0.887,
        i.replace("_", "  ") + " g   /   Lift 0–5 s   /   Hold 5–7 s   /   Shading marks S reductions",
        color="#4a6278",
    )
    for ax, label in zip(axes, ["B", g]):
        r = by[label, i]
        tr = np.load(OUT / "cache" / label / (r["id"] + ".npz"))
        t = tr["t"]
        for key, col, ls in [("actual", "#25496e", "-"), ("predicted", "#008674", "--"), ("target", "#c17610", ":")]:
            ax.plot(t, tr[key], color=col, label=key.title(), lw=1.45, ls=ls)
        ax.fill_between(t, 0, 1, where=tr["decay"] > 0, transform=ax.get_xaxis_transform(), color="#008674", alpha=0.09)
        ax.set_title(label + "   λ = " + r["ratio"] + "   /   " + r["reason"], loc="left", size=10)
        ax.set_ylabel("Force (N)")
        ax.set_ylim(bottom=0)
        axes[2].plot(t, tr["S"], color=COLORS[GROUPS.index(label)], label=label, lw=1.8)
        tr.close()
    for ax in axes:
        ax.set_xlim(0, 7)
        ax.axvline(5, c="#707e87", ls="--", lw=0.9)
        ax.legend(ncol=3, loc="lower right", bbox_to_anchor=(1, 0.98), frameon=False, fontsize=9)
    axes[2].set_ylabel("S (N)")
    axes[2].set_xlabel("Time since Lift began (s)")
    save(f, name)


if __name__ == "__main__":
    paired()
    examples = []
    for g in "CDE":
        for i in common:
            b, r = by["B", i], by[g, i]
            if int(r["deep"]) or int(b["deep"]):
                continue
            examples.append(dict(pair=i, group=g, reduction=float(b["hold_actual"]) - float(r["hold_actual"])))
    examples.sort(key=lambda x: x["reduction"])
    csvfile(OUT / "reductions.csv", examples)
    for r in (examples[-1],):
        trajectory(
            r["pair"],
            r["group"],
            "unloading",
            "Successful unloading  /  Largest matched Hold reduction without deep contact",
        )
    failures = [
        r
        for r in rows
        if r["group"] in "CDE" and not int(r["v5_clean"]) and int(by["B", r["pair"]]["v5_clean"]) and int(r["unload"])
    ]
    failures.sort(
        key=lambda r: (-int(r["lost_unload"]), -int(r["renewed_unload"]), int(r["deep"]), r["pair"], r["group"])
    )
    csvfile(OUT / "failures.csv", failures)
    if failures:
        r = failures[0]
        trajectory(r["pair"], r["group"], "failure", "Failure after unloading  /  A matched loss versus decay alone")
