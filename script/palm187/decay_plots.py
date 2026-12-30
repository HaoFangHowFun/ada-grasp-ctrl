"""Static, local plots and stand-alone SVG embeds for the research page."""

import io
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from decay_metrics import OUT, MASSES, cohort, values, read

rows = read(OUT / "records.json")
groups = ["A", "B"]
colors = ["#405b82", "#008673"]
red = "#c0582b"
mpl.rcParams.update(
    {
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#ced8e1",
        "axes.axisbelow": True,
        "text.color": "#163449",
        "xtick.color": "#365369",
        "ytick.color": "#365369",
        "axes.labelcolor": "#365369",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "svg.fonttype": "none",
        "font.family": "DejaVu Sans",
    }
)
X = np.arange(4)
n = len(cohort(rows, "paired", 0, "A"))
names = ["A   Baseline", "B   Slip decay"]


def start(title: str, sub: str, h: float = 5.2) -> plt.Figure:
    f = plt.figure(figsize=(11, h))
    f.text(0.05, 1 - 0.37 / h, title, weight="bold", fontsize=18)
    f.text(0.05, 1 - 0.7 / h, sub, color="#456179")
    return f


def axis(f: plt.Figure, pos: list) -> plt.Axes:
    a = f.add_axes(pos)
    a.grid(axis="y", color="#e1e9ec", lw=0.8)
    a.tick_params(pad=6)
    return a


def finish(f: plt.Figure, name: str) -> None:
    f.savefig(OUT / (name + ".png"), dpi=165)
    buf = io.StringIO()
    f.savefig(buf, format="svg", metadata={"Date": None})
    s = buf.getvalue()
    s = s[s.index("<svg") :].replace('width="792pt"', 'style="width:100%;height:auto"')
    html = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>'
        + name
        + '</title><body style="margin:0;background:white">'
        + s
        + "</body></html>"
    )
    (OUT / (name + ".html")).write_text(html)
    plt.close(f)


def val(g: str, m: int, k: str, c: str = "paired") -> np.ndarray:
    return values(cohort(rows, c, m, g), k)


def legend(f: plt.Figure, top: float) -> None:
    f.legend(
        [Line2D([0], [0], color=i, lw=4) for i in colors],
        names,
        loc="upper center",
        bbox_to_anchor=(0.5, top),
        ncol=2,
        frameon=False,
    )


f = start(
    "Strict grasp success by mass",
    "50 paired conditions per mass   /   All attempts count, including solver degradation",
)
a = axis(f, [0.09, 0.14, 0.87, 0.59])
for i, g in enumerate(groups):
    y = [int(val(g, m, "v5_clean", "attempted").sum()) for m in MASSES]
    bars = a.bar(X + (i - 0.5) * 0.34, np.array(y) * 2, 0.32, color=colors[i])
    a.bar_label(bars, labels=[f"{v}/50" for v in y], padding=4)
a.set(ylim=(0, 110), ylabel="Strict success (%)", xticks=X, xticklabels=[f"{m} g" for m in MASSES])
legend(f, 0.84)
finish(f, "success")

f = start(
    "Measured grip at the end of Hold",
    "Mean over the final 0.5 s   /   Numbers below each mass give valid windows in A and B",
)
for j, c in enumerate(["attempted", "paired"]):
    a = axis(f, [0.07 + j * 0.49, 0.16, 0.409, 0.5])
    for i, g in enumerate(groups):
        y = [val(g, m, "hold_actual", c).mean() for m in MASSES]
        bars = a.bar(X + (i - 0.5) * 0.36, y, 0.34, color=colors[i])
        a.bar_label(bars, fmt="%.1f", padding=4, fontsize=10)
    a.set(
        ylim=(0, 42),
        ylabel="Grip (N)",
        xticks=X,
        xticklabels=[f"{m} g\n" + " / ".join(str(len(val(g, m, "hold_actual", c))) for g in groups) for m in MASSES],
    )
    a.set_title(["All complete windows", f"Both successful · {n} pairs"][j], weight="bold")
legend(f, 0.84)
finish(f, "hold")

f = start(
    "Which component of excess force changed?",
    f"Final Hold   /   {n} paired successes   /   A baseline and B decay   /   Labels give total excess in N",
)
a = axis(f, [0.085, 0.17, 0.88, 0.55])
xp = np.array([m + off for m in X for off in (-0.19, 0.19)])
base = np.zeros(8)
for k, label, col in zip(
    ["load_gap", "margin", "residual"],
    ["Load − ideal", "Target − load", "Actual − target"],
    ["#637ea8", "#008673", "#d77a39"],
):
    y = np.array([val(g, m, "hold_" + k).mean() for m in MASSES for g in groups])
    a.bar(xp, y, width=0.34, bottom=base, label=label, color=col)
    base += y
for x, y in zip(xp, base):
    a.text(x, y + 0.5, f"{y:.2f}", ha="center", weight="bold")
a.set_xticks(xp, groups * 4)
for x, m in zip(X, MASSES):
    a.text(x, -0.18, str(m) + " g", ha="center", transform=a.get_xaxis_transform())
a.set(ylabel="Excess above ideal (N)", ylim=(-0.4, max(base) * 1.15))
a.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False)
finish(f, "decomposition")


def trace(x: dict) -> dict:
    with np.load(OUT / "traces" / (x["id"] + ".npz")) as z:
        return dict(z)


f = start(
    "Slip compensation through Lift and Hold", "Mean S across matched successful grasps   /   Hold begins at 5 s", 6.6
)
for j, m in enumerate(MASSES):
    a = axis(f, [0.075 + (j % 2) * 0.49, 0.55 - (j // 2) * 0.44, 0.393, 0.225])
    a.axvspan(5, 7, color="#e7eef1")
    for i, g in enumerate(groups):
        y = np.mean([trace(x)["S"] for x in cohort(rows, "paired", m, g)], axis=0)
        a.step(np.arange(0, 1751, 25) * 0.004, np.r_[y[::25], y[-1]], where="post", lw=2, color=colors[i])
    a.set(xlim=(0, 7), ylim=(0, 20), ylabel="S (N)")
    if j >= 2:
        a.set_xlabel("Seconds from Lift")
    a.set_title(f"{m} g", weight="bold")
legend(f, 0.9)
finish(f, "compensation")

f = start(
    "In-hand stability across matched grasps",
    "Peak palm-relative motion from Lift entry   /   Log axes   /   Dashed line = equal",
    5.8,
)
for i, (k, label) in enumerate([("inhand_mm", "Translation (mm)"), ("inhand_deg", "Rotation (degrees)")]):
    a = axis(f, [0.087 + i * 0.494, 0.18, 0.37, 0.576])
    lim = val("A", 0, k).tolist() + val("B", 0, k).tolist()
    bounds = [min(lim) * 0.8, max(lim) * 1.25]
    a.plot(bounds, bounds, color="#678193", ls="--", lw=1)
    for m, col in zip(MASSES, ["#4575ad", "#009585", "#e89724", "#9d4890"]):
        a.scatter(val("A", m, k), val("B", m, k), color=col, alpha=0.75, s=22, label=f"{m} g")
    a.set(xscale="log", yscale="log", xlim=bounds, ylim=bounds, xlabel="A   Baseline", ylabel="B   Slip decay")
    a.set_title(label, weight="bold")
f.legend(*a.get_legend_handles_labels(), ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.01), frameon=False)
finish(f, "stability")

pairs = list(zip(rows[::2], rows[1::2]))
quiet = [(a, b) for a, b in pairs if b["paired"] and b.get("renewed") == 0 and b["hold_actual"] < a["hold_actual"]]
again = [(a, b) for a, b in pairs if b["paired"] and b.get("within_half") == 1 and not a.get("within_half")]
if not again:
    again = [(a, b) for a, b in pairs if b["paired"] and b.get("any_half") == 1]
chosen = [
    max(quiet, key=lambda z: z[0]["hold_actual"] - z[1]["hold_actual"]),
    min(again, key=lambda z: z[1]["latency"]),
]
print("Examples", [x["pair"] for _, x in chosen])
for j, (aa, bb) in enumerate(chosen):
    f = start(
        ("Successful reduction without renewed slip" if not j else "Slip returns after force reduction"),
        bb["pair"].rsplit("_", 1)[0]
        + "   /   "
        + str(bb["mass_g"])
        + " g   /   Shaded region = Hold   /   Orange ticks = B slip detections",
        6.2,
    )
    u = axis(f, [0.085, 0.51, 0.875, 0.26])
    v = axis(f, [0.085, 0.12, 0.875, 0.255])
    for ax in [u, v]:
        ax.axvspan(5, 7, color="#e7eef1")
        ax.axvline(bb["first_decay"], color="#a65d2b", ls="--", lw=1.4)
        ax.set_xlim(0, 7)
    for i, row in enumerate([aa, bb]):
        z = trace(row)
        u.plot(z["t"], z["actual"], color=colors[i], lw=1.45)
        v.step(np.arange(71) * 0.1, np.r_[z["S"][::25], z["S"][-1]], where="post", color=colors[i], lw=2)
    u.set_ylabel("Actual grip (N)")
    u.set_ylim(bottom=0)
    v.set(ylim=(-0.5, 22), ylabel="S (N)", xlabel="Time from Lift entry (s)")
    v.plot(z["events"], np.full(len(z["events"]), 21), "|", color=red, ms=9)
    u.set_title("Dashed line marks the first reduction in B", loc="left", fontsize=10)
    legend(f, 0.89)
    finish(f, ["reduction", "renewal"][j])
