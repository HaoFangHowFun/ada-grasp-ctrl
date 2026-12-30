"""Publication figures. Physical phase alignment, no interpolation between phases."""

import csv
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from stats import out, groups, names, objects, sub, keys, mass, common, mean, values

plt.rcParams.update(
    {
        "font.size": 11,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#bfccd3",
        "axes.labelcolor": "#24374a",
        "text.color": "#142f44",
        "xtick.color": "#334d60",
        "ytick.color": "#334d60",
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)
palette = ["#4266a1", "#8c58a6", "#d47728", "#187d70", "#ac355b"]
marks = ["o", "s", "^", "D", "P"]
handles = [Line2D([], [], color=c, lw=3, marker=m, label=label) for c, m, label in zip(palette, marks, names)]


def vals(k, p=common):
    return np.array([mean(p, g, k) for g in groups])


def canvas(n=1, h=5.8):
    fig, axs = plt.subplots(1, n, figsize=(12.5, h), squeeze=False)
    return fig, axs[0]


def finish(key, title, note, top=0.76, bottom=0.17, legend=True, left=0.076, right=0.975):
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom, wspace=0.33)
    fig.text(0.042, 0.95, title, fontsize=18, weight="bold", va="top")
    fig.text(0.042, 0.885, note, fontsize=10, color="#476579", va="top")
    if legend:
        fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=10, frameon=False, bbox_to_anchor=(0.52, 0.01))
    for ax in axs:
        if not ax.images:
            ax.grid(axis="y", color="#e2eaef")
    for ext in ["png", "svg"]:
        fig.savefig(out / (key + "." + ext), dpi=300)
    fig.savefig(out / ("mini_" + key + ".png"), dpi=50)
    pdf.savefig(fig)
    plt.close(fig)


def bars(ax, ys, labs, unit, digits=1):
    x = np.arange(len(labs))
    ys = np.array(ys)
    w = 0.16
    for i, v in enumerate(ys.T):
        b = ax.bar(x + (i - 2) * w, v, w * 0.94, color=palette[i])
        ax.bar_label(b, fmt="%." + str(digits) + "f", padding=3, fontsize=8.5)
    ax.set_xticks(x, labs)
    ax.set_ylabel(unit)
    ax.set_ylim(0, ys.max() * 1.2)


def single(ax, y, title, digits=1):
    b = ax.bar(range(5), y, 0.69, color=palette)
    ax.bar_label(b, fmt="%." + str(digits) + "f", padding=3, fontsize=10)
    ax.set_xticks([])
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_ylim(0, max(y) * 1.20)


pdf = PdfPages(out / "Palm187-Figures.pdf")
fig, axs = canvas()
ax = axs[0]
y = vals("strict", keys) * 100
b = ax.bar(range(5), y, 0.67, color=palette)
ax.bar_label(b, labels=[f"{x:.1f}%   ·   {round(2 * x)}/200" for x in y], padding=6, fontsize=10)
ax.set_xticks(range(5), names)
ax.set_ylim(0, 105)
ax.set_ylabel("Strict success (%)")
finish(
    "success",
    "Strict success across all 200 conditions",
    "Each controller uses the same 10 objects, 5 grasps per object and 4 masses. Failures before liftoff are included.",
    legend=False,
    bottom=0.11,
)
fig, axs = canvas()
ax = axs[0]
for i, g in enumerate(groups):
    y = [mean(sub(keys, m), g, "strict") * 100 for m in mass]
    ax.plot(mass, y, color=palette[i], marker=marks[i], lw=2, ms=8)
ax.set_xticks(mass, [str(m) + " g" for m in mass])
ax.set_ylabel("Strict success (%)")
ax.set_ylim(0, 105)
finish(
    "mass", "Success by object mass", "50 conditions per mass and controller. Lines connect the four measured masses."
)
fig, axs = canvas(h=6.1)
ax = axs[0]
data = np.array([vals("strict", sub(keys, o)) * 100 for o in objects]).T
im = ax.imshow(data, aspect="auto", vmin=0, vmax=100, cmap="Blues")
ax.set_xticks(range(len(objects)), [o.replace("_", "\n").title() for o in objects], fontsize=10)
ax.set_yticks(range(5), names)
for t, c in zip(ax.get_yticklabels(), palette):
    t.set_color(c)
    t.set_weight("bold")
for (i, j), v in np.ndenumerate(data):
    ax.text(j, i, f"{v:.0f}%", ha="center", va="center", color="white" if v > 55 else "#18384c", weight="bold")
finish(
    "objects",
    "Success by object",
    "20 conditions per cell. Darker cells indicate higher strict success.",
    top=0.77,
    legend=False,
    left=0.197,
    bottom=0.125,
)
fig, axs = canvas()
bars(
    axs[0],
    [vals("carry_N", sub(common, m)) for m in mass],
    [f"{m} g    (n = {len(sub(common, m))})" for m in mass],
    "Mean grip force (N)",
)
finish(
    "force_mass",
    "Lift and Hold grip by mass",
    "Five-way strict successes only. Each condition contributes its mean over 5 s of Lift and 2 s of Hold.",
)
note = "Same 125 five-way strict successes. Values are means of condition-level measurements."
fig, axs = canvas()
stages = ["Grasp", "Squeeze", "Lift", "Hold"]
bars(axs[0], [vals(s.lower() + "_N") for s in stages], stages, "Mean grip force (N)")
finish("stages", "Grip force by phase", note)
fig, axs = canvas()
ax = axs[0]
curves = list(csv.DictReader(open(out / "curves.csv")))
for i, g in enumerate(groups):
    d = [r for r in curves if r["group"] == g]
    for j in range(4):
        y = np.array([[float(r[k]) for k in ["mean", "p10", "p90"]] for r in d[j * 101 : (j + 1) * 101]]).T
        x = np.linspace(j, j + 1, 101)
        ax.fill_between(x, y[1], y[2], color=palette[i], alpha=0.095, lw=0)
        ax.plot(x, y[0], color=palette[i], lw=1.9)
for x in (1, 2, 3):
    ax.axvline(x, ls=":", color="#7f919b")
ax.set_xticks(np.arange(4) + 0.5, [s + "    0–100%" for s in stages])
ax.set(xlim=(0, 4), ylabel="Grip force (N)", ylim=(0, None))
finish(
    "curves",
    "Mean grip trajectory and between-condition variation",
    (
        "Each phase independently resampled to 101 points. Shading shows P10–P90 "
        "across 125 pairs. Width does not represent elapsed time."
    ),
)
for key, title, cols in [
    (
        "peak",
        "Peak loading and total force exposure",
        [("total_peak", "Peak (N)"), ("total_p95", "Within-trial P95 (N)"), ("total_Ns", "Integral (N·s)")],
    ),
    (
        "precision",
        "Object disturbance before Lift",
        [("pre_mm", "Maximum translation (mm)"), ("pre_deg", "Maximum rotation (°)")],
    ),
    (
        "stability",
        "Motion in the palm at the end of Hold",
        [
            ("air_H_mm", "Translation (mm)"),
            ("air_H_deg", "Rotation (°)"),
            ("air_omega", "Mean speed since confirmation (°/s)"),
        ],
    ),
    (
        "safety",
        "Safety diagnostics across all 200 conditions",
        [("deep", "Penetration >10 mm"), ("joint", "Joint-limit stops"), ("drop", "Drop flags"), ("loss", "Grip loss")],
    ),
    (
        "timing",
        "Elapsed phase times and contact wait",
        [
            ("grasp_s", "Grasp (s)"),
            ("squeeze_s", "Squeeze (s)"),
            ("wait_s", "Extra wait in Squeeze (s)"),
            ("duration", "Total (s)"),
        ],
    ),
]:
    fig, axs = canvas(len(cols))
    for ax, (m, t) in zip(axs, cols):
        if key == "safety":
            y = np.array([sum(values(keys, g, m)) for g in groups])
            single(ax, y, t, 0)
        else:
            single(ax, vals(m), t, 2)
    msg = {
        "precision": (
            "125 pairs. Maximum relative to the initial world pose, from Pregrasp through the last frame before Lift."
        ),
        "stability": (
            "125 pairs. Last 0.5 s relative to confirmed liftoff. Angular "
            "speed uses the entire post-confirmation interval."
        ),
        "safety": (
            "Counts can overlap. Drop includes a drop stop or losing retention after "
            "reaching 30 mm. Grip loss records any zero-force frame in Lift or Hold."
        ),
        "timing": (
            "125 pairs. Extra wait is already included in Squeeze. "
            "Total includes 0.4 s Pregrasp, 5 s Lift and 2 s Hold."
        ),
    }
    finish(key, title, msg.get(key, note), top=0.715, bottom=0.155)
fig, axs = canvas()
ax = axs[0]
for i, (x, y) in enumerate(zip(vals("carry_N"), 100 * vals("strict", keys))):
    ax.scatter(x, y, s=146, marker=marks[i], color=palette[i])
    ax.annotate(
        f"{names[i]}   {x:.2f} N, {y:.1f}%",
        (x, y),
        xytext=[(12, 7), (-12, -5), (12, -15), (12, 2), (12, 4)][i],
        textcoords="offset points",
        ha="right" if i == 1 else "left",
        color=palette[i],
        weight="bold",
        fontsize=10,
    )
ax.set(xlabel="Mean grip during Lift + Hold (N)", ylabel="Strict success (%)", xlim=(10, 37), ylim=(67, 97))
finish(
    "tradeoff",
    "Success and grip force",
    (
        "Success uses all 200 conditions. Force uses the same 125 successes for "
        "each controller. Upper left favors higher success with less force."
    ),
    legend=False,
    bottom=0.16,
)
pdf.close()
