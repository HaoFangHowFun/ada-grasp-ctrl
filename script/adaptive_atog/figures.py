"""Portable, traceable plots for all 15 matched conditions."""

import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from frames import GROUPS, POSES, folder, Run, DIGITS
from analyze import ROOT

plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "font.size": 9,
        "axes.labelcolor": "#314561",
        "text.color": "#182d47",
        "axes.edgecolor": "#bfcadb",
        "xtick.color": "#42566c",
        "ytick.color": "#42566c",
        "axes.grid": True,
        "grid.alpha": 0.2,
    }
)
figs = ROOT / "figures"
figs.mkdir(exist_ok=True)
colors = dict(zip(GROUPS, ["#425575", "#a0559c", "#315bab", "#c34748", "#008776", "#677ca2", "#e28618"]))
mass = [400, 600, 800]


def rows(name):
    return list(csv.DictReader((ROOT / (name + ".csv")).open()))


trials = rows("trials")
T = {(r["pose"], int(r["mass"]), r["group"]): r for r in trials}


def yes(x):
    return x == "True"


def save(fig, name):
    fig.savefig(figs / f"{name}.png", dpi=135, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def outcome(t):
    if yes(t["clean"]):
        return 0
    if yes(t["joint_stop"]):
        return 5
    if not yes(t["lift"]):
        return 1
    if t["reason"] == "live_collision":
        return 6
    if yes(t["physical_hold"]):
        return 4 if not yes(t["loss"]) else 7
    if yes(t["raised"]):
        return 3
    return 2


def matrix():
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1, 4.4]}, layout="constrained")
    X = np.array([[sum(yes(T[p, m, g]["clean"]) for p in POSES) for m in mass] for g in GROUPS])
    y = np.array([[outcome(T[p, m, g]) for m in mass for p in POSES] for g in GROUPS])
    a.imshow(X, cmap="GnBu", aspect="auto", vmin=0, vmax=5)
    b.imshow(
        y,
        aspect="auto",
        cmap=ListedColormap(["#007f73", "#dae2eb", "#f6dbb2", "#ce9c68", "#5675a7", "#b84457", "#793c5e", "#594090"]),
        vmin=0,
        vmax=7,
    )
    for ax in [a, b]:
        ax.set_yticks(range(7), GROUPS.keys())
        ax.grid(False)
        ax.tick_params(length=0, pad=8)
    a.set_xticks(range(3), mass)
    a.set_title("Clean / 5   ·   g", pad=12)
    b.set_title(
        "Trials  ·  400 g                                      600 g                                800 g",
        pad=12,
    )
    b.set_xticks(range(15), POSES * 3)
    for i, g in enumerate(GROUPS):
        for j, v in enumerate(X[i]):
            a.text(j, i, f"{v}/5", ha="center", va="center", weight="bold")
        for j, v in enumerate(y[i]):
            b.text(
                j,
                i,
                ["OK", "Gate", "Lift", "Hold", "Degr.", "Limit", "Coll.", "Loss"][v],
                ha="center",
                va="center",
                color="white" if v not in (1, 2, 3) else "#182d47",
            )
    for edge in [4.5, 9.5]:
        b.axvline(edge, color="white", lw=4)
    fig.suptitle("01    /    Mug lift & hold     •     105 closed-loop trials", fontsize=17, ha="left", x=0)
    save(fig, "outcomes")
    fig, ax = plt.subplots(1, 3, figsize=(13, 4), layout="constrained", sharey=True)
    for a, m in zip(ax, mass):
        count = []
        for j, g in enumerate("FEG"):
            keep = [T[p, m, g] for p in POSES if T[p, m, g]["steady"] != "NA"]
            count.append(len(keep))
            for t in keep:
                a.scatter(j, float(t["steady"]), s=70, c=colors[g], zorder=5)
                a.scatter(j, float(t["steady_target"]), s=100, marker="_", color="#172c48", zorder=6)
                a.annotate(
                    t["pose"],
                    (j, float(t["steady"])),
                    xytext=(-15, 9 if t["pose"] == "c0249" else -16),
                    textcoords="offset points",
                )
        for p in POSES:
            q = [float(T[p, m, g]["steady"]) if T[p, m, g]["steady"] != "NA" else np.nan for g in "FEG"]
            a.plot(q, color="#788696", lw=1)
        for y in [1.2, 1.6, 2.0]:
            a.axhline(m * 0.02 * y, ls=":", color="#63788d")
            a.text(-0.4, m * 0.02 * y + 0.3, f"γ {y:.1f}", fontsize=8)
        a.set(
            xlim=(-0.5, 2.5), ylim=(0, 35), xticks=range(3), xticklabels=[g + f"   n={v}" for g, v in zip("FEG", count)]
        )
        a.set_title(f"{m} g   •   {sum(count)} uninterrupted holds")
        if not sum(count):
            a.text(1, 5, "No eligible pair", ha="center")
    ax[0].set_ylabel("Whole-hand normal force [N]")
    fig.suptitle(
        "02    /    Final second of Hold    •    dots actual, bars target, dotted γmg/μ    •    g = 10 m/s²",
        x=0,
        ha="left",
        fontsize=14,
    )
    save(fig, "steady")


def line(a, r, g, origin, signals):
    t = (np.arange(r.end + 1) - origin) * 0.004
    ix = (r.starts - origin) * 0.004
    col = colors[g]

    def values(fn):
        return [fn(d) if fn(d) is not None else np.nan for d in r.ticks]

    a[0].plot(t, r.f["grip"], color=col, lw=0.85)
    a[0].step(ix, values(lambda d: d["target"]), where="post", color="#16293f", lw=1, ls="--")
    a[0].plot(ix, values(lambda d: d["predicted_n"]), ".", ms=2.5, c="#bf4683")
    if signals:
        a[1].plot(t, r.f["hand_fz"], color=col, lw=0.75)
        a[1].plot(t, r.f["table_fz"], color="#a39c89", lw=0.7)
        a[1].axhline(r.info["mass"] * 0.01, ls=":", lw=0.9, color="#182d47")
        a[2].plot(t, r.height, color=col, lw=1)
        a[2].axhline(30, ls=":", lw=0.8, color="#345c75")
        if g in "DE":
            for fn in [min, max] if g == "D" else [max]:
                a[3].step(
                    ix,
                    values(
                        lambda d: (
                            d.get("hand_gamma")
                            if g == "E"
                            else fn(d["gamma"])
                            if d["phase"] in ("lift", "hold") and d["gamma"]
                            else None
                        )
                    ),
                    where="post",
                    c=col,
                    lw=1.4,
                )
        else:
            a[3].text(0.05, 0.68, "γ off", transform=a[3].transAxes)
        a[3].set_ylim(1, 2.2)
        e = a[4]
        for k, q in enumerate(
            [
                [(r.index(v["time_s"]) - origin) * 0.004 for v in r.slips],
                ix[[not d["solver"]["accepted"] for d in r.ticks]],
                t[r.f["saturated"].any(1)],
                t[(r.excess > 0).any(1)],
            ]
        ):
            e.plot(q, [k] * len(q), "|", ms=7, c=["#df9823", "#be315d", "#78418e", "#222f47"][k])
        e.set_yticks(range(4), ["Slip", "Reject", "SAT", "Limit"], fontsize=7)
        e.set_ylim(-0.7, 3.7)
    for s in a:
        if r.lift is not None:
            s.axvline(0, lw=1, c="#407ecc", alpha=0.7)
        if np.any(r.f["phase"] == "hold"):
            s.axvspan(5, t[-1], color="#7698c5", alpha=0.1)
        s.axvline(t[-1], c="#999999", ls=":", lw=0.6)
    a[0].set_title(g + "   /   " + GROUPS[g], color=col)
    a[-1].set_xlabel("Lift [s]" if r.lift is not None else "Squeeze [s]")


def history(p, m, runs):
    fig, a = plt.subplots(
        5,
        4,
        figsize=(16, 9.4),
        layout="constrained",
        sharex="col",
        gridspec_kw={"height_ratios": [2, 1.2, 1.1, 0.8, 0.8]},
    )
    for j, g in enumerate("EFGD"):
        r = runs[g]
        line(a[:, j], r, g, r.lift, True)
        a[0, j].set_yscale("symlog", linthresh=20)
        a[0, j].set_yticks([0, 5, 15, 30, 100, 300, 600], ["0", "5", "15", "30", "100", "300", "600"])
        a[0, j].set_ylim(-1, 720)
        a[2, j].set_ylim(-20, 115)
    for s, y in zip(a[:, 0], ["Normal [N]", "World Z [N]", "Δh [mm]", "γ", "Events"]):
        s.set_ylabel(y)
    fig.suptitle(
        f"{p}    /    {m} g    •    Grip · target -- · pred. dots  |  Support, mg  |  Blue Lift, shaded Hold",
        x=0,
        ha="left",
        fontsize=14,
    )
    save(fig, p + "_" + str(m))


def diagnostic(m, runs):
    fig, a = plt.subplots(4, 4, figsize=(16, 9), layout="constrained", sharex="col")
    for j, g in enumerate("ADEG"):
        r = runs[g]
        x = (np.arange(r.end + 1) - r.home) * 0.004
        a[0, j].plot(x, np.rad2deg(r.angles[:, 17]), color=colors[g])
        a[1, j].plot(x, r.f["torque"][:, 51], color=colors[g])
        for bound in r.md["limits"][51]:
            a[0, j].axhline(np.degrees(bound), ls="--", color="gray")
        for bound in [-r.cap, r.cap]:
            a[1, j].axhline(bound, ls="--", color="gray")
        for k, d in enumerate(DIGITS[:5]):
            a[2, j].plot(x, r.f["normal_n"][:, k], lw=0.8, label=d)
            a[3, j].plot(x, r.f["vertical_n"][:, k], lw=0.8)
        for s in a[:, j]:
            s.axvline(0, color="#6c8291", ls=":")
            for tick in (0.548, 0.620, 3.6):
                if x[-1] >= tick:
                    s.axvline(tick, lw=0.65, c="#b54a47", alpha=0.6)
        a[0, j].set_title(g + "   /   " + GROUPS[g], color=colors[g])
        a[-1, j].set_xlabel("Lift [s]")
    for s, y in zip(a[:, 0], ["CMC [deg]", "Torque [N m]", "Normal [N]", "Fz [N]"]):
        s.set_ylabel(y)
    a[2, 0].legend(fontsize=7, ncols=2)
    fig.suptitle(
        f"c0263    /    {m} g     • Pinky CMC & digits  |  Markers +0.548, +0.620, +3.600 s where observed",
        fontsize=14,
    )
    save(fig, "pinky_" + str(m))


def solvers():
    fig, a = plt.subplots(2, 2, figsize=(13, 7), layout="constrained")
    fixed = rows("fixed_solver")
    bins = ["S0", "S1", "S1m", "S2"]
    totals = [sum(int(x[k + "_ok"]) for x in fixed) for k in bins]
    a[0, 0].bar_label(a[0, 0].bar(bins, totals, color="#1a8274"), padding=2)
    a[0, 0].set_title("Accepted / 360    •    same frozen states")
    a[0, 0].set_ylim(0, 405)
    a[0, 0].text(
        0.06,
        0.1,
        "S0 → S1   +27 / −0      S1 → S2   +134 / −0",
        color="white",
        bbox=dict(facecolor="#184938", edgecolor="none"),
        transform=a[0, 0].transAxes,
    )
    summary = rows("summary")[-7:]
    left = a[0, 1]
    right = left.twinx()
    left.bar(list(GROUPS), [100 * float(x["rate"]) for x in summary], color=colors.values())
    right.plot(list(GROUPS), [float(x["ms_p95"]) for x in summary], "-o", color="#17293a")
    right.set_ylabel("Solve P95 [ms]")
    right.grid(False)
    left.set_ylabel("Rejected [%]")
    left.set_title("Closed loop    •    bars reject, line P95")
    for j, g in enumerate("CD"):
        r = Run(folder(ROOT, "c0233", 800, g))
        line([a[1, j]], r, g, r.lift or r.squeeze, False)
        a[1, j].set_title(g + "   /   c0233 · 800 g    •    " + ("no Lift" if not r.lift else "Lift then contact loss"))
        a[1, j].set_ylabel("Normal [N]")
    fig.suptitle("04    /    Solver and force establishment", fontsize=15)
    save(fig, "solver")


if __name__ == "__main__":
    matrix()
    solvers()
    for m in mass:
        for p in POSES:
            runs = {g: Run(folder(ROOT, p, m, g)) for g in GROUPS}
            history(p, m, runs)
            if p == "c0263" and m > 400:
                diagnostic(m, runs)
