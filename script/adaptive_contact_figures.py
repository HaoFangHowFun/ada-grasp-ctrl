"""Render synchronized physical traces and pose-paired aggregate comparisons."""

import csv
from pathlib import Path
from itertools import product

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np


COLOR = ["#385d97", "#ce6d24", "#007d72"]
DIGITS = ["thumb", "index", "middle", "ring", "pinky"]
FINGER = ["#086d70", "#b46820", "#3e609c", "#8146a3", "#c03046"]


def rows(out: Path, name: str) -> list[dict]:
    with (out / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


def save(fig: object, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight", dpi=150, facecolor="white")
    plt.close(fig)


def overview(out: Path, figs: Path) -> None:
    """Display all five matched poses, including failures and missing Lift segments."""
    trials = rows(out, "trials")
    loads = rows(out, "loads")
    poses = list(dict.fromkeys(r["pose"] for r in trials))
    masses = sorted({int(r["mass_g"]) for r in trials})
    for family in "PU":
        data = {(r["pose"], int(r["mass_g"]), r["strategy"]): r for r in trials if r["family"] == family}
        clear = {
            (r["pose"], int(r["mass_g"]), r["strategy"]): r
            for r in loads
            if r["family"] == family and r["event"] == "clear"
        }
        keys = list(product(masses, poses))
        fig, (ax, b) = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={"width_ratios": [1.2, 1]}, layout="constrained")
        fig.suptitle(f"{family}   /   Lift and Hold success by strategy", fontsize=17, weight="bold")
        for j, s in enumerate("ABC"):
            heights = [sum(data[c, m, s]["clean"] == "True" for c in poses) for m in masses]
            bars = ax.bar(np.arange(3) + 0.25 * (j - 1), np.array(heights) * 20, width=0.22, color=COLOR[j], label=s)
            ax.bar_label(bars, labels=[f"{n}/5" for n in heights], padding=4)
        ax.set(xticks=range(3), xticklabels=[f"{m} g" for m in masses], ylabel="Clean success (%)", ylim=(0, 100))
        ax.legend(ncol=3, loc="upper center")
        ax.grid(axis="y", alpha=0.23)
        z = np.array([[data[c, m, s]["clean"] == "True" for s in "ABC"] for m, c in keys])
        b.imshow(z, aspect="auto", vmin=0, vmax=1, cmap=ListedColormap(["#eff2f4", "#b9e7d6"]))
        b.set(
            yticks=range(len(keys)),
            yticklabels=[f"{m} g   {c}" for m, c in keys],
            xticks=range(3),
            xticklabels=list("ABC"),
        )
        b.xaxis.tick_top()
        for i, j in product(range(len(keys)), range(3)):
            label = "pass" if z[i, j] else "fail"
            if z[i, 0] != z[i, j]:
                label += "  (+)" if z[i, j] else "  (-)"
            if j == 2 and z[i, j] and not z[i, 1]:
                label += "  (+B)"
            b.text(j, i, label, ha="center", va="center", color="#095749" if z[i, j] else "#914233")
        for y in (4.5, 9.5):
            b.axhline(y, color="white", lw=3)
        b.set_xlabel("+ / -  change vs A     |     +B  recovered vs B")
        save(fig, figs / f"success_{family}.png")

        fig, axes = plt.subplots(
            1,
            4,
            figsize=(14, 14),
            sharey=True,
            gridspec_kw={"width_ratios": [1.6, 2.8, 1.7, 0.65]},
            layout="constrained",
        )
        fig.suptitle(
            f"{family}   /   Wait, support at clearance and observed pinky CMC saturation", fontsize=16, weight="bold"
        )
        names = []
        for i, (m, c, s) in enumerate(product(masses, poses, "ABC")):
            r = data[c, m, s]
            event = clear[c, m, s]
            names.append(f"{m} g    {c}   {s}")
            axes[0].barh(i, float(r["wait_s"]), height=0.72, color=COLOR["ABC".index(s)])
            if event["grip_n"]:
                for j, d in enumerate(DIGITS):
                    axes[1].scatter(float(event[d + "_fz_n"]), i + (j - 2) * 0.105, color=FINGER[j], s=15)
            else:
                axes[1].text(0, i, "NA", va="center", fontsize=8, color="#728399")
            if r["cmc_sat_s"]:
                axes[2].barh(i, float(r["lift_steps"]) * 0.004, height=0.72, color="#e7ecf1")
                axes[2].barh(i, float(r["cmc_sat_s"]), height=0.72, color="#c45236")
            else:
                axes[2].text(0.07, i, "NA", va="center", fontsize=8)
            axes[3].text(
                0.5,
                i,
                "PASS" if r["clean"] == "True" else "fail",
                va="center",
                ha="center",
                color="#047863" if r["clean"] == "True" else "#87534a",
            )
        axes[0].set(yticks=np.arange(len(names)), yticklabels=names, ylim=(len(names) - 0.5, -0.5))
        axes[1].axvline(0, color="#b7c4d1", zorder=-1)
        axes[1].legend(
            handles=[Line2D([], [], marker="o", ls="", color=k, label=d) for d, k in zip(DIGITS, FINGER)],
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=5,
            fontsize=8,
            columnspacing=0.6,
        )
        for ax, title in zip(
            axes, ["Squeeze wait (s)", "Digit Fz at clearance (N)", "Saturated / Lift window (s)", "Clean"]
        ):
            ax.set_xlabel(title)
            for y in np.arange(2.5, len(names), 3):
                ax.axhline(y, lw=0.7, color="#c3d1da")
        axes[3].set_xticks([])
        save(fig, figs / f"cost_{family}.png")


def contact(out: Path, figs: Path) -> None:
    """Mark simultaneous gate observations, including the decision at the deadline."""
    rows10 = rows(out, "gate_samples")
    for fam in "PU":
        fig, axes = plt.subplots(3, 3, figsize=(14, 8), sharex=True, sharey="row", layout="constrained")
        fig.suptitle(f"{fam}   /   c0245   /   600 g     Contact search at 10 Hz", fontsize=16, weight="bold")
        for j, s in enumerate("ABC"):
            data = [
                r for r in rows10 if (r["family"], r["pose"], r["mass_g"], r["strategy"]) == (fam, "c0245", "600", s)
            ]
            t = [float(r["elapsed_s"]) for r in data]
            axes[0, j].set_title(f"{s}     Lift at {t[-1]:.1f} s")
            for i, d in enumerate(DIGITS):
                mask = np.array([d in r["contacts"].split("|") for r in data])
                axes[0, j].scatter(t, [i] * len(t), s=35, facecolors="white", edgecolors=FINGER[i])
                axes[0, j].scatter(np.array(t)[mask], [i] * mask.sum(), s=35, color=FINGER[i])
                axes[1, j].step(t, [float(r[d]) for r in data], where="post", color=FINGER[i], marker=".", lw=1.6)
            axes[2, j].plot(t, [float(r["grip_n"]) for r in data], "o-", color=COLOR[j], ms=4)
            axes[2, j].axhline(4.75, color="#c45138", ls="--")
            for ax in axes[:, j]:
                ax.axvline(2, color="#c45138", ls=":", lw=2, zorder=-2)
                ax.axvline(t[-1], color="#1a5963", ls="--", lw=1, zorder=-1)
                ax.grid(alpha=0.18)
            axes[2, j].set(xlabel="Time from path end (s)", xlim=(-0.08, 2.08), ylim=(0, 16))
        axes[0, 0].set(yticks=np.arange(5), yticklabels=DIGITS, ylim=(-0.45, 4.45), ylabel="Solid = contact")
        axes[1, 0].set(ylim=(0, 2.1), ylabel="Effective multiplier")
        axes[2, 0].set_ylabel("Grip (N)   /   4.75 N threshold")
        fig.legend(
            handles=[Line2D([], [], color=k, label=d) for d, k in zip(DIGITS, FINGER)],
            loc="outside lower center",
            ncol=5,
        )
        save(fig, figs / f"search_{fam}.png")


def overload(out: Path, figs: Path) -> None:
    """Superimpose only verified identical strategy curves for each frozen reference."""
    traces = rows(out, "overload")
    events = rows(out, "events")
    for mass, alignment in (("600", 0.620), ("800", 0.548)):
        fig, axes = plt.subplots(6, 2, figsize=(14, 13), sharex="col", layout="constrained")
        fig.suptitle(f"c0263   /   {mass} g     A, B and C coincide within each column", fontsize=16, weight="bold")
        for j, fam in enumerate("PU"):
            series = [
                [r for r in traces if r["family"] == fam and r["mass_g"] == mass and r["strategy"] == s] for s in "ABC"
            ]
            assert all(
                [{k: v for k, v in r.items() if k != "strategy"} for r in runs]
                == [{k: v for k, v in r.items() if k != "strategy"} for r in series[0]]
                for runs in series[1:]
            )

            def vals(key: str) -> np.ndarray:
                return np.array([float(r[key]) if r[key] else np.nan for r in series[0]])

            t = vals("lift_s")
            a = axes[:, j]
            a[0].set_title(f"{fam}     Observed {t[-1]:.3f} s    |    alignment {alignment:.3f} s")
            a[0].plot(t, vals("grip_n"), label="grip", color=COLOR[0])
            a[0].plot(t, vals("table_n"), label="table Fz", color=COLOR[1])
            for d, k in zip(DIGITS, FINGER):
                a[1].plot(t, vals(d), color=k, lw=1.2, label=d)
            a[2].plot(t, 100 * vals("pinky_share"), color=COLOR[2])
            a[3].plot(t, vals("command_deg"), color=COLOR[1], label="command")
            a[3].plot(t, vals("cmc_deg"), color=COLOR[0], label="measured")
            for limit in [0, np.degrees(0.2618), -5]:
                a[3].axhline(limit, color="#aab7bf", ls="--")
            a[4].plot(t, vals("torque_nm"), color=COLOR[0])
            for sign in [-1, 1]:
                a[4].axhline(sign * 0.5285, color="#ad3131", ls="--", lw=1.2)
            a[5].plot(t, vals("height_mm"), color=COLOR[2])
            a[5].set_xlabel("Time from Lift (s)")
            for i in (0, 1, 3):
                a[i].legend(ncol=5, loc="upper left", fontsize=8, framealpha=0.8)
            marks = {
                r["event"]: float(r["lift_s"])
                for r in events
                if r["family"] == fam
                and r["mass_g"] == mass
                and r["pose"] == "c0263"
                and r["strategy"] == "A"
                and r["lift_s"]
            }
            marks["alignment"] = alignment
            colors = dict(
                alignment="#222222",
                cmc_saturation="#d78218",
                cmc_outside="#8a629f",
                clear="#008673",
                protection="#d4333e",
            )
            for ax, ylabel in zip(
                a,
                [
                    "Forces (N)",
                    "Digit normals (N)",
                    "Pinky share (%)",
                    "CMC angle (deg)",
                    "CMC torque (N·m)",
                    "Mug rise (mm)",
                ],
            ):
                ax.set(ylabel=ylabel, xlim=(0, t[-1] * 1.012))
                for mark, k in colors.items():
                    if mark in marks:
                        ax.axvline(marks[mark], color=k, ls=":" if mark == "alignment" else "--", lw=1.2)
                ax.grid(alpha=0.17)
        fig.legend(
            handles=[Line2D([], [], color=k, label=m) for m, k in colors.items()], loc="outside lower center", ncol=5
        )
        save(fig, figs / f"overload_{mass}.png")


def render(out: Path) -> None:
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#adbcc6",
            "axes.labelcolor": "#21364b",
            "text.color": "#172f46",
        }
    )
    overview(out, figs)
    contact(out, figs)
    overload(out, figs)
