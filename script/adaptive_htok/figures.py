"""Synchronized scientific plots. Stop lines at the last physical frame."""

import os
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from frames import Run, folder, POSES

root = Path(os.environ["HTOK_ROOT"])
out = root / "figures"
out.mkdir(exist_ok=True)
colors = ["#4575b4", "#078061", "#e37413", "#992e84"]
for pose in POSES:
    for mass in [400, 600, 800]:
        fig, axes = plt.subplots(
            5, 1, sharex=True, figsize=(11, 8), layout="constrained", height_ratios=[1.3, 1, 1, 1, 1]
        )
        for g, c in zip("HIJK", colors):
            r = Run(folder(root, pose, mass, g))
            t = (np.arange(r.end + 1) - (r.lift or r.squeeze)) * 0.004
            ix = t[r.starts]
            with np.load(r.path / "geometry_stats.npz") as z:
                depth = z["hand"]
            label = g + "   " + ("full" if r.info["status"] == "completed" else "stopped")
            axes[0].plot(t, r.f["grip"], color=c, label=label, lw=1.2, alpha=0.88)
            axes[0].step(ix, [s["target"] for s in r.ticks], color=c, where="post", lw=0.95, ls="--")
            axes[1].plot(t, r.height, color=c, lw=1.15)
            axes[2].plot(t, r.f["normal_n"][:, 2], color=c, lw=1.1)
            axes[3].plot(t, depth, color=c, lw=1.1)
            axes[4].step(
                ix, [sum(d["lost"] for d in s.get("digits", {}).values()) for s in r.ticks], color=c, where="post"
            )
            if g == "K":
                tx = [x for x, s in zip(ix, r.ticks) if any(d["triggered"] for d in s.get("digits", {}).values())]
                axes[4].scatter(tx, [-0.4] * len(tx), s=10, color=c, marker="|")
        axes[0].set_title(
            f"{pose}    /    {mass} g       ·       Solid measured force, dashed demand", loc="left", weight="bold"
        )
        axes[0].legend(ncol=4, loc="upper left", fontsize=8)
        axes[0].set_ylim(top=axes[0].get_ylim()[1] * 1.24)
        for ax, lab in zip(axes, ["Grip (N)", "Rise (mm)", "Middle (N)", "Depth (mm)", "Lost digits"]):
            ax.set_ylabel(lab)
            ax.grid(alpha=0.2)
            ax.axvline(0, color="#36475b", lw=0.9)
            ax.spines[["top", "right"]].set_visible(False)
        anchor = "Lift" if r.lift is not None else "Squeeze (no Lift)"
        axes[-1].set_xlabel(f"Seconds from {anchor}    ·    purple marks show K reference changes")
        axes[-1].set_xlim(left=-0.5)
        fig.savefig(out / f"{pose}_{mass}.png", dpi=145)
        plt.close(fig)
