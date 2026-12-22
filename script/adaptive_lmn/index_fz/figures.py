"""Draw native samples, forecast comparisons and contact geometry using the CSV extracts."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from offline import POSES, read, HERE

if any(f.name == "Noto Sans CJK JP" for f in font_manager.fontManager.ttflist):
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
plt.rcParams.update(
    {
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#c9d4de",
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "font.size": 11,
        "axes.labelcolor": "#344a61",
        "xtick.color": "#385369",
        "ytick.color": "#385369",
        "text.color": "#17374e",
        "axes.unicode_minus": False,
    }
)
ink, red, teal, blue, gold = "#142f48", "#c4433d", "#008573", "#3473cb", "#b66a09"


def setup(title: str, sub: str, limits: list, labels: list) -> tuple:
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.7), sharex=True)
    fig.subplots_adjust(left=0.079, right=0.98, top=0.80, bottom=0.092, hspace=0.30, wspace=0.15)
    fig.text(0.04, 0.942, title, fontsize=19, fontweight="bold")
    fig.text(0.04, 0.896, sub, fontsize=11)
    for j, p in enumerate(POSES):
        axes[0, j].set_title(p + ("   /   未離桌" if j == 0 else "   /   成功持握"), pad=9)
        for k, ax in enumerate(axes[:, j]):
            ax.set_xlim(0.99, 3.01)
            ax.set_ylim(*limits[k])
            ax.set_xticks(np.arange(1, 3.1, 0.25))
            ax.grid(axis="y", color="#e2e9f0", linewidth=0.75)
            ax.axhline(0, color="#708399", lw=1)
            if j == 1:
                ax.axvline(2.316, color="#8497a5", lw=1.2, ls="--")
                if k == 0:
                    ax.text(2.34, limits[0][1] - 0.08 * np.ptp(limits[0]), "Clear  2.316 s", fontsize=9)
            if j == 0:
                ax.set_ylabel(labels[k])
            if k == 1:
                ax.set_xlabel("決策發出時間  /  Lift + s" if title.startswith("MPC") else "Lift + s")
    return fig, axes


def finish(fig: object, a: object, name: str) -> None:
    for k in range(2):
        a[k, 0].legend(
            loc="lower left",
            bbox_to_anchor=(-0.01, 1.04 if k else 1.135),
            ncol=3,
            frameon=False,
            fontsize=10,
            borderaxespad=0,
            columnspacing=1.25,
            handlelength=2.1,
        )
    fig.savefig(HERE / (name + ".png"), dpi=170, facecolor="white")
    plt.close(fig)


def main() -> None:
    fig, ax = setup(
        "食指施於杯子的垂直力   /   800 g · L",
        "兩案的摩擦都向上。c0263 的法向下壓在每個物理步都超過向上摩擦。",
        [(-4.3, 6.5), (-3.4, 9.3)],
        ["食指 Fz  (N)", "全手與桌面  (N)"],
    )
    for j, p in enumerate(POSES):
        a = read("physics", p)
        for k, items in enumerate(
            [
                [("normal_z_N", "法向分量", red), ("tangent_z_N", "切向分量", teal), ("fz", "合計", ink)],
                [("hand_fz", "全手向上力", blue), ("table_fz", "桌面支撐", gold)],
            ]
        ):
            for field, title, color in items:
                ax[k, j].plot(a["lift_s"], a[field], label=title, color=color, lw=1.35)
        ax[1, j].axhline(8, label="杯重 8 N", color=ink, ls=":")
    finish(fig, ax, "forces")
    fig, ax = setup(
        "MPC 食指 Fz 預測與下一拍實測",
        "每點按發出時間排列。橘色方點為 100 ms 後的物理讀值，誤差為預測減實測。",
        [(-3.5, 6.25), (-1.95, 1.95)],
        ["食指 Fz  (N)", "預測誤差  (N)"],
    )
    for j, p in enumerate(POSES):
        a = read("decisions", p)
        for field, title, color, marker in [
            ("measured_fz", "當拍量測", ink, "."),
            ("predicted_fz", "預測", blue, "o"),
            ("actual_100ms_fz", "下一拍實測", gold, "s"),
        ]:
            ax[0, j].plot(a["lift_s"], a[field], label=title, color=color, marker=marker, ms=4, lw=1.4)
        for field, title, color in [
            ("error_normal", "法向誤差", red),
            ("error_tangent", "切向誤差", teal),
            ("error_fz", "合計", ink),
        ]:
            ax[1, j].plot(a["lift_s"], a[field], label=title, color=color, lw=1.45, marker=".", ms=5)
    finish(fig, ax, "prediction")
    fig, ax = setup(
        "接觸位置與相對切向速度",
        "縱向位置沿杯體局部 +Y，碰撞幾何頂端約 65.8 mm。速度為食指相對杯子，按各點法向力加權。",
        [(35, 70), (-10, 17)],
        ["杯體縱向位置  (mm)", "切向速度  (mm/s)"],
    )
    for j, p in enumerate(POSES):
        a = read("points", p)
        for color, x, y, label in [
            (ink, 111, 146, "指腹 146"),
            (teal, 111, 157, "指腹 157"),
            (red, 107, 158, "MP"),
            (blue, 109, 158, "DP"),
            (teal, 111, 158, "指腹 158"),
        ]:
            sub = a[(a["hand_geom"] == x) & (a["cup_geom"] == y)]
            if len(sub):
                ax[0, j].plot(sub["lift_s"], sub["cup_mm_y"], ".", ms=2, label=label, color=color)
        ax[0, j].axhline(65.8, color=gold, lw=1, ls=":")
        b = read("physics", p)
        for field, title, color in [("speed_mm_s", "速率", blue), ("vt_z_mm_s", "世界 Z 分量", ink)]:
            ax[1, j].plot(b["lift_s"], b[field], label=title, lw=1, color=color)
        ax[1, j].axhline(5, color=gold, lw=1.3, ls=":", label="5 mm/s 參考線")
    ax[0, 1].legend(
        loc="lower left", bbox_to_anchor=(-0.01, 1.135), ncol=3, frameon=False, fontsize=10, borderaxespad=0
    )
    finish(fig, ax, "contacts")


if __name__ == "__main__":
    main()
