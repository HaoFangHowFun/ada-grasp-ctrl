"""Figures based on the verified shared-switch experiment."""

from pathlib import Path
import csv
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

out = Path(__file__).resolve().parents[3] / "output/rotation_ablation_01/analysis"
plt.rcParams.update(
    {
        "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bbccda",
        "xtick.color": "#344e68",
        "ytick.color": "#344e68",
        "text.color": "#183650",
        "axes.labelcolor": "#183650",
        "pdf.fonttype": 42,
    }
)
ink = "#183650"
grey = "#536f85"
colors = ["#244a74", "#008675", "#bd6b13"]
red = "#c52f50"
dig = ["#165bb1", "#d47d1b", "#008061", "#7945b4", "#cc2647"]
names = ["A   原版 Adaptive", "B   固定手指命令", "C   固定補償 S"]


def read(key):
    with (out / (key + ".csv")).open() as f:
        return list(csv.DictReader(f))


o = read("outcomes")
w = read("windows")
cases = sorted({v["pair"] for v in o if v["common"] == "1"})


def mat(key, stage="hold_end"):
    pairs = {(v["pair"], v["group"]): float(v[key]) for v in w if v["common"] == "1" and v["stage"] == stage}
    return np.array([[pairs[k, g] for g in "ABC"] for k in cases])


def save(fig, key):
    fig.savefig(out / (key + ".png"), dpi=165)
    fig.savefig(out / (key + ".pdf"))
    fig.savefig(out / ("small_" + key + ".png"), dpi=65)
    plt.close(fig)


def titles(fig, title, sub):
    fig.text(0.05, 0.93, title, fontsize=20, weight="bold")
    fig.text(0.05, 0.865, sub, fontsize=12, color=grey)


def legend(fig):
    fig.legend(
        [Line2D([], [], c=c, marker="o", ls="", ms=9) for c in colors],
        names,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.05),
        frameon=False,
    )


def success():
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.3))
    fig.subplots_adjust(left=0.066, right=0.981, bottom=0.22, top=0.74, wspace=0.14)
    titles(
        fig,
        "三組成功率   /   全部條件與確認離桌條件",
        "兩個未離桌條件只執行 A，三種策略皆計入同一個切換前失敗結果。條上數字為成功數。",
    )
    for j, ax in enumerate(axes):
        v = [r for r in o if not j or r["confirmed"] == "1"]
        n = len(v) // 3
        ax.set_title(("全部條件" if not j else "已確認離桌") + f"    n = {n}", loc="left", weight="bold", pad=12)
        ax.grid(axis="y", color="#dce4ec", lw=0.7)
        ax.set_axisbelow(True)
        for k, g in enumerate("ABC"):
            nums = np.array([sum(int(vv[key]) for vv in v if vv["group"] == g) for key in ["lift", "hold", "strict"]])
            x = np.arange(3) + 0.245 * (k - 1)
            ax.bar(x, 100 * nums / n, color=colors[k], width=0.215)
            for ix, num in zip(x, nums):
                ax.text(ix, 100 * num / n + 2, str(num), ha="center", weight="bold", color=colors[k])
                ax.text(ix, 100 * num / n - 7, f"{100 * num / n:.1f}%", ha="center", color="white", fontsize=9.5)
        ax.set_xticks(range(3), ["Lift", "Hold", "Strict"])
        ax.set_ylim(0, 111)
        ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    legend(fig)
    save(fig, "success")


def scatter():
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 8.4))
    fig.subplots_adjust(left=0.076, right=0.967, bottom=0.19, top=0.78, wspace=0.19)
    titles(
        fig,
        "Hold 末掌內轉角   /   兩種介入與 A 的配對比較",
        "三組共同成功 20 對。各自取最後 0.5 s 對共同切換姿態的平均轉角。虛線下方表示介入後轉角較小。",
    )
    arr = mat("angle")
    objs = ["Mug", "Can", "Box", "Bowl", "Detergent"]
    for j, ax in enumerate(axes, 1):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_aspect("equal")
        lo = 0.04
        hi = 42.0
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.fill_between([lo, hi], [lo, hi], [lo, lo], color="#edf6f5", zorder=-1)
        ax.plot([lo, hi], [lo, hi], "--", color=grey, lw=1.3)
        ax.text(0.1, 0.15, "y = x", rotation=45, ha="center", color=grey)
        for axis in [ax.xaxis, ax.yaxis]:
            seq = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 40]
            axis.set_ticks(seq, seq)
        ax.grid(color="#dfe7ed", lw=0.65)
        for name, x, y in zip(cases, arr[:, 0], arr[:, j]):
            obj, _, g = name.split("_")
            idx = objs.index(obj.title())
            col = dig[idx]
            ax.scatter(x, y, s=40 + int(g) * 0.09, c=col, edgecolors="white", lw=0.8, zorder=4)
            if name in ["detergent_c0202_400", "box_c0237_600", "mug_c0237_600", "can_c0251_600"]:
                pos = {"mug": (9, -14), "box": (-4, 11), "can": (-6, -20), "detergent": (-6, 9)}[obj]
                ax.annotate(
                    obj.title() + " " + g + " g",
                    (x, y),
                    xytext=pos,
                    textcoords="offset points",
                    ha="right" if obj in ["can", "detergent"] else "left",
                    fontsize=9.4,
                    weight="bold",
                    color=col,
                )
        ax.set_xlabel("A   (°)")
        ax.set_ylabel("ABC"[j] + "   (°)")
        ax.set_title(
            names[j] + f"     {sum(arr[:, j] < arr[:, 0] - 1e-8)}/20 對下降",
            fontsize=13,
            weight="bold",
            loc="left",
            pad=13,
        )
    assert arr.min() > lo and arr.max() < hi, (arr.min(), arr.max())
    fig.legend(
        [Line2D([], [], marker="o", ls="", color=c, ms=9) for c in dig],
        objs,
        ncol=5,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.066),
        frameon=False,
    )
    fig.text(0.5, 0.033, "兩軸使用相同對數刻度，點的大小隨重量增加。C 有 4 對與 A 完全相同。", ha="center", color=grey)
    save(fig, "scatter")


def compare():
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 9.6), sharey=True)
    fig.subplots_adjust(left=0.158, right=0.97, bottom=0.17, top=0.786, wspace=0.135)
    titles(
        fig,
        "Hold 末段   /   每個共同成功條件的三組結果",
        "每列為同一抓姿與重量，位置依各自物理量標示。旋轉與位移採對數刻度，握力採線性刻度。",
    )
    y = np.arange(len(cases))
    for j, (ax, k, title) in enumerate(
        zip(axes, ["angle", "displacement", "actual"], ["掌內轉角  (°)", "掌內位移  (mm)", "實測握力  (N)"])
    ):
        v = mat(k)
        for u in [1.5, 6.5, 11.5, 14.5]:
            ax.axhline(u, c="#cedbe6", lw=0.8)
        if j < 2:
            ax.set_xscale("log")
            seq = [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 25]
            ax.set_xticks(seq, seq)
            ax.set_xlim(min(0.04, v.min() * 0.8), max(15, v.max() * 1.45))
        ax.set_title(title, loc="left", weight="bold", pad=12)
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=0.6, color="#dce6ed")
        ax.hlines(y, v.min(1), v.max(1), lw=1.5, color="#9cb0c2")
        for ix in range(3):
            ax.scatter(v[:, ix], y + (ix - 1) * 0.14, c=colors[ix], s=32, edgecolors="white", lw=0.5, zorder=4)
        ax.set_yticks(y, [v.split("_")[0].title() + " " + v.split("_")[-1] + " g" for v in cases])
        ax.tick_params(length=0, labelsize=10, pad=7)
        ax.set_ylim(len(y) - 0.4, -0.6)
    legend(fig)
    save(fig, "comparison")


def times(name, title, note):
    fig, axes = plt.subplots(8, 3, figsize=(17, 15.9), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.073, right=0.982, top=0.859, bottom=0.08, wspace=0.055, hspace=0.27)
    fig.text(0.053, 0.958, title, fontsize=21, weight="bold")
    fig.text(0.053, 0.928, note, fontsize=13)
    fig.text(
        0.053,
        0.901,
        "綠虛線為離桌首幀，黑實線為第 25 幀確認切換。紅色短線標示滑移偵測，灰底為 Hold。"
        "切換前的轉角與位移也以切換姿態為零點。",
        color=grey,
        fontsize=11.5,
    )
    for j, g in enumerate("ABC"):
        z = dict(np.load(out / (name + "_" + g + ".npz")))
        t = z["t"]
        i = int(z["i"])
        sl = slice(i + 1, None)
        a, b, c, d, e, f, h, torque_ax = axes[:, j]
        a.set_title(names[j], fontsize=14, loc="left", pad=10, weight="bold", color=colors[j])

        def line(ax, y, col, label=None, ls="-", width=1.45):
            ax.plot(t[sl], y[sl], ls=ls, color=col, lw=width, label=label)

        line(a, z["angles"], colors[j], width=1.85)
        line(b, z["speed"], colors[j], width=0.95)
        line(c, z["dist"], ink, "位移量")
        line(c, z["down"], red, "向下為正")
        line(d, z["target"], "#008477", "診斷 T" if j == 1 else "目標 T", width=2.3)
        line(d, z["pred"], "#d58009", "診斷 P" if j == 1 else "預測 P", "--", 1.6)
        line(d, z["actual"], ink, "實測", width=1.4)
        line(e, z["slip"], "#8652ad", "S")
        line(e, z["base"], "#16749a", "負載項")
        for k, col in enumerate(dig):
            line(f, z["fn"][:, k], col, ["拇指", "食指", "中指", "無名指", "小指"][k], width=1.22)
            line(h, z["ft"][:, k], col, width=1.15)
        line(torque_ax, z["net"], ink, "淨力矩", width=0.9)
        line(torque_ax, z["predtau"], red, "診斷預測" if j == 1 else "MPC 預測", width=1.45)
        for ax, label in zip(
            axes[:, j],
            [
                "轉角  (°)",
                "角速率\n(°/s)",
                "掌內位移\n(mm)",
                "握力  (N)",
                "目標分量\n(N)",
                "法向力\n(N)",
                "切向力\n(N)",
                "質心力矩\n(mN·m)",
            ],
        ):
            if not j:
                ax.set_ylabel(label, fontsize=10.4)
            ax.set_xlim(0, 7.02)
            ax.grid(axis="y", color="#d9e4ec", lw=0.6)
            ax.axvspan(5, 7, facecolor="#eff3f7", zorder=-3)
            ax.axvline(t[int(z["first"])], color="#008774", ls="--", lw=1.4)
            ax.axvline(t[int(z["k"])], color=ink, lw=1.2)
            ax.tick_params(labelsize=9.4, length=3)
            ax.plot(
                t[z["slips"].astype(int)],
                np.full(len(z["slips"]), 0.96),
                ls="",
                marker="|",
                ms=6,
                color=red,
                transform=ax.get_xaxis_transform(),
            )
        for ax in [c, d, e, f, torque_ax]:
            ax.legend(
                loc="upper right",
                bbox_to_anchor=(1, 0.93),
                ncol=5,
                fontsize=8.8,
                framealpha=0.84,
                edgecolor="none",
                columnspacing=1,
                handlelength=1.35,
                borderpad=0.12,
            )
        torque_ax.set_xlabel("相對 Lift 起點時間  (s)")
    for k, ax in enumerate(axes[:, 0]):
        lo, hi = ax.get_ylim()
        if k in [1, 7]:
            ax.set_yscale("asinh", linear_width=0.015 if k == 7 else 1)
            seq = [0, 0.02, 0.2, 2, 20, 200] if k == 7 else [0, 1, 5, 20, 100, 500]
            seq = [v for v in seq if v <= hi]
            ax.set_yticks(seq, seq)
            ax.set_ylim(0, hi * (4 if k == 7 else 1.55))
        else:
            ax.set_ylim(lo if k == 2 else -0.021 * hi, hi * (1.35 if k in [2, 3, 4, 5] else 1.11))
    fig.text(
        0.053,
        0.025,
        f"離桌 {t[int(z['first'])]:.3f} s    /    切換 {t[int(z['k'])]:.3f} s    /    "
        "B 切換後的目標、S、預測握力與預測力矩僅供診斷。角速率和力矩採非線性刻度。各指兩列共用色標。",
        color=grey,
    )
    save(fig, name.split("_")[0])


success()
scatter()
compare()
times(
    "detergent_c0202_400",
    "Detergent 400 g   /   c0202",
    "固定命令後，中指與無名指承載接近切換值。固定 S 後，中指仍持續加力，無名指失去有效接觸。",
)
times(
    "mug_c0237_600", "Mug 600 g   /   c0237", "切換時 S 已達 14 N。C 省去 Hold 的額外補償，仍出現與 A 相近的掌內轉角。"
)
times("can_c0251_600", "Can 600 g   /   c0251", "A 在切換後未再增加 S。C 與 A 產生相同的物理軌跡。")
times(
    "box_c0237_600",
    "Box 600 g   /   c0237",
    "B 的 Hold 末轉角大於 A，且相對掌下移 8.43 mm。B 和 C 皆有明顯的往返振動。",
)
