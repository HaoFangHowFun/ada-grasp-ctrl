from metrics import out, read, select, a, W, digits
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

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
colors = ["#385d98", "#008574"]
masscolor = ["#6e58b0", "#067b9f", "#db8420", "#b33656"]
m = [100, 400, 600, 800]
names = ["A  原版 Adaptive", "B  固定手指命令"]


def finish(fig, key, title, sub, top=0.79, bottom=0.14, legend=True):
    fig.subplots_adjust(left=0.09, right=0.965, bottom=bottom, top=top, wspace=0.33, hspace=0.32)
    fig.text(0.055, 0.955, title, ha="left", va="top", fontsize=17, weight="bold")
    fig.text(0.055, 0.886 if top < 0.82 else 0.906, sub, ha="left", va="top", fontsize=10, color=grey)
    if legend:
        fig.legend(
            handles=[Line2D([0], [0], color=c, lw=3, label=s) for c, s in zip(colors, names)],
            frameon=False,
            ncol=2,
            loc="lower center",
            fontsize=10,
        )
    for ax in fig.axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e4ebf1", lw=0.8)
    fig.savefig(out / (key + ".png"), dpi=164, facecolor="white")
    fig.savefig(out / ("small_" + key + ".png"), dpi=52)
    plt.close(fig)


def bars(ax, vs, labels, ylabel, fmt=".1f", ylim=None):
    xx = np.arange(len(labels))
    for j, v in enumerate(vs):
        b = ax.bar(xx + (j - 0.5) * 0.37, v, 0.35, color=colors[j])
        ax.bar_label(b, labels=[format(z, fmt) for z in v], fontsize=9, padding=3)
    ax.set_xticks(xx, labels)
    ax.set_ylim(0, ylim or np.max(vs) * 1.19)
    ax.set_ylabel(ylabel)


fig, ax = plt.subplots(figsize=(10, 5.2))
s = read("success_table")
v = [[100 * int(r["strict"]) / int(r["n"]) for r in s if r["group"] == g and r["confirmed"] == "all"] for g in "AB"]
bars(ax, v, ["整體", "100 g", "400 g", "600 g", "800 g"], "Strict success  (%)", "g", 107)
finish(
    fig,
    "success",
    "固定命令後，整體成功率從 83.5% 升至 87.5%",
    "每個重量 50 組，保留 15 組未確認離桌條件。800 g 多成功 6 組，600 g 的成功總數相同。",
    bottom=0.18,
)
end = select(W, stage="hold_end", common=1)


def xy(k, mass="all"):
    d = [select(end, group=g, mass=mass) for g in "AB"]
    assert [r["pair"] for r in d[0]] == [r["pair"] for r in d[1]]
    return [a(z, k) for z in d]


for key, label, title in [
    ("angle", "旋轉角度 (°)", "145 / 162 組的 Hold 末旋轉變小"),
    ("actual", "實測握力 (N)", "157 / 162 組的 Hold 末握力降低"),
]:
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 6.1))
    for ax, limit in zip(axs, [np.max(xy(key)) * 1.04, 4 if key == "angle" else 30]):
        ax.plot([0, limit], [0, limit], "--", c="#7e8e9a", lw=1.2)
        for mass, c in zip(m, masscolor):
            ax.scatter(*xy(key, mass), s=23, color=c, alpha=0.74, edgecolor="white", lw=0.35, label=str(mass) + " g")
        ax.set(xlim=(0, limit), ylim=(0, limit), aspect="equal", xlabel="A  " + label, ylabel="B  " + label)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    finish(
        fig,
        key,
        title,
        "每點為一組共同成功配對，取 Hold 最後 0.5 s 平均。虛線為 y = x，線下表示 B 較小。"
        "左圖含全部樣本，右圖放大原點附近。",
        top=0.80,
        bottom=0.165,
        legend=False,
    )
fig, axs = plt.subplots(1, 3, figsize=(14.5, 5.5))
for ax, key, title in zip(axs, ["actual", "angle", "displacement"], ["實測握力 (N)", "旋轉 (°)", "位移 (mm)"]):
    bars(ax, [[np.mean(xy(key, ms)[j]) for ms in m] for j in [0, 1]], [str(ms) + " g" for ms in m], title)
finish(
    fig,
    "weights",
    "四個重量的 Hold 末握力、旋轉和位移均下降",
    "按重量分層的共同成功配對平均，依序為 48、42、38、34 組。姿態與位移以第 25 幀確認離桌時為基準。",
    bottom=0.18,
)
fig, axs = plt.subplots(1, 2, figsize=(12, 5.5))
sl = [r for r in read("slip_table") if r["subset"] == "paired"]
bars(
    axs[0],
    [[float(r["rate"]) for r in sl if r["group"] == g] for g in "AB"],
    ["整體"] + [str(x) + " g" for x in m],
    "觸發次數 / 秒",
)
bars(
    axs[1],
    [[float(r[d]) for d in digits[:5]] for r in sl if r["mass"] == "all"],
    ["拇指", "食指", "中指", "無名指", "小指"],
    "觸發次數 / 秒",
    ".2f",
)
finish(
    fig,
    "slips",
    "整體滑移觸發率降低 22.3%，800 g 與小指的頻率上升",
    "共同成功 162 組，每組別共 1,035.164 秒。逐接觸點計次，除以確認離桌後總時間。同時觸發可超過一次。",
    bottom=0.18,
)
fig, axs = plt.subplots(1, 2, figsize=(12, 6.3))
ab = read("ablation")
for j, p in enumerate(["lift", "hold"]):
    ax = axs[j]
    labels = [
        "握力不足",
        "切向殘差",
        "合力與力矩",
        "Lift 進入姿態" if not j else "空閒指命令",
        "法向力映射",
        "手臂追蹤",
        "平滑",
        "增量懲罰",
    ]
    cols = ["grip", "tangential", "wrench", "posture" if not j else "hand", "equal", "arm", "smooth", "increment"]
    vals = [
        float(next(r["reduction_deg"] for r in ab if r["term"] == k and r["category"] == "all" and r["phase"] == p))
        for k in cols
    ]
    b = ax.barh(np.arange(8), vals, color=[colors[1] if x >= 0 else "#cb6042" for x in vals])
    ax.axvline(0, lw=0.8, c=grey)
    ax.set_yticks(range(8), labels, fontsize=10)
    ax.set_xlim(-0.82, 1.21)
    ax.invert_yaxis()
    ax.bar_label(b, fmt="%+.3f", padding=3, fontsize=9)
    ax.set_title(["Lift   n = 144", "Hold   n = 141"][j], loc="left")
    ax.set_xlabel("原始增量範數 − 移除單項後的增量範數 (°)")
finish(
    fig,
    "cost",
    "穩定時，移除握力不足成本最能減小手指命令",
    "B 組離線單步重解。綠色代表移除後命令變小，橙色代表變大。固定初始解、接觸與限制條件，未回送至模擬。",
    top=0.74,
    bottom=0.12,
    legend=False,
)
for pair, key, title in [
    ("detergent_c0202_400", "detergent", "Detergent 400 g  ·  c0202   ｜   旋轉減少，補償觸發也減少"),
    ("mug_c0249_600", "mug", "Mug 600 g  ·  c0249   ｜   無新增滑移事件，A 仍持續旋轉"),
    ("box_c0237_600", "box", "Box 600 g  ·  c0237   ｜   固定後仍有往返振動和滑移觸發"),
    ("book_c0255_600", "book", "Book 600 g  ·  c0255   ｜   固定命令後在 Lift 掉落"),
    ("detergent_c0275_600", "save", "Detergent 600 g  ·  c0275   ｜   A 在 Hold 掉落，B 完成"),
]:
    fig, axs = plt.subplots(6, 1, figsize=(11.5, 10), sharex=True)
    for g, c in zip("AB", colors):
        u = dict(np.load(out / (pair + "_" + g + ".npz")))
        t = u["t"]
        cut = t[int(u["k"])]
        first = t[int(u["first"])]
        for i, (ax, k, lb) in enumerate(
            zip(
                axs,
                ["actual", "target", "slip", "angles", "speed", "proposal"],
                ["實測握力 (N)", "Target (N)", "S (N)", "旋轉 (°)", "角速率 (°/s)", "命令增量 (°)"],
            )
        ):
            mask = (t >= 0 if i < 3 else t >= cut) & np.isfinite(u[k])
            ax.plot(t[mask], u[k][mask], color=c, lw=1.2 if i != 4 else 0.75, marker="." if i == 5 else None, ms=4)
            ax.set_ylabel(lb, fontsize=10)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            if g == "A":
                ax.axvspan(5, 7, color="#f0f5fa")
                ax.axvline(cut, c=ink, lw=1)
                ax.axvline(first, c=grey, ls=":", lw=1.4)
                ax.set_xlim(0, 7)
            if i == 2:
                ev = t[u["slips"].astype(int)]
                ax.plot(
                    ev, np.full(len(ev), 0.95 if g == "A" else 0.83), "|", c=c, transform=ax.get_xaxis_transform(), ms=5
                )
                ax.margins(y=0.27)
    axs[-1].set_xlabel("自 Lift 起算 (s)  ·  淺藍底為 Hold")
    finish(
        fig,
        key,
        title,
        f"離桌首幀 {first:.3f} s（點線），確認切換 {cut:.3f} s（實線）。"
        "S 圖短線標記滑移。B 的 Target 與 22 軸命令增量僅供診斷。",
        top=0.86,
        bottom=0.10,
    )
