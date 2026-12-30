"""Generate the offline sweep audit, tables, plots and interpretation."""

from collections import Counter, defaultdict
import csv
from itertools import groupby, product
import json
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np

if __package__:
    from .mug_fixed_metrics import force_metrics, lift_time, outcome
    from .mug_fixed_sweep import COARSE, MASSES, PRIMARY, RESERVE, ROOT, V5, folder, read, sha, validate
else:
    from mug_fixed_metrics import force_metrics, lift_time, outcome
    from mug_fixed_sweep import COARSE, MASSES, PRIMARY, RESERVE, ROOT, V5, folder, read, sha, validate

V4 = ROOT / "output/me231a_v4/20261213_145526"
DIGITS = ("thumb", "index", "middle", "ring", "pinky", "palm")
COLORS = {400: "#087e75", 600: "#2452aa", 800: "#b74b21"}


def write_table(path: Path, rows: list[dict]) -> None:
    """Use empty CSV fields for unavailable measurements."""
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows: list[dict]) -> list[dict]:
    """Use each distinct pose once and only issue complete-cohort decisions."""
    by_key = defaultdict(dict)
    failures = sorted({x["outcome"] for x in rows if not x["clean"]})
    for row in rows:
        group = by_key[row["mass_g"], row["target_n"]]
        if row["pose"] in group:
            raise ValueError(f"Duplicate trial {row['raw']}")
        group[row["pose"]] = row
    summary = []
    for (m, n), group in sorted(by_key.items()):
        for cohort, limit in ((PRIMARY, 4), (PRIMARY + RESERVE, 7)):
            if limit == 7 and not set(group).intersection(RESERVE):
                continue
            selected = [group[pose] for pose in cohort if pose in group]
            good = [x for x in selected if x["clean"]]
            counts = Counter(x["outcome"] for x in selected)
            r = dict(
                mass_g=m,
                target_n=int(n),
                poses=len(cohort),
                success=len(good),
                denominator=len(selected),
                percent=100 * len(good) / len(selected) if selected else None,
                passed=len(selected) == len(cohort) and len(good) >= limit,
                successful_poses="|".join(x["pose"] for x in good),
                missing="|".join(p for p in cohort if p not in group),
            )
            for kind in failures:
                r["fail_" + kind] = counts[kind]
            for prefix, subset in (("all", selected), ("clean", good)):
                for metric in ("squeeze_end_n", "lift_peak_n", "lift_p95_n", "hold_mean_n"):
                    values = [x[metric] for x in subset if x[metric] is not None]
                    name = prefix + "_" + metric
                    r[name + "_count"] = len(values)
                    for stat, fn in (("min", min), ("median", np.median), ("max", max)):
                        r[name + "_" + stat] = fn(values) if values else None
            summary.append(r)
    return summary


def spans(forces: list[int]) -> list[tuple[int, int]]:
    """Separate intervals at every untested or failing integer."""
    result = []
    for _, group in groupby(enumerate(sorted(forces)), key=lambda pair: pair[1] - pair[0]):
        points = [n for _, n in group]
        result.append((points[0], points[-1]))
    return result


def audited_trial(dest: Path, plan_hash: str) -> tuple[dict, dict]:
    """Verify identity, actuator settings, physical inputs and sampling against raw records."""
    m, n, pose = dest.name.split("_")
    validate(dest, plan_hash, (int(m), int(n), pose))
    result = read(dest / "execution_report.json")
    rep = read(dest / "replay.json")
    case = read(dest / "case.json")
    ep = read(dest / "mpc_episode.json")
    row = outcome(dest)
    row.update(force_metrics(dest))
    assert row["policy_n"] == row["target_n"] == int(n)
    assert result["reference_hz"] == 50 and result["timestep_s"] == 0.004 and result["end_stage"] == "hold"
    assert result["gravity_environment"]["global_gravity_enabled"] is False
    assert result["gravity_environment"]["mode"] == "object_only"
    meta = result["experiment"]
    np.testing.assert_allclose(meta["inertia"], np.array(case["unit_inertia"]) * int(m) / 1000)
    assert meta["mass_kg"] == int(m) / 1000 and rep["method"] == "coorgrasp"
    assert case["settings"] == ep["settings"]
    steps = [s["diagnostics"] for s in ep["steps"] if "final_sum_force" in s["diagnostics"]]
    np.testing.assert_allclose(np.diff([s["time_s"] for s in steps]), 0.1)
    with np.load(dest / "replay.npz") as f:
        assert len(f["time_s"]) == rep["frames"]
        assert np.all(f["object_force_n"] == [0, 0, -int(m) / 100])
        assert set(f["phase"]) <= {"pregrasp", "grasp", "squeeze", "lift", "hold"}
        if row["clean"]:
            assert row["lift_steps"] == 1250 and row["hold_steps"] == 500
        if int(n) == 15 and pose in PRIMARY:
            from report_me231a_v5 import evaluate

            assert row["clean"] == evaluate(dest)["clean"]
        old = V5 / ("regression" if int(m) == 400 else "primary") / ("mug_" + pose) / ("coorgrasp_" + m)
        if int(n) == 15 and (old / "replay.npz").is_file():
            with np.load(old / "replay.npz") as ref:
                for k in ("phase", "command", "qpos", "grip", "time_s"):
                    np.testing.assert_array_equal(f[k], ref[k])
    info = dict(
        command=shlex.join([sys.executable, *case["argv"]]),
        reset=case["reset"],
        plan=plan_hash,
        mass_kg=case["actual_kg"],
        inertia=meta["inertia"],
        settings=case["settings"],
        policy_n=row["policy_n"],
        mpc_steps=len(steps),
        raw=row["raw"],
        replay_sha256=sha(dest / "replay.npz"),
    )
    return row, info


def adaptive(out: Path) -> list[dict]:
    """Pair archived A0 cases by exact initial state and recover both saturation events."""
    rows = []
    for m, target in ((600, 32.22), (800, 23.03)):
        path = V4 / f"A0_{m}"
        row = dict(mass_g=m, pose="c0263", raw=str(path), **force_metrics(path))
        assert round(row["align_grip_n"], 2) == target
        np.testing.assert_allclose(row["cmc_sat_s"], row["align_s"])
        with np.load(path / "replay.npz") as ref, np.load(folder(out, (m, 15, "c0263")) / "replay.npz") as f:
            for k in ("qpos", "qvel", "command", "time_s"):
                np.testing.assert_array_equal(f[k][0], ref[k][0])
        rows.append(row)
    return rows


def plots(out: Path, rows: list[dict], summary: list[dict]) -> None:
    """Show observations only, connecting adjacent integer points within each cohort."""
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#b4bfcb",
            "text.color": "#152a43",
            "axes.labelcolor": "#152a43",
            "xtick.color": "#465569",
            "ytick.color": "#465569",
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6))
    fig.subplots_adjust(top=0.82, bottom=0.13, left=0.07, right=0.98, hspace=0.36, wspace=0.22)
    fig.text(0.07, 0.94, "Upright mug   /   Lift and Hold success", size=21, weight="bold")
    fig.text(
        0.07, 0.893, "Each point counts distinct poses. Shading marks 70–80%. Lines join consecutive 1 N tests only."
    )
    for col, m in enumerate(MASSES):
        for row, size in enumerate((5, 9)):
            ax = axes[row, col]
            data = {x["target_n"]: x for x in summary if x["mass_g"] == m and x["poses"] == size}
            ax.axhspan(70, 80, color="#e2efcb", zorder=0)
            ax.axhline(100 * (4 / 5 if size == 5 else 7 / 9), color="#5c742c", ls="--", lw=1)
            ax.grid(axis="y", color="#e6ebf0", lw=0.7)
            for lo, hi in spans(list(data)):
                xs = list(range(lo, hi + 1))
                ax.plot(xs, [data[n]["percent"] for n in xs], "o-", ms=5.5, color=COLORS[m], lw=1.6)
            passes = [n for n, r in data.items() if r["passed"]]
            if passes:
                n = min(passes)
                ax.scatter(n, data[n]["percent"], s=124, facecolors="none", edgecolors="#142e4a", lw=1.5, zorder=4)
            ax.set_title(f"{m} g   ·   n = {size}", loc="left", weight="bold", color=COLORS[m])
            ax.set_title(f"First pass   {min(passes)} N" if passes else "No pass", loc="right", size=10)
            ax.set_ylim(-5, 105)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            ax.set_xlim(min(data) - 1, max(data) + 1)
            ax.xaxis.set_major_locator(
                MultipleLocator(5 if max(data) - min(data) > 12 else 2 if max(data) - min(data) > 7 else 1)
            )
            ax.xaxis.set_minor_locator(MultipleLocator(1))
            if not col:
                ax.set_ylabel(("Primary" if size == 5 else "Expanded") + "  ·  success (%)")
            if row:
                ax.set_xlabel("Whole-hand target (N)")
    fig.savefig(out / "success_vs_target.png", dpi=170)
    plt.close(fig)

    fixed = [x for x in rows if x["pose"] == "c0263" and x["mass_g"] == 600]
    fig, (ax, early) = plt.subplots(1, 2, figsize=(14, 6.8), gridspec_kw={"width_ratios": [1.6, 1]})
    fig.subplots_adjust(top=0.80, bottom=0.22, left=0.07, right=0.97, wspace=0.17)
    fig.text(0.07, 0.93, "600 g   /   c0263     Measured whole-hand normal force", size=19, weight="bold")
    fig.text(
        0.07,
        0.875,
        "CoorGrasp targets are shown below. The Adaptive A0 trace stops at the original joint protection limit.",
    )
    handles = []
    for part in (ax, early):
        part.grid(axis="y", lw=0.7, color="#e6ebf0")
        part.axhline(32.22, lw=1, color="#a63443", ls=":")
        part.axvline(0.62, lw=1, color="#a63443", ls=":")
        part.set_xlabel("Time from Lift onset (s)")
    for i, r in enumerate(fixed):
        color = plt.cm.viridis(0.08 + 0.79 * i / max(1, len(fixed) - 1)) if r["clean"] else "#c3651f"
        style = "-" if r["clean"] else "--"
        with np.load(Path(r["raw"]) / "replay.npz") as f:
            lift, t = lift_time(f)
            for part in (ax, early):
                part.plot(t, f["grip"][lift], color=color, ls=style, lw=1.2, alpha=0.92)
        handles.append(
            Line2D([], [], color=color, lw=2, ls=style, label=f"{r['target_n']:g} N" + ("" if r["clean"] else " fail"))
        )
    with np.load(V4 / "A0_600/replay.npz") as f:
        lift, t = lift_time(f)
        early.plot(t, f["grip"][lift], color="#a63443", lw=1.6)
    for part in (ax, early):
        part.scatter(0.62, 32.22, c="#a63443", s=40, zorder=5)
    early.annotate(
        "32.22 N",
        (0.62, 32.22),
        (0.69, 40),
        color="#a63443",
        weight="bold",
        arrowprops={"arrowstyle": "-", "color": "#a63443"},
    )
    ax.set(xlim=(0, 5), ylim=(-1, 40), ylabel="Grip (N)")
    early.set(xlim=(0, 0.9), ylim=(-1, 61))
    ax.set_title("Full Lift   ·   solid = success, dashed = failure", loc="left", fontsize=11)
    early.set_title("First 0.9 s   ·   Adaptive in red", loc="left", fontsize=11)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=8, frameon=False, fontsize=9)
    fig.savefig(out / "c0263_force.png", dpi=170)
    plt.close(fig)


def fmt(value: float | None, digits: int = 2) -> str:
    """Format only observed values."""
    return "NA" if value is None else f"{value:.{digits}f}"


def ranges(values: list[int], mark: bool = False) -> str:
    """Describe measured intervals without interpolating."""
    return "、".join(f"{a}–{b}" if a != b else str(a) + ("（單點）" if mark else "") for a, b in spans(values)) or "無"


def report(out: Path, rows: list[dict], summary: list[dict], refs: list[dict]) -> None:
    """Write a reader-facing comparison in the task language."""
    lines = [
        "# 直立馬克杯的固定抓力與抬升成功率",
        "",
        "## 最低已測達標設定",
        "",
        "設定為整手 Grasp / Squeeze 法向力目標。"
        "表中實測值取該設定下各成功抓姿的中位數，括號內為最小至最大值，單位均為 N。"
        "未達標時列出成功數最高的所有設定，實測欄取其中最低設定。",
        "",
        "|重量|抓姿數|最低達標或最佳結果|下一個較低已測點|實測 Lift 峰值|實測 Hold 均值|",
        "|---|---:|---|---|---|---|",
    ]
    coverage = []

    def distribution(r: dict, k: str) -> str:
        name = "clean_" + k + "_n_"
        return f"{fmt(r[name + 'median'])} ({fmt(r[name + 'min'])}–{fmt(r[name + 'max'])})" if r["success"] else "NA"

    for m in MASSES:
        for size in (5, 9):
            group = [r for r in summary if r["mass_g"] == m and r["poses"] == size]
            passed = [r for r in group if r["passed"]]
            best = max(r["success"] for r in group)
            top = [r for r in group if r["success"] == best]
            pick = (passed or top)[0]
            n = pick["target_n"]
            lower = [r for r in group if r["target_n"] < n]
            prev = f"{lower[-1]['target_n']} N，{lower[-1]['success']}/{size}" if lower else "NA"
            label = (
                ("≤ " if n == 5 else "") + f"{n} N，{pick['success']}/{size}"
                if passed
                else f"已測範圍未達標，最佳 {ranges([r['target_n'] for r in top])} N，{best}/{size}"
            )
            lines.append(
                f"|{m} g|{size}|{label}|{prev}|{distribution(pick, 'lift_peak')}|{distribution(pick, 'hold_mean')}|"
            )
            coverage.append(
                f"|{m} g|{size}|{ranges([r['target_n'] for r in group])}|"
                f"{ranges([r['target_n'] for r in passed], True)}|"
            )
    paired = [r for r in rows if r["pose"] == "c0263" and r["mass_g"] in (600, 800)]
    good = [r for r in paired if r["mass_g"] == 600 and r["clean"] and r["lift_peak_n"] < 32.22]
    chosen = min(good, key=lambda x: x["lift_peak_n"])
    high = next(x for x in paired if x["mass_g"] == 600 and x["target_n"] == 35)
    lines.extend(
        [
            "",
            "## 600 g 的 c0263 能否少用力？",
            "",
            f"可以。固定目標 {chosen['target_n']:g} N 時，完整 5 s Lift 的峰值為 **{chosen['lift_peak_n']:.2f} N**，"
            f"P95 為 {chosen['lift_p95_n']:.2f} N，Hold 平均 {chosen['hold_mean_n']:.2f} N，"
            f"Hold 最低增高 {chosen['hold_min_mm']:.1f} mm，最大相對漂移 {chosen['drift_mm']:.2f} mm。"
            f"成功且 Lift 峰值低於 32.22 N 的已測設定為 {ranges([int(x['target_n']) for x in good])} N。",
            "",
            f"舊 Adaptive A0 在 0.620 s 首次小指 CMC 飽和，當時抓力 32.22 N，Lift 峰值 57.61 N。"
            f"同時刻固定 {chosen['target_n']:g} N 的抓力為 {chosen['align_grip_n']:.2f} N，"
            f"桌面仍提供 {chosen['align_table_n']:.2f} N，至 {chosen['sustained_clear_s']:.3f} s 才持續卸載，"
            f"當時抓力 {chosen['sustained_clear_n']:.2f} N。固定 35 N 在對齊時只有 {high['align_grip_n']:.2f} N，"
            f"整段峰值卻達 {high['lift_peak_n']:.2f} N。單幀不足以判斷全程需求。",
            "",
            "這些結果支持同姿、同軌跡下有較低力的可行策略。兩種控制器在進入 Lift 前的接觸與姿勢已不同，"
            "無法直接推算 Adaptive 應把力降到多少，也無法保證其他抓姿成功。",
            "",
            "![600 g c0263 實測力](c0263_force.png)",
            "",
            "## 實測覆蓋與成功率",
            "",
            "|重量|抓姿數|已測整數設定 (N)|達標整數設定 (N)|",
            "|---|---:|---|---|",
            *coverage,
            "",
            "主組採 4/5，擴充組採 7/9。相鄰整數才合併顯示，單點尚無連續達標區間。未測設定不推估。"
            "800 g 粗掃無 4/5，取並列最佳的較低點 30 N 為擴充起點，測其 ±1 N 後向上延伸至 35 N。"
            "這是預選抓姿的覆蓋率，沒有重複確定性試驗來增加分母。",
            "",
            "![各重量與抓姿集的實測成功率](success_vs_target.png)",
            "",
            "|重量|目標 N|主組|擴充組|主組失敗原因與次數|擴充組失敗原因與次數|",
            "|---|---:|---:|---:|---|---|",
        ]
    )

    def cell(r: dict) -> str:
        return f"{r['success']}/{r['denominator']} ({r['percent']:.1f}%)" if r else "—"

    def errors(r: dict) -> str:
        return "、".join(f"{k[5:]} ×{v}" for k, v in r.items() if k.startswith("fail_") and v) or "—"

    for r in summary:
        if r["poses"] == 5:
            m, n = r["mass_g"], r["target_n"]
            other = next((x for x in summary if (x["mass_g"], x["target_n"], x["poses"]) == (m, n, 9)), {})
            lines.append(f"|{m} g|{n}|{cell(r)}|{cell(other)}|{errors(r)}|{errors(other)}|")
    lines.extend(
        [
            "",
            "## 同姿對齊與局部負擔",
            "",
            "以實際進入 Lift 的邊界為 0 s，第一個積分步在 0.004 s。高度為物體 mesh origin 相對 Lift 前的增量。"
            "桌面欄為瞬時世界 Fz 與 v5 持續支撐旗標（超過 0.2 N 持續至少 30 ms）。"
            "首次零桌力可能只維持一幀。另列出從該步到 Lift 結束皆無正桌力且至少 100 ms 的起點，作兩種策略的事件對照。"
            "此事件定義只用於分析。NA 表示無資料或未發生。",
            "",
            "|g|策略或目標 N|時刻 s|實測 N|桌面 N / 持續|增高 mm|"
            "首次零桌力 s / N|持續卸載 s / N|Lift 峰值 / P95 N|結果|",
            "|---:|---|---:|---:|---|---:|---|---|---|---|",
        ]
    )
    compare = sorted(refs + paired, key=lambda x: (x["mass_g"], x.get("target_n", 0)))
    for r in compare:
        label = f"{r['target_n']:g}" if "target_n" in r else "Adaptive"
        flag = {None: "NA", True: "是", False: "否"}[r["align_support"]]
        lines.append(
            f"|{r['mass_g']}|{label}|{fmt(r['align_s'], 3)}|{fmt(r['align_grip_n'])}|"
            f"{fmt(r['align_table_n'])} / {flag}|"
            f"{fmt(r['align_height_mm'])}|{fmt(r['first_clear_s'], 3)} / {fmt(r['first_clear_n'])}|"
            f"{fmt(r['sustained_clear_s'], 3)} / {fmt(r['sustained_clear_n'])}|{fmt(r['lift_peak_n'])} / "
            f"{fmt(r['lift_p95_n'])}|{r.get('outcome', '關節保護')}|"
        )
    lines.extend(
        [
            "",
            "右小指 CMC 的原始角度範圍為 0–0.2618 rad，致動器與關節上限均為 ±0.5285 N·m。"
            "下表按 Lift 起點計時，命令與實角取對齊步，最小角與飽和時長涵蓋 Lift 和 Hold。"
            "低於 0°、超過 5° 容差、保護停機各自記錄。",
            "",
            "|g|策略或目標 N|命令 / 實角 °|最小角 °|首次飽和 s|飽和時長 s|首次負角 s|超容差 s|停機 s|",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in compare:
        label = f"{r['target_n']:g}" if "target_n" in r else "Adaptive"
        vals = "|".join(
            fmt(r[k], 3) for k in ("cmc_sat_s", "cmc_sat_total_s", "cmc_negative_s", "cmc_over_5deg_s", "stop_s")
        )
        lines.append(
            f"|{r['mass_g']}|{label}|{fmt(r['align_cmc_cmd_deg'])} / {fmt(r['align_cmc_deg'])}|"
            f"{fmt(r['cmc_min_deg'])}|{vals}|"
        )
    lines.extend(
        [
            "",
            "600 g 對齊步的各指法向力 / 施於杯子的世界 Fz，單位 N。正 Fz 向上。",
            "",
            "|策略|拇指|食指|中指|無名指|小指|掌部|",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for label, r in (("Adaptive", refs[0]), (f"{chosen['target_n']:g} N", chosen)):
        lines.append(
            "|"
            + label
            + "|"
            + "|".join(f"{r[d + '_align_normal_n']:.2f} / {r[d + '_align_fz_n']:.2f}" for d in DIGITS)
            + "|"
        )
    lines.extend(
        [
            "",
            "## 核對與重跑",
            "",
            f"- 共 {len(rows)} 筆唯一試驗，含粗掃 90 筆。"
            f"手掌有正法向力的試驗共 {sum(r['palm_peak_n'] > 0 for r in rows)} 筆。"
            "整手力加總手杯接觸法向力，排除桌面與自碰撞。"
            "各指與掌部的法向力、世界 Fz 逐步保存在 replay.npz 的 normal_n、vertical_n。",
            "- 右手 right_full，保留 c0263 初始重疊 1.121 mm。固定 A0、摩擦 0.5，僅對杯子施加 10 N/kg，慣量依質量縮放。"
            "原版 v5 靜置 0.4 s，Grasp、Squeeze 後固定手指命令，按原軌跡抬升 100 mm / 5 s，Hold 2 s。"
            "物理步 4 ms、量測 50 Hz、MPC 10 Hz。",
            "- 依 v5 原生完成、正常結束、Lift 末至少增高 30 mm 且有抓力、無持續支撐，Hold 全 500 步增高至少 30 mm、"
            "有抓力且無桌面接觸。排除搬運中抓力喪失、關節保護、求解降級或拒絕。局部滑動獨立計數。"
            "漂移採 v5 的 50 Hz 手物相對位姿最大變化。",
            "- 400 g 的 23 N 僅 c0245 失去抓力。600 g 的 24 N 有 c0245、c0269、c0272 失去抓力。"
            "800 g 的 32 N 有兩姿失去抓力、兩姿缺少必要接觸，另有一姿 Squeeze 超時。",
            "- 800 g 的 c0263 在 35 N 於 Lift 後 0.028 s 首次飽和，累計 0.048 s，未低於 0°。"
            "600 g 的 c0263 在 20 N 時搬運全程無飽和，最小角 7.60°。",
            "- 例如 400 g 的 c0255 在 20 N 成功，25 N 缺少中指接觸，未進入 Lift。"
            "400 g 的 c0237 在 15 N 達到 14.92 N 後 Squeeze 超時。"
            "600 g 的 c0263 在 15 N 失去抓力，20 N 成功但有局部滑動。",
            "- 600 g、31 N 的 c0245 有一次求解被拒絕，原流程以 missing_grasp 結束。"
            "本報告歸為 solver_degraded，保留在分母內，原始錯誤另列於 trials.csv。",
            "- 兩個 15 N 小測試的軌跡與原始 v5 完全相同，400 g 的 c0263 Hold 均值 10.36 N。600 g 主組 15 N 為 0/5。"
            "25 N 小測試的 policy 實值為 25 N。舊資料僅供核對。",
            "- [試驗明細](trials.csv)、[分組統計](summary.csv)、[Adaptive 對照](adaptive.csv)、"
            "[版本、設定與命令](manifest.json)。"
            "CSV 空欄表示缺測或事件未發生。失敗試驗的峰值及均值只涵蓋已錄得的步數。",
            "",
            "在 ada-grasp-ctrl 根目錄執行。沿用相同 run_id 可續跑，改用新名稱可重新建立獨立批次。"
            "此批次含求解降級，重跑產出報告後會回傳退出碼 1。",
            "",
            "```bash",
            'export PATH="$PWD/.conda/bin:$PATH" PYTHONPATH="$PWD/src"',
            "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1",
            f"python script/mug_fixed_sweep.py {out.name} --workers 7",
            "```",
            "",
        ]
    )
    (out / "report.md").write_text("\n".join(lines))


def publish(out: Path, workers: int) -> int:
    """Recompute results from the complete set of raw trials."""
    import yaml
    import platform
    import importlib.metadata as packages

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    plans = {p: sha(out / "plans" / f"mug_{p}.json") for p in PRIMARY + RESERVE}
    rows = []
    audit = {}
    resets = defaultdict(set)
    for dest in sorted((out / "raw").iterdir()):
        pose = dest.name.split("_")[-1]
        r, info = audited_trial(dest, plans[pose])
        rows.append(r)
        audit[dest.name] = info
        resets[pose].add(info["reset"])
    assert all(len(v) == 1 for v in resets.values())
    keys = {(r["mass_g"], int(r["target_n"]), r["pose"]) for r in rows}
    coarse = set(product(MASSES, COARSE, PRIMARY))
    assert len(keys) == len(rows) and len(keys & coarse) == 90
    summary = aggregate(rows)
    assert all(r["denominator"] == r["poses"] and not r["missing"] for r in summary)
    assert not any(r["clean"] for r in rows if r["mass_g"] == 600 and r["target_n"] == 15)
    refs = adaptive(out)
    write_table(out / "adaptive.csv", refs)
    write_table(out / "trials.csv", rows)
    write_table(out / "summary.csv", summary)
    plots(out, rows, summary)
    report(out, rows, summary, refs)
    files = [
        *sorted((ROOT / "script").glob("mug_fixed*.py")),
        ROOT / "script/run_me231a_v5.py",
        ROOT / "script/report_me231a_v5.py",
        ROOT / "script/plot_me231a.py",
        *(
            ROOT / "src/ada_grasp_ctrl/pipeline" / (name + ".py")
            for name in (
                "mpc_episode",
                "simulation_executor",
                "simulation_plan",
                "me231a_recording",
                "me231a_v4",
                "load_feedback",
            )
        ),
    ]
    sources = {str(f.relative_to(ROOT)): sha(f) for f in files}
    manifest = dict(
        schema_version=1,
        head=git("rev-parse", "HEAD"),
        diff_stat=git("diff", "--stat"),
        worktree=git("status", "--short"),
        source_sha256=sources,
        output=str(out),
        cwd=str(ROOT),
        python=platform.python_version(),
        packages={p: packages.version(p) for p in ("mujoco", "numpy", "scipy", "torch", "matplotlib")},
        rerun=f'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD/src" '
        f".conda/bin/python script/mug_fixed_sweep.py {shlex.quote(out.name)} --workers {workers}",
        workers=workers,
        plans=plans,
        reset_by_pose={k: next(iter(v)) for k, v in resets.items()},
        v5=str(V5),
        v4=str(V4),
        primary=PRIMARY,
        reserve=RESERVE,
        coarse_targets_n=COARSE,
        masses_g=MASSES,
        settings=dict(
            controller="coorgrasp",
            method="me231a_grasp",
            mode="right:right_full",
            phases=["pregrasp", "grasp", "squeeze", "lift", "hold"],
            pregrasp_s=0.4,
            lift_mm=100,
            lift_s=5,
            hold_s=2,
            physics_dt_s=0.004,
            measurement_hz=50,
            mpc_hz=10,
            friction=0.5,
            gains="A0",
            gravity="object_only",
            gravity_n_per_kg=10,
            cmc_nm=[-0.5285, 0.5285],
            overshoot_deg=5,
            extension_deg=0,
            carry="constant final finger targets",
            digits=DIGITS,
            initial_overlap_mm_c0263=1.1211142806231171,
        ),
        trial_count=len(rows),
        coarse_unique=len(keys & coarse),
        trials=audit,
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    (out / "run_manifest.yaml").write_text(yaml.safe_dump({k: v for k, v in manifest.items() if k != "trials"}))
    totals = dict(
        unique_trials=len(rows),
        coarse_unique=90,
        groups=len(summary),
        outcomes=Counter(r["outcome"] for r in rows),
        all_targets_verified=True,
        complete_groups=True,
        all_resets_identical_per_pose=True,
        raw_replays_verified=True,
    )
    (out / "run_report.json").write_text(json.dumps(totals, indent=2) + "\n")
    with (out / "failures.jsonl").open("w") as log:
        for r in rows:
            if not r["clean"]:
                log.write(json.dumps({k: r[k] for k in ("raw", "outcome", "error", "rejected")}) + "\n")
    print(totals, flush=True)
    return int(any(r["solver_degraded"] for r in rows))
