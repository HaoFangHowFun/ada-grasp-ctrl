"""Generate the Traditional Chinese report and Notion attachment positions."""

import re
from pathlib import Path
import csv
import zipfile
import numpy as np
from stats import labels, groups, out, sub, values, mean, keys, mass, common, shallow, pooled, cohort


def table(header, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in [header, ["---"] * len(header), *rows])


def fmt(x):
    return f"{x:.2f}" if np.isfinite(x) else "—"


def rate(g, v):
    return int(sum(values(keys, g, v)))


def stats(cols, head, p=common):
    return table(["控制器"] + head.split(), [[labels[g]] + [fmt(mean(p, g, v)) for v in cols.split()] for g in groups])


def load(name):
    return list(csv.DictReader(open(out / (name + ".csv"))))


def metric(cols, head):
    return table(["控制器"] + head.split(), [[labels[g]] + [rate(g, v) for v in cols.split()] for g in groups])


def pairtable(exclude):
    rows = []
    for r in load("paired_success"):
        if r["exclude_deep"] != str(exclude):
            continue
        a, b = r["left"], r["right"]
        p = cohort([a, b], "shallow" if exclude else "common")
        vals = [f"{mean(p, b, s) - mean(p, a, s):+.2f}" for s in ["carry_N", "air_H_deg", "air_H_mm"]]
        rows.append([a + " → " + b, r["n"], len(p), r["only_left"], r["only_right"], r["neither"], *vals])
    return table("比較 n 皆成功 僅左 僅右 皆失敗 ΔN Δ° Δmm".split(), rows)


def summary(v):
    return table(
        ["控制器", "n", "平均", "中位", "樣本標準差", "P95"],
        [
            [labels[r["group"]], r["n"], *[fmt(float(r[k])) for k in ["mean", "median", "sd", "p95"]]]
            for r in load("summary")
            if r["scope"] == "common" and r["level"] == "all" and r["metric"] == v
        ],
    )


kpi = table(
    "控制器 Strict 無深穿透成功 Lift+Hold_N 峰值_N 起抬前_mm Hold_mm Hold_° 流程_s".split(),
    [
        [
            labels[g],
            f"{rate(g, 'strict')}/200 · {rate(g, 'strict') / 2:.1f}%",
            f"{rate(g, 'safe') / 2:.1f}%",
            *[fmt(mean(common, g, k)) for k in "carry_N total_peak pre_mm air_H_mm air_H_deg duration".split()],
        ]
        for g in groups
    ],
)
weights = table(
    ["控制器"] + [f"{x} g" for x in mass],
    [[labels[g]] + [f"{mean(sub(keys, x), g, 'strict') * 100:.0f}%" for x in mass] for g in groups],
)
massforce = table(
    ["重量", "n"] + [labels[g] for g in groups],
    [[str(m) + " g", len(sub(common, m)), *[fmt(mean(sub(common, m), g, "carry_N")) for g in groups]] for m in mass],
)
valid = table(
    ["控制器", "Lift+Hold N", "起抬前最大 mm", "確認後 Hold 末 mm", "觀測時間 s"],
    [
        [labels[g]]
        + [f"{mean(keys, g, k):.2f} ({len(values(keys, g, k))})" for k in ["carry_N", "pre_mm", "air_H_mm", "duration"]]
        for g in groups
    ],
)
solve = table(
    ["控制器", "命令求解次數", "平均 ms", "P95 ms"],
    [
        [labels[g], len(pooled(common, g)), fmt(np.mean(pooled(common, g))), fmt(np.percentile(pooled(common, g), 95))]
        for g in groups[2:]
    ],
)
contact = table(
    ["控制器", "拇指", "食指", "中指", "無名指", "小指", "手掌"],
    [
        [labels[g]]
        + [
            f"{mean(common, g, 'carry_' + d + '_fn'):.2f}／{mean(common, g, 'carry_' + d + '_ft'):.2f}"
            for d in ["thumb", "index", "middle", "ring", "pinky", "palm"]
        ]
        for g in groups
    ],
)
severity = table(
    ["控制器", "最大穿透 mm", "全局峰值 N", "峰值逾 100 N", "越界幀涉及案例", "越界終止", "碰撞終止", "退化"],
    [
        [
            labels[g],
            fmt(max(values(keys, g, "depth"))),
            fmt(max(values(keys, g, "total_peak"))),
            *[rate(g, k) for k in "peak100 any_joint joint collision degraded".split()],
        ]
        for g in groups
    ],
)
cg = cohort(["C1", "C"])
cgstats = table(
    ["CG19", "Grasp s", "額外等候 s", "Squeeze 末 N", "起抬前指數", "Lift+Hold N", "時間 s", "積分 N·s"],
    [
        [name]
        + [fmt(mean(cg, g, k)) for k in "grasp_s wait_s squeeze_end_N pre_digits carry_N duration total_Ns".split()]
        for name, g in [("1×", "C1"), ("3×", "C")]
    ],
)
s = (Path(__file__).with_name("report.md.in").read_text()).format(
    block0=kpi,
    block1=metric("strict lift_ok hold_ok confirmed safe", "Strict Lift達標 Hold達標 確認離桌 Strict且穿透≤10mm"),
    block2=weights,
    block3=pairtable(0),
    block4=pairtable(1),
    block5=stats(
        "grasp_N squeeze_N squeeze_end_N lift_N lift_end_N hold_N hold_end_N",
        "Grasp Squeeze Squeeze末 Lift Lift末 Hold Hold末",
    ),
    block6=massforce,
    block7=stats(
        "carry_N total_N total_peak total_p95 total_Ns", "Lift+Hold_N 全程_N 逐條峰值_N 逐條P95_N 全程積分_N·s"
    ),
    block8=summary("carry_N"),
    block9=contact,
    block10=stats(
        "grasp_mm grasp_deg squeeze_mm squeeze_deg pre_mm pre_deg",
        "Grasp_mm Grasp_° Squeeze_mm Squeeze_° 最大_mm 最大_°",
    ),
    block11=stats(
        "lift_L_mm lift_L_deg lift_H_mm lift_H_deg lift_max_mm lift_max_deg",
        "Lift末_mm Lift末_° Hold末_mm Hold末_° 最大_mm 最大_°",
    ),
    block12=stats(
        "lift_path_deg lift_omega lift_H_down lift_maxdown_mm lift_slips lift_rate",
        "路徑_° 角速率_°/s Hold末下滑_mm 最大下滑_mm 滑移次數 次/s",
    ),
    block13=stats(
        "air_L_mm air_L_deg air_H_mm air_H_deg air_max_mm air_max_deg",
        "Lift末_mm Lift末_° Hold末_mm Hold末_° 最大_mm 最大_°",
    ),
    block14=stats(
        "air_path_deg air_omega air_H_down air_maxdown_mm air_slips air_rate",
        "路徑_° 角速率_°/s Hold末下滑_mm 最大下滑_mm 滑移次數 次/s",
    ),
    block15=summary("air_H_deg"),
    block16=metric("deep joint collision drop loss degraded", "穿透>10mm 越界終止 碰撞終止 掉落旗標 失握 求解器退化"),
    block17=severity,
    block18=stats(
        "carry_N pre_mm pre_deg air_H_mm air_H_deg", "搬運_N 起抬前最大_mm 起抬前最大_° Hold末_mm Hold末_°", shallow
    ),
    block19=stats(
        "grasp_s squeeze_s wait_s first_s confirm_s duration", "Grasp Squeeze 額外等待 離桌首幀 離桌確認 完整流程"
    ),
    block20=solve,
    block21=cgstats,
    block22=valid,
)
(out / "notion.txt").write_text(s)

s = (
    s.replace("起抬前指數", "起抬前接觸指數")
    .replace("起抬前接觸指數為", "起抬前接觸指數為")
    .replace("3× 時計", "3× 時間縮放方式")
)
s = "\n".join(x.replace("_", " ") if x.startswith("| ") else x for x in s.splitlines())
(out / "notion.txt").write_text(s)


def asset(match):
    k = match.group(1)
    if k == "Data":
        return "[完整 CSV 及 SVG](Data.zip)"
    if k == "Palm187-Figures":
        return "[十二張圖表](Palm187-Figures.pdf)"
    if k in ["rates", "outcomes", "paired_success"]:
        return f"[{k}.csv]({k}.csv)"
    return f"![{k}]({k}.png)"


md = re.sub(r"\[\[(\S+)\]\]", asset, s).replace('<toggle heading="h3">\n', "### ").replace("</toggle>", "")
md = re.sub(r'<mention url="(.*?)">(.*?)</mention>', r"[\2](\1)", md)
(out / "report.md").write_text("# Palm187 — Five-Controller Benchmark Comparison\n\n" + md + "\n")
with zipfile.ZipFile(out / "Data.zip", "w", zipfile.ZIP_DEFLATED) as f:
    for ext in ["*.csv", "*.svg"]:
        for p in sorted(out.glob(ext)):
            f.write(p, p.name)
assert zipfile.ZipFile(out / "Data.zip").testzip() is None
