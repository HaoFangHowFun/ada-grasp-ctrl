"""Generate the complete paired experiment report from checked reductions."""

import csv
from html import escape
from decay_metrics import OUT, MASSES, COHORTS, read, cohort, values, save
import numpy as np

rows = read(OUT / "records.json")
with (OUT / "success.csv").open() as f:
    rates = list(csv.DictReader(f))
with (OUT / "recurrence.csv").open() as f:
    recurrence = list(csv.DictReader(f))
parts = [
    """<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Adaptive 3× · 滑移補償衰減</title><style>
body{font:16px/1.65 system-ui,sans-serif;color:#17374b;margin:35px auto;padding:0 4%;max-width:1110px}
h1{font-size:2.25em;margin:8px 0}h2{border-top:2px solid #087d72;margin-top:35px;padding-top:14px}
b,a,summary,small{color:#076d61}small{letter-spacing:.12em}summary{cursor:pointer;font-weight:bold}
section{overflow:auto}table{font-size:14px;font-variant-numeric:tabular-nums;border-collapse:collapse;width:100%}
th,td{padding:6px 9px;text-align:right;border-bottom:1px solid #dbe4eb;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{background:#19384d;color:white}
tr:nth-child(even){background:#f2f7f8}tr:hover{background:#fff0d9}img{width:100%;margin:10px 0}
aside{background:#e9f6f3;border-left:4px solid #077c70;padding:16px 20px}nav{margin:18px 0}details{margin:15px 0}
code{font-size:.9em}p{max-width:98ch}@media print{img,table{break-inside:avoid}td,th{padding:3px;font-size:8pt}}
</style>
<small>PALM187 · GROUP E · LA06 · SIMULATION ONLY</small><h1>Adaptive 3×｜滑移補償衰減實驗</h1>"""
]
md = ["# Adaptive 3×｜滑移補償衰減實驗"]
titles = [
    "全部嘗試",
    "兩組均嚴格成功",
    "敏感度分析｜全部嘗試，排除 Jar c0212 600 g",
    "敏感度分析｜兩組均成功，排除 Jar c0212 600 g",
]


def line(t: str) -> None:
    parts.append("<p>" + t + "</p>")
    md.append(t)


def heading(t: str, idx: str = "") -> None:
    level = "h2" if idx else "h3"
    parts.append(f'<{level} id="{idx}">{t}</{level}>')
    md.append(("## " if idx else "### ") + t)


def plot(k: str) -> None:
    parts.append(f'<a href="{k}.png"><img src="{k}.png" alt="{k}"></a>')


def fmt(x: object) -> str:
    return "—" if x is None else f"{x:.3f}" if isinstance(x, (float, np.floating)) else str(x)


def table(header: str, data: list) -> None:
    names = header.split("|")
    parts.append("<section><table><thead><tr>" + "".join(f"<th>{i}</th>" for i in names) + "</tr></thead><tbody>")
    lines = ["|" + header + "|", "|" + "---|" * len(names)]
    for row in data:
        assert len(row) == len(names)
        cells = list(map(fmt, row))
        parts.append("<tr>" + "".join(f"<td>{escape(i)}</td>" for i in cells) + "</tr>")
        lines.append("|" + "|".join(cells) + "|")
    parts.append("</tbody></table></section>")
    md.append("\n".join(lines))


def mean(r: list, k: str) -> float | None:
    y = values(r, k)
    return y.mean() if len(y) else None


def dist(r: list, k: str) -> list:
    y = values(r, k)
    return [len(y), y.mean(), np.median(y), np.percentile(y, 95), y.max()] if len(y) else [0, None, None, None, None]


a, b = [cohort(rows, "paired", 0, g) for g in "AB"]
v, w = [mean(r, "hold_actual") for r in (a, b)]
s = rates[0]
lead = (
    f"配對成功的 {len(a)} 組，Hold 末段平均握力由 {v:.2f} 降至 {w:.2f} N（{100 * (1 - w / v):.1f}%）。"
    f"全體嚴格成功由 {s['A']}/200 變為 {s['B']}/200，新增 {s['gains']} 組成功，失去 {s['losses']} 組。"
    "握力下降與成功率、掌內穩定性須分開判讀。此固定測試集沒有預設等效界限，無法據此證明成功率或穩定性等效。"
)
parts.append("<aside>" + lead + "</aside>")
md.append(lead)
parts.append(
    '<nav><a href="#design">實作</a>　<a href="#success">成功率</a>　<a href="#attempted">全體</a>　'
    '<a href="#paired">配對</a>　<a href="#sensitivity_paired">敏感度</a>　<a href="#slip">再滑移</a>　'
    '<a href="#audit">驗證</a>　<a href="http://127.0.0.2:8089">本機回放</a></nav>'
)
heading("主要發現", "results")
line(
    "共同成功的 165 組中，Hold 末段 117 組握力下降，42 組相同，6 組上升。逐對變化中位數 −1.97 N。"
    "S 均值下降 6.25 N，目標也下降 6.25 N，但實測減少 1.51 N。實測高於目標的差距由 2.18 擴至 6.92 N。"
    "原有 MPC 只處罰低於需求的部分，因此降低需求不保證等量卸力。Lift 末段平均僅降低 0.21 N。"
)
line(
    "Jar c0212／600 g 的目標由 31.96 降至 26.43 N，實測由 180.38 升至 351.40 N。"
    "兩次都曾穿透超過 10 mm。僅剔除此對後，164 對平均由 21.18 降至 18.61 N（−12.1%），"
    "600 g 的 37 對由 26.58 降至 23.36 N。另保留 Jar c0241／800 g，此例未減力且實測均為 147.56 N。"
)
line(
    "掌內平移和轉角的平均最大值略降，但平移 P95 從 19.24 增至 19.69 mm，末端平均位置誤差由 9.01 增至 9.06 mm。"
    "兩個新增失敗皆為 600 g 掉落。Bowl c0293 與 Detergent c0255 在首減後 1.128 和 3.140 秒再偵測滑移，"
    "A 在相同時間基準下也分別於 1.116 和 3.140 秒偵測滑移，不能只靠時間先後歸因。"
)
line(
    "137 對觸發減力，B 首減後有 100 對再次出現事件，A 同一時刻後有 93 對。"
    "可完整觀察半秒的 132 對中，首減後半秒內為 B 12、A 11 對。"
    "滑移事件總數下降，但有後續事件的抓姿增多。原本成功的案例仍有掉落，這批結果不足以支持直接更改預設。"
)
heading("實驗條件", "design")
line(
    "A 沿用 a986750 的 LA06 3× 原始 C 組，B 僅啟用 S 衰減。10 個物體、每物體 5 個抓姿、4 質量。"
    "Group E、擠壓比 1.0、內外摩擦 0.6、3× 閉合（原有 8 步，最短實際倍率 2.75×）、Lift 100 mm / 5 s、Hold 2 s。"
    "僅模擬。沿用原姿態、接觸、增益、軌跡、滑移偵測、負載記憶與單側缺力成本，未加入過握懲罰或握力上限。"
)
line(
    "<b>T = max(5, 1.2 max(|Fz|, M) / 0.6) + S</b>。每 0.1 秒有待處理或持續滑移時 S ← min(S + 2, 20)，"
    "優先於減力；否則連續穩定滿 0.5 秒後每次 S ← max(S − 0.5, 0)，其餘保留。S 和計時跨 Lift、Hold 延續。"
    "沿用切向速度超過 5 mm/s 持續至少 30 ms 的偵測，M 保留"
    "滑移開始前 0.1 秒有效樣本的 |Fz| 中位數，最後活動後 0.5 秒解除。"
)
line(
    "每 4 ms 要求無待處理或持續滑移、右拇指和另兩個不同手指有載荷（每接"
    "觸法向力 &gt; 10⁻⁶ N）、實測總握力 ≥ 當下目標 − 0.25 N。"
    "使用最近一次已發出的目標，10 Hz 決策時另以當前負載、記"
    "憶與更新前 S 重算門檻。任一違反即重置，從下一次合格觀測重新計時。"
    "接觸消失前已被取樣到的滑移也會中斷計時。"
)
heading("嚴格成功與逐對轉變", "success")
line(
    "每個質量 50 次，所有嘗試均計入分母。沿用原始 v5_clean，包含"
    "正常完成、原有抬升與持續保持判準、無握力中斷、無求解退化且通過原生抓取終止條件。"
)
table(
    "集合|g|嘗試|A 成功|B 成功|A %|B %|新增|失去|皆成功",
    [
        [
            ("原始" if x["cohort"] == "attempted" else "敏感度"),
            x["mass_g"],
            x["n"],
            x["A"],
            x["B"],
            100 * int(x["A"]) / int(x["n"]),
            100 * int(x["B"]) / int(x["n"]),
            x["gains"],
            x["losses"],
            x["both"],
        ]
        for x in rates
        if x["cohort"].endswith("attempted")
    ],
)
plot("success")
table(
    "改變的條件|A 判定|B 判定|首減 s|其後首次滑移間隔 s|A 事件|B 事件|B 結束 s",
    [
        [
            i["pair"],
            i["reason"],
            j["reason"],
            j["first_decay"],
            j.get("latency"),
            i["slip_events"],
            j["slip_events"],
            j["carry_s"],
        ]
        for i, j in zip(rows[::2], rows[1::2])
        if i["transition"]
    ],
)
line("首減與結束時間自 Lift 起算。滑移記錄為接觸點級別，單次物體移動可能觸發多點偵測。")
plot("hold")
line(
    "每一組依各自可用窗口平均。Lift 需完整 1,250 筆，Hold 需完整 500 筆，末段 0.5 s 取 125 個物理步與 5 次控制。"
    "目標依相位只套用在決策之後的物理步，按實際時長加權。未完成的窗口留空，無補幀。"
    "理想 I = 9.81m/0.6，模擬對物體施力為 10m N。L = |"
    "Fz|/0.6，T 為目標，Aₘ 為所有手物接觸正法向力之和，S 為同窗平均補償。"
    "超額 Aₘ − I = (L − I) + (T − L) + (Aₘ − T)。最後一項包含最佳化選擇和接觸響應。"
)
metrics = {
    "inhand_mm": "掌內最大平移 mm",
    "inhand_deg": "掌內最大轉角 °",
    "final_mm": "Hold 末位置誤差 mm",
    "final_deg": "Hold 末轉角誤差 °",
    "peak_N": "全程峰值 N",
    "penetration_mm": "最大穿透 mm",
    "S_end": "末次 S（含提前終止）N",
    "decay_s": "實際減力 s",
    "eligible_s": "合格 s（含 S=0）",
    "lift_decay_s": "Lift 減力 s",
    "hold_decay_s": "Hold 減力 s",
    "slip_events": "滑移事件",
    "hold_actual": "Hold 末握力 N",
    "lift_actual": "Lift 末握力 N",
}
for c, title in zip(COHORTS, titles):
    heading(title, c)
    for p in ["hold", "lift"]:
        heading(p.title() + " 末段平均值（N）")
        data = []
        for m in [0, *MASSES]:
            for g in "AB":
                r = cohort(rows, c, m, g)
                e = len(values(r, p + "_actual"))
                data.append(
                    [m or "全部", g, len(r), e, len(r) - e]
                    + [
                        mean(r, p + "_" + k)
                        for k in ["ideal", "load", "target", "actual", "S", "load_gap", "margin", "residual", "excess"]
                    ]
                )
        table("g|組|總數|有效|缺|I|L|T|Aₘ|S|L−I|T−L|Aₘ−T|超額", data)
    heading("穩定性、峰值與衰減")
    line(
        "掌內最大偏移以 Lift 進入前最後姿態為基準，涵蓋所有觀"
        "測到的 Lift 與 Hold。最終誤差只用完成 Hold 的世界座標姿態，"
        "目標為初始位置向上 100 mm、方向不變。峰值與穿透使用全程觀測。每欄以試次為單位。"
    )
    data = []
    for k, label in metrics.items():
        for g in "AB":
            data.append([label, g, *dist(cohort(rows, c, 0, g), k)])
    table("指標|組|n|平均|中位|P95|最大", data)
    if c == "paired":
        plot("decomposition")
        plot("stability")
heading("滑移復發與失敗診斷", "slip")
line(
    "有減力的配對以 B 第一次實際減少 S 的決策切分，A 取相同時刻。之前含當下，之後至各自觀測結束。"
    "復發指其後至少一次新接觸點滑移。另採 0.5 s 觀察窗（沿用穩定等待時間），僅計可完整追蹤的決策。"
    "首減後、任一減力後均以試次計，逐次比例則包含重疊觀察窗。A 使用"
    " B 減力時刻作對照，後續時間點受 B 行為影響，無法單憑先後判定因果。"
    "減力時間指實際下調 S 的控制區間總長，按實際觀測截止，S 已為零時不計。"
)
for c, title in zip(COHORTS, titles):
    heading(title)
    sub = [r for r in recurrence if r["cohort"] == c]
    table(
        "g|組|嘗試|求解退化|關節超限|穿透 >10mm|總事件|減力次數|減力秒數",
        [
            [r[k] for k in "mass_g group n solver_degraded joint_limit deep slip_events decay_steps".split()]
            + [round(float(r["decay_s"]), 3)]
            for r in sub
        ],
    )
    table(
        "g|組|B 減力配對|之前事件|之後事件|之後秒數|復發組數|首減後 0.5s|任一後 0.5s|逐次 0.5s",
        [
            [r[k] for k in "mass_g group exposed before after".split()]
            + [
                round(float(r["after_s"]), 3),
                r["renewed"],
                r["within_half"] + "/" + r["first_n"],
                r["any_half"] + "/" + r["any_n"],
                r["hits"] + "/" + r["followed"],
            ]
            for r in sub
        ],
    )
plot("compensation")
line("案例選自兩組均成功的配對，分別取沒有再滑移且握力下降最多的試次，以及首減後很快再滑移的試次。")
plot("reduction")
plot("renewal")
heading("資料驗證與重現", "audit")
line(
    "原始資料來自 palm187_fb63f81/output/palm187_closing_spee"
    "d。沿用 7937528 的 measure.py、recorded.py 與 evaluation.py。"
    "以 SHA-256 驗證原始資料、場景與計畫，保留 A 原始 fingerprint，B 另"
    "存 baseline_3x。逐對驗證初始狀態與第一次減力前的所有關節、命令、物體姿態及握力完全一致。"
    "未減力者核對全程。重新從 contacts.npz 計算法向力，逐次核對 S、目標和衰減資格。"
)
line(
    "首次批次發現原生 S 遞增假設為 2 N 的整數倍，11 組曾超過上限。該批另存於 superseded_fractional_cap，全部排除。"
    "加入明確上限及邊界測試後重新執行四組小測試及其餘 196 組，此報告只採修正版。"
)
line(
    "分支 experiment/palm187-slip-decay。script/palm187/decay.py 為實驗記憶類別，trials.py 僅在實驗設定存在時啟用。"
    "原生定義見 src/ada_grasp_ctrl/pipeline/simulation_executo"
    "r.py 第 443–457 行、load_feedback.py 第 265–300 與 431–467 行、"
    "native_adaptive.py 第 66–147 行及 dual_mpc/native_force.py 第 122–135 行。"
)
line(
    "從實驗工作目錄執行 bash script/decay.sh，後接 check_decay、decay_batch smoke、d"
    "ecay_batch run、decay_metrics、decay_plots、decay_report 或 decay_replay。"
    "完成的試次依指紋重用。求解退化保留原判定，完整批次如含退化仍依原規則回傳 1。"
)
for name in [
    "tables.md",
    "success.csv",
    "summary.csv",
    "recurrence.csv",
    "transitions.csv",
    "trials.csv",
    "decisions.csv",
    "flags.csv",
]:
    parts.append(f'<a href="{name}">{name}</a>　')
save("flags", [r for r in rows if r["deep"] or r["solver_degraded"] or r["joint_limit"]])
(OUT / "index.html").write_text("\n".join(parts) + "</html>")
(OUT / "tables.md").write_text("\n\n".join(md))
