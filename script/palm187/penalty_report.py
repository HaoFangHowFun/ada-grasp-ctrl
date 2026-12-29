"""Local browser report for the five-group comparison. All tables link to full-precision data."""

import csv
import html
import subprocess
from penalty_metrics import OUT, GROUPS, TERMS, WINDOW, PHASEMET


def load(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


rows = load("trials")
success = load("success")
transitions = load("transitions")
summary = {(r["exclude"], r["cohort"], r["group"], r["metric"]): r for r in load("summary") if r["stratum"] == "all"}


def fmt(v):
    if v in [None, ""]:
        return "—"
    if isinstance(v, str):
        return html.escape(v)
    if isinstance(v, int):
        return str(v)
    return f"{v:.2f}" if abs(v) >= 0.01 or not v else f"{v:.3g}"


def table(header, items):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join("<th>" + html.escape(x) + "</th>" for x in header.split("|"))
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join("<td>" + fmt(x) + "</td>" for x in row) + "</tr>" for row in items)
        + "</tbody></table></div>"
    )


out = [
    """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Palm187 · Excess grip penalty</title>
<style>body{margin:auto;padding:32px 4%;max-width:1220px;font:16px/1.6 system-ui;color:#203852;background:#f9fbfc}
h1,h2{line-height:1.2}
h2{border-top:2px solid #09796f;padding-top:18px;margin-top:36px}
p{max-width:100ch}
small,a{color:#00766b}
a{font-weight:600}
table{border-collapse:collapse;font-size:14px;width:100%;background:white;
white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{padding:6px 11px;text-align:right}
th{background:#203852;color:white}
tr:nth-child(even){background:#eaf2f4}
.scroll{overflow:auto;margin:10px 0 20px}
summary{cursor:pointer;font-weight:bold;padding:10px 0}
img{max-width:100%;margin:10px 0}
code{overflow-wrap:anywhere}
nav{padding:14px 0}
nav a{margin-right:18px}
</style>
<small>PALM187　 /　 LOAD ADAPTIVE 3×　 /　 SIMULATION ONLY</small>
<h1>Does an excess-force penalty relax the grasp?</h1>"""
]


def add(s):
    out.append(s)


def plot(s):
    if (OUT / (s + ".png")).exists():
        add(f'<a href="{s}.html"><img src="{s}.png" alt="{s}"></a>')


def val(g, k, c="common", cut="0", stat="mean"):
    v = summary[cut, c, g, k].get(stat)
    return float(v) if v else None


def measures(title, header, keys, co="common", cut="0"):
    add("<h3>" + title + "</h3>")
    add(
        table(
            "Group|n|" + header,
            [[g, int(summary[cut, co, g, keys[0]]["n"])] + [val(g, k, co, cut) for k in keys] for g in GROUPS],
        )
    )


def section(cut):
    z = [r for r in success if r["exclude"] == cut]
    total = [r for r in z if r["stratum"] == "all"]

    def matrix(s):
        v = list(dict.fromkeys(r["value"] for r in z if r["stratum"] == s))
        add(
            table(
                "Condition|A|B|C|D|E",
                [[x] + [r["v5_clean"] + "/" + r["n"] for r in z if r["stratum"] == s and r["value"] == x] for x in v],
            )
        )

    add(
        table(
            "Group|Strict|%|Lift complete|Hold complete|Grip loss|Joint limit|Degraded|"
            "Rejected solves|>10 mm|Strict >10 mm|Peak flags",
            [
                [r["group"], r["v5_clean"] + "/" + r["n"], 100 * float(r["rate"])]
                + [
                    r[k]
                    for k in (
                        "lift hold grip_loss joint_limit solver_degraded rejected_all deep severe_clean high_peak"
                    ).split()
                ]
                for r in total
            ],
        )
    )
    matrix("mass_g")
    matrix("key")
    add("<h3>Paired changes relative to the first group</h3>")
    add(
        table(
            "Comparison|Gains|Losses|Both strict|Neither|Exact p|Grasp p",
            [
                [
                    r["reference"] + " → " + r["comparison"],
                    r["gain"],
                    r["loss"],
                    r["both"],
                    r["neither"],
                    round(float(r["p_exact"]), 5),
                    round(float(r["p_grasp"]), 5),
                ]
                for r in transitions
                if r["exclude"] == cut
            ],
        )
    )
    add(
        "<p>Two-sided exact McNemar tests on discordant pairs are descriptive. The ten comparisons "
        "are unadjusted and the four masses repeat each grasp. These results cannot establish equivalence.</p>"
    )
    add("<h3>Slip and opening diagnostics across attempts</h3>")
    add(
        table(
            "Group|S reduced|Slip later|Slip within 0.5 s / eligible|Lost grip later|"
            "Opening + zero|Opening + digit loss|Unloaded|Slip after unload|Lost grip after unload",
            [
                [r["group"], r["decayed"], r["renewed"], r["any_half"] + "/" + r["followup"]]
                + [r[k] for k in "lost_after_decay opening_loss digit_loss unload renewed_unload lost_unload".split()]
                for r in total
            ],
        )
    )
    for cohort, label in [
        ("common", "Same successful conditions across A–E"),
        ("attempted", "All attempts with available measurements"),
        ("strict", "Strict successes separately by group"),
    ]:
        if cohort != "common":
            add("<details><summary>" + label + "</summary>")
        else:
            add("<h2>" + label + "</h2>")
        for phase in ["hold", "lift"]:
            pref = phase + "_"
            keys = [pref + k for k in WINDOW]
            measures(
                phase.title() + " · final 0.5 s, N except ratios",
                "Ideal|Load|T|P|F|F−T|P−T|F−P|F/T|F/ideal|S",
                keys,
                cohort,
                cut,
            )
            c = phase + "_complete" if cohort == "attempted" else cohort
            measures(
                phase.title() + " · complete phase",
                "s|Mean N|Integral N s|Peak N|P95 N|T N|P N|S N",
                [pref + k for k in PHASEMET],
                c,
                cut,
            )
            add("<details><summary>" + phase.title() + " objective per accepted decision</summary>")
            for raw in [False, True]:
                terms = [t for t in TERMS if not raw or t != "arm"]
                measures(
                    "Raw squared norms" if raw else "Weighted contribution",
                    "|".join(terms),
                    [pref + "obj_" + k + ("_raw" if raw else "") for k in terms],
                    cohort,
                    cut,
                )
            add("</details>")
        measures(
            "Stability and extremes · trial means",
            "Max mm|Max °|End mm|End °|Peak N|Depth mm|Overshoot °|Slips|Decay s",
            "inhand_mm inhand_deg final_mm final_deg peak_N penetration_mm overshoot_deg slip_events decay_s".split(),
            cohort,
            cut,
        )
        if cohort != "common":
            add("</details>")
    add(
        "<p>n refers to the first measure. Endpoints require a completed Hold. Predictions require accepted commands "
        "throughout the interval. Each metric has its own n in summary.csv. Missing values are shown as dashes.</p>"
    )


if __name__ == "__main__":
    add((OUT / "findings.html").read_text())
    add(
        '<nav><a href="#all">Matrix</a><a href="#sens">Sensitivity</a><a href="#jar">Jars</a>'
        '<a href="#diag">Diagnostics</a><a href="#methods">Methods</a><a href="http://127.0.0.3:8089">Replay</a></nav>'
    )
    for name in ["success", "hold", "lift", "stability"]:
        plot(name)
    add('<h2 id="all">All 1,000 attempts</h2>')
    section("0")
    add(
        '<h2 id="sens">Matched sensitivity · omit only Jar c0212 at 600 g</h2>'
        "<details><summary>Show 995 attempts and matched results</summary>"
    )
    section("1")
    add('</details><h2 id="jar">Both diagnostic Jar conditions</h2>')
    add(
        table(
            "Pair|Group|Outcome|Lift P|Lift F|Hold T|Hold P|Hold F|Observed s|Peak N|Depth mm",
            [
                [r["pair"], r["group"], r["reason"]]
                + [
                    float(r[k]) if r[k] else None
                    for k in (
                        "lift_predicted lift_actual hold_target hold_predicted hold_actual "
                        "carry_s peak_N penetration_mm"
                    ).split()
                ]
                for r in sorted(load("jars"), key=lambda x: (x["pair"], x["group"]))
            ],
        )
    )
    add(
        "<p>The diagnostic prefix below uses the same time span in all five groups up to the earliest stop. "
        "It is separate from completed windows. Means use only times with predictions in every group.</p>"
    )
    add(
        table(
            "Pair|Group|Seconds|Common steps|T mean|P mean|F mean|P peak|F peak|Depth peak",
            [
                [r["pair"], r["group"], float(r["seconds"]), r["common_steps"] + "/" + r["steps"]]
                + [
                    float(r[k])
                    for k in "target_mean predicted_mean actual_mean predicted_max actual_max depth_max".split()
                ]
                for r in load("jar_prefix")
            ],
        )
    )
    plot("peaks")
    add('<h2 id="diag">Unloading and objective diagnostics</h2>')
    plot("objective")
    for name in ["unloading", "failure"]:
        plot(name)
    add("<h3>Local Lift posture response to a 1 N decrease in prediction</h3>")
    add(
        table(
            "Group|P−T above N|Ticks|Oppose|Oppose > relief|Median slope|Median relief",
            [
                [
                    r["group"],
                    r["above_N"],
                    r["ticks"],
                    r["opposed"],
                    r["stronger"],
                    float(r["median_post"]) if r["median_post"] else None,
                    float(r["median_relief"]) if r["median_relief"] else None,
                ]
                for r in load("posture")
                if r["exclude"] == "0" and r["common"] == "1"
            ],
        )
    )
    add('<h2 id="methods">Methods and limitations</h2>')
    add((OUT / "methods.html").read_text())
    add("<h2>Local data and provenance</h2>")
    for name in [
        "success",
        "summary",
        "transitions",
        "paired",
        "identifiers",
        "trials",
        "decisions",
        "posture",
        "flags",
        "jars",
        "jar_prefix",
        "reductions",
        "failures",
    ]:
        if (OUT / (name + ".csv")).exists():
            add(f'<a href="{name}.csv">{name}.csv</a>　')
    add(
        "<p>Generated from local analysis revision <code>"
        + subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        + "</code>.</p></html>"
    )
    (OUT / "index.html").write_text("\n".join(out))
