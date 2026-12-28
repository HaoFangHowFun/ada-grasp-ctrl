"""Assemble the local comparison report from audited tabular results."""

import base64
from pathlib import Path
from markdown_it import MarkdownIt
from measure import GROUPS, OUT, MOTION, PHASES, groups, read

LABELS = [
    "Pre-lift mm",
    "Pre-lift °",
    "Lift end mm",
    "Lift end °",
    "Hold end mm",
    "Hold end °",
    "In-hand max mm",
    "In-hand max °",
]


def fmt(x: object) -> str:
    if x is None:
        return "—"
    return f"{x:.2f}" if isinstance(x, float) else str(x)


def grid(headers: list, values: list) -> str:
    def line(v: list) -> str:
        return "| " + " | ".join(map(fmt, v)) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *map(line, values)])


def publish(rows: list, verification: dict, results: Path) -> None:
    """Render both Markdown and an offline, self-contained HTML edition."""
    by = groups(rows, "group")
    summary = {(r["group"], r["cohort"]): r for r in read(OUT / "overall.json")}
    diagnostics = {r["group"]: r for r in read(results / "overall.json")}
    pairs = [r for r in read(results / "contrasts.json") if r["split"] == "all"]
    dist = {(r["first"], r["second"]): r for r in read(OUT / "paired_overall.json") if r["sample"] == "delta"}
    masses = [100, 400, 600, 800]
    n = summary["P100", "matched"]["n"]
    v = verification
    sections = []
    add = sections.append

    def plot(name: str) -> None:
        add(f"![{name.replace('_', ' ')}](figures/{name}.png)")

    def rate(a: list) -> str:
        return f"{100 * sum(x['v5_clean'] for x in a) / len(a):g}%"

    def byfactor(field: str, values: list) -> list:
        return [[i, *[rate([r for r in by[g] if r[field] == i]) for g in GROUPS]] for i in values]

    add("# Palm187 | Force-matched grip control")
    add(
        f"**{v['strict']} of 1,000 attempts passed strict scoring.** {v['not_strict']} did not pass, including "
        f"{v['degraded']} with solver degradation. All 600 new and 400 linked cases are present. "
        f"The same {n} object, grasp, mass and initial-state combinations passed under all five controllers."
    )
    lead = max(GROUPS, key=lambda g: diagnostics[g]["v5_clean"])
    best = max(GROUPS[2:], key=lambda g: diagnostics[g]["v5_clean"])
    add(
        f"{lead} had the highest observed success rate ({rate(by[lead])}). Among the three new controllers, "
        f"{best} had the highest rate ({rate(by[best])}). These are paired, fixed-fixture simulation results. "
        "The four masses reuse each grasp. They do not represent 200 independently sampled grasps."
    )
    add(
        "**The force comparison changes with mass.** Against P100, LA06 gained 29 successes and lost six. "
        "Across their 142 common successes, LA06 averaged 1.43 N less during carry. At 800 g it averaged "
        "6.70 N more in the 18 common successes. Early drops can produce low apparent force on all attempts. "
        "These observations do not support a general efficiency claim."
    )
    add(
        "On the 124 common successes, LA06 had the smallest mean pre-lift displacement (0.28 mm) and "
        "full-episode force (9.60 N). P200 had smaller mean peak in-hand movement (1.87 mm and 1.89°) "
        "than LA06 (4.34 mm and 4.31°). The bowl remains difficult for LA06, with 6 of 20 successes."
    )
    add("## 1   Protocol and outcomes")
    add(
        grid(
            ["Group", "Controller", "Ratio", "Scene μ", "Internal μ", "Grip setting", "Source"],
            [
                ["P100", "Position", "1×", "0.6", "—", "—", "B · 200"],
                ["P200", "Position", "2×", "0.6", "—", "—", "C · 200"],
                ["CG19", "CoorGrasp", "1×", "0.6", "0.3", "19 N", "New · 200"],
                ["LA03", "Load Adaptive E", "1×", "0.6", "0.3", "Adaptive", "New · 200"],
                ["LA06", "Load Adaptive E", "1×", "0.6", "0.6", "Adaptive", "New · 200"],
            ],
        )
    )
    add(
        "Each group uses the same 10 objects, five approved grasps per object and four masses. Strict v5_clean "
        "requires the native completion gate, a completed pipeline without solver degradation, the sampled lift and "
        "retention tests, no carry grip loss, and 500 continuous Hold frames at least 30 mm above pre-lift, "
        "with positive grip and no table contact. All outcomes stay in the primary denominator."
    )
    add(
        grid(
            ["Group", "Strict", "Rate", "100 g", "400 g", "600 g", "800 g"],
            [
                [
                    g,
                    diagnostics[g]["v5_clean"],
                    rate(by[g]),
                    *[rate([r for r in by[g] if r["mass_g"] == m]) for m in masses],
                ]
                for g in GROUPS
            ],
        )
    )
    plot("success")
    add("### Success by object · 20 attempts per cell")
    add(grid(["Object", *GROUPS], byfactor("key", sorted(groups(rows, "key")))))
    add("### Paired transitions · 200 identical cases per row")
    add(
        "Gains and losses refer to the second controller. Force differences use "
        "only each pair’s common strict successes, "
        "second minus first. A positive difference means more measured force or force integral."
    )
    add(
        grid(
            ["Pair", "Both", "Gained", "Lost", "Neither", "Δ pp", "Δ episode N", "Δ carry N", "Δ N·s"],
            [
                [
                    r["first"] + " → " + r["second"],
                    r["both"],
                    r["won"],
                    r["lost"],
                    r["neither"],
                    (r["won"] - r["lost"]) / 2,
                    *[dist[r["first"], r["second"]][f + "_mean"] for f in ("episode_N", "carry_N", "integral_Ns")],
                ]
                for r in pairs
            ],
        )
    )
    from measure import table

    paired = table(OUT / "paired_distributions.csv")
    add("### LA06 minus P100 by mass · common strict successes")
    add(
        grid(
            ["Mass (g)", "Pairs", "Δ episode N", "Δ carry N", "Δ N·s"],
            [
                [x["split"], x["n"], *[float(x[k + "_mean"]) for k in ("episode_N", "carry_N", "integral_Ns")]]
                for x in paired
                if x["first"] == "P100" and x["second"] == "LA06" and x["sample"] == "delta" and x["split"] != "all"
            ],
        )
    )
    add("## 2   Measured normal grip")
    add(
        "For every frame, sum positive local normal forces across contacts between the right hand flange subtree and "
        "object subtree in either geom order. Table, arm and self contacts "
        "contribute nothing. The first sample has zero "
        "elapsed time. Subsequent samples each contribute 4 ms. Carry is Lift "
        "plus Hold. Integrals use observed duration. "
        "Group means give each trial with a valid window equal weight. Ending "
        "early can lower exposure or remove an entire phase."
    )
    add(
        "For P100, all 200 Squeeze endpoints average 18.9331 N and the last 25 samples average 18.5641 N. "
        "165 endpoints exceed 15 N. CG19 rounds the endpoint mean to 19 N. Its "
        "native ramp retains the +0.2 N allowance. "
        "After the grasp gate, CoorGrasp holds its finger command and has no active carry demand."
    )
    add(
        grid(
            [
                "Group",
                "Lift entered",
                "Full Lift",
                "Hold entered",
                "Full Hold",
                "Zero-force frames",
                "Mean s",
                "Mean carry s",
            ],
            [
                [
                    g,
                    diagnostics[g]["lift_entered"],
                    sum(x["lift_frames"] == 1250 for x in a),
                    diagnostics[g]["hold_entered"],
                    sum(x["hold_frames"] == 500 for x in a),
                    sum(x["zero_frames"] for x in a),
                    summary[g, "attempted"]["episode_seconds_mean"],
                    summary[g, "attempted"]["carry_seconds_mean"],
                ]
                for g, a in by.items()
            ],
        )
    )
    add(
        "A completed Squeeze endpoint is the final frame before Lift. The final 100 ms require 25 frames. "
        "Truncated squeezes retain their observed means and last observed values "
        "separately. Phase means include partial "
        "windows and zeros. Missing windows are blank in CSV and null in JSON. A dash means no valid observation."
    )
    for c, title in [
        ("attempted", "All attempts"),
        ("strict", "Strict successes"),
        ("matched", "Five-way common successes"),
        ("failed", "Strict failures"),
    ]:
        add("### " + title)
        fields = [
            "grasp_N",
            "squeeze_N",
            "end_N",
            "last100_N",
            "lift_N",
            "hold_N",
            "episode_N",
            "carry_N",
            "integral_Ns",
        ]
        add(
            grid(
                ["Group", "n", "Grasp", "Squeeze", "End", "100 ms", "Lift", "Hold", "Episode", "Carry", "N·s"],
                [[g, summary[g, c]["n"], *[summary[g, c][f + "_mean"] for f in fields]] for g in GROUPS],
            )
        )
        if c in ("attempted", "matched"):
            for stem in ("phase", "mass", "trajectory"):
                plot(stem + "_" + c)
    add(
        "The trajectory starts each Lift at t = 0, with the first Lift sample at +4 ms and Hold onset at +5 s. "
        "Each point uses only trials still observed. The count panel shows changing membership. Only common successful "
        "pairs control for unequal success composition, and those estimates apply only to their shared subset."
    )
    add("### Active request and measured grip · N")
    add(
        "The 10 Hz request applies to subsequent physics samples in that phase. Each cell gives request, measured grip "
        "and mean absolute tracking error on the same frames. The base goal is 5 "
        "N in both Adaptive groups. Their carry "
        "demand is max(5, 1.2 × max(|estimated load|, latched load) / internal μ) + slip compensation."
    )
    add(
        grid(
            ["Group", "Grasp", "Squeeze", "Lift", "Hold"],
            [
                [
                    g,
                    *[
                        " / ".join(
                            fmt(summary[g, "attempted"][p + "_" + k + "_mean"])
                            for k in ("request_N", "on_request_N", "tracking_mae_N")
                        )
                        for p in PHASES
                    ],
                ]
                for g in GROUPS[2:]
            ],
        )
    )
    plot("demand")
    add(
        "Raw force sums include sub-micronewton positive observations. The unchanged feedback and strict "
        "scoring paths keep their historical threshold of 0.000001 N. A measured request is an optimization "
        "input and does not guarantee that physical grip will match it."
    )
    add("## 3   Movement")
    add(
        "The [paper](https://arxiv.org/pdf/2607.03557) reports movement on successful grasps. The "
        "[official evaluator](https://github.com/ada-grasp-ctrl/ada-grasp-ctrl/blob/main/"
        "src/ada_grasp_ctrl/tasks/control_stat.py) "
        "uses the first recorded world pose and the terminal pose. Its [simulation loop]"
        "(https://github.com/ada-grasp-ctrl/ada-grasp-ctrl/blob/main/"
        "src/ada_grasp_ctrl/tasks/control_eval_func/base.py) "
        "appends a terminal state after a 200 mm lift in 2 s. Success for valid "
        "runs requires absolute vertical target error "
        "below half the lift height. Invalid, degraded and error runs are excluded. Palm187 has a 100 mm lift in 5 s, "
        "a 2 s Hold and stricter filtering. Only the pose formulas and Lift endpoint convention correspond directly."
    )
    add(
        "Pre-lift translation is distance from the initial free-joint world position to the last sample before Lift. "
        "Lift and Hold errors are Euclidean distances from initial position plus 100 mm world Z. Rotation is the SO(3) "
        "geodesic angle to the initial WXYZ quaternion. In-hand peaks use the last pre-lift object transform in the "
        "right_hand_C_MC palm frame and all observed Lift and Hold samples. "
        "Truncated peaks have less time to accumulate."
    )
    for c in ("strict", "matched"):
        plot("movement_" + c)
    for c in ("strict", "matched", "failed"):
        add(
            "### "
            + {
                "strict": "Strict successes",
                "matched": "Five-way common successes",
                "failed": "Failures with valid windows",
            }[c]
        )
        add("Each cell gives mean ± sample SD, median, P95 and observed n.")

        def cell(g: str, f: str) -> str:
            s = summary[g, c]
            return (
                "{} ± {} · {} · {} ({})".format(*[fmt(s[f + "_" + k]) for k in ("mean", "sd", "median", "p95", "n")])
                if s[f + "_n"]
                else "—"
            )

        add(grid(["Measure", *GROUPS], [[label, *[cell(g, f) for g in GROUPS]] for label, f in zip(LABELS, MOTION)]))
    add(
        "Historical recomputation used all 1,800 archived recordings and no new historical simulations. "
        "1,786 have pre-lift and in-hand observations, 1,701 have completed Lift and 1,684 have completed Hold. "
        "89 cases passed all nine historical configurations. Historical "
        "distributions and all 36 pairings are in historical/."
    )
    add("## 4   Failures, outliers and computation")
    reasons = sorted(set(r["reason"] for r in rows) - {"clean"})
    add(
        grid(
            ["Primary reason", *GROUPS], [[s, *[sum(r["reason"] == s for r in by[g]) for g in GROUPS]] for s in reasons]
        )
    )
    add(
        "Diagnostics can overlap. Slip recovery requires five consecutive retained 50 Hz samples of the same track at "
        "or below 5 mm/s within 0.5 s. Exceedances are measured against original joint limits. The recorder separately "
        "flags its 5° threshold. Live collision counts reflect recorded stops."
    )
    add(
        grid(
            [
                "Group",
                "Lost grip",
                "Slips",
                "Recovered",
                "Any excess",
                "5° flag",
                "Max °",
                "Cmd excess",
                "Live collision",
            ],
            [
                [
                    g,
                    *[
                        s[k]
                        for k in (
                            "grip_loss",
                            "slip_events",
                            "slip_recovered",
                            "limit_any",
                            "limit_5deg",
                            "limit_max_deg",
                            "command_violation",
                        )
                    ],
                    s["failures"].get("live_collision", 0),
                ]
                for g, s in diagnostics.items()
            ],
        )
    )
    add("### Per-trial force peaks")
    add(
        "The high outlier fence is Q3 + 1.5 × IQR within each group. All peaks remain in all calculations. "
        "A high transient does not establish why a controller succeeded or failed."
    )
    add(
        grid(
            [
                "Group",
                "Mean N",
                "P95 N",
                "Max N",
                "Fence N",
                "Flagged",
                "Failed among flagged",
                "Maximum case",
                "Phase",
            ],
            [
                [
                    g,
                    summary[g, "attempted"]["peak_N_mean"],
                    s["peak_p95_N"],
                    s["peak_N"],
                    by[g][0]["fence_N"],
                    s["outliers"],
                    sum(r["outlier"] and not r["v5_clean"] for r in by[g]),
                    max(by[g], key=lambda x: x["peak_N"])["id"],
                    max(by[g], key=lambda x: x["peak_N"])["peak_when"],
                ]
                for g, s in diagnostics.items()
            ],
        )
    )
    add(
        "**The largest force was sustained.** LA06 on jar_c0212 at 600 g peaked at 569.49 N at Lift +3.032 s "
        "against a 32.22 N demand. It spent 4.092 s above 100 N and passed strict retention, despite 50.55 mm "
        "and 41.03° peak in-hand motion. The matched CG19 case reached 342.99 N and lost grip. "
        "Both peaks were checked against hand–object contact wrenches. No causal inference or exclusion was made."
    )
    add("### Compute cost")
    add(
        "Means are weighted by call counts. Decision time includes work outside the solver. These are wall times under "
        "concurrent simulation and analysis load. Rejections count all recorded diagnostic rejections. Degradation can "
        "coexist with a physical failure."
    )
    add(
        grid(
            [
                "Group",
                "Command solves",
                "Rejected commands",
                "All rejections",
                "Degraded trials",
                "Solve ms",
                "Decision ms",
            ],
            [
                [
                    g,
                    s["command_solves"],
                    s["command_solves"] - s["command_accepted"],
                    s["rejected_all"],
                    s["solver_degraded"],
                    s["pooled_command_ms"],
                    s["pooled_decision_ms"],
                ]
                for g, s in diagnostics.items()
            ],
        )
    )
    add("## 5   Verification and data")
    add(
        f"All {v['all_contacts']:,} recorded contacts had friction [0.6, 0.6, 0.02, 0.0001, 0.0001]. "
        f"The right hand and object accounted for {v['hand_contacts']:,}. Across "
        f"{v['frame_count']:,} samples the maximum "
        f"recorder difference was {v['max_recorder_diff_N']:.8g} N. Reconstructed "
        f"{v['load_checks']:,} Adaptive load decisions. "
        "The scene check runs before the solve. The active dual_mpc controller supplies internal μ independently."
    )
    add(
        "The verified source starts at 29f50d4. Simulation commit 0d3bfa4 preserves the Palm187 geometry, approved "
        "resets, gains, solver, 250/50/10 Hz clocks, ramp and Group E terms. All new plans equal the P100 plan hashes. "
        "The wrist retains predicted rotation and the fingers and wrist translation use the approved 1× displacement. "
        "Joint and velocity limits bound finger updates. All six smoke cases "
        "exceeded nominal closure on at least one joint."
    )
    add(
        f"Matrix SHA-256 `{v['matrix_sha256']}`  \nSource SHA-256 `{v['source_sha256']}`  \n"
        f"Archived matrix SHA-256 `{v['old_matrix_sha256']}`"
    )
    add(
        "Use raw_index.csv for immutable case paths and checksums. trials.csv and "
        "trials.json retain the per-trial measurements. "
        "distributions.csv provides counts and distributions by cohort, object and mass. paired_success.csv and "
        "paired_distributions.csv contain within-pair estimates. trajectories.csv "
        "gives force, target and counts at 4 ms. "
        "The original runner tables, including mass and object transitions, are in " + str(results) + "."
    )
    add("### Validation limits")
    add(
        "All eight Palm187 tests passed. With the matching local assets, the broader unit run had one failure "
        "in the calibrated placement selection test. The Shadow quick gate classified 68 successes and seven "
        "degraded cases versus 66 and nine expected. Both issues reproduced on 29f50d4, with identical actual "
        "statuses on all 100 Shadow cases. The gate stopped before Allegro and LEAP. No golden data changed."
    )
    text = "\n\n".join(sections) + "\n"
    (OUT / "report.md").write_text(text)
    html = MarkdownIt().enable("table").render(text)
    for p in (OUT / "figures").glob("*.png"):
        html = html.replace("figures/" + p.name, "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode())
    style = """body{font:16px/1.55 system-ui;color:#19324b;max-width:1180px;margin:4vw auto;padding:0 3vw}
    h1{font-size:2.5em;letter-spacing:-.04em}h2{border-top:2px solid #078679;padding-top:18px;margin-top:42px}
    img{width:100%}table{border-collapse:collapse;font-size:14px;display:block;overflow:auto}th,td{padding:8px 12px}
    th{background:#19324b;color:white}td{border-bottom:1px solid #ddd}tr:nth-child(even){background:#f2f6f9}
    p{max-width:92ch;overflow-wrap:anywhere}a{color:#00706a}@media print{table,img{break-inside:avoid}}"""
    (OUT / "report.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Palm187 comparison</title><style>' + style + "</style>" + html
    )
