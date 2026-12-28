"""Aggregate matched closing trials and command distributions without imputing missing endpoints."""

from collections import Counter
from pathlib import Path
import numpy as np

from closing_metrics import analysis_version
from evaluation import csvfile, save
from measure import ROOT, key, stats
from provenance import read, sha
from runner import case

D = ROOT / "output/palm187_closing_speed"
OUT = D / "analysis"
BOUNDS = "finger_pct arm_pct j12_pct j3_pct j456_pct".split()
UPDATES = (
    BOUNDS
    + "finger_rad arm_rad wrist_mm wrist_deg actual_mm actual_deg finger_error_rad arm_error_rad solver_ms".split()
)
TOTALS = (
    "ready opposed waited stage1 stage2 transitions reversals lift_entered "
    "solver_degraded command_solves command_accepted torque_frames severe new_severe high_peak"
).split()


def distributions(cmd: list) -> dict:
    """Pool executed increments only, excluding locked arm updates from velocity denominators."""
    result = dict(commands=len(cmd))
    for name in UPDATES:
        values = np.array([c[name] for c in cmd if c[name] is not None])
        result[name + "_n"] = len(values)
        if len(values):
            result[name + "_p95"], result[name + "_max"] = np.percentile(values, [95, 100])
            if name in BOUNDS:
                result[name + "_near"] = int((values >= 95).sum())
                result[name + "_near_pct"] = 100 * (values >= 95).mean()
    c1 = [c for c in cmd if c["stage"] == 1 and c["mode"]]
    result["bounded"] = len(c1)
    for k in ["tight", "target_N", "predicted_N", "tightening_N"]:
        vals = [c[k] for c in c1 if c[k] is not None]
        if vals:
            result["s1_" + k] = np.mean(vals)
            result["s1_" + k + "_max"] = max(vals)
    return result


def summarize(sample: list, fields: list) -> dict:
    """Include exposure and acceptance denominators alongside trial distributions."""
    rows = [x["row"] for x in sample]
    result = stats(rows, fields)
    for name in TOTALS:
        result[name] = sum(r[name] for r in rows)
    result["success_pct"] = 100 * result["success"] / len(rows)
    result["ready_pct"] = 100 * result["ready"] / len(rows)
    result["wait_pct"] = 100 * result["waited"] / len(rows)
    result["severe_clean"] = sum(r["severe"] * r["v5_clean"] for r in rows)
    result["failures"] = dict(Counter(r["reason"] for r in rows if not r["v5_clean"]))
    result["time_weighted_N"] = sum(r["integral_Ns"] for r in rows) / sum(r["episode_seconds"] for r in rows)
    solves = [v for x in sample for v in x["solves"]]
    result["accept_pct"] = 100 * result["command_accepted"] / result["command_solves"]
    result["solve_mean_ms"] = np.mean(solves)
    result["solve_p95_ms"], result["solve_max_ms"] = np.percentile(solves, [95, 100])
    return result


def aggregate() -> tuple:
    """Recheck all paired identities and publish complete and one-key sensitivity estimates."""
    report = read(D / "run_report.json")
    assert report["completed"] == 400 and report["combined"] == 600 and not report["missing"] and not report["errors"]
    version = analysis_version()
    jobs = read(D / "matrix.json")
    refs = read(D / "reuse.json")
    records = {}
    for item in refs + jobs:
        label = item.get("alias", item.get("group"))
        path = Path(item["path"]) if "path" in item else case(D, item)
        data = read(OUT / "cases" / (item["id"] + ".json"))
        r = data["row"]
        assert data["analysis"] == version and r["fingerprint"] == item["fingerprint"]
        assert r["done_sha256"] == sha(path / "done.json") and label == r["group"]
        k = key(r)
        trio = records.setdefault(k, {})
        if label != "A":
            assert item["parent_fingerprint"] == trio["A"]["row"]["fingerprint"]
        trio[label] = data
    assert len(records) == 200 and all(set(v) == set("ABC") for v in records.values())
    assert len({x["row"]["fingerprint"] for t in records.values() for x in t.values()}) == 600
    keep = [k for k in records if k[1:3] != ("jar_c0212", 600)]
    assert len(keep) == 199
    clean = {k for k, t in records.items() if all(x["row"]["v5_clean"] for x in t.values())}
    rows = []
    commands = []
    for k, trio in records.items():
        for g, x in trio.items():
            r = x["row"]
            r.update(
                matched=int(k in clean),
                sensitivity=int(k in keep),
                new_severe=int(g != "A" and r["severe"] and not trio["A"]["row"]["severe"]),
            )
            rows.append(r)
            commands.extend(x["commands"])
    fields = sorted({k for r in rows for k, v in r.items() if isinstance(v, (int, float))})
    for g in "ABC":
        subset = [r for r in rows if r["group"] == g]
        q1, q3 = np.percentile([r["peak_N"] for r in subset], [25, 75])
        for r in subset:
            r["fence_N"] = q3 + 1.5 * (q3 - q1)
            r["high_peak"] = int(r["peak_N"] > r["fence_N"])
    baseline = [r for r in rows if r["group"] == "A"]
    assert sum(r["ready"] for r in baseline) == 133 and sum(r["stage1"] + r["stage2"] for r in baseline) == 9267
    assert sum(r["v5_clean"] for r in baseline) == 171
    assert max(r["recorder_error_N"] for r in rows) < 1e-8
    csvfile(OUT / "trials.csv", rows)
    csvfile(OUT / "commands.csv", commands)
    save(OUT / "trials.json", rows)
    csvfile(OUT / "severe.csv", [r for r in rows if r["severe"]])
    csvfile(OUT / "abnormal_force.csv", [r for r in rows if r["high_peak"]])
    csvfile(
        OUT / "raw_index.csv",
        [
            {
                k: r[k]
                for k in (
                    "group id candidate mass_g key fingerprint original plan reset pre initial_sha256 path done_sha256"
                ).split()
            }
            for r in rows
        ],
    )
    print("verified", len(rows), "matched", len(clean), flush=True)
    summary = []
    updates = []
    pairs = []
    for analysis, keys in [("complete", list(records)), ("sensitivity", keep)]:
        for cohort, ids in [("attempted", keys), ("matched", [k for k in keys if k in clean])]:
            for dimension in ["overall", "key", "mass_g"]:
                splits = {}
                for k in ids:
                    value = "all" if dimension == "overall" else records[k]["A"]["row"][dimension]
                    splits.setdefault(value, []).append(k)
                for value, selected in splits.items():
                    common = dict(analysis=analysis, cohort=cohort, split=dimension, value=value)
                    for g in "ABC":
                        sample = [records[k][g] for k in selected]
                        cmd = [c for x in sample for c in x["commands"]]
                        pooled = distributions(cmd)
                        summary.append(dict(**common, group=g, **summarize(sample, fields), **pooled))
                        for ph in ["grasp", "squeeze"]:
                            for stage in (0, 1, 2):
                                group = [c for c in cmd if c["phase"] == ph and (not stage or c["stage"] == stage)]
                                updates.append(
                                    dict(**common, group=g, phase=ph, stage=stage or "all", **distributions(group))
                                )
                    for a, b in ("AB", "AC", "BC"):
                        change = [records[k][b]["row"]["v5_clean"] - records[k][a]["row"]["v5_clean"] for k in selected]
                        pair = dict(
                            **common, before=a, after=b, n=len(selected), gained=change.count(1), lost=change.count(-1)
                        )
                        for field in [
                            "establishment_s",
                            "episode_N",
                            "carry_N",
                            "integral_Ns",
                            "peak_N",
                            "penetration_mm",
                            "pre_mm",
                            "pre_deg",
                            "final_mm",
                            "final_deg",
                            "inhand_mm",
                            "inhand_deg",
                        ]:
                            xs = [(records[k][a]["row"][field], records[k][b]["row"][field]) for k in selected]
                            diff = [y - x for x, y in xs if x is not None and y is not None]
                            pair[field + "_n"] = len(diff)
                            pair[field + "_delta"] = np.mean(diff) if diff else None
                        pairs.append(pair)
    for name, data in [
        ("summary", summary),
        ("updates", updates),
        ("pairs", pairs),
        ("overall", [x for x in summary if x["split"] == "overall"]),
    ]:
        csvfile(OUT / (name + ".csv"), data)
        save(OUT / (name + ".json"), data)
    return rows, summary


if __name__ == "__main__":
    aggregate()
