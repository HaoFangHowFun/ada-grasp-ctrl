"""Reduce only the paired regressions, preserving all trials and censored outcomes."""

from collections import Counter
import sys
from statistics import median
from .slow import RATES, OUT, BASE, read, save, digest, checked, table, run_id
from .a1_analysis import records


def yes(row, field):
    return row[field] in ("True", "1")


def pct(r):
    return int(r["percent"])


def rates(rows, field):
    return [pct(r) for r in rows if yes(r, field)]


def main(preview=False):
    base = records(OUT / "subset_32.csv")
    rows = records(OUT / "sweep.csv")
    extra = records(OUT / "extra15.csv") if (OUT / "extra15.csv").exists() else []
    low = records(OUT / "extra_low.csv") if (OUT / "extra_low.csv").exists() else []
    rows += extra + low
    keys = {r["fingerprint"] for r in base}
    assert len(base) == len(keys) == 32 and all(r["transition"] == "1->0" for r in base)
    assert all(r["fingerprint"] in keys for r in rows)
    assert len({(r["fingerprint"], pct(r)) for r in rows}) == len(rows)
    if not preview:
        meta = read(OUT / "complete.json")
        assert meta["signature"] == run_id() and meta["sha256"] == digest(OUT / "sweep.csv")
        supplement = read(OUT / "extra15.done.json")
        assert supplement["signature"] == meta["signature"] and supplement["sha256"] == digest(OUT / "extra15.csv")
        low_meta = read(OUT / "extra_low.done.json")
        assert low_meta["signature"] == meta["signature"] and low_meta["sha256"] == digest(OUT / "extra_low.csv")
        assert len(low) == low_meta["count"]
        assert len(extra) == supplement["count"] and meta["count"] + len(extra) + len(low) == len(rows)
        jobs = read(OUT / "coarse.json") + read(OUT / "refine.json") + read(OUT / "extra15.json")
        jobs += read(OUT / "extra_low.json")
        assert len(jobs) == len(rows)
        assert {(r["candidate"] + "_" + r["mass_g"], pct(r)) for r in rows} == {(x["key"], x["percent"]) for x in jobs}
        assert all(sum(pct(r) == p for r in rows) == 32 for p in (*RATES, 15))
        for r in rows:
            trial = OUT / r["playback"]
            d = read(trial.with_name("done.json"))
            assert d["signature"] == meta["signature"] and d["row"]["fingerprint"] == r["fingerprint"]
            checked(trial, d["sha256"]["replay.npz"])
            ref = trial.parents[2] / "refs" / (trial.parent.name + ".npz")
            checked(ref, d["trajectory"])
            c = read(ref.with_suffix(".json"))
            assert c["source"] == read(BASE / "trials" / trial.parent.name / "done.json")["trajectory"]
            assert c["info"]["connector_peak_mm_s"] <= 100.000001
            assert yes(r, "qualified") == all(yes(r, x) for x in ("task", "collision_ok", "speed_ok"))
    metrics = ("task", "qualified", "clean_speed_1", "clean_speed_2", "clean_speed_5")
    summary = []
    for p in sorted({pct(r) for r in rows}, reverse=True):
        sample = [r for r in rows if pct(r) == p]
        stats = dict(
            percent=p,
            slowdown_percent=100 - p,
            n=len(sample),
            common=p in (*RATES, 15),
            median_reference_s=median(float(r["ref_duration_s"]) for r in sample),
            actual_min=min(float(r["actual_percent"]) for r in sample),
            actual_max=max(float(r["actual_percent"]) for r in sample),
            reached=sum(bool(r["speed_ok"]) for r in sample),
        )
        for field in (*metrics, "handoff", "collision_ok", "speed_ok", "clean_1", "clean_2", "clean_5"):
            stats[field] = len(rates(sample, field))
        stats["task_collision"] = sum(yes(r, "collision_ok") and yes(r, "task") for r in sample)
        stats["task_hold_median_s"] = (
            median(float(r["to_hold_s"]) for r in sample if yes(r, "task")) if stats["task"] else None
        )
        stats["reasons"] = dict(Counter(r["reason"] for r in sample if not yes(r, "task")))
        summary.append(stats)
    report = []
    for original in base:
        case = original["fingerprint"]
        subset = sorted((r for r in rows if r["fingerprint"] == case), key=pct, reverse=True)
        if not subset:
            continue
        m = {k: original[k] for k in ("candidate", "mass_g", "fingerprint", "reason", "last_phase")}
        m["original_playback"] = str(BASE / original["playback"])
        for field in metrics:
            passes = rates(subset, field)
            best = passes[0] if passes else None
            m[field + "_max_pct"] = best
            m[field + "_slowdown_pct"] = 100 - best if best else None
            if field not in ("task", "qualified"):
                continue
            m[field + "_success_pct"] = " ".join(map(str, passes))
            m[field + "_slower_failure_pct"] = " ".join(
                str(pct(r)) for r in subset if best and pct(r) < best and not yes(r, field)
            )
            row = next((r for r in subset if yes(r, field)), {})
            for k in (
                "playback",
                "actual_percent",
                "ref_duration_s",
                "to_hold_s",
                "fast_mm",
                "slow_finger_mm",
                "connector_peak_mm_s",
                "peak_mm",
                "peak_deg",
            ):
                m[field + "_" + k] = row.get(k)
        last = subset[-1]
        for k in (
            "percent",
            "reason",
            "last_phase",
            "collision_ok",
            "fast_mm",
            "slow_finger_mm",
            "connector_peak_mm_s",
            "peak_mm",
            "peak_deg",
        ):
            m["slowest_" + k] = last[k]
        for r in subset:
            m[f"p{pct(r):02d}"] = "Q" if yes(r, "qualified") else "T" if yes(r, "task") else r["reason"]
        report.append(m)
    for r in summary:
        print(
            r["percent"],
            r["n"],
            r["task"],
            r["qualified"],
            r["clean_speed_1"],
            round(r["median_reference_s"], 2),
            r["reasons"],
        )
    print("distinct", {k: sum(bool(r[k + "_max_pct"]) for r in report) for k in metrics})
    for m in report:
        print(
            m["candidate"],
            m["mass_g"],
            m["task_max_pct"],
            m["qualified_max_pct"],
            m["task_slower_failure_pct"] or "-",
            m["slowest_reason"],
            m["slowest_fast_mm"][:6],
        )
    if preview:
        return
    table("combined.csv", rows)
    table("thresholds_32.csv", report)
    table("by_speed.csv", summary)
    table("common_speeds.csv", [r for r in summary if r["common"]])
    save(
        OUT / "audit.json",
        dict(
            cases=len(report),
            trials=len(rows),
            same_A1_reference_hashes=200,
            frames=sum(int(r["frames"]) for r in rows),
            task_reversals=sum(bool(m["task_slower_failure_pct"]) for m in report),
            qualified_reversals=sum(bool(m["qualified_slower_failure_pct"]) for m in report),
            recovered={k: sum(bool(r[k + "_max_pct"]) for r in report) for k in metrics},
        ),
    )
    with (OUT / "matrix.md").open("w") as f:
        print("# 成功轉失敗 32 組的減速結果\n", file=f)
        print(
            "數字是相對原速的百分比。Q 代表 Task 成功且實測接近碰撞與腕速皆合格，"
            "T 代表僅 Task 成功，× 代表 Task 失敗，空白代表未測。最高速度僅限受測值。\n",
            file=f,
        )
        tests = sorted({pct(r) for r in rows}, reverse=True)
        print("| 抓姿 | g | Task 最高 | Q 最高 | " + " | ".join(map(str, tests)) + " |", file=f)
        print("|" + "---|" * (len(tests) + 4), file=f)
        for m in report:
            show = {"Q": "Q", "T": "T", None: " "}
            cells = [show.get(m.get(f"p{p:02d}"), "×") for p in tests]
            print(
                f"| {m['candidate']} | {m['mass_g']} | {m['task_max_pct'] or '—'} | {m['qualified_max_pct'] or '—'} | "
                + " | ".join(cells)
                + " |",
                file=f,
            )


if __name__ == "__main__":
    main("--preview" in sys.argv)
