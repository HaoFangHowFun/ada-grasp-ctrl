"""Paired and marginal estimates for Position and Load Adaptive closing speed."""

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Iterator

import numpy as np
from evaluation import csvfile, save
from measure import MOTION, key, stats
from position_records import D, OUT, load_all
from position_speed import GROUPS
from provenance import read, sha

FAMILIES = ("P100", "P200", "LA06")
COHORTS = ("attempted", "strict", "common9", "common3")
SETS = ("complete", "sensitivity")
CONTINUOUS = (
    "grasp_seconds squeeze_seconds closing_s episode_seconds pregrasp_N grasp_N squeeze_N end_N "
    "observed_last_squeeze_N observed_last100_N lift_N hold_N episode_N carry_N integral_Ns peak_N p95_N "
    "peak_contact_N penetration_mm limit_max_deg torque_pct"
).split() + MOTION
DIAGNOSTICS = (
    "grasp_penetration_mm squeeze_penetration_mm lift_penetration_mm hold_penetration_mm "
    "grasp_p95_N squeeze_p95_N lift_p95_N hold_p95_N over100_s command_excess_deg "
    "last100_N carry_Ns slip_events"
).split()
FLAGS = (
    "severe severe_clean new_severe high_peak high_contact collision joint_failure limit_any "
    "limit_5deg lift_entered hold_entered solver_degraded"
).split()


def classify(rows: list) -> dict:
    """Build one nine-way match using the full historical identity and strict outcomes."""
    matched = defaultdict(dict)
    for r in rows:
        k = key(r)
        assert r["group"] not in matched[k]
        matched[k][r["group"]] = r
    assert len(matched) == 200 and all(set(v) == set(GROUPS) for v in matched.values())
    assert len({k[:3] for k in matched}) == 200
    for k, group in matched.items():
        for label, r in group.items():
            family = r["family"]
            baseline = group[family + "x1"]
            assert r["ratio"] == (2.0 if family == "P200" else 1.0)
            if not r["reused"]:
                assert r["parent_fingerprint"] == baseline["fingerprint"]
            r.update(
                sensitivity=int(k[1:3] != ("jar_c0212", 600)),
                new_severe=int(r["severe"] and not baseline["severe"]),
                common9=int(all(v["v5_clean"] for v in group.values())),
                common3=int(all(group[family + "x" + str(s)]["v5_clean"] for s in (1, 2, 3))),
            )
    for label in GROUPS:
        block = [group[label] for group in matched.values()]
        for field, flag in [("peak_N", "high_peak"), ("peak_contact_N", "high_contact")]:
            q1, q3 = np.percentile([r[field] for r in block], [25, 75])
            fence = q3 + 1.5 * (q3 - q1)
            for r in block:
                r[field + "_fence"] = fence
                r[flag] = int(r[field] > fence)
    assert sum(r["sensitivity"] for r in rows) == 9 * 199
    return matched


def subsets(data: list) -> Iterator[tuple]:
    """Yield corresponding groups of matched conditions before selecting successes."""
    yield "overall", "all", data
    for i, field in [(0, "object"), (2, "mass_g")]:
        for value in sorted({k[i] for k, _ in data}):
            yield field, value, [(k, t) for k, t in data if k[i] == value]


def summary(rows: list) -> dict:
    """Use trial-weighted estimates and also pool full-episode force by elapsed seconds."""
    result = stats(rows, CONTINUOUS + DIAGNOSTICS)
    n = len(rows)
    result["success_pct"] = 100 * result["success"] / n if n else None
    result["pooled_N"] = sum(r["integral_Ns"] for r in rows) / sum(r["episode_seconds"] for r in rows) if n else None
    result["failures"] = dict(Counter(r["reason"] for r in rows if not r["v5_clean"]))
    for name in FLAGS:
        result[name] = sum(r[name] for r in rows)
    return result


def contrast(pairs: list, fields: list) -> dict:
    """Signed changes use only common observed endpoints, with a denominator per metric."""
    out = dict(n=len(pairs))
    for field in fields:
        both = [(x[field], y[field]) for x, y in pairs if x.get(field) is not None and y.get(field) is not None]
        out[field + "_n"] = len(both)
        if both:
            a, b = np.array(both).T
            diff = b - a
            out.update(
                {
                    field + "_before": a.mean(),
                    field + "_after": b.mean(),
                    field + "_delta": diff.mean(),
                    field + "_median_delta": np.median(diff),
                    field + "_increased": int((diff > 0).sum()),
                }
            )
    return out


def transitions(pairs: list) -> dict:
    """Account for both discordant directions, including degradation as non-success."""
    states = Counter((x["v5_clean"], y["v5_clean"]) for x, y in pairs)
    return dict(
        both=states[1, 1],
        neither=states[0, 0],
        gained=states[0, 1],
        lost=states[1, 0],
        delta_pp=100 * (states[0, 1] - states[1, 0]) / len(pairs),
    )


def effect(data: list, family: str, speed: int) -> dict:
    """Contrast the Position speed change with the LA06 speed change on the same conditions."""
    labels = [f"{c}x{s}" for c in (family, "LA06") for s in (1, speed)]
    out = dict(family=family, speed=speed, n=len(data))
    for field in ["v5_clean", "closing_s", "pre_mm", "pre_deg", "episode_N", "integral_Ns", "penetration_mm"]:
        values = [[t[g][field] for g in labels] for _, t in data if all(t[g][field] is not None for g in labels)]
        out[field + "_n"] = len(values)
        if values:
            p, q, a, b = np.array(values).T
            factor = 100 if field == "v5_clean" else 1
            out[field + "_position"] = (q - p).mean() * factor
            out[field + "_adaptive"] = (b - a).mean() * factor
            out[field + "_difference"] = ((q - p) - (b - a)).mean() * factor
    return out


def curves(rows: list) -> None:
    """Align 4 ms traces to episode start and Lift entry, without zero-padding early failures."""
    dest = OUT / "curves"
    dest.mkdir(exist_ok=True)
    for group in GROUPS:
        records = []
        for r in rows:
            if r["group"] == group:
                with np.load(OUT / r["trace_path"]) as z:
                    records.append((r, z["grip"], int(z["zero"])))
        for alignment in ("episode", "lift"):
            selected = [
                (r, f, zero if alignment == "lift" else 0)
                for r, f, zero in records
                if alignment == "episode" or zero >= 0
            ]
            start = max(z for _, _, z in selected)
            stop = max(len(f) - z for _, f, z in selected)
            matrix = np.full((len(selected), start + stop), np.nan)
            for i, (_, f, z) in enumerate(selected):
                matrix[i, start - z : start - z + len(f)] = f
            values = {"time_s": np.round(np.arange(-start, stop) * 0.004, 3)}
            for name in SETS:
                for cohort in COHORTS:
                    idx = [i for i, (r, _, _) in enumerate(selected) if include(r, name, cohort)]
                    data = matrix[idx]
                    count = np.isfinite(data).sum(0)
                    prefix = name + "_" + cohort
                    values[prefix + "_n"] = count
                    values[prefix + "_N"] = np.nansum(data, axis=0) / np.where(count, count, np.nan)
            np.savez_compressed(dest / f"{group}_{alignment}.npz", **values)
            csvfile(
                dest / f"{group}_{alignment}.csv",
                [{k: v[i] if np.isfinite(v[i]) else None for k, v in values.items()} for i in range(start + stop)],
            )


def include(row: dict, name: str, cohort: str) -> bool:
    """Filter only on the requested key, outcome or matched success subset."""
    return bool(
        (name == "complete" or row["sensitivity"])
        and (cohort == "attempted" or row["v5_clean" if cohort == "strict" else cohort])
    )


def analyze() -> None:
    """Publish both matched populations, including all 36 pairings in each."""
    rows = load_all()
    matched = classify(rows)
    raw_fields = (
        "id group family speed ratio key candidate mass_g original reset pre initial_sha256 fingerprint "
        "parent_fingerprint source plan path done_sha256 trace_path trace_sha256 reused"
    ).split()
    csvfile(OUT / "raw_index.csv", [{k: r[k] for k in raw_fields} for r in rows])
    csvfile(OUT / "trials.csv", rows)
    save(OUT / "trials.json", rows)
    for filename, flags in [
        ("severe", ["severe"]),
        ("new_severe", ["new_severe"]),
        ("severe_strict", ["severe_clean"]),
        ("abnormal_force", ["high_peak", "high_contact"]),
    ]:
        csvfile(OUT / (filename + ".csv"), [r for r in rows if any(r[f] for f in flags)])
    scores = []
    paired = []
    interactions = []
    outcomes = []
    for name in SETS:
        data = sorted((k, t) for k, t in matched.items() if name == "complete" or t["P100x1"]["sensitivity"])
        for split, value, subset in subsets(data):
            common = dict(analysis=name, split=split, value=value)
            for g in GROUPS:
                for cohort in COHORTS:
                    sample = [t[g] for _, t in subset if include(t[g], name, cohort)]
                    scores.append(dict(**common, cohort=cohort, group=g, **summary(sample)))
            for family in FAMILIES[:2]:
                for s in (2, 3):
                    for cohort in ("attempted", "common9"):
                        sample = [(k, t) for k, t in subset if include(t["P100x1"], name, cohort)]
                        interactions.append(dict(**common, cohort=cohort, **effect(sample, family, s)))
            for a, b in combinations(GROUPS, 2):
                pairs = [(t[a], t[b]) for _, t in subset]
                both = [(x, y) for x, y in pairs if x["v5_clean"] and y["v5_clean"]]
                if split == "overall":
                    for x, y in pairs:
                        outcomes.append(
                            dict(
                                analysis=name,
                                first=a,
                                second=b,
                                key=x["key"],
                                candidate=x["candidate"],
                                mass_g=x["mass_g"],
                                first_fingerprint=x["fingerprint"],
                                second_fingerprint=y["fingerprint"],
                                before=x["v5_clean"],
                                after=y["v5_clean"],
                                before_reason=x["reason"],
                                after_reason=y["reason"],
                                **{f + "_delta": y[f] - x[f] for f in CONTINUOUS if None not in (x.get(f), y.get(f))},
                            )
                        )
                for cohort, sample in [("attempted", pairs), ("pair_success", both)]:
                    paired.append(
                        dict(
                            **common,
                            first=a,
                            second=b,
                            cohort=cohort,
                            **(transitions(pairs) if cohort == "attempted" else {}),
                            **contrast(sample, CONTINUOUS),
                        )
                    )
        print(name, len(data), "pairs; common strict", sum(t["P100x1"]["common9"] for _, t in data), flush=True)
    csvfile(OUT / "paired_trials.csv", outcomes)
    for file, table in [("summary", scores), ("paired", paired), ("speed_effect", interactions)]:
        csvfile(OUT / (file + ".csv"), table)
        save(OUT / (file + ".json"), table)
        save(OUT / (file + "_overall.json"), [r for r in table if r["split"] == "overall"])
    curves(rows)
    save(
        OUT / "verification.json",
        dict(
            records=len(rows),
            fingerprints=len({r["fingerprint"] for r in rows}),
            reused=sum(r["reused"] for r in rows),
            new=sum(1 - r["reused"] for r in rows),
            position_solves=sum(r["command_solves"] for r in rows if r["family"] != "LA06"),
            max_force_reconstruction_error_N=max(r["recorder_error_N"] for r in rows),
            frames=sum(r["frames"] for r in rows),
            contacts=sum(r["contacts"] for r in rows),
            commands_per_position_phase=sorted(
                {round(r["grasp_seconds"] * 250) for r in rows if r["method"] == "position"}
            ),
            matrix=sha(D / "matrix.json"),
            source=read(D / "run_report.json")["source"],
            analysis=sha(Path(__file__)),
        ),
    )
    print("Published 1,800 records, paired differences and aligned forces", flush=True)


if __name__ == "__main__":
    analyze()
