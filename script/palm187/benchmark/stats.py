"""One vote per condition. Comparison populations defined before aggregation."""

import os
import csv
import json
from pathlib import Path
from itertools import combinations
from collections import Counter
import numpy as np
from scipy.stats import binomtest

out = Path(
    os.environ.get("PALM187_ANALYSIS_DIR", Path(__file__).resolve().parents[3] / "output/five_benchmark_01/analysis")
)
groups = ["P", "P2", "C", "A", "F"]
names = ["Position", "Position 2×", "CoorGrasp", "Adaptive", "Adaptive + Fix Hold"]
labels = dict(zip(groups + ["C1"], names + ["CoorGrasp 1×"]))
mass = [100, 400, 600, 800]
records = {}
for path in sorted((out / "cache").glob("*.json")):
    rows = json.loads(path.read_text())["rows"]
    records[path.stem] = {r["info"]["group"]: r for r in rows}
assert len(records) == 200 and all(set(r) == set(labels) for r in records.values())
keys = sorted(records)
objects = sorted(set(records[k]["P"]["info"]["obj"] for k in keys))


def write(name, rows):
    with (out / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def get(k, g, v):
    return records[k][g]["m"].get(v)


def cohort(gs, scope="common", pool=keys):
    return [
        k
        for k in pool
        if all((scope == "valid" or get(k, g, "strict")) and (scope != "shallow" or not get(k, g, "deep")) for g in gs)
    ]


def sub(pool, level):
    return [
        k for k in pool if level == "all" or level in [records[k]["P"]["info"]["mass"], records[k]["P"]["info"]["obj"]]
    ]


def values(pool, g, v):
    return np.array([get(k, g, v) for k in pool if get(k, g, v) is not None], float)


def mean(pool, g, v):
    x = values(pool, g, v)
    return np.mean(x) if len(x) else np.nan


def describe(x):
    return (
        dict(
            n=len(x),
            mean=np.mean(x),
            median=np.median(x),
            sd=np.std(x, ddof=1) if len(x) > 1 else None,
            p95=np.percentile(x, 95),
        )
        if len(x)
        else dict(n=0)
    )


def pooled(pool, g):
    return [u for k in pool for u in records[k][g]["commands"]]


common = cohort(groups)
shallow = cohort(groups, "shallow")
allmetrics = sorted(set(v for k in keys for g in labels for v in records[k][g]["m"]))
if __name__ == "__main__":

    def line(p, g, cols):
        print(g, len(p), " ".join(f"{mean(p, g, v):.3f}" for v in cols.split()))

    totals = []
    fails = []
    agg = []
    pairs = []
    diff = []
    patterns = []
    timing = []
    for k in keys:
        patterns.append(
            dict(
                pair=k,
                pattern="".join(str(get(k, g, "strict")) for g in groups),
                common=int(k in common),
                shallow=int(k in shallow),
                **{g: records[k][g]["info"]["reason"] for g in labels},
            )
        )
    write("outcomes", patterns)
    print("patterns", Counter(r["pattern"] for r in patterns))
    for g in labels:
        c = Counter(records[k][g]["info"]["reason"] for k in keys)
        print(g, c)
        for reason, n in c.items():
            fails.append(dict(group=g, reason=reason, n=n))
        for level in ["all", *mass, *objects]:
            pool = sub(keys, level)

            def count(v):
                return int(sum(values(pool, g, v)))

            totals.append(
                dict(
                    group=g,
                    level=level,
                    n=len(pool),
                    **{
                        v: count(v)
                        for v in (
                            "strict lift_ok hold_ok confirmed entered safe deep collision "
                            "joint any_joint loss drop degraded peak100"
                        ).split()
                    },
                    max_N=max(values(pool, g, "total_peak")),
                    max_mm=max(values(pool, g, "depth")),
                )
            )
        for scope in ["valid", "common", "shallow"] if g != "C1" else ["valid"]:
            p = cohort(groups if g != "C1" else ["C1", "C"], scope)
            for level in ["all", *mass]:
                u = sub(p, level)
                for v in allmetrics:
                    agg.append(dict(scope=scope, group=g, level=level, metric=v, **describe(values(u, g, v))))
                timing.append(dict(scope=scope, group=g, level=level, **describe(pooled(u, g))))
    write("rates", totals)
    write("failures", fails)
    write("summary", agg)
    write("solve_times", timing)
    for a, b in [*combinations(groups, 2), ("C1", "C")]:
        for exclude in (0, 1):
            u = [k for k in keys if not exclude or not any(get(k, g, "deep") for g in [a, b])]
            c = Counter(str(get(k, a, "strict")) + str(get(k, b, "strict")) for k in u)
            p = cohort([a, b], pool=u)
            pairs.append(
                dict(
                    left=a,
                    right=b,
                    exclude_deep=exclude,
                    n=len(u),
                    both=len(p),
                    only_left=c["10"],
                    only_right=c["01"],
                    neither=c["00"],
                    p_exact=binomtest(c["01"], c["01"] + c["10"]).pvalue if c["01"] + c["10"] else 1,
                )
            )
            for v in allmetrics:
                z = [k for k in p if all(get(k, g, v) is not None for g in (a, b))]
                if not z:
                    continue
                x, y = values(z, a, v), values(z, b, v)
                diff.append(
                    dict(
                        left=a,
                        right=b,
                        exclude_deep=exclude,
                        metric=v,
                        left_mean=x.mean(),
                        right_mean=y.mean(),
                        right_lower=sum(y < x),
                        right_higher=sum(y > x),
                        **describe(y - x),
                    )
                )
    write("paired_success", pairs)
    write("paired_deltas", diff)
    traces = []
    for g in groups:
        y = np.array([records[k][g]["trace"] for k in common])
        assert y.shape == (len(common), 404)
        for i, col in enumerate(y.T):
            traces.append(
                dict(
                    group=g,
                    stage=["Grasp", "Squeeze", "Lift", "Hold"][i // 101],
                    percent=i % 101,
                    p10=np.percentile(col, 10),
                    p90=np.percentile(col, 90),
                    **describe(col),
                )
            )
    write("curves", traces)
    for p in [common, shallow]:
        print("common", len(p), [len(sub(p, x)) for x in mass])
        for g in groups:
            line(p, g, "carry_N total_Ns total_peak pre_mm pre_deg air_H_mm air_H_deg air_rate duration")
    for g in ("C1", "C"):
        for p in [keys, cohort(["C1", "C"])]:
            line(p, g, "wait_s squeeze_s pre_N pre_digits gate_fingers gate_target carry_N total_Ns duration")
