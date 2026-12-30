"""Reproducibility bundle for the five-way comparison, excluding simulator binaries."""

from stats import (
    write,
    out,
    labels,
    groups,
    shallow,
    common,
    keys,
    records,
    get,
    cohort,
    values,
    mean,
    describe,
    sub,
    mass,
)
from collections import Counter
import numpy as np
import csv

for key in keys:
    assert set(records[key]) == set(labels)
    for g in groups:
        if key in common:
            assert len(records[key][g]["trace"]) == 404
            assert get(key, g, "air_H_deg") is not None and get(key, g, "hold_s") == 2
c = cohort(["C1", "C"])
speed = []
for p, scope in [(keys, "valid"), (c, "paired"), (cohort(["C1", "C"], "shallow"), "shallow")]:
    for g in ["C1", "C"]:
        for m in ["all", *mass]:
            u = sub(p, m)
            for v in records[c[0]][g]["m"]:
                speed.append(dict(scope=scope, group=g, mass=m, metric=v, **describe(values(u, g, v))))
write("cg_speed", speed)
write("controller_codes", [dict(code=g, label=v) for g, v in labels.items()])
write(
    "five_pairs",
    [dict(pair=k, common=int(k in common), shallow=int(k in shallow), cg_speed_pair=int(k in c)) for k in keys],
)
write(
    "observed_windows",
    [
        dict(
            pair=k,
            group=g,
            **{
                v: get(k, g, v)
                for v in [
                    "grasp_s",
                    "squeeze_s",
                    "squeeze_end_s",
                    "lift_s",
                    "lift_end_s",
                    "hold_s",
                    "hold_end_s",
                    "first_s",
                    "confirm_s",
                    "wait_s",
                    "duration",
                ]
            },
        )
        for k in keys
        for g in labels
    ],
)
write(
    "kpi",
    [
        dict(
            controller=labels[g],
            n=200,
            **{
                v: int(sum(values(keys, g, v)))
                for v in ["strict", "lift_ok", "hold_ok", "safe", "deep", "joint", "drop", "degraded"]
            },
            common_n=len(common),
            **{
                v: mean(common, g, v)
                for v in (
                    "carry_N total_N total_peak total_Ns pre_mm pre_deg air_H_mm air_H_deg air_rate duration"
                ).split()
            },
        )
        for g in groups
    ],
)
write(
    "patterns",
    [
        dict(pattern=x, n=n)
        for x, n in Counter("".join(str(get(k, g, "strict")) for g in groups) for k in keys).most_common()
    ],
)
for g in groups:
    print(
        g,
        [(k, get(k, g, "strict"), round(get(k, g, "depth"), 2)) for k in keys if get(k, g, "total_peak") > 100][:2],
        round(np.mean([mean(sub(common, m), g, "carry_N") for m in mass]), 3),
    )
for g in ["C1", "C"]:
    print(
        g,
        [
            (v, round(mean(c, g, v), 3))
            for v in [
                "pre_mm",
                "pre_deg",
                "squeeze_end_N",
                "pre_digits",
                "wait_s",
                "gate_fingers",
                "air_H_deg",
                "air_H_mm",
            ]
        ],
    )
for g in labels:
    p = [k for k in keys if get(k, g, "strict")]
    print(g, len(p), round(mean(p, g, "carry_N"), 3))
for filename, rows, expected in [("trials", 1000, 5), ("cg1", 200, 1)]:
    data = list(csv.DictReader(open(out / (filename + ".csv"))))
    assert len(data) == rows and len({(r["group"], r["pair"]) for r in data}) == rows
    assert set(Counter(r["pair"] for r in data).values()) == {expected}
