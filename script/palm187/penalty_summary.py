"""Audit aligned conditions and export paired and unpaired comparisons without reclassification."""

import csv
from collections import Counter
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from penalty_batch import OLD
from penalty_metrics import (
    GROUPS,
    MASSES,
    PHASES,
    TERMS,
    WINDOW,
    METRICS,
    PHASEMET,
    OUT,
    records,
    basepath,
    read,
    csvfile,
)

WIN = WINDOW + "load_gap margin excess".split()
ALL = (
    METRICS
    + "decay_steps raises pre_events post_events renewed any_half grip_loss digit_loss opening_loss".split()
    + [
        ph + "_" + k
        for ph in PHASES
        for k in WIN + PHASEMET + ["obj_" + t for t in TERMS + ["total"] + [t + "_raw" for t in TERMS if t != "arm"]]
    ]
)
COUNTS = (
    "v5_clean deep severe_clean high_peak joint_limit solver_degraded rejected_all rejected_command "
    "grip_loss opening_loss digit_loss decayed renewed first_half any_half renewed_steps "
    "followed_steps lost_after_decay opposition_lost_after_decay unload renewed_unload lost_unload"
).split()


def compare():
    old = {r["id"]: r for r in csv.DictReader((OLD / "analysis/trials.csv").open())}
    rows = []
    paths = []
    for g, p, j in records():
        path = basepath(g, p)
        r = read(path.with_suffix(".json"))
        assert r["fingerprint"] == j["fingerprint"]
        if g in "AB":
            q = old[r["id"]]
            for k in ["v5_clean", "peak_N", "penetration_mm", "inhand_mm", "inhand_deg"] + [
                ph + "_" + x for ph in PHASES for x in ("target", "actual", "load", "S")
            ]:
                assert str(r[k]) == q[k] if r[k] is not None else q[k] == ""
        rows.append(r)
        paths.append(path.with_suffix(".csv"))
    assert len(rows) == len({r["fingerprint"] for r in rows}) == 1000
    lookup = {(r["group"], r["pair"]): r for r in rows}
    ids = sorted(set(r["pair"] for r in rows))
    assert len(ids) == 200
    for i in ids:
        z = [lookup[g, i] for g in GROUPS]
        assert len({a["initial_sha256"] for a in z}) == 1
        reference = None
        for r in z:
            r["common"] = int(all(x["v5_clean"] for x in z))
            with np.load(Path(r["path"]) / "replay.npz") as f:
                n = np.flatnonzero(f["phase"] == "lift")[0]
                prefix = [f[k][:n] for k in ["qpos", "command", "grip", "object_q"]]
            if reference is None:
                reference = prefix
            assert all(np.array_equal(a, b) for a, b in zip(prefix, reference))
    for g in GROUPS:
        z = [r for r in rows if r["group"] == g]
        q1, q3 = np.percentile([r["peak_N"] for r in z], [25, 75])
        for r in z:
            r["fence_N"] = q3 + 1.5 * (q3 - q1)
            r["high_peak"] = int(r["peak_N"] > r["fence_N"])
    columns = {}
    for path in paths:
        with path.open() as f:
            columns.update(dict.fromkeys(next(csv.reader(f))))
    contrasts = []
    error = 0
    with (OUT / "decisions.csv").open("w") as f:
        writer = csv.DictWriter(f, list(columns))
        writer.writeheader()
        for path, r in zip(paths, rows):
            with path.open() as file:
                ticks = list(csv.DictReader(file))
            writer.writerows(ticks)
            with np.load(path.with_suffix(".npz")) as tr:
                force, t, events = tr["actual"], tr["t"], tr["events"]
            r["unload"] = 0
            for x in ticks:
                if x.get("reconstruction_error"):
                    error = max(error, abs(float(x["reconstruction_error"])))
                if x["accepted"] != "1" or not float(x["observed_s"]):
                    continue
                gap = float(x["candidate_N"]) - float(x["target"])
                if x.get("posture_slope") and gap > 0:
                    contrasts.append(
                        dict(
                            group=r["group"],
                            pair=r["pair"],
                            common=r["common"],
                            sensitivity=r["sensitivity"],
                            gap=gap,
                            post=float(x["posture_slope"]),
                            relief=-float(x["excess_slope"]),
                        )
                    )
                end = float(x["time_from_lift"]) + float(x["observed_s"])
                if (
                    x.get("opening") == "1"
                    and not r["unload"]
                    and float(x["observed_s"]) >= 0.09999
                    and float(x["force"]) - force[round(end * 250) - 1] >= 0.25
                ):
                    r.update(
                        unload=1,
                        unload_end=end,
                        renewed_unload=int((events > end + 1e-8).any()),
                        lost_unload=int((force[t > end + 1e-8] <= 0).any()),
                    )
    print(
        "Verified 400 old classifications and measures, 200 sets of identical pre-Lift states, max objective error",
        error,
    )
    conflict = []
    for sens in [0, 1]:
        for common in [0, 1]:
            for g in GROUPS:
                a = [x for x in contrasts if x["group"] == g and x["sensitivity"] >= sens and x["common"] >= common]
                for threshold in [0, 0.25]:
                    z = [x for x in a if x["gap"] > threshold]
                    conflict.append(
                        dict(
                            exclude=sens,
                            common=common,
                            group=g,
                            above_N=threshold,
                            ticks=len(z),
                            opposed=sum(x["post"] > 0 for x in z),
                            stronger=sum(x["post"] > x["relief"] for x in z) if g in "CDE" else None,
                            median_post=np.median([x["post"] for x in z]) if z else None,
                            median_relief=np.median([x["relief"] for x in z]) if z else None,
                        )
                    )
    csvfile(OUT / "posture.csv", conflict)
    csvfile(OUT / "trials.csv", rows)
    csvfile(OUT / "flags.csv", [r for r in rows if r["high_peak"] or r["deep"]])
    csvfile(OUT / "jars.csv", [r for r in rows if r["pair"] in ["jar_c0212_600", "jar_c0241_800"]])
    return rows, lookup, ids


def stats(vals):
    if not vals:
        return dict(n=0)
    median, p95 = np.percentile(vals, [50, 95])
    return dict(n=len(vals), mean=np.mean(vals), median=median, p95=p95, maximum=max(vals))


def cluster_test(ab):
    """Exact sign permutation of success-count changes by grasp, keeping masses together."""
    net = Counter()
    for x, y in ab:
        net[x["candidate"]] += y["v5_clean"] - x["v5_clean"]
    assert len(net) == 50
    dist = Counter({0: 1})
    for d in net.values():
        nxt = Counter()
        for v, count in dist.items():
            nxt[v + d] += count
            nxt[v - d] += count
        dist = nxt
    return sum(c for v, c in dist.items() if abs(v) >= abs(sum(net.values()))) / 2 ** len(net)


def jar_prefixes(lookup):
    """Same times up to the shortest recorded trajectory, independent of final windows."""
    data = []
    for pair in ["jar_c0212_600", "jar_c0241_800"]:
        traces = {}
        for g in GROUPS:
            with np.load(OUT / "cache" / g / (lookup[g, pair]["id"] + ".npz")) as f:
                traces[g] = {k: f[k] for k in ("actual", "predicted", "target", "depth")}
        n = min(len(x["actual"]) for x in traces.values())
        common = np.all([np.isfinite(x["predicted"][:n]) for x in traces.values()], axis=0)
        for g, x in traces.items():
            row = dict(pair=pair, group=g, seconds=n * 0.004, steps=n, common_steps=int(common.sum()))
            for k, v in x.items():
                row[k + "_mean"] = np.mean(v[:n][common])
                row[k + "_max"] = np.max(v[:n][common])
            data.append(row)
    csvfile(OUT / "jar_prefix.csv", data)


def tables(rows, lookup, ids):
    jar_prefixes(lookup)
    success, summary, matched, changes, detail = [], [], [], [], []
    for cut in [0, 1]:
        pairs = [i for i in ids if lookup["A", i]["sensitivity"] >= cut]
        assert len(pairs) == 200 - cut
        for a, b in combinations(GROUPS, 2):
            ab = [(lookup[a, i], lookup[b, i]) for i in pairs]
            wins = sum(y["v5_clean"] > x["v5_clean"] for x, y in ab)
            losses = sum(y["v5_clean"] < x["v5_clean"] for x, y in ab)
            both = [(x, y) for x, y in ab if x["v5_clean"] and y["v5_clean"]]
            tag = dict(exclude=cut, reference=a, comparison=b)
            changes.append(
                dict(
                    **tag,
                    n=len(ab),
                    gain=wins,
                    loss=losses,
                    both=len(both),
                    neither=len(ab) - len(both) - wins - losses,
                    p_grasp=cluster_test(ab),
                    p_exact=binomtest(wins, wins + losses).pvalue if wins + losses else 1,
                )
            )
            for x, y in ab:
                detail.append(
                    dict(
                        **tag,
                        pair=x["pair"],
                        change=y["v5_clean"] - x["v5_clean"],
                        ref_reason=x["reason"],
                        other_reason=y["reason"],
                    )
                )
            for name, selection in [
                ("attempted", ab),
                ("paired_success", both),
                ("common", [(x, y) for x, y in both if x["common"]]),
            ]:
                for k in ALL:
                    v = [(x[k], y[k]) for x, y in selection if x.get(k) is not None and y.get(k) is not None]
                    if not v:
                        continue
                    left, r = np.array(v).T
                    matched.append(
                        dict(
                            **tag,
                            cohort=name,
                            metric=k,
                            ref_mean=left.mean(),
                            other_mean=r.mean(),
                            **stats(list(r - left)),
                        )
                    )
        for g in GROUPS:
            z = [lookup[g, i] for i in pairs]
            strata = [("all", "all", z)] + [
                (s, v, [r for r in z if r[s] == v])
                for s, values in [("mass_g", MASSES), ("key", sorted({r["key"] for r in z}))]
                for v in values
            ]
            for s, v, group in strata:
                tag = dict(exclude=cut, group=g, stratum=s, value=v)
                counts = {k: sum(r.get(k, 0) for r in group) for k in COUNTS}
                success.append(
                    dict(
                        **tag,
                        n=len(group),
                        **counts,
                        rate=counts["v5_clean"] / len(group),
                        lift=sum(r["lift_actual"] is not None for r in group),
                        hold=sum(r["hold_actual"] is not None for r in group),
                        followup=sum("first_half" in r for r in group),
                        n_rejected=sum(r["rejected_all"] > 0 for r in group),
                    )
                )
                if s == "key":
                    continue
                for cohort, subset in [
                    ("attempted", group),
                    ("strict", [r for r in group if r["v5_clean"]]),
                    ("common", [r for r in group if r["common"]]),
                ] + [(ph + "_complete", [r for r in group if r[ph + "_actual"] is not None]) for ph in PHASES]:
                    for k in ALL:
                        if cohort.endswith("_complete") and not k.startswith(cohort[:4]):
                            continue
                        summary.append(
                            dict(
                                **tag,
                                cohort=cohort,
                                total=len(subset),
                                metric=k,
                                **stats([r[k] for r in subset if r.get(k) is not None]),
                            )
                        )
    for name, table in [
        ("success", success),
        ("summary", summary),
        ("paired", matched),
        ("transitions", changes),
        ("identifiers", detail),
    ]:
        csvfile(OUT / (name + ".csv"), table)


if __name__ == "__main__":
    tables(*compare())
