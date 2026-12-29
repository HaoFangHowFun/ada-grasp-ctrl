"""Matched carry diagnostics from archived physics and each controller decision."""

import csv
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import measure
from recorded import targets
from runner import case, completed, write
from provenance import read, sha
from decay_batch import A, B, D

measure.B = B
OUT = D / "analysis"
MASSES = [100, 400, 600, 800]
COHORTS = ["attempted", "paired", "sensitivity_attempted", "sensitivity_paired"]
PHASES = ["lift", "hold"]
WIN = "ideal load target actual S load_gap margin residual excess".split()
OTHER = (
    "inhand_mm inhand_deg final_mm final_deg peak_N penetration_mm slip_events carry_s "
    "S_end decay_s decay_steps eligible_s raises"
).split()


def save(name: str, rows: list) -> None:
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


@lru_cache(None)
def masks(key: str) -> tuple:
    return measure.masks(key)


def extract(p: Path, label: str) -> tuple:
    """Check recorded targets, opposition logic and S transitions, then integrate complete windows."""
    j = read(p / "case.json")
    trial = read(p / "trial.json")
    with np.load(p / "replay.npz") as z:
        t, ph, rec = z["time_s"], z["phase"], z["grip"]
        motion = measure.motion(z["object_q"], z["relative_palm"], ph)
    np.testing.assert_allclose(np.diff(t), 0.004, rtol=0, atol=1e-10)
    hand, obj = masks(j["key"])
    with np.load(p / "contacts.npz") as z:
        geom = z["geom"]
        keep = hand[geom].any(1) & obj[geom].any(1)
        assert (z["friction"] == [0.6, 0.6, 0.02, 0.0001, 0.0001]).all()
        ix = np.repeat(np.arange(len(t)), np.diff(z["offsets"]))[keep]
        force = np.bincount(ix, weights=z["wrench"][keep, 0].clip(min=0), minlength=len(t))
        depth = np.zeros(len(t))
        np.maximum.at(depth, ix, -1000 * z["dist"][keep])
    np.testing.assert_allclose(rec, force, atol=1e-6, rtol=0)
    carry = np.flatnonzero(np.isin(ph, PHASES))
    origin = t[carry[0] - 1] if carry.size else t[-1]
    events = np.array([e["time_s"] - origin for e in read(p / "events.json") if e["kind"] == "slip"])
    assert len(events) == trial["slip_events"]
    ds = [s["diagnostics"] for s in read(p / "mpc_episode.json")["steps"] if "load_ref" in s["diagnostics"]]
    actual_target = targets(p, t, ph)
    traces = {k: np.full(len(t), np.nan) for k in ["load", "target", "S", "decay", "eligible"]}
    s = 0.0
    reductions = []
    ticks = []
    for a in ds:
        when = a["time_s"]
        signal = bool(a["valid_events"])
        mode = a.get("decay_mode", "disabled")
        base = max(5, 1.2 * max(abs(a["hand_fz"]), a["memory"] or 0) / 0.6)
        eligible = False
        if label == "B":
            assert a["previous_slip_n"] == s and a["pre_update_target"] == base + s
            assert a["grip_ok"] == (a["current_sum_force"] >= base + s - 0.25)
            eligible = a["stable_s"] >= 0.5 - 1e-9
            assert eligible == a["decay_eligible"]
            if eligible:
                assert a["grip_ok"] and a["opposed"] and not signal
        new = min(20, s + 2) if signal else max(0, s - 0.5) if eligible else s
        assert new == a["slip_n"] and a["fmin"] == base + new and (new < s) == (mode == "decay")
        idx = np.flatnonzero((ph == a["phase"]) & (t > when + 1e-9) & (t <= when + 0.1 + 1e-9))
        if idx.size and new < s:
            reductions.append(when - origin)
        vals = [abs(a["hand_fz"]) / 0.6, a["fmin"], new, int(new < s), int(eligible)]
        for y, v in zip(traces.values(), vals):
            y[idx] = v
        ticks.append(
            dict(
                group=label,
                id=trial["id"],
                phase=a["phase"],
                time_from_lift=when - origin,
                observed_s=len(idx) * 0.004,
                force=a["current_sum_force"],
                load=vals[0],
                target=a["fmin"],
                previous_S=s,
                S=new,
                signal=int(signal),
                mode=mode,
                stable_s=a.get("stable_s"),
                grip_ok=a.get("grip_ok"),
                opposed=a.get("opposed"),
                memory=a["memory"],
            )
        )
        s = new
    for y in traces.values():
        assert np.isfinite(y[carry]).all()
    np.testing.assert_allclose(traces["target"][carry], actual_target[carry], rtol=0, atol=1e-9)
    r = {
        k: trial[k]
        for k in (
            "id",
            "key",
            "mass_g",
            "candidate",
            "fingerprint",
            "initial_sha256",
            "v5_clean",
            "status",
            "reason",
            "solver_degraded",
            "slip_events",
            "lift_frames",
            "hold_frames",
        )
    }
    r.update(
        group=label,
        **motion,
        peak_N=float(force.max()),
        penetration_mm=float(depth.max()),
        deep=int(depth.max() > 10),
        joint_limit=int("joint_limit" in str(trial["error"]) or "joint_limit" in trial["reason"]),
        carry_s=len(carry) * 0.004,
        S_end=s if ds else None,
        decay_steps=len(reductions),
        decay_s=float(traces["decay"][carry].sum() * 0.004),
        eligible_s=float(traces["eligible"][carry].sum() * 0.004),
        raises=sum(a["raised"] for a in ds),
        first_decay=reductions[0] if reductions else None,
        done_sha256=sha(p / "done.json"),
        path=str(p),
    )
    for phase, n in zip(PHASES, [1250, 500]):
        idx = np.flatnonzero(ph == phase)
        assert len(idx) == r[phase + "_frames"] <= n
        r[phase + "_decay_s"] = float(traces["decay"][idx].sum() * 0.004)
        if len(idx) != n:
            r.update({phase + "_" + k: None for k in WIN})
            continue
        assert np.all(np.diff(idx) == 1)
        win = idx[-125:]
        weights = t[win] - t[win - 1]
        assert abs(weights.sum() - 0.5) < 1e-9
        ideal = j["mass_g"] * 0.00981 / 0.6
        load, target, actual, slip = [
            float(np.average(y[win], weights=weights)) for y in (traces["load"], traces["target"], force, traces["S"])
        ]
        r.update(
            {
                phase + "_" + k: v
                for k, v in zip(
                    WIN,
                    [ideal, load, target, actual, slip, load - ideal, target - load, actual - target, actual - ideal],
                )
            }
        )
    series = dict(
        t=t[carry] - origin,
        actual=force[carry],
        events=events,
        reductions=np.array(reductions),
        depth=depth[carry],
        **{k: y[carry] for k, y in traces.items()},
    )
    np.savez_compressed(OUT / "traces" / (r["id"] + ".npz"), **series)
    return r, series, ticks


def pair(j: dict) -> tuple:
    """Pair by frozen identity and test equality through the first reduction."""
    p = case(D, j)
    q = A / "cases" / j["baseline_3x"] / (j["id"][:-1] + "C")
    assert completed(D, j)
    ja = read(q / "case.json")
    assert all(
        ja[k] == j[k]
        for k in (
            "model",
            "reset",
            "pre",
            "candidate",
            "mass_g",
            "initial_sha256",
            "plan",
            "original",
            "settings",
            "config",
            "gains",
            "closing",
            "control",
            "exp",
            "seed",
        )
    )
    a, ta, ca = extract(q, "A")
    b, tb, cb = extract(p, "B")
    cut = b["first_decay"]
    with np.load(p / "replay.npz") as y, np.load(q / "replay.npz") as z:
        n = len(y["time_s"]) if cut is None else int(np.flatnonzero(y["phase"] == "lift")[0] + round(cut / 0.004))
        if cut is None:
            assert n == len(z["time_s"])
        for k in ("qpos", "object_q", "grip", "command"):
            np.testing.assert_array_equal(y[k][:n], z[k][:n])
    for x, tr in [(a, ta), (b, tb)]:
        x.update(
            pair=j["candidate"] + "_" + str(j["mass_g"]),
            paired=int(a["v5_clean"] and b["v5_clean"]),
            transition=b["v5_clean"] - a["v5_clean"],
            sensitivity=int(j["id"] != "jar_c0212_600_B"),
            paired_cut=cut,
            prefix_frames=n,
        )
        if cut is not None:
            ev = tr["events"]
            later = ev[ev > cut + 1e-9]
            cuts = tb["reductions"]
            follow = cuts[cuts + 0.5 <= x["carry_s"] + 1e-9]
            hits = sum(bool(((ev > u + 1e-9) & (ev <= u + 0.5 + 1e-9)).any()) for u in follow)
            x.update(
                before=int(len(ev) - len(later)),
                after=int(len(later)),
                after_s=max(0, x["carry_s"] - cut),
                renewed=int(later.size > 0),
                latency=float(later[0] - cut) if later.size else None,
                within_half=int((later <= cut + 0.5 + 1e-9).any()) if x["carry_s"] >= cut + 0.5 - 1e-9 else None,
                followed=len(follow),
                hits=hits,
                any_half=int(hits > 0) if len(follow) else None,
            )
    return a, b, ca + cb


def cohort(rows: list, c: str, m: int = 0, g: str = "") -> list:
    return [
        x
        for x in rows
        if (not m or x["mass_g"] == m)
        and (not g or x["group"] == g)
        and ("sensitivity" not in c or x["sensitivity"])
        and ("paired" not in c or x["paired"])
    ]


def values(rows: list, k: str) -> np.ndarray:
    return np.array([x[k] for x in rows if x.get(k) is not None])


def stats(y: np.ndarray) -> dict:
    if not len(y):
        return dict(n=0)
    return dict(
        n=len(y),
        mean=float(y.mean()),
        median=float(np.median(y)),
        p95=float(np.percentile(y, 95)),
        maximum=float(y.max()),
        total=float(y.sum()),
    )


def summarize(rows: list) -> None:
    data, results, recurrence = [], [], []
    for c in COHORTS:
        for m in [0, *MASSES]:
            a, b = [cohort(rows, c, m, g) for g in "AB"]
            assert len(a) == len(b) and all(i["pair"] == j["pair"] for i, j in zip(a, b))
            info = dict(cohort=c, mass_g=m or "all")
            results.append(
                dict(
                    **info,
                    n=len(a),
                    A=sum(x["v5_clean"] for x in a),
                    B=sum(x["v5_clean"] for x in b),
                    gains=sum(x["transition"] == 1 for x in b),
                    losses=sum(x["transition"] == -1 for x in b),
                    both=sum(x["paired"] for x in b),
                )
            )
            for g, r in zip("AB", (a, b)):
                selected = [x for x in r if x["paired_cut"] is not None]
                recurrence.append(
                    dict(
                        **info,
                        group=g,
                        n=len(r),
                        exposed=len(selected),
                        **{
                            k: int(values(r, k).sum())
                            for k in [
                                "solver_degraded",
                                "joint_limit",
                                "deep",
                                "slip_events",
                                "before",
                                "after",
                                "renewed",
                                "within_half",
                                "followed",
                                "hits",
                                "decay_steps",
                                "any_half",
                            ]
                        },
                        first_n=len(values(r, "within_half")),
                        any_n=len(values(r, "any_half")),
                        decay_s=float(sum(values(r, "decay_s"))),
                        after_s=float(sum(values(r, "after_s"))),
                    )
                )
            for k in (
                OTHER
                + ["lift_decay_s", "hold_decay_s", "before", "after", "latency"]
                + [p + "_" + v for p in PHASES for v in WIN]
            ):
                diff = np.array([j[k] - i[k] for i, j in zip(a, b) if i.get(k) is not None and j.get(k) is not None])
                for g, y in [("A", values(a, k)), ("B", values(b, k)), ("B-A", diff)]:
                    data.append(dict(**info, group=g, metric=k, **stats(y)))
    save("summary", data)
    save("success", results)
    save("recurrence", recurrence)


if __name__ == "__main__":
    (OUT / "traces").mkdir(exist_ok=True, parents=True)
    jobs = read(D / "matrix.json")
    preview = "--preview" in sys.argv
    if preview:
        jobs = [j for j in jobs if (case(D, j) / "done.json").is_file()][:8]
    records, decisions = [], []
    with Pool(4) as pool:
        for a, b, ticks in pool.imap(pair, jobs):
            records.extend([a, b])
            decisions.extend(ticks)
    if not preview:
        assert len(records) == 400 and sum(r["v5_clean"] for r in records[::2]) == 167
        write(OUT / "records.json", records)
        save("trials", records)
        save("decisions", decisions)
        save("transitions", [x for x in records if x["transition"]])
        summarize(records)
    print("Verified trials and decisions", len(records), len(decisions))
