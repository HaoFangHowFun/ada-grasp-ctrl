"""Reduce verified physics samples without reconstructing targets for open-loop CG."""

import sys
from multiprocessing import Pool
from collections import Counter
import numpy as np
import measure
from freeze import B, D, KEYS, GRID
from experiment import pair, root, source
from check import audit
from provenance import read
from runner import case, digest
from evaluation import csvfile, save
from recorded import targets
from search import next_points

measure.B = B
TIMES = ["off", "lift", "hold"]


def extract(j: dict) -> dict:
    """Use phase-local zero-order hold and strictly complete time windows."""
    p = case(root(j), j)
    info = audit(j)
    is_a = j["method"] == "load_adaptive"
    raw = read(p / "trial.json")
    g = j["mass_g"]
    r = dict(
        pair=pair(j),
        object=j["key"],
        candidate=j["candidate"],
        mass_g=g,
        strategy="A" if is_a else "CG",
        set_N=None if is_a else int(info["threshold_N"]),
        path=str(p),
        fingerprint=j["fingerprint"],
        initial_sha256=j["initial_sha256"],
        reset=j["reset"],
        pre=j["pre"],
        model=j["model"],
        plan=j["plan"],
        archived=int(is_a and g != 200),
        **info,
    )
    r.update(
        {
            k: raw[k]
            for k in [
                "v5_clean",
                "reason",
                "error",
                "status",
                "lift_frames",
                "hold_frames",
                "lift_ok",
                "hold_ok",
                "grip_loss",
                "drop_after_30mm",
                "solver_degraded",
                "rejected_all",
                "slip_events",
            ]
        }
    )
    r.update(
        lift_fraction=r["lift_frames"] / 1250,
        hold_fraction=r["hold_frames"] / 500,
        drop=int(raw["reason"] in ("drop", "drop_after_liftoff") or raw["drop_after_30mm"]),
        collision=int("collision" in raw["reason"]),
        joint_limit=int("joint_limit" in raw["reason"]),
        lift_only=int(bool(r["lift_ok"] and not r["v5_clean"])),
    )
    with np.load(p / "replay.npz") as z:
        t, ph, grip, table = z["time_s"], z["phase"], z["grip"], z["table_contacts"]
        cmd = z["command"]
    np.testing.assert_allclose(np.diff(t), 0.004, rtol=0, atol=1e-10)
    with np.load(p / "contacts.npz") as c:
        h, o = measure.masks(j["key"])
        idx = h[c["geom"]].any(1) & o[c["geom"]].any(1)
        frames = np.repeat(np.arange(len(t)), np.diff(c["offsets"]))[idx]
        measured = np.bincount(frames, weights=np.maximum(0, c["wrench"][idx, 0]), minlength=len(t))
        np.testing.assert_allclose(measured, grip, atol=1e-6, rtol=0)
        r["depth_mm"] = float(np.max(-1000 * c["dist"][idx], initial=0.0))
    r["deep"] = int(r["depth_mm"] > 10)
    r["peak_N"] = float(measured.max())
    lift, hold = [np.flatnonzero(ph == phase) for phase in ["lift", "hold"]]
    assert (len(lift), len(hold)) == (r["lift_frames"], r["hold_frames"])
    demand = targets(p, t, ph) if is_a else None
    off = np.array([], dtype=int)
    if lift.size:
        start = t[lift[0] - 1]
        spans = np.r_[lift, hold]
        free = (table[spans] == 0).astype(int)
        if len(free) >= 25:
            hits = np.flatnonzero(np.convolve(free, np.ones(25, dtype=int), "valid") == 25)
            if hits.size:
                off = spans[hits[:1]]
                r["off_s"] = float(t[off[0]] - start)
        r["carry_peak_N"] = float(measured[spans].max())
        r["lift_observed_peak_N"] = float(measured[lift].max())
        if not is_a:
            arm = read(D / "arms" / (pair(j) + ".json"))
            for phase, frames in [("lift", lift), ("hold", hold)]:
                ref = np.array(arm[phase]["waypoints"])
                if phase == "lift":
                    n = len(frames) // 25
                    np.testing.assert_allclose(cmd[frames[24::25], 28:34], ref[:n], atol=1e-9, rtol=0)
                elif len(frames):
                    np.testing.assert_allclose(
                        cmd[frames, 28:34], np.tile(ref[-1], (len(frames), 1)), atol=1e-9, rtol=0
                    )
    for name, indices, n in [("off", off, 1), ("lift", lift, 1250), ("hold", hold, 500), ("full", lift, 1250)]:
        r[name + "_force"] = None
        if is_a:
            r[name + "_target"] = None
        if len(indices) != n:
            continue
        win = indices if name in ("off", "full") else indices[-125:]
        weights = t[win] - t[win - 1]
        r[name + "_force"] = float(np.average(measured[win], weights=weights))
        if is_a:
            assert np.isfinite(demand[win]).all()
            r[name + "_target"] = float(np.average(demand[win], weights=weights))
    r["lift_peak_N"] = r.get("lift_observed_peak_N") if len(lift) == 1250 else None
    return r


def match(rows: list) -> list:
    """Keep all conditions, including A-only, CG-only and neither."""
    pairs = []
    for key in KEYS:
        for g, grid in GRID.items():
            items = [r for r in rows if r["object"] == key and r["mass_g"] == g]
            for field in ("initial_sha256", "reset", "model", "plan", "pre", "pair"):
                assert len({x[field] for x in items}) == 1
            (a,) = [r for r in items if r["strategy"] == "A"]
            cg = {r["set_N"]: r for r in items if r["strategy"] == "CG"}
            assert len(cg) + 1 == len(items) and set(grid) <= cg.keys()
            success = sorted(t for t, r in cg.items() if r["v5_clean"])
            assert not next_points(grid, {t: r["v5_clean"] for t, r in cg.items()})
            low = min(success, default=None)
            prior = max([t for t in cg if low and t < low], default=None)
            assert not prior or (prior == low - 1 and not cg[prior]["v5_clean"])
            c = cg.get(low, {})
            state = ("both" if success else "A_only") if a["v5_clean"] else ("CG_only" if success else "neither")
            missed = sorted(set(range(min(cg), max(cg) + 1)) - cg.keys())
            nonmono = bool(low and any(t > low and not r["v5_clean"] for t, r in cg.items()))
            z = dict(
                pair=a["pair"],
                object=key,
                candidate=a["candidate"],
                mass_g=g,
                state=state,
                A_reason=a["reason"],
                A_ok=a["v5_clean"],
                T_min=low,
                adjacent_lower=prior,
                lower_reason=cg[prior]["reason"] if prior else None,
                CG_endpoint_N=c.get("endpoint_N"),
                CG_gate_N=c.get("measured_gate_N"),
                CG_reached=c.get("reached"),
                CG_endpoint_stage=c.get("endpoint_stage"),
                CG_min_stage2=min((t for t in success if cg[t]["endpoint_stage"] == 2), default=None),
                tested=sorted(cg),
                success=success,
                nonmonotone=nonmono,
                untested_inside=missed,
                failures=dict(Counter(r["reason"] for r in cg.values() if not r["v5_clean"])),
                A_fingerprint=a["fingerprint"],
                CG_fingerprint=c.get("fingerprint"),
                initial_sha256=a["initial_sha256"],
            )
            for prefix, item in [("A", a), ("CG", c)]:
                for field in [
                    "depth_mm",
                    "off_s",
                    "full_force",
                    "lift_peak_N",
                    "peak_N",
                    "carry_peak_N",
                    "off_force",
                    "lift_force",
                    "hold_force",
                ]:
                    z[prefix + "_" + field] = item.get(field)
            z["valid"] = bool(
                state == "both" and all(a[k + "_target"] is not None and c[k + "_force"] is not None for k in TIMES)
            )
            z["deep"] = bool(c and (a["deep"] or c["deep"]))
            for k in TIMES:
                target = a[k + "_target"]
                z["A_" + k + "_target"] = target
                if z["valid"]:
                    z[k + "_delta"] = target - low
                    z[k + "_eta"] = target / low
                    z[k + "_force_delta"] = a[k + "_force"] - c[k + "_force"]
            if z["valid"]:
                for f in ["full_force", "lift_peak_N", "peak_N"]:
                    z[f + "_delta"] = a[f] - c[f]
            pairs.append(z)
    return pairs


def stats(pairs: list) -> list:
    """Report paired medians, absolute differences and empirical linear quartiles."""
    out = []
    for mode in ["all", "no_deep"]:
        for kind, name in [("overall", "all")] + [("mass_g", k) for k in GRID] + [("object", k) for k in KEYS]:
            z = [
                p
                for p in pairs
                if p["valid"] and (mode == "all" or not p["deep"]) and (kind == "overall" or p[kind] == name)
            ]
            for phase in TIMES:
                s = dict(mode=mode, kind=kind, name=name, phase=phase, n=len(z))
                if z:
                    for k in ["delta", "eta", "force_delta"]:
                        x = np.array([p[phase + "_" + k] for p in z])
                        q = np.percentile(x, [25, 50, 75])
                        s.update(
                            {
                                k: q[1],
                                k + "_q1": q[0],
                                k + "_q3": q[2],
                                k + "_iqr": q[2] - q[0],
                                k + "_abs": np.median(abs(x)),
                            }
                        )
                    for k in ["full_force_delta", "lift_peak_N_delta", "peak_N_delta"]:
                        s[k] = np.median([p[k] for p in z])
                    for fn in (min, max):
                        item = fn(z, key=lambda p: p[phase + "_delta"])
                        s[fn.__name__ + "_id"] = item["pair"]
                        s[fn.__name__ + "_delta"] = item[phase + "_delta"]
                out.append(s)
    return out


def main() -> None:
    partial = "test" in sys.argv
    jobs = read(D / ("wave_0.json" if partial else "matrix.json"))
    if partial:
        jobs = [j for j in jobs if (case(root(j), j) / "done.json").exists()][:12]
    assert digest(source()) == read(D / "run_manifest.yaml")["source"]
    with Pool(5) as pool:
        rows = pool.map(extract, jobs)
    if partial:
        print("checked", len(rows))
        return
    for r in rows:
        r["sweep"] = "A" if r["strategy"] == "A" else "coarse" if r["set_N"] in GRID[r["mass_g"]] else "fine"
    assert len(rows) == len({r["fingerprint"] for r in rows}) == len({r["id"] for r in rows})
    assert sum(r["sweep"] == "coarse" for r in rows) == 125
    assert sum(r["strategy"] == "A" for r in rows) == 25
    pairs = match(rows)
    alternatives = []
    for p in pairs:
        q = dict(p)
        if p["valid"] and p["CG_endpoint_stage"] != 2:
            low = p["CG_min_stage2"]
            c = next(r for r in rows if r["pair"] == p["pair"] and r["set_N"] == low)
            for k in TIMES:
                q[k + "_delta"] = p["A_" + k + "_target"] - low
                q[k + "_eta"] = p["A_" + k + "_target"] / low
                q[k + "_force_delta"] = p["A_" + k + "_force"] - c[k + "_force"]
            for k in ["full_force", "lift_peak_N", "peak_N"]:
                q[k + "_delta"] = p["A_" + k] - c[k]
            q["deep"] = bool(p["A_depth_mm"] > 10 or c["deep"])
        alternatives.append(q)
    csvfile(D / "stage2_setting_sensitivity.csv", stats(alternatives))
    csvfile(D / "omit_stage1_sensitivity.csv", stats([p for p in pairs if p["CG_endpoint_stage"] == 2]))
    assert len(pairs) == 25
    for k, z in [("trials", rows), ("pairs", pairs), ("summary", stats(pairs))]:
        csvfile(D / (k + ".csv"), z)
        save(D / (k + ".json"), z)
    print("Outcomes", Counter(p["state"] for p in pairs), "nonmonotone", sum(p["nonmonotone"] for p in pairs))
    print("Deep", [p["pair"] for p in pairs if p["valid"] and p["deep"]])


if __name__ == "__main__":
    main()
