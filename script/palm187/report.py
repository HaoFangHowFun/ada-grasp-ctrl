"""Matched all-attempt rates, continuous metrics and force diagnostics."""

import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from evaluation import csvfile, save, avg
from provenance import read, sha
from runner import case, completed

WINDOW = (
    "rot_max_deg trans_max_mm rot_end_deg trans_end_mm actual_rms_deg command_rms_deg "
    "tracking_rms_deg hold_mean_N hold_peak_N carry_mean_N carry_peak_N"
).split()
FLAGS = (
    "lift_entered lift_ok hold_entered hold_ok physical_success v5_clean stable_window "
    "solver_degraded grip_loss drop_after_30mm slip_any limit_5deg limit_any command_violation"
).split()
TOTALS = (
    "slip_events slip_recovered slip_acted command_solves command_accepted decisions rejected_all "
    "compensation_ticks slip_exposure_s frames contacts zero_contact_frames"
).split()


def details(row: dict) -> dict:
    """Verify contact coefficients and calculate supplemental joint and peak metrics."""
    path = Path(row["path"])
    meta = read(path / "replay.json")
    assert meta["active_rad"] == meta["original_rad"] and meta["extension_deg"] == 0
    assert meta["frames"] == row["frames"]
    if not row["group"].startswith("old_"):
        with np.load(path / "contacts.npz") as z:
            assert (z["friction"][:, :2] == row["physical_mu"]).all()
        assert row["runtime_mu"] == row["mpc_mu"]
    with np.load(path / "replay.npz") as z:
        i = int(z["grip"].argmax())
        phase = z["phase"]
        carry = np.isin(phase, ["lift", "hold"])
        peak = max(meta["peak_original_deg"])
        assert float(z["grip"][i]) == row["episode_peak_N"]
        row.update(
            peak_phase=str(phase[i]),
            peak_s=i * 0.004,
            limit_max_deg=peak,
            limit_any=int(peak > 0),
            limit_5deg=int(meta["first_violation"] is not None),
            command_violation=int(meta["command_excess_deg"] > 0),
            command_excess_deg=meta["command_excess_deg"],
            zero_contact_frames=int(((z["hand_contacts"] == 0) & carry).sum()),
        )
    return row


def summary(rows: list) -> dict:
    out = {"n": len(rows)}
    for key in FLAGS:
        out[key] = sum(r[key] for r in rows)
        out[key + "_pct"] = 100 * out[key] / len(rows)
    measures = WINDOW + ["episode_peak_N", "limit_max_deg", "slip_retained", "command_ms", "decision_ms"]
    for phase in ("squeeze", "lift", "hold"):
        measures.extend([phase + "_observed_N", phase + "_target_N", phase + "_peak_target_N"])
    for key in measures:
        values = [r[key] for r in rows if r.get(key) is not None]
        out[key + "_n"] = len(values)
        out[key + "_mean"] = avg(values)
        out[key + "_median"] = float(np.median(values)) if values else None
    for key in TOTALS:
        out[key] = sum(r[key] for r in rows)
    for key, num, den in [
        ("acceptance_pct", "command_accepted", "command_solves"),
        ("recovery_pct", "slip_recovered", "slip_events"),
    ]:
        out[key] = 100 * out[num] / out[den] if out[den] else None
    for metric, den in [("command_ms", "command_solves"), ("decision_ms", "decisions")]:
        out["pooled_" + metric] = sum((r[metric] or 0) * r[den] for r in rows) / out[den] if out[den] else None
    out["slip_per_s"] = out["slip_events"] / out["slip_exposure_s"] if out["slip_exposure_s"] else None
    out["limit_max_deg"] = max(r["limit_max_deg"] for r in rows)
    out["peak_N"] = max(r["episode_peak_N"] for r in rows)
    out["peak_p95_N"] = float(np.percentile([r["episode_peak_N"] for r in rows], 95))
    out["failures"] = dict(Counter(r["reason"] for r in rows if not r["v5_clean"]))
    out["outliers"] = sum(r["outlier"] for r in rows)
    return out


def by(rows: list, fields: list) -> list:
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in fields)].append(r)
    return [dict(zip(fields, k), **summary(v)) for k, v in groups.items()]


def contrasts(rows: list, pairs: list) -> tuple[list, list]:
    """Match candidate and mass before any filtering on outcome or stability."""
    groups = defaultdict(dict)
    for r in rows:
        group = groups[r["candidate"], r["mass_g"]]
        assert r["group"] not in group
        group[r["group"]] = r
    for g in groups.values():
        for k in ("reset", "pre", "initial_sha256", "original"):
            if len({i[k] for i in g.values()}) != 1:
                raise ValueError((k, list(g)))
    results = []
    matched = []
    for a, b in pairs:
        present = [(g[a], g[b]) for g in groups.values() if a in g and b in g]
        for x, y in present:
            matched.append(
                dict(
                    first=a,
                    second=b,
                    candidate=x["candidate"],
                    key=x["key"],
                    mass_g=x["mass_g"],
                    before=x["v5_clean"],
                    after=y["v5_clean"],
                    before_reason=x["reason"],
                    after_reason=y["reason"],
                )
            )
        for split in ["all", *sorted({i["mass_g"] for i, _ in present}), *sorted({i["key"] for i, _ in present})]:
            gs = [(i, j) for i, j in present if split in ("all", i["mass_g"], i["key"])]
            if not gs:
                continue
            common = [(i, j) for i, j in gs if i["stable_window"] and j["stable_window"]]
            delta = [j["v5_clean"] - i["v5_clean"] for i, j in gs]
            diff = [
                k
                for k in ("method", "ratio", "physical_mu", "hand_mu", "mpc_mu", "overrides", "closing_speed")
                if gs[0][0].get(k) != gs[0][1].get(k)
            ]
            row = dict(
                first=a,
                second=b,
                split=split,
                changed=diff,
                n=len(gs),
                common=len(common),
                won=delta.count(1),
                lost=delta.count(-1),
                delta_pp=100 * avg(delta),
                both=sum(i["v5_clean"] and j["v5_clean"] for i, j in gs),
                neither=sum(not i["v5_clean"] and not j["v5_clean"] for i, j in gs),
            )
            for metric in WINDOW:
                row[metric + "_delta"] = avg([j[metric] - i[metric] for i, j in common])
            results.append(row)
    return results, matched


def legacy(b: Path, selected: set) -> list:
    rows = []
    with (b / "summary_600.csv").open() as f:
        for entry in csv.DictReader(f):
            if (entry["candidate"], int(entry["mass_g"])) not in selected:
                continue
            r = read(b / "derived" / entry["id"] / "trial.json")
            for k, v in entry.items():
                assert v == ("" if r.get(k) is None else str(r[k])), (entry["id"], k)
            r.update(
                group="old_" + r["method"],
                original=r["plan"],
                physical_mu=0.8,
                hand_mu=0.5,
                ratio=2.0,
                mpc_mu=None if r["method"] == "position" else 0.5,
                overrides={},
                path=str(b / "cases" / r["id"]),
            )
            rows.append(r)
    return rows


def report(cfg: dict, b: Path, d: Path, jobs: list, errors: list) -> int:
    """Publish only this matrix and its matched historical rows, with explicit missing IDs."""
    selected = {(j["candidate"], j["mass_g"]) for j in jobs}
    if "reuse" in cfg:
        from recorded import reused

        old = reused(d)
        count = 5 if "position_speed_v1" in cfg["reuse"] else (1 if "closing_v1" in cfg["reuse"] else 2)
        assert len(old) == count * len(selected)
    else:
        old = legacy(b, selected)
        assert len(old) == 3 * len(selected)
    new = []
    missing = []
    for j in jobs:
        done = completed(d, j)
        if not done:
            missing.append(j["id"])
            continue
        root = case(d, j)
        r = read(root / "trial.json")
        assert r["id"] == j["id"] and r["fingerprint"] == j["fingerprint"]
        e = j["exp"]
        r.update(
            path=str(root),
            original=j["original"],
            done_sha256=sha(root / "done.json"),
            hand_mu=e["physical_mu"],
            physical_mu=e["physical_mu"],
            mpc_mu=e.get("mpc_mu"),
            ratio=e["ratio"],
            overrides=e.get("overrides", {}),
        )
        new.append(r)
    if "position_speed_v1" in cfg.get("reuse", {}):
        for row in old + new:
            row["closing_speed"] = int(row["group"][-1])
    print("verified new", len(new), "historical", len(old), "missing", len(missing), flush=True)
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(details, old + new))
    for label in {i["group"] for i in rows}:
        sub = [i for i in rows if i["group"] == label]
        q1, q3 = np.percentile([r["episode_peak_N"] for r in sub], [25, 75])
        for i in sub:
            i.update(fence_N=q3 + 1.5 * (q3 - q1), outlier=int(i["episode_peak_N"] > q3 + 1.5 * (q3 - q1)))
    folder = d / "results" / str(time.time_ns())
    folder.mkdir(parents=True)
    csvfile(folder / "trials.csv", rows)
    csvfile(folder / "peak_forces.csv", sorted(rows, key=lambda r: -r["episode_peak_N"]))
    for title, fields in [
        ("overall", []),
        ("by_mass", ["mass_g"]),
        ("by_object", ["key"]),
        ("by_object_mass", ["key", "mass_g"]),
    ]:
        data = by(rows, ["group", *fields])
        csvfile(folder / (title + ".csv"), data)
        save(folder / (title + ".json"), data)
    contrast, pairs = contrasts(rows, cfg.get("comparisons", []))
    csvfile(folder / "paired.csv", pairs)
    csvfile(folder / "contrasts.csv", contrast)
    save(folder / "contrasts.json", contrast)
    failed = [
        dict(id=r["id"], group=r["group"], reason=r["reason"], error=r["error"], degraded=r["solver_degraded"])
        for r in rows
        if not r["v5_clean"] or r["solver_degraded"]
    ]
    (folder / "failures.jsonl").write_text("".join(json.dumps(r) + "\n" for r in failed + errors))
    (d / "failures.jsonl").write_text((folder / "failures.jsonl").read_text())
    valid = [r for r in new if not r["solver_degraded"]]
    status = dict(
        output=str(folder),
        expected=len(jobs),
        completed=len(new),
        historical=len(old),
        combined=len(rows),
        errors=errors,
        missing=missing,
        solver_degraded=len(new) - len(valid),
        success=sum(i["v5_clean"] for i in valid),
        failure=sum(not i["v5_clean"] for i in valid),
        execution_error=len(errors),
        valid_n=len(valid),
        valid_rate=avg([i["v5_clean"] for i in valid]),
        source=jobs[0]["source"],
        matrix=sha(d / "matrix.json"),
    )
    from dashboard import render

    render(folder)
    save(folder / "run_report.json", status)
    save(d / "run_report.json", status)
    print(status, flush=True)
    return int(bool(missing or errors or len(valid) < len(new)))
