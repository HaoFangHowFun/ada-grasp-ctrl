"""Validate and reduce immutable records for the nine-group closing-speed comparison."""

from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from evaluation import save
from measure import FORCE, MOTION, ROOT, masks, measure
from position_speed import DURATION, verify_position
from provenance import check, read, sha
from runner import case, completed, digest

D = ROOT / "output/palm187_position_speed"
OUT = D / "analysis"
HISTORY = [ROOT / "output" / name / "analysis/trials.json" for name in ("palm187_matched", "palm187_closing_speed")]


@lru_cache(maxsize=1)
def version() -> str:
    """Invalidate per-trial caches on changes to the reduction code."""
    return digest(
        [
            sha(Path(__file__).with_name(n + ".py"))
            for n in ("position_records", "position_speed", "measure", "recorded")
        ]
    )


def inventory() -> list:
    """Keep aliases separate from short case IDs shared by multiple archives."""
    items = []
    for ref in read(D / "reuse.json"):
        path = Path(ref["path"])
        check(path / "done.json", ref["done_sha256"])
        items.append((ref["alias"], path, ref["fingerprint"], None))
    for j in read(D / "matrix.json"):
        p = case(D, j)
        if (p / "done.json").is_file():
            items.append((j["group"], p, j["fingerprint"], j))
    return items


def extract(item: tuple) -> str:
    """Check hashes and use the historical force, movement and strict scoring definitions."""
    label, p, fingerprint, job = item
    j = read(p / "case.json")
    j.pop("started")
    assert j["fingerprint"] == fingerprint
    done = completed(p.parents[2], job or j)
    assert done and case(p.parents[2], j) == p
    dest = OUT / "groups" / label
    record = dest / "cases" / (j["id"] + ".json")
    trace = dest / "traces" / (j["id"] + ".npz")
    if record.exists() and trace.exists():
        old = read(record)
        if (
            old.get("analysis_version") == version()
            and old["done_sha256"] == sha(p / "done.json")
            and old["trace_sha256"] == sha(trace)
        ):
            return j["id"]
    for folder in (record.parent, trace.parent):
        folder.mkdir(parents=True, exist_ok=True)
    speed = int(label[-1])
    if j["method"] == "position":
        if job:
            check(Path(j["parent_plan_path"]), j["parent_plan"])
            assert j["position_clock"]["speed"] == speed
        verify_position(p, j, speed)
    pair = masks(j["key"])
    r = measure((p, label, pair), dest)
    assert r["contacts"] == r["contact_rows"] and r["initial_sha256"] == j["initial_sha256"]
    assert r["v5_clean"] == done["clean"] and r["reason"] == done["reason"]
    with np.load(trace) as z:
        grip, zero, target = z["grip"], int(z["zero"]), z["target"]
    if j["method"] == "position":
        assert not np.isfinite(target).any()
    with np.load(p / "replay.npz") as z:
        phase = z["phase"]
        q = z["qpos"][:, 28:56]
        sat = z["actuator_clipped"][:, 28:56].any(axis=1)
    hand, obj = pair
    depth = np.zeros(len(grip))
    with np.load(p / "contacts.npz") as z:
        geom = z["geom"]
        use = hand[geom].any(axis=1) & obj[geom].any(axis=1)
        frame = np.repeat(np.arange(len(grip)), np.diff(z["offsets"]))[use]
        np.maximum.at(depth, frame, -1000 * z["dist"][use])
        r["peak_contact_N"] = z["wrench"][use, 0].max(initial=0)
    meta = read(p / "replay.json")
    assert meta["qpos_indices"][28:] == list(range(28, 56)) and meta["original_rad"] == meta["active_rad"]
    lim = np.asarray(meta["original_rad"][28:])
    overshoot = np.degrees(np.maximum(q - lim[:, 1], lim[:, 0] - q).clip(min=0))
    deep = np.flatnonzero(depth > 10)
    peak = int(grip.argmax())
    last = np.flatnonzero(phase == "squeeze")
    r.update(
        family=label[:-2],
        speed=speed,
        ratio=j["exp"]["ratio"],
        reused=int(job is None),
        effective_speed=2.2 / DURATION[speed],
        nominal_s=2.2 / speed,
        minimum_s=DURATION[speed],
        pregrasp_N=float(grip[1:101].mean()),
        p95_N=np.percentile(grip[1:], 95),
        closing_s=r["grasp_seconds"] + r["squeeze_seconds"],
        peak_s=peak * 0.004,
        peak_from_lift_s=(peak - zero) * 0.004 if zero >= 0 else None,
        over100_s=int((grip > 100).sum()) * 0.004,
        observed_last100_N=float(grip[last[-25:]].mean()) if len(last) >= 25 else None,
        peak_depth_mm=depth[peak],
        penetration_mm=depth.max(),
        depth_phase=str(phase[depth.argmax()]),
        depth_s=depth.argmax() * 0.004,
        severe=int(bool(deep.size)),
        severe_clean=int(bool(deep.size) and done["clean"]),
        severe_s=deep[0] * 0.004 if deep.size else None,
        severe_from_lift_s=(deep[0] - zero) * 0.004 if deep.size and zero >= 0 else None,
        limit_max_deg=overshoot.max(),
        limit_any=int(overshoot.max() > 0),
        limit_5deg=int(overshoot.max() > 5),
        command_excess_deg=meta["command_excess_deg"],
        collision=int(r["reason"] == "live_collision"),
        joint_failure=int(r["reason"] == "live_joint_limit_overshoot"),
        torque_frames=sat[1:].sum(),
        torque_pct=100 * sat[1:].mean(),
        trace_path=str(trace.relative_to(OUT)),
        trace_sha256=sha(trace),
        analysis_version=version(),
        parent_fingerprint=j.get("parent_fingerprint"),
        source=j["source"],
    )
    for name in ("grasp", "squeeze", "lift", "hold"):
        selection = phase == name
        r[name + "_penetration_mm"] = depth[selection].max() if selection.any() else None
        r[name + "_p95_N"] = np.percentile(grip[selection], 95) if selection.any() else None
    save(record, r)
    return j["id"]


def load_all() -> list:
    """Check completeness and cross-validate the 1,000 reused outcomes against published measurements."""
    report = read(D / "run_report.json")
    assert report["combined"] == 1800 and report["completed"] == 800 and not report["errors"] and not report["missing"]
    check(D / "matrix.json", report["matrix"])
    for file, h in read(D / "source.json").items():
        check(ROOT / file, h)
    previous = {r["fingerprint"]: r for path in reversed(HISTORY) for r in read(path)}
    rows = []
    for label, p, fingerprint, job in inventory():
        row = read(OUT / "groups" / label / "cases" / (p.name + ".json"))
        assert row["fingerprint"] == fingerprint and row["group"] == label and row["analysis_version"] == version()
        check(p / "done.json", row["done_sha256"])
        check(OUT / row["trace_path"], row["trace_sha256"])
        if job is None:
            original = previous[fingerprint]
            for field in ["v5_clean", "reason", "initial_sha256", "done_sha256", *MOTION, *FORCE]:
                value = original.get(field)
                # The LA06 speed export stored this window under last100_N only for Lift entrants.
                if field == "observed_last100_N" and value is None and row["lift_entered"]:
                    value = original["last100_N"]
                assert row.get(field) == value, (row["id"], field, row.get(field), value)
        rows.append(row)
    assert len(rows) == len({r["fingerprint"] for r in rows}) == 1800
    assert len({r["trace_path"] for r in rows}) == 1800
    return rows


if __name__ == "__main__":
    items = inventory()
    print("Published for extraction", len(items), flush=True)
    with Pool(3) as pool:
        for i, name in enumerate(pool.imap_unordered(extract, items), 1):
            if i % 100 == 0 or i == len(items):
                print(i, name, flush=True)
