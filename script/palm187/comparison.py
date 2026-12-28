"""Reduce the exact matched manifest, including unsuccessful and incomplete recordings."""

from itertools import combinations
from pathlib import Path
import shutil
import numpy as np
import yaml
from evaluation import csvfile, save
from measure import D, OLD, OUT, ROOT, FORCE, MOTION, GROUPS, groups, key, table, summaries, stats
from provenance import read, check, sha

MASSES = [100, 400, 600, 800]
SPLITS = ("attempted", "strict", "matched", "failed")


def paired(rows: list, comparisons: list, folder: Path, fields: list) -> list:
    """Calculate common-success distributions and signed within-pair differences."""
    idx = {g: {key(r): r for r in subset} for g, subset in groups(rows, "group").items()}
    out = []
    individuals = []
    for a, b in comparisons:
        assert idx[a].keys() == idx[b].keys()
        all_pairs = [(x, idx[b][k]) for k, x in idx[a].items()]
        common = [(x, y) for x, y in all_pairs if x["v5_clean"] and y["v5_clean"]]
        for x, y in common:
            row = dict(
                first=a,
                second=b,
                id_a=x["id"],
                id_b=y["id"],
                mass_g=x["mass_g"],
                key=x["key"],
                candidate=x["candidate"],
                initial_sha256=x["initial_sha256"],
            )
            for f in fields:
                if None not in (x.get(f), y.get(f)):
                    row[f + "_delta"] = y[f] - x[f]
            individuals.append(row)
        for tag, subset in [("all", common), *[(m, [(x, y) for x, y in common if x["mass_g"] == m]) for m in MASSES]]:
            diff = [
                dict({f: y[f] - x[f] if None not in (x.get(f), y.get(f)) else None for f in fields}, v5_clean=1)
                for x, y in subset
            ]
            for name, data in [(a, [x for x, y in subset]), (b, [y for x, y in subset]), ("delta", diff)]:
                out.append(dict(first=a, second=b, split=tag, sample=name, **stats(data, fields)))
    csvfile(folder / "paired_success.csv", individuals)
    csvfile(folder / "paired_distributions.csv", out)
    save(folder / "paired_overall.json", [r for r in out if r["split"] == "all"])
    return out


def trajectories(rows: list) -> dict:
    """Align sample zero with the last recorded pose before Lift. Never pad with zero."""
    success = [{key(r) for r in v if r["v5_clean"]} for v in groups(rows, "group").values()]
    common = set.intersection(*success)
    curves = {}
    for g, v in groups(rows, "group").items():
        records = []
        for r in v:
            with np.load(OUT / "traces" / (r["id"] + ".npz")) as z:
                zero = int(z["zero"])
                if zero >= 0:
                    records.append((r, zero, z["grip"], z["target"]))
        start = max(i[1] for i in records)
        end = max(len(i[2]) - i[1] for i in records)
        t = np.arange(-start, end) * 0.004
        a = np.full((2, len(records), len(t)), np.nan)
        for i, (r, z, f, h) in enumerate(records):
            a[:, i, start - z : start - z + len(f)] = [f, h]
        for cohort in SPLITS:
            idx = [
                i
                for i, (r, *_) in enumerate(records)
                if {
                    "attempted": True,
                    "strict": bool(r["v5_clean"]),
                    "matched": key(r) in common,
                    "failed": not r["v5_clean"],
                }[cohort]
            ]
            n = np.isfinite(a[:, idx]).sum(1)
            vals = np.nansum(a[:, idx], axis=1) / np.maximum(n, 1)
            curves[g, cohort] = [
                dict(
                    group=g,
                    cohort=cohort,
                    time_s=float(u),
                    n=int(n[0, k]),
                    mean_N=float(vals[0, k]),
                    target_n=int(n[1, k]),
                    target_N=float(vals[1, k]) if n[1, k] else None,
                )
                for k, u in enumerate(t)
                if n[0, k]
            ]
    csvfile(OUT / "trajectories.csv", [r for v in curves.values() for r in v])
    return curves


def verify(rows: list, report: dict) -> dict:
    assert report["combined"] == 1000 and report["completed"] == 600 and not report["errors"] and not report["missing"]
    check(D / "matrix.json", report["matrix"])
    for name, digest in read(D / "source.json").items():
        check(ROOT / name, digest)
    scores = table(Path(report["output"]) / "trials.csv")
    assert len(scores) == len(rows) == len({r["id"] for r in rows}) == 1000
    byid = {r["id"]: r for r in scores}
    for r in rows:
        pub = byid[r["id"]]
        for k in ("initial_sha256", "original", "group", "path", "done_sha256", "fingerprint", "reason", "v5_clean"):
            assert pub[k] == str(r[k]), (r["id"], k)
        for k in ("limit_any", "limit_5deg", "command_violation", "zero_contact_frames", "outlier"):
            r[k] = int(pub[k])
        for k in ("limit_max_deg", "command_excess_deg", "fence_N"):
            r[k] = float(pub[k])
        assert r["contacts"] == r["contact_rows"]
        with np.load(OUT / "traces" / (r["id"] + ".npz")) as trace:
            grip, zero = trace["grip"], int(trace["zero"])
            peak = int(grip.argmax())
            r["over100_s"] = int((grip > 100).sum()) * 0.004
            r["peak_from_lift_s"] = (peak - zero) * 0.004 if zero >= 0 else None
            demand = trace["target"][peak]
            r["request_at_peak_N"] = float(demand) if np.isfinite(demand) else None
            end = zero if zero >= 0 else len(grip) - 1
            if zero < 0:
                assert r["last_phase"] == "squeeze"
            r["observed_last100_N"] = float(grip[end - 24 : end + 1].mean()) if r["squeeze_seconds"] >= 0.1 else None
        if r["stable_window"]:
            np.testing.assert_allclose([r["rot_max_deg"], r["trans_max_mm"]], [r["inhand_deg"], r["inhand_mm"]])
    pos = [r for r in rows if r["group"] == "P100"]
    assert sum(r["end_N"] > 15 for r in pos) == 165
    np.testing.assert_allclose(np.mean([r["end_N"] for r in pos]), 18.933072, atol=1e-6)
    np.testing.assert_allclose(np.mean([r["last100_N"] for r in pos]), 18.5641, atol=0.00005)
    n = sum(r["v5_clean"] for r in rows)
    return dict(
        completed=len(rows),
        strict=n,
        not_strict=len(rows) - n,
        missing=report["missing"],
        errors=report["errors"],
        degraded=sum(r["solver_degraded"] for r in rows),
        frame_count=sum(r["frames"] for r in rows),
        hand_contacts=sum(r["hand_contacts"] for r in rows),
        all_contacts=sum(r["contact_rows"] for r in rows),
        checked_friction=[0.6, 0.6, 0.02, 0.0001, 0.0001],
        load_checks=sum(r["load_checks"] for r in rows),
        max_recorder_diff_N=max(r["recorder_error_N"] for r in rows),
        unique_fingerprints=len({r["fingerprint"] for r in rows}),
        matrix_sha256=report["matrix"],
        source_sha256=report["source"],
        old_matrix_sha256=sha(OLD / "matrix.json"),
    )


def main() -> None:
    """Publish verified analysis after simulation and streaming reductions finish."""
    report = read(D / "run_report.json")
    cfg = yaml.safe_load((ROOT / "config/benchmarks/force_matched.yaml").read_text())
    rows = [read(OUT / "cases" / (j["id"] + ".json")) for j in read(D / "reuse.json") + read(D / "matrix.json")]
    rows.sort(key=lambda r: (GROUPS.index(r["group"]), r["key"], r["candidate"], r["mass_g"]))
    verification = verify(rows, report)
    print(verification, flush=True)
    save(OUT / "verification.json", verification)
    save(OUT / "trials.json", rows)
    csvfile(OUT / "trials.csv", rows)
    csvfile(OUT / "outliers.csv", sorted([r for r in rows if r["outlier"]], key=lambda r: -r["peak_N"]))
    csvfile(
        OUT / "raw_index.csv",
        [
            {
                k: r[k]
                for k in (
                    "id",
                    "group",
                    "key",
                    "mass_g",
                    "candidate",
                    "original",
                    "reset",
                    "pre",
                    "initial_sha256",
                    "fingerprint",
                    "path",
                    "done_sha256",
                )
            }
            for r in rows
        ],
    )
    summaries(rows, FORCE + MOTION, OUT)
    paired(rows, cfg["comparisons"], OUT, FORCE + MOTION)
    history = read(OUT / "historical/movement.json")
    paired(history, list(combinations(groups(history, "group"), 2)), OUT / "historical", MOTION)
    curves = trajectories(rows)
    for path in Path(__file__).parent.glob("*.py"):
        (OUT / "scripts").mkdir(exist_ok=True)
        shutil.copy2(path, OUT / "scripts" / path.name)
    shutil.copy2(ROOT / "config/benchmarks/force_matched.yaml", OUT)
    from figures import draw
    from narrative import publish

    draw(rows, curves)
    publish(rows, verification, Path(report["output"]))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    main()
