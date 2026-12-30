"""Reproduce summary checks from the CSV exports, independent of the analysis reducer."""

import csv
from collections import Counter
from statistics import median
from PIL import Image
from freeze import D, GRID, KEYS
from provenance import read
from runner import write
from search import next_points


def load(name: str) -> list:
    with (D / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def verify() -> None:
    """Check coverage and deduplication, membership, metrics and plotted samples."""
    trials = load("trials")
    pairs = load("pairs")
    cg = {(r["object"], int(r["mass_g"]), int(r["set_N"])): r for r in trials if r["strategy"] == "CG"}
    a = {r["pair"]: r for r in trials if r["strategy"] == "A"}
    assert len(a) == len(pairs) == len({r["pair"] for r in pairs}) == 25
    assert len(cg) + len(a) == len(trials) == len({r["fingerprint"] for r in trials})
    coarse = {(k, m, t) for k in KEYS for m, ts in GRID.items() for t in ts}
    assert len(coarse) == 125 and {i for i, r in cg.items() if r["sweep"] == "coarse"} == coarse
    checks = []
    for p in pairs:
        key = p["pair"]
        z = {i[2]: r for i, r in cg.items() if r["pair"] == key}
        assert all(r["initial_sha256"] == a[key]["initial_sha256"] for r in z.values())
        success = sorted(t for t, r in z.items() if int(r["v5_clean"]))
        assert str(min(success)) == p["T_min"] and z[min(success)]["fingerprint"] == p["CG_fingerprint"]
        low = min(success)
        grid = GRID[int(p["mass_g"])]
        if low > 1:
            assert str(low - 1) == p["adjacent_lower"] and not int(z[low - 1]["v5_clean"])
        if any(t > low and not int(r["v5_clean"]) for t, r in z.items()):
            assert set(z) == set(range(1, max(z) + 1))
        first = min(t for t in grid if int(z[t]["v5_clean"]))
        assert set(range(max([t for t in grid if t < first], default=0) + 1, first)) <= z.keys()
        assert all(int(r["reached"]) for r in z.values())
        if int(a[key]["v5_clean"]):
            checks.append((key, a[key], low, z[low]))
    for rec in load("summary"):
        if rec["kind"] != "overall":
            continue
        data = [x for x in checks if rec["mode"] == "all" or max(float(r["depth_mm"]) for r in (x[1], x[3])) <= 10]
        assert len(data) == int(rec["n"])
        phase = rec["phase"]
        for name, func in [
            ("delta", lambda x, y, z: float(x[phase + "_target"]) - y),
            ("eta", lambda x, y, z: float(x[phase + "_target"]) / y),
            ("force_delta", lambda x, y, z: float(x[phase + "_force"]) - float(z[phase + "_force"])),
        ]:
            assert abs(median(func(x, y, z) for k, x, y, z in data) - float(rec[name])) < 1e-10
    for name, info in read(D / "plot_check.json").items():
        assert sorted(info["ids"]) == sorted(x[0] for x in checks)
        assert info["valid"] == [len(checks)] * (3 if name == "targets" else 1)
        with Image.open(D / (name + ".png")) as im:
            assert im.size == tuple(info["dimensions"])
            im.load()
        assert (D / (name + ".pdf")).read_bytes().startswith(b"%PDF")
    grid = [2, 4, 6, 8, 10]
    assert next_points(grid, dict.fromkeys(grid, 0)) == [3, 5, 7, 9]
    assert next_points(grid, dict.fromkeys(range(2, 11), 0)) == [11, 12]
    assert next_points(grid, dict.fromkeys(grid, 1)) == [1]
    assert next_points(grid, dict(zip(grid, [0, 1, 0, 1, 1]))) == [1, 3, 5, 7, 9]
    assert next_points(grid, dict(zip(grid, [0, 0, 1, 1, 1]))) == [5]
    report = dict(
        trials=len(trials),
        unique_CG=len(cg),
        coarse=len(coarse),
        fine=len(cg) - len(coarse),
        adaptive=len(a),
        valid=len(checks),
        missing=read(D / "run_report.json")["missing"],
        states=Counter(r["state"] for r in pairs),
        success=Counter(r["reason"] for r in trials),
        deep=[r["id"] for r in trials if int(r["deep"])],
    )
    write(D / "verification.json", report)
    print(report)


if __name__ == "__main__":
    verify()
