"""Freeze input identities before reading any archived trial outcomes."""

import csv
from pathlib import Path
from runner import ROOT, digest, signature, write
from provenance import check, read, sha
from decay_batch import A, B, W

D = ROOT / "output/palm187_min_target_01"
R = W / "unified/review"
HERE = Path(__file__).resolve().parent
KEYS = ["mug", "can", "box", "bowl", "detergent"]
GRID = {
    100: [2, 4, 6, 8, 10],
    200: [4, 6, 8, 10, 12],
    400: [8, 12, 16, 20, 24],
    600: [12, 18, 24, 30, 36],
    800: [16, 22, 28, 34, 40],
}


def freeze(name: str, obj: object) -> None:
    """Refuse to replace different frozen data."""
    path = D / name
    if path.exists():
        assert digest(read(path)) == digest(obj), name
    else:
        write(path, obj)


def select() -> list:
    """Use the first approved candidate per object in the original 50-grasp ranking."""
    with (R / "selection.csv").open(encoding="utf-8-sig") as f:
        order = list(csv.DictReader(f))
    assert len(order) == 50
    jobs = read(A / "matrix.json")
    rows = []
    for key in KEYS:
        candidates = [r for r in order if r["fixture"].startswith(key + "_")]
        assert len(candidates) == 5 and [int(r["rank"]) for r in candidates] == list(range(1, 6))
        c = candidates[0]
        name = c["fixture"]
        check(R / c["plan"], c["sha256"])
        group = {j["mass_g"]: j for j in jobs if j["candidate"] == name and j["closing"]["speed"] == 3}
        assert len(group) == 4
        a = group[100]
        path = Path(a["plan_path"])
        check(path, a["plan"])
        plan = read(path)
        assert plan["active_arms"] == ["right"] and plan["reference_hz"] == 50
        stages = plan["schedule"]["stages"]
        assert [x["phase"] for x in stages] == ["pregrasp", "grasp", "squeeze", "lift", "hold"]
        assert stages[3]["segment_durations_s"] == [0.1] * 50 and stages[4]["duration_s"] == 2
        assert all(x["waypoints_rad"] for x in stages)
        check(B / "models" / (key + ".mjb"), a["model"])
        check(R / a["asset_file"], a["asset"])
        for g in GRID:
            j = group.get(g)
            if j:
                assert signature(j) == j["fingerprint"] and j["original"] == c["sha256"] and j["plan"] == a["plan"]
                check(R / j["reset_path"], j["reset"])
                check(R / plan["reset_by_mass"][str(g)]["pregrasp"], j["pre"])
            row = dict(
                key=key,
                candidate=name,
                approved=c["candidate"],
                rank=c["rank"],
                mass_g=g,
                plan=a["plan"],
                original=a["original"],
                asset=a["asset"],
                model=a["model"],
                grid=GRID[g],
                seed=a["seed"],
                initial=j["initial_sha256"] if j else "native settle at 200 g",
                baseline_3x=j["fingerprint"] if j else None,
            )
            rows.append(dict(row, condition=digest(row)))
        print(key, name, read(R / a["asset_file"])["config"]["object"]["name"], a["plan"])
    freeze(
        "selection.json",
        dict(
            order="selection.csv, ascending rank",
            selection_sha256=sha(R / "selection.csv"),
            palm=sha(B / "models/palm187.npz"),
            rows=rows,
        ),
    )
    print("Frozen", len(rows), digest(rows))
    return rows


if __name__ == "__main__":
    select()
