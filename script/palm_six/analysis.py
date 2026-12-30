"""Pair by approved candidate and mass. Keep A1 and pregrasp criteria separate."""

import csv
from collections import Counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial.transform import Rotation
from .archive import D, five, read, save, checked
from .viewer import inventory, load_arrays, hud


def angle(r: np.ndarray) -> np.ndarray:
    return np.rad2deg(Rotation.from_matrix(r).magnitude())


def metrics(x: dict) -> dict:
    p = Path(x["path"])
    done = read(checked(p / "done.json", x["done"]))

    def file(name: str) -> Path:
        return checked(p / name, done["sha256"][name])

    with np.load(file("replay.npz")) as z:
        phase, q, grip, pose, rel = [z[k] for k in ("phase", "qpos", "grip", "object_q", "relative_palm")]
    tr = read(file("trial.json"))
    lift = np.flatnonzero(phase == "lift")
    hold = np.flatnonzero(phase == "hold")
    carry = np.r_[lift, hold]
    b = lift[0] - 1
    turn = Rotation.from_quat(pose[:, [4, 5, 6, 3]]).as_matrix()
    limits = np.array(read(file("replay.json"))["original_rad"])
    over = max(0, np.degrees(np.maximum(q[:, :56] - limits[:, 1], limits[:, 0] - q[:, :56]).max()))
    m = dict(
        pair=x["pair"],
        group=x["group"],
        mass=int(x["mass"]),
        strict=x["success"],
        reason=x["reason"],
        phase=str(phase[-1]),
        carry_N=grip[carry].mean(),
        pre_mm=1000 * np.linalg.norm(pose[: b + 1, :3] - pose[0, :3], axis=1).max(),
        pre_deg=angle(turn[: b + 1] @ turn[0].T).max(),
        depth=x["depth"],
        deep=int(x["depth"] > 10),
        any_joint=int(over > 1e-8),
        over_deg=over,
        duration=(len(q) - 1) / 250,
        degraded=tr["solver_degraded"],
    )
    for label, start in [("lift", b), ("air", x["switch"])]:
        dist = rot = None
        if start < len(q) - 1:
            dist = np.linalg.norm(1000 * rel[:, :3, 3] - 1000 * rel[start, :3, 3], axis=1)
            rot = angle(rel[:, :3, :3] @ rel[start, :3, :3].T)
        for unit, a in [("mm", dist), ("deg", rot)]:
            m[f"{label}_max_{unit}"] = a[start + 1 :].max() if a is not None else None
            m[f"{label}_H_{unit}"] = (
                a[hold[-125:]].mean() if a is not None and len(hold) == 500 and hold[-125] > start else None
            )
    if x["group"] == "X":
        ex = read(file("execution_report.json"))
        a = done["row"]
        assert a["task"] == int(tr["v5_clean"] and ex["pipeline_completed"] and a["handoff"])
        for k in [1, 2]:
            assert a[f"clean_{k}"] == int(a["task"] and a["collision_ok"] and max(a["peak_mm"], a["peak_deg"]) <= k)
        m.update({k: a[k] for k in "handoff collision_ok approach_s stable_s peak_mm peak_deg clean_2 clean_1".split()})
    return m


def write(name: str, rows: list) -> None:
    with (D / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify(x: dict) -> int:
    z = load_arrays(x)
    assert len(z["t"]) == x["frames"] and len(z["pos"]) == z["offsets"][-1]
    for i in [
        0,
        len(z["t"]) - 1,
        *np.flatnonzero(z["stage"][1:] != z["stage"][:-1]) + 1,
        min(x["switch"], len(z["t"]) - 1),
    ]:
        h = hud(x, z, i)
        assert ("Diagnostic" in h) == (i >= x["switch"])
        assert ("Success" in h) == bool(x["success"])
    return len(z["t"])


def stats(rows: list) -> dict:
    return dict(
        n=len(rows),
        success=sum(r["strict"] for r in rows),
        masses=[sum(r["strict"] for r in rows if r["mass"] == v) for v in (100, 400, 600, 800)],
        failures=dict(Counter(r["phase"] + " " + r["reason"] for r in rows if not r["strict"])),
        deep=sum(r["deep"] for r in rows),
        safe=sum(r["strict"] * (1 - r["deep"]) for r in rows),
        depth_max=max(r["depth"] for r in rows),
        joint=sum(r["any_joint"] for r in rows),
        over_max=max(r["over_deg"] for r in rows),
        degraded=[r["pair"] for r in rows if r["degraded"]],
    )


def main() -> None:
    allrows = list(inventory().values())
    old = {r["pair"]: r for r in five() if r["group"] == "F"}
    with ProcessPoolExecutor(6) as pool:
        frames = sum(pool.map(verify, allrows, chunksize=10))
        f, x = ({r["pair"]: r for r in pool.map(metrics, [a for a in allrows if a["group"] == g])} for g in ("F", "X"))
    assert set(f) == set(x) == set(old) and len(f) == 200
    for k, r in f.items():
        for metric, v in r.items():
            if metric in old[k] and metric not in ("pair", "group", "reason"):
                if v is not None:
                    np.testing.assert_allclose(v, float(old[k][metric]), atol=1e-7, err_msg=k + metric)
                else:
                    assert not old[k][metric]
    write("fifth_metrics.csv", list(f.values()))
    write("sixth_metrics.csv", list(x.values()))
    pairs = [
        dict(pair=k, F=f[k]["strict"], X=x[k]["strict"], reason_F=f[k]["reason"], reason_X=x[k]["reason"])
        for k in sorted(f)
    ]
    write("paired_200.csv", pairs)
    common = [k for k in f if f[k]["strict"] and x[k]["strict"]]
    fields = (
        "carry_N pre_mm pre_deg lift_max_mm lift_max_deg lift_H_mm lift_H_deg "
        "air_max_mm air_max_deg air_H_mm air_H_deg depth duration"
    ).split()
    summary = []
    for keys, cohort in [(list(f), "available"), (common, "paired")]:
        for field in fields:
            left, right = ([m[k][field] for k in keys if m[k][field] is not None] for m in (f, x))
            a, b = np.mean(left), np.mean(right)
            if cohort == "paired":
                assert len(left) == len(right) == len(common)
            summary.append(
                dict(
                    cohort=cohort,
                    metric=field,
                    n_F=len(left),
                    n_X=len(right),
                    mean_F=a,
                    mean_X=b,
                    delta=b - a if cohort == "paired" else None,
                )
            )
    write("summary.csv", summary)
    write(
        "common_success.csv",
        [
            dict(pair=k, **{prefix + field: m[k][field] for prefix, m in [("F_", f), ("X_", x)] for field in fields})
            for k in common
        ],
    )
    result = dict(
        F=stats(list(f.values())),
        X=stats(list(x.values())),
        common=len(common),
        changed=[r for r in pairs if r["F"] != r["X"]],
        strict_clean=sum(r["clean_1"] for r in x.values()),
        clean=sum(r["clean_2"] for r in x.values()),
        handoff=sum(r["handoff"] for r in x.values()),
        collision_ok=sum(r["collision_ok"] for r in x.values()),
        approach_mean=np.mean([r["approach_s"] for r in x.values()]),
        wait_mean=np.mean([r["stable_s"] for r in x.values()]),
        viewer_cases=len(allrows),
        frames=frames,
        contacts=np.sum([a["counts"] for a in allrows], axis=0),
        proximal=sum(a["proximal"] for a in allrows),
    )
    save(D / "audit.json", result)
    print((D / "audit.json").read_text())
    print((D / "summary.csv").read_text())


if __name__ == "__main__":
    main()
