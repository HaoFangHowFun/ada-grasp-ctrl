"""Independent validation of the actual actuator traces and displayed reductions."""

from pathlib import Path
import csv
import json
import hashlib
import numpy as np

root = Path(__file__).resolve().parents[3]
D = root / "output/rotation_ablation_01"
out = D / "analysis"


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def csvrows(file: str) -> list:
    return list(csv.DictReader((out / file).open()))


def audit() -> None:
    rep = read(D / "run_report.json")
    assert rep["trajectories"] == 71 and rep["confirmed"] == 23 and not rep["solver_degraded"]
    assert len(read(D / "smoke.json")) == 6
    source = read(D / "source.json")
    assert hashlib.sha256((D / "source/run.py").read_bytes()).hexdigest() == source["script/palm187/ablation/run.py"]
    results = {r["id"]: r for r in rep["results"]}
    data = csvrows("outcomes.csv")
    assert len(data) == 75 and len(set((v["pair"], v["group"]) for v in data)) == 75
    windows = {(r["pair"], r["group"], r["stage"]): r for r in csvrows("windows.csv")}
    equal = []
    summaries = []
    for name in sorted(set(r["pair"] for r in data)):
        a = results[name + "_A"]
        with np.load(Path(a["path"]) / "replay.npz") as ar:
            aa = {
                k: ar[k]
                for k in [
                    "qpos",
                    "qvel",
                    "ctrl_full",
                    "warmstart",
                    "command",
                    "relative_palm",
                    "phase",
                    "grip",
                    "nominal",
                ]
            }
        if not a["transition"]:
            assert name in ("bowl_c0202_600", "bowl_c0202_800")
            assert name + "_B" not in results and name + "_C" not in results
            continue
        k = a["transition"]["index"]
        assert a["transition"]["S"] >= 0
        for group in "ABC":
            rec = results[name + "_" + group]
            path = Path(rec["path"])
            sw = read(path / "switch.json")
            assert sw["index"] == k and sw["sha256"] == a["transition"]["sha256"]
            with np.load(path / "replay.npz") as z:
                m = min(len(z["phase"]), len(aa["phase"]))
                for key, v in aa.items():
                    np.testing.assert_array_equal(z[key][: k + 1], v[: k + 1])
                np.testing.assert_array_equal(z["ctrl_full"][:m, :34], aa["ctrl_full"][:m, :34])
                assert np.all(z["table_contacts"][k - 24 : k + 1] == 0) and z["table_contacts"][k - 25] > 0
                if group == "B":
                    assert (z["ctrl_full"][k:, 34:] == aa["ctrl_full"][k, 34:]).all()
                    assert np.max(np.abs(z["qpos"][k:, 34:56] - z["qpos"][k, 34:56])) > 0
                if (
                    group == "C"
                    and next(v for v in data if v["pair"] == name and v["group"] == "A")["post_raises"] == "0"
                ):
                    for key, v in aa.items():
                        np.testing.assert_array_equal(z[key], v)
                    equal.append(name)
                for stage, ph in [("hold_end", "hold"), ("lift_end", "lift")]:
                    if (name, group, stage) not in windows:
                        continue
                    w = windows[name, group, stage]
                    ids = np.flatnonzero(z["phase"] == ph)[-125:]
                    rel = z["relative_palm"]
                    rot = rel[ids, :3, :3] @ rel[k, :3, :3].T
                    angle = np.degrees(np.arccos(np.clip((np.trace(rot, axis1=1, axis2=2) - 1) / 2, -1, 1)))
                    np.testing.assert_allclose(angle.mean(), float(w["angle"]), atol=1e-7, rtol=0)
                    np.testing.assert_allclose(z["normal_n"][ids].sum(1).mean(), float(w["actual"]), atol=1e-8, rtol=0)
        if name == "detergent_c0202_800":
            with (
                np.load(Path(results[name + "_B"]["path"]) / "replay.npz") as z,
                np.load(Path(results[name + "_C"]["path"]) / "replay.npz") as v,
            ):
                print(
                    "800g arm nominal / command max delta",
                    np.max(abs(z["nominal"][:, 28:34] - v["nominal"][:, 28:34])),
                    np.max(abs(z["command"][:, 28:34] - v["command"][:, 28:34])),
                )
    assert len(equal) == 5
    for g in "ABC":
        rows = [r for r in data if r["group"] == g]
        common = [r for r in rows if int(r["common"])]
        assert len(common) == 20
        for key in [
            "angle",
            "actual",
            "displacement",
            "down",
            "excess",
            "slip",
            "pred",
            "target",
            "base",
            "net",
            "predtau",
            "command_path",
            "rotation_path",
            "omega",
        ]:
            for stage in ["lift_end", "hold_end", "post"]:
                x = np.array([float(windows[r["pair"], g, stage][key]) for r in common])
                y = np.array([float(windows[r["pair"], "A", stage][key]) for r in common])
                summaries.append(
                    dict(
                        group=g,
                        key=key,
                        stage=stage,
                        n=len(x),
                        mean=x.mean(),
                        median=np.median(x),
                        delta_mean=(x - y).mean(),
                        lower=int(sum(x < y - 1e-8)),
                        higher=int(sum(x > y + 1e-8)),
                    )
                )
    with (out / "summary.csv").open("w") as f:
        cw = csv.DictWriter(f, list(summaries[0]))
        cw.writeheader()
        cw.writerows(summaries)
    print("Verified", len(results), "trajectories. A=C when no additional S:", equal)


if __name__ == "__main__":
    audit()
