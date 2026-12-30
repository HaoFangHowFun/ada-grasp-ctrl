"""Audit only recorded approach and decision data. No physics stepping."""

from concurrent.futures import ProcessPoolExecutor
import gzip
import pickle
import numpy as np
from ada_grasp_ctrl.motion_planning.palm_approach import ARM, V, DT
from palm_approach.frozen import OUT, read, checked, save
from .archive import D


def check(r: dict) -> dict:
    p = D / "trials" / (r["candidate"] + "_" + r["mass_g"])
    h = read(p / "done.json")

    def source(f: str):
        return checked(p / f, h["sha256"][f])

    assert r["trajectory"] == h["trajectory"] and r["status"] == "pass" and r["replanned"] == "0"
    with np.load(checked(OUT / "plans" / r["candidate"] / r["file"], r["trajectory"])) as a:
        n = len(a["q"])
        assert a["a1"] and "duration_ticks" not in a.files
        bound = int(a["bound"])
    with np.load(source("replay.npz")) as z:
        k = np.flatnonzero(z["phase"] == "grasp")[0]
        i = np.arange(len(z["phase"]))
        assert np.array_equal(z["weld_step"], (i > 0) & (i < n))
        assert np.array_equal(z["weld_active"], (i > 0) & (i < n - 1))
        assert np.array_equal(z["pd_active"], ~z["weld_active"])
        assert not z["actuator_force"][1:n, ARM].any() and not z["eq_force"][n:].any()
        assert not z["warning_count"].any()
        peak = np.max(np.abs(np.diff(z["qpos"][:n, ARM], axis=0)) / DT, axis=0)
        assert np.all(peak <= V)
        speed = np.linalg.norm(np.diff(z["wrist"][bound - 1 : n], axis=0), axis=1).max() * 1000 / DT
        assert speed <= 100
        with gzip.open(source("control.pkl.gz")) as f:
            decisions = pickle.load(f)["decisions"]
        first = decisions[0]
        assert first["phase"] == "grasp" and first["time"] == z["time_s"][k - 1]
        np.testing.assert_array_equal(first["state"][:126], np.r_[first["time"], z["qpos"][k - 1], z["qvel"][k - 1]])
        np.testing.assert_array_equal(first["target"], z["command"][k - 1])
        count = 0
        if "switch.json" in h["sha256"]:
            sw = read(source("switch.json"))
            count = sum(d["time"] >= sw["time_s"] and d["solve_end"] > d["solve_start"] for d in decisions)
            assert count or sw["index"] + 25 >= len(i)
    return dict(peak=np.degrees(peak), connector=speed, post=count)


if __name__ == "__main__":
    rows = read(D / "verified.json")
    with ProcessPoolExecutor(4) as pool:
        a = list(pool.map(check, rows))
    result = dict(
        n=len(a),
        paths=len({r["trajectory"] for r in rows}),
        axis_max=np.max([r["peak"] for r in a], axis=0),
        limits=np.degrees(V),
        connector_max=max(r["connector"] for r in a),
        post_decisions=sum(r["post"] for r in a),
    )
    print(result)
    save(D / "approach_check.json", result)
