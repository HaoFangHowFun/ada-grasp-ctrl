"""Read only the original 100 g A1 population and verify its archived evidence."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
import os

import numpy as np
from ada_grasp_ctrl.motion_planning.continuous_approach import generate
from ada_grasp_ctrl.motion_planning.palm_approach import DT, Geometry
from .batch import CONFIG
from .frozen import OUT, NAMES, BY_ID, checked, read, save
from .preflight import build

DEST = Path(os.environ["IDEAL187"]).resolve()


def inputs() -> list[dict]:
    """Match plans, signed references, frozen jobs and prior same-mass PD traces."""
    if not __debug__:
        raise RuntimeError("The A1 archive requires assertions")
    hashes = {
        Path(p): h for h, p in (line.split(None, 1) for line in (OUT / "manifest.sha256").read_text().splitlines())
    }
    gate = read(checked(OUT / "gate.json", hashes[OUT / "gate.json"]))
    assert gate["dynamic_allowed"] and gate["planned"] == 50
    for file, h in gate["tables"].items():
        checked(OUT / file, h)
    assert read(OUT / "config.json") == json.loads(json.dumps(CONFIG))
    with (OUT / "planning_50.csv").open() as f:
        plans = list(csv.DictReader(f))
    with (OUT / "validation_200.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["mass_g"] == "100"]
    assert [r["candidate"] for r in rows] == [p["candidate"] for p in plans] == NAMES
    assert len(rows) == len({r["trajectory"] for r in rows}) == len({r["fingerprint"] for r in rows}) == 50
    assert list(Counter(r["key"] for r in rows).values()) == [5] * 10
    for p, r in zip(plans, rows):
        n = r["candidate"]
        key = n + "_100"
        original = BY_ID[key]
        root = OUT / "plans" / n
        data = read(checked(root / "result.json", gate["results"][n]))
        v = next(a for a in data["validation"] if int(a["mass_g"]) == 100)
        assert p["status"] == r["status"] == v["status"] == "pass" and r["replanned"] == "0", n
        assert p["signature"] == r["signature"] == v["signature"] == gate["signature"], n
        for k in ("candidate", "key", "plan", "model", "reset", "fingerprint"):
            assert r[k] == v[k] == original[k], (n, k)
        assert p["plan"] == r["plan"] and p["key"] == r["key"]
        assert p["sha256"] == r["trajectory"] == v["trajectory"] == hashes[root / "ref.npz"]
        assert r["file"] == v["file"] == "ref.npz"
        checked(root / r["file"], r["trajectory"])
        old = OUT / "trials" / key
        done = read(checked(old / "done.json", hashes[old / "done.json"]))
        assert done["trajectory"] == r["trajectory"] and done["row"]["fingerprint"] == r["fingerprint"]
        checked(old / "replay.npz", done["sha256"]["replay.npz"])
        for field in ("frames", "duration_s", "via_s"):
            assert p[field] == r[field]
        r.update(seed=int(p["seed"]), pd_sha=done["sha256"]["replay.npz"])
    return rows


def probe(r: dict) -> dict:
    """Build the original executor without stepping. Check every spline sample."""
    with TemporaryDirectory(dir=DEST) as folder:
        e = build(r, Path(folder))
        ref = e.approach
        assert ref["a1"] and "duration_ticks" not in ref and not e.mpc_running
        q, c, t = generate(Geometry(e.scene), ref, 1)
        assert (
            len(t) == int(r["frames"]) and t[-1] == float(r["duration_s"]) and t[int(ref["bound"])] == float(r["via_s"])
        )
        np.testing.assert_allclose(q, ref["q"], atol=1e-10, rtol=0)
        for k, field in enumerate(("dq", "ddq"), 1):
            np.testing.assert_allclose(c(t, k), ref[field], atol=1e-10, rtol=0)
            np.testing.assert_allclose(ref[field][-1], 0, atol=1e-9, rtol=0)
        np.testing.assert_array_equal(ref["q"][-1], e.plan["initial_q56"])
        with np.load(OUT / "trials" / (r["candidate"] + "_100") / "replay.npz") as z:
            length = min(len(z["time_s"]), len(t))
            np.testing.assert_allclose(z["time_s"][:length], e.sim.data.time + t[:length], rtol=0, atol=1e-9)
            np.testing.assert_allclose(z["nominal"][1:length, 28:], q[1:length, 28:], atol=1e-10, rtol=0)
            np.testing.assert_array_equal(z["qpos"][0], e.sim.data.qpos)
            np.testing.assert_array_equal(z["qvel"][0], e.sim.data.qvel)
        return dict(r, ik=q[-1, 28:34], pd_ticks=length - 1, dt=DT)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(4) as workers:
        verified = list(workers.map(probe, inputs()))
    save(DEST / "verified.json", verified)
    print("Verified", len(verified), "original A1 plans, executors and PD pairs without stepping.")
