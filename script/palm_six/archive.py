"""Validate historical recordings and pack time-aligned, read-only Viser arrays."""

import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np

from palm_approach.frozen import BY_ID, checked, read, save
from palm_approach.batch import digest
from ada_grasp_ctrl.utils.hand_util import canonicalize_contact_frame_wrench

D = Path(os.environ["FULL187"])
FIVE = Path(os.environ["SIX"]).parent / "palm187_benchmark"
sys.path.append(str(FIVE / "script/palm187"))
from recorded import targets  # noqa: E402

GROUPS = {
    "P": "Position",
    "P2": "Position 2×",
    "C": "CoorGrasp",
    "A": "Adaptive",
    "F": "Adaptive + Fix Hold",
    "X": "Adaptive + Fix Hold (Full Approach)",
}
CACHE = D / "viewer"
REASONS = {
    "drop": "Object Dropped",
    "drop_after_liftoff": "Object Dropped",
    "grip_loss": "Loss of Grasp",
    "missing_grasp": "Missing Grasp",
    "live_joint_limit_overshoot": "Joint Limit Exceeded",
    "live_collision": "Collision",
    "squeeze_timeout": "Squeeze Timeout",
    "lift_failed": "Lift Failed",
    "solver_degraded": "Solver Failure",
    "approach_handoff_timeout": "PD Handover Failure",
}


def five() -> list:
    with (FIVE / "output/five_benchmark_01/analysis/trials.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1000 and {(r["group"], r["pair"]) for r in rows} == {
        (g, k) for g in "P P2 C A F".split() for k in BY_ID
    }
    return rows


def sixth() -> list:
    out = []
    for key, v in BY_ID.items():
        p = D / "trials" / key
        h = read(p / "done.json")
        r = h["row"]
        assert h["signature"] == read(D / "run_manifest.yaml")["signature"] and r["fingerprint"] == v["fingerprint"]
        out.append(
            dict(
                group="X",
                pair=key,
                fp=r["fingerprint"],
                strict=r["task"],
                path=str(p),
                done=digest(p / "done.json"),
                reason=r["reason"],
            )
        )
    return out


@lru_cache(None)
def labels(key: str, model_hash: str, source: str) -> tuple:
    m = mj.MjModel.from_binary_path(str(checked(source, model_hash)))
    info = np.zeros(m.nbody, dtype=np.int8)
    proximal = np.zeros(m.nbody, bool)
    for i in range(1, m.nbody):
        name = m.body(i).name
        parent = info[m.body_parentid[i]]
        info[i] = parent or (4 if name.startswith(("left_", "right_")) else 0)
        if name in ("left_hand_flange", "right_hand_flange"):
            info[i] = 1
        elif name == "object":
            info[i] = 2
        elif name == "simulation_table":
            info[i] = 3
        proximal[i] = name.endswith("_PP")
    return info[m.geom_bodyid], proximal[m.geom_bodyid]


def categories(a: np.ndarray, b: np.ndarray) -> tuple:
    """Return class and action sign, with force directed onto the object or robot."""
    kind = np.zeros(len(a), np.uint8)
    for number, (src, dst) in enumerate(((1, 2), (3, 2), (3, 1), (3, 4)), 1):
        kind[((a == src) & (b == dst)) | ((a == dst) & (b == src))] = min(number, 3)
    return kind, np.where((b == 2) | (a == 3), 1.0, -1.0)


def world(frame: np.ndarray, wrench: np.ndarray, sign: np.ndarray) -> tuple:
    axes = frame.reshape(-1, 3, 3)
    force = np.einsum("nij,ni->nj", axes, wrench[:, :3]) * sign[:, None]
    normal = axes[:, 0] * sign[:, None]
    return force, normal


def pack(r: dict) -> dict:
    p = Path(r["path"])
    key, g = r["pair"], r["group"]
    ref = BY_ID[key]
    h = read(checked(p / "done.json", r["done"]))

    def get(f: str) -> Path:
        return checked(p / f, h["sha256"][f])

    j = read(get("case.json"))
    tr = read(get("trial.json"))
    assert j["candidate"] == ref["candidate"] and j["model"] == ref["model"] and str(j["mass_g"]) == str(ref["mass_g"])
    assert tr["fingerprint"] == r["fp"] and tr["reason"] == r["reason"] and int(r["strict"]) == tr["v5_clean"]
    if not tr["v5_clean"]:
        assert tr["reason"] in REASONS, tr["reason"]
    with np.load(get("replay.npz")) as z:
        q, t, ph, grip, table = [z[k] for k in ("qpos", "time_s", "phase", "grip", "table_contacts")]
        n = len(t)
        assert (
            n == tr["frames"]
            and q.shape == (n, 63)
            and np.isfinite(q).all()
            and np.allclose(np.diff(t), 0.004, rtol=0, atol=1e-10)
        )
        switch = n
        if g in ("F", "X"):
            carry = np.flatnonzero(np.isin(ph, ["lift", "hold"]))
            free = (
                np.flatnonzero(np.convolve((table[carry] == 0).astype(int), np.ones(25), "valid") == 25)
                if len(carry) >= 25
                else []
            )
            if len(free):
                switch = int(carry[free[0] + 24])
                assert read(get("switch.json"))["index"] == switch
                for field in ("command", "ctrl_full"):
                    a = z[field][switch:, 34:56]
                    assert (a == a[0]).all()
            else:
                assert "switch.json" not in h["sha256"]
        if g == "X":
            release = read(get("release.json"))
            assert release["before"] == release["after"] and release["pd_restored"] and not release["weld_after"]
            assert not z["warning_count"].any()
            base = Path(os.environ["WELD_BASE"]) / "trials" / key
            old = read(base / "done.json")
            assert old["trajectory"] == h["trajectory"]
            with np.load(checked(base / "replay.npz", old["sha256"]["replay.npz"])) as a:
                for field in ("time_s", "qpos", "qvel", "command", "warmstart", "ctrl_full", "phase"):
                    np.testing.assert_array_equal(z[field][: switch + 1], a[field][: switch + 1], err_msg=key + field)
                m = min(len(a["time_s"]), n)
                np.testing.assert_array_equal(z["command"][:m, :34], a["command"][:m, :34])
            post = ph == "grasp"
            assert post.any() and z["pd_active"][post].all() and not z["weld_active"][post].any()
    if g not in ("P", "P2"):
        get("decisions.csv")
    target = targets(p, t, ph)
    if g.startswith("P"):
        assert np.isnan(target).all()
    if switch < n - 25:
        assert np.isfinite(target[switch + 1 :]).any()
    types, prox = labels(ref["key"], ref["model"], ref["model_path"])
    with np.load(get("contacts.npz")) as c:
        geom, off, w = [c[k] for k in ("geom", "offsets", "wrench")]
        assert len(off) == n + 1 and off[0] == 0 and off[-1] == len(geom) and np.all(np.diff(off) >= 0)
        a, b = types[geom].T
        kind, direction = categories(a, b)
        depth = float(max(0, -1000 * c["dist"][kind == 1].min(initial=0)))
        mask = (kind > 0) & (w[:, 0] > 0)
        frame = c["frame"][mask]
        pos = c["position"][mask]
        proximal = int((prox[geom].any(axis=1) & (kind == 1) & mask).sum())
    sign = direction[mask]
    ids = np.repeat(np.arange(n), np.diff(off))[mask]
    kind = kind[mask]
    w = w[mask]
    force, normal = world(frame, w, sign)
    assert np.isfinite([pos, force, normal]).all()
    np.testing.assert_allclose((force * normal).sum(1), w[:, 0], rtol=1e-7, atol=1e-8)
    for k in np.unique(kind):
        i = np.flatnonzero(kind == k)[0]
        basis, load = canonicalize_contact_frame_wrench(frame[i], w[i], hand_is_geom1=sign[i] > 0)
        np.testing.assert_allclose(basis @ load[:3], force[i], atol=1e-10)
    measured = np.bincount(ids, weights=w[:, 0] * (kind == 1), minlength=n)
    np.testing.assert_allclose(measured, grip, atol=1e-5, err_msg=key)
    offsets = np.r_[0, np.cumsum(np.bincount(ids, minlength=n))]
    file = CACHE / f"{g}_{key}.npz"
    np.savez(
        file,
        q=q,
        t=t - t[0],
        stage=ph,
        grip=measured,
        target=target,
        offsets=offsets,
        kind=kind,
        pos=pos,
        force=force,
        normal=normal,
    )
    return dict(
        group=g,
        pair=key,
        object=ref["key"],
        candidate=ref["candidate"],
        mass=str(ref["mass_g"]),
        success=int(r["strict"]),
        reason=r["reason"],
        switch=switch,
        frames=n,
        counts=np.bincount(kind, minlength=4)[1:],
        proximal=proximal,
        depth=depth,
        path=str(p),
        done=r["done"],
        file=file.name,
        sha=digest(file),
    )


def main() -> None:
    CACHE.mkdir(exist_ok=True)
    which = sys.argv[1]
    rows = five() if which == "five" else sixth()
    with ProcessPoolExecutor(5) as pool:
        results = []
        for i, x in enumerate(pool.map(pack, rows), 1):
            results.append(x)
            if i % 50 == 0:
                print(i, x["pair"], flush=True)
    save(D / (which + ".json"), results)


if __name__ == "__main__":
    main()
