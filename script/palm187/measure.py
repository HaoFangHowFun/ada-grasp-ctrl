"""Postprocess Palm187 recordings without stepping the simulator or editing archived cases."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import sys
import time

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from ada_grasp_ctrl.paths import project_root
from provenance import read, sha, check
from evaluation import csvfile, save
from recorded import targets
from runner import case

ROOT = project_root()
D = ROOT / "output/palm187_matched"
OUT = D / "analysis"
OLD = ROOT / "output/palm187_friction"
B = ROOT / "output/benchmark600_187/validated"
GROUPS = ["P100", "P200", "CG19", "LA03", "LA06"]
MOTION = ["pre_mm", "pre_deg", "lift_mm", "lift_deg", "final_mm", "final_deg", "inhand_mm", "inhand_deg"]
PHASES = ["grasp", "squeeze", "lift", "hold"]
FORCE = (
    [f"{p}_N" for p in PHASES]
    + [
        "end_N",
        "last100_N",
        "observed_last_squeeze_N",
        "observed_last100_N",
        "episode_N",
        "carry_N",
        "peak_N",
        "integral_Ns",
        "carry_Ns",
        "episode_seconds",
        "carry_seconds",
    ]
    + [p + "_" + k for p in PHASES for k in ("request_N", "on_request_N", "tracking_mae_N")]
)


def table(path: Path) -> list:
    with path.open() as f:
        return list(csv.DictReader(f))


def motion(q: np.ndarray, relative: np.ndarray, phase: np.ndarray) -> dict:
    """Use post-step poses, the last pre-lift sample and only completed world endpoints."""
    lift, hold = [np.flatnonzero(phase == p) for p in ("lift", "hold")]
    r = dict.fromkeys(MOTION)
    if not lift.size:
        return r
    start = int(lift[0]) - 1
    assert start >= 0 and phase[start] == "squeeze"
    for name, idx, h in [
        ("pre", start, 0),
        ("lift", lift[-1] if lift.size == 1250 else None, 0.1),
        ("final", hold[-1] if hold.size == 500 else None, 0.1),
    ]:
        if idx is None:
            continue
        r[name + "_mm"] = float(np.linalg.norm(q[idx, :3] - q[0, :3] - [0, 0, h]) * 1000)
        a, b = Rotation.from_quat(q[[0, idx]][:, [4, 5, 6, 3]])
        r[name + "_deg"] = float(np.rad2deg((a.inv() * b).magnitude()))
    ref = relative[start]
    rel = relative[np.r_[lift, hold]]
    r["inhand_mm"] = float(np.linalg.norm(rel[:, :3, 3] - ref[:3, 3], axis=1).max() * 1000)
    r["inhand_deg"] = float(np.degrees(Rotation.from_matrix(rel[:, :3, :3] @ ref[:3, :3].T).magnitude()).max())
    return r


def history(row: dict) -> dict:
    path = Path(row["path"])
    check(path / "done.json", row["done_sha256"])
    done = read(path / "done.json")
    check(path / "replay.npz", done["sha256"]["replay.npz"])
    with np.load(path / "replay.npz") as z:
        move = motion(z["object_q"], z["relative_palm"], z["phase"])
    if row["stable_window"] == "1":
        np.testing.assert_allclose(
            [move["inhand_mm"], move["inhand_deg"]], [float(row["trans_max_mm"]), float(row["rot_max_deg"])], rtol=1e-10
        )
    r = {
        k: row[k]
        for k in "id group key candidate initial_sha256 original reset pre path done_sha256 fingerprint reason".split()
    }
    return dict(r, **move, **{k: int(row[k]) for k in ("mass_g", "v5_clean", "lift_frames", "hold_frames")})


def masks(key: str) -> tuple:
    model = mj.MjModel.from_binary_path(str(B / "models" / (key + ".mjb")))

    def subtree(name: str) -> np.ndarray:
        ids = {model.body(name).id}
        for i in range(1, model.nbody):
            if model.body_parentid[i] in ids:
                ids.add(i)
        return np.isin(model.geom_bodyid, list(ids))

    return subtree("right_hand_flange"), subtree("object")


def forces(path: Path, mask: tuple, n: int) -> tuple:
    """Compute only positive hand-object normal forces, accepting either geom order."""
    hand, obj = mask
    with np.load(path / "contacts.npz") as c:
        geom = c["geom"]
        keep = hand[geom].any(1) & obj[geom].any(1)
        assert (c["friction"] == [0.6, 0.6, 0.02, 0.0001, 0.0001]).all()
        w = c["wrench"][:, 0]
        samples = np.repeat(np.arange(n), np.diff(c["offsets"]))
        grip = np.bincount(samples[keep], weights=np.maximum(0, w[keep]), minlength=n)
        assert np.isfinite(grip).all()
        return grip, int(keep.sum()), len(w)


def demand_audit(root: Path, j: dict) -> int:
    """Reconstruct active Adaptive requests from recorded load, memory and slip."""
    count = 0
    if j["method"] == "load_adaptive" and (root / "mpc_episode.json").exists():
        mu = j["control"]["friction_cone_mu"]
        for s in read(root / "mpc_episode.json")["steps"]:
            a = s["diagnostics"]
            if "load_ref" in a:
                expected = max(5.0, 1.2 * max(abs(a["hand_fz"]), a["memory"] or 0.0) / mu) + a["slip_n"]
                assert expected == a["fmin"], j["id"]
                count += 1
    return count


def measure(item: tuple, out: Path = OUT) -> dict:
    path, label, mask = item
    j = read(path / "case.json")
    done = read(path / "done.json")
    r = read(path / "trial.json")
    assert j["fingerprint"] == done["fingerprint"] == r["fingerprint"]
    assert done["runtime_mu"] == j["exp"].get("mpc_mu")
    r.update(
        group=label,
        path=str(path),
        original=j["original"],
        done_sha256=sha(path / "done.json"),
        load_checks=demand_audit(path, j),
    )
    with np.load(path / "replay.npz") as z:
        t, phase, q = z["time_s"], z["phase"], z["object_q"]
        grip, hand, count = forces(path, mask, len(t))
        r.update(
            hand_contacts=hand,
            contact_rows=count,
            recorder_error_N=float(abs(grip - z["grip"]).max()),
            zero_frames=int((grip == 0).sum()),
        )
        r.update(motion(q, z["relative_palm"], phase))
    np.testing.assert_allclose(np.diff(t), 0.004, atol=1e-10, rtol=0)
    demand = targets(path, t, phase)
    r.update(dict.fromkeys(FORCE))
    r.update(peak_N=float(grip.max()), peak_when=str(phase[grip.argmax()]))
    for name in [*PHASES, "episode", "carry"]:
        idx = np.flatnonzero(phase == name)
        if name == "episode":
            idx = np.arange(1, len(t))
        if name == "carry":
            idx = np.flatnonzero(np.isin(phase, ["lift", "hold"]))
        r[name + "_seconds"] = float(idx.size * 0.004)
        if not idx.size:
            continue
        r[name + "_N"] = float(grip[idx].mean())
        r[name + "_Ns"] = float(grip[idx].sum() * 0.004)
        if name == "squeeze":
            r["observed_last_squeeze_N"] = float(grip[idx[-1]])
            if (phase == "lift").any():
                r["end_N"] = float(grip[idx[-1]])
                if idx.size >= 25:
                    r["last100_N"] = float(grip[idx[-25:]].mean())
        valid = idx[np.isfinite(demand[idx])]
        r[name + "_request_frames"] = len(valid)
        if valid.size:
            r[name + "_request_N"] = float(demand[valid].mean())
            r[name + "_on_request_N"] = float(grip[valid].mean())
            r[name + "_tracking_mae_N"] = float(np.abs(grip[valid] - demand[valid]).mean())
    r["integral_Ns"] = r.pop("episode_Ns")
    lift = np.flatnonzero(phase == "lift")
    zero = int(lift[0]) - 1 if lift.size else -1
    np.savez(out / "traces" / (j["id"] + ".npz"), grip=grip, target=demand, zero=zero)
    save(out / "cases" / (j["id"] + ".json"), r)
    return r


def key(r: dict) -> tuple:
    return tuple(r[k] for k in ("key", "candidate", "mass_g", "initial_sha256", "pre", "reset", "original"))


def groups(rows: list, field: str) -> dict:
    out = defaultdict(list)
    for r in rows:
        out[r[field]].append(r)
    return out


def stats(rows: list, fields: list) -> dict:
    out = {"n": len(rows), "success": sum(r["v5_clean"] for r in rows)}
    for k in fields:
        v = [r[k] for r in rows if r.get(k) is not None]
        out[k + "_n"] = len(v)
        data = (
            [np.mean(v), np.std(v, ddof=1) if len(v) > 1 else None, *np.percentile(v, [50, 95]), max(v)]
            if v
            else [None] * 5
        )
        for stat, x in zip(("mean", "sd", "median", "p95", "max"), data):
            out[k + "_" + stat] = float(x) if x is not None else None
    return out


def summaries(rows: list, fields: list, folder: Path) -> None:
    by = groups(rows, "group")
    ids = {key(r) for r in rows}
    assert len(ids) == 200 and all(len(v) == 200 and {key(r) for r in v} == ids for v in by.values())
    success = {g: {key(r) for r in v if r["v5_clean"]} for g, v in by.items()}
    common = set.intersection(*success.values())
    result = []
    for g, v in by.items():
        for field in ["all", "mass_g", "key"]:
            for value, sub in ({"all": v} if field == "all" else groups(v, field)).items():
                for cohort, sample in [
                    ("attempted", sub),
                    ("strict", [r for r in sub if r["v5_clean"]]),
                    ("failed", [r for r in sub if not r["v5_clean"]]),
                    ("matched", [r for r in sub if key(r) in common]),
                ]:
                    result.append(dict(group=g, split=field, value=value, cohort=cohort, **stats(sample, fields)))
    csvfile(folder / "distributions.csv", result)
    save(folder / "overall.json", [r for r in result if r["split"] == "all"])
    print(folder, "matched", len(common), flush=True)


def historical() -> None:
    """Recompute movement on all three legacy and all six friction runs."""
    folder = OUT / "historical"
    folder.mkdir(exist_ok=True, parents=True)
    rows = table(OLD / "results/1798440435457781872/trials.csv")
    assert len(rows) == len({r["id"] for r in rows}) == 1800
    with ThreadPoolExecutor(3) as pool:
        result = list(pool.map(history, rows))
    csvfile(folder / "movement.csv", result)
    save(folder / "movement.json", result)
    summaries(result, MOTION, folder)


def extract() -> None:
    """Read only published records. A restarted reader checks the previous completion hash."""
    for name in ("traces", "cases"):
        (OUT / name).mkdir(exist_ok=True, parents=True)
    jobs = read(D / "matrix.json")
    by_key = {k: masks(k) for k in {j["key"] for j in jobs}}
    todo = {case(D, j): (j["group"], by_key[j["key"]]) for j in jobs}
    for ref in read(D / "reuse.json"):
        p = Path(ref["path"])
        todo[p] = (ref["alias"], by_key[read(p / "case.json")["key"]])
    assert len(todo) == 1000
    with ThreadPoolExecutor(3) as pool:
        while todo:
            ready = []
            for p, (label, mask) in list(todo.items()):
                if not (p / "done.json").exists():
                    continue
                del todo[p]
                target = OUT / "cases" / (p.name + ".json")
                if target.exists() and (OUT / "traces" / (p.name + ".npz")).exists():
                    check(p / "done.json", read(target)["done_sha256"])
                else:
                    ready.append((p, label, mask))
            for i, r in enumerate(pool.map(measure, ready)):
                if i % 100 == 0:
                    print(r["id"], len(todo) + len(ready) - i - 1, "left", flush=True)
            if todo:
                if (D / "logs/exit").exists():
                    raise RuntimeError(f"Missing {len(todo)}")
                time.sleep(8)
    print("1000 complete", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    {"history": historical, "extract": extract}[sys.argv[1]]()
