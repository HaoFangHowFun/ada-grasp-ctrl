"""Run only new MPC cases and link verified Position records without re-keying them."""

from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import csv
from pathlib import Path
import numpy as np

from ada_grasp_ctrl.paths import resolve_external_root
from runner import build, case, completed, execute, write
from provenance import read, check

REFERENCE = {"CG19": "D", "LA03": "E", "LA06": "F"}


def compare(j: dict, old: dict, position: dict) -> None:
    """Require the exact D/E/F settings apart from the approved differences."""
    e = j["exp"]
    assert e["ratio"] == 1 and j["plan"] == position["plan"]
    assert e["physical_mu"] == old["exp"]["physical_mu"] and e["torsion"] == 0.02
    assert e["mpc_mu"] == old["exp"]["mpc_mu"]
    assert j["control"]["friction_cone_mu"] == e["mpc_mu"]
    for k in "key candidate mass_g original asset model table reset pre initial_sha256 protocol baseline versions seed".split():
        assert j[k] == old[k] == position[k], (j["id"], k)
    for k in ("method", "gains", "kp"):
        assert j[k] == old[k]
    cfg, settings, ctrl = (deepcopy(old[k]) for k in ("config", "settings", "control"))
    cfg["uniform_scene_mu"] = e["physical_mu"]
    settings["squeeze_reference_ratio"] = 1.0
    if j["method"] == "load_adaptive":
        settings["unified_mu"] = True
        assert settings["lift_posture_group"] == "E" and settings["adaptive_profile"] == "WR-REF-NATIVE"
    else:
        cfg["mpc"]["target_normal_force"] = settings["target_normal_force"] = ctrl["final_sum_force"] = 19.0
        settings["overrides"] = [
            s.replace("final_sum_force=15.0", "final_sum_force=19.0") for s in settings["overrides"]
        ]
    for k, expected in zip(("config", "settings", "control"), (cfg, settings, ctrl)):
        assert j[k] == expected, (j["id"], k, [i for i in expected if expected[i] != j[k].get(i)])


def link_positions(cfg: dict, d: Path, jobs: list) -> None:
    """Validate published IDs, hashes, scores, all friction channels and paired states."""
    reuse = cfg["reuse"]
    root = resolve_external_root("data", reuse["root"])
    check(root / "matrix.json", reuse["matrix_sha256"])
    table = {(r["candidate"], r["mass_g"], r["group"]): r for r in read(root / "matrix.json")}
    assert len(table) == 1200 and len(jobs) == 600
    with (root / reuse["results"] / "trials.csv").open() as f:
        scores = {r["id"]: r for r in csv.DictReader(f)}
    selected = {}
    for j in jobs:
        pair = (j["candidate"], j["mass_g"])
        pos = table[pair + ("B",)]
        compare(j, table[pair + (REFERENCE[j["group"]],)], pos)
        for label, group in reuse["groups"].items():
            row = table[pair + (group,)]
            assert row["exp"] == cfg["experiments"][label]
            assert all(
                row[k] == pos[k]
                for k in ("key", "pre", "reset", "initial_sha256", "original", "gains", "config", "model", "protocol")
            )
            selected[pair + (label,)] = (label, row)

    def verify(item: tuple) -> dict:
        label, row = item
        p = case(root, row)
        done = completed(root, row)
        score = scores[row["id"]]
        assert done and done["solves"] == 0 and done["clean"] == int(score["v5_clean"])
        check(p / "done.json", score["done_sha256"])
        check(Path(row["plan_path"]), row["plan"])
        assert score["fingerprint"] == row["fingerprint"] and score["initial_sha256"] == row["initial_sha256"]
        with np.load(p / "contacts.npz") as z:
            fr = z["friction"]
            assert (fr == [0.6, 0.6, 0.02, 0.0001, 0.0001]).all()
        return dict(
            alias=label,
            id=row["id"],
            fingerprint=row["fingerprint"],
            path=str(p),
            done_sha256=score["done_sha256"],
            clean=done["clean"],
            contacts=len(fr),
        )

    with ThreadPoolExecutor(5) as pool:
        rows = list(pool.map(verify, selected.values()))
    assert len(rows) == 400 and [sum(x["clean"] for x in rows if x["alias"] == k) for k in ("P100", "P200")] == [
        148,
        185,
    ]
    write(d / "reuse.json", rows)
    print("verified 400 Position cases", sum(x["contacts"] for x in rows), "contacts", flush=True)


def smoke_check(d: Path, j: dict) -> dict:
    """Check the live cone, adaptive demand reconstruction, recording and strict outcome."""
    done = completed(d, j)
    p = case(d, j)
    mu = j["exp"]["mpc_mu"]
    assert done and done["runtime_mu"] == mu and done["solves"] > 0
    trial = read(p / "trial.json")
    assert trial["v5_clean"] == done["clean"] and trial["initial_sha256"] == j["initial_sha256"]
    with np.load(p / "replay.npz") as z, np.load(p / "contacts.npz") as c:
        assert len(z["qpos"]) == done["frames"] and len(c["offsets"]) == done["frames"] + 1
        assert (c["friction"] == [0.6, 0.6, 0.02, 0.0001, 0.0001]).all()
    steps = read(p / "mpc_episode.json")["steps"]
    count = 0
    for s in steps:
        a = s["diagnostics"]
        if "load_ref" in a:
            assert a["fmin"] == max(5.0, 1.2 * max(abs(a["hand_fz"]), a["memory"] or 0.0) / mu) + a["slip_n"]
            count += 1
    assert not count or j["method"] == "load_adaptive"
    return dict(
        id=j["id"],
        mu=mu,
        load_checks=count,
        frames=done["frames"],
        reason=done["reason"],
        target=j["settings"]["target_normal_force"],
    )


def benchmark(cfg: dict, a: Namespace, b: Path, d: Path, workers: int) -> int:
    """Keep a single complete matrix across smoke, run, resume and report."""
    if any(getattr(a, k) for k in ("groups", "objects", "grasps", "controllers", "masses")):
        raise ValueError("Use the complete force-matched matrix to preserve pairing")
    assert cfg["reuse"]["groups"] == {"P100": "B", "P200": "C"}
    a.groups = list(REFERENCE)
    jobs = build(cfg, a, b, d, workers)
    link_positions(cfg, d, jobs)
    if a.action == "preflight":
        return 0
    errors = []
    if a.action != "report":
        smoke = [j for j in jobs if (j["candidate"], j["mass_g"]) in [("can_c0251", 100), ("can_c0251", 800)]]
        assert len(smoke) == 6
        errors = execute(d, smoke, workers)
        if errors:
            raise RuntimeError(errors)
        checks = [smoke_check(d, j) for j in smoke]
        assert not execute(d, smoke, workers)
        write(d / "smoke.json", checks)
        print("verified smoke and resume", checks, flush=True)
        if a.action == "smoke":
            return 0
        errors = execute(d, jobs, workers)
    from report import report

    return report(cfg, b, d, jobs, errors)
