"""Run only the four new Position groups using immutable Palm187 archives."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import csv
import fcntl
from importlib.metadata import version
from itertools import combinations
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import yaml
from ada_grasp_ctrl.paths import resolve_external_root
from ada_grasp_ctrl.pipeline.simulation_plan import reference
from provenance import check, inputs, read, sha
from runner import ROOT, case, completed, digest, execute, signature, validate, write

CFG = ROOT / "config/benchmarks/position_speed.yaml"
GROUPS = [f"{c}x{s}" for c in ("P100", "P200", "LA06") for s in (1, 2, 3)]
ARCHIVES = {
    "friction": {"B": "P100x1", "C": "P200x1"},
    "matched": {"LA06": "LA06x1"},
    "closing": {"B": "LA06x2", "C": "LA06x3"},
}
DURATION = {1: 2.2, 2: 1.1, 3: 0.8}


def scaled(plan: dict, speed: int) -> dict:
    """Keep the single linear segment and let the existing timed executor dwell at its endpoint."""
    if speed not in DURATION or plan["stage_completion"] != "timed" or plan["reference_hz"] != 50:
        raise ValueError("Expected a timed 50 Hz Palm187 Position plan and a speed of 1, 2 or 3")
    private = deepcopy(plan)
    stages = private["schedule"]["stages"]
    assert [s["phase"] for s in stages] == ["pregrasp", "grasp", "squeeze", "lift", "hold"]
    assert stages[0]["duration_s"] == 0.4 and stages[3]["segment_durations_s"] == [0.1] * 50
    assert stages[4]["duration_s"] == 2
    start = 0.4
    for i, stage in enumerate(stages[1:], 1):
        duration = stage["duration_s"]
        total = duration
        if i <= 2:
            assert duration == 2.2 and stage["segment_durations_s"] == [2.2]
            duration = 2.2 / speed
            total = DURATION[speed]
            stage.update(duration_s=duration, segment_durations_s=[duration], required_durations_s={"right": duration})
        stage.update(stage_start_time=start, stage_end_time=start + duration, settled_time=start + total)
        start += total
    return private


def samples(plan: dict, stage: dict, speed: int) -> np.ndarray:
    """Sample the original path on every 4 ms physics tick, clamping before the dwell."""
    return np.array(
        [reference(plan, stage, min(2.2, k * speed / 250)) for k in range(round(250 * DURATION[speed]) + 1)]
    )


def derive(plan: dict, speed: int, path: Path) -> None:
    """Check both clocks and exact endpoints and persist the derived plan."""
    result = scaled(plan, speed)
    for src, dst in zip(plan["schedule"]["stages"][1:3], result["schedule"]["stages"][1:3]):
        expected = samples(plan, src, speed)
        actual = (
            samples(result, dst, speed)
            if speed == 1
            else np.array([reference(result, dst, k / 250) for k in range(len(expected))])
        )
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(actual[[0, -1]], expected[[0, -1]])
        assert abs(dst["settled_time"] - dst["stage_start_time"] - DURATION[speed]) < 1e-12
    write(path, result)


def verify_position(p: Path, j: dict, speed: int) -> dict:
    """Check actual clocks, reference execution, friction, scoring identity and no feedback."""
    done = read(p / "done.json")
    trial = read(p / "trial.json")
    assert done["decisions"] == done["solves"] == trial["command_solves"] == 0 and done["runtime_mu"] is None
    assert not (p / "mpc_episode.json").exists() and not j["settings"]["enabled"] and j["control"] is None
    assert not trial["solver_degraded"] and done["clean"] == trial["v5_clean"]
    ex = read(p / "execution_report.json")
    assert ex["experiment"]["gains"] == j["gains"] and ex["timestep_s"] == 0.004 and ex["reference_hz"] == 50
    with np.load(p / "contacts.npz") as c:
        assert (c["friction"] == [0.6, 0.6, 0.02, 0.0001, 0.0001]).all()
        assert len(c["offsets"]) == done["frames"] + 1
    with np.load(p / "replay.npz") as z:
        phase, cmd = z["phase"], z["command"]
        assert len(phase) == done["frames"]
        np.testing.assert_allclose(np.diff(z["time_s"]), 0.004, atol=1e-10, rtol=0)
    original = read(Path(j.get("parent_plan_path", j["plan_path"])))
    times = {}
    for stage in original["schedule"]["stages"]:
        name = stage["phase"]
        x = cmd[phase == name, 28:56]
        if name == "pregrasp":
            x = x[1:]
        closing = name in ("grasp", "squeeze")
        secs = DURATION[speed] if closing else stage["duration_s"]
        times[name] = len(x) / 250
        assert len(x) <= round(secs * 250)
        if trial["v5_clean"] or (trial["lift_entered"] and name in ("pregrasp", "grasp", "squeeze")):
            assert len(x) == round(secs * 250), (j["id"], times)
        if closing and len(x):
            expected = samples(original, stage, speed)[1 : len(x) + 1, 28:]
            np.testing.assert_allclose(x, expected, rtol=0, atol=1e-10, err_msg=j["id"])
        if len(x) == round(secs * 250):
            np.testing.assert_allclose(x[-1], stage["arms"]["right"]["positions_rad"], rtol=0, atol=1e-10)
    return dict(id=j["id"], reason=done["reason"], frames=len(phase), seconds=times, solves=0)


def build(cfg: dict, b: Path, d: Path, workers: int) -> list:
    """Verify published primary keys and source inventories before cloning Position jobs."""
    env = inputs(b)
    w = resolve_external_root("data", cfg["preflight"])
    check(w / "unified/settings.json", env["physics"])
    for name in ("runtime.json", "manifest.json", "SHA256SUMS"):
        check(w / "unified/review" / name, sha(b / "review" / name))
    os.environ.update(B=str(b), W=str(w), RUN="unified", O=str(resolve_external_root("data", cfg["sources"])))
    sys.path.extend([str(b / "tools"), str(w / "tools")])
    from trials import group  # noqa: F401
    from physics import resolve

    runtime = read(b / "review/runtime.json")
    expected = {(g, m): resolve(runtime, e, m) for g, e in cfg["experiments"].items() for m in cfg["masses"]}
    indices = {}
    archived = []
    sources = {}
    for name, groups in ARCHIVES.items():
        meta = cfg["reuse"][name]
        root = resolve_external_root("data", meta["root"])
        for f in ("matrix", "source"):
            check(root / (f + ".json"), meta[f])
        source = read(root / "source.json")
        sources[name] = digest(source)
        if name == "closing":
            for file, h in source.items():
                check(ROOT / file, h)
        if "index" in meta:
            path = root / "analysis/raw_index.csv"
            check(path, meta["index"])
            with path.open() as f:
                indices[name] = {r["fingerprint"]: r for r in csv.DictReader(f)}
        archived.extend((name, root, j, groups[j["group"]]) for j in read(root / "matrix.json") if j["group"] in groups)
    assert len(archived) == len({j["fingerprint"] for _, _, j, _ in archived}) == 1000
    source.update({k: sha(ROOT / k) for k in ["script/palm187/position_speed.py", "script/palm187_position.sh"]})
    code = digest(source)
    for pkg, v in archived[0][2]["versions"].items():
        assert (version(pkg) if pkg != "pin" else __import__("pinocchio").__version__) == v

    def verify(item: tuple) -> dict:
        name, root, j, label = item
        index = indices["closing" if name == "closing" else "matched"][j["fingerprint"]]
        p = case(root, j)
        assert Path(index["path"]) == p and j["id"] == index["id"]
        check(p / "done.json", index["done_sha256"])
        done = completed(root, j)
        assert done and j["source"] == sources[name] and j["baseline"] == env["contract"]
        assert j["python"] == sys.version and j["protocol"] == sha(ROOT / "script/palm187/evaluation.py")
        assert j["model"] == env["models"][j["key"]]
        check(Path(j["plan_path"]), j["plan"])
        check(Path(j["config"]["table_plane"]), j["table"])
        check(b / "review" / j["reset_path"], j["reset"])
        plan = read(Path(j["plan_path"]))
        check(b / "review" / plan["reset_by_mass"][str(j["mass_g"])]["pregrasp"], j["pre"])
        trial = read(p / "trial.json")
        assert trial["initial_sha256"] == j["initial_sha256"] == index["initial_sha256"]
        assert j["exp"]["physical_mu"] == 0.6 and j["config"]["environment"] == "simulation"
        assert not j["config"]["controller"]["hardware_enable"]
        if name == "friction":
            assert index["group"] == label[:-2] and j["method"] == "position"
            verify_position(p, j, 1)
        else:
            assert j["method"] == "load_adaptive" and j.get("closing", {"speed": 1})["speed"] == int(label[-1])
            assert done["runtime_mu"] == 0.6 and j["exp"]["ratio"] == 1
            with np.load(p / "contacts.npz") as c:
                assert (c["friction"] == [0.6, 0.6, 0.02, 0.0001, 0.0001]).all()
        return dict(
            alias=label,
            id=j["id"],
            fingerprint=j["fingerprint"],
            path=str(p),
            done_sha256=index["done_sha256"],
            clean=done["clean"],
        )

    with ThreadPoolExecutor(4) as pool:
        refs = list(pool.map(verify, archived))
    assert Counter(r["alias"] for r in refs if r["clean"]) == dict(
        P100x1=148, P200x1=185, LA06x1=171, LA06x2=168, LA06x3=167
    )
    print("Verified 1000 archived fingerprints, raw files, friction and initial states", flush=True)
    paired = defaultdict(dict)
    for _, _, j, label in archived:
        paired[j["key"], j["candidate"], j["mass_g"]][label] = j
    assert len(paired) == 200 and Counter(k[0] for k in paired) == {key: 20 for key in env["models"]}
    assert Counter(k[1] for k in paired) == {k[1]: 4 for k in paired}
    plans = d / "preflight" / code
    plans.mkdir(exist_ok=True, parents=True)
    paths = {}
    jobs = []
    for (key, candidate, mass), rows in sorted(paired.items()):
        assert len(rows) == 5
        for field in "original reset pre initial_sha256 model asset table gains seed versions".split():
            assert all(j[field] == rows["P100x1"][field] for j in rows.values()), (candidate, field)
        for label, e in cfg["experiments"].items():
            base = rows[label[:-1] + "1"]
            speed = int(label[-1])
            assert base["exp"] == e and expected[label, mass] == (base["config"], base["settings"], base["control"])
            ident = (base["plan"], speed)
            if ident not in paths:
                paths[ident] = plans / f"{candidate}_{label}.json"
                derive(read(Path(base["plan_path"])), speed, paths[ident])
            job = dict(
                base,
                group=label,
                id=f"{candidate}_{mass}_{label}",
                source=code,
                position_clock=dict(version=1, speed=speed, nominal_s=2.2 / speed, executed_s=DURATION[speed]),
                plan=sha(paths[ident]),
                plan_path=str(paths[ident]),
                parent_plan=base["plan"],
                parent_plan_path=base["plan_path"],
                parent_fingerprint=base["fingerprint"],
            )
            job["fingerprint"] = signature(job)
            jobs.append(job)
    assert len(paths) == 200 and len(jobs) == 800 and len({j["fingerprint"] for j in jobs + refs}) == 1800
    write(d / "source.json", source)
    write(d / "reuse.json", refs)
    write(d / "matrix.json", jobs)
    write(
        d / "run_manifest.yaml",
        dict(
            config=cfg,
            workers=workers,
            source=code,
            trials=800,
            archived=1000,
            plans=len(paths),
            groups=GROUPS,
            archive_sources=sources,
        ),
    )
    print("Checked 200 derived plans and 800 new identities", code, flush=True)
    return jobs


def main() -> int:
    """Use the standard Palm187 lock, smoke, process pool and result publisher."""
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["preflight", "smoke", "run", "resume", "status", "report", "replay"])
    parser.add_argument("--port", type=int, default=8089)
    a = parser.parse_args()
    cfg = yaml.safe_load(CFG.read_text())
    validate(cfg)
    assert list(cfg["experiments"]) == ["P100x2", "P100x3", "P200x2", "P200x3"]
    assert cfg["masses"] == [100, 400, 600, 800]
    cfg["comparisons"] = list(combinations(GROUPS, 2))
    b = resolve_external_root("data", cfg["baseline"])
    d = resolve_external_root("output", cfg["output"])
    for root in [b, *[resolve_external_root("data", cfg["reuse"][k]["root"]) for k in ARCHIVES]]:
        if d.is_relative_to(root) or root.is_relative_to(d):
            raise ValueError("Output overlaps archive")
    for folder in ("cases", "pending", "logs"):
        (d / folder).mkdir(exist_ok=True, parents=True)
    if a.action == "replay":
        from viewer import serve

        serve(cfg, b, d, a.port)
        return 0
    if a.action == "status":
        done = [read(case(d, j) / "done.json") for j in read(d / "matrix.json") if (case(d, j) / "done.json").exists()]
        print(len(done), "/ 800", Counter(x["id"].split("_")[-1] for x in done), Counter(x["reason"] for x in done))
        return 0
    lock = (d / "batch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    workers = min(cfg["workers"], max(1, len(os.sched_getaffinity(0)) - 2))
    if (d / "PAUSE").exists():
        raise ValueError("PAUSE present")
    jobs = build(cfg, b, d, workers)
    if a.action == "preflight":
        return 0
    errors = []
    if a.action != "report":
        smoke = [j for j in jobs if j["candidate"] == "can_c0251" and j["mass_g"] in (100, 800)]
        assert len(smoke) == 8
        errors = execute(d, smoke, workers)
        if errors:
            raise RuntimeError(errors)
        checks = [verify_position(case(d, j), j, j["position_clock"]["speed"]) for j in smoke]
        assert not execute(d, smoke, workers)
        write(d / "smoke.json", checks)
        print("Verified eight smoke records and resume", flush=True)
        if a.action == "smoke":
            return 0
        errors = execute(d, jobs, workers)
    from report import report

    return report(cfg, b, d, jobs, errors)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(2)
