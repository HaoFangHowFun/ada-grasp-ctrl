"""Versioned closing-speed experiment on frozen LA06 plans and reset states."""

from argparse import Namespace
from collections import Counter
from copy import deepcopy
import csv
from importlib.metadata import version
import os
from pathlib import Path
import sys

import numpy as np
from ada_grasp_ctrl.paths import resolve_external_root
from ada_grasp_ctrl.pipeline.mpc_episode import episode_references
from ada_grasp_ctrl.pipeline.simulation_plan import reference
from provenance import check, inputs, read, sha
from runner import ROOT, case, completed, digest, execute, signature, write


def clock(speed: int) -> dict:
    """Return phase-local increments, including the fractional tail and fixed wait."""
    if speed not in (1, 2, 3):
        raise ValueError(speed)
    n = (22 + speed - 1) // speed
    ramp = [5 / 22 * min(speed, 22 - i * speed) for i in range(n)]
    return dict(
        version=1,
        speed=speed,
        nominal_s=2.2 / speed,
        effective=22 / n,
        updates=n,
        wait=44,
        max_steps=2 * n + 44,
        increments=ramp * 2 + [5 * speed / 22] * 44,
    )


def scale_plan(plan: dict, timing: dict) -> None:
    """Retime the two linear segments in a private copy. MPC rounds up and holds the endpoint."""
    stages = plan["schedule"]["stages"]
    assert [s["phase"] for s in stages] == ["pregrasp", "grasp", "squeeze", "lift", "hold"]
    assert stages[0]["duration_s"] == 0.4 and stages[3]["segment_durations_s"] == [0.1] * 50
    assert stages[4]["duration_s"] == 2 and plan["reference_hz"] == 50
    start = 0.4
    for stage in stages[1:]:
        if stage["phase"] in ("grasp", "squeeze"):
            assert stage["segment_durations_s"] == [2.2] and stage["duration_s"] == 2.2
            dt = timing["nominal_s"]
            stage.update(duration_s=dt, segment_durations_s=[dt], required_durations_s={"right": dt})
        stage["stage_start_time"] = start
        start += stage["duration_s"]
        stage["stage_end_time"] = stage["settled_time"] = start


def validate_plan(plan: dict, timing: dict) -> None:
    """Verify original samples at 50 and 10 Hz, including padded execution."""
    scaled = deepcopy(plan)
    scale_plan(scaled, timing)
    n = timing["updates"]
    for i, path in enumerate(episode_references(scaled, "right", "grasp"), 1):
        src, dst = [p["schedule"]["stages"][i] for p in (plan, scaled)]
        original = np.array([reference(plan, src, min(k * timing["speed"] / 50, 2.2)) for k in range(5 * n + 1)])
        actual = np.array([reference(scaled, dst, k / 50) for k in range(5 * n + 1)])
        np.testing.assert_allclose(actual, original, rtol=0, atol=1e-14)
        np.testing.assert_allclose(path, original[5::5, 28:], rtol=0, atol=1e-14)
        np.testing.assert_array_equal(path[-1], src["arms"]["right"]["positions_rad"])


def build(cfg: dict, b: Path, d: Path, workers: int) -> list:
    """Verify the original archive and derive jobs without invoking candidate generation or planning."""
    reuse = cfg["reuse"]
    assert reuse["closing_v1"] == {"A": 1, "B": 2, "C": 3}
    base = resolve_external_root("data", reuse["root"])
    for file, field in [("matrix.json", "matrix"), ("source.json", "source"), ("analysis/raw_index.csv", "index")]:
        check(base / file, reuse[field + "_sha256"])
    env = inputs(b)
    w = resolve_external_root("data", cfg["preflight"])
    check(w / "unified/settings.json", env["physics"])
    for name in ("runtime.json", "manifest.json", "SHA256SUMS"):
        check(w / "unified/review" / name, sha(b / "review" / name))
    os.environ.update(B=str(b), W=str(w), RUN="unified", O=str(resolve_external_root("data", cfg["sources"])))
    sys.path.extend([str(b / "tools"), str(w / "tools")])
    from physics import resolve
    from trials import group  # noqa: F401

    runtime = read(b / "review/runtime.json")
    with (base / "analysis/raw_index.csv").open() as f:
        index = {r["id"]: r for r in csv.DictReader(f) if r["group"] == "LA06"}
    archive = read(base / "source.json")
    source = {name: sha(ROOT / name) for name in [*archive, "script/palm187/closing.py"]}
    for name, h in archive.items():
        if name not in {
            "script/palm187/trials.py",
            "script/palm187/runner.py",
            "src/ada_grasp_ctrl/dual_mpc/policy.py",
            "src/ada_grasp_ctrl/pipeline/native_adaptive.py",
        }:
            assert source[name] == h, name
    old = [j for j in read(base / "matrix.json") if j["group"] == "LA06"]
    assert len(old) == len(index) == len({j["fingerprint"] for j in old}) == 200
    assert Counter(j["key"] for j in old) == {key: 20 for key in env["models"]}
    assert cfg["masses"] == [100, 400, 600, 800]
    assert len({(j["candidate"], j["mass_g"]) for j in old}) == 200
    assert set(Counter(j["candidate"] for j in old).values()) == {4}
    for name, v in old[0]["versions"].items():
        assert (version(name) if name != "pin" else __import__("pinocchio").__version__) == v
    settings = {g: resolve(runtime, cfg["experiments"]["A"], g) for g in cfg["masses"]}
    jobs, refs, plans = [], [], set()
    for j in old:
        p = case(base, j)
        r = index[j["id"]]
        check(p / "done.json", r["done_sha256"])
        done = completed(base, j)
        assert done and done["runtime_mu"] == 0.6 and j["source"] == digest(archive)
        assert j["baseline"] == env["contract"] and j["python"] == sys.version
        assert all(j[k] == r[k] for k in ("original", "reset", "pre", "initial_sha256", "fingerprint"))
        assert all(e == j["exp"] for e in cfg["experiments"].values())
        assert settings[j["mass_g"]] == (j["config"], j["settings"], j["control"])
        check(Path(j["plan_path"]), j["plan"])
        check(b / "review" / j["reset_path"], j["reset"])
        check(Path(j["config"]["table_plane"]), j["table"])
        plan = read(Path(j["plan_path"]))
        check(b / "review" / plan["reset_by_mass"][str(j["mass_g"])]["pregrasp"], j["pre"])
        if j["plan"] not in plans:
            for speed in (1, 2, 3):
                validate_plan(plan, clock(speed))
            plans.add(j["plan"])
        refs.append(
            dict(
                alias="A",
                id=j["id"],
                path=str(p),
                fingerprint=j["fingerprint"],
                done_sha256=r["done_sha256"],
                clean=done["clean"],
            )
        )
        for label, speed in (("B", 2), ("C", 3)):
            job = dict(
                j,
                id=j["id"].removesuffix("LA06") + label,
                group=label,
                source=digest(source),
                closing=clock(speed),
                parent_fingerprint=j["fingerprint"],
            )
            job["fingerprint"] = signature(job)
            jobs.append(job)
    assert len(plans) == 50 and sum(r["clean"] for r in refs) == 171
    assert len({j["fingerprint"] for j in jobs + old}) == 600
    write(d / "source.json", source)
    write(d / "reuse.json", refs)
    write(d / "matrix.json", jobs)
    write(
        d / "run_manifest.yaml",
        dict(
            config=cfg,
            workers=workers,
            source=digest(source),
            trials=400,
            archived=200,
            verified_plans=len(plans),
            clocks=[clock(s) for s in (1, 2, 3)],
        ),
    )
    print("verified 200 LA06, 50 plans, 400 new identities", digest(source), flush=True)
    return jobs


def benchmark(cfg: dict, a: Namespace, b: Path, d: Path, workers: int) -> int:
    """Run smoke cases once and resume only missing jobs."""
    if any(getattr(a, k) for k in ("groups", "objects", "grasps", "controllers", "masses")):
        raise ValueError("Closing speed requires the complete matched matrix")
    jobs = build(cfg, b, d, workers)
    if a.action in ("audit", "preflight"):
        return 0
    errors = []
    if a.action != "report":
        from matched import smoke_check
        from closing_metrics import inspect_case

        smoke = [j for j in jobs if j["candidate"] == "can_c0251" and j["mass_g"] in (100, 800)]
        assert len(smoke) == 4
        errors = execute(d, smoke, workers)
        if errors:
            raise RuntimeError(errors)
        checks = [smoke_check(d, j) for j in smoke]
        for j in smoke:
            inspect_case(case(d, j), j["group"], d / "smoke")
        assert not execute(d, smoke, workers)
        write(d / "smoke.json", checks)
        print("Smoke and resume verified", checks, flush=True)
        if a.action == "smoke":
            return 0
        errors = execute(d, jobs, workers)
    from report import report

    return report(cfg, b, d, jobs, errors)
