"""Run paired simulations on the published 3x plans without touching the archive."""

import csv
import fcntl
import os
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
from provenance import read, inputs, check, sha
from runner import ROOT, case, completed, digest, execute, signature, write
from decay import DESIGN

ARCHIVE = ROOT.parent / "palm187_fb63f81/output"
A = ARCHIVE / "palm187_closing_speed"
B = ARCHIVE / "benchmark600_187/validated"
D = ROOT / "output/palm187_decay"
W = ROOT.parent / "preflight_635096c/output/generalization"
CFG = dict(preflight=str(W), sources=str(ROOT.parent / "ada-grasp-ctrl/output"))


def prepare() -> list:
    """Verify archived identities, provenance and exact inputs before forking simulation workers."""
    env = inputs(B)
    check(W / "unified/settings.json", env["physics"])
    os.environ.update(B=str(B), W=str(W), RUN="unified", O=CFG["sources"])
    sys.path.extend([str(B / "tools"), str(W / "tools")])
    from trials import group  # noqa: F401
    from closing import clock

    old = read(A / "source.json")
    src = {
        k: sha(ROOT / k) for k in [*old, "script/palm187/decay.py", "script/palm187/decay_batch.py", "script/decay.sh"]
    }
    assert [k for k in old if src[k] != old[k]] == ["script/palm187/trials.py"]
    with (A / "analysis/raw_index.csv").open() as f:
        index = {r["id"]: r for r in csv.DictReader(f) if r["group"] == "C"}
    jobs, refs = [], []
    for j in read(A / "matrix.json"):
        if j["group"] != "C":
            continue
        p = case(A, j)
        row = index[j["id"]]
        check(p / "done.json", row["done_sha256"])
        done = completed(A, j)
        assert done and j["source"] == digest(old) and j["protocol"] == src["script/palm187/evaluation.py"]
        assert all(j[k] == row[k] for k in ("initial_sha256", "plan", "pre", "reset", "original", "fingerprint"))
        assert j["config"]["environment"] == "simulation" and not j["config"]["controller"]["hardware_enable"]
        assert j["settings"]["lift_posture_group"] == "E" and j["exp"]["ratio"] == 1.0
        assert j["exp"]["physical_mu"] == j["exp"]["mpc_mu"] == done["runtime_mu"] == 0.6
        assert j["closing"] == clock(3) and j["python"] == sys.version
        plan = Path(j["plan_path"])
        check(plan, j["plan"])
        check(W / "unified/review" / j["reset_path"], j["reset"])
        check(W / "unified/review" / read(plan)["reset_by_mass"][str(j["mass_g"])]["pregrasp"], j["pre"])
        check(Path(j["config"]["table_plane"]), j["table"])
        refs.append(
            dict(
                alias="A",
                id=j["id"],
                path=str(p),
                fingerprint=j["fingerprint"],
                done_sha256=row["done_sha256"],
                clean=done["clean"],
            )
        )
        b = dict(j, id=j["id"][:-1] + "B", group="B", decay=DESIGN, baseline_3x=j["fingerprint"], source=digest(src))
        b["fingerprint"] = signature(b)
        jobs.append(b)
    for name, v in jobs[0]["versions"].items():
        assert (version(name) if name != "pin" else __import__("pinocchio").__version__) == v
    assert len(index) == len(jobs) == len({(j["candidate"], j["mass_g"]) for j in jobs}) == 200
    assert len({j["plan"] for j in jobs}) == 50 and sum(r["clean"] for r in refs) == 167
    for name, value in [
        ("source.json", src),
        ("matrix.json", jobs),
        ("reuse.json", refs),
        (
            "run_manifest.yaml",
            dict(
                config=CFG,
                design=DESIGN,
                source=digest(src),
                baseline="a986750",
                analysis="7937528",
                trials=200,
                archived=200,
            ),
        ),
    ]:
        path = D / name
        if path.exists():
            assert read(path) == value, name
        else:
            write(path, value)
    print("Verified 200 archived trials, 50 frozen plans and B identities", digest(jobs))
    return jobs


def verify_smoke(smoke: list) -> None:
    """Check demand, contact data, stable timing and bitwise agreement until first decay."""
    from matched import smoke_check

    checks = []
    for j in smoke:
        result = smoke_check(D, j)
        p = case(D, j)
        a = A / "cases" / j["baseline_3x"] / (j["id"][:-1] + "C")
        ds = [s["diagnostics"] for s in read(p / "mpc_episode.json")["steps"] if "load_ref" in s["diagnostics"]]
        decays = [s for s in ds if s["decay_mode"] == "decay"]
        assert ds and all(
            s["grip_ok"] and s["opposed"] and not s["valid_events"] and s["stable_s"] >= 0.5 - 1e-9 for s in decays
        )
        with np.load(p / "replay.npz") as b, np.load(a / "replay.npz") as z:
            n = np.searchsorted(b["time_s"], decays[0]["time_s"] + 1e-9) if decays else len(b["time_s"])
            for k in ["qpos", "command", "grip", "object_q"]:
                np.testing.assert_array_equal(b[k][:n], z[k][:n])
        result.update(decays=len(decays), identical_steps=int(n))
        print(result)
        checks.append(result)
    assert any(k["decays"] for k in checks)
    write(D / "smoke.json", checks)


if __name__ == "__main__":
    for folder in ("cases", "pending", "logs"):
        (D / folder).mkdir(exist_ok=True, parents=True)
    lock = (D / "batch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    jobs = prepare()
    smoke = [j for j in jobs if j["candidate"] in ("can_c0251", "book_c0255") and j["mass_g"] in (100, 800)]
    assert len(smoke) == 4
    if sys.argv[1] in ("smoke", "run"):
        errors = execute(D, smoke, 4)
        if errors:
            raise RuntimeError(errors)
        verify_smoke(smoke)
    if sys.argv[1] == "run":
        errors = execute(D, jobs, 10)
        finished = [completed(D, j) for j in jobs]
        result = dict(
            attempted=len(jobs),
            completed=sum(bool(r) for r in finished),
            errors=errors,
            outcomes=Counter(r["reason"] for r in finished if r),
            degraded=sum(r["solver_degraded"] for r in finished if r),
        )
        write(D / "run_report.json", result)
        print(result)
        sys.exit(1 if errors or result["degraded"] or result["completed"] != len(jobs) else 0)
