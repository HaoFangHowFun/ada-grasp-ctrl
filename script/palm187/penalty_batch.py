"""Five-way Palm187 simulation on archived, immutable Group E plans."""

import csv
import fcntl
import os
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path
import numpy as np
from runner import ROOT, case, completed, digest, execute, signature, write
from provenance import check, inputs, read, sha
from decay_batch import A, B, W, CFG
from decay import DESIGN

BASE = ROOT.parent / "palm187_slip_decay"
OLD = BASE / "output/palm187_decay"
D = ROOT / "output/palm187_overgrip"
WEIGHTS = dict(C=0.01, D=0.1, E=1.0)
SMOKE = {("can_c0251", 100), ("can_c0251", 800), ("jar_c0212", 600), ("jar_c0241", 800)}


def prepare() -> list:
    """Authenticate both baseline archives before generating resumable jobs."""
    env = inputs(B)
    check(W / "unified/settings.json", env["physics"])
    os.environ.update(B=str(B), W=str(W), RUN="unified", O=CFG["sources"])
    sys.path.extend([str(B / "tools"), str(W / "tools")])
    from trials import group  # noqa: F401
    from closing import clock

    old = read(OLD / "source.json")
    assert (
        digest(old)
        == read(OLD / "run_manifest.yaml")["source"]
        == "6e774b8b8b7d127b138f461bddf07af40f638f6ca2f16380560b6207760ca7ea"
    )
    for k, v in old.items():
        check(BASE / k, v)
    src = {k: sha(ROOT / k) for k in [*old, "script/palm187/penalty_batch.py"]}
    assert {k for k in old if old[k] != src[k]} == {
        "script/palm187/trials.py",
        "script/palm187/evaluation.py",
        "src/ada_grasp_ctrl/dual_mpc/native_force.py",
    }
    matrix = {j["fingerprint"]: j for j in read(A / "matrix.json") if j["group"] == "C"}
    refs, jobs = [], []
    with (OLD / "analysis/trials.csv").open() as f:
        verified = {r["id"]: r for r in csv.DictReader(f)}
    for j in read(OLD / "matrix.json"):
        h = matrix[j["baseline_3x"]]
        for label, root, x in [("A", A, h), ("B", OLD, j)]:
            path = case(root, x)
            rec = verified[x["id"]]
            check(path / "done.json", rec["done_sha256"])
            done = completed(root, x)
            assert done and done["clean"] == int(rec["v5_clean"]) and rec["fingerprint"] == x["fingerprint"]
            assert x["initial_sha256"] == rec["initial_sha256"] and done["runtime_mu"] == 0.6
            refs.append(
                dict(
                    alias=label,
                    id=x["id"],
                    path=str(path),
                    fingerprint=x["fingerprint"],
                    done_sha256=rec["done_sha256"],
                    clean=done["clean"],
                )
            )
        assert j["decay"] == DESIGN and j["source"] == digest(old)
        assert j["config"]["environment"] == "simulation" and not j["config"]["controller"]["hardware_enable"]
        assert j["settings"]["lift_posture_group"] == "E" and j["exp"]["ratio"] == 1.0
        assert (
            j["closing"] == clock(3)
            and j["python"] == sys.version
            and j["exp"]["physical_mu"] == j["exp"]["mpc_mu"] == 0.6
        )
        assert all(j[k] == h[k] for k in h if k not in ["source", "id", "group", "fingerprint"])
        plan = Path(j["plan_path"])
        check(plan, j["plan"])
        check(W / "unified/review" / j["reset_path"], j["reset"])
        check(W / "unified/review" / read(plan)["reset_by_mass"][str(j["mass_g"])]["pregrasp"], j["pre"])
        check(Path(j["config"]["table_plane"]), j["table"])
        for g, ratio in WEIGHTS.items():
            z = dict(
                j,
                id=j["id"][:-1] + g,
                group=g,
                baseline_decay=j["fingerprint"],
                source=digest(src),
                excess_ratio=ratio,
                protocol=src["script/palm187/evaluation.py"],
            )
            z["fingerprint"] = signature(z)
            jobs.append(z)
    for name, v in jobs[0]["versions"].items():
        assert (version(name) if name != "pin" else __import__("pinocchio").__version__) == v
    assert [sum(x["clean"] for x in refs if x["alias"] == g) for g in "AB"] == [167, 166]
    assert len(jobs) == 600 and len(refs) == 400 and len({j["fingerprint"] for j in jobs + refs}) == 1000
    assert len({(j["candidate"], j["mass_g"]) for j in jobs}) == 200
    manifest = dict(
        config=CFG,
        design=DESIGN,
        weights=WEIGHTS,
        source=digest(src),
        baseline="a986750",
        analysis="7937528",
        decay="06249a4",
        trials=600,
        archived=400,
    )
    for name, value in [
        ("source.json", src),
        ("reuse.json", refs),
        ("matrix.json", jobs),
        ("run_manifest.yaml", manifest),
    ]:
        path = D / name
        if path.exists():
            assert read(path) == value, name
        else:
            write(path, value)
    print("Verified A and B, 400 done digests, raw files, identities, settings, 50 plans", digest(jobs))
    return jobs


def smoke_checks(jobs: list) -> None:
    """Check all diagnostic cases without imposing a success threshold on experimental results."""
    from matched import smoke_check

    checks = []
    for j in jobs:
        p = case(D, j)
        q = OLD / "cases" / j["baseline_decay"] / (j["id"][:-1] + "B")
        row = smoke_check(D, j)
        with np.load(p / "replay.npz") as y, np.load(q / "replay.npz") as x:
            n = np.flatnonzero(y["phase"] == "lift")[0]
            for k in ["qpos", "object_q", "grip", "command"]:
                np.testing.assert_array_equal(y[k][:n], x[k][:n])
        with (p / "objectives.csv").open() as f:
            vals = list(csv.DictReader(f))
        carry = [a for a in vals if a["phase"] in ("lift", "hold")]
        assert carry and all(float(a["w_plus"]) == j["excess_ratio"] and float(a["w_minus"]) == 1 for a in carry)
        assert all(not float(a["w_plus"] or 0) for a in vals if a not in carry)
        assert all(abs(float(a["reconstruction_error"])) < 1e-6 + 1e-9 * abs(float(a["objective"])) for a in carry)
        row.update(
            active=sum(float(a["excess"]) > 0 for a in carry),
            max_error=max(abs(float(a["reconstruction_error"])) for a in carry),
        )
        print(row)
        checks.append(row)
    assert all(sum(x["active"] for x in checks if x["id"].endswith(g)) for g in WEIGHTS)
    write(D / "smoke.json", checks)


if __name__ == "__main__":
    for name in ["pending", "logs", "cases"]:
        (D / name).mkdir(exist_ok=True, parents=True)
    lock = (D / "batch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    jobs = prepare()
    smoke = [j for j in jobs if (j["candidate"], j["mass_g"]) in SMOKE]
    assert len(smoke) == 12
    if sys.argv[1] in ("smoke", "run"):
        errors = execute(D, smoke, 4)
        if errors:
            raise RuntimeError(errors)
        smoke_checks(smoke)
    if sys.argv[1] == "run":
        import subprocess

        subprocess.run(["bash", "script/decay.sh", "penalty_replay", "--test"], check=True)
        errors = execute(D, jobs, 12)
        finished = [completed(D, j) for j in jobs]
        result = dict(
            expected=len(jobs),
            completed=sum(bool(r) for r in finished),
            errors=errors,
            missing=[j["id"] for j, r in zip(jobs, finished) if not r],
            outcomes=Counter(r["reason"] for r in finished if r),
            degraded=sum(r["solver_degraded"] for r in finished if r),
        )
        write(D / "run_report.json", result)
        print(result)
        sys.exit(int(bool(errors or result["degraded"] or result["missing"])))
