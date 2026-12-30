"""Run the staged matrix in tmux. Check existing signatures before scheduling missing trials."""

import fcntl
import sys
from search import next_points
import json
from multiprocessing import get_context
from experiment import adaptive, arms, completed, digest, fixed, root, source, worker
from freeze import D, freeze, GRID
from provenance import read
from runner import write

SRC = digest(source())
WORKERS = 9


def execute(jobs: list) -> None:
    todo = [j for j in jobs if not completed(root(j), j)]
    print("Remaining", len(todo), "/", len(jobs))
    if todo:
        errors = []
        with get_context("fork").Pool(min(len(todo), WORKERS), maxtasksperchild=1) as pool:
            for result in pool.imap_unordered(worker, todo):
                if result:
                    errors.append(result)
                    with (D / "execution_errors.jsonl").open("a") as f:
                        print(json.dumps(result), file=f)
                    print(result)
        if errors:
            raise RuntimeError("See execution_errors.jsonl")


def main() -> None:
    lock = (D / "batch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    a = [adaptive(j, SRC) for j in read(D / "inputs.json")]
    pilot = [j for j in a if j["key"] == "can" and j["mass_g"] in [100, 200, 800]]
    execute(pilot)
    for j in pilot:
        arms(j)
    smoke = [fixed(j, {100: 2, 200: 8, 800: 40}[j["mass_g"]], SRC) for j in pilot]
    execute(smoke)
    from check import audit

    results = [audit(j, True) for j in [next(j for j in pilot if j["mass_g"] == 200), *smoke]]
    print(results)
    freeze("smoke_matrix.json", results)
    print("Smoke ready")
    freeze("source.json", source())
    freeze(
        "run_manifest.yaml",
        dict(
            source=SRC,
            workers=WORKERS,
            base="7c90aba",
            archive="a986750",
            grid=GRID,
            conditions=25,
            archived=20,
            closing=3,
            friction=0.6,
            mu=0.6,
            seed=4,
            mode="simulation",
            target_margin_N=0.2,
        ),
    )
    execute(a)
    for j in a:
        arms(j)
    matrix = list(a)
    by_name = {j["id"]: {} for j in a}
    for i in range(8):
        add = []
        for j in a:
            grid = GRID[j["mass_g"]]
            chosen = grid if not i else next_points(grid, by_name[j["id"]])
            add.extend((j["id"], t, fixed(j, t, SRC)) for t in chosen)
        if not add:
            break
        jobs = [x[2] for x in add]
        freeze(f"wave_{i}.json", jobs)
        print("Wave", i, len(jobs), flush=True)
        execute(jobs)
        for name, t, j in add:
            assert t not in by_name[name]
            by_name[name][t] = completed(D, j)["clean"]
        matrix.extend(jobs)
    else:
        raise RuntimeError("Search did not finish")
    freeze("matrix.json", matrix)
    assert len(matrix) == len({j["fingerprint"] for j in matrix})
    results = [completed(root(j), j) for j in matrix]
    degraded = [r for r in results if r["solver_degraded"]]
    report = dict(
        expected=len(matrix),
        completed=len(results),
        errors=[],
        missing=[],
        archived=20,
        new=len(results) - 20,
        coarse=125,
        fine=len(results) - 150,
        degraded=len(degraded),
    )
    with (D / "failures.jsonl").open("w") as f:
        for r in degraded:
            print(json.dumps({k: r[k] for k in ["id", "reason", "fingerprint", "status", "solver_degraded"]}), file=f)
    write(D / "run_report.json", report)
    print(report)
    sys.exit(int(bool(degraded)))


if __name__ == "__main__":
    main()
