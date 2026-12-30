"""Complete the shared 15% grid point between the two best common Task rates."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from .slow import OUT, dynamic, run_id, read, save, table, digest, trial, approved_batch
from .a1_analysis import records


def main():
    sig = run_id()
    assert sig == read(OUT / "sweep.json")["signature"]
    assert read(OUT / "preflight.json")["dynamic_allowed"]
    subset = {r["fingerprint"] for r in records(OUT / "subset_32.csv") if r["transition"] == "1->0"}
    cleared = approved_batch()
    selected = [v for v in cleared if v["fingerprint"] in subset]
    assert len(selected) == len(subset) == 32
    covered = {x["key"] for x in read(OUT / "refine.json") if x["percent"] == 15}
    jobs = [v for v in selected if dynamic.name(v) not in covered]
    assert len(jobs) + len(covered) == 32
    save(OUT / "extra15.json", [dict(key=dynamic.name(v), percent=15) for v in jobs])
    dynamic.imports()
    result = []
    for i in range(0, len(jobs), 9):
        with ProcessPoolExecutor(3) as pool:
            tasks = [pool.submit(trial, v, 15, sig) for v in jobs[i : i + 9]]
            for task in as_completed(tasks):
                r = task.result()
                result.append(r)
                print(len(result), r["candidate"], r["mass_g"], r["reason"], r["qualified"], flush=True)
                table("extra15.csv", result)
    assert sig == run_id()
    save(OUT / "extra15.done.json", dict(signature=sig, count=len(result), sha256=digest(OUT / "extra15.csv")))


if __name__ == "__main__":
    main()
