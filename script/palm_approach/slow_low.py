"""Targeted low-speed check of the cases still violating pre-via contact at 5%."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import time
from .slow import OUT, dynamic, run_id, read, save, table, digest, trial, approved_batch
from .a1_analysis import records


def main():
    sig = run_id()
    assert sig == read(OUT / "sweep.json")["signature"] and read(OUT / "preflight.json")["dynamic_allowed"]
    subset = {r["fingerprint"] for r in records(OUT / "subset_32.csv") if r["transition"] == "1->0"}
    by_id = {v["fingerprint"]: v for v in approved_batch() if v["fingerprint"] in subset}
    assert len(by_id) == 32
    dynamic.imports()
    result = []
    jobs = []
    for name, pct, count in (("book_c0251", 4, 4), ("jar_c0237", 2, 3)):
        while True:
            recent = records(OUT / "sweep.csv")
            observed = [r for r in recent if r["candidate"] == name and r["percent"] == "5"]
            if len(observed) == count:
                break
            if (OUT / "logs/run.exit").exists():
                raise RuntimeError("Incomplete speed grid")
            time.sleep(4)
        todo = []
        for row in observed:
            case = row["fingerprint"]
            if row["collision_ok"] == "True" or any(r["qualified"] == "1" and r["fingerprint"] == case for r in recent):
                continue
            todo.append(by_id[case])
            jobs.append(dict(key=dynamic.name(by_id[case]), percent=pct))
        save(OUT / "extra_low.json", jobs)
        with ProcessPoolExecutor(3) as pool:
            tasks = [pool.submit(trial, v, pct, sig) for v in todo]
            for task in as_completed(tasks):
                r = task.result()
                result.append(r)
                print(len(result), r["candidate"], r["mass_g"], r["percent"], r["reason"], r["qualified"], flush=True)
                table("extra_low.csv", result)
    assert sig == run_id()
    save(OUT / "extra_low.done.json", dict(signature=sig, count=len(result), sha256=digest(OUT / "extra_low.csv")))


if __name__ == "__main__":
    main()
