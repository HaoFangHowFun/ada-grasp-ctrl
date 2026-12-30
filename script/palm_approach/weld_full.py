"""Continue the reviewed weld approach into the unmodified Palm187 MPC stages."""

import hashlib
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import mujoco
import numpy as np
from . import dynamic
from .batch import digest, table
from .frozen import read, save
from .weld_full_inputs import DEST, RUN, SOLIMP, SOLREF, build, population


def manifest() -> dict:
    files = [
        Path(__file__),
        Path(__file__).with_name("weld_full_inputs.py"),
        DEST / "verified.json",
        RUN / "models.json",
    ]
    details = dict(
        runtime=dynamic.runtime_id(),
        hashes={str(p): digest(p) for p in files},
        mujoco=mujoco.__version__,
        solref=list(SOLREF),
        solimp=list(SOLIMP),
        torquescale=1,
        dt=0.004,
        seed=4,
        speed=1.0,
        trajectory_seed=187,
        mass_g=[100, 400, 600, 800],
        count=200,
        previous_approach=str(RUN),
        matched_pd=str(dynamic.OUT),
        correction=False,
        workers=8,
    )
    details["signature"] = hashlib.sha256(json.dumps(details, sort_keys=True).encode()).hexdigest()
    return details


def run(v: dict, sig: str) -> dict:
    path = DEST / "trials" / dynamic.name(v)
    if path.exists() and not (path / "done.json").exists():
        raise RuntimeError(f"Review incomplete episode {path} before proceeding")
    return dynamic.run_one(v, sig, DEST, executor_factory=build)


def validate_first(v: dict) -> None:
    key = dynamic.name(v)
    release = read(DEST / "trials" / key / "release.json")
    assert release["before"] == release["after"] and release["pd_restored"] and not release["weld_after"]
    with np.load(DEST / "trials" / key / "replay.npz") as f, np.load(RUN / "trials" / key / "replay.npz") as g:
        n = len(g["time_s"])
        for field in ("time_s", "qpos", "qvel"):
            np.testing.assert_array_equal(f[field][:n], g[field])
        assert f["phase"][n] == "grasp" and f["pd_active"][n:].all() and not f["weld_active"][n:].any()
        print("Previous Weld50 prefix reproduced exactly", key, n)


def main() -> None:
    rows = population()
    assert rows == read(DEST / "verified.json")
    meta = manifest()
    sig = meta["signature"]
    target = DEST / "run_manifest.yaml"
    if target.exists():
        assert read(target)["signature"] == sig
    save(target, meta)
    (DEST / "trials").mkdir(exist_ok=True)
    dynamic.imports(DEST)
    completed = {}
    start = time.monotonic()

    def record(r: dict) -> None:
        completed[r["fingerprint"]] = r
        ordered = [completed[v["fingerprint"]] for v in rows if v["fingerprint"] in completed]
        table(DEST / "execution_200.csv", ordered)
        save(
            DEST / "progress.json",
            dict(
                signature=sig,
                finished=len(ordered),
                task=sum(x["task"] for x in ordered),
                elapsed_s=time.monotonic() - start,
            ),
        )
        print(len(ordered), r["candidate"], r["mass_g"], r["reason"], round(r["wall_s"], 2), flush=True)

    with ProcessPoolExecutor(meta["workers"]) as pool:
        record(pool.submit(run, rows[0], sig).result())
        validate_first(rows[0])
        futures = {pool.submit(run, v, sig): v for v in rows[1:]}
        for job in as_completed(futures):
            try:
                record(job.result())
            except Exception:
                print(dynamic.name(futures[job]))
                traceback.print_exc()
    failed = [r for r in completed.values() if not r["task"]]
    (DEST / "failures.jsonl").write_text("".join(json.dumps(r) + "\n" for r in failed))
    summary = read(DEST / "progress.json")
    summary.update(
        missing=[dynamic.name(v) for v in rows if v["fingerprint"] not in completed],
        degraded=sum(r["solver_degraded"] for r in completed.values()),
        unchanged=manifest() == meta,
    )
    save(DEST / "run_report.json", summary)
    assert len(completed) == 200 and summary["unchanged"] and not summary["degraded"]


if __name__ == "__main__":
    main()
