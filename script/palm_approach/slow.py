"""Paired A1 time scaling on the LA06 success to A1 failure subset only."""

import gc
import os
import hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from . import dynamic, a1_analysis
from .batch import archive, digest, signature, table
from .frozen import BY_ID, OUT, checked, read, save, FrozenScene
from .preflight import approved_batch
from ada_grasp_ctrl.motion_planning.continuous_approach import certify, clock
from ada_grasp_ctrl.motion_planning.palm_approach import Geometry, DT

BASE = Path(os.environ["BASE"])
RATES = (90, 75, 60, 50, 40, 30, 20, 10)
WORKERS = 7


def population():
    rows = approved_batch()
    assert read(OUT / "preflight.json") == dict(signature=signature(), executor_checks=200, dynamic_allowed=True)
    old = read(BASE / "progress.json")
    assert old["finished"] == 200 and old["task"] == 137 and not old["pending"]
    chosen = []
    for v in rows:
        key = dynamic.name(v)
        d = read(BASE / "trials" / key / "done.json")
        assert d["signature"] == old["signature"] and d["trajectory"] == v["trajectory"]
        r = d["row"]
        assert r["fingerprint"] == BY_ID[key]["fingerprint"] == v["fingerprint"]
        assert r["baseline"] == int(BY_ID[key]["v5_clean"])
        if r["baseline"] and not r["task"]:
            assert read(Path(BY_ID[key]["path"]) / "trial.json")["v5_clean"]
            chosen.append(v)
    assert len(chosen) == 32 and len({v["candidate"] for v in chosen}) == 12
    paired = [r for r in a1_analysis.records(BASE / "paired_200.csv") if r["transition"] == "1->0"]
    assert {r["fingerprint"] for r in paired} == {v["fingerprint"] for v in chosen}
    table("subset_32.csv", paired)
    return chosen


def run_id():
    return hashlib.sha256(
        (dynamic.runtime_id() + digest(Path(__file__)) + digest(Path(a1_analysis.__file__))).encode()
    ).hexdigest()


def trial(v, pct, sig):
    assert 0 < pct < 100
    key = dynamic.name(v)
    path = OUT / f"p{pct:02d}"
    for folder in ("trials", "archive", "refs"):
        (path / folder).mkdir(exist_ok=True, parents=True)
    target = path / "refs" / (key + ".npz")
    cert = target.with_suffix(".json")
    if not cert.exists():
        with np.load(checked(OUT / "plans" / v["candidate"] / v["file"], v["trajectory"])) as src:
            ref = {k: src[k] for k in ("points", "ticks", "a1")}
            end = len(src["q"]) - 1
            b = round(int(src["bound"]) * 20 / pct) * 5
            length = round(end * 20 / pct) * 5
            ref.update(duration_ticks=length, bound=b, outer=b)
            g = Geometry(FrozenScene(BY_ID[key]))
            # Use the approved shared command, leaving the mass-specific measured reset untouched.
            g.start = src["q"][0].copy()
            g.scene.check_support()
            g.collision_only = True
            info, data = certify(g, ref)
            del g
            gc.collect()
            np.testing.assert_allclose(data["q"][[0, b, -1]], src["q"][[0, int(src["bound"]), -1]], rtol=0, atol=1e-10)
            _, rate, _, _ = clock(ref, np.array([0, length * DT]))
            h = archive(dict(**ref, **data), target)
            save(
                cert,
                dict(
                    signature=sig,
                    source=v["trajectory"],
                    trajectory=h,
                    percent=pct,
                    actual_percent=100 * end / length,
                    rate_min=min(rate),
                    rate_max=max(rate),
                    info=info,
                ),
            )
    c = read(cert)
    assert c["source"] == v["trajectory"] and c["signature"] == sig and c["percent"] == pct
    item = dict(v, file=str(checked(target, c["trajectory"])), trajectory=c["trajectory"])
    dynamic.run_one(item, sig, path)
    gc.collect()
    r = a1_analysis.one(item, path, sig)
    r.update(
        percent=pct,
        actual_percent=c["actual_percent"],
        ref_peak_mm_s=c["info"]["connector_peak_mm_s"],
        ref_duration_s=c["info"]["duration_s"],
        qualified=int(r["task"] and r["collision_ok"] and r["speed_ok"]),
    )
    return r


def main():
    rows = population()
    sig = run_id()
    dynamic.imports()
    results = []
    save(
        OUT / "sweep.json",
        dict(
            signature=sig,
            rates=RATES,
            workers=WORKERS,
            base=str(BASE),
            seed=4,
            refine="Step 5pp above fastest task and qualified, up to next grid point. Try 5% if none.",
        ),
    )

    def batch(jobs, label):
        save(OUT / (label + ".json"), [dict(key=dynamic.name(v), percent=p) for v, p in jobs])
        for index in range(0, len(jobs), 3 * WORKERS):
            with ProcessPoolExecutor(WORKERS) as pool:
                pending = [pool.submit(trial, v, p, sig) for v, p in jobs[index : index + 3 * WORKERS]]
                for f in as_completed(pending):
                    r = f.result()
                    results.append(r)
                    print(
                        len(results),
                        r["percent"],
                        r["candidate"],
                        r["mass_g"],
                        r["reason"],
                        r["task"],
                        r["qualified"],
                        round(r["wall_s"], 1),
                        flush=True,
                    )
                    table("sweep.csv", results)

    batch([(v, p) for p in RATES for v in rows], "coarse")
    extra = []
    for v in rows:
        sample = [r for r in results if r["fingerprint"] == v["fingerprint"]]
        rates = set()
        for metric in ("task", "qualified"):
            best = max((r["percent"] for r in sample if r[metric]), default=0)
            upper = min(p for p in (*RATES, 100) if p > best)
            rates.update(range(best + 5, upper, 5))
        extra.extend((v, p) for p in sorted(rates, reverse=True))
    batch(extra, "refine")
    assert run_id() == sig and len(results) == len({(r["fingerprint"], r["percent"]) for r in results})
    save(
        OUT / "complete.json",
        dict(signature=sig, count=len(results), cases=len(rows), sha256=digest(OUT / "sweep.csv")),
    )


if __name__ == "__main__":
    main()
