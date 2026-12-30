"""Run the missing Time-opt controls and the new Cruise clocks to PD only."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import traceback
from pathlib import Path
from unittest.mock import patch
import numpy as np
import mujoco as mj

from . import weld_run
from .weld_inputs import build
from .batch import digest
from .cruise_geometry import ROOT, METHODS, read, save, checked, RUN, inputs
from .weld_scene import SOLREF, SOLIMP


def trial(row: dict, method: str) -> dict:
    dest = ROOT / method
    name = row["candidate"]
    plan = dest / "plans" / name
    cert = read(plan / "certificate.json")
    assert cert["source"] == row["trajectory"] and cert["method"] == method

    def factory(item: dict, folder: Path) -> object:
        # Keep the original frozen scene and the shared approach-only driver.
        e = build(row, folder)
        with np.load(checked(plan / "ref.npz", item["trajectory"])) as z:
            new = dict(z)
        np.testing.assert_array_equal(new["q"][[0, -1]], e.approach["q"][[0, -1]])
        assert np.all(new["q"][int(new["bound"]) :, 34:] == e.scene.goal[34:])
        assert e.dt == 0.004 and e.reference_hz == 50 and e.substeps == 5
        e.approach = new
        return e

    assert not (dest / "trials" / (name + "_100")).exists()
    with patch.object(weld_run, "build", factory), patch.object(weld_run, "DEST", dest):
        result = weld_run.run(dict(row, trajectory=cert["new_sha"]))
    return result


def pair(row: dict) -> dict:
    name = row["candidate"]
    data = {}
    for method in METHODS:
        try:
            result = trial(row, method)
            result["status"] = "success" if result["passed"] else "failure"
        except Exception:
            result = dict(candidate=name, status="execution_error", error=traceback.format_exc())
        data[method] = result
    save(ROOT / "pairs" / (name + ".json"), data)
    return data


def main() -> int:
    rows = read(ROOT / "population.json")
    assert inputs() == rows
    files = [p for p in Path(__file__).parent.glob("cruise_*.py")] + [
        Path(weld_run.__file__),
        ROOT / "windows.csv",
        ROOT / "population.json",
    ]
    for row in rows:
        for method in METHODS:
            d = ROOT / method / "plans" / row["candidate"]
            meta = read(d / "plan.json")
            cert = read(d / "certificate.json")
            assert meta["status"] in ("solved", "original_tied_or_faster")
            checked(d / "ref.npz", cert["new_sha"])
            checked(d / "clock.npz", meta["hash"])
            files.extend([d / "certificate.json", d / "plan.json"])
    assert all(not any((ROOT / m / "trials").iterdir()) for m in METHODS)
    save(
        ROOT / "run_manifest.yaml",
        dict(
            methods=METHODS,
            output=str(ROOT),
            source_weld=str(RUN),
            seed=187,
            execution_seed=4,
            mass_g=100,
            window_fraction=[0.2, 0.8],
            exceptions=[],
            solref=SOLREF,
            solimp=SOLIMP,
            torquescale=1,
            mujoco=mj.__version__,
            dt=0.004,
            reference_hz=50,
            mpc=False,
            workers=7,
            source_hashes={str(p): digest(p) for p in files},
        ),
    )
    done = {}
    with ProcessPoolExecutor(7) as pool:
        jobs = {pool.submit(pair, row): row["candidate"] for row in rows}
        for job in as_completed(jobs):
            name = jobs[job]
            done[name] = job.result()
            for method, item in done[name].items():
                if item["status"] != "success":
                    with (ROOT / "failures.jsonl").open("a") as f:
                        print(json.dumps(dict(item, method=method)), file=f)
            save(ROOT / "run_report.json", dict(finished=len(done), pairs=done))
            print(
                len(done),
                name,
                [(v["status"], v.get("reason", v.get("error"))) for v in done[name].values()],
                flush=True,
            )
    return int(any(v["status"] == "execution_error" for a in done.values() for v in a.values()))


if __name__ == "__main__":
    raise SystemExit(main())
