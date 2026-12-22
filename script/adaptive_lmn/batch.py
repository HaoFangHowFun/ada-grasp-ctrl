"""Create the frozen index and execute a selected wave of isolated trials."""

from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
import sys
import subprocess
from pathlib import Path
import numpy
import scipy
import mujoco
import viser
import yaml
from timing import STEP
from frames import BASE, GROUPS, POSES, folder, read
from ada_grasp_ctrl.paths import project_root
from ada_grasp_ctrl.dual_mpc import load_adaptive
from adaptive_contact_sweep import sha

ROOT = Path(os.environ["LMN_ROOT"])
HERE = Path(__file__).resolve().parent
OLD = project_root() / "output/adaptive_squeeze_contact/20261220_223500"
ABC = project_root() / "output/adaptive_force_cost_abc/20261221_111530"


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def main(wave):
    ROOT.mkdir(exist_ok=True, parents=True)
    frozen = read(OLD / "manifest.json")
    refs = frozen["files"].copy()
    for p in POSES:
        path = OLD / f"plans/P/mug_{p}.json"
        refs[str(path)] = frozen["plans"][p]["P"]
        refs.update(read(path)["references"])
    assert all(sha(Path(k)) == v for k, v in refs.items())
    config = dict(
        variant="LMN-v1",
        gains="A0",
        lift_segments_s={g: ([0.2] * 10 + [0.1] * 40 if g in "MN" else [0.1] * 50) for g in GROUPS},
        names=GROUPS,
        plan="P",
        squeeze_strategy="A",
        ratio=2,
        seed=0,
        threads=1,
        rates_hz=[250, 50, 10],
        mu=0.5,
        g=10,
        ftol=1e-6,
        maxiter=200,
        policy="hold_current",
        W_Ncm=[[1] * 6, [1, 1, 0, 1, 1, 1]],
        joint=0.01,
        tangent=0.1,
        ramp=[0.2, 5, 5.2],
        gate=4.75,
        wf=dict.fromkeys(GROUPS, 1.0),
        recontact=False,
        step=0.05,
        debounce=0.1,
        ratio_cap=2,
        velocity=[1, 100],
        smooth=10,
        slip=[0.005, 0.03, STEP, 20],
        memory=[0.1, 0.5],
        base=[5, 1.2],
        code={f: sha(HERE / f) for f in ["trial.py", "formula.py", "legacy.py", "control.py", "probe.py", "timing.py"]},
    )
    index = []
    first = [("c0263", 800), ("c0249", 800)]
    old = {
        (r["pose"], int(r["mass_g"])): r for r in csv.DictReader((BASE / "raw_index.csv").open()) if r["group"] == "I"
    }
    assert len(old) == 15
    pairs = first + [(p, m) for m in (600, 800, 400) for p in POSES if (p, m) not in first]
    for pose, m in pairs:
        for g in GROUPS:
            path = folder(ROOT, pose, m, g)
            if g == "I":
                row = old[pose, m].copy()
                assert path == Path(row["run_path"]) and row["inputs_hash"] == digest([refs, pose, m])
                if wave == "init":
                    for key, fn in [
                        ("replay_sha", "replay.npz"),
                        ("native_sha", "native.npz"),
                        ("scene_sha", "scene.mjb"),
                    ]:
                        assert sha(path / fn) == row[key]
                row.update(status="historical", mass_g=m, seed=0, exit_code=int(row["exit_code"]))
                index.append(row)
                continue
            index.append(
                dict(
                    batch_id=ROOT.name,
                    group=g,
                    pose=pose,
                    mass_g=m,
                    source_batch=ROOT.name,
                    source_group=g,
                    old_ABC={"A": "B", "B": "C"}.get(g, "NA"),
                    plan="P",
                    squeeze_strategy="A",
                    seed=0,
                    config_hash=digest([config, g]),
                    inputs_hash=digest([refs, pose, m]),
                    status="pending",
                    run_path=str(path),
                )
            )
    manifest = dict(
        schema_version=1,
        batch_id=ROOT.name,
        settings=config,
        inputs=refs,
        rows=index,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        python=sys.executable,
        version=sys.version,
        packages={m.__name__: [m.__version__, m.__file__] for m in [numpy, scipy, mujoco, viser]},
        module=load_adaptive.__file__,
    )

    def update():
        for r in index:
            path = Path(r["run_path"])
            ready = path / "ready.json"
            r["status"] = "new" if ready.exists() else "incomplete" if path.exists() else "pending"
            if ready.exists():
                info = read(ready)
                if r["group"] == "I":
                    r["status"] = "historical"
                r["run_id"] = info["run_id"]
                r.update(outcome=info["status"], rejected=info["rejected"], error=info["error"] or "NA")
        (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2))
        (ROOT / "run_manifest.yaml").write_text(yaml.safe_dump(manifest))
        with (ROOT / "raw_index.csv").open("w") as file:
            w = csv.DictWriter(file, list(dict.fromkeys(k for r in index for k in r)))
            w.writeheader()
            w.writerows(index)

    if (ROOT / "preflight/manifest.json").exists():
        initial = read(ROOT / "preflight/manifest.json")
        for a, b in zip(index, initial["rows"]):
            if b["status"] == "new":
                a.update(
                    exit_code=b["exit_code"],
                    config_hash=b["config_hash"],
                    runner_sha=initial["settings"]["code"]["trial.py"],
                )
    for a in index:
        if a["group"] != "I":
            a.setdefault("runner_sha", config["code"]["trial.py"])
    if (ROOT / "manifest.json").exists():
        prev = read(ROOT / "manifest.json")
        assert prev["settings"] == config and prev["inputs"] == refs
        for a, b in zip(index, prev["rows"]):
            if "exit_code" in b:
                a["exit_code"] = b["exit_code"]
        if wave == "resume" and all((Path(r["run_path"]) / "ready.json").exists() for r in index):
            print("All 60 trials already published. No writes.")
            sys.exit(int(any(r.get("rejected") for r in prev["rows"])))
    update()

    def one(r):
        path = Path(r["run_path"])
        if (path / "ready.json").exists():
            return
        assert not path.exists() and r["group"] != "I"
        args = [r["pose"], str(r["mass_g"]), r["group"]]
        with (ROOT / ("_".join(args) + ".log")).open("w") as log:
            code = subprocess.call(
                [sys.executable, str(HERE / "trial.py"), *args], stdout=log, stderr=subprocess.STDOUT
            )
        r["exit_code"] = code
        print(*args, code, (path / "ready.json").exists(), flush=True)

    tasks = {
        "pilot": index[:8],
        "second": index[8:12],
        "hij": [r for r in index if r["group"] != "K"],
        "resume": index,
        "all": index,
        "init": [],
    }[wave]
    tasks = [r for r in tasks if r["group"] != "I"]
    with ThreadPoolExecutor(int(os.getenv("WORKERS", 7))) as pool:
        for _ in pool.map(one, tasks):
            update()
    sys.exit(int(any(r.get("rejected") or r["status"] != "new" for r in tasks)))


if __name__ == "__main__":
    main(sys.argv[1])
