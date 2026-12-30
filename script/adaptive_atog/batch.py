"""Create the frozen index and execute a selected wave of isolated trials."""

from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
import sys
import subprocess
import time
from pathlib import Path
import numpy
import scipy
import mujoco
import viser
import yaml
from frames import GROUPS, POSES, folder, read
from ada_grasp_ctrl.paths import project_root
from ada_grasp_ctrl.dual_mpc import load_adaptive
from adaptive_contact_sweep import sha

ROOT = Path(os.environ["ATOG_ROOT"])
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
        variant="AToG-v1",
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
        A_W_Ncm=[[0.0005] * 3 + [0.00002] * 3, [0.00002, 0.00002, 0] + [0.0000008] * 3],
        BG_W_Ncm=[[1] * 6, [1, 1, 0, 1, 1, 1]],
        BG_joint=0.01,
        CG_soft=0.1,
        ABC_floor=5,
        DG_ramp=[0.2, 5, 5.2],
        gate=4.75,
        AD="D4",
        E="max(5,gamma*abs(Fz)/mu)",
        F="=5",
        G="=15",
        gamma=[1.2, 0.2, 2.0],
        code={f: sha(HERE / f) for f in ["trial_atog.py", "formula.py", "legacy.py"]},
    )
    index = []
    first = [("c0263", 600), ("c0249", 800), ("c0245", 800)]
    pairs = first + [(p, m) for m in (600, 800, 400) for p in POSES if (p, m) not in first]
    for pose, m in pairs:
        for g in GROUPS:
            path = folder(ROOT, pose, m, g)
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
                r.update(outcome=info["status"], rejected=info["rejected"], error=info["error"] or "NA")
        (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2))
        (ROOT / "run_manifest.yaml").write_text(yaml.safe_dump(manifest))
        with (ROOT / "raw_index.csv").open("w") as file:
            w = csv.DictWriter(file, list(dict.fromkeys(k for r in index for k in r)))
            w.writeheader()
            w.writerows(index)

    if (ROOT / "manifest.json").exists():
        prev = read(ROOT / "manifest.json")
        import ast

        archived = ROOT / "collision_runner.py"
        if archived.exists() and sha(archived) == prev["settings"]["code"]["trial_atog.py"]:
            assert ast.dump(ast.parse(archived.read_text())) == ast.dump(
                ast.parse((HERE / "trial_atog.py").read_text())
            )
            config["code"]["trial_atog.py"] = sha(archived)
        assert prev["settings"] == config and prev["inputs"] == refs
        if wave == "resume" and all((Path(r["run_path"]) / "ready.json").exists() for r in index):
            print("All 105 trials already published. No writes.")
            sys.exit(int(any(r.get("rejected") for r in prev["rows"])))
    update()

    def one(r):
        path = Path(r["run_path"])
        if (path / "ready.json").exists():
            return
        if path.exists():
            path.rename(ROOT / f"incomplete_{r['pose']}_{r['mass_g']}_{r['group']}_{time.time_ns()}")
        args = [r["pose"], str(r["mass_g"]), r["group"]]
        with (ROOT / ("_".join(args) + ".log")).open("w") as log:
            code = subprocess.call(
                [sys.executable, str(HERE / "trial_atog.py"), *args], stdout=log, stderr=subprocess.STDOUT
            )
        print(*args, code, (path / "ready.json").exists(), flush=True)

    tasks = {"pilot": index[:7], "second": index[7:21], "resume": index, "all": index, "init": []}[wave]
    with ThreadPoolExecutor(int(os.getenv("WORKERS", 7))) as pool:
        for _ in pool.map(one, tasks):
            update()
    sys.exit(int(any(r.get("rejected") or r["status"] != "new" for r in tasks)))


if __name__ == "__main__":
    main(sys.argv[1])
