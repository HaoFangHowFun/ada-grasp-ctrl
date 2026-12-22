"""Freeze matched mug plans, run the adaptive contact study and verify resumes."""

from concurrent.futures import ThreadPoolExecutor
from itertools import product
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

import numpy as np
from ada_grasp_ctrl.paths import project_root, resolve_external_root

ROOT = project_root()
V5 = ROOT / "output/me231a_v5/20261213_154008"
POSES = ("c0263", "c0245", "c0233", "c0249", "c0255")
MASSES = (400, 600, 800)
PILOTS = [("c0263", m) for m in MASSES] + [("c0245", 600)]
ALL = list(product("PU", POSES, MASSES, "ABC"))
Key = tuple[str, str, int, str]


def read(p: Path) -> dict:
    return json.loads(p.read_text())


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def freeze(p: Path, v: object) -> None:
    if p.exists():
        if read(p) != v:
            raise ValueError(f"Changed frozen data: {p}")
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(v, indent=2, allow_nan=False) + "\n")


def plan(out: Path, family: str, pose: str) -> Path:
    return out / "plans" / family / f"mug_{pose}.json"


def folder(out: Path, key: Key) -> Path:
    f, c, m, s = key
    return out / "runs" / f / c / str(m) / s


def prepare(out: Path) -> dict:
    """Verify every raw native displacement and replace only the 22 right finger references."""
    from ada_grasp_ctrl.pipeline.simulation_plan import verify_plan
    from ada_grasp_ctrl.pipeline.mpc_episode import episode_references
    from ada_grasp_ctrl.grasp_selection.multi_arm import hand_names

    manifest = {}
    eligible = read(V5 / "eligible.json")
    for pose in POSES:
        p = plan(out, "P", pose)
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(V5 / "plans" / p.name, p)
        assert sha(p) == eligible[p.stem]
        original = read(p)
        verify_plan(original)
        src = Path(original["source"]) / "inference_native/original_auto.npz"
        with np.load(src) as native:
            i = int(pose[1:])
            assert native["type_ids"][i] == 3
            g, s = native["poses"][i, 1:, 7:29].astype(float)
        u = read(p)
        stages = u["schedule"]["stages"]
        assert tuple(stages[2]["arms"]["right"]["joint_names"][6:]) == tuple(hand_names("right"))
        assert len(stages[2]["waypoints_rad"]) == 1
        a, b = episode_references(original, "right", "grasp")
        np.testing.assert_allclose(a[-1, 6:], g, atol=1e-12, rtol=0)
        np.testing.assert_allclose(b[-1, 6:], g + 2 * (s - g), atol=1e-12, rtol=0)
        for stage in stages[2:]:
            arm = stage["arms"]["right"]
            for q in [arm["positions_rad"], *[row["right"] for row in stage["waypoints_rad"]]]:
                np.testing.assert_allclose(q[6:], b[-1, 6:], atol=1e-12, rtol=0)
                q[6:] = s.tolist()
            if stage["phase"] != "squeeze":
                arm["start_positions_rad"][6:] = s.tolist()
                stage["fixed_q56"][34:] = s.tolist()
        verify_plan(u)
        aa, bb = episode_references(u, "right", "grasp")
        np.testing.assert_array_equal(aa, a)
        np.testing.assert_array_equal(bb[:, :6], b[:, :6])
        np.testing.assert_allclose(bb[:, 6:] - g, (b[:, 6:] - g) / 2, atol=1e-12, rtol=0)
        up = plan(out, "U", pose)
        freeze(up, u)
        manifest[pose] = dict(
            P=sha(p),
            U=sha(up),
            native=str(src),
            native_sha256=sha(src),
            grasp=g.tolist(),
            single=s.tolist(),
            references=original["references"],
            initial=digest(original["initial_q56"]),
        )
    return manifest


def main() -> None:
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("action", choices=["baseline", "pilot", "all", "one", "report", "matrix"])
    parser.add_argument("--key", nargs=4, default=["P", "c0263", "600", "A"])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if not args.run_id or args.run_id in (".", "..") or Path(args.run_id).name != args.run_id:
        parser.error("Expected a run directory name")
    out = resolve_external_root("output") / "adaptive_squeeze_contact" / args.run_id
    plans = prepare(out)
    from ada_grasp_ctrl.pipeline import (
        simulation_executor,
        mpc_episode,
        squeeze_contact,
        load_feedback,
        me231a_recording,
    )
    from ada_grasp_ctrl.dual_mpc import load_adaptive
    import platform
    import importlib.metadata as packages

    modules = [simulation_executor, mpc_episode, squeeze_contact, load_feedback, me231a_recording, load_adaptive]
    paths = [Path(m.__file__).resolve() for m in modules] + [
        ROOT / "script" / p
        for p in ("run_me231a_v5.py", "adaptive_contact_trial.py", "report_me231a_v5.py", "plot_me231a.py")
    ]
    spec = dict(
        plans=plans,
        files={str(p): sha(p) for p in paths},
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        python=platform.python_version(),
        packages={k: packages.version(k) for k in ("numpy", "scipy", "mujoco", "torch")},
        seed=0,
        matrix=[list(k) for k in ALL],
        settings=dict(
            controller="load_adaptive",
            target_n=5,
            force_gate_n=4.75,
            hz=[10, 50, 250],
            friction=0.5,
            gains="A0",
            gravity_n_kg=10,
            search_s=2,
            delta=0.05,
            cap=2,
        ),
    )
    freeze(out / "manifest.json", spec)
    if not (out / "status.txt").exists():
        for name, opts in (("status", ["status", "--short"]), ("changes", ["diff", "--stat"])):
            (out / (name + ".txt")).write_bytes(subprocess.check_output(["git", *opts]))
    common = digest(spec)

    def execute(k: Key) -> bool:
        family, pose, mass, strategy = k
        dest = folder(out, k)
        inputs = digest([common, k])
        if (dest / "inputs.json").is_file():
            if read(dest / "inputs.json")["inputs_hash"] != inputs:
                raise ValueError(f"Changed trial inputs: {dest}")
            return True
        if dest.exists():
            dest.rename(out / f"incomplete_{family}_{pose}_{mass}_{strategy}_{time.time_ns()}")
        dest.mkdir(parents=True)
        cmd = [
            sys.executable,
            "script/adaptive_contact_trial.py",
            str(plan(out, family, pose)),
            plans[pose][family],
            str(dest),
            str(mass),
            inputs,
        ]
        with (dest / "run.log").open("w") as log:
            print(shlex.join(cmd), file=log, flush=True)
            status = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        print(k, read(dest / "done.json")["status"] if not status else "invalid", flush=True)
        return status == 0

    pilot = [("P", c, m, s) for c, m in PILOTS for s in "ABC"]
    if args.action == "one":
        f, c, m, s = args.key
        key = (f, c, int(m), s)
        if key not in ALL:
            parser.error("Unknown trial")
        jobs = [key]
    elif args.action == "report":
        jobs = []
    elif args.action in ("all", "matrix"):
        jobs = ALL
    else:
        jobs = [k for k in pilot if args.action == "pilot" or k[3] == "A"]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        if not all(list(pool.map(execute, jobs))):
            raise SystemExit(1)
    if args.action in ("all", "report"):
        from adaptive_contact_report import publish

        publish(out)
    if jobs:
        degraded = sum(bool(read(folder(out, k) / "execution_report.json")["mpc"]["solver_degraded"]) for k in jobs)
        if degraded:
            print(f"{degraded}/{len(jobs)} trials with solver degradation. Results retained.", file=sys.stderr)
            raise SystemExit(1)


if __name__ == "__main__":
    main()
