"""Run and resume the offline fixed-force mug study from the frozen v5 inputs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from ada_grasp_ctrl.paths import project_root, resolve_external_root

ROOT = project_root()
V5 = ROOT / "output/me231a_v5/20261213_154008"
PRIMARY = ("c0263", "c0245", "c0233", "c0249", "c0255")
RESERVE = ("c0200", "c0237", "c0269", "c0272")
MASSES = (400, 600, 800)
COARSE = (10, 15, 20, 25, 30, 35)
PILOTS = [(400, 15, "c0263"), (600, 15, "c0263"), (600, 25, "c0263")]
Key = tuple[int, int, str]


def read(path: Path) -> dict:
    """Load a local JSON record."""
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    """Identify a frozen input."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(out: Path) -> None:
    """Check every v5 reference before launching the primary group."""
    eligible = read(V5 / "eligible.json")
    (out / "plans").mkdir(parents=True, exist_ok=True)
    checked = {}
    for pose in PRIMARY:
        plan = V5 / "plans" / f"mug_{pose}.json"
        dest = out / "plans" / plan.name
        if not dest.exists():
            shutil.copyfile(plan, dest)
        data = read(dest)
        if sha(dest) != eligible[plan.stem] or data["workflow"] != "me231a_grasp" or data["end_stage"] != "hold":
            raise ValueError(dest)
        for name, digest in data["references"].items():
            if name not in checked:
                checked[name] = sha(Path(name))
            if checked[name] != digest:
                raise ValueError(name)


def folder(out: Path, key: Key) -> Path:
    """Map a unique mass, force and pose to its trial directory."""
    return out / "raw" / "{}_{}_{}".format(*key)


def validate(dest: Path, digest: str, key: Key) -> None:
    """Check completion, plan, measured mass and live controller settings."""
    mass, force, pose = key
    done = read(dest / "done.json")
    case = read(dest / "case.json")
    episode = read(dest / "mpc_episode.json")
    mpc = read(dest / "execution_report.json")["mpc"]
    values = {s["diagnostics"]["final_sum_force"] for s in episode["steps"] if "final_sum_force" in s["diagnostics"]}
    if not (
        done["plan_sha256"] == case["plan_sha256"] == digest
        and done["mass_g"] == mass
        and case["candidate_id"] == "right:right_full:" + pose
        and case["actual_kg"] == mass / 1000
        and mpc["controller"] == done["method"] == "coorgrasp"
        and values == {force}
        and case["settings"]["target_normal_force"] == mpc["target_normal_force"] == force
    ):
        raise ValueError(f"Mismatch for {dest}: {values}")


def batch(out: Path, keys: list[Key], workers: int) -> None:
    """Run independent v5 subprocesses and preserve incomplete attempts."""

    def execute(key: Key) -> bool:
        mass, force, pose = key
        plan = out / "plans" / f"mug_{pose}.json"
        digest = sha(plan)
        dest = folder(out, key)
        if (dest / "done.json").exists():
            try:
                validate(dest, digest, key)
                return True
            except (ValueError, KeyError, OSError) as exc:
                print("Invalid", dest, exc, flush=True)
        if dest.exists():
            dest.rename(out / f"incomplete_{dest.name}_{time.time_ns()}")
        dest.mkdir(parents=True)
        cmd = [sys.executable, "script/mug_fixed_trial.py", str(plan), digest, str(dest), str(mass), str(force)]
        with (dest / "run.log").open("w") as log:
            run = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        try:
            run.check_returncode()
            validate(dest, digest, key)
        except (subprocess.CalledProcessError, ValueError, KeyError, OSError) as exc:
            print(dest, exc, flush=True)
            return False
        print(dest.name, read(dest / "done.json")["status"], flush=True)
        return True

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(execute, dict.fromkeys(keys)))
    if not all(results):
        raise RuntimeError("Inspect incomplete trial logs and resume")


def refine(out: Path, workers: int) -> None:
    """Bracket the first primary crossing, then check its neighbors on all nine poses."""
    from mug_fixed_metrics import outcome

    counts = {}

    def measure(groups: list[tuple[int, int]], expanded: bool = False) -> None:
        poses = PRIMARY + RESERVE if expanded else PRIMARY
        keys = [(m, n, c) for m, n in groups for c in poses]
        batch(out, keys, workers)
        for m, n in groups:
            for cohort in (PRIMARY, poses) if expanded else (PRIMARY,):
                if (m, n, len(cohort)) not in counts:
                    k = sum(outcome(folder(out, (m, n, c)))["clean"] for c in cohort)
                    counts[m, n, len(cohort)] = k
                    print("score", m, n, k, len(cohort), flush=True)

    measure(list(product(MASSES, COARSE)))
    measure([(m, 5) for m in MASSES if counts[m, 10, 5] >= 4])
    fine = []
    for m in MASSES:
        first = next((n for n in COARSE if counts[m, n, 5] >= 4), None)
        if first and counts.get((m, 5, 5), 0) < 4:
            fine.extend((m, n) for n in range(first - 4, first))
    measure(fine)
    if not (out / "reserves.json").exists():
        subprocess.run([sys.executable, "script/mug_fixed_reserves.py", str(out)], check=True, cwd=ROOT)
    for pose in RESERVE:
        if sha(out / "plans" / f"mug_{pose}.json") != read(out / "reserves.json")[pose]:
            raise ValueError(f"Changed reserve plan for {pose}")
    centers = {}
    for m in MASSES:
        scores = {n: k for (g, n, size), k in counts.items() if g == m and size == 5}
        centers[m] = min(n for n, k in scores.items() if k >= min(4, max(scores.values())))
    measure([(m, n) for m, c in centers.items() for n in (c - 1, c, c + 1) if 5 <= n <= 35], True)
    while True:
        extend = []
        for m in MASSES:
            tested = {n: k for (g, n, size), k in counts.items() if g == m and size == 9}
            passed = [n for n, k in tested.items() if k >= 7]
            if passed and min(passed) == min(tested) and min(passed) > 5:
                extend.append((m, min(passed) - 1))
            elif not passed and max(tested) < 35:
                extend.append((m, max(tested) + 1))
        if not extend:
            break
        measure(extend, True)
    upper = []
    for m in MASSES:
        passed = [n for (g, n, size), k in counts.items() if g == m and size == 9 and k >= 7]
        if passed and min(passed) < 35 and (m, min(passed) + 1, 9) not in counts:
            upper.append((m, min(passed) + 1))
    measure(upper, True)


def main() -> None:
    """Start a new study or continue the specified run."""
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", type=str)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    out = resolve_external_root("output") / "mug_fixed_grip_sweep" / args.run_id
    if Path(args.run_id).name != args.run_id or args.run_id in ("", ".", ".."):
        parser.error("run_id must be a single directory name")
    prepare(out)
    batch(out, PILOTS, args.workers)
    from mug_fixed_report import publish, audited_trial

    for key in PILOTS:
        audited_trial(folder(out, key), sha(out / "plans" / "mug_c0263.json"))
    refine(out, args.workers)
    raise SystemExit(publish(out, args.workers))


if __name__ == "__main__":
    main()
