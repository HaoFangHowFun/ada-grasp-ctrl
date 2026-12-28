"""Prepare the fixed ME231A mug inputs and run the simulation validator without inference."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "examples/fixtures/me231a_mug_10deg/manifest-main.json"
PIN = "6def08d7ea2e91bbbd30c6dd3dacd8c16861af6c8bde74d051ff74690163717f"
PLAN = "simulation_plan.json"
B1 = [
    "--mpc",
    "--mpc-mode",
    "load_adaptive",
    "--v3",
    "--grip-weight",
    "0.002",
    "--finger-end-factor",
    "0.1",
    "--v4-row",
    "B1",
]
CASES = {
    "position": [],
    "coorgrasp": ["--mpc", "--mpc-mode", "coorgrasp"],
    "b1_video": B1,
    "b1_report": B1 + ["--config", "ramp_2.5.yaml"],
}


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def checked(path: Path, expected: str) -> bytes:
    content = path.read_bytes()
    if digest(content) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return content


def prepare(destination: Path) -> None:
    """Authenticate all inputs before writing any derived runtime paths or references."""
    files = json.loads(checked(INDEX, PIN))["files"]
    originals = {}
    copies = {}
    references = {str(INDEX): PIN}
    for entry in files:
        source = ROOT / entry["path"]
        content = checked(source, entry["sha256"])
        target = source
        if "runtime" in entry:
            target = destination / entry["runtime"]
            copies[target] = content
        else:
            references[str(source)] = entry["sha256"]
        originals[entry["original"]] = (target, entry.get("original_sha256", entry["sha256"]))

    # The endpoints depend on the scene. The reviewed plan depends on the endpoints.
    def order(path: Path) -> int:
        return {"placement_endpoint_preview.json": 1, PLAN: 2}.get(path.name, 0)

    destination.mkdir(parents=True, exist_ok=False)
    for path in sorted(copies, key=order):
        content = copies[path]
        if path.suffix in {".json", ".yaml"}:
            # YAML templates use the JSON subset. Escape user paths before substitution.
            for marker, root in ((b"@repo/", ROOT), (b"@run/", destination)):
                content = content.replace(marker, json.dumps(str(root))[1:-1].encode() + b"/")
        if order(path):
            record = json.loads(content)
            bound = {str(INDEX): PIN}
            for name, expected in record["references"].items():
                target, historical = originals[name]
                if historical != expected:
                    raise ValueError(f"Historical reference mismatch for {name}")
                bound[str(target)] = references[str(target)]
            if path.name == PLAN:
                bound.update(references)
            record["references"] = bound
            content = (json.dumps(record, indent=2, allow_nan=False) + "\n").encode()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        references[str(path)] = digest(content)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true", help="Verify and materialize inputs without simulation")
    parser.add_argument(
        "--case", choices=[*CASES, "adaptive_placement", "slow_descent"], help="Run just one case (default: all four)"
    )
    args = parser.parse_args()
    output = ROOT / "output/me231a_mug"
    output.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(dir=output))
    print(f"Run directory {run}", flush=True)
    inputs = run / "inputs"
    try:
        prepare(inputs)
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2
    if args.prepare_only:
        return 0

    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    common = [
        "--simplified",
        "--me231a",
        "--pinky-deg",
        "0",
        "--mass-kg",
        "0.4",
        "--tilt",
        "--tilt-deg",
        "10",
        "--use-plan",
        str(inputs / PLAN),
    ]
    results = {}
    cases = {"adaptive_placement": B1 + ["--adaptive-placement"]} if args.case == "adaptive_placement" else CASES
    if args.case == "slow_descent":
        cases = {"slow_descent": B1 + ["--adaptive-placement", "--slow-descent"]}
    for name, options in cases.items():
        if args.case and name != args.case:
            continue
        command = [
            sys.executable,
            str(ROOT / "script/validate_release_aware_simulation.py"),
            str(inputs / "source/placement/target_0001"),
            str(run / name),
            *common,
            *(str(inputs / arg) if arg.endswith(".yaml") else arg for arg in options),
        ]
        print(f"Running {name}", flush=True)
        results[name] = subprocess.run(command, cwd=ROOT, env=env, check=False).returncode
        (run / "exit_codes.json").write_text(json.dumps(results, indent=2) + "\n")
    return int(any(results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
