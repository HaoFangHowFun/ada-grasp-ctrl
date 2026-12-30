"""Isolated MuJoCo failure demonstrations and recorded-state viewer."""

import os
from pathlib import Path
import sys

if __name__ == "__main__":
    os.environ.setdefault("MUJOCO_GL", "egl")
    source = str(Path(__file__).resolve().parents[1] / "src")
    if os.environ.get("PYTHONPATH") != source:
        os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONPATH": source})
    from ada_grasp_ctrl.experiments.failure_demo.cli import main

    main()
