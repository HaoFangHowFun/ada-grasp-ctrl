"""Execute one offline trial through the unchanged ME231A v5 lifecycle."""

import os
from pathlib import Path
import sys
from unittest.mock import patch

import run_me231a_v5 as v5
from ada_grasp_ctrl.paths import project_root


def trial(plan: Path, digest: str, dest: Path, grams: int, target: int) -> None:
    """Supply the whole-hand force before v5 resolves its isolated MPC settings."""
    executor = v5.SimulationExecutor

    def configured(scene: object, reference: dict, config: dict, root: Path) -> object:
        config["mpc"]["target_normal_force"] = float(target)
        return executor(scene, reference, config, root)

    with patch.object(v5, "SimulationExecutor", configured):
        v5.trial(plan, digest, dest, "coorgrasp", grams)


if __name__ == "__main__":
    os.chdir(project_root())
    _, path, sha, out, mass, force = sys.argv
    trial(Path(path), sha, Path(out), int(mass), int(force))
