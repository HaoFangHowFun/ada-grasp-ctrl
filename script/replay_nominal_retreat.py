"""Replay a saved complete Release boundary without rerunning inference or the prefix."""

import argparse
import json
from pathlib import Path

import torch  # noqa: F401 -- initialize shared libraries before Pinocchio
import mujoco
import numpy as np
import yaml

from ada_grasp_ctrl.experiments.simulated_object_cloud import ObjectScene
from ada_grasp_ctrl.pipeline.simulation_executor import SimulationExecutor
from ada_grasp_ctrl.pipeline import release_aware, mpc_retreat
from ada_grasp_ctrl.placement.session import write_json


def replay(boundary: Path, source: Path, output: Path, mode: str) -> dict:
    """Restore mjSTATE_INTEGRATION and command/executor state into an isolated owner."""
    boundary, source, output = boundary.resolve(), source.resolve(), output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    metadata = json.loads((boundary / "release_boundary.json").read_text())
    if metadata["mujoco_version"] != mujoco.__version__:
        raise ValueError("Exact state replay requires the recorded MuJoCo version")
    scene = ObjectScene(yaml.safe_load((source / "scene_config.yaml").read_text()), output)
    with np.load(source / "settled_state.npz", allow_pickle=False) as state:
        for key in ("qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied"):
            getattr(scene.sim.data, key)[:] = state[key]
        scene.sim.data.time = float(state["time"])
    mujoco.mj_forward(scene.sim.model, scene.sim.data)
    executor = SimulationExecutor(scene, metadata["plan"], metadata["config"], output, mpc_settings=dict(enabled=False))
    with np.load(boundary / "release_boundary.npz", allow_pickle=False) as saved:
        for side, block in (("left", slice(0, 28)), ("right", slice(28, 56))):
            scene.sim.set_target(saved["targets"][block], side=side)
        spec = mujoco.mjtState(int(saved["state_spec"]))
        mujoco.mj_setState(scene.sim.model, scene.sim.data, saved["integration_state"], spec)
        mujoco.mj_forward(scene.sim.model, scene.sim.data)
        check = np.empty_like(saved["integration_state"])
        mujoco.mj_getState(scene.sim.model, scene.sim.data, check, spec)
        if not np.array_equal(check, saved["integration_state"]):
            raise ValueError("Integration state changed during exact restoration")
    executor.initial_targets = np.asarray(metadata["initial_targets"])
    executor.warning_start = np.asarray(metadata["warning_start"])
    executor.settled_pose = np.asarray(metadata["settled_pose"])
    executor.pre_lift_pose = np.asarray(metadata["pre_lift_pose"])
    old_runtime = release_aware.runtime_stages
    old_nominal = mpc_retreat.nominal_actual_retreat

    def staged(scene: object, *args: object, **kwargs: object) -> tuple:
        if mode == "actual_state":
            scene.nominal_hierarchy = False
        elif mode == "multi_edge":
            scene.nominal_search_levels = "thumb_only"
        return old_nominal(scene, *args, **kwargs)

    def stages(owner: object):
        yield mpc_retreat.simulation_retreat(owner)

    mpc_retreat.nominal_actual_retreat = staged
    release_aware.runtime_stages = stages
    try:
        result = executor.run(realtime=False, continue_hold=False, restored_boundary=boundary / "release_boundary.npz")
        result.update(
            replay_stage=mode,
            restored_boundary=str(boundary.resolve()),
            exact_integration_state=True,
            full_pipeline_replay=False,
        )
        write_json(output / "execution_report.json", result)
        return result
    finally:
        release_aware.runtime_stages = old_runtime
        mpc_retreat.nominal_actual_retreat = old_nominal


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("boundary", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", choices=("actual_state", "multi_edge", "final"), default="final")
    args = parser.parse_args()
    report = replay(args.boundary, args.source, args.output, args.stage)
    print(report["status"], report.get("error", ""))


if __name__ == "__main__":
    main()
