"""Execute one fixed-input adaptive trial using the local v5 simulator."""

import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import run_me231a_v5 as v5


class TrialExecutor(v5.SimulationExecutor):
    """Keep the v5 lifecycle and capture the model mapping and per-command evidence."""

    def __init__(self, scene: object, plan: dict, config: dict, dest: Path) -> None:
        config["mpc"].update(
            adaptive_profile="legacy",
            squeeze_strategy=dest.name,
            squeeze_reference_ratio=2.0 if dest.parents[2].name == "P" else 1.0,
        )
        super().__init__(scene, plan, config, dest)

    def begin_mpc(self) -> None:
        super().begin_mpc()
        s = self.sim
        m = s.model
        act = s.actuators
        j = m.actuator_trnid[act, 0]
        assert np.all(m.actuator_gear[act, 0] == 1)
        model = dict(
            names=s.robot.joint_names,
            gear=m.actuator_gear[act, 0],
            actuator=act,
            joint=j,
            force=m.actuator_forcerange[act],
            force_limited=m.actuator_forcelimited[act],
            joint_force=m.jnt_actfrcrange[j],
            joint_limited=m.jnt_actfrclimited[j],
            qpos=s.qpos,
            qvel=s.qvel,
            limits=s.robot.limits,
            full_placement=self.mpc.full_placement,
            observation_hz=self.reference_hz,
            policy_target=self.mpc.controller.policy.final_sum_force,
            path_length=len(self.mpc.runner.qpos_path),
            max_steps=self.mpc.controller.max_steps(),
            names_mpc=self.mpc.names,
            mapping=self.mpc.runner.robot_adaptor.doa2dof_matrix,
            grasp=self.mpc.runner.path_approach[-1],
            squeeze=self.mpc.runner.path_squeeze[-1],
        )
        v5.write_json(self.root / "model.json", v5.jsonable(model))

    def mpc_solve(self) -> None:
        n = len(self.mpc_records)
        index = self.mpc.index
        super().mpc_solve()
        if len(self.mpc_records) > n:
            d = self.mpc_records[-1]["diagnostics"]
            d["control_index"] = index
            d["squeeze_stop"] = dict(self.trial.squeeze_stop)
            d["active_phase"] = self.mpc_stage["phase"]
            d["bounded_command"] = self.mpc_target.tolist() if self.mpc_target is not None else None
            d["observed_digits"] = sorted({c["body1_name"].split("_")[1] for c in self.trial.last})


if __name__ == "__main__":
    _, plan, digest, dest, mass, inputs = sys.argv
    root = Path(dest)
    np.random.seed(0)
    with patch.object(v5, "SimulationExecutor", TrialExecutor):
        v5.trial(Path(plan), digest, root, "load_adaptive", int(mass))
    info = v5.read_json(root / "execution_report.json")
    if not info["mpc"].get("squeeze_search"):
        raise RuntimeError(info.get("error", "No gate trace"))
    (root / "inputs.json").write_text(json.dumps(dict(inputs_hash=inputs, argv=sys.argv), indent=2))
