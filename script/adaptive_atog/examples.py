"""Re-solve only packaged joint problems, with no scene or simulation required."""

from pathlib import Path
import json
import os
from types import SimpleNamespace as NS
import numpy as np
from ada_grasp_ctrl.dual_mpc.grasp_controller import GraspController
from formula import build


def main() -> None:
    root = Path(os.environ["ATOG_ROOT"]) / "examples"
    items = json.loads((root / "index.json").read_text())
    for row in items:
        with np.load(root / row["file"]) as data:
            z = dict(data)
        p = build(z, "S2", str(z["mode"]))
        d = {}
        env = NS(
            _require_parameters=lambda: NS(command_solver=NS(ftol=float(z["ftol"]), maxiter=int(z["maxiter"]))),
            solver_failure_policy="hold_current",
            _record_solver_diagnostic=lambda name, info, stage: d.update(info),
        )
        result = GraspController._solve_control_problem(env, **p)
        print(row["file"], d["accepted"], d["status"], float(np.max(abs(result["dq_a"] - z["delta"]))))
        assert bool(z["accepted"]) == d["accepted"]
        np.testing.assert_allclose(result["dq_a"], z["delta"], rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    main()
