"""Compare callable solver objectives using recorded decay-only contact problems, without simulation."""

import gzip
import importlib.util
import pickle
import subprocess
from types import SimpleNamespace
import numpy as np
from scipy.optimize import minimize
from ada_grasp_ctrl.dual_mpc import native_force
from penalty_batch import D, OLD, WEIGHTS, ROOT


class Probe:
    """Supply fixed physical problem matrices and capture the exact SLSQP callables."""

    def __init__(self, problem: dict):
        self.problem = SimpleNamespace(
            **problem, joint_limits=np.tile([-4.0, 4.0], (28, 1)).T, max_delta_qpos=np.full(28, 0.2)
        )
        self.robot_adaptor = SimpleNamespace(
            compute_jaco_a=lambda _: None,
            get_frame_jaco=lambda _: np.eye(6),
            compute_fk_a=lambda _: None,
            get_frame_pose=lambda _: np.eye(4),
        )
        self.robot = SimpleNamespace(hand=SimpleNamespace(base_name="right_hand"))
        self.Kp_inv = np.eye(28) / 7.5
        self.mu = 0.6
        self.r_data = {"solver_diagnostics": [{"accepted": False}]}

    def _prepare_control_problem(self, **kwargs: object) -> object:
        return self.problem

    def compute_grasp_matrix(self, c: list) -> np.ndarray:
        return native_force.grasp_map(c, np.zeros(3), np.eye(3))

    def _solve_control_problem(self, **kw: object) -> dict:
        self.kw = kw
        return {}


def main() -> None:
    """Verify the exact increment relative to the unmodified native implementation."""
    path = D / "logs/original_native_force.py"
    path.write_bytes(
        subprocess.check_output(["git", "show", "06249a4:src/ada_grasp_ctrl/dual_mpc/native_force.py"], cwd=ROOT)
    )
    spec = importlib.util.spec_from_file_location("ada_grasp_ctrl.dual_mpc._reference", path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    rng = np.random.default_rng(13)
    count = 0
    for name in ["can_c0251_100_B", "can_c0251_800_B", "jar_c0212_600_B", "jar_c0241_800_B"]:
        with gzip.open(next(OLD.glob("cases/*/" + name + "/control.pkl.gz"))) as f:
            r = pickle.load(f)
        for phase in ("squeeze", "lift", "hold"):
            z = next(
                x
                for x in reversed(r["decisions"])
                if x["phase"] == phase and "problem" in x and x["problem"]["contacts"]
            )
            p = z["problem"]
            ctrl = Probe(p)

            def get(module: object, ratio: float) -> dict:
                _, audit = module.joint_solve(
                    ctrl,
                    p["current_qpos_a"],
                    p["current_qpos_f"],
                    p["contacts"],
                    np.zeros(3),
                    p["target_qpos_f"],
                    p["current_qpos_a"],
                    np.zeros(28),
                    phase,
                    10.0,
                    {"z_limit_m": 0.003, "palm187_excess_ratio": ratio},
                    measured_entry=p["current_qpos_f"][6:] if phase == "lift" else None,
                )
                assert audit["grip_weight"] == float(phase != "squeeze")
                return ctrl.kw

            ref = get(old, 0.0)
            for weight in [0.0, *WEIGHTS.values()]:
                k = get(native_force, weight)
                assert len(k["constraints"]) == len(ref["constraints"])
                assert k["bounds"] == ref["bounds"]
                for total in (7.0, 10.0, 13.0):
                    x = rng.normal(size=len(k["initial_variables"])) * 0.001
                    x[28::3] = 0.0
                    x[28] = total
                    w = weight if phase != "squeeze" else 0.0
                    expected = w * max(0, total - 10) ** 2
                    diff = k["objective"](x) - ref["objective"](x)
                    np.testing.assert_allclose(diff, expected, atol=1e-7)
                    grad = ref["jacobian"](x)
                    if expected == 0:
                        assert diff == 0
                    else:
                        grad[28::3] += 2 * w * max(0, total - 10)
                    np.testing.assert_array_equal(k["jacobian"](x), grad)
                    count += 1
                if not weight:

                    def solve(step: dict) -> object:
                        return minimize(
                            step["objective"],
                            step["initial_variables"],
                            jac=step["jacobian"],
                            bounds=step["bounds"],
                            constraints=step["constraints"],
                            method="SLSQP",
                            options={"maxiter": 200},
                        )

                    a, b = solve(ref), solve(k)
                    assert a.status == b.status and a.fun == b.fun and a.nit == b.nit
                    np.testing.assert_array_equal(a.x, b.x)
                    print(name, phase, "zero-weight SLSQP equality", a.status, a.nit)
    print(count, "objective, gradient and phase checks passed")


if __name__ == "__main__":
    main()
