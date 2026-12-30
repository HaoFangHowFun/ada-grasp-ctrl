"""Run a single opt-in ABC trial in an isolated process on the frozen P plan."""

import numpy as np
from ada_grasp_ctrl.paths import project_root
from ada_grasp_ctrl.dual_mpc import load_adaptive as la

OLD = project_root() / "output/adaptive_squeeze_contact/20261220_223500"
DIGITS = "thumb index middle ring pinky palm".split()
NATIVE = la.quadratic


def digit(link: str) -> int:
    name = link.split("_")[1]
    return DIGITS.index(name) if name in DIGITS else 5


def bounds(group: str, phase: str, shear: np.ndarray, minimum: np.ndarray, floor: float, mu: float) -> tuple:
    if group in ("B", "C") and phase in ("lift", "hold"):
        return shear * 1.2 / mu, max(floor, float(minimum.sum()))
    return minimum, floor


def costs(
    Q: np.ndarray,
    error: np.ndarray,
    G: np.ndarray,
    W: np.ndarray,
    B: np.ndarray,
    f: np.ndarray,
    b: np.ndarray,
    previous: np.ndarray,
    R: np.ndarray,
    jn: np.ndarray,
) -> tuple:
    """Add the hand torque quadratic to the native objective with final SI weights."""
    fun, jac = NATIVE(Q, error, G, W, B, f, b, previous, R)
    if not len(f):
        return fun, jac
    a = jn.T @ B[::3]
    d = jn.T @ (f - B @ b)[::3]
    h = 0.01 * (a.T @ a)
    g = 0.01 * (a.T @ d)
    k = 0.01 * (d @ d)
    return lambda u: float(fun(u) + u @ h @ u + 2 * g @ u + k), lambda u: jac(u) + 2 * (h @ u + g)
