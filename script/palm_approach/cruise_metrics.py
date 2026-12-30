"""Raw interval speeds and overlap-weighted cruise statistics."""

import numpy as np


def speeds(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.r_[0, 1000 * np.linalg.norm(np.diff(x, axis=0), axis=1) / np.diff(t)]


def statistics(v: np.ndarray, t: np.ndarray, lo: float, hi: float, vc: float) -> dict:
    weights = np.r_[0, np.maximum(0, np.minimum(t[1:], hi) - np.maximum(t[:-1], lo))]
    weights[weights < 1e-10] = 0
    avg = np.average(v, weights=weights)
    bad = abs(v / vc - 1) > 0.1 + 1e-10
    return dict(
        mean=avg,
        cv=np.sqrt(np.average((v - avg) ** 2, weights=weights)) / avg,
        own=weights[abs(v / avg - 1) <= 0.1 + 1e-10].sum() / weights.sum(),
        over=weights[bad].sum(),
        fixed=1 - weights[bad].sum() / weights.sum(),
        max_dev=abs(v[weights > 0] / vc - 1).max(),
        peak=v[weights > 0].max(),
        over_frames=int(sum(bad & (weights > 0))),
    )
