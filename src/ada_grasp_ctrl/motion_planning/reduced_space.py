"""Named arm/proximal-thumb coordinates with immutable full-state expansion."""

import numpy as np

THUMB_JOINTS = ("thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE")


class ReducedSpace:
    """Resolve original limits by canonical name; never search passive fingers."""

    def __init__(self, robot: object, sides: list[str], fixed: np.ndarray) -> None:
        names = list(robot.joint_names)
        self.indices = np.array(
            [
                names.index(f"{side}_{joint}")
                for side in sides
                for joint in (*[f"J{i}" for i in range(1, 7)], *THUMB_JOINTS)
            ],
            dtype=int,
        )
        self.thumb = np.array([names.index(f"{s}_{j}") for s in sides for j in THUMB_JOINTS], dtype=int)
        self.fixed = robot.configuration(fixed)
        self.limits = robot.limits[self.indices].copy()

    def encode(self, q: np.ndarray) -> np.ndarray:
        """Project a complete canonical configuration into the searched coordinates."""
        return np.asarray(q)[self.indices].copy()

    def decode(self, value: np.ndarray) -> np.ndarray:
        """Expand a reduced sample without changing any fixed coordinate."""
        value = np.asarray(value, dtype=float)
        if value.shape != (len(self.indices),) or not np.isfinite(value).all():
            raise ValueError("Invalid arm/thumb reduced configuration")
        q = self.fixed.copy()
        q[self.indices] = value
        return q
