"""True-alpha simulation target points using Viser's existing instanced meshes."""

import numpy as np


class SimulationTargetCloud:
    """Preserve the target's points/visibility/remove interface with fixed 25% alpha.

    Viser 1.0.27 point clouds have no alpha. One instanced 3 mm octahedral marker per
    original point retains every center, with depth testing and transparent
    material rendering. LOD is disabled to preserve point count at all distances.
    """

    def __init__(self, scene: object, points: np.ndarray) -> None:
        # Eight faces per point keep the transparent batch inexpensive, even on
        # software WebGL. All three axis extents retain the nominal 3 mm size.
        vertices = 0.0015 * np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
        faces = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
        self.handle = scene.add_batched_meshes_simple(
            "/placement_target",
            vertices=vertices,
            faces=faces,
            batched_positions=np.asarray(points, dtype=np.float32),
            batched_wxyzs=np.tile([1.0, 0.0, 0.0, 0.0], (len(points), 1)),
            batched_colors=(70, 160, 245),
            opacity=0.25,
            lod="off",
            cast_shadow=False,
            receive_shadow=False,
            visible=False,
        )

    @property
    def points(self) -> np.ndarray:
        return self.handle.batched_positions

    @points.setter
    def points(self, points: np.ndarray) -> None:
        self.handle.batched_positions = np.asarray(points, dtype=np.float32)

    @property
    def visible(self) -> bool:
        return self.handle.visible

    @visible.setter
    def visible(self, visible: bool) -> None:
        self.handle.visible = visible

    def remove(self) -> None:
        """Remove the single batched node through the existing target lifecycle."""
        self.handle.remove()
