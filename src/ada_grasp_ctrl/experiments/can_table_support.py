"""Table-only collision regions for the upright DGN can, with the original hand hull."""

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

CAN_ID = "ddg_gd_can_poisson_016"
_SECTORS = 16


def _clip(vertices: np.ndarray, normal: np.ndarray, offset: float) -> np.ndarray:
    """Intersect a convex hull with the half-space normal @ x >= offset."""
    faces = ConvexHull(vertices).simplices
    i, j = faces.ravel(), np.roll(faces, 1, axis=1).ravel()
    distance = vertices @ normal - offset
    crossing = distance[i] * distance[j] < 0
    i, j = i[crossing], j[crossing]
    fraction = distance[i] / (distance[i] - distance[j])
    intersections = vertices[i] + (vertices[j] - vertices[i]) * fraction[:, None]
    points = np.unique(np.vstack((vertices[distance >= 0], intersections)).round(12), axis=0)
    return points[ConvexHull(points).vertices]


def _regions(vertices: np.ndarray, scale: np.ndarray) -> dict[str, np.ndarray]:
    """Tile the lower band without changing the convex envelope or flattening the rim."""
    # At scale 0.10 the band is 4 mm high and the inner polygon has a 24 mm apothem.
    height = vertices[:, 2].min() + 0.04 * scale[2]
    vertical = np.array([0.0, 0.0, 1.0])
    parts = {"upper": _clip(vertices, vertical, height)}
    bottom = _clip(vertices, -vertical, -height)
    center = bottom
    for index in range(_SECTORS):
        angle = index * 2 * np.pi / _SECTORS
        radial = np.array([np.cos(angle), np.sin(angle), 0.0]) / scale
        tangent = np.array([-np.sin(angle), np.cos(angle), 0.0]) / scale
        center = _clip(center, -radial, -0.24)
        sector = _clip(bottom, radial, 0.24)
        for sign in (-1, 1):
            sector = _clip(sector, radial * np.tan(np.pi / _SECTORS) + sign * tangent, 0.0)
        parts[f"rim{index:02d}"] = sector
    parts["center"] = center
    return parts


def install_can_support(
    spec: mujoco.MjSpec, hull: mujoco.MjsGeom, obj: dict, vertices: np.ndarray, scale: np.ndarray
) -> None:
    """Install R16 for table contact while keeping the mass-bearing hull for robot contact.

    Args:
        spec: Scene before applying its contact profile.
        hull: Original mass-bearing mesh used for robot contacts.
        obj: Scene object with an explicit table support selection.
        vertices: Scaled collision vertices at the same precision as the exported STL.
        scale: Scale from source mesh coordinates to metres.

    Raises:
        ValueError: The selected support does not match this object or table.
    """
    profile = obj["physics"]["table_support"]
    table = next((geom for geom in spec.geoms if geom.name == "simulation_table_surface"), None)
    if profile != "r16" or obj.get("name") != CAN_ID or len(obj["collision_meshes"]) != 1 or table is None:
        raise ValueError(
            f"Unsupported physics.table_support={profile!r} for {obj.get('name')} and the configured table"
        )

    # Robot geoms use (type, affinity) = (1, 1). The table accepts type 2 only,
    # and the original type-1 hull accepts no types. Both still meet the robot.
    table.conaffinity = 2
    hull.conaffinity = 0
    for region, points in _regions(vertices, scale).items():
        name = f"can_table_{region}"
        spec.add_mesh(name=name, uservert=points.ravel())
        hull.parent.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=name,
            mass=0,
            group=3,
            contype=2,
            conaffinity=0,
            friction=hull.friction,
        )
