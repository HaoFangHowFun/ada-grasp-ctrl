"""Immutable metric observation and kinematic-only hull collision scene."""

from dataclasses import dataclass
import hashlib

import mujoco
import numpy as np
from scipy.spatial import ConvexHull, QhullError


def frozen_array(value: object, dtype: object = float) -> np.ndarray:
    """Own an array backed by immutable bytes, including against setflags(write=True)."""
    array = np.ascontiguousarray(value, dtype=dtype)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True)
class ObjectObservation:
    """One source cloud; the centroid frame is nominal, not a canonical pose estimate."""

    points: np.ndarray
    center: np.ndarray
    vertices: np.ndarray
    faces: np.ndarray
    source_pose: np.ndarray
    sha256: str

    @classmethod
    def from_points(cls, points: object) -> "ObjectObservation":
        """Construct a triangular outward-wound hull without modifying inference points.

        Raises:
            ValueError: On nonfinite, coplanar, collinear or otherwise invalid geometry.
        """
        cloud = np.asarray(points, dtype=float)
        if cloud.ndim != 2 or cloud.shape[1] != 3 or len(cloud) < 4 or not np.isfinite(cloud).all():
            raise ValueError("Object observation requires at least four finite metric world points")
        center = cloud.mean(axis=0)
        local = cloud - center
        try:
            hull = ConvexHull(local)
        except QhullError as error:
            raise ValueError("Degenerate object observation: a three-dimensional hull is required") from error
        if not np.isfinite(hull.volume) or hull.volume <= 0:
            raise ValueError("Object hull must have positive finite volume")
        ids = hull.vertices
        remap = {int(old): new for new, old in enumerate(ids)}
        vertices = local[ids]
        faces = np.array([[remap[int(i)] for i in face] for face in hull.simplices])
        for face, equation in zip(faces, hull.equations):
            a, b, c = vertices[face]
            if np.dot(np.cross(b - a, c - a), equation[:3]) < 0:
                face[1], face[2] = face[2], face[1]
        pose = np.eye(4)
        pose[:3, 3] = center
        return cls(
            frozen_array(cloud),
            frozen_array(center),
            frozen_array(vertices),
            frozen_array(faces, np.int32),
            frozen_array(pose),
            hashlib.sha256(np.ascontiguousarray(cloud).tobytes()).hexdigest(),
        )

    @property
    def vertices_world(self) -> np.ndarray:
        """Return hull support in the common Left CRX Base world frame."""
        return self.vertices + self.center

    def install(self, spec: mujoco.MjSpec) -> None:
        """Add one local-frame hull; compilation owns its mesh recentering transform."""
        spec.add_mesh(name="observed_object_hull", uservert=self.vertices.ravel(), userface=self.faces.ravel())
        body = spec.worldbody.add_body(name="object", pos=self.center)
        body.add_freejoint(name="object_free")
        body.add_geom(
            name="object_collision_observed_hull",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="observed_object_hull",
        )


def collision_scene(robot: object, initial: object, observation: ObjectObservation, plane: dict, table: dict) -> object:
    """Compile existing robot/table assets and the observed hull; never step physics."""
    from ada_grasp_ctrl.experiments.simulated_object_cloud import exclude_adjacent_base_contacts
    from ada_grasp_ctrl.pipeline.simulation_scene import install_table
    from ada_grasp_ctrl.robot_environment import DualArmSimulation

    spec = robot.spec.copy()
    exclude_adjacent_base_contacts(spec)
    install_table(spec, plane, table)
    observation.install(spec)
    scene = DualArmSimulation(
        robot,
        scene_spec=spec,
        object_bodies=("object",),
        table_bodies=("simulation_table", "calibration_table_surface"),
    )
    scene.reset(initial)
    return scene
