"""The R16 can retains the source inertia and robot collision hull at every scale."""

from pathlib import Path
import tempfile
import unittest

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
import yaml

from ada_grasp_ctrl.experiments.can_table_support import CAN_ID, install_can_support
from ada_grasp_ctrl.experiments.simulated_object_cloud import load_mesh
from ada_grasp_ctrl.paths import resolve_from_root
from ada_grasp_ctrl.pipeline.simulation_scene import DEFAULT_LIBRARY


class CanTableSupportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        entries = yaml.safe_load(resolve_from_root(DEFAULT_LIBRARY).read_text())["objects"]
        cls.can = next(item for item in entries if item["id"] == CAN_ID)
        cls.obj = dict(cls.can, name=CAN_ID)

    def test_only_can_selects_r16(self) -> None:
        entries = yaml.safe_load(resolve_from_root(DEFAULT_LIBRARY).read_text())["objects"]
        selected = {e["id"]: e["physics"]["table_support"] for e in entries if "table_support" in e["physics"]}
        self.assertEqual(selected, {CAN_ID: "r16"})

    def test_table_partition_preserves_volume_inertia_and_hand_contacts(self) -> None:
        path = resolve_from_root(self.can["collision_meshes"][0])
        for size in (0.10, self.can["default_scale"], *self.can["scale_range"]):
            with self.subTest(scale=size), tempfile.TemporaryDirectory() as directory:
                scale = np.full(3, size)
                mesh = load_mesh(path, scale)
                stl = Path(directory) / "hull.stl"
                mesh.export(stl)
                spec = mujoco.MjSpec()
                spec.worldbody.add_geom(
                    name="simulation_table_surface",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[0.6, 0.7, 0.02],
                    pos=[0, 0, -0.02],
                )
                # A stationary robot-like contact at the side of the can.
                z = -mesh.bounds[0, 2] - 0.00025
                spec.worldbody.add_geom(
                    name="probe",
                    type=mujoco.mjtGeom.mjGEOM_SPHERE,
                    size=[0.01, 0, 0],
                    pos=[mesh.bounds[1, 0] + 0.005, 0, z],
                )
                spec.add_mesh(name="can", file=str(stl))
                body = spec.worldbody.add_body(name="object", pos=[0, 0, z])
                body.add_freejoint()
                hull = body.add_geom(
                    name="object_collision_000", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="can", mass=0.1
                )
                original = spec.copy().compile()
                v = mesh.vertices.astype(np.float32).astype(float)
                install_can_support(spec, hull, self.obj, v, scale)
                model = spec.compile()
                for field in ("body_mass", "body_ipos", "body_iquat", "body_inertia"):
                    np.testing.assert_allclose(getattr(model, field), getattr(original, field), atol=1e-14, rtol=0)
                self.assertEqual(model.nmesh, 19)
                volume = 0.0
                for i in range(1, model.nmesh):
                    start = model.mesh_vertadr[i]
                    volume += ConvexHull(model.mesh_vert[start : start + model.mesh_vertnum[i]]).volume
                self.assertAlmostEqual(volume / ConvexHull(v).volume, 1.0, places=6)
                d = mujoco.MjData(model)
                mujoco.mj_forward(model, d)
                pairs = [{model.geom(g).name for g in contact.geom} for contact in d.contact]
                self.assertIn({"probe", "object_collision_000"}, pairs)
                supported = [
                    pair - {"simulation_table_surface"} for pair in pairs if "simulation_table_surface" in pair
                ]
                self.assertGreater(len(supported), 2)
                self.assertTrue(all(next(iter(pair)).startswith("can_table_") for pair in supported))
                self.assertTrue(
                    all(
                        "simulation_table_surface" in pair or pair == {"probe", "object_collision_000"}
                        for pair in pairs
                    )
                )
