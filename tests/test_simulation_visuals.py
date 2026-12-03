"""Render-only original materials and transparent target lifecycle contracts."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import unittest

import mujoco
import numpy as np

from ada_grasp_ctrl import paths
from ada_grasp_ctrl.pipeline.dual_runner import configuration
from ada_grasp_ctrl.pipeline.simulation_scene import SceneBuilder
from ada_grasp_ctrl.pipeline.simulation_visuals import SimulationArmVisuals
from ada_grasp_ctrl.placement.target_visual import SimulationTargetCloud
from test_fingertip_forces import fake_server


class SimulationVisualTests(unittest.TestCase):
    def setUp(self):
        root = paths.project_root()
        roots = patch.dict(
            paths._RUNTIME_ROOTS, dict(asset=root / "assets", data=root, output=root / "output"), clear=True
        )
        roots.start()
        self.addCleanup(roots.stop)

    def test_original_parts_follow_both_link_frames_without_physics_changes(self):
        builder = SceneBuilder(configuration("src/ada_grasp_ctrl/config/experiments/dual_grasp_pipeline.yaml"))
        server = fake_server()
        display = builder.display
        original = display.model.geom_rgba.copy()
        static = builder.static.model.geom_rgba.copy()
        groups = display.model.geom_group.copy()
        qpos = display.data.qpos.copy()
        visuals = SimulationArmVisuals(server, display)
        self.assertEqual(len(visuals.frames), 14)
        self.assertEqual(server.scene.add_mesh_trimesh.call_count, 14)
        calls = server.scene.add_mesh_trimesh.call_args_list
        colors = {tuple(color[:3]) for c in calls for color in np.unique(c.kwargs["mesh"].visual.face_colors, axis=0)}
        self.assertTrue({(255, 255, 255), (31, 191, 31), (26, 26, 26), (255, 0, 0)} <= colors)
        for left in [c for c in calls if "/left_" in c.args[0]]:
            right = next(c for c in calls if c.args[0] == left.args[0].replace("/left_", "/right_"))
            np.testing.assert_array_equal(left.kwargs["mesh"].vertices, right.kwargs["mesh"].vertices)
            np.testing.assert_array_equal(
                left.kwargs["mesh"].visual.face_colors, right.kwargs["mesh"].visual.face_colors
            )
        changed = np.flatnonzero(np.any(original != display.model.geom_rgba, axis=1))
        self.assertEqual(len(changed), 14)
        self.assertTrue(all("_visual_" in display.model.geom(int(g)).name for g in changed))
        np.testing.assert_array_equal(display.model.geom_rgba[changed, 3], 0)
        np.testing.assert_array_equal(builder.static.model.geom_rgba, static)
        np.testing.assert_array_equal(display.model.geom_group, groups)
        np.testing.assert_array_equal(display.data.qpos, qpos)
        with patch("trimesh.load", side_effect=AssertionError("Per-frame mesh reload")):
            for amount in (0.0, 0.15, -0.2, 0.0):
                q = builder.initial.copy()
                q[np.r_[0:6, 28:34]] += amount
                display.data.qpos[display.qpos] = q
                mujoco.mj_forward(display.model, display.data)
                visuals.update(display.data)
                for name, handle in visuals.frames.items():
                    np.testing.assert_array_equal(handle.position, display.data.body(name).xpos)
                    np.testing.assert_array_equal(handle.wxyz, display.data.body(name).xquat)
        self.assertEqual(server.scene.add_mesh_trimesh.call_count, 14)

    def test_target_keeps_every_center_and_size_with_alpha_and_removal(self):
        scene = MagicMock()
        scene.add_batched_meshes_simple.side_effect = lambda *a, **kw: SimpleNamespace(**kw, remove=MagicMock())
        points = np.random.default_rng(2).normal(size=(2048, 3)).astype(np.float32)
        original = points.copy()
        cloud = SimulationTargetCloud(scene, points)
        handle = cloud.handle
        np.testing.assert_array_equal(cloud.points, original)
        self.assertEqual(handle.batched_colors, (70, 160, 245))
        self.assertEqual(handle.opacity, 0.25)
        self.assertEqual(handle.lod, "off")
        np.testing.assert_allclose(np.linalg.norm(handle.vertices, axis=1), 0.0015)
        np.testing.assert_allclose(np.ptp(handle.vertices, axis=0), 0.003)
        self.assertEqual(len(handle.faces), 8)
        self.assertFalse(cloud.visible)
        vertices = handle.vertices
        for offset in (0.1, 0.2, 0.0):
            cloud.points = points + offset
            cloud.visible = True
            np.testing.assert_array_equal(cloud.points, points + offset)
            self.assertIs(handle.vertices, vertices)
        np.testing.assert_array_equal(points, original)
        scene.add_batched_meshes_simple.assert_called_once()
        cloud.remove()
        handle.remove.assert_called_once()
