"""Validation of the opt-in collision partition, including the Book c0251 regression."""

from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

import mujoco
import numpy as np

from ada_grasp_ctrl.experiments.sharpa_palm import PIECES, install_right_palm, verify_hulls
from ada_grasp_ctrl.paths import resolve_from_root


class SharpaPalmTests(unittest.TestCase):
    def test_reject_wrong_partition(self) -> None:
        with self.assertRaisesRegex(ValueError, "187-piece"):
            verify_hulls([np.eye(3)] * PIECES)

    def test_reject_missing_palm(self) -> None:
        with self.assertRaisesRegex(ValueError, "right palm"):
            install_right_palm(mujoco.MjSpec(), Path("."), Path("unused.npz"))

    @unittest.skipUnless(find_spec("manifold3d"), "Offline mesh builder unavailable")
    def test_snapshot_preserves_inertia_and_clears_thumb(self) -> None:
        root = resolve_from_root("output/dual_arm/phase1_20261111/commit_snapshot", "output")
        if not root.is_dir():
            self.skipTest("Local canonical Sharpa snapshot unavailable")
        from script.build_sharpa_palm import build
        from ada_grasp_ctrl.robot_environment import DualArmModel

        robot = DualArmModel.load(root)
        source = robot.spec
        spec = source.copy()
        original = spec.geom("right_hand_C_MC_collision_0")
        original.friction = [0.8, 0.02, 0.0001]
        original.condim = 4
        original.solref = [0.005, 1]
        before = spec.copy().compile()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "palm.npz"
            build(root / spec.mesh(original.meshname).file, path)
            metadata = install_right_palm(spec, root, path)
        after = spec.compile()
        self.assertEqual(metadata["pieces"], 187)
        self.assertEqual(after.ngeom - before.ngeom, 186)
        self.assertEqual(source.compile().ngeom, before.ngeom)
        for key in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "exclude_signature", "jnt_range"):
            np.testing.assert_array_equal(getattr(before, key), getattr(after, key))
        palm = after.body("right_hand_C_MC").id
        indices = np.flatnonzero((after.geom_bodyid == palm) & (after.geom_contype != 0))
        self.assertEqual(len(indices), 187)
        for i in indices:
            for key in ("friction", "solref", "solimp", "condim", "contype", "conaffinity"):
                np.testing.assert_array_equal(getattr(after.geom(i), key), getattr(original, key))

        def collides(model: mujoco.MjModel, aa: float) -> bool:
            data = mujoco.MjData(model)
            data.joint("right_thumb_CMC_FE").qpos[0] = 1.3307063579559326
            data.joint("right_thumb_CMC_AA").qpos[0] = aa
            mujoco.mj_fwdPosition(model, data)
            pair = {model.body("right_hand_C_MC").id, model.body("right_thumb_MC").id}
            return any(set(model.geom_bodyid[c.geom]) == pair and c.dist < 0 for c in data.contact)

        self.assertTrue(collides(before, 0.021499160677194595))
        self.assertFalse(collides(after, 0.021499160677194595))
