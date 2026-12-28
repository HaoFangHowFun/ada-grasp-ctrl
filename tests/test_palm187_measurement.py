"""Synthetic checks for alignment, partial windows and SO(3) reporting."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
from ada_grasp_ctrl.paths import project_root

with patch.object(sys, "path", [str(project_root() / "script/palm187"), *sys.path]):
    from measure import motion, forces
    from recorded import targets


class MeasurementTests(unittest.TestCase):
    def test_world_endpoints_and_palm(self) -> None:
        ph = np.array(["grasp", "squeeze"] + ["lift"] * 1250 + ["hold"] * 500)
        q = np.zeros((len(ph), 7))
        q[:, 3] = 1
        q[1, 0] = 0.003
        q[2:, 2] = 0.1
        q[-1, 1] = 0.004
        q[-1, 3:] = [-0.5, 0, 0, -np.sqrt(0.75)]
        rel = np.tile(np.eye(4), (len(ph), 1, 1))
        rel[1, 0, 3] = 0.01
        rel[2, 0, 3] = 0.025
        rel[3, :2, :2] = -np.eye(2)
        m = motion(q, rel, ph)
        self.assertAlmostEqual(m["pre_mm"], 3)
        self.assertAlmostEqual(m["lift_mm"], 0)
        self.assertAlmostEqual(m["final_mm"], 4)
        self.assertAlmostEqual(m["final_deg"], 120)
        self.assertAlmostEqual(m["inhand_mm"], 15)
        self.assertAlmostEqual(m["inhand_deg"], 180)
        partial = motion(q[:3], rel[:3], ph[:3])
        self.assertIsNone(partial["lift_mm"])
        self.assertIsNone(partial["final_mm"])
        self.assertAlmostEqual(partial["inhand_mm"], 15)
        self.assertIsNone(motion(q[:2], rel[:2], ph[:2])["pre_mm"])

    def test_force_and_target(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            geo = np.array([[0, 1], [1, 0], [1, 2], [0, 2], [0, 1], [0, 0]])
            np.savez(
                path / "contacts.npz",
                geom=geo,
                friction=np.tile([0.6, 0.6, 0.02, 0.0001, 0.0001], (6, 1)),
                offsets=[0, 5, 6, 6],
                wrench=np.array([1.0, 2.0, 3.0, 4.0, -1.0, 8.0])[:, None],
            )
            f, hand, count = forces(path, (np.arange(3) == 0, np.arange(3) == 1), 3)
            np.testing.assert_array_equal(f, [3, 0, 0])
            self.assertEqual((hand, count), (3, 6))
            (path / "decisions.csv").write_text("phase,time_s,target_N\nsqueeze,0,2\nlift,0.008,8\n")
            v = targets(path, np.arange(5) * 0.004, np.array(["grasp", "squeeze", "squeeze", "lift", "hold"]))
            np.testing.assert_equal(v, [np.nan, 2, 2, 8, np.nan])
