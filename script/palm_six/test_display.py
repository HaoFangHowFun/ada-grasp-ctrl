"""Force convention, timeline and case selection regression tests without stepping."""

import unittest
from unittest.mock import MagicMock
import numpy as np
from .archive import categories, world, GROUPS
from .viewer import Forces, hud, inventory, load_arrays, CLASSES


class ReplayTest(unittest.TestCase):
    def test_both_orders(self) -> None:
        a = np.asarray([1, 3, 3, 3, 1, 4])
        b = np.asarray([2, 2, 1, 4, 4, 2])
        for left, right, direction in ((a, b, 1), (b, a, -1)):
            kind, sign = categories(left, right)
            np.testing.assert_array_equal(kind, [1, 2, 3, 3, 0, 0])
            np.testing.assert_array_equal(sign[:4], direction)
            frame = np.tile([[0, 1, 0], [0, 0, 1], [1, 0, 0]], (4, 1, 1))
            wrench = np.tile([3.0, 2.0, -1.0, 0.0, 0.0, 0.0], (4, 1))
            force, normal = world(frame, wrench, sign[:4])
            np.testing.assert_allclose(force, np.tile([-1.0, 3.0, 2.0], (4, 1)) * direction)
            np.testing.assert_allclose(normal, np.tile([0.0, 1.0, 0.0], (4, 1)) * direction)

    def test_arrows(self) -> None:
        server = MagicMock()
        server.scene.add_arrows.side_effect = lambda *args, **kwargs: MagicMock()
        server.scene.add_icosphere.side_effect = lambda *args, **kwargs: MagicMock()
        arrows = Forces(server)
        z = dict(
            offsets=np.array([0, 3, 3]),
            kind=np.arange(1, 4),
            pos=np.arange(9).reshape(3, 3) * 0.01,
            force=np.eye(3) * 3,
            normal=np.eye(3),
        )
        on = dict.fromkeys(CLASSES, True)
        arrows.draw(z, 0, 0.01, on, True)
        for ix, handle in enumerate(arrows.arrows.values()):
            self.assertTrue(handle.visible)
            np.testing.assert_allclose(handle.points[0, 0], z["pos"][ix])
            np.testing.assert_allclose(handle.points[0, 1], z["pos"][ix] + 0.01 * z["force"][ix])
        arrows.draw(z, 1, 0.01, on, True)
        self.assertFalse(any(h.visible for h in arrows.arrows.values()))
        self.assertFalse(arrows.normal.visible)
        self.assertFalse(any(marker.visible for group in arrows.markers.values() for marker in group))

    def test_selection(self) -> None:
        rows = inventory()
        for name in GROUPS.values():
            r = rows[name, "book_c0225", "100"]
            z = load_arrays(r)
            if name.startswith("Position"):
                self.assertIn("N/A", hud(r, z, len(z["t"]) - 1))
            if "Fix Hold" in name:
                i = r["switch"]
                self.assertNotIn("Diagnostic", hud(r, z, i - 1))
                self.assertIn("Diagnostic", hud(r, z, i))
            if r["group"] == "X":
                self.assertIn("Default Position", hud(r, z, 0))
                self.assertIn("Hold", hud(r, z, len(z["t"]) - 1))
