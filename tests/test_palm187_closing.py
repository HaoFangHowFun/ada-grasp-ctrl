"""Isolated tests of benchmark clocks and historical defaults."""

from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch
from ada_grasp_ctrl.paths import project_root
from ada_grasp_ctrl.pipeline.native_adaptive import State
from ada_grasp_ctrl.dual_mpc.policy import _CoordinatedWrenchPolicy

with patch.object(sys, "path", [str(project_root() / "script/palm187"), *sys.path]):
    from closing import clock
    from runner import signature


class Closing(unittest.TestCase):
    def test_timing(self) -> None:
        for speed, n, cap in [(1, 22, 88), (2, 11, 66), (3, 8, 60)]:
            c = clock(speed)
            self.assertEqual((c["updates"], c["max_steps"]), (n, cap))
            r = SimpleNamespace(qpos_path=range(2 * n), closing_wait_steps=c["wait"])
            self.assertEqual(_CoordinatedWrenchPolicy.max_steps(None, r), cap)
            del r.closing_wait_steps
            self.assertEqual(_CoordinatedWrenchPolicy.max_steps(None, r), 4 * n)
            inc = c["increments"]
            self.assertEqual(len(inc), cap)
            self.assertEqual(inc[:n], inc[n : 2 * n])
            self.assertAlmostEqual(sum(inc[:n]), 5)
            self.assertEqual(inc[2 * n :], [5 * speed / 22] * 44)
            if speed == 3:
                self.assertEqual(inc[:8], [5 / 22 * 3] * 7 + [5 / 22])
                self.assertEqual(c["effective"], 2.75)
            state = State(closing_increments=tuple(inc))
            for i in range(cap):
                prev = state.desired
                a = state.ramp(i, 2 * n, n, 0.1 if i in (n - 1, n) else 0.2, 1, True)
                self.assertEqual(a["stage"], 2 if i in (n - 1, n) or i > 2 * n else 1)
                self.assertEqual(a["previous_d"], prev)
                self.assertEqual(a["inc"], inc[i])
                self.assertIs(state.ramp(i, 2 * n, n, 0, 0, False), a)
        self.assertEqual(State().ramp(0, 44, 22, 1, 0, False)["inc"], 5 / 22)
        self.assertEqual(len({signature(dict(closing=clock(i))) for i in (1, 2, 3)}), 3)
