"""Check the actual reference sampler and per-decision memory before rollout."""

import unittest
from types import SimpleNamespace
import numpy as np
from ada_grasp_ctrl.pipeline.simulation_plan import reference
from control import Memory
from frames import read, POSES
from legacy import OLD
from timing import schedule, progress, elapsed, STEP, speed


class TestExperiment(unittest.TestCase):
    def test_slip(self) -> None:
        for g, n in STEP.items():
            m = Memory(n)
            self.assertEqual(m.decision(0, [], 1)["slip_n"], 0)
            tracks = [SimpleNamespace(key=i, pending=[{}], fired=True) for i in range(3)]
            for k in range(1, 13):
                for _ in range(2):
                    self.assertEqual(m.decision(k * 0.1, tracks, 1)["slip_n"], min(k * n, 20))
            self.assertEqual(sum(e["kind"] == "raise" for e in m.events), 20 // n)
            self.assertEqual(m.decision(2, [], 0)["slip_n"], 20)
            self.assertEqual(speed(g, 0), 10 if g in "MN" else 20)
            self.assertEqual(speed(g, 2), 20)

    def test_reference(self) -> None:
        for p in POSES:
            src = read(OLD / "plans/P" / f"mug_{p}.json")
            orig = src["schedule"]["stages"][-2]
            for g in STEP:
                plan = schedule(src, g)
                stage = plan["schedule"]["stages"][-2]
                if g in "MN":
                    self.assertEqual([progress(g, t) for t in (1, 2, 3, 5, 6)], [10, 20, 40, 80, 100])
                for t in [i / 10 for i in range(61)] + [1.996, 2.004]:
                    z = progress(g, t)
                    self.assertAlmostEqual(elapsed(g, z), min(t, stage["duration_s"]))
                    np.testing.assert_allclose(
                        reference(plan, stage, t), reference(src, orig, z / 20), atol=1e-12, rtol=0
                    )


if __name__ == "__main__":
    unittest.main()
