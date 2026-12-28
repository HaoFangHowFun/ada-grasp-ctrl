"""Check Position timing without loading archived scenes or instantiating controllers."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory

import numpy as np
from ada_grasp_ctrl.paths import project_root
from ada_grasp_ctrl.pipeline.simulation_plan import reference

with patch.object(sys, "path", [str(project_root() / "script/palm187"), *sys.path]):
    from position_speed import derive, scaled
    from provenance import read


class PositionSpeed(unittest.TestCase):
    def test_separate_segments_and_dwell(self) -> None:
        for ratio in (1, 2):
            stages = []
            for phase, start, end, duration in [
                ("pregrasp", 0, 0, 0.4),
                ("grasp", 0, 1, 2.2),
                ("squeeze", 1, 1 + ratio, 2.2),
                ("lift", 1 + ratio, 4, 5),
                ("hold", 4, 4, 2),
            ]:
                stages.append(
                    dict(
                        phase=phase,
                        duration_s=duration,
                        segment_durations_s=[0.1] * 50 if phase == "lift" else [duration],
                        waypoints_rad=[{"right": [end] * 28}],
                        arms={"right": dict(start_positions_rad=[start] * 28, positions_rad=[end] * 28)},
                    )
                )
            plan = dict(
                stage_completion="timed",
                reference_hz=50,
                initial_q56=[0] * 56,
                active_arms=["right"],
                schedule=dict(stages=stages),
            )
            before = deepcopy(plan)
            for speed, seconds in [(1, 2.2), (2, 1.1), (3, 0.8)]:
                with TemporaryDirectory() as tmp:
                    path = Path(tmp) / "plan.json"
                    derive(plan, speed, path)
                    result = read(path)
                pre, g, s, lift, hold = result["schedule"]["stages"]
                self.assertEqual(pre, stages[0])
                self.assertEqual(plan, before)
                self.assertAlmostEqual(s["settled_time"], 0.4 + 2 * seconds)
                self.assertEqual(lift["stage_start_time"], s["settled_time"])
                self.assertEqual(lift["segment_durations_s"], [0.1] * 50)
                self.assertEqual(hold["duration_s"], 2)
                for st in (g, s):
                    self.assertAlmostEqual(st["duration_s"], 2.2 / speed)
                    self.assertAlmostEqual(st["settled_time"] - st["stage_start_time"], seconds)
                if speed == 3:
                    self.assertLess(reference(result, g, 0.732)[-1], 1)
                    for t in (0.736, 0.74, 0.8):
                        np.testing.assert_array_equal(reference(result, s, t)[28:], np.full(28, 1 + ratio))
            with self.assertRaises(ValueError):
                scaled(plan, 4)
