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


class PositionComparison(unittest.TestCase):
    def test_pairing_and_missing_endpoints(self) -> None:
        with patch.object(sys, "path", [str(project_root() / "script/palm187"), *sys.path]):
            from position_compare import contrast, transitions, effect

        pairs = [
            (dict(v5_clean=a, pre_mm=x), dict(v5_clean=b, pre_mm=y))
            for a, b, x, y in [(1, 1, 1, 5), (1, 0, 2, 1), (0, 0, None, 4), (0, 1, 3, None)]
        ]
        change = contrast(pairs, ["pre_mm"])
        self.assertEqual(change["pre_mm_n"], 2)
        self.assertEqual(change["pre_mm_delta"], 1.5)
        self.assertEqual(change["pre_mm_increased"], 1)
        self.assertEqual(transitions(pairs), dict(neither=1, both=1, lost=1, gained=1, delta_pp=0))
        block = {
            g: dict(v5_clean=ok, closing_s=1, pre_mm=mm, pre_deg=2, episode_N=5, integral_Ns=7, penetration_mm=1)
            for g, ok, mm in [("P100x1", 0, 1), ("P100x3", 1, 3), ("LA06x1", 1, 3), ("LA06x3", 1, 4)]
        }
        diff = effect([(None, block)], "P100", 3)
        self.assertEqual(diff["v5_clean_difference"], 100)
        self.assertEqual(diff["pre_mm_difference"], 1)

    def test_all_nine_and_one_key_exclusion(self) -> None:
        with patch.object(sys, "path", [str(project_root() / "script/palm187"), *sys.path]):
            from position_compare import classify, GROUPS, include

        rows = [
            dict(
                group=g,
                family=g[:-2],
                key="jar",
                candidate=f"jar_c{n:04d}",
                mass_g=m,
                original="p",
                initial_sha256="t",
                pre="b",
                reset="r",
                reused=1,
                severe=int(g == "P200x3"),
                peak_N=1,
                peak_contact_N=1,
                ratio=2 if g.startswith("P200") else 1,
                v5_clean=int(not (n == 213 and g == "P100x2")),
            )
            for n in range(212, 262)
            for m in (100, 400, 600, 800)
            for g in GROUPS
        ]
        matrix = classify(rows)
        self.assertEqual(len(matrix), 200)
        self.assertEqual(sum(include(r, "complete", "common9") for r in rows), 196 * 9)
        self.assertEqual(sum(include(r, "sensitivity", "common9") for r in rows), 195 * 9)
        self.assertEqual(sum(include(r, "sensitivity", "attempted") for r in rows), 199 * 9)
        self.assertEqual(sum(r["new_severe"] for r in rows), 200)
        rows[-1]["reset"] = "other"
        with self.assertRaises(AssertionError):
            classify(rows)
