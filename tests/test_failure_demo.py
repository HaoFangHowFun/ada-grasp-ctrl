"""Regression coverage for the isolated experimental clock."""

from copy import deepcopy
import unittest

import numpy as np
from ada_grasp_ctrl.experiments.failure_demo.episode import motion_schedule


class ExperimentalClockTests(unittest.TestCase):
    def test_scale_moving_segments_keep_stationary_segments_and_endpoint_dwell(self) -> None:
        points = [{"left": [1]}, {"left": [1]}, {"left": [2]}]

        def stage(phase, start):
            return dict(
                phase=phase,
                stage_start_time=start,
                stage_end_time=start + 7,
                settled_time=start + 7.5,
                duration_s=7,
                required_durations_s={"left": 7},
                arms={"left": {"start_positions_rad": [0]}},
                waypoints_rad=deepcopy(points),
                segment_durations_s=[3, 1, 3],
            )

        reviewed = dict(stages=[stage("lift", 0), stage("reorient", 7.5), stage("place", 15)], end_time=22.5)
        original = deepcopy(reviewed)
        physical = motion_schedule(reviewed, 3)
        self.assertEqual(reviewed, original)
        lift, turn, place = physical["stages"]
        self.assertEqual(lift, reviewed["stages"][0])
        self.assertEqual(turn["waypoints_rad"], points)
        self.assertEqual(turn["segment_durations_s"], [1, 1, 1])
        np.testing.assert_allclose(
            [turn["stage_start_time"], turn["stage_end_time"], turn["settled_time"]], [7.5, 10.5, 11]
        )
        self.assertEqual(place["stage_start_time"], turn["settled_time"])
        self.assertEqual(place["duration_s"], 7)
        self.assertEqual(physical["end_time"], 18.5)
