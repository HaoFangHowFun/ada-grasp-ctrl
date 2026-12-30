"""Regression tests for paired hardware finger target scaling."""

from copy import deepcopy
import unittest

from ada_grasp_ctrl.pipeline.hardware_placement import paired_finger_targets


class PairedSqueezeTests(unittest.TestCase):
    def test_scale_only_paired_displacements_without_mutating_the_input(self) -> None:
        targets = {
            "grasp": {"joint_positions_rad": {"a": 0.25, "b": -0.5}},
            "squeeze": {"joint_positions_rad": {"a": 0.5, "b": -0.75}},
        }
        pair = {
            "required_arms": ["left", "right"],
            "targets": {"left": targets, "right": deepcopy(targets)},
            "provenance": {},
        }
        single = {"required_arms": ["right"], "targets": {"right": targets}, "provenance": {}}
        rows = [single, pair]
        original = deepcopy(rows)
        unchanged, scaled = paired_finger_targets(rows, 2.0)
        self.assertEqual(rows, original)
        self.assertEqual(unchanged, single)
        for side in pair["required_arms"]:
            self.assertEqual(scaled["targets"][side]["grasp"], targets["grasp"])
            self.assertEqual(scaled["targets"][side]["squeeze"]["joint_positions_rad"], {"a": 0.75, "b": -1.0})
        self.assertEqual(scaled["provenance"]["paired_finger_squeeze_ratio"], 2.0)
        self.assertEqual(paired_finger_targets(rows, 1.0), original)

    def test_invalid_ratios_are_rejected(self) -> None:
        for ratio in (True, 0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(ratio=ratio), self.assertRaisesRegex(ValueError, "paired_finger_squeeze_ratio"):
                paired_finger_targets([], ratio)
