"""Project geometry is authoritative while live numerical limits remain enforced."""

import unittest

from shared_executor_fixtures import limits
from test_timed_trajectory import timed
from ada_grasp_ctrl.ros_execution.shared_stream import SharedStageStream
from ada_grasp_ctrl.ros_execution.shared_hardware import KIND, validate_hardware_packet


def hardware_packet():
    data = timed()
    data.update(
        environment="hardware",
        kind=KIND,
        operator_review_required=True,
        source={"plan_path": "synthetic.json", "references": {"synthetic.json": "0" * 64}},
    )
    return validate_hardware_packet(data)


class ProjectModelAuthorityTests(unittest.TestCase):
    def test_different_live_limits_are_accepted_when_trajectory_satisfies_both(self):
        live = limits()
        for side in live:
            live[side]["upper"] = [0.9] * 28
        SharedStageStream(hardware_packet(), live)
        with self.assertRaisesRegex(ValueError, "live model limits"):
            SharedStageStream(timed(), live)

    def test_live_position_and_velocity_limits_still_reject_unsafe_samples(self):
        for field, value in (("upper", 0.01), ("velocity", 0.001)):
            live = limits()
            live["right"][field] = [value] * 28
            with self.subTest(field=field), self.assertRaises(ValueError):
                SharedStageStream(hardware_packet(), live)
