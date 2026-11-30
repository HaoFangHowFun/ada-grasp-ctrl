"""Measured-start continuity without relaxed limits or edits to the reviewed path."""

from copy import deepcopy
import unittest
from unittest.mock import Mock


from ada_grasp_ctrl.ros_execution.shared_stream import SharedStageStream
from ada_grasp_ctrl.ros_execution.trajectory import check_step, bounds, sample
from ada_grasp_ctrl.ros_execution.start_alignment import placement_start_validator
from shared_executor_fixtures import feedback, limits
from test_timed_trajectory import timed, placement_packet


class StartAlignmentTests(unittest.TestCase):
    def test_reported_first_frame_mismatch_exceeds_incumbent_acceleration_limit(self):
        dt = 0.010043310998298693
        packet = placement_packet(("left",))
        desired = sample(packet["schedule"]["stages"][0], "left", dt / 0.01)
        previous = desired.copy()
        previous[27] -= 0.000222612
        with self.assertRaisesRegex(ValueError, "joint_index=27.*acceleration=2.206"):
            check_step(
                desired,
                previous,
                [0.0] * 28,
                dt,
                bounds(limits()["left"], packet["schedule"]["policies_by_arm"]["left"]),
            )

    def test_measured_start_connects_then_replays_exact_original_samples(self):
        for factory in (timed, placement_packet):
            for sides in (("left",), ("right",), ("left", "right")):
                with self.subTest(factory=factory.__name__, sides=sides):
                    packet = factory(sides)
                    original = deepcopy(packet)
                    actual = {s: [0.0] * 28 for s in ("left", "right")}
                    for i, side in enumerate(sides):
                        actual[side][27] = (-1 if i == 0 else 1) * 0.000222612
                        actual[side][0] = 0.0001
                    initial = deepcopy(actual)
                    validator = Mock(return_value=dict(status="success"))
                    events = []
                    stream = SharedStageStream(
                        packet, limits(), lambda k, **v: events.append((k, v)), start_validator=validator
                    )
                    stream.start(feedback(0, actual), 0)
                    validator.assert_called_once_with(initial, {s: [0.0] * 28 for s in actual})
                    self.assertEqual(stream.index, 0)
                    for side in sides:
                        self.assertEqual(list(stream.guards[side].q), actual[side])
                    now = 0.0
                    previous, velocities = deepcopy(actual), {s: [0.0] * 28 for s in sides}
                    previous_dt = None
                    reviewed_frames = 0
                    for tick in range(300):
                        dt = (0.010043311, 0.01, 0.025, 0.010919112)[tick % 4]
                        now += dt
                        frame = stream.tick(now, feedback(now, actual))
                        self.assertIsNotNone(frame)
                        for side in sides:
                            velocities[side] = check_step(
                                frame["commands"][side],
                                previous[side],
                                velocities[side],
                                dt,
                                bounds(limits()[side], packet["schedule"]["policies_by_arm"][side]),
                                previous_dt=previous_dt,
                            )
                            previous[side] = frame["commands"][side]
                            actual[side] = frame["commands"][side]
                        previous_dt = dt
                        self.assertEqual(frame["commands"], frame["reference"])
                        if frame["phase"] == "start_alignment":
                            self.assertEqual(frame["index"], -1)
                        else:
                            reviewed_frames += 1
                            for side in sides:
                                self.assertEqual(
                                    frame["commands"][side],
                                    sample(packet["schedule"]["stages"][0], side, frame["reference_elapsed_s"] / 0.01),
                                )
                            if reviewed_frames == 3:
                                break
                    self.assertEqual(reviewed_frames, 3)
                    self.assertEqual(packet, original)
                    self.assertEqual(stream.packet, original)
                    self.assertEqual(sum(k == "start_alignment_completed" for k, _ in events), 1)
                    self.assertEqual(sum(k == "stage_started" for k, _ in events), 1)
                    self.assertEqual(stream.index, 0)

    def test_large_drift_still_rejected_before_alignment_and_no_commands(self):
        for index, delta in ((0, 0.01001), (27, 0.02001)):
            actual = {s: [0.0] * 28 for s in ("left", "right")}
            actual["left"][index] = delta
            validator = Mock(return_value=dict(status="success"))
            stream = SharedStageStream(placement_packet(), limits(), start_validator=validator)
            with self.assertRaisesRegex(ValueError, "Robot moved since preview"):
                stream.start(feedback(0, actual), 0)
            validator.assert_not_called()
            self.assertFalse(stream.guards)
            self.assertIsNotNone(stream.fault)

    def test_alignment_needs_explicit_success_and_propagates_failures(self):
        actual = {s: [0.0] * 28 for s in ("left", "right")}
        actual["left"][27] = 0.000222612
        for validator, error in (
            (None, ValueError),
            (Mock(return_value=None), ValueError),
            (Mock(return_value=dict(status="failed")), ValueError),
            (Mock(side_effect=ValueError("collision")), ValueError),
            (Mock(side_effect=InterruptedError("cancel")), InterruptedError),
            (Mock(side_effect=RuntimeError("bug")), RuntimeError),
        ):
            stream = SharedStageStream(placement_packet(), limits(), start_validator=validator)
            with self.assertRaises(error):
                stream.start(feedback(0, actual), 0)
            self.assertFalse(stream.guards)
            self.assertIsNotNone(stream.fault)

    def test_matching_start_adds_no_stage_and_does_not_call_validator(self):
        validator = Mock(side_effect=AssertionError("No connector needed"))
        packet = placement_packet()
        stream = SharedStageStream(packet, limits(), start_validator=validator)
        actual = {s: [0.0] * 28 for s in ("left", "right")}
        stream.start(feedback(0, actual), 0)
        frame = stream.tick(0.01, feedback(0.01, actual))
        self.assertEqual(frame["phase"], "hand_preshape")
        self.assertIsNone(stream.alignment)
        validator.assert_not_called()

    def test_alignment_timeout_stale_feedback_and_unsafe_command_still_abort(self):
        from unittest.mock import patch

        for kind in ("stall", "stale", "unsafe"):
            actual = {s: [0.0] * 28 for s in ("left", "right")}
            actual["left"][27] = 0.000222612
            stream = SharedStageStream(placement_packet(), limits(), start_validator=lambda *_: dict(status="success"))
            stream.start(feedback(0, actual), 0)
            if kind == "unsafe":
                with patch("ada_grasp_ctrl.ros_execution.shared_stream.stage_reference", return_value=[0.5] * 28):
                    with self.assertRaises(ValueError):
                        stream.tick(0.01, feedback(0.01, actual))
            else:
                with self.assertRaises(ValueError):
                    stream.tick(0.06 if kind == "stall" else 1.0, feedback(0, actual))
            self.assertTrue(all(not g.running for g in stream.guards.values()))

    def test_execution_display_keeps_alignment_at_initial_object_pose(self):
        from ada_grasp_ctrl.pipeline.hardware_placement_ui import execution_progress

        packet = placement_packet()
        for progress in (0.0, 0.5, 1.0):
            self.assertEqual(execution_progress(packet, dict(phase="start_alignment", index=-1, progress=progress)), 0)
        stage = packet["schedule"]["stages"][1]
        self.assertEqual(
            execution_progress(packet, dict(phase=stage["phase"], index=1, progress=0)),
            100 * stage["stage_start_time"] / packet["schedule"]["end_time"],
        )
        for phase, index in (("approach", -1), ("wrong_phase", 1)):
            with self.assertRaises(ValueError):
                execution_progress(packet, dict(phase=phase, index=index, progress=0))

    def test_canceled_geometry_setup_does_not_read_sources(self):
        with self.assertRaises(InterruptedError):
            placement_start_validator({}, lambda: True)


if __name__ == "__main__":
    unittest.main()
