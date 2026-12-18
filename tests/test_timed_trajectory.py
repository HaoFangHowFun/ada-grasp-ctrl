"""Shared geometric path preservation and exact guarded playback with fake feedback."""

from copy import deepcopy
import unittest
from unittest.mock import patch

from shared_executor_fixtures import packet, limits, feedback
from ada_grasp_ctrl.ros_execution.trajectory import retime, sample, DT, validate_packet, check_step
from ada_grasp_ctrl.ros_execution.shared_stream import SharedStageStream


def timed(active=("left", "right"), scale=1.0):
    data = packet(active, full=True)
    source = deepcopy(data["schedule"])
    # Dense path with direction changes, no arbitrary waypoint-count restriction.
    lift = next(s for s in source["stages"] if s["phase"] == "lift")
    starts = {s: lift["arms"][s]["start_positions_rad"] for s in active}
    ends = {s: lift["arms"][s]["positions_rad"] for s in active}
    lift["waypoints_rad"] = []
    for alpha in [0.1, 0.2, 0.15, *[i / 20 for i in range(5, 21)]]:
        lift["waypoints_rad"].append({s: [a + alpha * (b - a) for a, b in zip(starts[s], ends[s])] for s in active})
    data.update(schema_version=2, trajectory_source=source, model_limits=limits())
    data["schedule"] = retime(
        source,
        {s: data["snapshot"][s]["positions_rad"] for s in data["snapshot"]},
        limits(),
        task="grasp",
        speed_scale=scale,
    )
    return data


class TimedTrajectoryTests(unittest.TestCase):
    def test_dense_vertices_and_shared_progress(self):
        for active in (("left",), ("right",), ("left", "right")):
            data = timed(active)
            validate_packet(data, environment="mock", kind=data["kind"])
            for stage in data["schedule"]["stages"]:
                tick = 0
                for point, duration in zip(stage["waypoints_rad"], stage["segment_ticks"]):
                    tick += duration
                    for side in active:
                        self.assertEqual(sample(stage, side, tick), point[side])
                        mid = sample(stage, side, tick - duration / 2)
                        start = (
                            stage["arms"][side]["start_positions_rad"]
                            if tick == duration
                            else sample(stage, side, tick - duration)
                        )
                        for a, b, q in zip(start, point[side], mid):
                            self.assertAlmostEqual(q, (a + b) / 2)

    def test_speed_scale_preserves_hold_and_scales_motion(self):
        fast, slow = timed(), timed(scale=0.5)
        for a, b in zip(fast["schedule"]["stages"], slow["schedule"]["stages"]):
            self.assertEqual(a["waypoints_rad"], b["waypoints_rad"])
            self.assertEqual(a["dwell_s"], b["dwell_s"])
            if all(
                point == {s: a["arms"][s]["start_positions_rad"] for s in a["arms"]} for point in a["waypoints_rad"]
            ):
                self.assertEqual(a["duration_s"], b["duration_s"])
            else:
                self.assertGreaterEqual(b["duration_s"] + DT * (len(a["segment_ticks"]) + 1), 2 * a["duration_s"])
        for scale in (0, -1, 1.1, float("nan"), True):
            with self.assertRaises(ValueError):
                timed(scale=scale)

    def test_runtime_exact_samples_passive_routing_and_contact_lag(self):
        for active in (("left",), ("right",), ("left", "right")):
            data = timed(active)
            stream = SharedStageStream(data, limits())
            measured = {s: data["snapshot"][s]["positions_rad"].copy() for s in ("left", "right")}
            stream.start(feedback(0, measured), 0)
            for tick in range(1, 20000):
                frame = stream.tick(tick * DT, feedback(tick * DT, measured))
                if frame:
                    self.assertEqual(frame["commands"], frame["reference"])
                    self.assertEqual(set(frame["hands"]), set(active))
                    for side in active:
                        measured[side] = frame["commands"][side][:6] + [0.0] * 22
                if stream.done:
                    break
            self.assertTrue(stream.done)

    def test_altered_timing_and_stall_fail(self):
        data = timed()
        data["schedule"]["stages"][0]["segment_ticks"][0] -= 1
        with self.assertRaises(ValueError):
            SharedStageStream(data, limits())
        stream = SharedStageStream(timed(), limits())
        measured = {s: [0.0] * 28 for s in ("left", "right")}
        stream.start(feedback(0, measured), 0)
        with self.assertRaisesRegex(ValueError, "stall"):
            stream.tick(0.06, feedback(0.06, measured))
        self.assertIsNotNone(stream.fault)


if __name__ == "__main__":
    unittest.main()


def placement_packet(active=("left", "right"), *, rotated=False):
    import tempfile
    import numpy as np
    from test_nominal_hardware_placement import target_fixture, NominalScene, winner
    from ada_grasp_ctrl.pipeline.nominal_placement import plan_nominal

    with tempfile.TemporaryDirectory() as root:
        obs, geometry, session = target_fixture(root)
        if rotated:
            from scipy.spatial.transform import Rotation
            from ada_grasp_ctrl.placement.session import PlacementCandidate

            session.candidates.append(
                PlacementCandidate(
                    "P01",
                    "uop_net",
                    Rotation.from_euler("z", 0.1).as_matrix().tolist(),
                    obs.sha256,
                    instance_id=1,
                    inlier_count=8,
                    inlier_ratio=1.0,
                )
            )
            session.select("P01")
        target = geometry.resolve(session, [0.02, 0.01], 1)
        nominal = plan_nominal(
            NominalScene(list(active)), winner(list(active), target), target, obs.source_pose, np.zeros(56), {}
        )
    data = timed(active)
    data["plan_identity"]["candidate_id"] = nominal["candidate_id"]
    data["nominal_plan"] = nominal
    data["trajectory_source"] = nominal["schedule"]
    data["schedule"] = retime(
        nominal["schedule"],
        {s: data["snapshot"][s]["positions_rad"] for s in data["snapshot"]},
        limits(),
        task="placement",
    )
    return data


class PlacementTimedTests(unittest.TestCase):
    def test_full_placement_carry_release_preview_and_stream(self):
        import numpy as np
        from ada_grasp_ctrl.pipeline.dual_viewer import sample_shared_preview
        from ada_grasp_ctrl.ros_execution.trajectory import PLACEMENT_PHASES

        for active in (("left",), ("right",), ("left", "right")):
            data = placement_packet(active)
            stream = SharedStageStream(data, limits())
            self.assertEqual(tuple(s["phase"] for s in data["schedule"]["stages"]), PLACEMENT_PHASES)
            stages = {s["phase"]: s for s in data["schedule"]["stages"]}
            self.assertEqual(stages["approach"]["dwell_s"], 0)
            self.assertGreater(stages["pregrasp"]["duration_s"], DT)
            for side in active:
                np.testing.assert_array_equal(stages["pregrasp"]["arms"][side]["start_positions_rad"][6:], 0)
                np.testing.assert_array_equal(stages["pregrasp"]["arms"][side]["positions_rad"][6:], 0.01)
            for phase in ("lift", "transport"):
                self.assertEqual(stages[phase]["completion"], "timed")
                self.assertEqual(stages[phase]["dwell_s"], 0)
            self.assertEqual(stages["place"]["dwell_s"], 0)
            self.assertEqual(stages["settle"]["duration_s"], 0.5)
            measured = {s: [0.0] * 28 for s in ("left", "right")}
            stream.start(feedback(0, measured), 0)
            phases = []
            for tick in range(1, 12001):
                frame = stream.tick(tick * DT, feedback(tick * DT, measured))
                if frame:
                    if not phases or phases[-1] != frame["phase"]:
                        phases.append(frame["phase"])
                    self.assertEqual(frame["commands"], frame["reference"])
                    for side in active:
                        measured[side] = frame["commands"][side][:6] + [0.0] * 22
                        if frame["phase"] in ("lift", "transport", "place", "settle"):
                            np.testing.assert_allclose(frame["commands"][side][6:], 0.03)
                if stream.done:
                    break
            self.assertTrue(stream.done)
            self.assertEqual(phases, list(PLACEMENT_PHASES))
            q = sample_shared_preview(data, 100)
            for i, side in enumerate(("left", "right")):
                np.testing.assert_allclose(q[i * 28 : i * 28 + 6], 0)
                if side not in active:
                    np.testing.assert_array_equal(q[i * 28 : (i + 1) * 28], 0)

    def test_hud_estimates_compressive_projection_and_missing_data(self):
        from ada_grasp_ctrl.contact.force_display import FingerForce, ForceSnapshot, FINGERS, estimated_normal_totals

        rows = [FingerForce(s, f, "VALID", (0, 0, 0), (2, 3, 0), (1, 0, 0)) for s in ("left", "right") for f in FINGERS]
        self.assertEqual(estimated_normal_totals(ForceSnapshot(0, tuple(rows))), (10, 10))
        rows[0] = FingerForce("left", "thumb", "STALE")
        self.assertEqual(estimated_normal_totals(ForceSnapshot(0, tuple(rows))), (None, 10))


class CadenceTests(unittest.TestCase):
    def test_delayed_tick_uses_elapsed_time_without_catch_up_publications(self):
        data = timed(("left", "right"))
        stream = SharedStageStream(data, limits())
        measured = {s: [0.0] * 28 for s in ("left", "right")}
        stream.start(feedback(0, measured), 0)
        first = stream.tick(0.01, feedback(0.01, measured))
        second = stream.tick(0.035, feedback(0.035, measured))
        for side in stream.arms:
            stage = data["schedule"]["stages"][0]
            self.assertEqual(first["commands"][side], sample(stage, side, 1))
            self.assertEqual(second["commands"][side], sample(stage, side, 3.5))
        self.assertIsNone(stream.tick(0.036, feedback(0.036, measured)))

    def test_jitter_preserves_corners_and_completes_with_contact_lag(self):
        for active in (("left",), ("right",), ("left", "right")):
            with self.subTest(active=active):
                data = timed(active)
                stream = SharedStageStream(data, limits())
                measured = {s: [0.0] * 28 for s in ("left", "right")}
                stream.start(feedback(0, measured), 0)
                seen = {i: [] for i in range(len(data["schedule"]["stages"]))}
                now = 0.0
                # Includes the 10.919 -> 10.1 ms transition from the real fault,
                # alternating intervals, and occasional longer but valid ticks.
                intervals = (0.010919112, 0.0101, 0.01, 0.011, 0.025, 0.01)
                for tick in range(20000):
                    now += intervals[tick % len(intervals)]
                    frame = stream.tick(now, feedback(now, measured))
                    self.assertIsNotNone(frame)
                    seen[frame["index"]].append(frame["commands"])
                    for side in active:
                        measured[side] = frame["commands"][side][:6] + [0.0] * 22
                    if stream.done:
                        break
                self.assertTrue(stream.done)
                for index, stage in enumerate(data["schedule"]["stages"]):
                    cursor = 0
                    for waypoint in stage["waypoints_rad"]:
                        while cursor < len(seen[index]) and any(
                            max(abs(a - b) for a, b in zip(seen[index][cursor][s], waypoint[s])) > 1e-10 for s in active
                        ):
                            cursor += 1
                        self.assertLess(cursor, len(seen[index]), "A geometric corner was skipped")

    def test_irregular_interval_acceleration_and_real_limit_violation(self):
        # q(t)=a*t^2/2 has exactly constant acceleration, independently of sampling.
        cap = ([1.0], [0.3], [0.01])
        first, second = 0.025, 0.01
        for acceleration in (0.29, 0.31):
            previous = acceleration * first**2 / 2
            current = acceleration * (first + second) ** 2 / 2
            velocity = previous / first
            args = ([current], [previous], [velocity], second, cap)
            if acceleration < 0.3:
                check_step(*args, previous_dt=first)
            else:
                with self.assertRaisesRegex(ValueError, "joint_index=0.*acceleration=0.310000000/0.300000000"):
                    check_step(*args, previous_dt=first)
        for q, bounds in ((0.02, ([0.1], [100.0], [0.1])), (0.02, ([100.0], [100.0], [0.01]))):
            with self.assertRaisesRegex(ValueError, "Reviewed command violates"):
                check_step([q], [0.0], [q / second], second, bounds, previous_dt=first)

    def test_rejected_command_records_timing_and_latches_whole_stream(self):
        events = []
        stream = SharedStageStream(timed(), limits(), lambda kind, **data: events.append(dict(kind=kind, **data)))
        measured = {s: [0.0] * 28 for s in ("left", "right")}
        stream.start(feedback(0, measured), 0)
        with patch("ada_grasp_ctrl.ros_execution.shared_stream.stage_reference", return_value=[0.5] * 28):
            with self.assertRaisesRegex(ValueError, "left: Reviewed command.*joint_index=0"):
                stream.tick(0.01, feedback(0.01, measured))
        rejected = next(row for row in events if row["kind"] == "command_rejected")
        self.assertEqual(rejected["side"], "left")
        self.assertEqual(rejected["command_dt_s"], 0.01)
        self.assertEqual(rejected["reference_elapsed_s"], 0.01)
        self.assertFalse(any(row["kind"] == "prepared_frame" for row in events))
        self.assertTrue(all(not guard.running for guard in stream.guards.values()))
        with self.assertRaises(ValueError):
            stream.tick(0.02, feedback(0.02, measured))
