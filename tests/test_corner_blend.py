"""Checked local blends, continuous timing and fail-closed offline execution."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from ada_grasp_ctrl.motion_planning.corner_blend import merge_collinear, smooth_checked_path
from ada_grasp_ctrl.motion_planning.placement_collision import Observation
from ada_grasp_ctrl.placement.target import digest
from ada_grasp_ctrl.ros_execution.rounded_path import geometry, sample_path
from ada_grasp_ctrl.ros_execution.trajectory import retime, sample, validate_packet, DT
from ada_grasp_ctrl.ros_execution.shared_packet import stage_reference
from ada_grasp_ctrl.ros_execution.shared_stream import SharedStageStream
from shared_executor_fixtures import limits, feedback
from test_nominal_hardware_placement import NominalScene
from test_timed_trajectory import placement_packet


def corner():
    points = np.zeros((3, 56))
    points[1, 0] = points[2, 0] = 0.2
    points[2, 1] = 0.3
    return list(points)


def rounded_packet():
    data = placement_packet(("left",))
    source = data["trajectory_source"]
    stage = source["stages"][-1]
    start = stage["arms"]["left"]["start_positions_rad"]
    end = stage["arms"]["left"]["positions_rad"]
    middle = [(a + b) / 2 for a, b in zip(start, end)]
    middle[3] += 0.02
    stage["waypoints_rad"] = [{"left": middle}, {"left": end}]
    stage["rounding_radius_rad"] = 0.05
    data["nominal_plan"]["plan_sha256"] = digest({k: v for k, v in data["nominal_plan"].items() if k != "plan_sha256"})
    data["schedule"] = retime(
        source, {s: data["snapshot"][s]["positions_rad"] for s in data["snapshot"]}, limits(), task="placement"
    )
    return data


class CornerPlanningTests(unittest.TestCase):
    def test_thirteen_segments_become_two_without_removing_real_corner(self):
        a, b, c = corner()
        path = [a, b, *[b + u * (c - b) for u in np.linspace(1 / 12, 1, 12)]]
        reduced = merge_collinear(path)
        self.assertEqual(len(path) - 1, 13)
        np.testing.assert_array_equal(reduced, [a, b, c])
        np.testing.assert_array_equal(merge_collinear([a, b, a]), [a, b, a])
        altered = b.copy()
        altered[1] = 1e-7
        self.assertEqual(len(merge_collinear([a, altered, b])), 3)

    def test_curves_checked_at_exact_points_and_retreat_contact_rejected(self):
        scene = NominalScene(["left"])
        path = corner()
        scene.configure(path[0], "approach", np.eye(4))
        seen = []

        def query(q):
            seen.append(q.copy())
            return Observation({}, {}, [])

        with patch.object(scene, "query", side_effect=query):
            reduced, radius, report = smooth_checked_path(scene, path, {"resolution": 0.02}, lambda: False)
        self.assertEqual(radius, 0.05)
        self.assertEqual(report["status"], "rounded")
        self.assertTrue(any(0 < q[0] < 0.2 and q[1] > 0 for q in seen))
        for q in seen:
            np.testing.assert_array_equal(q[6:], 0)
        scene.mode = "retreat"
        with patch.object(scene, "query", return_value=Observation({}, {(1, 2): -0.001}, [])):
            result, radius, report = smooth_checked_path(scene, path, {"resolution": 0.02}, lambda: False)
        self.assertIsNone(radius)
        np.testing.assert_array_equal(result, reduced)
        self.assertEqual(report["status"], "rejected")
        with patch.object(scene, "query", return_value=Observation({}, {}, [{"collision": True}])):
            _, radius, report = smooth_checked_path(scene, path, {"resolution": 0.02}, lambda: False)
        self.assertIsNone(radius)

    def test_deadline_after_query_and_cancellation_do_not_accept_curve(self):
        scene = NominalScene(["left"])
        scene.configure(corner()[0], "approach", np.eye(4))
        with patch("ada_grasp_ctrl.motion_planning.corner_blend.time.monotonic", side_effect=[0, 0, 0, 0, 1, 1]):
            _, radius, report = smooth_checked_path(scene, corner(), {"resolution": 0.02}, lambda: False)
        self.assertIsNone(radius)
        self.assertEqual(report["status"], "timeout")
        self.assertGreater(report["wall_s"], report["budget_s"])
        with self.assertRaises(InterruptedError):
            smooth_checked_path(scene, corner(), {"resolution": 0.02}, lambda: True)

    def test_blend_has_matching_nonzero_tangents_at_every_join(self):
        points = [{"left": q[:28].tolist()} for q in corner()]
        primitives = geometry(points, 0.05)
        total = sum(p["span"] for p in primitives)
        cursor = 0.0
        for primitive in primitives[:-1]:
            cursor += primitive["span"]
            p = cursor / total
            eps = 1e-7
            a, b, c = [np.array(sample_path(primitives, "left", p + u)) for u in (-eps, 0, eps)]
            np.testing.assert_allclose((b - a) / eps, (c - b) / eps, atol=2e-6)
            self.assertGreater(np.linalg.norm((c - a) / (2 * eps)), 0.1)


class RoundedTimingTests(unittest.TestCase):
    def test_default_release_waits_for_measured_open_hand_before_retreat(self):
        data = placement_packet(("left",))
        events = []
        stream = SharedStageStream(data, limits(), lambda kind, **row: events.append(dict(kind=kind, **row)))
        measured = {s: data["snapshot"][s]["positions_rad"].copy() for s in ("left", "right")}
        stream.start(feedback(0, measured), 0)
        waiting = 0
        for tick in range(12000):
            now = (tick + 1) * DT
            frame = stream.tick(now, feedback(now, measured))
            if frame:
                measured.update(frame["commands"])
                if frame["phase"] == "release_2" and waiting < 10:
                    measured["left"] = measured["left"][:6] + [0.1] * 22
                    if frame["reference_elapsed_s"] >= frame["duration_s"]:
                        self.assertEqual(stream.schedule["stages"][stream.index]["phase"], "release_2")
                        waiting += 1
            if stream.done:
                break
        self.assertEqual(waiting, 10)
        self.assertTrue(stream.done)
        completed = next(e for e in events if e["kind"] == "stage_completed" and e["phase"] == "release_2")
        self.assertTrue(completed["hand_arrival_required"])

    def test_shared_preview_exact_geometry_continuous_speed_and_jitter_limits(self):
        from ada_grasp_ctrl.pipeline.dual_viewer import sample_shared_preview

        data = rounded_packet()
        validate_packet(data, environment="mock", kind=data["kind"])
        stage = data["schedule"]["stages"][-1]
        self.assertEqual(len(stage["segment_ticks"]), 1)
        for tick in np.linspace(1, stage["segment_ticks"][0] - 1, 25):
            elapsed = tick * DT
            self.assertEqual(
                sample(stage, "left", elapsed / DT), stage_reference(stage, "left", [], elapsed, stage["duration_s"])
            )
            q = np.array(sample(stage, "left", tick))
            preview = sample_shared_preview(
                data, 100 * (stage["stage_start_time"] + elapsed) / data["schedule"]["end_time"]
            )
            np.testing.assert_allclose(preview[:28], q, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(preview[28:], 0)
            v = (np.array(sample(stage, "left", tick + 0.001)) - np.array(sample(stage, "left", tick - 0.001))) / 0.002
            self.assertGreater(np.linalg.norm(v), 0)
            np.testing.assert_array_equal(q[6:], 0)
        stream = SharedStageStream(data, limits())
        measured = {s: data["snapshot"][s]["positions_rad"].copy() for s in ("left", "right")}
        stream.start(feedback(0, measured), 0)
        now = 0.0
        for tick in range(15000):
            now += (0.010919112, 0.0101, 0.025, 0.01)[tick % 4]
            frame = stream.tick(now, feedback(now, measured))
            if frame:
                measured.update(frame["commands"])
            if stream.done:
                break
        self.assertTrue(stream.done)

    def test_tampered_curve_rejected_and_speed_scale_applies(self):
        data = rounded_packet()
        initial = {s: data["snapshot"][s]["positions_rad"] for s in data["snapshot"]}
        slow = retime(data["trajectory_source"], initial, limits(), task="placement", speed_scale=0.5)
        self.assertGreaterEqual(
            slow["stages"][-1]["duration_s"] + 0.02, 2 * data["schedule"]["stages"][-1]["duration_s"]
        )
        altered = deepcopy(data)
        altered["schedule"]["stages"][-1]["rounded_path"][1]["controls"]["left"][1][0] += 0.001
        with self.assertRaisesRegex(ValueError, "differs"):
            validate_packet(altered, environment="mock", kind=data["kind"])
        data["trajectory_source"]["stages"][-1]["waypoints_rad"][0]["left"][6] = 0.1
        with self.assertRaisesRegex(ValueError, "fingers"):
            retime(data["trajectory_source"], initial, limits(), task="placement")
