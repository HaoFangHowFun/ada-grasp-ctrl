"""Delayed hardware IPC under the existing fake publisher clock; no ROS drivers."""

from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ada_grasp_ctrl.pipeline.mpc_episode import settings
from ada_grasp_ctrl.pipeline.mpc_handoff import carry_stages, release_stages
from ada_grasp_ctrl.ros_execution import mpc_adapter, shared_executor
from shared_executor_fixtures import feedback, limits
from test_timed_trajectory import placement_packet
from test_unified_publisher import Clock
import test_unified_publisher as publisher_mock


class DelayedWorker:
    """One owned mailbox whose reply becomes readable on the fake monotonic clock."""

    instances = []
    delay = 0.08
    delayed_phases = ("place", "settle")
    reply_changes = {}

    def __init__(self, python, initialization, log, *, module):
        self.instances.append(self)
        self.plan = initialization["plan"]
        self.side = self.plan["plan_identity"]["active_arms"][0]
        self.pending = None
        self.requests = []
        self.closed = False
        self.native_count = 0
        self.timeouts = []

    def submit_state(self, request):
        assert self.pending is None, "second pending request"
        assert not self.closed
        self.requests.append(deepcopy(request))
        self.request = request
        self.pending = request["now"]

    def poll(self, *, raw, timeout):
        if self.closed:
            raise ValueError("MPC worker disconnected")
        if self.pending is None:
            return None
        self.timeouts.append((self.request.get("phase"), timeout))
        age = shared_executor.time.monotonic() - self.pending
        if timeout is not None and age > timeout:
            raise TimeoutError("MPC IPC/solve deadline missed")
        operation = self.request.get("operation", "solve")
        delay = self.delay if self.request.get("phase") in self.delayed_phases else 0.001
        if operation == "plan_retreat":
            delay = 0.25
        if age + 1e-9 < delay:
            return None
        self.pending = None
        r = self.request
        owner = dict(request_id=r["request_id"], operation=operation)
        if operation == "plan_retreat":
            from ada_grasp_ctrl.pipeline.mpc_episode import runtime_stage

            original = next(s for s in self.plan["schedule"]["stages"] if s["phase"] == "retreat")
            stage = runtime_stage(
                original,
                self.side,
                np.asarray(r["goal"]),
                np.asarray(r["goal"])[6:],
                packet=self.plan,
                limits=r["limits"],
            )
            return dict(**owner, stages=[stage], retreat_planning=dict(status="success", test_fixture=True))
        if operation != "solve":
            builder = release_stages if operation == "validate_release" else carry_stages
            return dict(**owner, stages=builder(self.plan, self.side, r["goal"], r["limits"]), carry_checked={})
        native = r.get("phase") in ("pregrasp", "grasp", "squeeze")
        if native:
            self.native_count += 1
        command = np.asarray(r["q_cmd"]).copy()
        command[6:] += 0.00001
        return {
            **dict(
                **owner,
                command=None if native and self.native_count >= 4 else command.tolist(),
                complete=False,
                grasp_complete=self.native_count >= 4,
                diagnostics={},
                computed_at=r["now"],
                solve_duration_s=delay,
            ),
            **self.reply_changes,
        }

    def close(self):
        self.closed = True


class SoftDeadlineTests(unittest.TestCase):
    def setUp(self):
        DelayedWorker.delay = 0.08
        DelayedWorker.delayed_phases = ("place", "settle")
        DelayedWorker.reply_changes = {}
        self.contexts = ExitStack()
        self.addCleanup(self.contexts.close)
        self.records = []
        self.clock = Clock()
        self.contexts.enter_context(patch.object(shared_executor, "time", self.clock))
        self.contexts.enter_context(patch.object(mpc_adapter, "MPCWorker", DelayedWorker))
        self.feed = self.contexts.enter_context(
            patch.object(mpc_adapter, "LiveFeed", return_value=SimpleNamespace(sample=lambda: (None, {})))
        )

    def make_driver(self, side="right"):
        packet = placement_packet((side,))
        config = dict(
            settings=settings({}, {"enabled": True}),
            python="unused",
            robot_snapshot="unused",
            package_share="unused",
            table_plane="unused",
        )
        log = SimpleNamespace(
            path=Path("/tmp/soft_deadline_mock_unused.json"),
            result={},
            event=lambda kind, **data: self.records.append((kind, data)),
        )
        driver = mpc_adapter.HardwareMPC(packet, config, {side: None}, log)
        driver.limits = limits()
        driver.grasp_complete = driver.running = True
        driver.next_solve = self.clock.now
        return driver

    def tick(self, driver, now, phase="place", command=None):
        self.clock.now = now
        command = [0.0] * 28 if command is None else command
        stage = next(s for s in driver.packet["schedule"]["stages"] if s["phase"] == phase)
        return driver.reference(
            now, feedback(now, {s: [0.0] * 28 for s in ("left", "right")}), command, stage=stage, elapsed=0.1
        )

    def timing(self, outcome):
        return [r for k, r in self.records if k == "mpc_solve_timing" and r["outcome"] == outcome]

    def test_fresh_80_120_150_200_ms_hold_and_current_command_anchor_both_sides(self):
        for side in ("left", "right"):
            for delay in (0.08, 0.12, 0.15, 0.2):
                with self.subTest(side=side, delay=delay):
                    self.clock.now = 1.0
                    self.records.clear()
                    DelayedWorker.delay = delay
                    driver = self.make_driver(side)
                    self.tick(driver, 1.0)
                    request = deepcopy(driver.worker.requests[0])
                    applied = [0.000001] * 28
                    for tick in range(1, round(delay * 100)):
                        np.testing.assert_array_equal(self.tick(driver, 1 + tick / 100, command=applied), applied)
                        self.assertEqual(len(driver.worker.requests), 1)
                    result = self.tick(driver, 1 + delay, command=applied)
                    np.testing.assert_array_equal(result, applied)  # New segment begins at current bounded output.
                    self.assertEqual(driver.anchor, applied)
                    self.assertNotEqual(driver.goal, applied)
                    self.assertEqual(request, driver.worker.requests[0])
                    self.assertEqual(len(self.timing("soft_deadline_miss")), int(delay > 0.1))
                    outcome = "late_accepted" if delay > 0.1 else "on_time_accepted"
                    row = self.timing(outcome)[0]
                    self.assertAlmostEqual(row["request_age_s"], delay)
                    self.assertAlmostEqual(row["solve_duration_s"], delay)
                    self.assertEqual(row["submitted_at"], 1.0)
                    self.assertTrue(all(timeout is None for _, timeout in driver.worker.timeouts))
                    self.assertLessEqual(len(driver.worker.requests), 2)

    def test_previous_segment_finishes_then_holds_without_resetting_clock(self):
        driver = self.make_driver()
        driver.anchor, driver.goal, driver.segment_started = [0.0] * 28, [0.001] * 28, 0.95
        DelayedWorker.delay = 0.2
        np.testing.assert_allclose(self.tick(driver, 1), 0.0005)
        np.testing.assert_allclose(self.tick(driver, 1.02), 0.0007)
        np.testing.assert_allclose(self.tick(driver, 1.05), 0.001)
        np.testing.assert_allclose(self.tick(driver, 1.15), 0.001)
        self.assertEqual(driver.segment_started, 0.95)
        self.tick(driver, 1.2)
        self.assertAlmostEqual(self.timing("late_accepted")[0]["hold_duration_s"], 0.15)

    def test_never_responding_and_stale_replies_expire_without_new_request(self):
        for delay, changes in ((float("inf"), {}), (0.26, {}), (0.2, {"computed_at": 0.9})):
            with self.subTest(delay=delay, changes=changes):
                self.clock.now = 1
                driver = self.make_driver()
                DelayedWorker.delay, DelayedWorker.reply_changes = delay, changes
                self.tick(driver, 1)
                with self.assertRaisesRegex(ValueError, "Stale"):
                    for t in range(1, 28):
                        self.tick(driver, 1 + t / 100)
                self.assertIsNone(driver.goal)
                self.assertEqual(len(driver.worker.requests), 1)
                driver.close()
                self.assertTrue(driver.worker.closed)

    def test_native_and_stage3_hard_deadlines_survive_phase_change(self):
        for phase, native in (("grasp", True), ("squeeze", True), ("lift", False), ("transport", False)):
            self.clock.now = 1
            driver = self.make_driver()
            driver.grasp_complete = not native
            DelayedWorker.delayed_phases = (phase,)
            DelayedWorker.delay = 0.12
            self.tick(driver, 1, phase)
            with self.assertRaisesRegex(TimeoutError, "deadline"):
                self.tick(driver, 1.11, "place")
            self.assertEqual(driver.worker.timeouts[-1][1], 0.1)
        # Independently preserve the solve-duration check even with a quick IPC reply.
        self.clock.now = 1
        driver = self.make_driver()
        DelayedWorker.delay = 0.001
        DelayedWorker.reply_changes = {"solve_duration_s": 0.12}
        self.tick(driver, 1, "lift")
        with self.assertRaisesRegex(ValueError, "solve deadline"):
            self.tick(driver, 1.01, "place")

    def test_place_response_discarded_at_settle_and_release_drains_before_check(self):
        for side in ("left", "right"):
            self.clock.now = 1
            driver = self.make_driver(side)
            DelayedWorker.delay = 0.15
            self.tick(driver, 1, "place")
            self.tick(driver, 1.1, "settle")
            self.tick(driver, 1.15, "settle")
            self.assertIsNone(driver.goal)
            self.assertEqual(driver.worker.requests[-1]["phase"], "settle")
            frozen = [0.000002] * 28
            driver.finish_placement(1.2, frozen)
            self.tick(driver, 1.3, "settle", frozen)
            self.assertEqual(driver.goal, frozen)
            self.assertEqual(driver.worker.requests[-1]["operation"], "validate_release")
            self.assertEqual(driver.worker.requests[-1]["goal"], frozen)
            self.tick(driver, 1.31, "settle", frozen)
            self.assertTrue(driver.release_checked)
            self.assertEqual(driver.info["end_s"], 1.2)
            self.assertEqual(len([r for r in driver.worker.requests if r.get("operation") == "validate_release"]), 1)
            self.assertEqual(len(self.timing("obsolete_discarded")), 2 * ((side == "right") + 1))

    def test_solver_error_missing_sensing_and_ownership_are_not_softened(self):
        for changes, message in (
            ({"error": "Native solver rejected/degraded", "solver_degraded": True}, "rejected/degraded"),
            ({"error": "invalid tactile"}, "invalid tactile"),
            ({"request_id": "other:1"}, "ownership mismatch"),
            ({"operation": "plan_retreat"}, "ownership mismatch"),
        ):
            self.clock.now = 1
            driver = self.make_driver()
            DelayedWorker.delay, DelayedWorker.reply_changes = 0.15, changes
            self.tick(driver, 1)
            with self.assertRaisesRegex(ValueError, message):
                self.tick(driver, 1.15)
            self.assertIsNone(driver.goal)
            self.assertEqual(len(driver.worker.requests), 1)
        self.clock.now = 1
        driver = self.make_driver()
        self.feed.return_value.sample = lambda: (_ for _ in ()).throw(ValueError("missing sensing"))
        with self.assertRaisesRegex(ValueError, "missing sensing"):
            self.tick(driver, 1)
        self.assertEqual(len(driver.worker.requests), 0)

    def test_malformed_commands_and_timing_do_not_become_late_acceptances(self):
        for changes in (
            {"command": [0.0]},
            {"command": [float("nan")] * 28},
            {"command": None},
            {"solve_duration_s": float("inf")},
            {"solve_duration_s": float("nan")},
            {"solve_duration_s": -1.0},
        ):
            with self.subTest(changes=changes):
                self.clock.now = 1
                self.records.clear()
                driver = self.make_driver()
                DelayedWorker.delay, DelayedWorker.reply_changes = 0.15, changes
                self.tick(driver, 1)
                with self.assertRaises(ValueError):
                    self.tick(driver, 1.15)
                self.assertIsNone(driver.goal)
                self.assertFalse(self.timing("late_accepted"))
                self.assertEqual(len(self.timing("failure")), 1)

    def test_pending_release_expiration_and_worker_rejection_still_fail(self):
        for changes, end, message in (({}, 1.26, "Stale"), ({"error": "rejected"}, 1.2, "rejected")):
            self.clock.now = 1
            driver = self.make_driver()
            DelayedWorker.delay = 0.2 if changes else float("inf")
            DelayedWorker.reply_changes = changes
            self.tick(driver, 1)
            frozen = [0.000002] * 28
            driver.finish_placement(1.05, frozen)
            with self.assertRaisesRegex(ValueError, message):
                self.tick(driver, end, command=frozen)
            self.assertEqual(driver.goal, frozen)
            self.assertFalse(driver.release_checked)
            self.assertEqual(len(driver.worker.requests), 1)

    def test_real_ipc_default_deadline_remains_hard(self):
        from ada_grasp_ctrl.mpc.ipc import MPCWorker
        from unittest.mock import Mock

        worker = MPCWorker.__new__(MPCWorker)
        worker.pending = 1.0
        worker.process = Mock()
        worker.process.poll.return_value = None
        with patch("ada_grasp_ctrl.mpc.ipc.time.monotonic", return_value=1.15):
            with self.assertRaisesRegex(TimeoutError, "deadline"):
                worker.poll(raw=True)
            with patch("ada_grasp_ctrl.mpc.ipc.select.select", return_value=([], [], [])) as select:
                self.assertIsNone(worker.poll(raw=True, timeout=None))
                self.assertEqual(select.call_args.args[-1], 0)

    def test_cancel_pending_closes_owned_worker(self):
        driver = self.make_driver()
        DelayedWorker.delay = 0.2
        self.tick(driver, 1)
        driver.close()
        self.assertTrue(driver.worker.closed)
        self.assertIsNone(driver.pending_solve)
        with self.assertRaisesRegex(ValueError, "disconnected"):
            self.tick(driver, 1.2)
        self.assertIsNone(driver.goal)

    def test_full_publisher_late_replies_preserve_cadence_bounds_and_handoffs(self):
        real_driver = mpc_adapter.HardwareMPC

        def construct(packet, config, runtimes, log):
            log.path = Path("/tmp/soft_deadline_mock_unused.json")
            try:
                return real_driver(packet, config, runtimes, log)
            finally:
                del log.path

        for side in ("left", "right"):
            for delay in (0.08, 0.12, 0.15, 0.2):
                DelayedWorker.delay = delay
                packet = placement_packet((side,))
                before = deepcopy(packet)
                config = dict(
                    settings=settings({}, {"enabled": True}),
                    python="unused",
                    robot_snapshot="unused",
                    package_share="unused",
                    table_plane="unused",
                )
                with patch.object(mpc_adapter, "HardwareMPC", construct):
                    records, result = publisher_mock.PublicationTests().run_fake(packet, mpc_config=config)
                self.assertTrue(result["task_completed"])
                self.assertEqual(packet, before)
                worker = DelayedWorker.instances[-1]
                self.assertTrue(worker.closed)
                frames = [v for k, v in records if k == "paired_published"]
                self.assertTrue(all(abs(f["command_dt_s"] - 0.01) < 1e-8 for f in frames))
                misses = [v for k, v in records if k == "mpc_solve_timing" and v["outcome"] == "soft_deadline_miss"]
                self.assertEqual(len(misses), len({r["request_id"] for r in misses}))
                self.assertEqual(bool(misses), delay > 0.1)
                for phase in ("place", "settle"):
                    phase_frames = [f for f in frames if f["phase"] == phase]
                    self.assertEqual(len({f["stage_start_time"] for f in phase_frames}), 1)
                    original = next(s for s in packet["schedule"]["stages"] if s["phase"] == phase)
                    self.assertEqual(phase_frames[0]["duration_s"], original["duration_s"])
                operations = [r.get("operation") for r in worker.requests]
                for operation in ("validate_carry", "validate_release", "plan_retreat"):
                    self.assertEqual(operations.count(operation), 1)
                release = next(r for r in worker.requests if r.get("operation") == "validate_release")
                for f in [f for f in frames if f["phase"] in ("release_1", "release_2")]:
                    np.testing.assert_array_equal(f["reference"][side][:6], release["goal"][:6])
