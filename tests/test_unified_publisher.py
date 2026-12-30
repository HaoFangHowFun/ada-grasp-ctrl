"""Exercise the real shared publication loop with in-process fake ROS owners only."""

from contextlib import nullcontext
import os
import sys
import threading
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import Mock, patch

import numpy as np

from shared_executor_fixtures import description, limits
from test_timed_trajectory import timed, placement_packet
from ada_grasp_ctrl.ros_execution import shared_executor, start_alignment


class Clock:
    def __init__(self):
        self.now = 1.0

    def monotonic(self):
        return self.now

    def sleep(self, duration):
        self.now += duration


class PublicationTests(unittest.TestCase):
    def run_fake(
        self,
        packet,
        *,
        cancel=False,
        broken=False,
        environment="mock",
        observed=None,
        reject=None,
        initial=None,
        validator=None,
        reject_start=False,
        right_feedback_after=0,
        delayed_topic=None,
        mpc_config=None,
    ):
        clock, publishers, runtimes = Clock(), {}, {}
        stopped = threading.Event()
        records = []

        class Message:
            def __init__(self, name, position):
                self.name, self.position = name, position
                self.header = SimpleNamespace(stamp=None)

        class Publisher:
            def __init__(self, topic):
                self.topic = topic
                self.rows = []

            def get_subscription_count(self):
                return 1

            def publish(self, message):
                if self.topic == delayed_topic:
                    clock.sleep(0.334)
                if broken:
                    raise RuntimeError("fake transport failure")
                self.rows.append(message)
                if self.topic == "/combined":
                    for i, side in enumerate(("left", "right")):
                        runtimes[side].feedback["arm"].q = np.array(message.position[i * 6 : (i + 1) * 6])
                else:
                    side = self.topic.split("/")[1]
                    # Contact prevents finger arrival; publication must remain nominal.
                    runtimes[side].feedback["hand"].q = np.zeros(22)
                if cancel:
                    stopped.set()

        class Node:
            def create_publisher(self, message, topic, qos):
                pub = Publisher(topic)
                publishers[topic] = pub
                return pub

            def get_clock(self):
                return SimpleNamespace(
                    now=lambda: SimpleNamespace(
                        to_msg=lambda: SimpleNamespace(sec=int(clock.now), nanosec=int(clock.now % 1 * 1e9))
                    )
                )

            def get_fully_qualified_name(self):
                return "/fake_shared_owner"

            def destroy_node(self):
                pass

        class Runtime:
            def __init__(self, config, log):
                self.c, self.log = config, log
                self.side = config["side"]
                self.node, self.JointState = Node(), Message
                self.description, self.fault = observed or description(), None
                self.hand_command = f"/{self.side}/hand_command"
                self.feedback = {
                    g: SimpleNamespace(q=np.zeros(n), received=clock.now) for g, n in (("arm", 6), ("hand", 22))
                }
                if initial is not None:
                    self.feedback["arm"].q = np.array(initial[self.side][:6])
                    self.feedback["hand"].q = np.array(initial[self.side][6:])
                self.spin_count = 0
                self.aborted = False
                runtimes[self.side] = self

            def preflight(self, execute):
                self.log.result["driver_interfaces"] = dict(fake=True, execute=execute)

            def spin(self, seconds):
                self.spin_count += 1
                for row in self.feedback.values():
                    row.received = clock.now

            def fresh(self):
                return self.side != "right" or self.spin_count >= right_feedback_after

            def watchdog(self):
                pass

            def wait(self, predicate, reason):
                if not predicate():
                    raise ValueError(reason)

            def abort(self):
                self.aborted = True

        class Model:
            def __init__(self, desc, config):
                source = limits()[config["side"]]
                self.limits = {
                    g: tuple(np.array(source[k][sl]) for k in ("lower", "upper", "velocity"))
                    for g, sl in (("arm", slice(0, 6)), ("hand", slice(6, 28)))
                }

        modules = {}
        for name in (
            "ada_grasp_ctrl.ros_execution.runtime",
            "ada_grasp_ctrl.ros_execution.model",
            "dual_sharpa_wave",
            "dual_sharpa_wave.qos",
        ):
            modules[name] = ModuleType(name)
        modules["ada_grasp_ctrl.ros_execution.runtime"].Runtime = Runtime
        modules["ada_grasp_ctrl.ros_execution.runtime"].ARM_COMMAND = "/combined"
        modules["ada_grasp_ctrl.ros_execution.model"].Model = Model
        modules["dual_sharpa_wave.qos"].hand_qos = lambda: 1
        log = SimpleNamespace(result={}, event=lambda kind, **data: records.append((kind, data)))
        with (
            patch.dict(sys.modules, modules),
            patch.object(shared_executor, "time", clock),
            (
                patch.object(start_alignment, "placement_start_validator", return_value=validator)
                if validator is not None
                else nullcontext()
            ),
            patch.dict(
                os.environ,
                ROS_DOMAIN_ID="87" if environment == "hardware" else "88",
                ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST",
            ),
        ):

            def execute():
                if environment == "hardware" or mpc_config is not None:
                    # Exercise the actual hardware loop using only in-process fake ROS owners.
                    return shared_executor._execute_shared(
                        packet, log, stopped, environment=environment, mpc_config=mpc_config
                    )
                return shared_executor.execute_shared(packet, log, stopped)

            if reject:
                with self.assertRaisesRegex(ValueError, reject):
                    execute()
                self.assertFalse(publishers)
            elif right_feedback_after == float("inf"):
                with self.assertRaisesRegex(TimeoutError, "fresh joint feedback: right"):
                    execute()
                self.assertEqual(log.result["published_frames"], 0)
                self.assertTrue(all(not pub.rows for pub in publishers.values()))
            elif reject_start:
                with self.assertRaisesRegex(ValueError, "startup collision"):
                    execute()
                self.assertEqual(log.result["published_frames"], 0)
                self.assertTrue(all(not pub.rows for pub in publishers.values()))
                self.assertTrue(all(runtimes[s].aborted for s in packet["plan_identity"]["active_arms"]))
            elif delayed_topic is not None:
                with self.assertRaisesRegex(ValueError, "Command-rate stall"):
                    execute()
                self.assertEqual(log.result["published_frames"], 1)
            elif cancel or broken:
                with self.assertRaises(RuntimeError):
                    execute()
                self.assertEqual(log.result["final_state"], "FAULT")
                self.assertTrue(all(runtimes[s].aborted for s in packet["plan_identity"]["active_arms"]))
            else:
                result = execute()
                self.assertTrue(result["task_completed"])
                arms = packet["plan_identity"]["active_arms"]
                self.assertEqual(set(publishers), {"/combined", *[f"/{s}/hand_command" for s in arms]})
                for s in arms:
                    self.assertEqual(len(publishers["/combined"].rows), len(publishers[f"/{s}/hand_command"].rows))
                    for a, h in zip(publishers["/combined"].rows, publishers[f"/{s}/hand_command"].rows):
                        self.assertIs(a.header.stamp, h.header.stamp)
                if mpc_config is None:
                    self.assertTrue(
                        all(
                            data["commands"] == data["reference"]
                            for kind, data in records
                            if kind == "paired_published"
                        )
                    )

        return records, log.result

    def test_publication_delay_is_attributed_before_stall_abort(self):
        for topic in ("/combined", "/left/hand_command", "/right/hand_command"):
            with self.subTest(topic=topic):
                events, _ = self.run_fake(placement_packet(), delayed_topic=topic)
                timing = next(data["timing_s"] for kind, data in events if kind == "paired_published")
                durations = {"/combined": timing["arm_publish"]}
                durations.update({f"/{side}/hand_command": dt for side, dt in timing["hand_publish"].items()})
                for name, dt in durations.items():
                    self.assertAlmostEqual(dt, 0.334 if name == topic else 0.0)

    def test_start_waits_for_delayed_feedback_and_aborts_if_it_never_arrives(self):
        for delay in (12, float("inf")):
            with self.subTest(delay=delay):
                self.run_fake(placement_packet(("right",)), right_feedback_after=delay)

    def test_hardware_alignment_uses_common_loop_and_rejects_collision_before_any_publication(self):
        from ada_grasp_ctrl.ros_execution.shared_hardware import KIND

        for active in (("left",), ("left", "right")):
            packet = placement_packet(active)
            packet.update(
                environment="hardware",
                kind=KIND,
                operator_review_required=True,
                source=dict(plan_path="synthetic.json", references={"synthetic.json": "0" * 64}),
            )
            initial = {s: [0.0] * 28 for s in ("left", "right")}
            for side in active:
                initial[side][27] = -0.000222612
            validator = Mock(return_value=dict(status="success"))
            records, result = self.run_fake(packet, environment="hardware", initial=initial, validator=validator)
            validator.assert_called_once()
            frames = [data for kind, data in records if kind == "paired_published"]
            self.assertEqual(frames[0]["phase"], "start_alignment")
            self.assertEqual(frames[0]["index"], -1)
            self.assertEqual(result["completed_stages"], len(packet["schedule"]["stages"]))
            self.assertEqual(next(f["phase"] for f in frames if f["index"] == 0), "hand_preshape")
            self.run_fake(
                packet,
                environment="hardware",
                initial=initial,
                validator=Mock(side_effect=ValueError("startup collision")),
                reject_start=True,
            )
            self.run_fake(packet, environment="hardware", initial=initial, validator=validator, cancel=True)

    def test_all_six_routes_share_actual_publication_loop(self):
        for factory in (timed, placement_packet):
            for active in (("left",), ("right",), ("left", "right")):
                with self.subTest(task=factory.__name__, active=active):
                    self.run_fake(factory(active))

    def test_fault_and_cancel_abort_all_active_sides(self):
        self.run_fake(placement_packet(), cancel=True)
        self.run_fake(timed(("left",)), broken=True)

    def test_hardware_uses_project_geometry_but_mock_still_requires_equality(self):
        from test_project_model_authority import hardware_packet

        changed = description().replace('xyz="0 0 0.1"', 'xyz="0.033 -0.995 0.01"')
        self.run_fake(hardware_packet(), environment="hardware", observed=changed)
        self.run_fake(timed(), observed=changed, reject="ROS/source kinematics differ")
        malformed = description().replace('name="left_J1"', 'name="missing_J1"')
        self.run_fake(hardware_packet(), environment="hardware", observed=malformed, reject="Missing revolute")
