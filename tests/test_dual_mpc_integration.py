"""Phase 2 stage dispatch, real isolated episodes and mock-only publication contracts."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch  # noqa: F401  Torch must precede Pinocchio.
import numpy as np

from ada_grasp_ctrl.contact import ContactObservation
from ada_grasp_ctrl.experiments.right_ros_contract import side_names
from ada_grasp_ctrl.pipeline.mpc_episode import Episode, dispatch, episode_references, runtime_stage, settings
from ada_grasp_ctrl.pipeline.mpc_ui import MPCControls
from ada_grasp_ctrl.ros_execution import start_alignment  # noqa: F401  Keep mock module identity stable.
from ada_grasp_ctrl.ros_execution.shared_packet import stage_reference
from ada_grasp_ctrl.ros_execution.trajectory import verify_samples
from shared_executor_fixtures import limits
from test_timed_trajectory import placement_packet, timed
import test_unified_publisher


class Controls:
    """Minimal Viser handle semantics; actual web tests cover the server."""

    def __init__(self, value=None):
        self.value, self.disabled, self.content = value, False, ""

    def on_update(self, callback):
        self.callback = callback


class Phase2Contracts(unittest.TestCase):
    def test_force_override_freeze_reset_and_bimanual(self):
        gui = SimpleNamespace(
            add_checkbox=lambda _, initial_value: Controls(initial_value),
            add_number=lambda _, initial_value, step: Controls(initial_value),
            add_markdown=lambda _: Controls(),
        )
        controls = MPCControls(SimpleNamespace(gui=gui), {})
        self.assertEqual(controls.force.value, 15)
        self.assertFalse(controls.enabled.value)
        controls.enabled.value, controls.force.value = True, 12.5
        plan = timed(("left", "right"))
        controls.preview(plan)
        self.assertIn("bimanual_nominal", controls.status.content)
        frozen = controls.freeze(plan)
        controls.force.value = 9
        self.assertEqual(frozen["target_normal_force"], 12.5)
        self.assertTrue(controls.force.disabled)
        controls.reset()
        self.assertFalse(controls.force.disabled)
        self.assertEqual(
            settings({"mpc": {"overrides": ["hand.controller.final_sum_force=11", "task.control.final_sum_force=7"]}})[
                "target_normal_force"
            ],
            7,
        )
        self.assertEqual(
            settings({"mpc": {"target_normal_force": 8}}, {"target_normal_force": 6})["target_normal_force"], 6
        )
        with self.assertRaises(ValueError):
            settings({}, {"target_normal_force": -1})

    def test_offsets_extend_only_approach_and_disabled_bimanual_stay_nominal(self):
        plan = timed(("right",))
        requested = settings({}, {"enabled": True})
        a, squeeze = episode_references(plan, "right", "grasp")
        self.assertEqual(dispatch(plan, requested)["start_stage"], "grasp")
        plan["planning_reports"] = [{"selected_offset_mm": 20}]
        self.assertEqual(dispatch(plan, requested)["start_stage"], "pregrasp")
        extended, s = episode_references(plan, "right", "pregrasp")
        np.testing.assert_array_equal(squeeze, s)
        np.testing.assert_array_equal(extended[-len(a) :], a)
        self.assertGreater(len(extended), len(a))
        self.assertFalse(dispatch(plan, settings({}))["active"])
        self.assertFalse(dispatch(timed(), requested)["active"])

    def test_changed_final_state_preserves_waypoints_hold_and_release(self):
        for side in ("left", "right"):
            packet = placement_packet((side,))
            original = deepcopy(packet)
            stages = packet["schedule"]["stages"]
            end = next(i for i, s in enumerate(stages) if s["phase"] == "squeeze")
            previous = np.array(stages[end]["arms"][side]["positions_rad"])
            previous[:6] += 0.01
            previous[6:] += 0.02
            held = previous[6:].copy()
            runtime = []
            for stage in stages[end + 1 :]:
                adapted = runtime_stage(stage, side, previous, held, packet=packet, limits=limits())
                self.assertEqual(stage_reference(adapted, side, [], 0, adapted["duration_s"]), previous.tolist())
                for a, b in zip(adapted["waypoints_rad"], stage["waypoints_rad"]):
                    self.assertEqual(a[side][:6], b[side][:6])
                    if stage["phase"] in ("lift", "transport", "place", "settle"):
                        np.testing.assert_array_equal(a[side][6:], held)
                if stage["phase"] == "settle":
                    self.assertEqual(adapted["duration_s"], stage["duration_s"])
                runtime.append(adapted)
                previous = np.asarray(adapted["arms"][side]["positions_rad"])
            verify_samples(
                {**packet["schedule"], "stages": runtime},
                {side: runtime[0]["arms"][side]["start_positions_rad"]},
                limits(),
            )
            np.testing.assert_array_equal(previous[6:], stages[-1]["arms"][side]["positions_rad"][6:])
            self.assertEqual(packet, original)

    def test_online_rrt_mpc_combination_is_explicitly_deferred(self):
        from ada_grasp_ctrl.pipeline.mpc_episode import validate_execution

        plan = timed(("right",))
        plan["placement_planner"] = "rrt_connect"
        with self.assertRaisesRegex(ValueError, "not supported in Phase 2"):
            validate_execution(plan, settings({}, {"enabled": True}))
        self.assertFalse(validate_execution(plan, settings({}))["active"])
        plan = {**timed(), "placement_planner": "rrt_connect"}
        self.assertFalse(validate_execution(plan, settings({}, {"enabled": True}))["active"])

    def test_simulation_stationary_hold_keeps_duration(self):
        stage = dict(
            phase="settle",
            duration_s=0.5,
            stage_start_time=0,
            stage_end_time=0.5,
            settled_time=0.5,
            arms={"left": dict(start_positions_rad=[0.0] * 28, positions_rad=[0.0] * 28)},
        )
        held = np.full(22, 0.2)
        previous = np.r_[np.zeros(6), held]
        runtime = runtime_stage(stage, "left", previous, held)
        self.assertEqual(runtime["duration_s"], 0.5)
        np.testing.assert_array_equal(stage_reference(runtime, "left", previous.tolist(), 0.2, 0.5), previous)

    def test_mock_publication_single_owner_cadence_and_continuous_carry(self):
        from ada_grasp_ctrl.ros_execution import mpc_adapter

        class Worker:
            instances = []

            def __init__(self, python, initialization, log, *, module):
                self.__class__.instances.append(self)
                self.plan = initialization["plan"]
                self.module, self.pending, self.request = module, None, None
                self.requests, self.count, self.closed = [], 0, False

            def submit_state(self, request):
                self.requests.append(deepcopy(request))
                self.pending, self.request = request["now"], request

            def poll(self, **kwargs):
                if self.pending is None:
                    return None
                self.pending = None
                r = self.request
                if r.get("operation") == "validate_carry":
                    from ada_grasp_ctrl.pipeline.mpc_handoff import carry_stages

                    stages = carry_stages(
                        self.plan, self.plan["plan_identity"]["active_arms"][0], r["goal"], r["limits"]
                    )
                    return dict(
                        carry_checked=dict(status="success", test_fixture=True),
                        stages=stages,
                        request_id=r["request_id"],
                        operation=r["operation"],
                    )
                self.count += 1
                return dict(
                    request_id=r["request_id"],
                    operation="solve",
                    complete=self.count == 4,
                    command=[q + 0.0001 for q in r["q_cmd"]],
                    diagnostics={},
                    computed_at=r["now"],
                    solve_duration_s=0.001,
                )

            def close(self):
                self.closed = True

        real_driver = mpc_adapter.HardwareMPC

        def driver(packet, config, runtimes, log):
            log.path = Path("/tmp/phase2_mock_unused.json")
            try:
                return real_driver(packet, config, runtimes, log)
            finally:
                del log.path

        for side in ("left", "right"):
            config = dict(
                settings=settings({}, {"enabled": True}),
                python="unused",
                robot_snapshot="unused",
                package_share="unused",
                table_plane="unused",
            )
            # This Phase 2 worker terminates at grasp completion. Full placement
            # uses the persistent scheduled worker exercised in test_dual_mpc_scheduled.
            packet = timed((side,))
            feed = SimpleNamespace(sample=lambda: (None, {}))
            with (
                patch.object(mpc_adapter, "MPCWorker", Worker),
                patch.object(mpc_adapter, "LiveFeed", return_value=feed),
                patch.object(mpc_adapter, "HardwareMPC", driver),
            ):
                records, result = test_unified_publisher.PublicationTests().run_fake(packet, mpc_config=config)
            worker = Worker.instances[-1]
            self.assertEqual(worker.module, "ada_grasp_ctrl.dual_mpc.worker")
            self.assertTrue(worker.closed)
            self.assertTrue(result["task_completed"])
            self.assertTrue(result["mpc"]["carry_validation"]["test_fixture"])
            times = [r["now"] for r in worker.requests if "operation" not in r]
            np.testing.assert_allclose(np.diff(times), 0.1, atol=0.011)
            frames = [v for k, v in records if k == "paired_published"]
            self.assertTrue(all(f["command_dt_s"] <= 0.010001 for f in frames))
            for r in worker.requests:
                self.assertEqual(
                    r["feedback"][side]["joint_names"] if "operation" in r else r["feedback"]["joint_names"],
                    list(sum(side_names(side), ())),
                )
            self.assertFalse(any(f["phase"] == "squeeze" for f in frames))
            self.assertEqual(result["mpc"]["start_stage"], "grasp")

    def test_retreat_separation_uses_one_path_origin_and_rejects_recontact(self):
        from ada_grasp_ctrl.pipeline.mpc_handoff import check_retreat
        from ada_grasp_ctrl.motion_planning.placement_collision import Observation
        from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure

        start = np.zeros(56)
        points = [np.r_[x, np.zeros(27)].tolist() for x in (0.01, 0.1)]
        stage = dict(arms={"left": dict(positions_rad=points[-1])}, waypoints_rad=[{"left": q} for q in points])
        # Contact continues past the first waypoint, but separates monotonically
        # inside the incumbent 0.2 rad connector radius over the complete path.
        scene = SimpleNamespace(mode="retreat", query=lambda q: Observation({}, {(1, 2): q[0] - 0.02}, []))
        end = check_retreat(scene, stage, start, "left", dict(resolution=0.005, timeout_s=3))
        self.assertAlmostEqual(end[0], 0.1)
        scene.query = lambda q: Observation({}, {(1, 2): -0.01 if q[0] > 0.08 else q[0] - 0.02}, [])
        with self.assertRaises(CandidatePlanningFailure):
            check_retreat(scene, stage, start, "left", dict(resolution=0.005, timeout_s=3))

    def test_solver_errors_and_deadlines_leave_stream_faulted(self):
        from shared_executor_fixtures import feedback
        from ada_grasp_ctrl.ros_execution.shared_stream import SharedStageStream
        from ada_grasp_ctrl.ros_execution.mpc_adapter import HardwareMPC

        for failure in (ValueError("invalid tactile"), TimeoutError("MPC IPC/solve deadline missed")):
            driver = HardwareMPC.__new__(HardwareMPC)
            driver.packet = packet = timed(("left",))
            driver.info = dispatch(packet, settings({}, {"enabled": True}))
            driver.side, driver.running, driver.complete, driver.checking = "left", False, False, False
            driver.worker = SimpleNamespace(poll=lambda **kw: (_ for _ in ()).throw(failure))
            stream = SharedStageStream(packet, limits(), mpc=driver)
            measured = {s: [0.0] * 28 for s in ("left", "right")}
            stream.start(feedback(0, measured), 0)
            with self.assertRaisesRegex((ValueError, TimeoutError), str(failure)):
                for tick in range(1, 10000):
                    frame = stream.tick(tick * 0.01, feedback(tick * 0.01, measured))
                    if frame:
                        measured["left"] = frame["commands"]["left"]
            self.assertIsNotNone(stream.fault)
            self.assertEqual(driver.info["status"], "failed")
            with self.assertRaises(ValueError):
                stream.tick(tick * 0.01, feedback(tick * 0.01, measured))


class RealEpisodeContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ada_grasp_ctrl.paths import project_root
        from ada_grasp_ctrl.robot_environment import DualArmModel

        snapshot = project_root() / "output/dual_arm/phase1_20261111/commit_snapshot"
        if not snapshot.is_dir():
            raise unittest.SkipTest("Local dual-arm snapshot unavailable")
        cls.robot = DualArmModel.load(snapshot)
        cls.scene = SimpleNamespace(robot=cls.robot, sim=SimpleNamespace(model=cls.robot.mj_model))

    def test_simulated_crx_gains_reach_mpc_without_changing_shared_model(self) -> None:
        from ada_grasp_ctrl.experiments.sharpa_contact_profile import (
            BENCH_FRICTION,
            BENCH_PROFILE,
            apply_contact_profile,
        )
        from ada_grasp_ctrl.robot_environment import DualArmSimulation
        from ada_grasp_ctrl.robot_environment.model import side_slice

        kp = np.array([500, 500, 500, 1000, 1000, 200] + [7.5] * 22)
        kd = np.array([75, 75, 70, 60, 60, 26.8328] + [0] * 22)
        base = self.robot.mj_model
        spec = self.robot.spec.copy()
        apply_contact_profile(spec, BENCH_PROFILE, np.array(BENCH_FRICTION))
        sim = DualArmSimulation(self.robot, scene_spec=spec)
        scene = SimpleNamespace(robot=self.robot, sim=sim)
        self.assertEqual(sim.model.opt.timestep, 0.004)
        for side in ("left", "right"):
            with self.subTest(side=side):
                ids = sim.actuators[side_slice(side)]
                np.testing.assert_array_equal(sim.model.actuator_gainprm[ids, 0], kp)
                np.testing.assert_array_equal(sim.model.actuator_biasprm[ids, 1], -kp)
                np.testing.assert_array_equal(sim.model.actuator_biasprm[ids, 2], -kd)
                np.testing.assert_array_equal(sim.model.actuator_forcerange[ids], base.actuator_forcerange[ids])
                np.testing.assert_array_equal(base.actuator_gainprm[ids[:6], 0], 100)
                np.testing.assert_array_equal(base.actuator_biasprm[ids[:6], 2], -10)
                episode = Episode(
                    scene, timed((side,)), settings({}, {"enabled": True}), self.robot.home_configuration()
                )
                ctrl = episode.runner.grasp_ctrl
                np.testing.assert_array_equal(ctrl.robot.doa_kp, kp)
                np.testing.assert_array_equal(ctrl.Kp, np.diag(kp))
                np.testing.assert_allclose(ctrl.Kp_inv, np.diag(1 / kp), rtol=1e-12, atol=1e-12)

    def test_six_modes_actual_side_names_and_one_native_episode(self):
        from ada_grasp_ctrl.robot_environment.model import side_slice
        from ada_grasp_ctrl.dual_mpc import Controller

        for side in ("left", "right"):
            for mode in ("two", "three", "full"):
                with self.subTest(side=side, mode=mode):
                    plan = timed((side,))
                    plan["plan_identity"]["mode"] = "right_" + mode  # Left is an actual-side mirrored candidate.
                    q = self.robot.home_configuration()
                    episode = Episode(self.scene, plan, settings({}, {"enabled": True, "target_normal_force": 12}), q)
                    self.assertIsInstance(episode.controller, Controller)
                    self.assertEqual(episode.names, tuple(sum(side_names(side), ())))
                    self.assertEqual(episode.runner.robot.n_doa, 28)
                    self.assertEqual(episode.controller.policy.final_sum_force, 12)
                    self.assertEqual(episode.controller.max_steps(), 2 * len(episode.runner.qpos_path))
                    controller = episode.controller
                    for index in (0, len(episode.runner.path_approach)):
                        episode.index = index
                        output = episode.step(
                            index * 0.1,
                            q[side_slice(side)],
                            q[side_slice(side)],
                            ContactObservation(index * 0.1, (), "empty_real_model_test"),
                        )
                        self.assertEqual(len(output["command"]), 28)
                        self.assertEqual(episode.index, index + 1)
                        self.assertIs(episode.controller, controller)
                    episode.index = episode.controller.max_steps()
                    with self.assertRaisesRegex(ValueError, "native timeout"):
                        episode.step(100, q[side_slice(side)], q[side_slice(side)], ContactObservation(100, (), "test"))
                    # The same six side/mode mappings continue without the native
                    # step budget once the grasp completion has been routed.
                    episode.grasp_complete = episode.full_placement = True
                    for phase in ("transport", "place", "settle"):
                        output = episode.step(
                            101,
                            q[side_slice(side)],
                            q[side_slice(side)],
                            ContactObservation(101, (), "test"),
                            phase=phase,
                            reference=q[side_slice(side)],
                            reference_time=0.1,
                        )
                        self.assertEqual(len(output["command"]), 28)
                        self.assertIs(episode.controller, controller)
                        self.assertFalse(output["complete"])

    def test_real_worker_left_and_right_reject_missing_sensing_without_ros(self):
        import sys
        import tempfile
        import time
        from ada_grasp_ctrl.mpc.ipc import MPCWorker
        from ada_grasp_ctrl.pipeline.dual_runner import configuration
        from shared_executor_fixtures import feedback

        config = configuration("src/ada_grasp_ctrl/config/experiments/dual_grasp_pipeline.yaml")
        package = config["active_hardware"]["mpc_package_share"]
        if not Path(package).is_dir():
            self.skipTest("Installed tactile descriptions unavailable")
        for side in ("left", "right"):
            with tempfile.TemporaryDirectory() as directory:
                worker = MPCWorker(
                    sys.executable,
                    dict(
                        plan=timed((side,)),
                        settings=settings({}, {"enabled": True}),
                        robot_snapshot=str(self.robot.directory),
                        package_share=package,
                        table_plane=config["table_plane"],
                    ),
                    Path(directory) / "worker.log",
                    module="ada_grasp_ctrl.dual_mpc.worker",
                )
                try:
                    now = time.monotonic()
                    worker.submit_state(
                        dict(
                            now=now,
                            feedback=feedback(now, {s: [0.0] * 28 for s in ("left", "right")})[side],
                            q_cmd=[0.0] * 28,
                            tactile={},
                        )
                    )
                    result = None
                    while result is None:
                        result = worker.poll(raw=True)
                        if result is None:
                            time.sleep(0.002)
                    self.assertIsNone(result["command"])
                    self.assertIn("error", result)
                    self.assertNotIn("names differ", result["error"])
                    self.assertFalse(result["solver_degraded"])
                finally:
                    worker.close()

    def test_left_tactile_mapping_preserves_world_force(self):
        from ada_grasp_ctrl.contact.compatibility import TactileContactEstimator
        from test_mpc_tactile_compatibility import equivalent_fixture

        native, snapshot, fb, kin = equivalent_fixture()
        original_fk = kin.get_frame_pose
        kin.get_frame_pose = lambda name: original_fk(name.replace("left_", "right_"))
        snapshot = replace(
            snapshot,
            fingers=tuple(
                (
                    f,
                    replace(
                        r, observation=replace(r.observation, frame_id="left_hand_flange") if r.observation else None
                    ),
                )
                for f, r in snapshot.fingers
            ),
        )
        estimator = TactileContactEstimator(
            kin,
            object_bodies=("object",),
            tactile_joint_names=side_names("left")[1],
            friction_mu=0.8,
            allow_candidate_geometry=True,
            side="left",
        )
        actual = estimator.estimate(snapshot, fb, 10).require_observation()
        self.assertEqual(len(actual.contacts), len(native.contacts))
        for a, b in zip(actual.contacts, native.contacts):
            self.assertEqual(a["hand_side"], "left")
            self.assertTrue(a["body1_name"].startswith("left_"))
            np.testing.assert_allclose(
                a["contact_frame"] @ a["contact_force"][:3], b["contact_frame"] @ b["contact_force"][:3], atol=1e-8
            )
