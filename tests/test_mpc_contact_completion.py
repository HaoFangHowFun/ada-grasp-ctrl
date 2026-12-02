"""Simulation placement contact completion and bounded native-to-carry transition."""

from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from ada_grasp_ctrl.contact import ContactObservation
from ada_grasp_ctrl.contact.force_display import FINGERS
from ada_grasp_ctrl.contact.mujoco_adapter import MuJoCoContactAdapter
from ada_grasp_ctrl.dual_mpc import Controller
from ada_grasp_ctrl.pipeline.mpc_episode import Episode, object_contact_fingers, required_contact_fingers
from test_dual_mpc_core_isolation import observation, runner


def episode(side="left", family="full", full=True):
    e = Episode.__new__(Episode)
    e.runner = runner()
    e.controller = Controller("ours")
    e.controller.reset(e.runner)
    e.side, e.info = side, dict(mode=f"{side}_{family}")
    e.completion_mode = f"{side}_{family}"
    e.pose_adjustment = dict(squeeze_extrapolate_ratio=1.0)
    e.index = len(e.runner.qpos_path)
    e.completed = e.grasp_complete = False
    e.full_placement = full
    e.previous_command = None
    e.controller.step = Mock(return_value=SimpleNamespace(target_qpos_a=np.full(7, 0.1), diagnostics={}))
    return e


def sample(fingers=FINGERS, force=16.0, side="left"):
    rows = []
    for finger in fingers:
        row = deepcopy(observation(1).contacts[0])
        row.update(body1_name=f"{side}_{finger}_PP", hand_side=side)
        row["contact_force"][0] = row["normal_force"] = force / len(fingers)
        rows.append(row)
    return ContactObservation(0.0, tuple(rows), observation(1).source)


def tick(e, obs=None, **kwargs):
    return e.step(0.0, np.zeros(7), np.full(7, 0.03), sample() if obs is None else obs, **kwargs)


class CompletionTests(unittest.TestCase):
    def test_verified_modes_and_physical_mirrored_side(self):
        for side in ("left", "right"):
            for family, count in (("two", 2), ("three", 3), ("full", 5)):
                self.assertEqual(
                    required_contact_fingers(f"{side}_{family}", side),
                    {f"{side}_{f}" for f in FINGERS[:count]},
                )
                e = episode(side, family)
                result = tick(e, sample(FINGERS[:count], side=side))
                self.assertEqual(result["diagnostics"]["termination"], "native_complete")
        for mode, side in (("right_full", "left"), ("both_full", "left"), ("unknown", "right"), (None, "left")):
            with self.assertRaisesRegex(ValueError, "Unsupported or ambiguous"):
                required_contact_fingers(mode, side)

    def test_thumb_ring_only_continues_with_clamped_squeeze(self):
        e = episode()
        result = tick(e, sample(("thumb", "ring")))
        self.assertFalse(result["grasp_complete"])
        self.assertEqual(result["diagnostics"]["missing_fingers"], ["left_index", "left_middle", "left_pinky"])
        state = e.controller.step.call_args.args[0]
        np.testing.assert_array_equal(state.target_qpos_f, e.runner.qpos_path[-1])
        self.assertEqual(e.controller.max_steps(), 2 * len(e.runner.qpos_path))

    def test_reference_and_strict_force_are_required(self):
        for reference, force in ((False, 16.0), (True, 15.0), (True, 14.9)):
            e = episode()
            if not reference:
                e.index -= 1
            result = tick(e, sample(force=force))
            self.assertFalse(result["grasp_complete"])
            self.assertTrue(result["diagnostics"]["fingers_complete"])
            e.controller.step.assert_called_once()

    def test_extra_contacts_allowed_duplicates_cannot_replace_digits(self):
        e = episode(family="two")
        result = tick(e, sample(("thumb", "index", "ring", "palm")))
        self.assertEqual(result["diagnostics"]["termination"], "native_complete")
        e = episode()
        result = tick(e, sample(("thumb", "thumb", "ring", "palm")))
        self.assertEqual(result["diagnostics"]["contacting_fingers"], ["left_ring", "left_thumb"])
        self.assertFalse(result["grasp_complete"])

    def test_contacts_are_simultaneous_not_accumulated(self):
        e = episode()
        tick(e, sample(("thumb", "ring")))
        result = tick(e, sample(("index", "middle", "pinky")))
        self.assertFalse(result["grasp_complete"])
        self.assertEqual(result["diagnostics"]["missing_fingers"], ["left_ring", "left_thumb"])

    def test_exact_budget_and_normal_completion_priority_without_extra_action(self):
        for obs, reason in (
            (sample(("thumb", "ring")), "native_timeout_lift"),
            (sample(force=15.0), "native_timeout_lift"),
            (sample(()), "native_timeout_lift"),
            (sample(), "native_complete"),
        ):
            e = episode()
            maximum = e.controller.max_steps()
            e.index = maximum - 1
            # Force one last native action, then evaluate the final observation.
            tick(e, sample(()))
            self.assertEqual(e.index, maximum)
            e.controller.step.reset_mock()
            result = tick(e, obs)
            self.assertEqual(result["diagnostics"]["termination"], reason)
            self.assertEqual(e.info["native_termination"], reason)
            self.assertTrue(result["grasp_complete"])
            self.assertFalse(result["complete"])
            self.assertIsNone(result["command"])
            self.assertEqual(e.info["status"], "grasp_complete")  # Phase boundary, not physical success.
            np.testing.assert_array_equal(e.previous_command, np.full(7, 0.03))
            e.controller.step.assert_not_called()
            again = tick(e, obs)
            self.assertNotIn("termination", again["diagnostics"])
            e.controller.step.assert_not_called()
            tick(e, obs, phase="lift", reference=np.zeros(7))
            self.assertEqual(e.controller.step.call_args.kwargs["stage"], 2)
            self.assertTrue(e.controller.step.call_args.kwargs["extended_stage2"])
            self.assertEqual(e.index, maximum + 1)  # First carry action, no extra native action.

    def test_hardware_and_grasp_only_retain_native_completion_and_timeout(self):
        for hardware, full in ((True, True), (True, False), (False, False)):
            e = episode(full=full)
            result = tick(e, sample(("thumb", "ring")), hardware=hardware)
            self.assertEqual(result["diagnostics"]["termination"], "native_complete")
            self.assertEqual(result["complete"], not full)
            e = episode(full=full)
            e.index = e.controller.max_steps()
            with self.assertRaisesRegex(ValueError, "native timeout"):
                tick(e, sample(()), hardware=hardware)
            e.controller.step.assert_not_called()

    def test_errors_are_not_timeout_and_invalid_observation_still_rejects(self):
        e = episode()
        e.controller.step.side_effect = RuntimeError("solver failure")
        with self.assertRaisesRegex(RuntimeError, "solver failure"):
            tick(e, sample(()))
        self.assertFalse(e.grasp_complete)
        e.index = e.controller.max_steps()
        with self.assertRaisesRegex(ValueError, "Invalid contact observation"):
            tick(e, ContactObservation(0, (), "mujoco", False, ("bad measurement",)))
        with self.assertRaisesRegex(ValueError, "side differs"):
            tick(e, sample(side="right"))
        self.assertFalse(e.grasp_complete)


class HandoffTests(unittest.TestCase):
    def test_completion_reasons_share_measured_commanded_handoff_and_checks(self):
        from test_simulation_mpc_bounds import executor
        from ada_grasp_ctrl.pipeline.mpc_episode import runtime_stage
        from ada_grasp_ctrl.pipeline.mpc_handoff import simulation_grasp_state, simulation_stage

        handoffs = []
        for obs, reason in ((sample(), "native_complete"), (sample(()), "native_timeout_lift")):
            run = executor("left")
            run.mpc = episode()
            run.mpc.runner.robot.arm.n_dof = 6
            run.mpc.runner.robot_adaptor.doa2dof_matrix = np.eye(28)
            run.mpc.index = run.mpc.controller.max_steps()
            run.mpc_contacts.observe = lambda: obs
            run.sim.data.qpos[:28] = 0.01
            run.sim.set_target(np.full(28, 0.1), side="left")
            run.mpc_target = np.full(28, 0.1)
            with patch("ada_grasp_ctrl.pipeline.simulation_executor.reference", return_value=np.zeros(56)):
                run.mpc_solve()
            self.assertEqual(run.mpc_info["native_termination"], reason)
            self.assertFalse(run.mpc.completed)
            run.mpc.controller.step.assert_not_called()
            previous, run.mpc_held_geometry = simulation_grasp_state(run)
            original = dict(
                phase="lift",
                duration_s=1.0,
                stage_start_time=0.0,
                stage_end_time=1.0,
                settled_time=1.0,
                arms={"left": dict(start_positions_rad=[0.0] * 28, positions_rad=[0.0] * 28)},
            )
            stage = runtime_stage(original, "left", previous, run.mpc_held)
            handoffs.append((run.result["mpc_grasp_handoff"], stage))
            run.plan = dict(schedule=dict(stages=[]))
            run.mpc_static = object()
            run.cancel = SimpleNamespace(is_set=lambda: False)
            with patch("ada_grasp_ctrl.pipeline.placement_execution.check_reference") as check:
                simulation_stage(run, stage)
                self.assertEqual(check.call_count, 2)  # Commanded and measured geometry.
                check.side_effect = ValueError("retained planning collision")
                with self.assertRaisesRegex(ValueError, "retained planning collision"):
                    simulation_stage(run, stage)
            np.testing.assert_array_equal(run.sim.targets[:28], 0.1)
            self.assertNotEqual(run.mpc_info["status"], "completed")
        self.assertEqual(handoffs[0], handoffs[1])

    def test_effective_mode_overrides_source_mode_in_actual_episode(self):
        import torch  # noqa: F401  Torch must precede Pinocchio.
        from ada_grasp_ctrl.paths import project_root
        from ada_grasp_ctrl.robot_environment import DualArmModel
        from ada_grasp_ctrl.pipeline.mpc_episode import settings
        from test_timed_trajectory import placement_packet

        snapshot = project_root() / "output/dual_arm/phase1_20261111/commit_snapshot"
        if not snapshot.is_dir():
            self.skipTest("Local dual-arm snapshot unavailable")
        robot = DualArmModel.load(snapshot)
        scene = SimpleNamespace(robot=robot, sim=SimpleNamespace(model=robot.mj_model))
        plan = placement_packet(("left",))
        plan["plan_identity"]["mode"] = "right_full"
        plan["execution_mode"] = "left_full"
        e = Episode(scene, plan, settings({}, {"enabled": True}), robot.home_configuration())
        e.index = e.controller.max_steps()
        result = e.step(0, np.zeros(28), np.zeros(28), sample())
        self.assertEqual(result["diagnostics"]["resolved_mode"], "left_full")
        self.assertEqual(result["diagnostics"]["termination"], "native_complete")


class AdapterClassificationTests(unittest.TestCase):
    def test_whole_hand_adapter_excludes_environment_self_and_wrong_hand(self):
        names = ["world", "left_thumb_PP", "left_index_DP", "left_palm", "right_middle_PP", "object", "table"]
        bodies = [SimpleNamespace(id=i, name=n) for i, n in enumerate(names)]
        model = SimpleNamespace(
            geom_bodyid=np.arange(len(names)),
            body=lambda key: bodies[key] if isinstance(key, int) else bodies[names.index(key)],
        )
        pairs = [(1, 5), (5, 1), (5, 2), (3, 5), (1, 2), (2, 6), (4, 5), (5, 6)]
        data = SimpleNamespace(
            time=2.0,
            xmat=np.tile(np.eye(3).ravel(), (len(names), 1)),
            xpos=np.zeros((len(names), 3)),
            contact=[SimpleNamespace(geom=p, frame=np.eye(3).ravel(), pos=np.zeros(3), dist=0.0) for p in pairs],
        )
        adapter = MuJoCoContactAdapter(
            model, data, hand_bodies=set(names[1:4]), object_bodies={"object"}, hand_side="left"
        )
        # Zero-force valid contacts remain physical adapter evidence; no display cutoff.
        with patch("mujoco.mj_contactForce", side_effect=lambda m, d, i, raw: raw.fill(0)):
            obs = adapter.observe()
        self.assertEqual(len(obs.contacts), 4)
        self.assertEqual(object_contact_fingers(obs.controller_contacts(2.0), "left"), {"left_thumb", "left_index"})
        self.assertEqual(object_contact_fingers(obs.controller_contacts(2.0), "right"), set())


if __name__ == "__main__":
    unittest.main()
