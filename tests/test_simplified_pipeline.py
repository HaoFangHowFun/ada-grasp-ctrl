"""Opt-in contracts, forbidden planner calls and real MuJoCo start/finish semantics."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ada_grasp_ctrl import paths
from ada_grasp_ctrl.pipeline import dual_runner
from ada_grasp_ctrl.pipeline.placement_schedule import PHASES, parameters, planned_stage
from ada_grasp_ctrl.pipeline.simulation_executor import SimulationExecutor
from ada_grasp_ctrl.pipeline.simulation_plan import preview, reference, verify_plan
from ada_grasp_ctrl.robot_environment.model import side_slice
from ada_grasp_ctrl.ros_execution.settings import DEFAULTS
import test_bimanual_placement as paired_tests
import test_dual_mujoco_simulation as physics_tests
import test_simulation_object_approach as approach_tests


def simplified_metadata(plan, original):
    plan.update(
        pipeline_mode="simplified",
        start_stage="pregrasp",
        end_stage="release_2",
        skipped_stages=["hand_preshape", "above_object", "approach", "retreat"],
        post_release_observation_s=2.0,
        selector_initial_q56=original.tolist(),
    )


class SimplifiedContracts(unittest.TestCase):
    def setUp(self):
        root = paths.project_root()
        roots = patch.dict(
            paths._RUNTIME_ROOTS, dict(asset=root / "assets", data=root, output=root / "output"), clear=True
        )
        roots.start()
        self.addCleanup(roots.stop)

    def test_cli_opt_in_and_incompatible_combinations(self):
        args = [
            "--output-root",
            "/tmp/unused-simplified-cli",
            "--environment",
            "simulation",
            "--selector",
            "hierarchical",
            "--grasp-model",
            "native_multimode",
            "--placement-aware",
            "--placement-execute",
        ]
        for simplified in (False, True):
            with patch("ada_grasp_ctrl.pipeline.simulation_ui.run_simulation", return_value=0) as run:
                self.assertEqual(dual_runner.main(args + (["--simplified"] if simplified else [])), 0)
                self.assertEqual(run.call_args.args[1].get("simplified", False), simplified)
        invalid = [args[:], args[:-1], args + ["--placement-planner", "rrt_connect"]]
        invalid[0][invalid[0].index("simulation")] = "hardware"
        for argv in invalid:
            with patch("ada_grasp_ctrl.pipeline.simulation_ui.run_simulation") as run:
                self.assertEqual(dual_runner.main(argv + ["--simplified"]), 2)
                run.assert_not_called()
        config = dual_runner.configuration("src/ada_grasp_ctrl/config/experiments/dual_grasp_pipeline.yaml")
        config["mpc"] = dict(enabled=True)
        with (
            patch.object(dual_runner, "configuration", return_value=config),
            patch("ada_grasp_ctrl.pipeline.simulation_ui.run_simulation", return_value=0) as run,
        ):
            self.assertEqual(dual_runner.main(args + ["--simplified"]), 0)
            self.assertTrue(run.call_args.args[1]["mpc"]["enabled"])
        with patch("ada_grasp_ctrl.pipeline.simulation_ui.run_simulation", return_value=0) as run:
            self.assertEqual(
                dual_runner.main(args + ["--simplified", "--mpc", "--me231a", "--mpc-mode", "coorgrasp"]), 0
            )
            self.assertEqual(run.call_args.args[1]["mpc"]["mode"], "coorgrasp")
            self.assertTrue(run.call_args.args[1]["me231a"])
            self.assertEqual(dual_runner.main(args + ["--environment", "hardware", "--simplified", "--mpc"]), 2)

    def test_planning_skips_approach_preserves_forward_carry_and_strict_contract(self):
        for sides in (["left"], ["right"], ["left", "right"]):
            fixture = paired_tests.CheckedPairedTests() if len(sides) == 2 else approach_tests.SimulationApproachTests()
            self.addCleanup(fixture.doCleanups)
            module = "paired_simulation_placement" if len(sides) == 2 else "simulation_placement"
            with (
                patch(
                    f"ada_grasp_ctrl.pipeline.{module}.default_approach_path", side_effect=AssertionError("approach")
                ),
                patch(f"ada_grasp_ctrl.pipeline.{module}.approach_path", side_effect=AssertionError("approach search")),
                patch("ada_grasp_ctrl.pipeline.nominal_placement.plan_retreat", side_effect=AssertionError("retreat")),
            ):
                plan, _, samples = fixture.prepare(simplified=True, **({} if len(sides) == 2 else dict(side=sides[0])))
            verify_plan(plan)
            self.assertEqual(plan["execution_phases"], list(PHASES[2:9]))
            self.assertEqual(plan["pending_segments"], ["release_1", "release_2"])
            self.assertEqual(plan["initial_q56"], plan["nominal_endpoints"]["pregrasp"])
            self.assertEqual(plan["selector_initial_q56"], [0.0] * 56)
            np.testing.assert_array_equal(preview(plan, 0), plan["initial_q56"])
            self.assertFalse(any(row[0] == "approach" for row in samples))
            for row in samples:
                if row[0] == "pregrasp":
                    np.testing.assert_array_equal(row[1], plan["initial_q56"])
            for field, value in (
                ("initial_q56", [0.0] * 56),
                ("pending_segments", ["release_1", "release_2", "retreat"]),
                ("post_release_observation_s", 1.0),
                ("pipeline_mode", "full"),
            ):
                changed = deepcopy(plan)
                changed[field] = value
                with self.assertRaises(ValueError):
                    verify_plan(changed)


class SimplifiedPhysics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = paths.project_root()
        roots = patch.dict(
            paths._RUNTIME_ROOTS, dict(asset=root / "assets", data=root, output=root / "output"), clear=True
        )
        roots.start()
        cls.addClassCleanup(roots.stop)
        physics_tests.SceneContracts.setUpClass.__func__(cls)

    tearDownClass = classmethod(physics_tests.SceneContracts.tearDownClass.__func__)
    scene = physics_tests.SceneContracts.scene

    def test_robot_only_initialization_preserves_object_scene_and_passive_joints(self):
        for sides in (["left"], ["right"], ["left", "right"]):
            with tempfile.TemporaryDirectory() as directory:
                scene, _, _ = self.scene(Path(directory))
                sim = scene.sim
                original = sim.configuration()
                q = original.copy()
                for side in sides:
                    q[side_slice(side).start] += 0.01
                    q[side_slice(side).start + 6] += 0.01
                sim.data.qvel[sim.qvel] = 0.1
                before = {key: getattr(sim.data, key).copy() for key in ("qpos", "qvel", "ctrl", "xfrc_applied")}
                time = sim.data.time
                with (
                    patch.object(sim, "reset", side_effect=AssertionError("whole scene reset")),
                    patch.object(sim, "step", side_effect=AssertionError("physics before execution")),
                ):
                    sim.initialize_robot(q)
                np.testing.assert_array_equal(sim.configuration(), q)
                np.testing.assert_array_equal(sim.targets, q)
                np.testing.assert_array_equal(sim.data.ctrl[sim.actuators], q)
                np.testing.assert_array_equal(sim.data.qvel[sim.qvel], 0)
                for key, robot_indices in (("qpos", sim.qpos), ("qvel", sim.qvel), ("ctrl", sim.actuators)):
                    other = np.setdiff1d(np.arange(len(before[key])), robot_indices)
                    np.testing.assert_array_equal(getattr(sim.data, key)[other], before[key][other])
                np.testing.assert_array_equal(sim.data.xfrc_applied, before["xfrc_applied"])
                self.assertEqual(sim.data.time, time)
                for side in set(("left", "right")) - set(sides):
                    np.testing.assert_array_equal(sim.configuration()[side_slice(side)], original[side_slice(side)])

    def test_real_executor_releases_observes_two_seconds_and_returns_without_reset(self):
        for sides in (["right"], ["left", "right"]):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                scene, _, _ = self.scene(root)
                original = scene.sim.configuration()
                q = original.copy()
                for side in sides:
                    q[side_slice(side).start] += 0.01
                plan = physics_tests.idle_reference(scene, sides)
                simplified_metadata(plan, original)
                stages, cursor = [], 0.0
                for phase in PHASES[2:9]:
                    stage = planned_stage(
                        sides,
                        phase,
                        [q, q],
                        cursor,
                        continuous_motion=phase in PHASES[4:8],
                        fixed_duration=0.5 if phase == "settle" else None,
                        dwell=0.0 if phase in ("place", "settle") else DEFAULTS["settle_time"],
                    )
                    stages.append(stage)
                    cursor = stage["settled_time"]
                fingers = np.concatenate([np.arange(56)[side_slice(s)][6:] for s in sides])
                plan.update(
                    workflow="grasp_to_place",
                    runtime_tail="measured_release_aware",
                    pending_segments=["release_1", "release_2"],
                    initial_q56=q.tolist(),
                    schedule=dict(
                        stages=stages,
                        active_arms=sides,
                        end_time=cursor,
                        parameters=parameters({}),
                        retreat_policy=None,
                    ),
                    execution_phases=list(PHASES[2:9]),
                    accepted_place_q56=q.tolist(),
                    nominal_endpoints={p: q.tolist() for p in ("pregrasp", *PHASES[2:9])},
                    release_grasp_fingers=q[fingers].tolist(),
                    target=dict(table_plane_world=[0, 0, 1, 0]),
                )
                verify_plan(plan)
                if len(sides) == 2:
                    with self.assertRaisesRegex(ValueError, "Paired simplified MPC"):
                        SimulationExecutor(scene, plan, self.config, root, mpc_settings=dict(enabled=True))
                else:
                    enabled = SimulationExecutor(scene, plan, self.config, root, mpc_settings=dict(enabled=True))
                    self.assertEqual(enabled.mpc_info["controller"], "load_adaptive")
                executor = SimulationExecutor(scene, plan, self.config, root)
                np.testing.assert_array_equal(scene.sim.configuration(), original)
                original_tick = executor.tick
                first = []

                def tick(stage, elapsed, stream, **kwargs):
                    if not first:
                        first.append(scene.sim.configuration())
                        np.testing.assert_array_equal(first[0], reference(plan, stage, elapsed))
                    return original_tick(stage, elapsed, stream, **kwargs)

                with (
                    patch.object(scene.sim, "reset", side_effect=AssertionError("reset")),
                    patch.object(executor, "tick", side_effect=tick),
                    patch(
                        "ada_grasp_ctrl.pipeline.mpc_retreat.simulation_retreat", side_effect=AssertionError("retreat")
                    ),
                ):
                    result = executor.run(realtime=False)  # Default continue_hold must still return.
                self.assertEqual(result["status"], "completed", result.get("error"))
                self.assertTrue(result["pipeline_completed"])
                self.assertEqual([e["phase"] for e in result["phase_events"]][-2:], ["release_1", "release_2"])
                self.assertAlmostEqual(result["post_release_observation"]["actual_duration_s"], 2.0, places=9)
                rows = [json.loads(line) for line in (root / "physics.jsonl").read_text().splitlines()]
                observation = [r for r in rows if r["phase"] == "post_release_observation"]
                self.assertEqual(len(observation), 50)
                for row in observation:
                    self.assertEqual(row["target_q56"], observation[0]["target_q56"])
                self.assertEqual(result["final_object_pose"], rows[-1]["object_pose"])
                self.assertNotIn("return_to_initial", result)
