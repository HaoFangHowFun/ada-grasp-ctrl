"""Production grasp-only entry point and selected endpoint contracts."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ada_grasp_ctrl import paths
from ada_grasp_ctrl.pipeline.dual_runner import main, configuration
from ada_grasp_ctrl.pipeline.mpc_episode import settings
from ada_grasp_ctrl.pipeline.simulation_plan import grasp_schedule, simulation_candidates
from test_grasp_contracts import canonical


class SimulatedGraspTests(unittest.TestCase):
    def setUp(self) -> None:
        roots = patch.dict(paths._RUNTIME_ROOTS, data=paths.project_root())
        roots.start()
        self.addCleanup(roots.stop)

    def test_simulation_defaults_before_selection_and_execution(self) -> None:
        with (
            tempfile.TemporaryDirectory() as root,
            patch("ada_grasp_ctrl.pipeline.simulation_ui.run_simulation", return_value=0) as run,
        ):
            args = ["--environment", "simulation", "--grasp-only", "--output-root", root]
            for extra, speed in [([], 3), (["--closing-speed", "1"], 1)]:
                self.assertEqual(main(args + extra), 0)
                config = run.call_args.args[1]
                self.assertEqual(config["enabled_arms"], ["right"])
                self.assertTrue(config["mpc"]["enabled"])
                self.assertEqual(config["simulation"]["reference_hz"], 50)
                self.assertTrue(config["simulation"]["right_palm_hulls"])
                candidate = canonical(["right"], "right_full")
                row = simulation_candidates([candidate], config)[0]
                adjustment = row["provenance"]["simulation_pose_adjustment"]
                self.assertEqual(adjustment["squeeze_extrapolate_ratio"], 1.0)
                plan = dict(
                    workflow="me231a_grasp", environment="simulation", active_arms=["right"], pose_adjustment=adjustment
                )
                policy = settings(config, plan=plan)
                self.assertEqual(policy["closing_speed"], speed)
                self.assertEqual(policy["physical_friction"], 0.6)
                disabled = settings(config, {"enabled": False}, plan=plan)
                self.assertEqual(disabled["physical_friction"], 0.6)
                self.assertNotIn("closing_speed", disabled)
                self.assertEqual(policy["lift_posture_group"], "E")
                self.assertEqual(policy["target_normal_force"], 5)
                self.assertEqual(policy["squeeze_reference_ratio"], 1.0)

    def test_grasp_only_excludes_placement(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            args = ["--environment", "simulation", "--grasp-only", "--output-root", root]
            self.assertEqual(main(args + ["--placement-aware"]), 2)

    def test_hardware_defaults_and_option_isolation(self) -> None:
        config = configuration("src/ada_grasp_ctrl/config/experiments/dual_grasp_pipeline.yaml")
        self.assertEqual(config["environment"], "hardware")
        self.assertEqual(config["speed_scale"], 1.0)
        self.assertNotIn("closing_speed", config.get("mpc", {}))
        with tempfile.TemporaryDirectory() as root:
            for flag in (["--grasp-only"], ["--closing-speed", "2"]):
                self.assertEqual(main(["--output-root", str(Path(root) / "unused"), "--environment", "mock", *flag]), 2)

    def test_schedule_preserves_selected_endpoints(self) -> None:
        pre, grasp, squeeze = (np.full(56, v) for v in (0.0, 0.1, 0.2))
        chosen = dict(
            selected_side="right",
            stages={
                phase: dict(q56=q.tolist()) for phase, q in zip(("pregrasp", "grasp", "squeeze"), (pre, grasp, squeeze))
            },
        )
        lift = squeeze + 0.1
        with patch(
            "ada_grasp_ctrl.pipeline.simulation_placement.vertical_path",
            return_value=dict(lift=[squeeze, lift], hold=[lift, lift]),
        ) as path:
            stages = grasp_schedule(None, chosen)["stages"]
        self.assertTrue(path.call_args.kwargs["lift_only"])
        np.testing.assert_array_equal(path.call_args.args[2], squeeze)
        self.assertEqual([s["phase"] for s in stages], ["pregrasp", "grasp", "squeeze", "lift", "hold"])
        for stage, end in zip(stages, [pre, grasp, squeeze, lift, lift]):
            np.testing.assert_array_equal(stage["arms"]["right"]["positions_rad"], end[28:])
        self.assertEqual([stages[i]["duration_s"] for i in (0, 3, 4)], [0.4, 5, 2])
