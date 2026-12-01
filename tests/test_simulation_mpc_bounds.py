"""Solver roundoff must not escape into actuator targets or grasp handoff."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch  # noqa: F401  Torch must precede Pinocchio.
import numpy as np

from ada_grasp_ctrl.mpc.reference import linear_reference
from ada_grasp_ctrl.pipeline.mpc_episode import runtime_stage
from ada_grasp_ctrl.pipeline.simulation_executor import SimulationExecutor
from ada_grasp_ctrl.robot_environment.model import DualArmModel, side_slice
from ada_grasp_ctrl.robot_environment.simulation import DualArmSimulation
from ada_grasp_ctrl.ros_execution.shared_packet import stage_reference


def executor(side):
    """Keep real command/model validation with only physics and solver stubbed."""
    robot = object.__new__(DualArmModel)
    robot.limits = np.tile([-2.0, 2.0], (56, 1))
    robot.limits[7] = robot.limits[35] = [-0.3491, 0.3491]
    sim = object.__new__(DualArmSimulation)
    sim.robot = robot
    sim._targets = np.zeros(56)
    sim.qpos = sim.actuators = np.arange(56)
    sim.data = SimpleNamespace(time=0.0, qpos=np.zeros(56), ctrl=np.zeros(56))
    run = object.__new__(SimulationExecutor)
    run.scene = SimpleNamespace(robot=robot)
    run.sim = sim
    run.mpc = SimpleNamespace(side=side, completed=False, info={}, step=Mock())
    run.mpc_contacts = SimpleNamespace(observe=lambda: None)
    run.mpc_stage = dict(phase="grasp")
    run.mpc_stage_began = run.mpc_next = 0.0
    run.mpc_target = run.mpc_anchor = run.mpc_held = None
    run.mpc_records = []
    run.mpc_info = {}
    run.result = {}
    run.plan = {}
    return run


class SimulationMPCBoundsTests(unittest.TestCase):
    def test_recorded_roundoff_survives_interpolation_and_grasp_handoff(self):
        for side in ("left", "right"):
            for sign in (-1, 1):
                with self.subTest(side=side, sign=sign):
                    run = executor(side)
                    raw = np.zeros(28)
                    # Exact observed upper-bound failure, mirrored at the lower bound.
                    raw[7] = sign * 0.3491000000001054
                    reply = dict(complete=False, grasp_complete=False, command=raw.tolist())
                    run.mpc.step.side_effect = [reply, dict(complete=False, grasp_complete=True, command=None)]
                    with patch("ada_grasp_ctrl.pipeline.simulation_executor.reference", return_value=np.zeros(56)):
                        run.mpc_solve()
                        self.assertEqual(run.mpc_target[7], sign * 0.3491)
                        for elapsed in (0.0, 0.02, 0.099, 0.1):
                            run.sim.set_target(
                                linear_reference(run.mpc_anchor, run.mpc_target, elapsed, 0.1), side=side
                            )
                        run.sim.data.time = 0.1
                        run.mpc_solve()
                    self.assertEqual(run.mpc_info["final_reference"][7], sign * 0.3491)
                    self.assertEqual(run.mpc_held[1], sign * 0.3491)
                    self.assertEqual(run.mpc_records[0]["command"][7], raw[7])
                    self.assertEqual(reply["command"][7], raw[7])
                    adjustments = run.result["mpc_target_adjustments"]
                    self.assertEqual(len(adjustments), 1)
                    self.assertEqual(adjustments[0]["joint"], f"{side}_thumb_CMC_AA")
                    self.assertEqual(adjustments[0]["raw_rad"], raw[7])
                    block = side_slice(side)
                    previous = run.sim.targets[block]
                    original = dict(
                        phase="lift",
                        duration_s=1.0,
                        stage_start_time=0.0,
                        stage_end_time=1.0,
                        settled_time=1.0,
                        arms={side: dict(start_positions_rad=[0.0] * 28, positions_rad=[0.0] * 28)},
                    )
                    stage = runtime_stage(original, side, previous, run.mpc_held)
                    for elapsed in (0.0, 0.5, 1.0):
                        target = stage_reference(stage, side, previous.tolist(), elapsed, stage["duration_s"])
                        run.sim.set_target(target, side=side)
                    passive = side_slice("right" if side == "left" else "left")
                    np.testing.assert_array_equal(run.sim.targets[passive], np.zeros(28))
                    np.testing.assert_array_equal(run.sim.configuration(), np.zeros(56))
                    # The shared model still rejects the original out-of-bounds value.
                    invalid = run.sim.targets
                    invalid[block] = raw
                    with self.assertRaisesRegex(ValueError, "source joint limits"):
                        run.scene.robot.configuration(invalid)

    def test_in_bounds_and_exact_bounds_remain_identical(self):
        run = executor("left")
        for boundary in (-0.3491, 0.0, 0.3491):
            raw = np.linspace(-0.1, 0.1, 28)
            raw[7] = boundary
            target = run._bounded_mpc_target(raw)
            np.testing.assert_array_equal(target, raw)
            self.assertFalse(np.shares_memory(raw, target))
        self.assertEqual(run.result, {})

    def test_substantive_and_malformed_targets_cannot_replace_pending_target(self):
        for side in ("left", "right"):
            for value in (-0.34910002, 0.34910002, np.nan, np.inf, -np.inf, None):
                with self.subTest(side=side, value=value):
                    run = executor(side)
                    previous = np.zeros(28)
                    run.mpc_target = previous
                    raw = np.zeros(27 if value is None else 28)
                    if value is not None:
                        raw[7] = value
                    run.mpc.step.return_value = dict(complete=False, command=raw.tolist())
                    with patch("ada_grasp_ctrl.pipeline.simulation_executor.reference", return_value=np.zeros(56)):
                        with self.assertRaises(ValueError):
                            run.mpc_solve()
                    self.assertIs(run.mpc_target, previous)
                    np.testing.assert_array_equal(run.sim.targets, np.zeros(56))
                    self.assertEqual(run.result, {})
