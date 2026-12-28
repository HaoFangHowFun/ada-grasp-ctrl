"""Time scaling and force progression for simulated grasp through Hold."""

from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np

from ada_grasp_ctrl.dual_mpc import Controller
from ada_grasp_ctrl.pipeline.closing import ClosingClock, WAIT_SECONDS, ticks
from ada_grasp_ctrl.pipeline.mpc_episode import episode_references, settings
from ada_grasp_ctrl.pipeline.native_adaptive import State
from ada_grasp_ctrl.ros_execution.shared_packet import stage_reference


def phase(name: str, duration: float) -> dict:
    """Make an asymmetric two-segment path with a change of direction."""
    return dict(
        phase=name,
        duration_s=duration,
        stage_start_time=0.4,
        arms={"right": dict(start_positions_rad=[0.0], positions_rad=[1.0])},
        segment_durations_s=[duration / 4, 3 * duration / 4],
        waypoints_rad=[dict(right=[-1.0]), dict(right=[1.0])],
    )


class AdaptiveClosingTests(unittest.TestCase):
    def test_path_and_fractional_final_update(self) -> None:
        stages = [phase("grasp", 2.2), phase("squeeze", 2.2)]
        original = deepcopy(stages)
        for speed, n in [(1, 22), (2, 11), (3, 8)]:
            clock = ClosingClock.from_stages(stages, speed)
            paths = episode_references(dict(schedule=dict(stages=stages)), "right", "grasp", clock=clock)
            for stage, path in zip(stages, paths):
                self.assertEqual(len(path), n)
                self.assertEqual(path[-1, 0], 1)
                for i in range(n):
                    expected = stage_reference(stage, "right", [0.0], min(2.2, (i + 1) * speed / 10), 2.2)
                    np.testing.assert_allclose(path[i], expected, atol=1e-14)
            expected = [5 / 22 * speed] * (n - 1) + [5 / 22 * (22 - (n - 1) * speed)]
            np.testing.assert_allclose([clock.increment(i, 5) for i in range(n * 2)], expected * 2)
            self.assertAlmostEqual(clock.increment(n * 2, 5), 5 * speed / 22)
            c = Controller("ours", wait_steps=ticks(WAIT_SECONDS))
            c.runner = SimpleNamespace(qpos_path=np.concatenate(paths))
            self.assertEqual(c.max_steps(), 2 * n + 44)
            state = State(clock=clock)
            self.assertAlmostEqual(state.ramp(n - 1, 2 * n, n, 0.1, 1.0, True)["desired"], 1 + expected[-1])
            self.assertAlmostEqual(state.ramp(n, 2 * n, n, 0.1, 0.0, True)["desired"], 1 + expected[-1] + expected[0])
            self.assertAlmostEqual(state.ramp(2 * n, 2 * n, n, 0.2, 3.0, True)["desired"], 3 - expected[0])
            self.assertEqual(state.ramp(2 * n + 1, 2 * n, n, 0.2, 0.0, False)["stage"], 2)
        self.assertEqual(stages, original)

    def test_independent_durations_noninteger_speed(self) -> None:
        stages = [phase("grasp", 1.35), phase("squeeze", 0.72)]
        clock = ClosingClock.from_stages(stages, 2.5)
        self.assertEqual((clock.grasp.updates, clock.squeeze.updates), (6, 3))
        for indices in (range(6), range(6, 9)):
            self.assertAlmostEqual(sum(clock.increment(i, 7) for i in indices), 7)
        self.assertAlmostEqual(clock.increment(9, 7), 7 * 0.25 / 0.72)
        for name in ("pregrasp", "lift", "hold"):
            stage = phase(name, 1)
            self.assertIs(stage, clock.retime(stage))

    def test_only_native_simulation_scales(self) -> None:
        plan = dict(workflow="me231a_grasp", active_arms=["right"], environment="simulation")
        config = dict(environment="simulation", simplified=True, mpc=dict(enabled=True, closing_speed=1.0))
        self.assertEqual(settings(config, plan=plan)["closing_speed"], 1)
        for bad in (0, -1, True, "3", np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "closing_speed"):
                settings(config, dict(closing_speed=bad), plan=plan)
        for override in (dict(enabled=False), dict(mode="coorgrasp"), dict(adaptive_profile="legacy")):
            self.assertNotIn("closing_speed", settings(config, override, plan=plan))
        for env in ("hardware", "mock"):
            self.assertNotIn("closing_speed", settings(dict(config, environment=env), plan=plan))
        self.assertNotIn("closing_speed", settings(config, plan=dict(plan, workflow="grasp_to_place")))
