"""ME231A single-step mechanics, observation memory and simulation dispatch."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco
import numpy as np
from scipy.optimize._numdiff import approx_derivative
from scipy.spatial.transform import Rotation

from ada_grasp_ctrl.dual_mpc.load_adaptive import force_constraints, grasp_map, quadratic
from ada_grasp_ctrl.pipeline.load_feedback import Track, match, material_velocity, Feedback, table_force
from ada_grasp_ctrl.pipeline.mpc_episode import settings, validate_execution
from ada_grasp_ctrl.pipeline.mpc_ui import MPCControls
from ada_grasp_ctrl.pipeline.release_aware import runtime_stages
from ada_grasp_ctrl.pipeline.simulation_executor import SimulationExecutor


class Models(unittest.TestCase):
    def test_derivatives_rigid_motion_and_independent_cones(self):
        rng = np.random.default_rng(4)
        B = rng.normal(size=(6, 28))
        f = np.array([3.0, 1.0, 0.0, 3.0, 0.5, 0.25])
        b = np.r_[rng.normal(size=6) * 0.01, np.zeros(22)]
        cons = force_constraints(B, f, b, np.array([3.1, 1]), 5.0, 0.5)
        np.testing.assert_allclose(cons["fun"](b), [-0.1, 2, 0.5, 1.5 - np.hypot(0.5, 0.25), 1])
        u = rng.normal(size=28) * 0.02
        np.testing.assert_allclose(approx_derivative(cons["fun"], u), cons["jac"](u), atol=1e-7)
        tangent = B.reshape(-1, 3, 28)[:, 1:, 6:].reshape(-1, 22)
        R = np.eye(28)
        R[6:, 6:] += 0.01 * tangent.T @ tangent
        fun, grad = quadratic(np.eye(28), u, rng.normal(size=(6, 6)), np.arange(6.0), B, f, b, b, R)
        np.testing.assert_allclose(approx_derivative(fun, u).ravel(), grad(u), atol=1e-7)

    def test_com_world_moment(self):
        R = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        G = grasp_map([dict(contact_frame=np.eye(3), contact_pos=np.array([0.5, 0, 0.1]))], np.array([0.5, 0, 0]), R)
        np.testing.assert_allclose(G @ [2.0, 0, 0], [0.0, 2.0, 0.0, -0.2, 0, 0], atol=1e-10)

    def test_velocity_at_material_point_and_support_sign(self):
        model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
        <geom type="plane" size="1 1 .1"/>
        <body pos="0 0 .049"><freejoint/><geom type="sphere" size=".05" pos=".02 0 0"/></body>
        </worldbody></mujoco>""")
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        sim = SimpleNamespace(model=model, data=data, body_labels={0: "table", 1: "object"})
        self.assertGreater(table_force(sim), 0)
        sim.body_labels[0] = "right"
        self.assertEqual(table_force(sim), 0)
        data.qvel[:] = [0.1, 0.2, 0.3, 1.0, 2.0, 3.0]
        mujoco.mj_forward(model, data)
        point = np.array([0.02, 0.05, 0.1])
        jac = np.empty((3, model.nv))
        mujoco.mj_jac(model, data, jac, None, point, 1)
        np.testing.assert_allclose(material_velocity(model, data, 1, point), jac @ data.qvel)

    def test_actuator_endpoint_includes_wrist_correction(self):
        executor = SimulationExecutor.__new__(SimulationExecutor)
        executor.sim = SimpleNamespace(data=SimpleNamespace(time=0.096), set_target=Mock())
        executor.trial = True
        executor.mpc_started = 0.0
        executor.dt = 0.004
        executor.mpc_anchor = np.zeros(28)
        executor.mpc_target = np.linspace(0.003, 0.045, 28)
        executor.mpc = SimpleNamespace(side="right")
        executor.apply_mpc_command(np.zeros(56), nominal_tick=True)
        np.testing.assert_array_equal(executor.sim.set_target.call_args.args[0], executor.mpc_target)


class LocalFeedback(unittest.TestCase):
    def test_latched_event_timer_separate_events_and_reset(self):
        t = Track(1, (1, 2), np.zeros(3), shear=2.0)
        for j in range(7):
            self.assertIsNone(t.update(0.006, 0.3, 0.004, 0.004 * (j + 1)))
        event = t.update(0.006, 0.3, 0.004, 0.032)
        self.assertIsNotNone(event)
        self.assertIsNone(t.update(0.007, 0.3, 0.004, 0.036))
        t.update(0.0, 0.4, 0.004, 0.040)
        self.assertEqual(t.reference(0.1, True), 2.0)
        self.assertEqual(event["action_s"], 0.1)
        self.assertAlmostEqual(t.gamma, 1.4)
        self.assertEqual(t.reference(0.599), 2.0)
        self.assertEqual(t.reference(0.601), 0.4)
        for i in range(5):
            t.update(0.0, 0.2, 0.004, 1 + i)
            t.update(0.01, 0.3, 0.032, 1.032 + i)
            t.reference(1.1 + i, True)
        self.assertEqual(t.gamma, 2.0)
        fresh = Track(2, t.pair, t.point)
        self.assertEqual(fresh.gamma, 1.2)
        self.assertFalse(fresh.pending)

    def test_matching_and_loss(self):
        a = Track(1, (1, 2), np.zeros(3))
        b = Track(2, (1, 2), np.array([0.002, 0, 0]))
        samples = [(b.pair, b.point), (a.pair, a.point), ((2, 3), a.point), (a.pair, a.point + 0.001)]
        self.assertEqual(match([a, b], samples), {0: b, 1: a})
        self.assertEqual(match([], samples), {})
        self.assertEqual(match([a], [(a.pair, b.point + 0.01)]), {})

    def test_release_requires_completed_ramp_persistent_support_and_low_grip(self):
        trial = Feedback.__new__(Feedback)
        trial.options = dict(align_s=0.5, ramp_s=1.0, release_n=1.0, timeout_s=2.0)
        trial.meta = {}
        trial.grip = 0.9
        trial.support = False
        self.assertFalse(trial.release_done(2))
        trial.support = True
        self.assertFalse(trial.release_done(1.4))
        self.assertTrue(trial.release_done(1.5))
        trial.grip = 1.1
        with self.assertRaisesRegex(TimeoutError, "unloading_timeout"):
            trial.release_done(3.5)

    def test_open_from_last_applied_command_after_adaptive_release(self):
        mpc = SimpleNamespace(side="right", completed=False, info={}, finish_placement=Mock())
        trial = SimpleNamespace(
            method="load_adaptive",
            side="right",
            block=slice(28, 56),
            meta={},
            grip=0.8,
            angle=lambda: 2.0,
            options=dict(align_s=0.5, ramp_s=1.0),
        )
        sim = SimpleNamespace(targets=np.zeros(56), configuration=lambda: np.zeros(56), data=SimpleNamespace(time=2.0))
        executor = SimpleNamespace(
            plan=dict(schedule=dict(stages=[]), release_grasp_fingers=np.ones(22), pipeline_mode="simplified"),
            cancel=SimpleNamespace(is_set=lambda: False),
            trial=trial,
            sim=sim,
            mpc=mpc,
            mpc_info={},
            mpc_running=True,
        )
        stages = runtime_stages(executor)
        self.assertEqual(next(stages)["phase"], "release_1")
        mpc.finish_placement.assert_not_called()
        sim.targets[trial.block] = np.linspace(0.001, 0.02, 28)
        with patch(
            "ada_grasp_ctrl.pipeline.release_aware.simulation_release", return_value=[dict(phase="release_2")]
        ) as opening:
            self.assertEqual(list(stages), [dict(phase="release_2")])
            opening.assert_called_once_with(executor, opening_only=True)
        self.assertFalse(executor.mpc_running)
        np.testing.assert_array_equal(mpc.finish_placement.call_args.args[1], sim.targets[trial.block])
        np.testing.assert_array_equal(executor.mpc_held, sim.targets[-22:])
        self.assertEqual(trial.meta["pre_open"]["grip"], 0.8)

    def test_preview_freeze_and_dispatch(self):
        gui = Mock()
        gui.add_checkbox.return_value.value = True
        gui.add_number.return_value.value = 5.0
        config = dict(simplified=True, mpc=dict(enabled=True))
        panel = MPCControls(SimpleNamespace(gui=gui), config)
        plan = dict(
            active_arms=["right"], environment="simulation", workflow="grasp_to_place", pipeline_mode="simplified"
        )
        panel.preview(plan)
        self.assertIn("load_adaptive", panel.status.content)
        frozen = panel.freeze(plan)
        self.assertEqual(frozen["target_normal_force"], 5.0)
        self.assertEqual(validate_execution(plan, frozen)["controller"], "load_adaptive")
        self.assertEqual(settings(config, dict(mode="coorgrasp"))["target_normal_force"], 15.0)
        for invalid in (
            dict(active_arms=["left", "right"]),
            dict(environment="hardware"),
            dict(placement_planner="rrt_connect"),
        ):
            with self.assertRaises(ValueError):
                validate_execution({**plan, **invalid}, frozen)
