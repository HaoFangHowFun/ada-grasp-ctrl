"""Native carry mathematics, exact delivery and simulation-only planning policy."""

from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize._numdiff import approx_derivative

from test_dual_mpc_core_isolation import runner, observation
from test_simulation_mpc_bounds import executor
from test_grasp_contracts import canonical
from ada_grasp_ctrl.grasp_selection.multi_arm import forbidden_contacts
from ada_grasp_ctrl.pipeline.simulation_plan import simulation_candidates


def build(extended=False, count=1, target=None):
    run = runner()
    core = run.grasp_ctrl
    contacts = deepcopy(list(observation(count).contacts))
    target = np.linspace(-0.1, 0.2, 7) if target is None else target
    context = core._prepare_control_problem(
        stage=2,
        dt=0.1,
        current_qpos_a=np.zeros(7),
        current_qpos_f=np.zeros(7),
        target_qpos_f=target,
        contacts=contacts,
    )
    problem = core._build_control_problem(
        policy="coordinated",
        context=context,
        stage=2,
        dt=0.1,
        current_qpos_a=np.zeros(7),
        target_qpos_f=target,
        last_delta_qpos_a=np.linspace(-0.002, 0.003, 7),
        desired_sum_force=15.0,
        desired_forces=None,
        contacts=contacts,
        grasp_matrix=None,
        use_arm_motion=True,
        extended_stage2=extended,
    )
    return core, context, problem


class ExtendedStage2Tests(unittest.TestCase):
    def test_only_position_term_removed_and_gradient_at_nonzero_residual(self):
        for count in (0, 1, 2):
            native, context, original = build(count=count)
            _, extended_context, carry = build(True, count=count)
            np.testing.assert_array_equal(context.stiffness_jacobian, extended_context.stiffness_jacobian)
            self.assertEqual(original.bounds, carry.bounds)
            self.assertEqual(original.constraint_names, carry.constraint_names)
            x = original.initial_variables.copy() + np.linspace(-0.01, 0.02, len(original.initial_variables))
            for a, b in zip(original.constraints, carry.constraints):
                self.assertEqual(a["type"], b["type"])
                np.testing.assert_array_equal(a["fun"](x), b["fun"](x))
                np.testing.assert_array_equal(a["jac"](x), b["jac"](x))
            mask = np.ones(6)
            if count:
                mask[context.contact_jacobian[:, 1:].any(axis=0)] = 0
            error = x[1:7] - np.linspace(-0.1, 0.2, 7)[1:]
            weight = native._require_parameters().objective_weights.hand_joint_position
            difference = weight * np.sum(mask * error**2)
            self.assertAlmostEqual(original.objective(x) - carry.objective(x), difference)
            expected = np.zeros(len(x))
            expected[1:7] = 2 * weight * mask * error
            np.testing.assert_allclose(original.jacobian(x) - carry.jacobian(x), expected, atol=1e-10)
            carry.objective(x)
            analytic = carry.jacobian(x)
            numeric = approx_derivative(lambda z: np.array([carry.objective(z)]), x, abs_step=1e-7).ravel()
            np.testing.assert_allclose(analytic, numeric, atol=1e-5, rtol=1e-5)
            _, _, changed = build(True, count=count, target=np.full(7, 1.0))
            self.assertAlmostEqual(carry.objective(x), changed.objective(x))
            np.testing.assert_allclose(carry.jacobian(x), changed.jacobian(x), atol=1e-12)
            self.assertEqual("force_magnitude" in carry.constraint_names, count > 0)

    def test_feasible_infeasible_and_empty_contact_solver_semantics(self):
        for count, desired, accepted in ((2, 15.0, True), (2, 1000.0, False), (0, 15.0, True)):
            core = runner(overrides=("task.control.solver_failure_policy=hold_current",)).grasp_ctrl
            contacts = deepcopy(list(observation(count, force=7.5).contacts))
            result = core.ctrl_opt(
                stage=2,
                dt=0.1,
                curr_q_a=np.zeros(7),
                curr_q_f=np.zeros(7),
                target_q_f=np.ones(7),
                desired_sum_force=desired,
                last_dq_a=np.zeros(7),
                ho_contacts=contacts,
                extended_stage2=True,
            )
            diagnostic = core.r_data["solver_diagnostics"][-1]
            self.assertEqual(diagnostic["accepted"], accepted)
            np.testing.assert_allclose(result["dq_a"][:1], 0, atol=1e-8)
            if accepted and count:
                self.assertAlmostEqual(result["cf"].reshape(-1, 3)[:, 0].sum(), desired, places=6)
            elif not accepted:
                self.assertEqual(diagnostic["decision"], "hold_current")
                np.testing.assert_array_equal(result["q_a"], np.zeros(7))
            else:
                self.assertEqual(result["cf"].size, 0)  # Native no-contact convention omits equality.

    def test_hardware_stays_stage3_and_simulation_carry_is_stage2(self):
        from ada_grasp_ctrl.dual_mpc import Controller
        from ada_grasp_ctrl.pipeline.mpc_episode import Episode

        for hardware in (False, True):
            e = Episode.__new__(Episode)
            e.runner = runner()
            e.controller = Controller("ours")
            e.controller.reset(e.runner)
            e.side, e.info, e.index = "right", {}, 1000
            e.completed, e.grasp_complete, e.full_placement = False, True, True
            e.hand_posture_reference = np.zeros(6) if not hardware else None
            e.previous_command = np.zeros(7)
            for phase in ("lift", "reorient", "transport", "preplace", "place", "settle"):
                result = e.step(
                    0.0,
                    np.zeros(7),
                    np.zeros(7),
                    observation(force=7.5),
                    hardware=hardware,
                    phase=phase,
                    reference=np.zeros(7),
                )
                expected = 4 if phase in ("place", "settle") else 3 if hardware else 2
                self.assertEqual(result["diagnostics"]["stage"], expected)
                self.assertEqual(result["diagnostics"]["desired_sum_force"], 15.0)
                self.assertFalse(result["complete"])


class DeliveryTests(unittest.TestCase):
    def test_five_writes_endpoint_hold_and_fresh_solve_history(self):
        for phase in ("grasp", "lift", "place"):
            run = executor("right")
            run.dt = 0.004
            run.mpc.grasp_complete = phase != "grasp"
            run.mpc.full_placement = True
            run.mpc_stage["phase"] = phase
            writes, solves = [], []
            original = run.sim.set_target

            def write(q, *, side):
                writes.append((round(run.sim.data.time, 6), q.copy()))
                original(q, side=side)

            run.sim.set_target = write

            def solve(now, measured, commanded, *args, **kwargs):
                solves.append((now, commanded.copy()))
                return dict(complete=False, grasp_complete=phase != "grasp", command=(commanded + 0.01).tolist())

            run.mpc.step.side_effect = solve
            nominal = np.zeros(56)
            with patch("ada_grasp_ctrl.pipeline.simulation_executor.reference", return_value=np.zeros(56)):
                for step in range(51):
                    run.sim.data.time = step * run.dt
                    if step % 10 == 0:
                        nominal[28:34] = step / 1000
                    run.mpc_solve()
                    run.apply_mpc_command(nominal, nominal_tick=step % 10 == 0)
            self.assertEqual([t for t, _ in writes[:5]], [0.0, 0.02, 0.04, 0.06, 0.08])
            np.testing.assert_allclose([q[6] for _, q in writes[:5]], [0.002, 0.004, 0.006, 0.008, 0.01])
            np.testing.assert_allclose([t for t, _ in solves], [0.0, 0.1, 0.2])
            self.assertAlmostEqual(solves[1][1][6], 0.01)
            self.assertAlmostEqual(solves[2][1][6], 0.02)
            np.testing.assert_array_equal(run.sim.targets[:28], 0)
            if phase == "lift":
                np.testing.assert_allclose([q[0] for _, q in writes[:5]], [0, 0, 0.01, 0.01, 0.02])
            else:
                np.testing.assert_allclose([q[0] for _, q in writes[:5]], [0.002, 0.004, 0.006, 0.008, 0.01])

    def test_interrupted_interval_anchors_actual_command(self):
        run = executor("left")
        run.dt = 0.004
        run.mpc.grasp_complete = False
        run.mpc.full_placement = True
        run.mpc.step.return_value = dict(complete=False, command=np.full(28, 0.1).tolist())
        with patch("ada_grasp_ctrl.pipeline.simulation_executor.reference", return_value=np.zeros(56)):
            run.mpc_solve()
            run.apply_mpc_command(np.zeros(56), nominal_tick=True)
            np.testing.assert_allclose(run.sim.targets[:28], 0.02)
            run.sim.data.time = run.mpc_next = 0.04
            run.mpc_solve()
            np.testing.assert_allclose(run.mpc_anchor, 0.02)
            run.apply_mpc_command(np.zeros(56), nominal_tick=True)
            np.testing.assert_allclose(run.sim.targets[:28], 0.036)


class PlanningPolicyTests(unittest.TestCase):
    def test_only_authoritative_same_hand_membership_is_relaxed(self):
        def row(category, sides, bodies, hands):
            return dict(category=category, sides=sides, bodies=bodies, hand_bodies=hands, penetration_m=0.02)

        same = row("within_robot", ["left"], ["palm", "finger"], ["palm", "finger"])
        other = [
            row("within_robot", ["left"], ["palm", "left_J6_link"], ["palm"]),
            row("left_right", ["left", "right"], ["palm", "right_finger"], ["palm", "right_finger"]),
            row("robot_table", ["left"], ["palm", "table"], ["palm"]),
            row("robot_object", ["left"], ["palm", "object"], ["palm"]),
            row("within_robot", ["left"], ["left_J5_link", "left_J6_link"], []),
        ]
        rows = [same, *other]
        before = deepcopy(rows)
        for phase in ("initial", "pregrasp", "grasp", "squeeze", "lift", "hold"):
            old = forbidden_contacts(rows, "left", phase=phase)
            planned = forbidden_contacts(rows, "left", phase=phase, simulation_planning=True)
            self.assertIn(same, old)
            self.assertEqual(planned, [r for r in old if r != same])
        self.assertEqual(rows, before)

    def test_dispatch_ratio_override_and_raw_candidate_immutability(self):
        rows = [canonical(["right"], "right_full"), canonical(["left", "right"], "both_full")]
        original = deepcopy(rows)
        for enabled in (False, True):
            for explicit in (None, 1.7):
                config = dict(
                    mpc=dict(enabled=enabled, target_normal_force=10),
                    simulation=dict(squeeze_extrapolate_ratio=explicit),
                )
                adjusted = simulation_candidates(rows, config)
                expected = [1.0 if enabled else 2.0, 2.0] if explicit is None else [explicit, explicit]
                self.assertEqual(
                    [r["provenance"]["simulation_pose_adjustment"]["squeeze_extrapolate_ratio"] for r in adjusted],
                    expected,
                )
                self.assertEqual(rows, original)


class PhysicalCollisionTests(unittest.TestCase):
    def test_planning_filter_does_not_change_live_contacts_or_forces(self):
        import mujoco
        from ada_grasp_ctrl.motion_planning.placement_collision import PlanningScene
        from ada_grasp_ctrl.experiments.dual_arm_grasp_episode import live_contacts

        model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
          <body name="palm"><freejoint/><geom type="sphere" size=".04"/></body>
          <body name="finger" pos=".05 0 0"><freejoint/><geom type="sphere" size=".04"/></body>
        </worldbody></mujoco>""")
        live, planned = mujoco.MjData(model), mujoco.MjData(model)
        mujoco.mj_forward(model, live)
        mujoco.mj_copyData(planned, model, live)
        sim = SimpleNamespace(
            model=model,
            data=live,
            body_labels={0: "environment", 1: "left", 2: "left"},
            hand_body_ids={1, 2},
            robot=SimpleNamespace(parent_links={}),
        )
        scene = PlanningScene.__new__(PlanningScene)
        scene.sim, scene.model, scene.data, scene.side = sim, model, planned, "left"
        scene.proxy = SimpleNamespace(**{**vars(sim), "data": planned})
        scene.table_pairs = []
        scene.mode = "squeeze"
        scene.simulation_planning = True
        rows = live_contacts(sim)
        before = np.empty(6)
        mujoco.mj_contactForce(model, live, 0, before)
        self.assertGreater(rows[0]["penetration_m"], 0.01)
        self.assertFalse(scene.observe(planned).forbidden)
        self.assertEqual([r["bodies"] for r in scene.observe(live).forbidden], [r["bodies"] for r in rows])
        scene.simulation_planning = False
        self.assertEqual(scene.observe(planned).forbidden, rows)
        after = np.empty(6)
        mujoco.mj_contactForce(model, live, 0, after)
        np.testing.assert_array_equal(after, before)
        self.assertEqual(live_contacts(sim), rows)

    def test_handoff_uses_measured_arm_without_erasing_finger_command(self):
        from ada_grasp_ctrl.pipeline.mpc_handoff import simulation_grasp_state

        run = executor("left")
        run.sim.data.qpos[:28] = 0.01
        run.sim.set_target(np.full(28, 0.1), side="left")
        previous, measured = simulation_grasp_state(run)
        np.testing.assert_array_equal(previous[:6], 0.01)
        np.testing.assert_array_equal(previous[6:], 0.1)
        np.testing.assert_array_equal(measured[:28], 0.01)
        np.testing.assert_array_equal(run.sim.targets[:28], 0.1)


if __name__ == "__main__":
    unittest.main()
