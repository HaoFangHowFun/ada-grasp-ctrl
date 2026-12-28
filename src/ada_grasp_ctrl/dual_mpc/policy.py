"""Isolated native grasp policy and scheduled transition/placement continuation."""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from ada_grasp_ctrl.tasks.control_eval_func.episode_runner import (
    DummyArmEpisodeRunner,
    EpisodeStep,
    StepControl,
)


@dataclass(frozen=True)
class WrenchControlPolicy:
    """Policy differences for the shared wrench-control episode."""

    use_approaching_arm_motion: bool


class _CoordinatedWrenchPolicy:
    """Implement ours/BS2 as one strategy with an arm-motion flag."""

    def __init__(self, settings: WrenchControlPolicy):
        """Store the sole public policy difference.

        Args:
            settings: Coordinated wrench-control policy settings.

        Returns:
            None.
        """
        self.settings = settings

    def initialize(self, runner: DummyArmEpisodeRunner) -> None:
        """Initialize stage and force-trajectory state.

        Args:
            runner: Prepared common episode runner.

        Returns:
            None.
        """
        evaluator = runner.evaluator
        self.control_config = evaluator.configs.task.control
        evaluator.desired_sum_force_as_traj = self.control_config.desired_sum_force_as_traj
        evaluator.use_desired_sum_force_ub = self.control_config.use_desired_sum_force_ub
        self.desired_sum_force_as_traj = evaluator.desired_sum_force_as_traj
        self.use_desired_sum_force_ub = evaluator.use_desired_sum_force_ub
        self.action_dt = evaluator.action_dt
        self.debug = evaluator.configs.task.debug_viewer
        self.final_sum_force = runner.grasp_ctrl.final_sum_force
        self.desired_sum_force_upper = self.final_sum_force + 0.2
        self.force_increment = self.final_sum_force / len(runner.path_squeeze)
        self.last_delta_qpos_a = np.zeros(runner.robot.n_doa)
        self.stage = 1
        # Preserve the historical first-step Stage-2 edge case.
        self.desired_sum_force = runner.grasp_ctrl.stage1_force_thres

    def max_steps(self, runner: DummyArmEpisodeRunner) -> int:
        """Use twice the path length unless the closing benchmark supplies a fixed wait.

        Args:
            runner: Prepared common episode runner.

        Returns:
            Maximum number of control actions.
        """
        if hasattr(runner, "closing_wait_steps"):
            return len(runner.qpos_path) + runner.closing_wait_steps
        return len(runner.qpos_path) * 2

    def should_stop(self, runner: DummyArmEpisodeRunner, step: EpisodeStep) -> bool:
        """Stop after the path once total normal force exceeds its target.

        Args:
            runner: Prepared common episode runner.
            step: Current sampled state.

        Returns:
            Whether the published terminal criterion is satisfied.
        """
        return step.index >= len(runner.qpos_path) and step.current_sum_force > self.final_sum_force

    def control(self, runner: DummyArmEpisodeRunner, step: EpisodeStep) -> StepControl:
        """Compute one coordinated wrench-control optimization command.

        Args:
            runner: Prepared common episode runner.
            step: Current sampled state.

        Returns:
            Optimized actuator target and full historical diagnostics.
        """
        grasp_matrix = runner.grasp_ctrl.compute_grasp_matrix(step.contacts)
        start = time.time()
        balance_metric, _ = runner.grasp_ctrl.check_wrench_balance(
            grasp_matrix,
            b_print_opt_details=False,
        )
        balance_elapsed = time.time() - start
        if self.debug:
            runner.print_step_contacts(step)
            print(f"check_wrench_balance() time cost: {balance_elapsed}")
            print(f"balance_metric: {balance_metric}")

        if getattr(runner.grasp_ctrl, "contact_establishment_only", False):
            self.stage = 1
        elif balance_metric < runner.grasp_ctrl.balance_thres or (
            self.control_config.stage2_after_full_path and step.index > len(runner.qpos_path)
        ):
            self.stage = 2
        elif self.control_config.free_stage_switch:
            self.stage = 1

        if self.stage == 1:
            self.desired_sum_force = max(
                runner.grasp_ctrl.stage1_force_thres,
                step.current_sum_force - self.force_increment,
            )
        elif self.desired_sum_force_as_traj:
            self.desired_sum_force = max(step.current_sum_force, self.desired_sum_force) + self.force_increment
            if self.use_desired_sum_force_ub:
                self.desired_sum_force = min(
                    self.desired_sum_force,
                    self.desired_sum_force_upper,
                )
        else:
            self.desired_sum_force = min(step.current_sum_force, self.final_sum_force) + self.force_increment

        start = time.time()
        result = runner.grasp_ctrl.ctrl_opt(
            stage=self.stage,
            dt=self.action_dt,
            curr_q_a=step.current_qpos_a,
            curr_q_f=step.current_qpos_f,
            target_q_f=step.target_qpos_f,
            desired_sum_force=self.desired_sum_force,
            last_dq_a=self.last_delta_qpos_a,
            ho_contacts=step.contacts,
            grasp_matrix=grasp_matrix,
            b_use_arm_motion=self.settings.use_approaching_arm_motion,
            b_print_opt_details=self.debug,
        )
        control_elapsed = time.time() - start
        self.last_delta_qpos_a = result["dq_a"]
        return StepControl(
            result["q_a"],
            diagnostics={
                "balance_metric": balance_metric,
                "t_check_balance": balance_elapsed,
                "t_ctrl_opt": control_elapsed,
                "stage": self.stage,
                "opt_res": result,
                "desired_sum_force": self.desired_sum_force,
            },
        )

    def scheduled_control(
        self,
        runner: DummyArmEpisodeRunner,
        step: EpisodeStep,
        stage: int,
        *,
        extended_stage2: bool = False,
        hand_posture_reference: np.ndarray | None = None,
    ) -> StepControl:
        """Continue the same solver history with a fixed target and timed reference."""
        self.stage = stage
        self.desired_sum_force = self.final_sum_force
        matrix = runner.grasp_ctrl.compute_grasp_matrix(step.contacts)
        if matrix is None:
            matrix = np.zeros((6, 0))
        began = time.monotonic()
        result = runner.grasp_ctrl.ctrl_opt(
            stage=stage,
            dt=self.action_dt,
            curr_q_a=step.current_qpos_a,
            curr_q_f=step.current_qpos_f,
            target_q_f=step.target_qpos_f,
            desired_sum_force=self.final_sum_force,
            last_dq_a=self.last_delta_qpos_a,
            ho_contacts=step.contacts,
            grasp_matrix=matrix,
            b_print_opt_details=self.debug,
            extended_stage2=extended_stage2,
            hand_posture_reference=hand_posture_reference,
        )
        self.last_delta_qpos_a = result["dq_a"]
        terms = {} if extended_stage2 else runner.grasp_ctrl.scheduled_terms.copy()
        if hand_posture_reference is not None and (extended_stage2 or stage == 4):
            hand_mapping = runner.robot_adaptor.doa2dof_matrix[runner.robot.arm.n_dof :, :]
            error = hand_mapping @ result["q_a"] - hand_posture_reference
            terms["hand_posture"] = float(
                runner.grasp_ctrl._require_parameters().objective_weights.hand_joint_position * (error @ error)
            )
        return StepControl(
            result["q_a"],
            diagnostics=dict(
                stage=stage,
                desired_sum_force=self.final_sum_force,
                opt_res=result,
                t_ctrl_opt=time.monotonic() - began,
                **(
                    dict(control_mode="extended_stage2", force_equality_available=bool(step.contacts))
                    if extended_stage2
                    else {}
                ),
                objective_terms=terms,
                measured_world_wrench=(matrix @ step.contact_forces.reshape(-1)).tolist(),
                predicted_world_wrench=(matrix @ result["cf"].reshape(-1)).tolist(),
                nominal_reference=step.target_qpos_f.tolist(),
                measured_configuration=step.current_qpos_f.tolist(),
                previous_command=step.current_qpos_a.tolist(),
            ),
        )
