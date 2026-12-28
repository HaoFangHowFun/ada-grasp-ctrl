"""Isolated single-arm controller adapter and explicit offline construction."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np

from ada_grasp_ctrl.contact import ContactObservation
from ada_grasp_ctrl.tasks.control_eval_func.episode_runner import EpisodeStep, StepControl
from .config import load_config
from .grasp_controller import GraspController
from .policy import _CoordinatedWrenchPolicy, WrenchControlPolicy

MODES = ("linear", "ours")
CONTROL_DT = 0.1


class Controller:
    """Small state/reference interface around the original coordinated policy.

    The runner supplies robot/controller configuration at reset. step only returns
    a command; actuator writes belong to the execution backend. Original policy
    owns stage switching, force trajectory, optimization and solver-failure policy.
    """

    def __init__(self, mode: str, *, wait_steps: int | None = None) -> None:
        if mode not in MODES:
            raise ValueError(f"Unknown controller mode {mode!r}; expected linear or ours")
        self.mode = mode
        self.wait_steps = wait_steps
        self.policy = _CoordinatedWrenchPolicy(WrenchControlPolicy(True)) if mode == "ours" else None
        self._diagnostics: dict = {}

    def reset(self, runner: Any) -> None:
        """Bind one episode's trajectory and native controller without global state."""
        self.runner = runner
        self._diagnostics = {}
        runner.grasp_ctrl.reset_placement_warm_start()
        if self.policy is not None:
            self.policy.initialize(runner)

    def max_steps(self) -> int:
        """Use an explicit post-path budget when supplied by the adaptive episode."""
        if self.policy and self.wait_steps is not None:
            return len(self.runner.qpos_path) + self.wait_steps
        return self.policy.max_steps(self.runner) if self.policy else len(self.runner.qpos_path)

    def should_stop(self, state: EpisodeStep) -> bool:
        """Retain original force-based stop separately from physical grasp success."""
        return bool(self.policy and self.policy.should_stop(self.runner, state))

    def step(
        self,
        state: EpisodeStep,
        observation: ContactObservation,
        dt: float,
        *,
        timestamp: float,
        stage: int | None = None,
        extended_stage2: bool = False,
        hand_posture_reference: np.ndarray | None = None,
    ) -> StepControl:
        """Compute a command from the current state and reference at exactly 10 Hz."""
        if stage != 4:
            self.runner.grasp_ctrl.reset_placement_warm_start("stage_exit")
        if dt != CONTROL_DT:
            raise ValueError("Controller timestep must be 0.1 seconds")
        if self.policy is None:
            command = StepControl(self.runner.robot_adaptor._dof2doa(state.target_qpos_f))
        else:
            contacts = observation.controller_contacts(timestamp)
            forces = np.asarray([c["contact_force"][:3] for c in contacts]).reshape(-1, 3)
            state = replace(
                state, contacts=contacts, contact_forces=forces, current_sum_force=float(forces[:, 0].sum())
            )
            command = (
                self.policy.scheduled_control(
                    self.runner,
                    state,
                    stage,
                    extended_stage2=extended_stage2,
                    hand_posture_reference=hand_posture_reference,
                )
                if extended_stage2 or stage in (3, 4)
                else self.policy.control(self.runner, state)
            )
        self._diagnostics = command.diagnostics.copy()
        return command

    def diagnostics(self) -> dict:
        """Return the native diagnostics; MPC fields are absent in linear mode."""
        return self._diagnostics.copy()


def make_runner(
    robot: Any,
    robot_adaptor: Any,
    path_approach: np.ndarray,
    path_squeeze: np.ndarray,
    *,
    overrides: Sequence[str] = (),
) -> SimpleNamespace:
    """Construct an isolated core using shared robot/kinematics and sampled paths.

    Args:
        robot: Existing robot metadata, including actuator gains and limits.
        robot_adaptor: Episode-local FK/Jacobian adapter for that robot.
        path_approach: Grasp references sampled at the baseline 0.1 s interval.
        path_squeeze: Squeeze references sampled at the same interval.
        overrides: Hydra overrides applied only to independently owned defaults.

    Returns:
        Runner state accepted by ``Controller.reset``, without an actuator handle.
    """
    config = load_config(overrides)
    return SimpleNamespace(
        robot=robot,
        robot_adaptor=robot_adaptor,
        grasp_ctrl=GraspController(config.task.control, robot, robot_adaptor),
        evaluator=SimpleNamespace(configs=config, action_dt=CONTROL_DT),
        path_approach=path_approach,
        path_squeeze=path_squeeze,
        qpos_path=np.concatenate([path_approach, path_squeeze]),
    )
