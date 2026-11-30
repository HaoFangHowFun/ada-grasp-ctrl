"""Compose the isolated baseline algorithm configuration without research defaults."""

from collections.abc import Sequence

from hydra import compose, initialize_config_module
from omegaconf import DictConfig


def load_config(overrides: Sequence[str] = ()) -> DictConfig:
    """Load fresh defaults with the original algorithm-field override semantics.

    Args:
        overrides: Hydra overrides, e.g. ``task.control.command_solver.maxiter=200``
            or ``hand.controller.final_sum_force=15``.

    Returns:
        Configuration containing the independently owned hand target and task policy.
    """
    with initialize_config_module(version_base="1.3", config_module=__name__):
        return compose(config_name="base", overrides=list(overrides))
