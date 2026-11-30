"""Frozen single-arm MPC core; the namespace anticipates future dual-arm use.

No coupled bimanual algorithm or execution integration is provided here.
"""

from .controller import Controller, make_runner
from .grasp_controller import GraspController

__all__ = ["Controller", "GraspController", "make_runner"]
