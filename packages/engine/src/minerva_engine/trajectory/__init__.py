"""A path the user proposes, put into the equations of motion of a Lagrangian or Hamiltonian (docs/trajectories.md)."""

from __future__ import annotations

from .models import TrajectoryInput, UserPath
from .run import check_trajectory

__all__ = ["TrajectoryInput", "UserPath", "check_trajectory"]
