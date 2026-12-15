"""Linear PDEs: Green's functions (heat, wave, Laplace), separation of variables, characteristics."""

from __future__ import annotations

from .models import PdeInput, PdeResult
from .run import pde

__all__ = ["PdeInput", "PdeResult", "pde"]
