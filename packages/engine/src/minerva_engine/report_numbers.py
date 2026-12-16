"""How a measured numerical error is written in a check's text.

A round-off-sized error (below ``NOISE``) changes from one machine or BLAS build to
the next, so writing its digits would make reports and the generated capability
docs differ between runs. It is written as a bound instead; larger errors keep
their value.
"""

from __future__ import annotations

NOISE = 1e-10


def small_error(value: float) -> str:
    """``value`` as ``"below 1e-10"`` when it is round-off, else as ``1.2e-05``."""
    if value != value:  # NaN
        return "nan"
    if abs(value) < NOISE:
        return "below 1e-10"
    return f"{value:.1e}"
