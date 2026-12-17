"""Wording of measured gaps in check names, identical on every platform."""

from __future__ import annotations

import math

# Below this a double-precision gap is round-off, whose last digits differ between machines (libm, BLAS).
ROUND_OFF = 1e-13


def gap_label(worst: object) -> str:
    """The largest relative gap as a power-of-ten bound, never below round-off.

    The raw value changed in its last digits between macOS and Linux and made the generated capability
    reports flap; a bound only changes when the gap crosses a power of ten.
    """
    value = abs(float(worst))  # type: ignore[arg-type]
    if not math.isfinite(value):
        return f"largest relative gap {value}"
    if value < ROUND_OFF:
        return f"largest relative gap below {ROUND_OFF:.0e}"
    return f"largest relative gap below 1e{math.floor(math.log10(value)) + 1}"
