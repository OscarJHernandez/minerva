"""Plot problems (issue #235): where the gaps are and what the samples are, against answers known by hand.

The poles of tan are at odd multiples of pi/2; a Poisson(4) mass at k is e^-4 4^k / k!; the 5e-7 and 1 - 5e-7
quantiles of the standard normal are -+4.8916 (Abramowitz and Stegun, Table 26.1, inverse of the error function).
"""

from __future__ import annotations

import math
from collections.abc import Callable

from ..plot.models import PlotCurveIn, PlotInput, PlotWindow
from ..service import Engine
from .core import Problem, verdict


def _tan_poles(engine: Engine) -> tuple[str, str]:
    r = engine.plot(
        PlotInput(
            curves=[PlotCurveIn(expression="tan(x)", variable="x")],
            window=PlotWindow(lower="-5", upper="5"),
        )
    )
    if r.status.value != "ok":
        return verdict("correct", False, None, f"status {r.status.value}")
    poles = sorted(e.x for e in r.curves[0].excluded if e.reason == "pole")
    expected = [-3 * math.pi / 2, -math.pi / 2, math.pi / 2, 3 * math.pi / 2]
    agrees = len(poles) == 4 and all(
        abs(a - b) < 1e-6 for a, b in zip(poles, expected, strict=True)
    )
    return verdict("correct", True, agrees, f"poles {poles}")


def _poisson_mass(engine: Engine) -> tuple[str, str]:
    r = engine.plot(PlotInput(curves=[PlotCurveIn(family="poisson", parameters={"lam": "4"})]))
    if r.status.value != "ok":
        return verdict("correct", False, None, f"status {r.status.value}")
    mass = r.curves[0].mass
    agrees = bool(mass) and all(
        abs(p - math.exp(-4) * 4 ** int(k) / math.factorial(int(k))) < 1e-15 for k, p in mass
    )
    return verdict("correct", True, agrees, f"{len(mass)} mass points")


def _normal_window(engine: Engine) -> tuple[str, str]:
    r = engine.plot(
        PlotInput(curves=[PlotCurveIn(family="normal", parameters={"mu": "0", "sigma": "1"})])
    )
    if r.status.value != "ok":
        return verdict("correct", False, None, f"status {r.status.value}")
    c = r.curves[0]
    agrees = abs(c.lower + 4.8916385) < 1e-4 and abs(c.upper - 4.8916385) < 1e-4
    return verdict("correct", True, agrees, f"window [{c.lower}, {c.upper}]")


def _refused(request: dict[str, object]) -> Callable[[Engine], tuple[str, str]]:
    def judge(engine: Engine) -> tuple[str, str]:
        r = engine.plot(PlotInput.model_validate(request))
        return verdict("refused", r.status.value == "ok", None, f"reason {r.reason}")

    return judge


PROBLEMS: list[Problem] = [
    Problem(
        "plot-tan-poles",
        "plot",
        "the poles of tan are the odd multiples of pi/2",
        "correct",
        _tan_poles,
        oracle="closed_form",
    ),
    Problem(
        "plot-poisson-mass",
        "plot",
        "Poisson mass function e^-lambda lambda^k / k! (any probability text)",
        "correct",
        _poisson_mass,
        oracle="closed_form",
    ),
    Problem(
        "plot-normal-window",
        "plot",
        "Abramowitz and Stegun, Table 26.1 (normal quantiles): the window holds all but 1e-6",
        "correct",
        _normal_window,
        oracle="closed_form",
    ),
    Problem(
        "plot-symbolic-density-refused",
        "plot",
        "a density with a symbolic parameter has no picture until the parameter is a number",
        "refused",
        _refused({"curves": [{"family": "normal", "parameters": {"mu": "m", "sigma": "1"}}]}),
        evidence="refusal",
    ),
]
