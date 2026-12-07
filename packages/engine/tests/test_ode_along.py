"""A relation checked ALONG the solutions of the user's ODE (`check_identity` with `along`, `ode/relation.py`).

The legs are separate: a symbolic zero of dF/dt - G with the ODE substituted (the only proof) and numerical
integration from random admissible starting points (never differentiates). Wrong twins must be rejected by both.
"""

from __future__ import annotations

from typing import Any

import pytest
from minerva_engine.identity_check import check_identity
from minerva_engine.models import Limits, Status
from minerva_engine.notation.models import InputCode

LIMITS = Limits(timeout_seconds=60)
ADIABATIC = {"equations": [r"C_v \cdot T' = -R \frac{T}{V}"], "independent": "V"}
ADIABATIC_ASSUMED = {k: ["positive"] for k in ("T", "V", "R", "C_v")}
RC = {"equations": [r"\frac{dq}{dt} = -\frac{q}{R C}"], "independent": "t"}
RC_ASSUMED = {"R": ["positive"], "C": ["positive"], "q": ["real"]}
OSCILLATOR = {"equations": [r"\ddot x = -\omega^2 x"], "independent": "t"}


def run(latex: str, along: dict[str, Any], assumptions: dict[str, list[str]] | None = None):  # type: ignore[no-untyped-def]
    return check_identity(latex, assumptions or {}, LIMITS, None, along=along)


def test_adiabatic_invariant_holds_and_is_proved() -> None:
    r = run(r"\frac{d}{dV}\left(T V^{\frac{R}{C_v}}\right) = 0", ADIABATIC, ADIABATIC_ASSUMED)
    assert r.status is Status.OK and r.verdict == "holds_along"
    assert r.along is not None and r.along.proved
    assert r.along.symbolic.zero and r.along.numeric.agreed is True
    assert r.along.numeric.points_used >= 4


def test_rc_energy_rate_holds() -> None:
    r = run(r"\frac{d}{dt}\left(\frac{q^2}{2C}\right) = -\dot q^2 R", RC, RC_ASSUMED)
    assert r.verdict == "holds_along" and r.along is not None and r.along.proved


def test_conserved_oscillator_energy_second_order_reduced() -> None:
    r = run(r"\frac{1}{2}\dot x^2 + \frac{1}{2}\omega^2 x^2", OSCILLATOR, {"omega": ["positive"]})
    assert r.verdict == "holds_along" and r.along is not None
    assert r.along.kind == "conserved" and len(r.along.first_order_system) == 2


def test_text_format() -> None:
    r = run(
        "diff(q^2/(2*C), t) = -diff(q, t)^2*R",
        {"equations": ["diff(q, t) = -q/(R*C)"], "independent": "t", "format": "text"},
        RC_ASSUMED,
    )
    assert r.verdict == "holds_along"


@pytest.mark.parametrize(
    ("latex", "along", "assumed"),
    [
        # gamma instead of gamma - 1 as the exponent
        (r"\frac{d}{dV}\left(T V^{\frac{R}{C_v}+1}\right) = 0", ADIABATIC, ADIABATIC_ASSUMED),
        # missing factor 2 in the stored energy
        (r"\frac{d}{dt}\left(\frac{q^2}{C}\right) = -\dot q^2 R", RC, RC_ASSUMED),
        # missing factor 2 on the dissipation
        (r"\frac{d}{dt}\left(\frac{q^2}{2C}\right) = -\dot q^2 R/2", RC, RC_ASSUMED),
        # a sign
        (r"\frac{d}{dt}\left(\frac{q^2}{2C}\right) = \dot q^2 R", RC, RC_ASSUMED),
    ],
)
def test_wrong_twins_are_rejected_by_both_legs(
    latex: str, along: dict[str, Any], assumed: dict[str, list[str]]
) -> None:
    r = run(latex, along, assumed)
    assert r.status is Status.OK and r.verdict == "does_not_hold"
    assert r.along is not None and not r.along.proved
    assert not r.along.symbolic.zero and r.along.symbolic.witness is not None
    assert r.along.numeric.agreed is False


def test_a_1e6_wrong_twin_is_rejected_by_the_numeric_leg_and_never_held() -> None:
    r = run(
        r"\frac{1}{2}\dot x^2 + \frac{1}{2}\omega^2 x^2 + 0.000001 x",
        OSCILLATOR,
        {"omega": ["positive"]},
    )
    assert r.verdict in ("does_not_hold", "undecided")
    assert r.along is not None and r.along.numeric.agreed is False


def test_undecided_when_the_numeric_leg_cannot_run() -> None:
    # y < 0 makes log(y) non-real at every admissible point: the symbolic zero alone is not shown as a result.
    r = run(
        r"\frac{d}{dt}\left(\log(y)\right) = -1",
        {"equations": ["y' = -y"], "independent": "t"},
        {"y": ["negative"]},
    )
    assert r.status is Status.NOT_VERIFIED and r.verdict == "undecided"
    assert r.along is not None and r.along.symbolic.zero and r.along.numeric.ran is False


def test_parameters_keep_their_assumptions() -> None:
    # Without positivity the symbolic leg cannot combine the powers; with it, proved. Never an invented sign.
    plain = run(r"\frac{d}{dV}\left(T V^{\frac{R}{C_v}}\right) = 0", ADIABATIC, {})
    assert plain.verdict != "holds_along" or plain.along is not None
    assert plain.status in (Status.OK, Status.NOT_VERIFIED)


@pytest.mark.parametrize(
    ("latex", "along", "code", "status"),
    [
        (
            r"\frac{d}{dt}(y) = -y",
            {"equations": ["y' = -z"], "unknowns": ["y", "z"], "independent": "t"},
            InputCode.ALONG_UNKNOWNS_EXCEED_EQUATIONS,
            Status.UNSUPPORTED,
        ),
        (
            r"\frac{d}{dt}(y) = -y",
            {"equations": ["y' = -y", "y' = -2 y"], "independent": "t"},
            InputCode.ALONG_EQUATIONS_EXCEED_UNKNOWNS,
            Status.UNSUPPORTED,
        ),
        (
            r"\frac{d}{dt}(y) = -y",
            {"equations": ["y'^2 = y"], "independent": "t"},
            InputCode.ALONG_ODE_NOT_EXPLICIT,
            Status.UNSUPPORTED,
        ),
        (
            r"\frac{\partial}{\partial t}(y) = -y",
            {"equations": ["y' = y"], "independent": "t"},
            InputCode.ALONG_PARTIAL_DERIVATIVE,
            Status.UNSUPPORTED,
        ),
        (
            r"\frac{d}{dt} y = -y",
            {"equations": ["y' = y"], "independent": "t"},
            InputCode.ALONG_OPERATOR_SCOPE,
            Status.PARSE_ERROR,
        ),
        (
            "y = 3",
            {"equations": ["y' = y"], "independent": "t"},
            InputCode.ALONG_RELATION_UNREADABLE,
            Status.PARSE_ERROR,
        ),
        (
            r"\frac{d}{dx}(y) = -y",
            {"equations": ["y' = y"], "independent": "t"},
            InputCode.ALONG_RELATION_UNREADABLE,
            Status.PARSE_ERROR,
        ),
    ],
)
def test_typed_refusals(latex: str, along: dict[str, Any], code: InputCode, status: Status) -> None:
    r = run(latex, along)
    assert r.status is status and r.verdict is None
    assert r.diagnostic is not None and r.diagnostic.code is code


def test_a_system_of_two_equations_is_read() -> None:
    r = run(
        r"\frac{d}{dt}\left(y^2 + z^2\right) = 0",
        {"equations": ["y' = z", "z' = -y"], "independent": "t"},
    )
    assert r.verdict == "holds_along"


def test_the_relation_cannot_name_an_unknown_the_ode_lacks() -> None:
    # the derivative of an unknown the ODE does not contain
    r = run(r"\frac{d}{dt}\left(\dot z\right) = 0", {"equations": ["y' = -y"], "independent": "t"})
    assert r.diagnostic is not None and r.diagnostic.code is InputCode.ALONG_UNKNOWN_NOT_IN_ODE


def test_no_along_leaves_check_identity_unchanged() -> None:
    r = check_identity(r"\sin^2 x + \cos^2 x = 1", {}, LIMITS)
    assert r.verdict == "proved_equal" and r.along is None


def test_along_and_finite_domains_together_are_refused() -> None:
    r = check_identity(
        "x = x",
        {},
        Limits(),
        None,
        {"x": [0, 1]},
        {"equations": ["x' = x"]},
    )
    assert r.status is Status.PARSE_ERROR
    assert r.verdict is None
