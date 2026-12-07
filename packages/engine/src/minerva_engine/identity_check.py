"""Is this stated identity true? A verdict the user asked for, with the witness when it is not.

`claims.py` checks equations a model wrote in its prose and never calls one false unless the sides differ by a
nonzero constant: it cannot tell a false identity from an equation to solve, a definition or an equation of motion,
so a formula that fails at generic points stays "unchecked". Here the USER asked, explicitly, whether one stated
equation holds as an identity. That changes what an honest answer is, not how it is established:

* `proved_equal`: the sampled points agree **and** the symbolic zero test found zero (`Verification.symbolic_zero`).
* `numerically_equal`: no disagreement was found at the random points or at the targeted probes. Evidence, never
  proof, and worded that way.
* `conditional`: false for the declared assumptions but true once symbols are assumed real or positive (`claims._relaxed`);
  the condition is stated, and the counterexample under the declared assumptions is attached when one is found.
* `not_identity`: a counterexample was found by `counterexample.find_counterexample`: an exact rational point where the
  sides differ by an amount that survives 60 and 120 digits (cancellation is counted, never reported). The point is
  the evidence; the equation may still have solutions, and the result says so.

What it never does: call a *relation* false (a symbol alone on one side, a time derivative, a definition), test
matrices, vectors, distributions or sums by sampling numbers (they are `unsupported` with the reason from the claim
checker), or accept a disagreement it could not confirm (`not_verified`). A check whose targeted probes the clock cut
short is `not_verified` and says it is incomplete (V-017): never `numerically_equal`, never `not_identity`. The statuses
are the ordinary ones; the verdict only says what an `ok` result established. A `Counterexample` holds the user's expressions: it is returned to the
caller and never logged (`test_counterexample_privacy.py`).
"""

from __future__ import annotations

import re
import time
from typing import Any, Literal

import sympy as sp
from pydantic import BaseModel

from .claims import INCOMPLETE_DETAIL, ClaimChecker, clean_assumptions, split_equation
from .counterexample import Budget, Counterexample, find_counterexample
from .errors import MinervaMathError, diagnostic_of
from .finite_enumeration import (
    FiniteEnumeration,
    Prepared,
    Refusal,
    deadline,
    out_of_time,
    prepare,
    zero_status,
)
from .latexparse import parse_latex
from .latexprint import to_latex
from .models import Limits, Status, Verification
from .notation.models import InputAware, InputDiagnostic, InputReading, Normalization
from .ode.relation import AlongOde, AlongReport, check_along
from .verify import verify_with_witness

INCOMPLETE_MESSAGE = (
    "Not decided: the check is incomplete. The targeted probes were cut short by the time limit (a busy "
    "server), which is not a disagreement, so the equation is called neither equal nor different. Asking "
    "again may complete it."
)

Verdict = Literal[
    "proved_equal",
    "numerically_equal",
    "conditional",
    "not_identity",
    "holds_on_all",  # finite_domains: a symbolic zero at every listed assignment (finite_enumeration.py)
    "fails_on_assignment",  # finite_domains: the first listed assignment where the sides differ
    # `along` (a relation along the solutions of the user's ODE, `ode/relation.py`)
    "holds_along",
    "numerically_holds_along",
    "does_not_hold",
    "undecided",
]


class IdentityCounterexample(BaseModel):
    """A point where the two sides differ, with exact values, as LaTeX for the user's own card."""

    substitution: dict[str, str]  # symbol -> exact value (a rational, or a complex rational)
    lhs_value: str
    rhs_value: str
    residual: str
    probe: str  # random | boundary | branch | special | scale


class IdentityResult(InputAware):
    status: Status
    verdict: Verdict | None = None
    input_latex: str | None = None
    lhs_latex: str | None = None
    rhs_latex: str | None = None
    verification: Verification | None = None
    condition: str | None = None
    counterexample: IdentityCounterexample | None = None
    enumeration: FiniteEnumeration | None = None
    points_probed: int = 0
    # Set only when the relation was checked along an ODE (`along`): the two legs, reported separately.
    along: AlongReport | None = None
    message: str = ""
    duration_ms: int = 0


def _value_latex(expr: sp.Expr, values: dict[sp.Symbol, sp.Expr], fallback: str) -> str:
    """The side at the point, to 10 digits, in LaTeX (our own arithmetic on the exact point)."""
    try:
        return str(to_latex(sp.N(expr.xreplace(values), 10)))
    except (ArithmeticError, TypeError, ValueError, AttributeError):
        return fallback


def _witness(found: Counterexample, lhs: sp.Expr, rhs: sp.Expr) -> IdentityCounterexample:
    return IdentityCounterexample(
        substitution={str(sym.name): str(to_latex(value)) for sym, value in found.values.items()},
        lhs_value=_value_latex(lhs, found.values, found.value_a),
        rhs_value=_value_latex(rhs, found.values, found.value_b),
        residual=found.residual,
        probe=str(found.probe),
    )


def _parse_diagnostic(
    latex: str, assumptions: dict[str, list[str]], limits: Limits
) -> InputDiagnostic | None:
    """The typed reason the strict parser gave for a statement the claim checker found unreadable (the claim
    check reports only the text): read the sides again and keep the first refusal's code."""
    for side in split_equation(latex) or []:
        try:
            parse_latex(side, assumptions, limits)
        except MinervaMathError as exc:
            return diagnostic_of(exc)
    return None


_INEQUALITY_SIGN = re.compile(r"\\(?:le|ge|leq|geq|neq|ne)(?![a-zA-Z])|[<>]")
_NOT_AN_INEQUALITY = (
    "This is an inequality, not an equation: check_identity takes one equation with a single `=`. Use "
    "check_inequality with the inequality as `latex` and the interval of each variable in `domain` "
    "(or a sign in `assumptions`); the domain is the user's, never assumed."
)


def _has_inequality_sign(latex: str) -> bool:
    return _INEQUALITY_SIGN.search(latex) is not None


def check_identity(
    latex: str,
    assumptions: dict[str, list[str]],
    limits: Limits,
    matrices: list[str] | None = None,
    finite_domains: dict[str, list[Any]] | None = None,
    along: dict[str, Any] | None = None,
) -> IdentityResult:
    """One equation `lhs = rhs`, read by the strict parser and judged as an identity (see the module docstring).

    With `along` (an ODE, `ode.relation.AlongOde`) the statement is instead a relation `d/dt F = G` (or `F`,
    asked to be conserved) judged along the solutions of that ODE."""
    if along is not None and finite_domains:
        return IdentityResult(
            status=Status.PARSE_ERROR,
            message="`along` (an ODE) and `finite_domains` (listed values) cannot be used together; send one.",
        )
    if along is not None:
        return _check_along(latex, along, assumptions, limits, matrices)
    if len(latex) > limits.max_input_chars:
        return IdentityResult(
            status=Status.RESOURCE_LIMIT,
            message=f"The equation is too long ({len(latex)} characters; at most {limits.max_input_chars} are read).",
        )
    if finite_domains:
        return _check_finite(latex, assumptions, limits, matrices, finite_domains)
    clean, noncommutative = clean_assumptions(assumptions)
    claim = ClaimChecker(clean, limits, frozenset(matrices or []) | noncommutative).check(latex)
    if claim.status == "not_an_equation":
        return IdentityResult(
            status=Status.PARSE_ERROR,
            input_latex=latex,
            message=_NOT_AN_INEQUALITY
            if _has_inequality_sign(latex)
            else "Send one equation with a single `=`, for example `\\sin^2 x + \\cos^2 x = 1`.",
        )
    if claim.status == "unparsed":
        return IdentityResult(
            status=Status.PARSE_ERROR,
            input_latex=latex,
            message=claim.detail,
            diagnostic=_parse_diagnostic(latex, clean, limits),
        )
    if claim.status == "unverified" and claim.detail == INCOMPLETE_DETAIL:
        # The claim checker's own sampling was cut short by the clock (V-017): incomplete, not "unsupported". Its
        # point counts are not returned by the claim checker, so none are stated; the flag is what the card shows.
        return IdentityResult(
            status=Status.NOT_VERIFIED,
            input_latex=latex,
            verification=Verification(
                probes_cut_short=True,
                probe_outcome="cut_short",
                passed=False,
                note=INCOMPLETE_DETAIL,
            ),
            message=INCOMPLETE_MESSAGE,
        )
    if claim.status == "unverified":
        # A relation, a matrix or vector statement, a distribution, a sum, a reserved symbol: not decided by
        # sampling numbers, and never called false. The reason is the claim checker's own.
        return IdentityResult(
            status=Status.UNSUPPORTED,
            input_latex=latex,
            message=(
                f"Not decided: {claim.detail}. This is not called true or false: sampling numbers "
                "cannot settle it."
            ),
        )
    sides = split_equation(latex) or []
    changes: list[Normalization] = []
    try:
        parsed = [parse_latex(side, clean, limits, normalizations=changes) for side in sides]
    except MinervaMathError as exc:
        return IdentityResult(
            status=Status.PARSE_ERROR,
            input_latex=latex,
            message=str(exc),
            diagnostic=diagnostic_of(exc),
        )
    lhs_latex, rhs_latex = (
        str(to_latex(parsed[0])),
        " = ".join(str(to_latex(p)) for p in parsed[1:]),
    )
    base: dict[str, Any] = {"input_latex": latex, "lhs_latex": lhs_latex, "rhs_latex": rhs_latex}
    if changes:
        # Re/Im of symbols declared real were written out (and checked) before the sides were compared.
        base["reading"] = InputReading(format="latex", normalizations=changes)

    if claim.status in ("holds", "supported", "conditional"):
        verifications = []
        agreed = True
        for other in parsed[1:]:
            verification, found = verify_with_witness(parsed[0], other, symbolic=True)
            if found is not None:  # the random points agreed and a targeted probe did not
                return IdentityResult(
                    status=Status.OK,
                    verdict="not_identity",
                    verification=verification,
                    counterexample=_witness(found, parsed[0], other),
                    message=_not_identity_message(),
                    **base,
                )
            if verification.probes_cut_short:
                # Incomplete, not a disagreement (V-017): never `numerically_equal`, and never on to the
                # counterexample search below, whose message would say the sides disagree.
                return IdentityResult(
                    status=Status.NOT_VERIFIED,
                    verification=verification,
                    points_probed=verification.numeric_points_probed,
                    message=INCOMPLETE_MESSAGE,
                    **base,
                )
            if not verification.passed:
                agreed = False
                break
            verifications.append(verification)
        if agreed:
            # `conditional` here means equal as functions but not defined at the same points (a cancelled
            # factor): the equality is real and the points where it does not apply are stated.
            proved = all(v.symbolic_zero for v in verifications)
            note = (
                "The symbolic zero test found zero and the sampled points agree."
                if proved
                else "No disagreement was found at random points or at targeted probes (boundaries, "
                "branch cuts, large integers). That is numerical evidence, not a proof."
            )
            return IdentityResult(
                status=Status.OK,
                verdict="proved_equal" if proved else "numerically_equal",
                verification=verifications[0],
                condition=claim.detail if claim.status == "conditional" else None,
                message=note + (f" {claim.detail}." if claim.status == "conditional" else ""),
                **base,
            )
        if claim.status != "conditional":
            return IdentityResult(
                status=Status.NOT_VERIFIED,
                verification=verification,
                message="The sides could not be shown equal or different. " + verification.note,
                **base,
            )

    # fails / not_identity / conditional: a disagreement at the sampled points. Find a point to show.
    searched = find_counterexample(parsed[0], parsed[1], budget=Budget(points=160, seconds=4.0))
    found = searched.counterexample
    if found is None:
        return IdentityResult(
            status=Status.NOT_VERIFIED,
            points_probed=searched.probes_tried,
            message=(
                "The sides disagree at some sampled points, but no counterexample was confirmed at 60 "
                "and 120 digits (cancellation or a domain difference is possible), so it is not shown."
            ),
            **base,
        )
    if claim.status == "conditional":
        return IdentityResult(
            status=Status.OK,
            verdict="conditional",
            condition=claim.detail,
            counterexample=_witness(found, parsed[0], parsed[1]),
            points_probed=searched.probes_tried,
            message=(
                "Not an identity for the assumptions given; it holds "
                f"{_if_clause(claim.detail)}. The counterexample is a point the stated assumptions allow."
            ),
            **base,
        )
    return IdentityResult(
        status=Status.OK,
        verdict="not_identity",
        counterexample=_witness(found, parsed[0], parsed[1]),
        points_probed=searched.probes_tried,
        message=_not_identity_message(),
        **base,
    )


def _check_along(
    latex: str,
    along: dict[str, Any],
    assumptions: dict[str, list[str]],
    limits: Limits,
    matrices: list[str] | None,
) -> IdentityResult:
    clean, noncommutative = clean_assumptions(assumptions)
    if noncommutative or matrices:
        return IdentityResult(
            status=Status.UNSUPPORTED,
            input_latex=latex,
            message="Matrices and noncommutative symbols are not supported along an ODE.",
        )
    try:
        ode = AlongOde(**along)
    except ValueError:
        return IdentityResult(
            status=Status.PARSE_ERROR,
            input_latex=latex,
            message="`along` needs `equations` (the user's ODE, one per unknown).",
        )
    result = check_along(latex, ode, clean, limits)
    return IdentityResult(
        status=result.status,
        verdict=result.verdict,
        input_latex=latex,
        verification=result.verification,
        along=result.report,
        message=result.message,
        diagnostic=result.diagnostic,
    )


def _if_clause(detail: str) -> str:
    """`holds if x is positive` from the claim checker's own sentence ("false in general, but holds if ...")."""
    _, sep, tail = detail.partition("holds if")
    return f"if{tail}" if sep else "under weaker assumptions"


def _not_identity_message() -> str:
    return (
        "Not an identity: the two sides differ at the point shown (exact values, checked at 60 and 120 "
        "digits). The equation may still hold for some values; this says it does not hold for all."
    )


def _refused(refusal: Refusal, latex: str) -> IdentityResult:
    return IdentityResult(
        status=refusal.status,
        input_latex=latex,
        message=refusal.message,
        diagnostic=refusal.diagnostic(),
    )


def _check_finite(
    latex: str,
    assumptions: dict[str, list[str]],
    limits: Limits,
    matrices: list[str] | None,
    finite_domains: dict[str, list[Any]],
) -> IdentityResult:
    """The equation judged on every assignment of the listed values (`finite_enumeration.py`), exactly."""
    clean, noncommutative = clean_assumptions(assumptions)
    if noncommutative or matrices:
        return IdentityResult(
            status=Status.UNSUPPORTED,
            input_latex=latex,
            message="Not decided: matrices are not enumerated; list scalar variables only.",
        )
    sides = split_equation(latex) if not _has_inequality_sign(latex) else None
    if sides is None:
        return IdentityResult(
            status=Status.PARSE_ERROR,
            input_latex=latex,
            message=_NOT_AN_INEQUALITY
            if _has_inequality_sign(latex)
            else "Send one equation with a single `=`, for example `x_u(1-x_v) = x_u - x_u x_v`.",
        )
    prepared = prepare(sides, finite_domains, clean, limits)
    if isinstance(prepared, Refusal):
        return _refused(prepared, latex)
    return _judge(prepared, latex)


def _judge(prep: Prepared, latex: str) -> IdentityResult:
    stop = deadline()
    lhs_latex = prep.latex(prep.sides[0])
    rhs_latex = " = ".join(prep.latex(s) for s in prep.sides[1:])
    base: dict[str, Any] = {
        "input_latex": latex,
        "lhs_latex": lhs_latex,
        "rhs_latex": rhs_latex,
    }
    if prep.changes:
        base["reading"] = InputReading(format="latex", normalizations=prep.changes)
    checked = 0
    undecided: dict[str, str] | None = None
    left: set[str] = set()
    for assignment in prep.assignments():
        if time.monotonic() > stop:
            return _refused(out_of_time(), latex)
        checked += 1
        if prep.undefined_at(assignment):
            undecided = undecided or prep.point(assignment)
            continue
        first = prep.instantiate(prep.sides[0], assignment)
        for other_side in prep.sides[1:]:
            other = prep.instantiate(other_side, assignment)
            kind, residual = zero_status(first - other)
            if kind == "zero":
                left |= set(prep.symbols_left([first, other]))
                continue
            if kind == "nonzero":
                point = prep.point(assignment)
                return IdentityResult(
                    status=Status.OK,
                    verdict="fails_on_assignment",
                    counterexample=IdentityCounterexample(
                        substitution=point,
                        lhs_value=prep.latex(first),
                        rhs_value=prep.latex(other),
                        residual=prep.latex(residual),
                        probe="enumeration",
                    ),
                    enumeration=prep.enumeration(
                        checked, prep.symbols_left([first, other]), "fails for"
                    ),
                    message=(
                        "Not an identity on the listed values: at the assignment shown (exact, no sampling) "
                        "the two sides differ"
                        + (
                            " as expressions in the symbols left over."
                            if residual.free_symbols
                            else "."
                        )
                        + " This says nothing about other values of those variables."
                    ),
                    **base,
                )
            if undecided is None:
                undecided = prep.point(assignment)
    if undecided is not None:
        return IdentityResult(
            status=Status.NOT_VERIFIED,
            enumeration=prep.enumeration(checked, sorted(left), "not decided on"),
            message=(
                "Not decided: at an assignment ("
                + ", ".join(f"{k} = {v}" for k, v in undecided.items())
                + ") the difference is neither shown to be zero nor shown to be nonzero. This is not "
                "called true."
            ),
            **base,
        )
    leftover = sorted(left)
    return IdentityResult(
        status=Status.OK,
        verdict="holds_on_all",
        enumeration=prep.enumeration(checked, leftover, "holds for"),
        message=(
            prep.enumeration(checked, leftover, "holds for").statement
            + f" ({checked} of {prep.total} assignments, each a symbolic zero, exact)."
            + (
                f" Symbols left symbolic: {', '.join(leftover)} (the difference is identically zero in them)."
                if leftover
                else ""
            )
            + " Nothing is claimed for any other value of the listed variables."
        ),
        **base,
    )
