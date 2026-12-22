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

An equation with a finite sum or product (`\\sum`, `\\prod`) goes to the instance checker of `indexed/` instead
(`_check_indexed_identity`): both sides are expanded explicitly at several sizes (always one of at least 2) with
independent data per element. Agreement is `numerically_equal` worded "checked for N = ...", never `proved_equal`;
a disagreement confirmed at an instance is `not_identity` with the elements named `x_{1}`, ...; the same guards
refuse every other pointwise tool.

What it never does: call a *relation* false (a symbol alone on one side, a time derivative, a definition), test
matrices, vectors or distributions by sampling numbers (they are `unsupported` with the reason from the claim
checker), sample a sum as one number per symbol, or accept a disagreement it could not confirm (`not_verified`). A check whose targeted probes the clock cut
short is `not_verified` and says it is incomplete (V-017): never `numerically_equal`, never `not_identity`. The statuses
are the ordinary ones; the verdict only says what an `ok` result established. A `Counterexample` holds the user's expressions: it is returned to the
caller and never logged (`test_counterexample_privacy.py`).
"""

from __future__ import annotations

import random
import re
import time
from decimal import Decimal
from typing import Any, Literal

import sympy as sp
from pydantic import BaseModel

from .certified import CertifiedEnclosure, certify_differs
from .claims import (
    INCOMPLETE_DETAIL,
    ClaimChecker,
    clean_assumptions,
    split_equation,
    uses_vector_notation,
    without_scalar_hats,
)
from .counterexample import Budget, Counterexample, _draw_all, find_counterexample
from .errors import LimitError, MinervaMathError, RangeNotProvable, UnsupportedInput, diagnostic_of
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
    # Additive evidence (`certified.py`): the difference of the sides enclosed by an Arb ball that excludes 0, "certified
    # at these points". Absent when the expressions are outside its whitelist or the backend is missing. Never changes a verdict.
    certified: CertifiedEnclosure | None = None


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
        certified=found.certified,
    )


CERTIFY_POINTS = 3  # sample points tried by the certified check of a "numerically equal" verdict
CERTIFY_SECONDS = 2.0  # one clock for the whole certified check


def _certified_refutation(
    sides: list[sp.Expr],
) -> tuple[sp.Expr, sp.Expr, dict[sp.Symbol, sp.Expr], CertifiedEnclosure] | None:
    """A point where Arb certifies that two sides differ (the ball of lhs - rhs excludes 0), or None.

    Sampling treats a difference below its noise floor as noise, so a constant such as `10^-300` was "numerically
    equal". This looks for the exact nonzero value the floats cannot see. A constant difference is enclosed once; with
    symbols, at up to `CERTIFY_POINTS` exact rational points drawn like the sampler's. Only a certified ball counts:
    a ball containing 0, an unsupported function, a cap or the clock leaves the verdict as it was. It can turn an
    unproved "numerically equal" into a refutation and never anything into equal or proved."""
    deadline = time.monotonic() + CERTIFY_SECONDS
    symbols = sorted(set().union(*(side.free_symbols for side in sides)), key=lambda t: t.name)
    rng = random.Random(20260101)  # noqa: S311 - deterministic probing, not cryptographic
    for other in sides[1:]:
        tried: set[tuple[str, ...]] = set()
        for _ in range(1 if not symbols else CERTIFY_POINTS * 2):
            if len(tried) >= (1 if not symbols else CERTIFY_POINTS):
                break
            point = _draw_all(symbols, rng, 3.5)
            key = tuple(str(point[t]) for t in symbols)
            if key in tried:
                continue
            tried.add(key)
            if time.monotonic() > deadline:
                return None
            try:
                found = certify_differs(
                    sides[0],
                    other,
                    {t.name: v for t, v in point.items()},
                    deadline=deadline,
                )
            except Exception:  # noqa: S112 - evidence only: any failure leaves the existing verdict
                continue
            if found.status == "certified" and found.excludes_zero:
                return sides[0], other, point, found
    return None


def _short(decimal_text: str | None) -> str:
    """The enclosure's midpoint to 8 significant digits, in scientific form (a 1e-300 value is not 300 zeros)."""
    if not decimal_text:
        return ""
    try:
        return format(Decimal(decimal_text), ".7e")
    except ArithmeticError:
        return decimal_text


def _certified_witness(
    lhs: sp.Expr, rhs: sp.Expr, point: dict[sp.Symbol, sp.Expr], found: CertifiedEnclosure
) -> IdentityCounterexample:
    return IdentityCounterexample(
        substitution={str(sym.name): str(to_latex(value)) for sym, value in point.items()},
        lhs_value=_value_latex(lhs, point, ""),
        rhs_value=_value_latex(rhs, point, ""),
        residual=_short(found.midpoint),
        probe="certified",
        certified=found,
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


_BIG_OPERATOR = re.compile(r"\\(?:sum|prod)(?![A-Za-z])")


def _check_indexed_identity(
    latex: str,
    assumptions: dict[str, list[str]],
    limits: Limits,
    sample_means: list[str],
) -> IdentityResult:
    """An equation with `\\sum` or `\\prod`: judged on EXPLICIT INSTANCES, never by sampling one number per symbol
    (`indexed/`). Agreement is `numerically_equal`, worded "checked for n = ...", never proved for every size; a
    disagreement confirmed at an explicit instance is `not_identity`, with the element values named `x_{1}`."""
    from .indexed.instantiate import instances, verify_equal_indexed
    from .indexed.means import resolve_sample_means, undeclared_means
    from .models import ExpressionInput
    from .ops import parse_expression

    sides = split_equation(latex)
    if sides is None:
        return IdentityResult(
            status=Status.PARSE_ERROR,
            input_latex=latex,
            message="Send one equation with a single `=`, for example `\\sin^2 x + \\cos^2 x = 1`.",
        )
    try:
        parsed = [
            parse_expression(
                ExpressionInput(input=side, format="latex", assumptions=assumptions),
                limits,
                allow_sums=True,
            )
            for side in sides
        ]
        parsed = resolve_sample_means(parsed, sample_means)
    except RangeNotProvable as exc:
        return IdentityResult(
            status=Status.CONDITIONS_NOT_SATISFIED, input_latex=latex, message=str(exc)
        )
    except LimitError as exc:
        return IdentityResult(status=Status.RESOURCE_LIMIT, input_latex=latex, message=str(exc))
    except UnsupportedInput as exc:
        return IdentityResult(status=Status.UNSUPPORTED, input_latex=latex, message=str(exc))
    except MinervaMathError as exc:
        return IdentityResult(
            status=Status.PARSE_ERROR,
            input_latex=latex,
            message=str(exc),
            diagnostic=diagnostic_of(exc),
        )
    base: dict[str, Any] = {
        "input_latex": latex,
        "lhs_latex": str(to_latex(parsed[0])),
        "rhs_latex": " = ".join(str(to_latex(p)) for p in parsed[1:]),
    }
    checked = [verify_equal_indexed(parsed[0], other) for other in parsed[1:]]
    if all(v.passed for v in checked):
        first = checked[0]
        return IdentityResult(
            status=Status.OK,
            verdict="numerically_equal",
            verification=Verification(
                numeric_points_checked=sum(v.instances_checked for v in checked),
                numeric_points_agreed=sum(v.instances_agreed for v in checked),
                symbolic_zero=False,
                passed=True,
                note=first.describe(),
            ),
            message=f"{first.describe()}. Evidence from explicit instances, not a proof for every size.",
            **base,
        )
    plain = undeclared_means(parsed, sample_means)
    plain_note = (
        " "
        + ", ".join(f"\\bar{{{n}}}" for n in plain)
        + " was read as an independent symbol, not a mean; "
        "if it is the sample mean, declare it in sample_means."
        if plain
        else ""
    )
    for other in parsed[1:]:
        if verify_equal_indexed(parsed[0], other).passed:
            continue
        try:
            built = instances(parsed[0], other)
        except MinervaMathError:  # an instance too large to build: not shown
            break
        for assignment, (a, b) in built:
            found = find_counterexample(a, b, budget=Budget(points=160, seconds=4.0)).counterexample
            if found is None:
                continue
            where = ", ".join(f"{k.name} = {v}" for k, v in assignment.items()) or "the instance"
            return IdentityResult(
                status=Status.OK,
                verdict="not_identity",
                counterexample=IdentityCounterexample(
                    substitution={
                        _element_name(sym.name): str(to_latex(value))
                        for sym, value in found.values.items()
                    },
                    lhs_value=_value_latex(a, found.values, found.value_a),
                    rhs_value=_value_latex(b, found.values, found.value_b),
                    residual=found.residual,
                    probe=str(found.probe),
                    certified=found.certified,
                ),
                message=(
                    f"Not an identity: the two sides differ for {where} (explicit expansion, data "
                    "x_{1}, x_{2}, ... independent; exact values, checked at 60 and 120 digits)."
                    + plain_note
                ),
                **base,
            )
        break
    return IdentityResult(
        status=Status.NOT_VERIFIED,
        message=(
            "The sides could not be shown equal on explicit instances, and no counterexample was confirmed "
            "(cancellation or a domain difference is possible), so it is not called true or false."
            + plain_note
        ),
        **base,
    )


def _hat_hint(latex: str) -> str:
    """How to say that a hat marks an estimator, when hats are the only reason the equation reads as vectors."""
    if not uses_vector_notation(latex) or uses_vector_notation(without_scalar_hats(latex)):
        return ""
    return (
        " A hat may be a unit vector or an operator. If it marks a number here, such as an estimate, declare that "
        'name with its sign in `assumptions` (`\\hat{\\sigma}` is `{"sigma_hat": ["positive"]}`, or `["real"]`) '
        "and call again."
    )


def _element_name(name: str) -> str:
    """`x__2` (element 2 of x in an explicit instance) as `x_{2}`; any other name unchanged."""
    base, sep, position = name.partition("__")
    return f"{base}_{{{position}}}" if sep else name


def check_identity(
    latex: str,
    assumptions: dict[str, list[str]],
    limits: Limits,
    matrices: list[str] | None = None,
    finite_domains: dict[str, list[Any]] | None = None,
    along: dict[str, Any] | None = None,
    sample_means: list[str] | None = None,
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
    if _BIG_OPERATOR.search(latex):
        clean_sums, _ = clean_assumptions(assumptions)
        return _check_indexed_identity(latex, clean_sums, limits, sample_means or [])
    clean, noncommutative = clean_assumptions(assumptions)
    hats = frozenset(n for n, declared in clean.items() if n.endswith("_hat") and declared)
    claim = ClaimChecker(
        clean, limits, frozenset(matrices or []) | noncommutative, scalar_hats=hats - noncommutative
    ).check(latex)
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
                "cannot settle it." + _hat_hint(latex)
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
            if not proved:
                refuted = _certified_refutation(parsed)
                if refuted is not None:
                    r_lhs, r_rhs, r_point, r_cert = refuted
                    return IdentityResult(
                        status=Status.OK,
                        verdict="not_identity",
                        verification=verifications[0],
                        counterexample=_certified_witness(r_lhs, r_rhs, r_point, r_cert),
                        message=_not_identity_message(certified=True),
                        **base,
                    )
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


def _not_identity_message(*, certified: bool = False) -> str:
    if certified:
        return (
            "Not an identity: the two sides differ at the point shown, and an interval enclosure of their "
            "difference at that exact point excludes 0 (the difference is tiny, below what sampling can see). "
            "The equation may still hold for some values; this says it does not hold for all."
        )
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
