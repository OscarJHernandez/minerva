"""Entry point of the `variation` operation: one call, one action, explicit statuses."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

import sympy as sp

from ..errors import (
    LimitError,
    MinervaMathError,
    ParseError,
    UnsupportedInput,
    diagnostic_of,
    refuse_value_for_euler,
)
from ..models import Limits, Status
from ..notation.models import InputCode
from .analysis import analyze
from .constraints import augment
from .models import Diagnostics, End, VariationInput, VariationReport
from .numeric_setup import MissingValues
from .setup import Problem, read_problem

if TYPE_CHECKING:
    from .firstvar import FirstVariationData
    from .verify import VariationForm

Handler = Callable[[Problem, VariationInput, float], VariationReport]


def _analyze(problem: Problem, data: VariationInput, deadline: float) -> VariationReport:
    analysis = analyze(problem)
    return VariationReport(
        status=Status.OK,
        action="analyze",
        analysis=analysis,
        message="Structure of the functional (no variation has been computed yet).",
    )


def _not_finite(expr: sp.Expr) -> bool:
    return bool(expr.has(sp.zoo, sp.nan, sp.oo, -sp.oo))


def _singular_fixed_ends(problem: Problem, derived: FirstVariationData) -> list[End]:
    """The numeric ends where a boundary coefficient is infinite and every perturbation it could multiply is fixed.

    Where one of them is not fixed the first variation has no value, and the check refuses it."""
    out: list[End] = []
    ends: tuple[tuple[End, sp.Expr], ...] = (("lower", problem.lower), ("upper", problem.upper))
    for end, bound in ends:
        at_end = {k: c for k, c in derived.coefficients.items() if k[0] == end and c != 0}
        if (
            bound.is_number
            and any(_not_finite(c) for c in at_end.values())
            and all(
                k in problem.conditions and problem.conditions[k].kind == "fixed" for k in at_end
            )
        ):
            out.append(end)
    return out


def _inside(
    problem: Problem, derived: FirstVariationData, ends: list[End]
) -> tuple[Problem, VariationForm]:
    """The same functional with its singular ends moved inside the interval, and the same derivation there."""
    from .firstvar import first_variation
    from .verify import VariationForm

    step = (problem.upper - problem.lower) / 8
    moved = replace(
        problem,
        lower=problem.lower + step if "lower" in ends else problem.lower,
        upper=problem.upper - step if "upper" in ends else problem.upper,
        conditions={},
    )
    there = first_variation(moved)
    if there.euler != derived.euler or any(
        there.coefficients[k] != c for k, c in derived.coefficients.items() if k[0] not in ends
    ):
        raise MinervaMathError(
            "the variation could not be compared with the one on a smaller interval"
        )
    return moved, VariationForm.of(there)


def _first(problem: Problem, data: VariationInput, deadline: float) -> VariationReport:
    from . import report as rep
    from .firstvar import first_variation
    from .integrals import judge_paths
    from .verify import (
        VariationForm,
        check_el_pointwise,
        check_first_variation,
        check_ibp_step,
        sympy_euler,
    )

    derived = first_variation(problem)
    form = VariationForm.of(derived)
    checked = problem
    singular = _singular_fixed_ends(problem, derived)
    if singular:
        checked, form = _inside(problem, derived, singular)
    check = check_first_variation(checked, form, deadline=deadline)
    pointwise = check_el_pointwise(checked, form.interior)
    stage_checks = [
        check_ibp_step(checked, derived.stages[k], derived.stages[k + 1])
        for k in range(len(derived.stages) - 1)
    ]
    crosscheck = sympy_euler(problem, form.interior)
    contradicted = (
        check.verdict == "failed"
        or not pointwise.passed
        or any(not c.passed for c in stage_checks)
        or crosscheck is False
    )
    if contradicted:
        return VariationReport(
            status=Status.NOT_VERIFIED,
            action="first",
            message="The derived first variation did not pass its independent numerical checks, "
            "so it is not shown.",
        )
    if not check.passed:  # inconclusive: nothing disagreed, but nothing could be decided either
        return VariationReport(
            status=Status.NOT_VERIFIED,
            action="first",
            message="The first variation could not be checked: the finite-difference comparison "
            "with the action was inconclusive on every interval tried (the integrand may be singular, "
            "not real or too large there). Nothing was contradicted and nothing is shown. "
            + (
                "The bounds you gave were kept: an interval farther from the points where the integrand is singular "
                "or not real can be checked"
                if problem.bounds_numeric
                else "Give bounds (for example 1 and 2) or assumptions such as 0 < a < b, and ask again"
            )
            + (
                "; `first_integrals` tests a path without the boundary terms."
                if data.paths
                else "."
            ),
        )
    notes: list[str] = []
    for end in singular:
        notes.append(
            f"The integrand is singular at the {end} end, where every perturbation is fixed: its boundary term is not "
            "finite and is left out, and the formula was checked with that end moved inside the interval. It holds "
            "for variations that vanish near that end."
        )
    along = judge_paths(problem, data, derived, [], deadline, notes)
    first = rep.build(problem, derived, check, pointwise, stage_checks, crosscheck)
    return VariationReport(
        status=Status.OK,
        action="first",
        analysis=analyze(problem),
        first=first,
        along=along,
        notes=notes,
        message="First variation derived; every integration by parts is listed and nothing is dropped.",
        diagnostics=Diagnostics(stages=len(derived.stages)),
    )


def _evaluate(problem: Problem, data: VariationInput, deadline: float) -> VariationReport:
    from .action import evaluate

    return evaluate(problem, data, deadline)


def _verify(problem: Problem, data: VariationInput, deadline: float) -> VariationReport:
    from .userverify import verify

    return verify(problem, data, deadline)


def _solve(problem: Problem, data: VariationInput, deadline: float) -> VariationReport:
    from .stationary import solve

    return solve(problem, data, deadline)


def _second(problem: Problem, data: VariationInput, deadline: float) -> VariationReport:
    from .secondrun import second

    return second(problem, data, deadline)


def _first_integrals(problem: Problem, data: VariationInput, deadline: float) -> VariationReport:
    from .integrals import first_integrals

    return first_integrals(problem, data, deadline)


HANDLERS: dict[str, Handler] = {
    "first_integrals": _first_integrals,
    "analyze": _analyze,
    "first": _first,
    "evaluate": _evaluate,
    "verify": _verify,
    "second": _second,
    "solve": _solve,
}


def variation(data: VariationInput, limits: Limits) -> VariationReport:
    started = time.monotonic()
    deadline = started + 0.8 * limits.timeout_seconds
    report: VariationReport
    problem: Problem | None = None
    try:
        refuse_value_for_euler(data.values)
        data, constraints, _ = augment(data, limits)
        problem = read_problem(data, limits)
        if constraints is not None:
            problem.multipliers = tuple(c.multiplier for c in constraints.constraints)
        handler = HANDLERS.get(data.action)
        if handler is None:
            raise UnsupportedInput(f"the action {data.action!r} is not available yet")
        report = handler(problem, data, deadline)
        if report.analysis is None:
            report.analysis = analyze(problem)  # structure and next steps accompany every result
        report.diagnostics.functions = problem.jets.count
        report.diagnostics.highest_order = max(problem.jets.orders)
        if constraints is not None:
            constraints.augmented_latex = problem.latex(problem.lagrangian)
            report.constraints = constraints
            if report.along:
                report.notes.append(
                    "With the constraints the paths are judged for the augmented integrand and the multiplier you "
                    "gave; whether a path satisfies the constraint itself is not checked here."
                )
    except MissingValues as exc:
        report = VariationReport(
            status=Status.CONDITIONS_NOT_SATISFIED, action=data.action, message=str(exc)
        )
    except ParseError as exc:
        report = VariationReport(
            status=Status.PARSE_ERROR,
            action=data.action,
            message=str(exc),
            reason=getattr(exc, "reason", None),
            diagnostic=diagnostic_of(exc, "values")
            if exc.code == InputCode.RESERVED_NAME
            else None,
        )
    except UnsupportedInput as exc:
        report = VariationReport(
            status=Status.UNSUPPORTED,
            action=data.action,
            message=str(exc),
            reason=getattr(exc, "reason", None),
        )
    except LimitError as exc:
        report = VariationReport(status=Status.RESOURCE_LIMIT, action=data.action, message=str(exc))
    except MinervaMathError as exc:  # any other user-facing error
        report = VariationReport(status=Status.NOT_VERIFIED, action=data.action, message=str(exc))
    if problem is not None:
        try:
            report.input_latex = problem.latex(problem.lagrangian)
        except Exception:  # printing only; the result does not depend on it
            report.input_latex = None
    report.duration_ms = (time.monotonic() - started) * 1000
    report.diagnostics.duration_ms = report.duration_ms
    return report
