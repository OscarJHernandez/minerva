"""Reversible canonical paths for a finite spectrum whose gaps share one scale."""

from collections.abc import Callable
from functools import partial
from typing import Any

import sympy as sp

from ..distributions.models import Condition
from ..latexprint import to_latex
from .canonical import (
    REPORTED_LEVELS,
    Canonical,
    compare,
    level_probability_rows,
    make_quantity,
    numeric_checks_base,
    partition_steps,
    probability_checks,
)
from .models import LevelProbability, StatCheck, StatQuantity, StatStep
from .oracle import Oracle, Point, sample_points
from .setup import Problem, Refusal


def _validated_scale(problem: Problem) -> sp.Symbol:
    requested = problem.request.energy_scale
    scale = problem.parse(requested) if requested else None
    if not isinstance(scale, sp.Symbol) or scale not in problem.params:
        raise Refusal("assumptions_insufficient", "declare energy_scale as one of the parameters")
    if scale.is_positive is not True or scale.is_integer is True:
        raise Refusal(
            "assumptions_insufficient", "the energy scale must be a positive continuous parameter"
        )
    if any(scale in degeneracy.free_symbols for degeneracy in problem.degeneracies):
        raise Refusal("unsupported_system", "degeneracies must be independent of the energy scale")
    reference = problem.energies[0]
    gaps = [sp.expand(energy - reference) for energy in problem.energies]
    slopes = [gap.coeff(scale) for gap in gaps]
    if any(
        scale in slope.free_symbols or sp.expand(gap - scale * slope) != 0
        for gap, slope in zip(gaps, slopes, strict=True)
    ):
        raise Refusal(
            "unsupported_system",
            "each level gap must be proportional to the scale with no residual offset",
        )
    zero_reference = reference.subs(scale, 0)
    if zero_reference.is_real is not True or zero_reference.is_finite is not True:
        raise Refusal("unsupported_system", "the common energy offset must be finite at zero scale")
    if not any(slope.is_zero is False for slope in slopes):
        raise Refusal("assumptions_insufficient", "at least two energy slopes must provably differ")
    return scale


def _halved(point: Point, problem: Problem, scale: sp.Symbol) -> Point:
    return {
        **point,
        scale: point[scale] / 2,
        problem.beta: point[problem.beta] * 2,
        problem.T: point[problem.T] / 2,
    }


def _shifted_check(
    name: str,
    points: list[Point],
    formula: Callable[[Point], Any],
    oracle: Callable[[Point], Any],
    shift: Callable[[Point], Point],
    detail: str,
    tolerance: Any,
) -> StatCheck:
    return compare(
        "enumeration", name, points, formula, lambda point: oracle(shift(point)), detail, tolerance
    )


def analyze_scale(
    problem: Problem,
) -> tuple[list[StatStep], list[StatQuantity], list[Condition], list[LevelProbability], list[str]]:
    if problem.kind != "levels" or not 2 <= len(problem.energies) <= REPORTED_LEVELS:
        raise Refusal("unsupported_system", "use two to eight explicit canonical levels")
    scale = _validated_scale(problem)
    canon = Canonical(problem)
    oracle = Oracle(problem)
    points = sample_points(problem)
    checks = numeric_checks_base(canon, oracle, ("S",), points)
    entropy = canon.base["S"]
    derivative = -problem.k_B * problem.beta**2 * canon.base["Var_E"] / scale
    checks["S"].append(
        compare(
            "finite_difference",
            "entropy slope at fixed temperature",
            points,
            lambda p: oracle.eval_expr(canon.shown(derivative), p),
            lambda p: oracle.derivative_of("S", p, scale.name, 1),
            "differentiate the enumerated Gibbs entropy at fixed temperature",
            oracle.diff_tol,
        )
    )
    s_latex = to_latex(scale)
    fixed = [p.name for p in problem.params if p != scale]
    total_degeneracy = sum(problem.degeneracies, sp.S.Zero)
    zero_entropy = problem.k_B * sp.log(total_degeneracy)

    def halve(pt: Point) -> Point:
        return _halved(pt, problem, scale)

    def zero(pt: Point) -> Point:
        return {**pt, scale: 0}

    def entropy_value(pt: Point) -> Any:
        return oracle.quantity("S", pt)

    shift_checks = [
        _shifted_check(
            "fixed-entropy scaling",
            points,
            entropy_value,
            entropy_value,
            halve,
            "independently enumerate before and after halving the scale and the temperature together",
            oracle.tol,
        )
    ]
    zero_checks = [
        _shifted_check(
            "zero scale entropy at fixed positive temperature",
            points,
            lambda p: oracle.eval_expr(zero_entropy, p),
            entropy_value,
            zero,
            "enumerate the spectrum at zero scale and fixed positive temperature",
            oracle.tol,
        )
    ]

    def probability(i: int, pt: Point) -> Any:
        return oracle.probabilities(pt)[i]

    rows = level_probability_rows(canon)
    probability_evidence = probability_checks(canon, oracle, points)
    rows_with_limits = []
    for i, (row, g) in enumerate(zip(rows, problem.degeneracies, strict=True)):
        limit = g / total_degeneracy
        rows_with_limits.append(
            row.model_copy(update={"fixed_temperature_zero_scale_latex": to_latex(limit)})
        )
        shift_checks.append(
            _shifted_check(
                f"fixed-entropy P_{i + 1}",
                points,
                partial(probability, i),
                partial(probability, i),
                halve,
                "compare this level on the common reduced-scale path",
                oracle.tol,
            )
        )
        zero_checks.append(
            _shifted_check(
                f"fixed-temperature zero-scale P_{i + 1}",
                points,
                partial(oracle.eval_expr, limit),
                partial(probability, i),
                zero,
                "enumerate this level at zero scale and fixed positive temperature",
                oracle.tol,
            )
        )
    ratio_latex = (
        rf"\frac{{T_f}}{{T_i}} = \frac{{\left({s_latex}\right)_f}}{{\left({s_latex}\right)_i}}"
    )
    probabilities = r",\quad ".join(rf"P_{{{row.level}}} = {row.probability_latex}" for row in rows)
    quantities = [
        make_quantity(
            canon,
            "S",
            entropy,
            title="Entropy per system",
            route="Gibbs entropy",
            held_fixed=[],
            checks=checks["S"],
        ),
        StatQuantity(
            name="probabilities",
            title="Canonical level probabilities",
            latex=probabilities,
            text="The checked probabilities of the given energy levels are listed separately.",
            checks=probability_evidence,
        ),
        StatQuantity(
            name="fixed_entropy_scale_ratio",
            title="Temperature ratio at fixed entropy",
            latex=ratio_latex,
            text=f"T_f/T_i = {scale.name}_f/{scale.name}_i, with each level population constant",
            held_fixed=fixed,
            checks=shift_checks,
        ),
        make_quantity(
            canon,
            "fixed_temperature_zero_scale_entropy",
            zero_entropy,
            title="Entropy per system at zero scale and fixed positive temperature",
            route="equal microstate weights at the common energy",
            held_fixed=[problem.display_var.name, *fixed],
            checks=zero_checks,
        ),
    ]
    conditions = [
        Condition(
            latex=rf"{s_latex}>0,\quad T>0",
            how="Positive scale and positive temperature along each equilibrium path; other parameters and degeneracies are fixed.",
            established=True,
        )
    ]
    notes = [
        f"Write E_i = C + {scale.name} a_i with a common energy offset C. The offset cancels from the "
        f"Gibbs probabilities. Entropy depends on x = {scale.name}/(k_B T) through "
        "S/k_B = log(sum_i g_i exp(-x a_i)) + x sum_i P_i a_i.",
        "The derivative of S/k_B (entropy divided by k_B) with respect to x is -x Var(a). "
        "At positive x every weight is positive and at least two slopes are unequal under the input "
        "assumptions, so the derivative is strictly negative. Fixed entropy "
        "therefore fixes x and all microstate and level populations on this reversible equilibrium path.",
        "In reversible isothermal preparation, increasing the scale lowers spin entropy and rejects heat "
        "to the bath. During the reversible isolated sweep there is no heat exchange, and changing the "
        "scale can still exchange work. The entropy per system adds over a fixed number of independent systems.",
        "At fixed positive temperature, zero scale gives equal probabilities per microstate and probabilities "
        "proportional to degeneracy per level. Along the fixed-entropy path the nonzero-scale populations "
        "instead stay at their initial values as both scale and temperature approach zero. A finite positive "
        "initial scale and temperature give different populations from the fixed-temperature zero-scale limit "
        "for every positive bath temperature. The joint limit depends on the path; the finite-spectrum checks "
        "do not establish an equilibrium sample at zero temperature or any real refrigerant's cooling limit.",
    ]
    return partition_steps(problem, canon), quantities, conditions, rows_with_limits, notes
