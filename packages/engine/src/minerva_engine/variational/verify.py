"""Independent checks of a first variation. Candidates are plain data, so tests can forge them.

The deciding leg uses only the original integrand: for a polynomial path `x` and polynomial
perturbations `η` it compares the finite-difference directional derivative of the *action*,

    (S[x + hη] - S[x - hη]) / 2h,

with the claimed value `∫ Σ EL_i η_i dt + Σ c_{end,i,j} η_i^(j)(end)`. Perturbations that vanish
together with their lower derivatives at both ends isolate the Euler-Lagrange expressions;
perturbations that do not vanish test every boundary coefficient. Polynomial arithmetic gives the
path derivatives exactly, so neither the symbolic total derivative nor `sp.diff` of a path enters.

Weaker legs are reported separately and never decide: a pointwise evaluation of the Euler-Lagrange
expression with numerical differentiation (`check_el_pointwise`), each integration-by-parts step
(`check_ibp_step`), and SymPy's own `euler_equations` (`sympy_euler`).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import mpmath as mp
import sympy as sp
from sympy.calculus.euler import euler_equations

from ..errors import LimitError, ParseError, UnsupportedInput
from . import polypath
from .firstvar import FirstVariationData, Stage
from .jets import apply_standins
from .models import End
from .numerics import JetField, Numerics, Poly, ShiftedField
from .quadrature import (
    FDTable,
    Integral,
    PanelsExhausted,
    adaptive_gauss,
    fd_table,
    integrate,
    integrate_breaks,
)
from .setup import Problem

STEPS = (mp.mpf("1e-3"), mp.mpf("5e-4"), mp.mpf("2.5e-4"))


@dataclass(frozen=True)
class VariationForm:
    """What is claimed: EL_i per function and the coefficient of each end perturbation in δS."""

    interior: tuple[sp.Expr, ...]
    boundary: Mapping[tuple[End, int, int], sp.Expr]

    @staticmethod
    def of(data: FirstVariationData) -> VariationForm:
        return VariationForm(tuple(data.euler), dict(data.coefficients))


@dataclass
class Comparison:
    kind: str  # "bubble" | "generic"
    function: int | None
    analytic: Any
    scale: mp.mpf
    table: FDTable
    quadrature_error: mp.mpf


@dataclass
class VariationCheck:
    verdict: Literal["passed", "failed", "inconclusive"]
    comparisons: list[Comparison] = field(default_factory=list)
    seed: int = 0
    note: str = ""

    @property
    def passed(self) -> bool:
        return self.verdict == "passed"

    @property
    def points_checked(self) -> int:
        return len(self.comparisons)

    @property
    def points_agreed(self) -> int:
        return sum(1 for c in self.comparisons if c.table.verdict == "agree")

    @property
    def worst_rel_error(self) -> mp.mpf:
        return max((c.table.rows[-1].rel_error for c in self.comparisons), default=mp.mpf(0))


def perturbation(
    num: Numerics, kind: str, *, function: int | None = None, degree: int | None = None
) -> Poly:
    jets = num.jets
    top = max(jets.orders)
    degree = degree if degree is not None else 2 * top + 3
    coefficients: list[polypath.Coeffs] = []
    for i in range(jets.count):
        if function is not None and i != function:
            coefficients.append([mp.mpf(0)] * (degree + 1))
            continue
        vanishing = (
            [(end, j) for end in ("lower", "upper") for j in range(jets.orders[i])]
            if kind == "bubble"
            else []
        )
        coefficients.append(polypath.admissible(num.rng, degree, num.lower, num.upper, vanishing))
    return Poly(coefficients)


# Where symbolic bounds are drawn, in the order tried. A sampled interval can straddle a singularity
# or a branch point of the integrand (1/sqrt(y) at y = 0): every finite-difference comparison is then
# inconclusive, which says nothing about the claimed variation. The ladder moves to an interval
# entirely above or below zero, then reseeds; the user's own numbers are never replaced.
INTERVAL_LADDER: tuple[tuple[str, int], ...] = (
    ("sampled", 0),
    ("positive", 0),
    ("negative", 0),
    ("positive", 1),
    ("negative", 1),
    ("sampled", 1),
    ("sampled", 2),
)
REGULAR_QUADRATURE = mp.mpf("1e-14")  # error of the action's quadrature, relative to 1 + |action|


def regular_numerics(problem: Problem, seed: int) -> Numerics:
    """`Numerics` at an interval where the action's two quadrature rules agree to round-off.

    Every numerical leg of the verification (first and second variation, pointwise Euler-Lagrange,
    integration-by-parts steps) builds its sample setting here, so they cannot disagree about where the
    integrand is regular. With numeric bounds (the user's) there is one setting and it is kept as is.
    If no rung of the ladder is regular the first is returned and the comparison stays inconclusive.
    """
    if problem.bounds_numeric:
        return Numerics(problem, seed)
    first: Numerics | None = None
    for kind, offset in INTERVAL_LADDER:
        try:
            num = Numerics(problem, seed + offset, interval=kind)
        except (
            ParseError
        ):  # no such interval for these assumptions (a parameter declared positive...)
            continue
        first = first or num
        path = num.field(num.random_path(2 * max(num.jets.orders) + 2))
        try:
            value, error = action_value(num, path)
        except (ArithmeticError, ValueError, LimitError, ParseError):
            continue
        if mp.isfinite(abs(value)) and error <= REGULAR_QUADRATURE * (1 + abs(value)):
            return num
    return first or Numerics(problem, seed)


OFFSETS = (0.0, 3.0, -3.0)  # a path near zero, then one entirely above and one entirely below it


def regular_path(
    num: Numerics, offset: float | None = None, *, accuracy: mp.mpf = REGULAR_QUADRATURE
) -> JetField:
    """A random path along which the integrand is regular on the interval of `num`.

    The user's numeric bounds are never replaced, so a path that crosses zero makes `1/sqrt(y)` singular there and
    every comparison inconclusive; the same path moved off zero (`OFFSETS`) tests the same claim. An `offset` given
    by the caller is used as it is, and if none is regular the first path stays (and stays inconclusive).
    """
    base = num.random_path(2 * max(num.jets.orders) + 2, offset=offset or 0.0)
    first = num.field(base)
    if offset is not None:
        return first
    for shift in OFFSETS:
        path = num.field(num.moved(base, shift)) if shift else first
        try:
            value, error = action_value(num, path)
        except (ArithmeticError, ValueError, LimitError, ParseError):
            continue
        if mp.isfinite(abs(value)) and error <= accuracy * (1 + abs(value)):
            return path
    return first


def quadrature_error(problem: Problem, offset: float, seed: int = 20260301) -> mp.mpf | None:
    """The relative quadrature error of the action on the path `check_first_variation` uses at this offset, None
    where the action is not regular. Errors below what any comparison notices are reported as equal."""
    num = regular_numerics(problem, seed)
    try:
        value, error = action_value(num, regular_path(num, offset))
    except (ArithmeticError, ValueError, LimitError, ParseError):
        return None
    relative = error / (1 + abs(value))
    if not mp.isfinite(relative) or relative > REGULAR_QUADRATURE:
        return None
    return max(relative, mp.mpf("1e-22"))


MOST_PANELS = 200  # of an integral over the user's own interval


def _integral(num: Numerics, f: Callable[[mp.mpf], Any]) -> Integral:
    """`f` over the interval of `num`. The user's numeric bounds are never moved, so where the few equal panels do not
    resolve the integrand (a singularity just outside the interval) the panels are halved where the rules disagree."""
    plain = integrate(f, num.lower, num.upper, fast=True)
    if not num.problem.bounds_numeric or plain.error <= REGULAR_QUADRATURE * (1 + abs(plain.value)):
        return plain
    count = 0

    def tick() -> None:
        nonlocal count
        count += 1
        if count > MOST_PANELS:
            raise PanelsExhausted

    try:
        fine = adaptive_gauss(
            f, num.lower, num.upper, REGULAR_QUADRATURE / 100, orders=(16, 24), start=4, tick=tick
        )
    except PanelsExhausted:
        return plain
    return min(plain, fine, key=lambda r: r.error)


def action_value(
    num: Numerics, path: JetField, breaks: list[mp.mpf] | None = None
) -> tuple[Any, mp.mpf]:
    """S[path] = ∫ L dt + G_upper(b) + G_lower(a) by two agreeing Gauss-Legendre rules."""
    problem = num.problem
    lagrangian = num.compile(problem.lagrangian)

    def integrand(s: mp.mpf) -> Any:
        return lagrangian(num.jet_values(s, path))

    integral = (
        integrate_breaks(integrand, breaks) if breaks is not None else _integral(num, integrand)
    )
    total = integral.value
    for term, point in ((problem.lower_term, num.lower), (problem.upper_term, num.upper)):
        if term != 0:
            total += num.compile(term)(num.jet_values(point, path))
    return total, integral.error


def claimed_variation(
    num: Numerics, candidate: VariationForm, path: JetField, eta: JetField
) -> tuple[Any, mp.mpf, mp.mpf]:
    """∫ Σ EL_i η_i dt + Σ c η^(j)(end): (value, scale = sum of absolute sizes, quadrature error)."""
    jets = num.jets
    euler = [num.compile(e) for e in candidate.interior]

    def terms(s: mp.mpf) -> tuple[Any, mp.mpf]:
        values = num.jet_values(s, path, eta)
        total: Any = mp.mpf(0)
        size = mp.mpf(0)
        for i, fn in enumerate(euler):
            piece = fn(values) * values[jets.eta[i][0]]
            total += piece
            size += abs(piece)
        return total, size

    integral = _integral(num, lambda s: terms(s)[0])
    scale = integrate(lambda s: terms(s)[1], num.lower, num.upper, fast=True).value
    value = integral.value
    for (end, i, j), coefficient in candidate.boundary.items():
        point = num.lower if end == "lower" else num.upper
        if coefficient.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
            raise UnsupportedInput(
                f"the boundary term at the {end} end is not finite: the integrand is singular at that bound, so the "
                "first variation has no value there (`first_integrals` needs no boundary term)"
            )
        values = num.jet_values(point, path, eta)
        piece = num.compile(coefficient)(values) * values[jets.eta[i][j]]
        value += piece
        scale += abs(piece)
    return value, mp.mpf(scale), integral.error


Claim = Callable[[JetField, JetField], tuple[Any, mp.mpf, mp.mpf]]


def _integrated_claim(num: Numerics, candidate: VariationForm) -> Claim:
    return lambda path, eta: claimed_variation(num, candidate, path, eta)


@dataclass(frozen=True)
class Trial:
    """A path perturbation to test: its kind, the function it moves (None: all) and the field."""

    kind: str
    function: int | None
    eta: JetField
    label: str = ""
    admissible: bool | None = None


def compare_first_variation(
    num: Numerics,
    candidate: VariationForm,
    path: JetField,
    trials: list[Trial],
    *,
    seed: int = 0,
    deadline: float | None = None,
    steps: tuple[mp.mpf, ...] = STEPS,
    claim: Claim | None = None,
    breaks: list[mp.mpf] | None = None,
) -> VariationCheck:
    """For each trial: finite differences of S[path + e eta] against the claimed first variation."""
    result = VariationCheck("passed", seed=seed)
    verdicts: list[str] = []
    floor = mp.mpf("1e-12") * (1 + abs(action_value(num, path, breaks)[0]))
    for trial in trials:
        if deadline is not None and time.monotonic() > deadline:
            raise LimitError("the verification ran out of time")
        analytic, scale, quad_error = (claim or _integrated_claim(num, candidate))(path, trial.eta)
        errors: list[mp.mpf] = [quad_error]

        def action(e: mp.mpf, eta: JetField = trial.eta, errors: list[mp.mpf] = errors) -> Any:
            value, err = action_value(num, ShiftedField(path, eta, e), breaks)
            errors.append(err)
            return value

        table = fd_table(action, analytic, scale, steps, order=1, noise=max(errors), floor=floor)
        result.comparisons.append(
            Comparison(trial.kind, trial.function, analytic, scale, table, max(errors))
        )
        verdicts.append(table.verdict)
    if "disagree" in verdicts:
        result.verdict = "failed"
    elif any(v != "agree" for v in verdicts):
        result.verdict, result.note = (
            "inconclusive",
            "a finite-difference comparison was inconclusive",
        )
    return result


def check_first_variation(
    problem: Problem,
    candidate: VariationForm,
    *,
    seed: int = 20260301,
    deadline: float | None = None,
    comparisons: int = 4,
    offset: float | None = None,
) -> VariationCheck:
    """Compare a claimed first variation with finite differences of the action itself.

    `offset` moves the random path off zero (`regular_path` chooses it when it is not given).
    """
    num = regular_numerics(problem, seed)
    jets = num.jets
    path = regular_path(num, offset)
    plan: list[tuple[str, int | None]] = [("bubble", None), ("generic", None)]
    plan += [("bubble", None), ("generic", None)][: max(0, comparisons - 2)]
    if jets.count > 1:
        plan += [("bubble", i) for i in range(jets.count)]
    trials = [
        Trial(kind, function, num.field(perturbation(num, kind, function=function)))
        for kind, function in plan
    ]
    return compare_first_variation(num, candidate, path, trials, seed=seed, deadline=deadline)


# -- weaker legs ---------------------------------------------------------------------------------
@dataclass
class PointwiseCheck:
    passed: bool
    points: int
    worst_rel_error: float


def check_el_pointwise(
    problem: Problem, interior: tuple[sp.Expr, ...], *, seed: int = 20260302, points: int = 4
) -> PointwiseCheck:
    """EL_i against Σ(-1)^k d^k/ds^k [∂L/∂u^(k)] with the outer derivative taken numerically.

    The partial derivatives are SymPy's, the total derivative is numerical: this catches `∂` used
    where `D` was meant, but it does not check the theory, so it never decides.
    """
    num = regular_numerics(problem, seed)
    jets = num.jets
    path = num.field(num.random_path(2 * max(jets.orders) + 2))
    worst = 0.0
    with mp.workdps(60):
        for _ in range(points):
            s0 = num.lower + (num.upper - num.lower) * mp.mpf(num.rng.uniform(0.2, 0.8))
            for i, claimed in enumerate(interior):
                reference: Any = mp.mpf(0)
                for k in range(jets.orders[i] + 1):
                    partial = num.compile(jets.partial(problem.lagrangian, i, k))

                    def g(s: mp.mpf, partial: Any = partial) -> Any:
                        return partial(num.jet_values(s, path))

                    reference += (-1) ** k * (mp.diff(g, s0, k) if k else g(s0))
                value = num.compile(claimed)(num.jet_values(s0, path))
                scale = max(abs(reference), abs(value), mp.mpf(1))
                worst = max(worst, float(abs(value - reference) / scale))
    return PointwiseCheck(worst < 1e-12, points * len(interior), worst)


@dataclass
class StageCheck:
    index: int
    passed: bool
    worst_rel_error: float


def check_ibp_step(
    problem: Problem, before: Stage, after: Stage, *, seed: int = 20260303, points: int = 3
) -> StageCheck:
    """`before.interior - after.interior = d/ds (after.boundary - before.boundary)` at sample points.

    The derivative on the right is numerical, on polynomial paths and perturbations.
    """
    num = regular_numerics(problem, seed)
    jets = num.jets
    path = num.field(num.random_path(2 * max(jets.orders) + 2))
    eta = num.field(perturbation(num, "generic"))
    flux = num.compile(after.boundary - before.boundary)
    drop = num.compile(before.interior - after.interior)
    worst = 0.0
    with mp.workdps(50):
        for _ in range(points):
            s0 = num.lower + (num.upper - num.lower) * mp.mpf(num.rng.uniform(0.2, 0.8))
            numeric = mp.diff(lambda s: flux(num.jet_values(s, path, eta)), s0)
            direct = drop(num.jet_values(s0, path, eta))
            scale = max(abs(numeric), abs(direct), mp.mpf(1))
            worst = max(worst, float(abs(numeric - direct) / scale))
    return StageCheck(after.index, worst < 1e-12, worst)


def sympy_euler(problem: Problem, interior: tuple[sp.Expr, ...]) -> bool | None:
    """SymPy's `euler_equations` on a function-of-t copy; None when the comparison cannot be made."""
    jets = problem.jets
    try:
        t = jets.variable
        functions = [sp.Function(name)(t) for name in jets.names]
        mapping: dict[sp.Symbol, sp.Expr] = {}
        for i in range(jets.count):
            for k in range(jets.depth + 1):
                mapping[jets.u[i][k]] = (
                    functions[i] if k == 0 else sp.Derivative(functions[i], (t, k))
                )
        replacements = standins(problem.lagrangian)
        explicit = apply_standins(problem.lagrangian, replacements)
        theirs = euler_equations(explicit.xreplace(mapping), functions, t)
        ordered = [
            (mapping[jets.u[i][k]], jets.u[i][k])
            for k in range(jets.depth, -1, -1)
            for i in range(jets.count)
        ]
        for eq, mine in zip(theirs, interior, strict=True):
            lhs = eq.lhs.doit()
            for source, target in ordered:
                lhs = lhs.xreplace({source: target})
            difference = sp.simplify(lhs - apply_standins(mine, replacements))
            if difference != 0:
                return False
        return True
    except (TypeError, ValueError, NotImplementedError, AttributeError, RecursionError):
        return None


def standins(expr: sp.Expr) -> dict[Any, sp.Lambda]:
    import random

    from .jets import standins as make

    return make(expr, random.Random(7), 4)  # noqa: S311 - deterministic stand-ins
