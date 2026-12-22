"""Poincare-Lindstedt: expand the frequency as well, so that no term grows with time.

One autonomous second-order equation whose zeroth order is an undamped linear oscillator. With tau = omega t each
order is an oscillator driven by the lower orders; a cos(tau) or sin(tau) part of the drive is resonant and would
grow, so both must vanish. These *solvability conditions* fix omega_k and, when the equation is not conservative,
the amplitude: a limit cycle, or no periodic motion at all.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import mpmath as mp
import sympy as sp

from ..latexprint import to_latex
from ..models import Status
from ..ode.reading import _display
from ..ode.verification import Unevaluable, _lambdify, _parameter_values
from .algebra import ExpPoly, Field, NotClosed, read, square_root
from .hierarchy import Hierarchy, Initial, Original, Refused, Setup, add_parameters, expand


@dataclass
class Condition:
    """`expression` = 0, the coefficient of cos(tau) or sin(tau) in the drive at order k."""

    order: int
    kind: str  # "cos" or "sin"
    expression: sp.Expr
    terms: list[ExpPoly]  # x_0 ... x_{k-1} and omega_0 ... omega_{k-1} as they were known then
    omegas: list[Any]
    result: str | None = None  # what it fixes, in LaTeX


@dataclass
class Periodic:
    tau: sp.Symbol
    hierarchy: Hierarchy
    terms: list[sp.Expr]
    omegas: list[sp.Expr]
    conditions: list[Condition]
    amplitude: sp.Expr | None  # fixed by the conditions (a limit cycle); None when it is free
    free_amplitude: sp.Symbol | None  # named by Minerva because no initial value was given
    extra: int = 0  # orders computed beyond the requested one to fix the last amplitude
    exists: bool = True


def _amplitude_symbols(s: Setup, count: int) -> list[sp.Symbol]:
    taken = {p.name for p in s.problem.parameters} | set(s.problem.unknowns)
    head = next(c for c in ("a", "b", "c", "q") if not any(n.partition("_")[0] == c for n in taken))
    return [sp.Symbol(f"{head}_{k}", real=True) for k in range(count)]


def _linear_oscillator(s: Setup, h: Hierarchy) -> tuple[sp.Expr, sp.Expr]:
    """m, k with m x_0'' + k x_0 the left side of the zeroth order (in t, before the time is strained)."""
    problem = s.problem
    u = problem.unknowns[0]
    left = h.left[0][0]
    x0, x1, x2 = (h.x[(u, 0, j)] for j in range(3))
    m, c, k = sp.diff(left, x2), sp.diff(left, x1), sp.diff(left, x0)
    unknown = {x0, x1, x2, problem.variable}
    constant = h.right[0][0]
    linear = not any(q.free_symbols & unknown for q in (m, c, k))
    if linear and constant != 0 and k != 0 and not constant.free_symbols & unknown:
        rest = to_latex(sp.simplify(constant / k))
        name = _display(u, 0)
        raise Refused(
            Status.UNSUPPORTED,
            f"The zeroth order oscillates about ${name} = {rest}$, not about zero. Shift the unknown, "
            f"${name} = {rest} + v$, and send the equation for $v$: its zeroth order is then a free oscillation about "
            "zero, which the frequency expansion needs.",
        )
    if not linear or constant != 0:
        raise Refused(
            Status.UNSUPPORTED,
            "The frequency expansion needs a zeroth order m x'' + k x = 0 with constant m and k, measured from "
            "the equilibrium.",
        )
    if sp.simplify(c) != 0:
        raise Refused(
            Status.UNSUPPORTED,
            "The zeroth order is already damped, so it has no periodic motion to expand about.",
        )
    if sp.simplify(k) == 0 or (k / m).is_negative:
        raise Refused(
            Status.UNSUPPORTED,
            "The zeroth order does not oscillate, so there is no frequency to expand.",
        )
    return m, k


def period(s: Setup, h: Hierarchy, omega: sp.Expr) -> sp.Expr:
    """One period of the zeroth order in the strained time, 2 pi if omega_0 is its natural frequency.

    Some write tau = t (1 + eps omega_1 + ...) and keep the natural frequency in the terms: the period follows
    from their omega_0. A nonlinear zeroth order has no period of its own here: tau is then a phase.
    """
    u = s.problem.unknowns[0]
    left = h.left[0][0]
    m, k = (sp.diff(left, h.x[(u, 0, j)]) for j in (2, 0))
    assert h.omega is not None  # noqa: S101 - set by the caller, for the type checker
    if k == 0 or (m.free_symbols | k.free_symbols) & set(h.x.values()):
        return 2 * sp.pi
    return 2 * sp.pi * sp.sqrt(sp.simplify((m / k).xreplace({h.omega[0]: omega})))


def check_scope(s: Setup) -> None:
    problem = s.problem
    if len(problem.unknowns) != 1 or problem.orders[problem.unknowns[0]] != 2:
        raise Refused(
            Status.UNSUPPORTED,
            "The frequency expansion (Poincare-Lindstedt) is for one second-order equation. Use the regular "
            "expansion for several unknowns.",
        )
    if any(problem.variable in r.free_symbols for r in problem.residuals):
        raise Refused(
            Status.UNSUPPORTED,
            "The equation depends on the time explicitly (a driven oscillator), and its response has the "
            "frequency of the drive. The frequency expansion is for free motion; use the regular expansion.",
        )


class _NoCycle(Exception):
    def __init__(self, conditions: list[Condition]) -> None:
        super().__init__()
        self.conditions = conditions


class _NotConservative(Exception):
    """A sine condition does not hold for the given amplitude: the amplitude is not free."""


def _drive(
    field_: Field, h: Hierarchy, k: int, terms: list[ExpPoly], u: str, omega_values: list[Any]
) -> ExpPoly:
    known: dict[sp.Symbol, ExpPoly] = {}
    for m in range(k):
        function = terms[m]
        for j in range(3):
            known[h.x[(u, m, j)]] = function
            function = function.diff()
    assert h.omega is not None  # noqa: S101 - set by the caller, for the type checker
    zero = field_.key(field_.zero)
    for m, value in enumerate(omega_values):
        known[h.omega[m]] = ExpPoly(field_, {(zero, 0): value})
    return read(h.right[k][0], field_, known)


def _resonant(field_: Field, drive: ExpPoly) -> tuple[Any, Any]:
    up, down = field_.key(field_.i), field_.key(-field_.i)
    plus = drive.terms.get((up, 0), field_.zero)
    minus = drive.terms.get((down, 0), field_.zero)
    return field_.reduce(plus + minus), field_.reduce(field_.i * (plus - minus))


def _linear_solution(field_: Field, element: Any, gen: sp.Symbol) -> Any:
    """The value of `gen` at which `element` (linear in it) vanishes."""
    at_zero = field_.substitute(element, gen, field_.zero)
    slope = field_.substitute(element, gen, field_.one) - at_zero
    if field_.is_zero(slope):
        raise NotClosed("a solvability condition does not fix the quantity it should")
    return field_.reduce(-at_zero / slope)


def _orders(
    s: Setup,
    h: Hierarchy,
    m: sp.Expr,
    k0: sp.Expr,
    initial: Initial | None,
    a: list[sp.Symbol],
    fixed: sp.Expr | None,
    first: int,
    tau: sp.Symbol,
    last: int,
) -> tuple[list[ExpPoly], list[Any], list[Condition], Field]:
    """Solve orders 0..last. `initial` prescribes x_k(0); otherwise the cosine amplitudes are a_0, a_1, ... with
    a_0 = `fixed` (when known) and a_j fixed by the sine condition of order j + `first`."""
    u = s.problem.unknowns[0]
    outside, root = square_root(sp.together(k0 / m))
    omega0 = outside * root
    assert h.omega is not None  # noqa: S101 - set by the caller, for the type checker
    data = [v[(u, 0)] for v in initial.values] if initial else []
    sources = [r[0].xreplace({x: sp.Integer(1) for x in h.x.values()}) for r in h.right]
    field_ = Field(
        [m, k0, omega0, *data, *sources, *a, *h.omega, *([fixed] if fixed is not None else [])], tau
    )
    one = field_.one
    up, down = field_.key(field_.i), field_.key(-field_.i)
    half = field_(sp.Rational(1, 2))
    cosine = ExpPoly(field_, {(up, 0): half, (down, 0): half})
    sine = ExpPoly(field_, {(up, 0): half / field_.i, (down, 0): -half / field_.i})
    stiffness = field_(k0)
    amplitude = field_(data[0] if initial else fixed if fixed is not None else a[0])
    terms = [cosine.scaled(amplitude)]
    omegas = [field_(omega0)]
    conditions: list[Condition] = []
    for k in range(1, last + 1):
        drive = _drive(field_, h, k, terms, u, [*omegas, field_(h.omega[k])])
        cos_part, sin_part = _resonant(field_, drive)
        if not field_.is_zero(sin_part):
            if initial:
                raise _NotConservative
            conditions.append(Condition(k, "sin", field_.expr(sin_part), list(terms), list(omegas)))
            if fixed is None:
                raise _NoCycle(conditions)  # the caller reads the amplitude off this condition
            j = k - first
            if j < 1:
                raise NotClosed("a solvability condition cannot be met")
            value = _linear_solution(field_, sin_part, a[j])
            conditions[-1].result = f"{sp.latex(a[j])} = {sp.latex(field_.expr(value))}"
            terms = [t.substitute(a[j], value) for t in terms]
            omegas = [field_.substitute(w, a[j], value) for w in omegas]
            drive = drive.substitute(a[j], value)
            cos_part, _ = _resonant(field_, drive)
        conditions.append(Condition(k, "cos", field_.expr(cos_part), list(terms), list(omegas)))
        omega_k = _linear_solution(field_, cos_part, h.omega[k])
        conditions[-1].result = f"{h.names[h.omega[k]]} = {sp.latex(field_.expr(omega_k))}"
        omegas.append(omega_k)
        drive = drive.substitute(h.omega[k], omega_k)
        response = {
            (e, n): c / (stiffness * (one + e * e))
            for (e, n), c in drive.terms.items()
            if e not in (up, down)
        }
        if any(n for _, n in response):
            raise NotClosed("a growing term is left in the frequency expansion")
        shape = ExpPoly(field_, response)
        slope = shape.diff().at_zero()
        shape = shape + sine.scaled(-slope)
        level = field_(data[k]) - shape.at_zero() if initial else field_(a[k])
        terms.append(shape + cosine.scaled(level))
    return terms, omegas, conditions, field_


def _amplitudes(expression: sp.Expr, a0: sp.Symbol) -> list[sp.Expr]:
    """The nonzero values a_0^2 at which a sine condition vanishes."""
    numerator, _ = sp.fraction(sp.together(expression))
    square = sp.Symbol("minerva_square")
    poly = sp.Poly(numerator, a0)
    lowest = min(mono[0] for mono in poly.monoms())
    if any((mono[0] - lowest) % 2 for mono in poly.monoms()):
        raise NotClosed("the condition for the amplitude has no simple closed form")
    reduced = sp.Poly(
        sum(c * square ** ((mono[0] - lowest) // 2) for mono, c in poly.terms()), square
    )
    if reduced.degree() > 2:
        raise NotClosed("the condition for the amplitude has no simple closed form")
    found = [r for r in sp.roots(reduced) if r != 0]
    return [sp.factor(r) for r in found if not (r.is_negative or r.is_real is False)]


def solve(s: Setup, initial: Initial | None, order: int) -> Periodic:
    """`initial` is None when the user gave no conditions: the amplitude is then a free symbol."""
    check_scope(s)
    plain = expand(s.problem, s.eps, 0)
    m, k0 = _linear_oscillator(s, plain)
    u = s.problem.unknowns[0]
    tau = sp.Symbol("tau", real=True)
    free: sp.Symbol | None = None
    if initial is None:
        taken = {p.name for p in s.problem.parameters} | set(s.problem.unknowns)
        name = next(c for c in ("A", "B", "C", "R") if c not in taken)
        free = sp.Symbol(name, real=True)
        zeros = {(u, 0): sp.Integer(0), (u, 1): sp.Integer(0)}
        initial = Initial(
            sp.Integer(0),
            [{**zeros, (u, 0): free}, *(dict(zeros) for _ in range(order))],
            True,
        )
    elif initial.at != 0 or any(v[(u, 1)] != 0 for v in initial.values):
        raise Refused(
            Status.UNSUPPORTED,
            "The frequency expansion measures the time from a turning point: give x(0) = A and x'(0) = 0 "
            "(shift the origin of time), or no conditions.",
        )
    elif initial.values[0][(u, 0)] == 0:
        raise Refused(
            Status.UNSUPPORTED,
            "The zeroth order is at rest with these initial values, so there is no oscillation to correct.",
        )
    h = expand(s.problem, s.eps, order, strained=True)
    a = _amplitude_symbols(s, 2 * order + 2)
    velocity = s.problem.jets[(u, 1)]
    residual = s.problem.residuals[0]
    found: list[Condition] | None = None
    if sp.expand(residual - residual.xreplace({velocity: -velocity})) != 0:
        # Not reversible in time: the amplitude may not be free, whatever value was given for it.
        try:
            _orders(s, h, m, k0, None, a, None, 0, tau, order)
        except _NoCycle as stop:
            found = stop.conditions
    if found is None:
        try:
            terms, omegas, conditions, f = _orders(s, h, m, k0, initial, a, None, 0, tau, order)
        except _NotConservative:
            raise NotClosed("the conditions for the amplitude could not be resolved") from None
        if free is not None:
            add_parameters(s.problem, free)
        return Periodic(
            tau,
            h,
            [t.expr(tau) for t in terms],
            [f.expr(w) for w in omegas],
            conditions,
            None,
            free,
        )
    first = found[-1].order
    squares = _amplitudes(found[-1].expression, a[0])
    if not squares:
        found[-1].result = f"{sp.latex(a[0])} = 0"
        return Periodic(tau, h, [], [], found, None, None, exists=False)
    if len(squares) > 1:
        raise Refused(
            Status.UNSUPPORTED,
            "The solvability condition allows more than one amplitude (several limit cycles): "
            + ", ".join(f"${sp.latex(a[0])}^2 = {sp.latex(r)}$" for r in squares)
            + ". Only a single one is followed.",
        )
    outside, root = square_root(squares[0])
    value = outside * root
    if value.could_extract_minus_sign():
        value = -value
    found[-1].result = f"{sp.latex(a[0])} = {sp.latex(value)}"
    last = order + first
    wide = expand(s.problem, s.eps, last, strained=True)
    terms, omegas, conditions, f = _orders(s, wide, m, k0, None, a, value, first, tau, last)
    # The amplitudes a_j with j > order belong to orders that are not shown; any value solves them.
    for symbol in a[order + 1 :]:
        terms = [t.substitute(symbol, f.zero) for t in terms]
        omegas = [f.substitute(w, symbol, f.zero) for w in omegas]
    before = [c for c in found if c.order == first]
    kept = [c for c in conditions if c.order <= last]
    # At the first order the cosine condition was solved with the amplitude already put in.
    return Periodic(
        tau,
        wide,
        [t.expr(tau) for t in terms],
        [f.expr(w) for w in omegas],
        [*before, *kept],
        value,
        None,
        first,
    )


def check_conditions(s: Setup, p: Periodic, seed: int = 20261225) -> bool:
    """Each solvability condition against the original equation: the eps^k coefficient (Cauchy) of the residual with
    x_k = 0 is projected on cos(tau) or sin(tau) with the trapezoidal rule (exact for a trigonometric polynomial)."""
    if not p.conditions:
        return True
    problem = s.problem
    u = problem.unknowns[0]
    top = max(c.order for c in p.conditions)
    rng = random.Random(seed)  # noqa: S311
    assert p.hierarchy.omega is not None  # noqa: S101 - set by the caller, for the type checker
    with mp.workdps(40):
        try:
            original = Original(problem, s.eps)
            for c in p.conditions:
                k = c.order
                shapes = [t.expr(p.tau) for t in c.terms]
                rates = [t.field.expr(w) for t, w in zip(c.terms, c.omegas, strict=True)]
                loose = sorted(
                    (
                        c.expression.free_symbols
                        | set().union(*(e.free_symbols for e in (*shapes, *rates)))
                    )
                    - set(problem.parameters)
                    - {p.tau, p.hierarchy.omega[k]},
                    key=lambda x: x.name,
                )
                args = [*loose, *problem.parameters]
                functions = {
                    (m, j): _lambdify([p.tau, *args], sp.diff(shape, p.tau, j) if j else shape)
                    for m, shape in enumerate(shapes)
                    for j in range(3)
                }
                rate_functions = [_lambdify(args, r) for r in rates]
                shown = _lambdify([p.hierarchy.omega[k], *args], c.expression)
                parameters = _parameter_values(problem, rng, wide=False)
                free = [mp.mpf(rng.uniform(0.5, 1.5)) for _ in loose]
                w_k = mp.mpf(rng.uniform(0.5, 1.5))
                omegas = [f(*free, *parameters) for f in rate_functions] + [w_k]
                points = 24 + 12 * top
                total = mp.mpc(0)
                size = mp.mpf(10) ** -6
                for q in range(points):
                    angle = 2 * mp.pi * q / points
                    values = {
                        (u, m, j): functions[(m, j)](angle, *free, *parameters)
                        for m in range(k)
                        for j in range(3)
                    }
                    values.update({(u, k, j): mp.mpf(0) for j in range(3)})
                    (drive,) = original.taylor(k, mp.mpf(0), values, omegas, parameters, k + 9)
                    weight = mp.cos(angle) if c.kind == "cos" else mp.sin(angle)
                    total -= 2 * drive * weight / points
                    size += abs(drive) / points
                if not abs(total - shown(w_k, *free, *parameters)) <= mp.mpf(10) ** -16 * size:
                    return False
        except (Unevaluable, ArithmeticError, ValueError, TypeError, ZeroDivisionError):
            return False
    return True


__all__ = ["Condition", "Periodic", "check_conditions", "check_scope", "solve"]
