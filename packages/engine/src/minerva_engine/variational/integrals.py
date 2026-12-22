"""The `first_integrals` action: the energy (Beltrami) integral and the momenta of cyclic functions.

For a first-order integrand `L(x_i, x_i', t)` with `p_i = ∂L/∂x_i'`, `EL_i = ∂L/∂x_i - D p_i` (this
package's convention) and `H = Σ x_i' p_i - L`:

    D H = -Σ_i x_i' EL_i - ∂L/∂t            D p_i = ∂L/∂x_i - EL_i

so `H` is constant along every solution of the Euler-Lagrange equations when `L` does not depend on
the variable, and `p_i` when `x_i` is absent from `L`. Only these two kinds are searched.

The symbolic route proposes the quantities. A quantity is shown only if the identity above holds
numerically for it: the derivative of the *claimed quantity* along random polynomial paths (not
solutions), taken by high-precision numerical differentiation, against the value the Euler-Lagrange
expressions dictate, which are themselves formed only from partial derivatives of the original
integrand with the outer derivative taken numerically. The symbolic zero test is reported separately.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

import mpmath as mp
import sympy as sp

from ..errors import LimitError, ParseError, UnsupportedInput
from ..models import Status
from .along import describe, paths_along
from .firstvar import FirstVariationData, first_variation
from .models import (
    ALONG_STATEMENT,
    Diagnostics,
    FirstIntegral,
    IntegralCheckOut,
    PathAlong,
    VariationInput,
    VariationReport,
)
from .numeric_setup import MissingValues
from .reasons import UnsupportedReason
from .setup import Problem
from .verify import (
    OFFSETS,
    VariationForm,
    check_first_variation,
    quadrature_error,
    regular_numerics,
)

TOLERANCE = 1e-12
NONE_FOUND = (
    "none of the two kinds searched (the energy integral of an integrand free of the variable, "
    "and the momentum of a function absent from the integrand); this does not say that no "
    "first integral exists"
)


TRIVIAL = (
    "The energy integral H is identically zero for every path, stationary or not: the integrand is homogeneous of "
    "degree one in the derivatives (it does not depend on how the path is parametrised). H = 0 therefore says "
    "nothing about a path; the momenta and the Euler-Lagrange equations do."
)


@dataclass
class IntegralCheck:
    passed: bool
    points: int
    worst_rel_error: float
    tolerance: float = TOLERANCE


Kind = Literal["beltrami", "cyclic_momentum"]


def check_first_integral(
    problem: Problem,
    candidate: sp.Expr,
    kind: Kind,
    function: int | None = None,
    *,
    seed: int = 20260304,
    points: int = 6,
    offset: float = 0.0,
) -> IntegralCheck:
    """Does `D candidate` equal `-Σ x_i' EL_i` (beltrami) or `-EL_function` (cyclic momentum)?

    Both sides are evaluated at random points of random polynomial paths at 50 digits. The candidate's
    derivative is a numerical derivative of the candidate along the path; the right side uses only
    partial derivatives of the original integrand and a numerical derivative of the momentum.
    """
    num = regular_numerics(problem, seed)
    jets = problem.jets
    L = problem.lagrangian
    path = num.field(num.random_path(2 * max(jets.orders) + 2, offset=offset))
    claim = num.compile(candidate)
    partials = {
        (i, k): num.compile(jets.partial(L, i, k))
        for i in range(jets.count)
        for k in range(min(jets.orders[i], 1) + 1)
    }
    worst = mp.mpf(0)
    with mp.workdps(50):
        for _ in range(points):
            s0 = num.lower + (num.upper - num.lower) * mp.mpf(num.rng.uniform(0.2, 0.8))

            def euler(i: int, s: Any) -> Any:
                value = partials[(i, 0)](num.jet_values(s, path))
                if jets.orders[i] >= 1:
                    value -= mp.diff(lambda r, i=i: partials[(i, 1)](num.jet_values(r, path)), s)
                return value

            lhs = mp.diff(lambda r: claim(num.jet_values(r, path)), s0)
            if kind == "beltrami":
                velocities = num.jet_values(s0, path)
                terms = [velocities[jets.u[i][1]] * euler(i, s0) for i in range(jets.count)]
                rhs = -sum(terms, mp.mpf(0))
                size = sum((abs(t) for t in terms), mp.mpf(0))
            else:
                if function is None:
                    raise ValueError("a cyclic momentum needs its function")
                rhs = -euler(function, s0)
                size = abs(rhs)
            scale = max(abs(lhs), abs(rhs)) + mp.mpf("1e-15") * size + mp.mpf("1e-40")
            worst = max(worst, abs(lhs - rhs) / scale)
    return IntegralCheck(bool(worst < TOLERANCE), points, float(worst))


def _candidates(problem: Problem) -> list[tuple[Kind, int | None, sp.Expr]]:
    jets, L = problem.jets, problem.lagrangian
    out: list[tuple[Kind, int | None, sp.Expr]] = []
    if problem.variable not in L.free_symbols:
        h = -L
        for i in range(jets.count):
            if jets.orders[i] >= 1:
                h += jets.u[i][1] * jets.partial(L, i, 1)
        out.append(("beltrami", None, sp.expand(h) if not h.has(sp.Pow) else sp.simplify(h)))
    for i in range(jets.count):
        if jets.order_in(L, i) >= 1 and jets.u[i][0] not in L.free_symbols:
            out.append(("cyclic_momentum", i, jets.partial(L, i, 1)))
    return out


def _symbolic_zero(
    problem: Problem, candidate: sp.Expr, kind: Kind, function: int | None, euler: list[sp.Expr]
) -> bool | None:
    jets = problem.jets
    try:
        if kind == "beltrami":
            residual = jets.D(candidate) + sum(
                (jets.u[i][1] * euler[i] for i in range(jets.count)), sp.Integer(0)
            )
        else:
            if function is None:
                raise ValueError("a cyclic momentum needs its function")
            residual = jets.D(candidate) + euler[function]
        return True if sp.simplify(residual) == 0 else None
    except (TypeError, ValueError, NotImplementedError, RecursionError, LimitError):
        return None


def _verified_offset(
    problem: Problem, derived: FirstVariationData, deadline: float, tries: slice = slice(None)
) -> tuple[float | None, bool]:
    """The shift of the random path at which the derived variation passed, and whether anything disagreed."""
    form = VariationForm.of(derived)
    # Where the integrand is not real near zero (1/sqrt(y)) the path is shifted by a constant.
    # The most accurate action first; one that is not regular is known to be inconclusive and costs no comparison.
    errors = {offset: quadrature_error(problem, offset) for offset in OFFSETS}
    regular = [(e, k) for k, e in enumerate(errors.values()) if e is not None]
    for offset in [OFFSETS[k] for _, k in sorted(regular)][tries]:
        try:
            check = check_first_variation(problem, form, deadline=deadline, offset=offset)
        except (ArithmeticError, ValueError, ParseError, UnsupportedInput):
            continue
        if check.verdict == "failed":
            return None, True
        if check.passed:
            return offset, False
    return None, False


def _free_ends(problem: Problem) -> Problem:
    taken = {s.name for s in (*problem.parameters, *problem.lagrangian.free_symbols)} | set(
        problem.jets.names
    )
    low, high = (next(n for n in (c, f"{c}_0", f"{c}_1") if n not in taken) for c in "ab")
    lower, upper = sp.Symbol(low, real=True), sp.Symbol(high, real=True)
    return replace(
        problem,
        lower=lower,
        upper=upper,
        parameters=(*problem.parameters, lower, upper),
        lower_term=sp.S.Zero,
        upper_term=sp.S.Zero,
    )


def judge_paths(
    problem: Problem,
    data: VariationInput,
    derived: FirstVariationData,
    integrals: list[tuple[str, sp.Expr]],
    deadline: float,
    notes: list[str],
) -> list[PathAlong] | None:
    """The user's paths against the verified expressions; None without paths, or with a note when a number is missing."""
    if not data.paths:
        return None
    try:
        along = paths_along(problem, data, derived, integrals, deadline)
        for path in along:
            notes.extend(describe(path))
        if along:
            notes.append(ALONG_STATEMENT)
        return along
    except (MissingValues, ParseError) as exc:
        notes.append(f"The path was not tested. {exc}")
        return None


def first_integrals(problem: Problem, data: VariationInput, deadline: float) -> VariationReport:
    jets = problem.jets
    if max(jets.orders) > 1:
        raise UnsupportedReason(
            "first_integrals_higher_order",
            "first integrals are derived for first-order integrands only; a higher-order integrand "
            "would need Ostrogradsky's construction, which is not attempted",
        )
    if max(jets.orders) == 0:
        return VariationReport(
            status=Status.OK,
            action="first_integrals",
            first_integrals=[],
            message="No derivative of an unknown function appears in the integrand, so there is "
            "no energy or momentum to form: " + NONE_FOUND + ".",
        )
    derived = first_variation(problem)
    checked = problem
    best = slice(1) if problem.bounds_numeric else slice(None)
    chosen, failed = _verified_offset(problem, derived, deadline, best)
    if chosen is None and not failed and problem.bounds_numeric:
        # No boundary term is shown here and the Euler-Lagrange expressions do not contain the bounds, so where the
        # integrand is singular at the user's bounds the same expressions are checked on an interval of its own.
        checked = _free_ends(problem)
        generic = first_variation(checked)
        if generic.euler == derived.euler:
            chosen, failed = _verified_offset(checked, generic, deadline)
        if chosen is None and not failed:
            checked = problem
            chosen, failed = _verified_offset(problem, derived, deadline, slice(1, None))
    if chosen is None:
        return VariationReport(
            status=Status.NOT_VERIFIED,
            action="first_integrals",
            message="The Euler-Lagrange expressions behind the first integrals could not be "
            "verified against finite differences of the action, so nothing is shown.",
        )
    results: list[FirstIntegral] = []
    tested: list[tuple[str, sp.Expr]] = []
    trivial = False
    t = problem.variable.name
    for kind, function, candidate in _candidates(problem):
        if kind == "beltrami" and sp.simplify(candidate) == 0:
            trivial = True
            continue
        leg = check_first_integral(checked, candidate, kind, function, offset=chosen)
        if not leg.passed:
            return VariationReport(
                status=Status.NOT_VERIFIED,
                action="first_integrals",
                message="A candidate first integral did not pass its independent numerical check, "
                "so it is not shown.",
            )
        symbolic = _symbolic_zero(problem, candidate, kind, function, derived.euler)
        name = "H" if function is None else f"p_{jets.names[function]}"
        tested.append((name, candidate))
        out = IntegralCheckOut(
            passed=True,
            points=leg.points,
            worst_rel_error=leg.worst_rel_error,
            tolerance=leg.tolerance,
        )
        if kind == "beltrami":
            results.append(
                FirstIntegral(
                    kind=kind,
                    name_latex="H",
                    latex=problem.latex(candidate),
                    relation_latex=(
                        rf"\frac{{\mathrm{{d}}H}}{{\mathrm{{d}}{t}}} = -\sum_i \dot{{q}}_i\,"
                        r"\mathrm{EL}_i,\quad H = \sum_i \dot{q}_i \frac{\partial L}{\partial "
                        r"\dot{q}_i} - L"
                    ),
                    numeric=out,
                    symbolic_zero=symbolic,
                )
            )
        else:
            if function is None:
                raise ValueError("a cyclic momentum needs its function")
            name = problem.latex(jets.u[function][0])
            results.append(
                FirstIntegral(
                    kind=kind,
                    function=jets.names[function],
                    name_latex=rf"p_{{{name}}}",
                    latex=problem.latex(candidate),
                    relation_latex=(
                        rf"\frac{{\mathrm{{d}}}}{{\mathrm{{d}}{t}}}\frac{{\partial L}}{{\partial "
                        rf"\dot{{{name}}}}} = -\mathrm{{EL}}_{{{name}}}"
                    ),
                    numeric=out,
                    symbolic_zero=symbolic,
                )
            )
    notes = [
        "Searched: the energy integral (integrand free of the variable) and the momentum of "
        "each function absent from the integrand. Endpoint terms do not change either."
    ]
    if chosen:
        notes.append(
            "Checked on paths whose values are near "
            f"{chosen:+.0f} (the integrand is not real on paths near 0); a measurement at those "
            "paths, not a statement about the region where the integrand is defined."
        )
    if trivial:
        notes.append(TRIVIAL)
    message = (
        f"{len(results)} first integral(s) found, each constant along every solution of the "
        "Euler-Lagrange equations (not along arbitrary paths)."
        if results
        else "No first integral that says anything about a path was found; see the notes."
        if trivial
        else "No first integral: " + NONE_FOUND + "."
    )
    return VariationReport(
        status=Status.OK,
        action="first_integrals",
        first_integrals=results,
        message=message,
        notes=notes,
        along=judge_paths(problem, data, derived, tested, deadline, notes),
        diagnostics=Diagnostics(),
    )
