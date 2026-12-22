"""`perturbation_series`: the equation of each order, their solution one after another, or a check of the user's own.

Every row is shown only after a check that does not use its derivation: the order equations against a Cauchy
integral of the original equations, the terms by the power of the small parameter with which the original
equations fail, the initial conditions by evaluation.
"""

from __future__ import annotations

import random
import re
import time
from collections.abc import Sequence
from typing import Any

import mpmath as mp
import sympy as sp

from ..clock import TimeUp, stop_at
from ..errors import MinervaMathError, ParseError
from ..field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from ..latexprint import to_latex
from ..models import Limits, Status
from ..notation.models import InputCode
from ..ode.reading import OdeProblem, _parse
from ..ode.verification import Unevaluable, _lambdify, _parameter_values
from . import lindstedt
from .algebra import ExpPoly, Field, LinearSystem, NotClosed, characteristic_roots, read
from .hierarchy import (
    Hierarchy,
    Initial,
    Refused,
    Setup,
    Trial,
    add_parameters,
    check_hierarchy,
    check_residual,
    equal_numbers,
    expand,
    frequency_name,
    initial_data,
    raised_terms,
    repeats,
    setup,
    term_name,
)
from .models import PerturbationSeriesInput

LONG = 600  # operations above which an assembled formula is not repeated
Terms = list[dict[str, sp.Expr]]


def _cheaper(data: PerturbationSeriesInput) -> str:
    """What the user can change; a lower order is no advice at order 1."""
    ways = []
    if data.order is not None and data.order > 1:
        ways.append("a lower order")
    if data.action == "solve" and data.method == "regular":
        ways.append(
            "initial conditions at zero or as numbers"
            if data.conditions
            else "initial conditions (none were given, so every constant is carried as a symbol)"
        )
    ways.append("numbers in place of symbolic parameters")
    return "Cheaper: " + ", or ".join(ways) + "."


def perturbation_series(data: PerturbationSeriesInput, limits: Limits) -> FieldToolReport:
    started = time.monotonic()
    known: list[
        FieldToolRow
    ] = []  # checked rows that stand even when a later stage does not finish
    try:
        with stop_at(started + 0.85 * limits.timeout_seconds):
            return _run(data, limits, known)
    except TimeUp:
        return FieldToolReport(
            status=Status.RESOURCE_LIMIT,
            message="The expansion did not finish within the time limit. "
            + _cheaper(data)
            + (" The equation of each order was checked and is shown." if known else ""),
            rows=known,
            checks=[FieldToolCheck(name=HIERARCHY_CHECK, passed=True)] if known else [],
        )
    except Refused as exc:
        return FieldToolReport(
            status=exc.status, message=exc.message, rows=known, diagnostic=exc.diagnostic
        )
    except MinervaMathError as exc:
        from ..ops import _failure

        status, message = _failure(exc)
        diagnostic = exc.diagnostic("proposed") if isinstance(exc, ParseError) else None
        return FieldToolReport(status=status, message=message, rows=known, diagnostic=diagnostic)


def _run(
    data: PerturbationSeriesInput, limits: Limits, known: list[FieldToolRow]
) -> FieldToolReport:
    s = setup(data, limits)
    if data.action == "check":
        return _check(data, s)
    if data.order is None:
        raise Refused(
            Status.PARSE_ERROR,
            "Up to which order? Minerva does not choose it.",
            InputCode.MISSING_ARGUMENT,
            "order",
        )
    if data.action == "equations":
        return _equations(data, s, data.order)
    if data.method == "lindstedt":
        return _periodic(data, s, data.order, known)
    return _solve(data, s, data.order, known)


# --- rows shared by the actions -----------------------------------------------------------------------
def _names(s: Setup, k: int | str, i: int, dots: bool = True) -> str:
    return term_name(s.problem.unknowns[i], k, 0, dots, raised_terms(s.problem))


def _label(s: Setup, k: int, what: str, i: int) -> str:
    if len(s.problem.unknowns) == 1:
        return f"Order {k} {what}"
    return f"Order {k} {what} {i + 1}"


def _hierarchy(s: Setup, order: int, strained: bool = False) -> Hierarchy:
    h = expand(s.problem, s.eps, order, strained)
    if not check_hierarchy(s.problem, s.eps, h):
        raise Refused(
            Status.NOT_VERIFIED,
            "The equations of the orders did not pass the numerical check against the original equations, so "
            "they are not shown.",
        )
    return h


def _equation_rows(s: Setup, h: Hierarchy, last: int) -> list[FieldToolRow]:
    rows = []
    if s.derived:
        for i, (left, _) in enumerate(s.problem.sides):
            names = {v: _jet(s.problem, *key) for key, v in s.problem.jets.items()}
            rows.append(
                FieldToolRow(
                    label=f"Equation of motion {i + 1}"
                    if len(s.problem.sides) > 1
                    else "Equation of motion",
                    latex=f"{to_latex(left, symbol_names=names)} = 0",
                )
            )
    for k in range(last + 1):
        rows += [
            FieldToolRow(label=_label(s, k, "equation", i), latex=h.row(k, i))
            for i in range(len(s.problem.unknowns))
        ]
    return rows


def _jet(problem: OdeProblem, name: str, derivative: int) -> str:
    full = term_name(name, "0", derivative, problem.variable.name == "t")
    return full.replace("_{0}", "").replace(",0}", "}")


def _expansion_row(s: Setup, order: int, variable: str) -> FieldToolRow:
    eps = to_latex(s.eps)
    parts = []
    for i, u in enumerate(s.problem.unknowns):
        head = _jet(s.problem, u, 0)
        series = [_names(s, 0, i)]
        for k in range(1, order + 1):
            series.append(f"{eps}{f'^{{{k}}}' if k > 1 else ''} {_names(s, k, i)}")
        parts.append(rf"{head}({variable}) = {' + '.join(series)} + O({eps}^{{{order + 1}}})")
    return FieldToolRow(label="Expansion", latex=r",\quad ".join(parts))


def _condition_rows(s: Setup, initial: Initial, last: int) -> list[FieldToolRow]:
    rows = []
    at = to_latex(initial.at)
    dots, raised = s.problem.variable.name == "t", raised_terms(s.problem)
    for k in range(last + 1):
        parts = [
            f"{term_name(u, k, j, dots, raised)}({at}) = {to_latex(value)}"
            for (u, j), value in initial.values[k].items()
        ]
        if parts:
            rows.append(FieldToolRow(label=f"Order {k} conditions", latex=r",\quad ".join(parts)))
    return rows


HIERARCHY_CHECK = (
    "each order's equation against the original equations (coefficients read off a circle of complex values of "
    "the small parameter at random terms)"
)


def _strained_note(s: Setup) -> str:
    t, head = to_latex(s.problem.variable), frequency_name(s.problem)
    return (
        rf"\tau = {head} {t},\quad {head} = {head}_{{0}} + {to_latex(s.eps)} {head}_{{1}} + \cdots"
    )


def _equations(data: PerturbationSeriesInput, s: Setup, order: int) -> FieldToolReport:
    strained = data.method == "lindstedt"
    if strained:
        lindstedt.check_scope(s)
    h = _hierarchy(s, order, strained)
    t = to_latex(s.problem.variable)
    rows = [_expansion_row(s, order, r"\tau" if strained else t)]
    if strained:
        rows.append(FieldToolRow(label="Strained time", latex=_strained_note(s)))
    rows += _equation_rows(s, h, order)
    message = f"The equation of each order through {order}, not solved."
    conditions = list(s.notes)
    if s.problem.conditions:
        initial = initial_data(s, order, complete=False)
        if strained:
            conditions.append(
                "The initial velocity is in the original time: at each order it is a condition on the strained-time "
                "derivatives and the frequencies together."
            )
        else:
            rows += _condition_rows(s, initial, order)
            message += " The initial conditions are expanded in the small parameter too."
    else:
        message += (
            " No initial conditions were given. The usual choice is that the zeroth order carries them all and "
            "the corrections start from zero."
        )
    if strained:
        conditions.append("A prime is a derivative with respect to the strained time.")
    message += " Each equation is linear in its own term; the lower orders drive it."
    return FieldToolReport(
        status=Status.OK,
        message=message,
        rows=rows,
        checks=[FieldToolCheck(name=HIERARCHY_CHECK, passed=True)],
        conditions=conditions,
    )


# --- the regular expansion -----------------------------------------------------------------------------
def _matrices(s: Setup, h: Hierarchy) -> list[sp.Matrix] | None:
    """M_j with sum_j M_j x_0^(j) = f(t); None when the zeroth order is nonlinear or has variable coefficients."""
    unknowns = s.problem.unknowns
    top = max(s.problem.orders.values())
    out = []
    forbidden = {*h.x.values(), s.problem.variable}
    for j in range(top + 1):
        rows = [
            [sp.diff(e, h.x[(u, 0, j)]) if (u, 0, j) in h.x else sp.Integer(0) for u in unknowns]
            for e in h.left[0]
        ]
        if any(e.free_symbols & forbidden for row in rows for e in row):
            return None
        out.append(sp.Matrix(rows).applyfunc(sp.together))
    return out


def _explicit(
    problem: OdeProblem, raw: sp.Expr, reduced: sp.Expr, variable: sp.Symbol, seed: int = 5
) -> bool:
    """The rewritten source equals the plain substitution, at random points (40 digits)."""
    rng = random.Random(seed)  # noqa: S311
    with mp.workdps(40):
        try:
            f = _lambdify([variable, *problem.parameters], sp.Tuple(raw, reduced))
            for _ in range(3):
                a, b = f(mp.mpf(rng.uniform(0.3, 2)), *_parameter_values(problem, rng, wide=False))
                if not abs(a - b) <= mp.mpf(10) ** -22 * max(1, abs(a), abs(b)):
                    return False
        except (Unevaluable, ArithmeticError, ValueError, TypeError, ZeroDivisionError):
            return False
    return True


def _substituted(
    s: Setup, h: Hierarchy, k: int, i: int, terms: Terms, variable: sp.Symbol
) -> sp.Expr:
    replace = {}
    for (u, m, j), symbol in h.x.items():
        if m < k:
            replace[symbol] = sp.diff(terms[m][u], variable, j) if j else terms[m][u]
    return h.right[k][i].xreplace(replace)


def _source_row(
    s: Setup,
    h: Hierarchy,
    k: int,
    i: int,
    terms: Terms,
    reduced: sp.Expr | None,
    variable: sp.Symbol,
) -> FieldToolRow | None:
    raw = _substituted(s, h, k, i, terms, variable)
    if reduced is None or not _explicit(s.problem, raw, reduced, variable):
        reduced = raw
    if sp.count_ops(reduced) > LONG:
        return None
    return FieldToolRow(
        label=_label(s, k, "equation", i) + ", lower orders put in",
        latex=f"{h.latex(h.left[k][i])} = {h.latex(reduced)}",
    )


def _denominators(s: Setup, expressions: Sequence[sp.Expr]) -> list[str]:
    found: list[sp.Expr] = []
    for e in expressions:
        for term in sp.Add.make_args(e):
            _, denominator = sp.fraction(sp.together(term.as_independent(s.problem.variable)[0]))
            for factor in sp.Mul.make_args(sp.factor(denominator)):
                base = factor.base if isinstance(factor, sp.Pow) else factor
                if (
                    base.free_symbols
                    and not base.is_nonzero
                    and base not in found
                    and -base not in found
                ):
                    found.append(base)
    return [rf"${to_latex(e)} \neq 0$" for e in found]


def _assembled(s: Setup, terms: Terms, i: int, argument: str) -> str | None:
    u = s.problem.unknowns[i]
    if sum(sp.count_ops(t[u]) for t in terms) > LONG:
        return None
    eps = to_latex(s.eps)
    parts = [to_latex(terms[0][u])] if terms[0][u] != 0 else []
    for k, term in enumerate(terms[1:], 1):
        if term[u] != 0:
            body = to_latex(term[u])
            parts.append(rf"{eps}{f'^{{{k}}}' if k > 1 else ''} \left({body}\right)")
    return rf"{_jet(s.problem, u, 0)}({argument}) = {' + '.join(parts or ['0'])} + O({eps}^{{{len(terms)}}})"


def _unsolved(h_rows: list[FieldToolRow], reason: str) -> FieldToolReport:
    return FieldToolReport(
        status=Status.UNSUPPORTED,
        message=reason
        + " The equation of each order was checked and is shown with the lower orders left as symbols, so they can "
        "be solved one at a time or numerically (an ordinary differential equation solver takes the zeroth order).",
        rows=h_rows,
        checks=[FieldToolCheck(name=HIERARCHY_CHECK, passed=True)],
        conditions=[],
    )


def _named_gaps(
    problem: OdeProblem,
    functions: list[ExpPoly],
    wanted: list[sp.Expr],
    labels: list[tuple[str, int]],
    names: list[sp.Symbol],
    clock: sp.Symbol,
    written: dict[sp.Symbol, sp.Expr],
) -> list[sp.Expr]:
    """What the free motion has to add to the driven one at the start, one symbol for each nonzero value.

    `written` receives the value of each symbol. Multiplied out, the powers of these differences are what makes a
    driven nonlinear oscillator with symbolic data slow.
    """
    shown = dict(
        zip(problem.unknowns, (g.expr(clock).xreplace(written) for g in functions), strict=True)
    )
    out: list[sp.Expr] = []
    for (u, j), value, name in zip(labels, wanted, names, strict=True):
        gap = value - sp.diff(shown[u], clock, j).xreplace({clock: sp.Integer(0)})
        if gap.is_Number or gap.is_Symbol:
            out.append(gap)
        elif equal_numbers(problem, [(gap, sp.Integer(0))]):
            out.append(sp.Integer(0))
        else:
            written[name] = gap
            out.append(name)
    return out


def _solve(
    data: PerturbationSeriesInput, s: Setup, order: int, known: list[FieldToolRow]
) -> FieldToolReport:
    problem = s.problem
    initial = initial_data(s, order, complete=True)
    h = _hierarchy(s, order)
    t = problem.variable
    t_latex = to_latex(t)
    base = [
        _expansion_row(s, order, t_latex),
        *_equation_rows(s, h, order),
        *_condition_rows(s, initial, order),
    ]
    known.extend(base)
    matrices = _matrices(s, h)
    if matrices is None:
        return _unsolved(
            base,
            "The zeroth-order equation is not linear with constant coefficients, so it is not solved in closed form here.",
        )
    clock = sp.Symbol("minerva_clock", real=True)  # the time measured from the initial time
    shift = {t: clock + initial.at}
    sources = [[e.xreplace(shift) for e in row] for row in h.right]
    labels = [(u, j) for u in problem.unknowns for j in range(problem.orders[u])]
    solved: list[list[ExpPoly]] = []
    reduced: list[list[ExpPoly]] = []
    written: dict[sp.Symbol, sp.Expr] = {}  # see `_named_gaps`; put back before any check
    try:
        roots = characteristic_roots(matrices)
        bare = [
            e.xreplace({x: sp.Integer(1) for x in h.x.values()}) for row in sources for e in row
        ]
        flat = [e for m in matrices for e in m]
        data0 = [v for values in initial.values for v in values.values()]
        driven = any(e != 0 for e in sources[0]) and any(
            v.free_symbols for v in initial.values[0].values()
        )
        gaps = [
            [sp.Symbol(f"minerva_d{k}_{i}", real=True) for i in range(len(labels))]
            for k in range(order + 1 if driven and order else 0)
        ]
        f = Field(
            [*flat, *(r for r, _ in roots), *data0, *bare, *(g for row in gaps for g in row)], clock
        )
        system = LinearSystem(f, matrices, roots, [problem.orders[u] for u in problem.unknowns])
        lower: dict[sp.Symbol, ExpPoly] = {}
        for k in range(order + 1):
            drive = [read(e, f, lower) for e in sources[k]]
            driven_part = system.particular(drive)
            wanted = [initial.values[k][label] for label in labels]
            if gaps:
                missing = _named_gaps(problem, driven_part, wanted, labels, gaps[k], clock, written)
                found = system.complete(driven_part, [f(e) for e in missing])
            else:
                at_start = system.start_values(driven_part)
                found = system.complete(
                    driven_part, [f(w) - h for w, h in zip(wanted, at_start, strict=True)]
                )
            reduced.append(drive)
            solved.append(found)
            for u, function in zip(problem.unknowns, found, strict=True):
                for j in range(problem.orders[u] + 1):
                    lower[h.x[(u, k, j)]] = function
                    function = function.diff()
    except NotClosed as exc:
        return _unsolved(base, f"No closed form was found: {exc}.")
    except (ZeroDivisionError, sp.PolynomialError):
        return _unsolved(base, "The algebra of the closed form did not go through.")
    shown_time = t - initial.at
    terms: Terms = [
        {
            u: x.expr(shown_time).xreplace(written)
            for u, x in zip(problem.unknowns, row, strict=True)
        }
        for row in solved
    ]
    residual = check_residual(problem, s.eps, Trial(terms, t, start=initial.at), order + 1)
    pairs = [
        ((sp.diff(terms[k][u], t, j) if j else terms[k][u]).xreplace({t: initial.at}), value)
        for k in range(order + 1)
        for (u, j), value in initial.values[k].items()
    ]
    if not residual.passed or not equal_numbers(problem, pairs):
        report = _unsolved(
            base,
            "The solution found did not pass its check in the original equations, so it is not shown.",
        )
        report.status = Status.NOT_VERIFIED
        return report
    rows = [base[0], *(r for r in base if r.label.startswith("Equation of motion"))]
    for k in range(order + 1):
        for i in range(len(problem.unknowns)):
            rows.append(FieldToolRow(label=_label(s, k, "equation", i), latex=h.row(k, i)))
            if k:
                drive_shown = reduced[k][i].expr(shown_time).xreplace(written)
                row = _source_row(s, h, k, i, terms, drive_shown, t)
                if row:
                    rows.append(row)
        rows += [r for r in base if r.label == f"Order {k} conditions"]
        for i, u in enumerate(problem.unknowns):
            rows.append(
                FieldToolRow(
                    label=_label(s, k, "solution", i),
                    latex=f"{_names(s, k, i)}({t_latex}) = {to_latex(terms[k][u])}",
                )
            )
    conditions = [*s.notes, *_denominators(s, [e for term in terms for e in term.values()])]
    growth, validity = _growth(s, solved, [r for r, _ in roots], f, written)
    message = f"Solved order by order through {order}."
    if initial.general:
        constants = ", ".join(f"${to_latex(c)}$" for c in initial.values[0].values())
        message += (
            f" No initial conditions were given: {constants} are the values at ${t_latex} = 0$ (each unknown, then "
            "its velocity), carried by the zeroth order; the corrections start from zero."
        )
    if growth:
        message += " " + growth
        conditions.append(validity)
    for i in range(len(problem.unknowns)):
        whole = _assembled(s, terms, i, t_latex)
        if whole:
            tail = f" {i + 1}" if len(problem.unknowns) > 1 else ""
            rows.append(FieldToolRow(label=f"Assembled solution{tail}", latex=whole))
    checks: list[str | FieldToolCheck] = [
        FieldToolCheck(name=HIERARCHY_CHECK, passed=True),
        FieldToolCheck(name=_residual_text(order + 1), passed=True),
        FieldToolCheck(name="the initial conditions, order by order", passed=True),
    ]
    if data.compare:
        note = _compare(data, s, terms, None, initial, rows)
        checks.append(note)
    return FieldToolReport(
        status=Status.OK, message=message, rows=rows, checks=checks, conditions=conditions
    )


def _residual_text(power: int) -> str:
    return (
        f"the truncated expansion in the original equations: what is left falls as power {power} of the small "
        "parameter (checked numerically)"
    )


def _growth(
    s: Setup,
    solved: list[list[ExpPoly]],
    roots: list[sp.Expr],
    f: Field,
    written: dict[sp.Symbol, sp.Expr],
) -> tuple[str, str]:
    """What grows with the time relative to the zeroth-order motion, and where the truncated series is useful."""
    t = to_latex(s.problem.variable)
    has_drift = any(f.is_zero(f(r)) for r in roots)
    secular: list[str] = []
    rate = sp.Integer(0)
    drift = False
    for k, row in enumerate(solved[1:], 1):
        for i, function in enumerate(row):
            powers = {key: c for key, c in function.terms.items() if key[1]}
            growing = {key: c for key, c in powers.items() if not (has_drift and f.is_zero(key[0]))}
            drift = drift or len(growing) < len(powers)
            if not growing:
                continue
            n = max(key[1] for key in growing)
            rate = max(rate, sp.Rational(n, k))
            top = ExpPoly(f, {key: c for key, c in growing.items() if key[1] == n}).expr(
                s.problem.variable
            )
            top = top.xreplace(written)
            shown = to_latex(top) if sp.count_ops(top) < 60 else rf"{t}^{{{n}}}\cdots"
            secular.append(f"${shown}$ in ${_names(s, k, i)}$")
    if secular:
        scale = rf"{to_latex(s.eps)}\,{to_latex(s.problem.variable**rate)}"
        text = (
            f"Secular terms, with a power of the time that the zeroth-order motion does not have: "
            f"{', '.join(secular)}. They limit the expansion to ${scale} \\ll 1$."
        )
        p = s.problem
        if any(p.variable in r.free_symbols for r in p.residuals):
            text += (
                " They can be real growth (a drive in resonance) or a shifted frequency or slow decay that has "
                "been expanded in powers."
            )
        else:
            text += (
                " They do not mean that the motion grows: a shifted frequency or a slow change of the amplitude has "
                "been expanded in powers."
            )
            if len(p.unknowns) == 1 and p.orders[p.unknowns[0]] == 2:
                text += (
                    ' The method "lindstedt" expands the frequency too, which removes them when the motion is '
                    "periodic."
                )
        return text, f"The truncated series is useful only while ${scale}$ is small."
    if drift:
        return (
            f"The powers of ${t}$ belong to the motion itself (the zeroth order already allows drift), so they are not "
            "secular terms, but the corrections grow faster than the zeroth order.",
            "The truncated series is useful only while each correction stays small against the one before it.",
        )
    return "", ""


# --- the strained time ----------------------------------------------------------------------------------
def _periodic(
    data: PerturbationSeriesInput, s: Setup, order: int, known: list[FieldToolRow]
) -> FieldToolReport:
    problem = s.problem
    if order == 0:
        raise Refused(Status.UNSUPPORTED, "The frequency expansion starts at order 1.")
    lindstedt.check_scope(s)
    given = initial_data(s, order, complete=True) if problem.conditions else None
    shown = _hierarchy(s, order, strained=True)
    head = [
        _expansion_row(s, order, r"\tau"),
        FieldToolRow(label="Strained time", latex=_strained_note(s)),
        *_equation_rows(s, shown, order),
    ]
    known.extend(head)
    try:
        p = lindstedt.solve(s, given, order)
    except NotClosed as exc:
        return _unsolved(head, f"The frequency expansion was not completed: {exc}.")
    h = p.hierarchy
    frequency = frequency_name(problem)
    eps = to_latex(s.eps)
    if not lindstedt.check_conditions(s, p):
        report = _unsolved(
            head,
            "The solvability conditions did not pass their check, so nothing further is shown.",
        )
        report.status = Status.NOT_VERIFIED
        return report

    def conditions_of(k: int) -> list[FieldToolRow]:
        return [
            FieldToolRow(
                label=f"Order {k} solvability, no resonant {c.kind}",
                latex=f"{h.latex(c.expression)} = 0"
                + (rf"\;\Rightarrow\; {c.result}" if c.result else ""),
            )
            for c in sorted(p.conditions, key=lambda c: (c.order, c.kind != "sin"))
            if c.order == k and (k <= order or c.kind == "sin")
        ]

    solvability = FieldToolCheck(
        name="each solvability condition against a numerical projection of the original equation on cos and sin of "
        "the strained time",
        passed=True,
    )
    if not p.exists:
        first = p.conditions[-1].order
        rows = [*head, *(r for k in range(1, first + 1) for r in conditions_of(k))]
        return FieldToolReport(
            status=Status.UNSUPPORTED,
            message=f"No periodic motion near the zeroth order exists: at order {first} the resonant sine term vanishes "
            "only for zero amplitude. The amplitude changes slowly instead (damping or growth), which a frequency "
            "correction cannot describe. The regular expansion still holds for short times.",
            rows=rows,
            checks=[FieldToolCheck(name=HIERARCHY_CHECK, passed=True), solvability],
        )
    u = problem.unknowns[0]
    terms: Terms = [{u: e} for e in p.terms]
    top = order + p.extra
    ok = check_residual(
        problem, s.eps, Trial(terms[: order + 1], p.tau, p.omegas[: order + 1]), order + 1
    )
    if ok.passed and p.extra:  # this is what fixes the last amplitude
        ok = check_residual(problem, s.eps, Trial(terms, p.tau, p.omegas), top + 1)
    start = {p.tau: sp.Integer(0)}
    pairs = [
        (sp.diff(term[u], p.tau).xreplace(start), sp.Integer(0)) for term in terms[: order + 1]
    ]
    if p.amplitude is None:
        wanted = (
            [v[(u, 0)] for v in given.values]
            if given
            else [p.free_amplitude, *[sp.Integer(0)] * order]
        )
        pairs += [
            (term[u].xreplace(start), w) for term, w in zip(terms[: order + 1], wanted, strict=True)
        ]
    if not ok.passed or not equal_numbers(problem, pairs):
        report = _unsolved(
            head,
            "The periodic solution found did not pass its check in the original equation, so it is not shown.",
        )
        report.status = Status.NOT_VERIFIED
        return report
    rows = head[:2] + [r for r in head if r.label.startswith("Equation of motion")]
    for k in range(order + 1):
        rows.append(FieldToolRow(label=_label(s, k, "equation", 0), latex=h.row(k, 0)))
        rows += conditions_of(k)
        if k == 0:
            rows.append(
                FieldToolRow(
                    label="Order 0 frequency", latex=rf"{frequency}_{{0}} = {to_latex(p.omegas[0])}"
                )
            )
        rows.append(
            FieldToolRow(
                label=_label(s, k, "solution", 0),
                latex=rf"{_names(s, k, 0, False)}(\tau) = {to_latex(terms[k][u])}",
            )
        )
    for k in range(order + 1, top + 1):
        rows += [
            FieldToolRow(
                label=r.label, latex=r.latex, condition="Only used to fix the last amplitude above."
            )
            for r in conditions_of(k)
        ]
    corrections = [
        rf"{eps}{f'^{{{k}}}' if k > 1 else ''} \left({to_latex(w)}\right)"
        for k, w in enumerate(p.omegas[: order + 1])
        if k and w != 0
    ]
    rows.append(
        FieldToolRow(
            label="Frequency",
            latex=rf"{frequency} = {' + '.join([to_latex(p.omegas[0]), *corrections])} + O({eps}^{{{order + 1}}})",
        )
    )
    whole = _assembled(s, terms[: order + 1], 0, r"\tau")
    if whole:
        rows.append(
            FieldToolRow(
                label="Assembled solution",
                latex=rf"{whole},\quad \tau = {frequency} {to_latex(problem.variable)}",
            )
        )
    conditions = [
        *s.notes,
        "A prime is a derivative with respect to the strained time.",
        *_denominators(s, [*p.omegas[: order + 1], *(term[u] for term in terms[: order + 1])]),
    ]
    message = f"Periodic motion through order {order}, with the frequency expanded too, so no term grows with the time."
    if p.amplitude is not None:
        message += (
            f" The amplitude is not free: a periodic motion exists only for ${h.latex(sp.Symbol('a_0'))} = "
            f"{to_latex(p.amplitude)}$ (a limit cycle), fixed by the solvability conditions. Whether other motions "
            "approach it is not decided here."
        ).replace(h.latex(sp.Symbol("a_0")), _amplitude_name(p))
        square = sp.factor(p.amplitude**2)
        if not square.is_positive:
            conditions.append(rf"${to_latex(square)} > 0$, for the amplitude to be real")
        if given:
            message += " The initial amplitude you gave is therefore not imposed."
    elif p.free_amplitude is not None:
        message += (
            f" No initial conditions were given: ${to_latex(p.free_amplitude)}$ is the displacement at the turning "
            "point $\\tau = 0$."
        )
    checks: list[str | FieldToolCheck] = [
        FieldToolCheck(name=HIERARCHY_CHECK, passed=True),
        solvability,
        FieldToolCheck(name=_residual_text(order + 1), passed=True),
    ]
    if data.compare:
        checks.append(
            _compare(data, s, terms[: order + 1], p, given if p.amplitude is None else None, rows)
        )
    return FieldToolReport(
        status=Status.OK, message=message, rows=rows, checks=checks, conditions=conditions
    )


def _amplitude_name(p: lindstedt.Periodic) -> str:
    found = next(c.result for c in p.conditions if c.kind == "sin" and c.result)
    return found.partition(" = ")[0]


# --- the user's own terms -------------------------------------------------------------------------------
def _own(text: str, s: Setup, extra: dict[str, list[str]]) -> sp.Expr:
    body = text.split("=")[-1] if text.count("=") == 1 else text
    from .hierarchy import explicit_products

    if s.fmt == "latex":
        body = explicit_products(body, [p.name for p in s.problem.parameters])
    names = {p.name: s.assumptions.get(p.name, []) for p in s.problem.parameters}
    assumptions = {k: v for k, v in {**names, **s.assumptions, **extra}.items() if v}
    value = _parse(body.strip(), s.fmt, assumptions, s.limits)
    if s.eps in value.free_symbols:
        raise Refused(
            Status.PARSE_ERROR,
            f"Give the coefficient of each power of ${to_latex(s.eps)}$ on its own: a term may not contain it.",
        )
    return value


def _check(data: PerturbationSeriesInput, s: Setup) -> FieldToolReport:
    problem = s.problem
    strained = data.method == "lindstedt"
    if not data.proposed:
        raise Refused(
            Status.PARSE_ERROR,
            "Give your terms to check: the zeroth order first, then each correction.",
            InputCode.MISSING_ARGUMENT,
            "proposed",
        )
    if strained:
        lindstedt.check_scope(s)
    count = len(data.proposed)
    variable = sp.Symbol("tau", real=True) if strained else problem.variable
    extra = {"tau": ["real"]} if strained else {}
    terms: Terms = []
    for item in data.proposed:
        if isinstance(item, str):
            if len(problem.unknowns) != 1:
                raise Refused(
                    Status.PARSE_ERROR,
                    f"Give one expression for each of {', '.join(problem.unknowns)} at every order.",
                    InputCode.MISSING_ARGUMENT,
                    "proposed",
                    problem.unknowns,
                )
            terms.append({problem.unknowns[0]: _own(item, s, extra)})
            continue
        given = {re.sub(r"[\\{}]", "", k): v for k, v in item.items()}
        if set(given) != set(problem.unknowns):
            raise Refused(
                Status.PARSE_ERROR,
                f"Every order needs one expression for each of {', '.join(problem.unknowns)}.",
                InputCode.MISSING_ARGUMENT,
                "proposed",
                problem.unknowns,
            )
        terms.append({u: _own(given[u], s, extra) for u in problem.unknowns})
    omegas: list[sp.Expr] | None = None
    if strained:
        if len(data.frequencies) < count:
            raise Refused(
                Status.PARSE_ERROR,
                f"Give your frequency term of every order too: {count} are needed, {len(data.frequencies)} given.",
                InputCode.MISSING_ARGUMENT,
                "frequencies",
            )
        omegas = [_own(w, s, extra) for w in data.frequencies[:count]]
        used = set().union(*(e.free_symbols for term in terms for e in term.values()))
        if problem.variable in used:
            raise Refused(
                Status.PARSE_ERROR,
                "In this method the terms are functions of the strained time tau, not of the time.",
            )
        if any({variable, problem.variable} & w.free_symbols for w in omegas):
            raise Refused(Status.PARSE_ERROR, "A frequency term cannot depend on the time.")
    try:
        add_parameters(
            problem,
            *(e.xreplace({variable: sp.Integer(1)}) for term in terms for e in term.values()),
            *(omegas or []),
        )
    except ParseError as exc:
        raise Refused(
            Status.PARSE_ERROR, f"{exc}. Write the terms as functions of the time."
        ) from exc
    h = _hierarchy(s, count, strained)
    initial = initial_data(s, count, complete=False) if problem.conditions else None
    period = lindstedt.period(s, h, omegas[0]) if omegas else sp.Integer(0)
    checks: list[str | FieldToolCheck] = [FieldToolCheck(name=HIERARCHY_CHECK, passed=True)]
    eps = to_latex(s.eps)
    for k in range(count):
        trial = Trial(terms[: k + 1], variable, omegas[: k + 1] if omegas else None)
        if initial and not strained:
            trial.start = initial.at
        result = check_residual(problem, s.eps, trial, k + 1)
        if not result.checked:
            raise Refused(
                Status.NOT_VERIFIED,
                f"The order-{k} term could not be evaluated at enough points, so it was not checked.",
            )
        conditions_ok = initial is None or _meets(s, initial, terms, omegas, k, variable)
        checks.append(FieldToolCheck(name=f"order {k}: the equation", passed=result.passed))
        if initial:
            checks.append(
                FieldToolCheck(name=f"order {k}: the initial conditions", passed=conditions_ok)
            )
        periodic = not strained or all(
            repeats(problem, e, variable, period) for e in terms[k].values()
        )
        if strained:
            checks.append(
                FieldToolCheck(name=f"order {k}: periodic in the strained time", passed=periodic)
            )
        if result.passed and conditions_ok and periodic:
            continue
        rows = [
            FieldToolRow(label=_label(s, k, "equation", i), latex=h.row(k, i))
            for i in range(len(problem.unknowns))
        ]
        if initial and not strained:
            rows += [
                r for r in _condition_rows(s, initial, k) if r.label == f"Order {k} conditions"
            ]
        before = (
            ""
            if k == 0
            else f" The orders before it ({'0' if k == 1 else f'0 to {k - 1}'}) are right."
        )
        if not result.passed:
            seen = result.observed
            text = f"The first order that fails is {k}: the term does not satisfy its equation."
            if seen is not None and seen >= 0:
                text += f" Put into the original equations, the expansion leaves a residual of order ${eps}^{{{seen}}}$ where ${eps}^{{{k + 1}}}$ is needed."
            if not conditions_ok:
                text += " It does not meet its initial conditions either."
        elif not periodic:
            text = (
                f"The first order that fails is {k}: the term satisfies its equation, but a secular term remains (it "
                "does not repeat after one period of the zeroth order). The frequency term of this order, and the "
                "amplitude where it is not free, have to be chosen so that no such term is needed."
            )
            if not conditions_ok:
                text += " It does not meet its initial conditions either."
        else:
            text = f"The first order that fails is {k}: the term satisfies its equation but not its initial conditions."
        return FieldToolReport(
            status=Status.OK,
            message=text
            + before
            + " The correct term is not shown; the equation it has to satisfy is.",
            rows=rows,
            checks=checks,
        )
    rows = [
        FieldToolRow(label=_label(s, count, "equation", i), latex=h.row(count, i))
        for i in range(len(problem.unknowns))
    ]
    if not strained:
        for i in range(len(problem.unknowns)):
            raw = _substituted(s, h, count, i, terms, variable)
            row = _source_row(s, h, count, i, terms, _reduced(raw, variable), variable)
            if row:
                rows.append(row)
        if initial:
            rows += [
                r
                for r in _condition_rows(s, initial, count)
                if r.label == f"Order {count} conditions"
            ]
    orders = "Order 0 is" if count == 1 else f"Orders 0 to {count - 1} are"
    message = f"{orders} right: the residual in the original equations falls as ${eps}^{{{count}}}$ (checked numerically)."
    message += (
        " The initial conditions hold as well."
        if initial
        else " No initial conditions were given, so only the equations were checked."
    )
    message += f" The equation for order {count} is next."
    return FieldToolReport(status=Status.OK, message=message, rows=rows, checks=checks)


def _reduced(raw: sp.Expr, variable: sp.Symbol) -> sp.Expr | None:
    try:
        return read(raw, Field([raw], variable), {}).expr(variable)
    except (NotClosed, ZeroDivisionError, sp.PolynomialError):
        return None


def _meets(
    s: Setup,
    initial: Initial,
    terms: Terms,
    omegas: list[sp.Expr] | None,
    k: int,
    variable: sp.Symbol,
) -> bool:
    if omegas and initial.at != 0:
        raise Refused(
            Status.UNSUPPORTED, "With the strained time the conditions must be at time 0."
        )
    at = {variable: sp.Integer(0) if omegas else initial.at}
    pairs = []
    for (u, j), value in initial.values[k].items():
        if omegas and j == 1:  # dx/dt = omega dx/dtau
            have = sum(
                (omegas[m] * sp.diff(terms[k - m][u], variable).xreplace(at) for m in range(k + 1)),
                sp.Integer(0),
            )
        else:
            have = (sp.diff(terms[k][u], variable, j) if j else terms[k][u]).xreplace(at)
        pairs.append((have, value))
    return equal_numbers(s.problem, pairs)


# --- a comparison on the user's numbers --------------------------------------------------------------------
def _compare(
    data: PerturbationSeriesInput,
    s: Setup,
    terms: Terms,
    p: lindstedt.Periodic | None,
    initial: Initial | None,
    rows: list[FieldToolRow],
) -> str:
    """Largest difference from a numerical integration at the user's numbers, at eps and eps/2."""
    import numpy as np
    from scipy.integrate import solve_ivp

    from ..notation.names import clean_name
    from ..ode.analyze import solve_highest

    problem = s.problem
    assert data.compare is not None  # noqa: S101 - set by the caller, for the type checker
    given = {clean_name(k): v for k, v in data.compare.parameters.items()}
    missing = [q.name for q in problem.parameters if q.name not in given]
    if missing:
        raise Refused(
            Status.PARSE_ERROR,
            f"The comparison needs a value for {', '.join(missing)}. Minerva does not choose numbers.",
            InputCode.MISSING_ARGUMENT,
            "compare",
            missing,
        )
    explicit, reason = solve_highest(problem)
    if explicit is None:
        return f"no numerical comparison: {reason}"
    numbers = {q: sp.Float(given[q.name], 17) for q in problem.parameters}
    t = problem.variable
    labels = [(u, j) for u in problem.unknowns for j in range(problem.orders[u])]
    result = []
    for value in (given[s.eps.name], given[s.eps.name] / 2):
        at = {**numbers, s.eps: sp.Float(value, 17)}
        series = {}
        for u in problem.unknowns:
            whole = sum((s.eps**k * term[u] for k, term in enumerate(terms)), sp.Integer(0))
            if p is not None:
                rate = sum(
                    (s.eps**k * w for k, w in enumerate(p.omegas[: len(terms)])), sp.Integer(0)
                )
                whole = whole.xreplace({p.tau: rate * t})
            series[u] = whole.xreplace(at)
        zero = float((initial.at if initial else sp.Integer(0)).xreplace(at))
        if data.compare.t_end <= zero:
            raise Refused(Status.PARSE_ERROR, "The end of the span must be after the initial time.")
        exact = {(c.unknown, c.order): c.value for c in problem.conditions} if initial else {}
        start = [
            float(exact[(u, j)].xreplace(at))
            if (u, j) in exact
            else float(sp.diff(series[u], t, j).xreplace({t: sp.Float(zero, 17)}))
            for u, j in labels
        ]
        rate_of = sp.lambdify(
            [t, *(problem.jets[label] for label in labels)],
            [e.xreplace(at) for e in explicit.rhs],
            "numpy",
        )

        def field(now: float, y: Any, rate_of: Any = rate_of) -> list[float]:
            highest = rate_of(now, *y)
            out = []
            for n, (u, j) in enumerate(labels):
                last = j + 1 == problem.orders[u]
                out.append(highest[problem.unknowns.index(u)] if last else y[n + 1])
            return out

        grid = np.linspace(zero, data.compare.t_end, 801)
        runs = [
            solve_ivp(
                field,
                (zero, data.compare.t_end),
                start,
                method="DOP853",
                t_eval=grid,
                rtol=r,
                atol=r * 1e-2,
            )
            for r in (1e-9, 1e-12)
        ]
        if not all(run.success for run in runs):
            return "no numerical comparison: the numerical integration did not reach the end of the span"
        spread = float(np.max(np.abs(runs[0].y - runs[1].y)))
        largest = 0.0
        for u in problem.unknowns:
            values = np.broadcast_to(sp.lambdify(t, series[u], "numpy")(grid), grid.shape)
            largest = max(largest, float(np.max(np.abs(values - runs[1].y[labels.index((u, 0))]))))
        if not np.isfinite(largest) or spread > 1e-5 * max(1.0, float(np.max(np.abs(runs[1].y)))):
            return "no numerical comparison: two tolerances of the numerical integration disagree"
        result.append((value, largest))
    eps, t_latex = to_latex(s.eps), to_latex(t)
    for value, largest in result:
        mantissa, _, power = f"{largest:.2e}".partition("e")
        rows.append(
            FieldToolRow(
                label=f"Largest difference from a numerical integration at {s.eps.name} = {value:g}",
                latex=rf"\max |\Delta| = {mantissa} \times 10^{{{int(power)}}}",
                condition=f"Measured for ${eps} = {value:g}$ up to ${t_latex} = {data.compare.t_end:g}$ only; not a bound.",
            )
        )
    return "numerical integration at two tolerances agrees with itself on the span you gave"
