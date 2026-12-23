"""Reading the problem, the equation of each order, and the checks that share nothing with their derivation.

The equations of motion F_i(t, x, x', ...; eps) = 0 are expanded with x = sum_k eps^k x_k (and, for a strained time
tau = omega t, d/dt = omega d/dtau with omega = sum_k eps^k omega_k). The algebra uses SymPy's Taylor coefficients;
`check_hierarchy` instead evaluates the *original* equations on a small circle of complex eps and reads the
coefficients off with a discrete Cauchy integral, at random values of every x_k and derivative.
"""

from __future__ import annotations

import math
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import mpmath as mp
import sympy as sp

from ..errors import MinervaMathError, ParseError
from ..lagrangian import DerivationError, check_equations, derive
from ..latexparse import _GREEK
from ..latexprint import to_latex
from ..models import Limits, Status
from ..notation.models import InputCode, InputDiagnostic
from ..notation.names import clean_name
from ..ode.models import OdeInput
from ..ode.reading import OdeProblem, _display, _parse, _read_condition, read_ode
from ..ode.verification import Unevaluable, _lambdify, _parameter_values
from .algebra import NotClosed
from .models import PerturbationSeriesInput

RADIUS = mp.mpf("0.001")
COEFFICIENT_TOLERANCE = mp.mpf(10) ** -22
SETS = 4
NOT_ANALYTIC = (
    sp.Abs, sp.sign, sp.floor, sp.ceiling, sp.Piecewise, sp.Max, sp.Min, sp.Heaviside, sp.DiracDelta,
    sp.conjugate, sp.re, sp.im, sp.arg,
)  # fmt: skip


class Refused(Exception):
    def __init__(
        self,
        status: Status,
        message: str,
        code: InputCode | None = None,
        field_name: str | None = None,
        symbols: Sequence[str] = (),
    ) -> None:
        super().__init__(message)
        self.status, self.message = status, message
        self.diagnostic = (
            InputDiagnostic(
                code=code, field=field_name, symbols=list(symbols), suggestions=[], recoverable=True
            )
            if code
            else None
        )


@dataclass
class Setup:
    problem: OdeProblem
    eps: sp.Symbol
    assumptions: dict[str, list[str]]
    limits: Limits
    fmt: str
    derived: bool = False  # the equations came from a Lagrangian
    notes: list[str] = field(default_factory=list)


def _command(name: str) -> str:
    base, _, sub = name.partition("_")
    head = rf"\\(?:{base}|var{base})(?![A-Za-z])" if base in _GREEK else rf"(?<![A-Za-z\\]){base}"
    return head + (rf"_\{{?{re.escape(sub)}\}}?" if sub else "(?!_)")


def explicit_products(source: str, names: Sequence[str]) -> str:
    r"""`\lambda(1-x^2)` -> `\lambda\cdot(1-x^2)` for names that are declared parameters, never functions."""
    for name in names:
        if re.fullmatch(r"[A-Za-z]+(?:_[A-Za-z0-9]+)?", name):
            source = re.sub(
                rf"({_command(name)})\s*(?=(?:\\left\s*)?[(\[])",
                lambda m: m.group(1) + r" \cdot ",
                source,
            )
    return source


def _from_lagrangian(data: PerturbationSeriesInput, limits: Limits) -> tuple[OdeProblem, list[str]]:
    if not data.coordinates:
        raise Refused(
            Status.PARSE_ERROR,
            "Name the coordinates of the Lagrangian.",
            InputCode.MISSING_ARGUMENT,
            "coordinates",
        )
    assert data.lagrangian is not None  # noqa: S101 - set by the caller, for the type checker
    names = [clean_name(c) for c in data.coordinates]
    try:
        d = derive(data.lagrangian, names, data.time, data.assumptions, limits, data.format)
    except DerivationError as exc:
        refusal = Refused(exc.status, exc.message)
        refusal.diagnostic = exc.diagnostic
        raise refusal from exc
    if not all(v.passed for v in check_equations(d)):
        raise Refused(
            Status.NOT_VERIFIED,
            "The equations of motion of this Lagrangian did not pass their check.",
        )
    jets: dict[tuple[str, int], sp.Symbol] = {}
    orders: dict[str, int] = {}
    for i, name in enumerate(d.coordinates):
        for j, symbol in enumerate((d.q[i], d.qd[i], d.qdd[i])):
            jets[(name, j)] = symbol
        present = [j for j in range(3) if any(jets[(name, j)] in e.free_symbols for e in d.euler)]
        orders[name] = max(present, default=0)
    problem = OdeProblem(
        variable=d.t,
        unknowns=list(d.coordinates),
        orders=orders,
        jets=jets,
        sides=[(sp.expand(e), sp.Integer(0)) for e in d.euler],
        parameters=list(d.params),
        conditions=[],
        display=dict(d.names),
    )
    return problem, [n.note for n in d.normalizations if n.note]


def setup(data: PerturbationSeriesInput, limits: Limits) -> Setup:
    if bool(data.equations) == bool(data.lagrangian):
        raise Refused(
            Status.PARSE_ERROR,
            "Give either the equations of motion or a Lagrangian with its coordinates.",
            InputCode.MISSING_ARGUMENT,
            "equations",
        )
    fmt = data.format
    small = clean_name(data.small_parameter) if data.small_parameter else None
    declared = [n for n in (small, *map(clean_name, data.assumptions)) if n]
    unknown_names = [clean_name(c) for c in data.coordinates]
    products = [n for n in declared if n not in unknown_names]

    def text(source: str) -> str:
        return explicit_products(source, products) if fmt == "latex" else source

    notes: list[str] = []
    try:
        if data.lagrangian:
            source = data.model_copy(update={"lagrangian": text(data.lagrangian)})
            problem, notes = _from_lagrangian(source, limits)
        else:
            problem = read_ode(
                OdeInput(
                    equations=[text(e) for e in data.equations],
                    format=fmt,
                    unknowns=unknown_names,
                    independent=clean_name(data.time),
                    assumptions=data.assumptions,
                ),
                limits,
            )
        written = {s.name for a, b in problem.sides for s in (a - b).free_symbols}
        assumptions = {k: v for k, v in data.assumptions.items() if k not in problem.unknowns}
        assumptions.setdefault(problem.variable.name, ["real"])
        name = problem.variable.name
        t_symbol = _parse(
            f"\\{name}" if fmt == "latex" and name in _GREEK else name,
            fmt,
            assumptions,
            limits,
        )
        if t_symbol != problem.variable:  # a Lagrangian may have been read with a plain time symbol
            problem.sides = [
                (a.xreplace({problem.variable: t_symbol}), b.xreplace({problem.variable: t_symbol}))
                for a, b in problem.sides
            ]
            problem.variable = t_symbol
        for item in data.conditions:
            c = _read_condition(
                text(item), fmt, problem.unknowns, problem.variable.name, assumptions, limits
            )
            if problem.variable in c.at.free_symbols | c.value.free_symbols:
                raise ParseError("a condition's point and value cannot contain the time")
            problem.conditions.append(c)
            add_parameters(problem, c.at, c.value)
    except MinervaMathError as exc:
        from ..ops import _failure

        status, message = _failure(exc)
        refusal = Refused(status, message)
        if isinstance(exc, ParseError):
            refusal.diagnostic = exc.diagnostic("lagrangian" if data.lagrangian else "equations")
        raise refusal from exc
    if len(problem.unknowns) > 3:
        raise Refused(Status.UNSUPPORTED, "At most three unknown functions are supported.")
    if len(problem.sides) != len(problem.unknowns):
        raise Refused(
            Status.PARSE_ERROR,
            f"There are {len(problem.unknowns)} unknowns ({', '.join(problem.unknowns)}) and "
            f"{len(problem.sides)} equations: give one equation for each unknown.",
        )
    available = sorted(
        written
        - set(problem.unknowns)
        - {s.name for s in problem.jets.values()}
        - {problem.variable.name}
    )
    listed = ", ".join(available) or "none"
    if small is None:
        raise Refused(
            Status.PARSE_ERROR,
            f"Which parameter is small? The parameters are: {listed}. Minerva does not choose it.",
            InputCode.MISSING_ARGUMENT,
            "small_parameter",
            available,
        )
    eps = next((p for p in problem.parameters if p.name == small and small in written), None)
    if eps is None:
        raise Refused(
            Status.PARSE_ERROR,
            f"{small} is not a parameter of the equations (the parameters are: {listed}).",
            InputCode.UNDECLARED_SYMBOL,
            "small_parameter",
            [small],
        )
    return Setup(problem, eps, assumptions, limits, fmt, bool(data.lagrangian), notes)


def add_parameters(problem: OdeProblem, *expressions: sp.Expr) -> None:
    """New free symbols (of a condition, of the user's own terms) are parameters too."""
    for symbol in set().union(*(e.free_symbols for e in expressions)) - {problem.variable}:
        if symbol in problem.jets.values():
            raise ParseError(f"{symbol.name!r} is an unknown: a value cannot contain it")
        if symbol not in problem.parameters:
            problem.parameters.append(symbol)
    problem.parameters.sort(key=lambda s: s.name)


MAX_NAMED = 9  # subscripts a term can have


# --- the equation of each order --------------------------------------------------------------------
@dataclass
class Hierarchy:
    """left[k][i] = right[k][i]: the coefficient of eps^k of equation i. `x[(u, k, j)]` is the j-th derivative of x_k."""

    left: list[list[sp.Expr]]
    right: list[list[sp.Expr]]
    x: dict[tuple[str, int, int], sp.Symbol]
    omega: list[sp.Symbol] | None
    names: dict[sp.Symbol, str]

    def latex(self, expr: sp.Expr) -> str:
        return str(to_latex(expr, symbol_names=self.names))

    def row(self, k: int, i: int) -> str:
        return f"{self.latex(self.left[k][i])} = {self.latex(self.right[k][i])}"


def term_name(
    name: str, k: int | str, derivative: int = 0, dots: bool = True, raised: bool = False
) -> str:
    r"""The k-th term of an unknown: `x_{k}`, or `x^{(k)}` where the subscript is taken (`raised_terms`)."""
    base, _, sub = _display(name, 0).partition("_")
    sub = sub.strip("{}")
    if dots and derivative in (1, 2):
        base = rf"\{'d' * derivative}ot{{{base}}}"
    tail = "" if not derivative or (dots and derivative < 3) else "'" * derivative
    if derivative > 3:
        tail = rf"^{{({derivative})}}"
    if raised:
        term = f"{base}{f'_{{{sub}}}' if sub else ''}^{{({k})}}"
        return f"{{{term}}}{tail}" if tail else term
    return f"{base}_{{{f'{sub},{k}' if sub else k}}}{tail}"


def raised_terms(problem: OdeProblem) -> bool:
    """A constant of the user (an initial value `x_0`) or another unknown already has the name of a term."""
    unknowns = {_display(u, 0) for u in problem.unknowns}
    taken = {to_latex(p) for p in problem.parameters} | unknowns
    return any(term_name(u, k) in taken for u in problem.unknowns for k in range(MAX_NAMED + 1))


def frequency_name(problem: OdeProblem) -> str:
    taken = {p.name.partition("_")[0] for p in problem.parameters}
    return next((rf"\{n}" for n in ("omega", "Omega") if n not in taken), r"\nu")


def _taylor(expression: sp.Expr, eps: sp.Symbol, order: int) -> list[sp.Expr]:
    polynomial = expression.is_polynomial(eps)
    if polynomial and sp.count_ops(expression) < 2000:
        out = [sp.Integer(0)] * (order + 1)
        grouped: dict[int, list[sp.Expr]] = {}
        for term in sp.Add.make_args(sp.expand(expression)):
            if term == 0:
                continue
            rest, power = term.as_independent(eps, as_Add=False)
            k = 0 if power == 1 else int(sp.degree(power, eps))
            if k <= order:
                grouped.setdefault(k, []).append(rest)
        for k, terms in grouped.items():
            out[k] = sp.Add(*terms)
        return out
    out = []
    current = expression
    for k in range(order + 1):
        if k:
            current = sp.diff(current, eps)
        value = current.xreplace({eps: sp.Integer(0)})
        if value.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
            return _removable(expression, eps, order)
        out.append(sp.expand(value / sp.factorial(k)))
    return out


def _removable(expression: sp.Expr, eps: sp.Symbol, order: int) -> list[sp.Expr]:
    r"""sin(\lambda x)/\lambda is analytic although its formula is 0/0 at 0; 1/\lambda and \sqrt\lambda are not."""
    try:
        series = sp.expand(sp.series(expression, eps, 0, order + 1).removeO())
        polynomial = sp.Poly(series, eps)
        if polynomial.free_symbols_in_domain & {eps}:
            raise ValueError
        out = [sp.expand(polynomial.coeff_monomial(eps**k)) for k in range(order + 1)]
        if any(c.has(sp.zoo, sp.nan, sp.oo, -sp.oo) for c in out):
            raise ValueError
    except (ValueError, TypeError, NotImplementedError, sp.PolynomialError, AttributeError):
        raise Refused(
            Status.UNSUPPORTED,
            "No Taylor series in the small parameter was found for the equations (typically a negative or "
            "fractional power, or a logarithm, of it occurs), so an expansion in its integer powers is not "
            "possible. If only a root of it occurs, name that root as the small parameter.",
        ) from None
    return out


def expand(problem: OdeProblem, eps: sp.Symbol, order: int, strained: bool = False) -> Hierarchy:
    for left, right in problem.sides:
        if any((left - right).has(kind) for kind in NOT_ANALYTIC):
            raise Refused(
                Status.UNSUPPORTED,
                "An absolute value, a sign or another non-smooth function occurs, so the equations have no "
                "Taylor series. For a drag |v| v, state the sign of the velocity and write v^2 or -v^2.",
            )
    x: dict[tuple[str, int, int], sp.Symbol] = {}
    names: dict[sp.Symbol, str] = {}
    dots = not strained and problem.variable.name == "t"
    raised = raised_terms(problem)
    for i, u in enumerate(problem.unknowns):
        for k in range(order + 1):
            for j in range(problem.orders[u] + 1):
                symbol = sp.Symbol(f"minerva_x{i}_{k}_{j}")
                x[(u, k, j)] = symbol
                names[symbol] = term_name(u, k, j, dots, raised)
    omega = [sp.Symbol(f"minerva_w{k}") for k in range(order + 1)] if strained else None
    rate: sp.Expr = sp.Integer(1)
    if omega:
        head = frequency_name(problem)
        names.update({w: f"{head}_{{{k}}}" for k, w in enumerate(omega)})
        rate = sum((eps**k * w for k, w in enumerate(omega)), sp.Integer(0))
    replace = {
        problem.jets[(u, j)]: rate**j
        * sum((eps**k * x[(u, k, j)] for k in range(order + 1)), sp.Integer(0))
        for u in problem.unknowns
        for j in range(problem.orders[u] + 1)
    }
    coefficients = [_taylor(r.xreplace(replace), eps, order) for r in problem.residuals]
    left, right = [], []
    for k in range(order + 1):
        own = {
            x[(u, k, j)]: sp.Integer(0)
            for u in problem.unknowns
            for j in range(problem.orders[u] + 1)
        }
        rows_left, rows_right = [], []
        for per_equation in coefficients:
            whole = per_equation[k]
            rest = sp.expand(whole.xreplace(own))
            rows_left.append(sp.expand(whole - rest))
            rows_right.append(sp.expand(-rest))
        left.append(rows_left)
        right.append(rows_right)
    top = sp.Matrix(
        [[sp.diff(e, x[(u, 0, problem.orders[u])]) for u in problem.unknowns] for e in left[0]]
    )
    if any(problem.orders[u] == 0 for u in problem.unknowns) or sp.simplify(top.det()) == 0:
        raise Refused(
            Status.UNSUPPORTED,
            f"This is a singular perturbation: at ${to_latex(eps)} = 0$ the highest derivatives can no longer be "
            "solved for, so the zeroth order loses initial conditions and an expansion in powers of the "
            "parameter cannot satisfy them all. It needs a boundary layer or a rescaled time, which are "
            "not offered here.",
        )
    return Hierarchy(left, right, x, omega, names)


# --- numerical evaluation of the original equations ---------------------------------------------------
class Original:
    """The equations as written, left - right, as functions of t, the jets and the parameters (mpmath)."""

    def __init__(self, problem: OdeProblem, eps: sp.Symbol) -> None:
        self.problem = problem
        self.labels = [(u, j) for u in problem.unknowns for j in range(problem.orders[u] + 1)]
        self.args = list(problem.parameters)
        self.position = self.args.index(eps)
        jets = [problem.jets[label] for label in self.labels]
        full = [problem.variable, *jets, *self.args]
        self.residuals = [_lambdify(full, r) for r in problem.residuals]
        self.sizes = [
            _lambdify(
                full,
                sp.Tuple(*sp.Add.make_args(sp.expand(left)), *sp.Add.make_args(sp.expand(right))),
            )
            for left, right in problem.sides
        ]

    def values(self, t: Any, jets: Sequence[Any], parameters: Sequence[Any]) -> list[Any]:
        return [f(t, *jets, *parameters) for f in self.residuals]

    def scales(self, t: Any, jets: Sequence[Any], parameters: Sequence[Any]) -> list[Any]:
        return [sum(abs(v) for v in f(t, *jets, *parameters)) for f in self.sizes]

    def with_eps(self, parameters: Sequence[Any], value: Any) -> list[Any]:
        out = list(parameters)
        out[self.position] = value
        return out

    def taylor(
        self,
        k: int,
        t: Any,
        orders: dict[tuple[str, int, int], Any],
        omega: Sequence[Any] | None,
        parameters: Sequence[Any],
        points: int,
    ) -> list[Any]:
        """The coefficient of eps^k along x = sum eps^m x_m, by a Cauchy integral on |eps| = RADIUS."""
        top = max(m for _, m, _ in orders) + 1
        total = [mp.mpc(0)] * len(self.residuals)
        for s in range(points):
            unit = mp.expjpi(mp.mpf(2 * s) / points)
            e = RADIUS * unit
            rate = sum((e**m * w for m, w in enumerate(omega)), mp.mpc(0)) if omega else mp.mpf(1)
            jets = [
                rate**j * sum((e**m * orders[(u, m, j)] for m in range(top)), mp.mpc(0))
                for u, j in self.labels
            ]
            values = self.values(t, jets, self.with_eps(parameters, e))
            total = [a + v / unit**k for a, v in zip(total, values, strict=True)]
        return [a / points / RADIUS**k for a in total]


def check_hierarchy(
    problem: OdeProblem, eps: sp.Symbol, h: Hierarchy, seed: int = 20261222
) -> bool:
    """Every displayed order equation against the original equations; no symbolic differentiation."""
    order = len(h.left) - 1
    unknown_symbols = list(h.x.values())
    omega = h.omega or []
    rng = random.Random(seed)  # noqa: S311 - deterministic sampling, not cryptographic
    with mp.workdps(60):
        try:
            original = Original(problem, eps)
            shown = [
                [
                    _lambdify(
                        [problem.variable, *unknown_symbols, *omega, *original.args],
                        sp.Tuple(a, b, *sp.Add.make_args(a), *sp.Add.make_args(b)),
                    )
                    for a, b in zip(h.left[k], h.right[k], strict=True)
                ]
                for k in range(order + 1)
            ]
        except Unevaluable:
            return False
        done = 0
        for _ in range(SETS + 6):
            parameters = _parameter_values(problem, rng, wide=False)
            t = mp.mpf(rng.uniform(0.2, 2.0))
            values = {label: mp.mpf(rng.uniform(-1.5, 1.5)) for label in h.x}
            w = [mp.mpf(rng.uniform(0.4, 1.6)) for _ in omega]
            try:
                for k in range(order + 1):
                    want = original.taylor(k, t, values, w or None, parameters, order + 14)
                    for i, target in enumerate(want):
                        a, b, *terms = shown[k][i](t, *values.values(), *w, *parameters)
                        scale = sum(abs(v) for v in terms) + mp.mpf(10) ** -6
                        if not abs(a - b - target) <= COEFFICIENT_TOLERANCE * scale:
                            return False
            except (ArithmeticError, ValueError, TypeError, ZeroDivisionError, OverflowError):
                continue
            done += 1
            if done == SETS:
                return True
    return False


# --- the residual of a truncated expansion -------------------------------------------------------------
OFFSETS = ("0.4", "0.9", "1.6", "2.3")
SMALL = mp.mpf(10) ** -10
SLACK = mp.mpf("0.7")  # as in series.check_series


@dataclass
class ResidualCheck:
    passed: bool
    checked: int
    observed: int | None  # the lowest power of eps at which the residual was seen to fall


@dataclass
class Trial:
    """A truncated expansion: terms[k][u] is a function of `variable` (t, or tau = omega t)."""

    terms: list[dict[str, sp.Expr]]
    variable: sp.Symbol
    omegas: list[sp.Expr] | None = None
    start: sp.Expr = field(default_factory=lambda: sp.Integer(0))


def _power(row: Sequence[Any], floor: Any) -> int:
    """The power p of eps with which three values at eps, eps/2, eps/4 fall (99 when they are round-off)."""
    a, b, c = row
    if a <= floor:
        return 99
    if b <= floor or c <= floor:
        return 99
    ratio = min(a / b, b / c)
    if ratio <= SLACK:
        return -1
    return math.floor(float(mp.log(ratio / SLACK, 2)))


def check_residual(
    problem: OdeProblem, eps: sp.Symbol, trial: Trial, claimed: int, seed: int = 20261223
) -> ResidualCheck:
    """The truncated expansion in the *original* equations at eps = 1e-10, and at half and a quarter of it.

    With eps this small an error of one part in a million in the last retained term already dominates the
    truncation error, so the residual would fall with a lower power than eps^claimed.
    """
    digits = 60 + 11 * (claimed + 2)
    top = len(trial.terms)
    rng = random.Random(seed)  # noqa: S311
    lowest: int | None = None
    checked = 0
    with mp.workdps(digits):
        floor = mp.mpf(10) ** -(digits - 18)
        try:
            original = Original(problem, eps)
            functions = {
                (u, k, j): _lambdify(
                    [trial.variable, *original.args],
                    sp.diff(trial.terms[k][u], trial.variable, j) if j else trial.terms[k][u],
                )
                for u, j in original.labels
                for k in range(top)
            }
            omegas = [_lambdify(original.args, w) for w in trial.omegas or []]
            start = _lambdify(original.args, trial.start)
        except Unevaluable:
            return ResidualCheck(False, 0, None)
        for _ in range(SETS + 8):
            if checked >= SETS:
                break
            parameters = original.with_eps(_parameter_values(problem, rng, wide=False), mp.mpf(0))
            at = mp.mpf(OFFSETS[checked % len(OFFSETS)])
            try:
                point = start(*parameters) + at
                w = [f(*parameters) for f in omegas]
                rows: list[list[Any]] = []
                scales: list[Any] = []
                values = {label: f(point, *parameters) for label, f in functions.items()}
                for e in (SMALL, SMALL / 2, SMALL / 4):
                    rate = sum((e**k * v for k, v in enumerate(w)), mp.mpf(0)) if w else mp.mpf(1)
                    jets = [
                        rate**j * sum((e**k * values[(u, k, j)] for k in range(top)), mp.mpf(0))
                        for u, j in original.labels
                    ]
                    # an autonomous equation when the time is strained, so its value does not matter then
                    now = original.with_eps(parameters, e)
                    scales = scales or [
                        max(s, mp.mpf(10) ** -12) for s in original.scales(point, jets, now)
                    ]
                    rows.append(
                        [
                            abs(v) / s
                            for v, s in zip(original.values(point, jets, now), scales, strict=True)
                        ]
                    )
            except (ArithmeticError, ValueError, TypeError, ZeroDivisionError, OverflowError):
                continue
            checked += 1
            for i in range(len(rows[0])):
                p = _power([row[i] for row in rows], floor)
                lowest = p if lowest is None else min(lowest, p)
    passed = checked >= SETS and lowest is not None and lowest >= claimed
    return ResidualCheck(passed, checked, lowest)


def equal_numbers(
    problem: OdeProblem, pairs: Sequence[tuple[sp.Expr, sp.Expr]], seed: int = 20261224
) -> bool:
    """Every pair agrees at sampled parameters, 60 digits (used for the initial conditions)."""
    rng = random.Random(seed)  # noqa: S311
    with mp.workdps(60):
        try:
            functions = [
                (_lambdify(problem.parameters, a), _lambdify(problem.parameters, b))
                for a, b in pairs
            ]
        except Unevaluable:
            return False
        done = 0
        for _ in range(10):
            parameters = _parameter_values(problem, rng, wide=False)
            try:
                for f, g in functions:
                    a, b = f(*parameters), g(*parameters)
                    if not abs(a - b) <= mp.mpf(10) ** -30 * max(mp.mpf(1), abs(a), abs(b)):
                        return False
            except (ArithmeticError, ValueError, TypeError, ZeroDivisionError, OverflowError):
                continue
            done += 1
            if done == 3:
                return True
    return False


def repeats(problem: OdeProblem, function: sp.Expr, variable: sp.Symbol, period: sp.Expr) -> bool:
    """The function takes the same values one period later, at sampled parameters (60 digits)."""
    points = [sp.Rational(n, 10) for n in (4, 13, 27)]
    return equal_numbers(
        problem,
        [
            (function.xreplace({variable: at + period}), function.xreplace({variable: at}))
            for at in points
        ],
    )


# --- initial conditions -------------------------------------------------------------------------------
@dataclass
class Initial:
    at: sp.Expr
    values: list[dict[tuple[str, int], sp.Expr]]  # per order of eps
    general: bool  # nothing was given: the constants of the zeroth order are free


def initial_data(s: Setup, order: int, *, complete: bool) -> Initial:
    """The given conditions, each expanded in the small parameter; free constants when there are none."""
    problem, eps = s.problem, s.eps
    labels = [(u, j) for u in problem.unknowns for j in range(problem.orders[u])]
    if not problem.conditions:
        taken = {p.name for p in problem.parameters} | {f"{u}_" for u in problem.unknowns}
        prefix = next(c for c in "CKB" if not any(n.startswith(f"{c}_") for n in taken))
        constants = {
            label: sp.Symbol(f"{prefix}_{i + 1}", real=True) for i, label in enumerate(labels)
        }
        add_parameters(problem, *constants.values())
        rest: list[dict[tuple[str, int], sp.Expr]] = [
            dict.fromkeys(labels, sp.Integer(0)) for _ in range(order)
        ]
        return Initial(sp.Integer(0), [dict(constants), *rest], True)
    at = problem.conditions[0].at
    given: dict[tuple[str, int], sp.Expr] = {}
    for c in problem.conditions:
        if sp.simplify(c.at - at) != 0:
            raise Refused(
                Status.UNSUPPORTED,
                "The conditions must all be at one time (an initial-value problem).",
            )
        if eps in c.at.free_symbols:
            raise Refused(
                Status.UNSUPPORTED, "The initial time cannot depend on the small parameter."
            )
        if (c.unknown, c.order) in given:
            raise Refused(Status.PARSE_ERROR, "A condition is given twice.")
        if (c.unknown, c.order) not in labels:
            raise Refused(
                Status.PARSE_ERROR, "A condition is on a derivative that the equations determine."
            )
        given[(c.unknown, c.order)] = c.value
    missing = [f"{_display(u, j)}({to_latex(at)})" for u, j in labels if (u, j) not in given]
    if missing and complete:
        raise Refused(
            Status.PARSE_ERROR,
            f"Some initial conditions are missing: {', '.join(missing)}. Give them all, or none to keep "
            "general constants. Minerva does not choose them.",
            InputCode.MISSING_ARGUMENT,
            "conditions",
        )
    values: list[dict[tuple[str, int], sp.Expr]] = [{} for _ in range(order + 1)]
    for label, value in given.items():
        for k, coefficient in enumerate(_taylor(value, eps, order)):
            values[k][label] = coefficient
    return Initial(at, values, False)


__all__ = ["Hierarchy", "Initial", "NotClosed", "Original", "Refused", "Setup", "Trial"]
