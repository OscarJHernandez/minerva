"""The equations of motion with a path put in: symbolically, at sample points, and by differentiating L or H itself.

Two routes that share no code decide what is shown. The first puts the path into the derived equations; the second
(`Differences`) never sees those equations: it differentiates the user's L or H and the user's path by central
differences at `DPS` digits. A residual is shown only if both agree on it.
"""

from __future__ import annotations

import random
import time as clock_time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Literal

import mpmath as mp
import sympy as sp

from ..clock import TimeUp, stop_at
from ..verify import _sample
from .reading import Path, System, numbers

DPS = 100
STEP = (
    mp.mpf(10) ** -12
)  # fourth-order differences, three deep: truncation near 1e-48, rounding near 1e-64
ROUTES_AGREE = mp.mpf(10) ** -25
NONZERO = mp.mpf(10) ** -40  # of the size of the terms that should cancel
POINTS = 6
SIMPLIFY_SECONDS = 1.5

Verdict = Literal["zero", "nonzero", "undecided"]


def bounded(
    work: Callable[[], sp.Expr], fallback: sp.Expr, seconds: float, deadline: float
) -> sp.Expr:
    """`work()`, or `fallback` when it takes longer than `seconds` (or raises: SymPy's simplifiers sometimes do)."""
    try:
        with stop_at(min(deadline, clock_time.monotonic() + seconds)):
            return work()
    except TimeUp:
        if clock_time.monotonic() >= deadline:
            raise
        return fallback
    except (ArithmeticError, AttributeError, NotImplementedError, TypeError, ValueError):
        return fallback


@dataclass
class Equation:
    """One equation of motion on one path."""

    left: str  # what must vanish, in LaTeX
    residual: sp.Expr  # the path put in, as derived
    terms: list[sp.Expr]  # its additive terms: the scale a zero is measured against
    shown: sp.Expr = sp.S.Zero  # simplified
    verdict: Verdict = "undecided"
    symbolic: bool = False  # the simplified residual is exactly zero
    positive_only: list[str] = field(
        default_factory=list
    )  # zero if these undeclared symbols are positive
    condition: list[sp.Expr] = field(
        default_factory=list
    )  # factors free of time whose zero removes it
    at_values: Verdict | None = None
    positive_there: list[str] = field(default_factory=list)  # the same, for `at_values`
    relative: float | None = (
        None  # largest |residual| / largest term on the interval, at the values
    )


def equations(s: System, path: Path) -> list[Equation]:
    t = s.t
    dq = [sp.diff(x, t) for x in path.q]
    if s.kind == "L":
        along = dict(
            zip([*s.q, *s.qd, *s.qdd], [*path.q, *dq, *(sp.diff(v, t) for v in dq)], strict=True)
        )
        out = []
        for q, raw in zip(s.q, s.euler, strict=True):
            name = sp.latex(q)
            left = (
                rf"\frac{{d}}{{dt}}\frac{{\partial L}}{{\partial \dot{{{name}}}}} - "
                rf"\frac{{\partial L}}{{\partial {name}}}"
            ).replace("{dt}", f"{{d{sp.latex(t)}}}")
            terms = [e.xreplace(along) for e in sp.Add.make_args(raw)]
            out.append(Equation(left, sp.Add(*terms), terms))
        return out
    along = dict(zip([*s.q, *s.p], [*path.q, *path.p], strict=True))
    out = []
    for i in range(s.n):
        q, p = sp.latex(s.q[i]), sp.latex(s.p[i])
        first = [dq[i], *(-e for e in sp.Add.make_args(sp.diff(s.function, s.p[i])))]
        second = [sp.diff(path.p[i], t), *sp.Add.make_args(sp.diff(s.function, s.q[i]))]
        for left, raw_terms in (
            (rf"\dot{{{q}}} - \frac{{\partial H}}{{\partial {p}}}", first),
            (rf"\dot{{{p}}} + \frac{{\partial H}}{{\partial {q}}}", second),
        ):
            terms = [e.xreplace(along) for e in raw_terms]
            out.append(Equation(left, sp.Add(*terms), terms))
    return out


def energy(s: System, path: Path) -> sp.Expr:
    """sum q_dot dL/dq_dot - L, or H, along the path."""
    t = s.t
    dq = [sp.diff(x, t) for x in path.q]
    if s.kind == "H":
        return s.function.xreplace(dict(zip([*s.q, *s.p], [*path.q, *path.p], strict=True)))
    h = sp.Add(*(v * sp.diff(s.function, v) for v in s.qd)) - s.function
    return h.xreplace(dict(zip([*s.q, *s.qd], [*path.q, *dq], strict=True)))


# --- is it zero? ----------------------------------------------------------------------------------
Point = dict[sp.Symbol, Any]


def _numeric(value: sp.Expr, digits: int) -> Any:
    return mp.mpmathify(sp.N(value, digits + 10))


def points(symbols: set[sp.Symbol], t: sp.Symbol, window: tuple[Any, Any] | None, seed: int) -> Any:
    """Sample points: values that respect what was declared, and a time (inside `window` when there is one)."""
    rng = random.Random(seed)  # noqa: S311 - deterministic sampling, not cryptographic
    rest = sorted(symbols - {t}, key=lambda x: x.name)
    for _ in range(60):
        at: Point = {x: _numeric(_sample(x, rng), DPS) for x in rest}
        if window is None:
            at[t] = _numeric(_sample(t, rng), DPS)
        else:
            a, b = window
            at[t] = a + (b - a) * mp.mpf(rng.uniform(0.02, 0.98))
        yield at


def _call(f: Callable[..., Any], args: Sequence[Any]) -> list[Any] | None:
    try:
        got = [mp.mpmathify(v) for v in f(*args)]
    except (ArithmeticError, TypeError, ValueError):
        return None
    return got if all(mp.isfinite(v) for v in got) else None


def decide(
    expr: sp.Expr,
    terms: Sequence[sp.Expr],
    t: sp.Symbol,
    window: tuple[Any, Any] | None = None,
    seed: int = 20261222,
    *,
    real_roots: bool = False,
) -> Verdict:
    """Whether `expr` vanishes, measured at `DPS` digits against the size of the terms that should cancel.

    With `real_roots` only points where every root and logarithm has a positive argument count.
    """
    if expr == 0:
        return "zero"
    symbols = expr.free_symbols | {t}
    for e in terms:
        symbols |= e.free_symbols
    args = sorted(symbols, key=lambda x: x.name)
    f = sp.lambdify(args, [expr, *terms], modules="mpmath")
    allowed = _roots_real(args, [expr, *terms]) if real_roots else None
    usable = 0
    for at in points(symbols, t, window, seed):
        row = [at[x] for x in args]
        if allowed is not None and not allowed(row):
            continue
        with mp.workdps(DPS):
            got = _call(f, row)
        if got is None:
            continue
        with mp.workdps(2 * DPS):  # rounding moves with the precision, a residual does not
            again = _call(f, row)
        if again is None:
            continue
        scale = sum((abs(v) for v in again[1:]), mp.mpf(0))
        value = abs(again[0])
        if value > NONZERO * scale and abs(got[0] - again[0]) <= mp.mpf(10) ** -10 * value:
            return "nonzero"
        if value > mp.mpf(10) ** (-DPS) * scale and value > mp.mpf(10) ** (-1.5 * DPS):
            return "undecided"
        usable += 1
        if usable >= POINTS:
            return "zero"
    return "undecided"


def _roots_real(args: Sequence[sp.Symbol], exprs: Sequence[sp.Expr]) -> Callable[[list[Any]], bool]:
    """Whether every root and logarithm in `exprs` has a positive argument at a point."""
    inside = {
        e.args[0]
        for whole in exprs
        for e in whole.atoms(sp.Pow, sp.log)
        if isinstance(e, sp.log) or not e.exp.is_integer
    }
    f = sp.lambdify(args, sorted(inside, key=str), modules="mpmath")

    def allowed(row: list[Any]) -> bool:
        with mp.workdps(DPS):
            got = _call(f, row)
        return got is not None and all(mp.im(v) == 0 and mp.re(v) > 0 for v in got)

    return allowed


def as_positive(exprs: Sequence[sp.Expr], t: sp.Symbol) -> tuple[list[sp.Expr], list[str]]:
    """The expressions with every parameter nothing was declared about taken positive, and their names."""
    free: set[sp.Symbol] = set().union(*(e.free_symbols for e in exprs))
    loose = sorted((x for x in free - {t} if x.is_real is None), key=lambda x: x.name)
    swap = {x: sp.Symbol(x.name, positive=True) for x in loose}
    return [e.xreplace(swap) for e in exprs], [x.name for x in loose]


def simplified(expr: sp.Expr, deadline: float) -> sp.Expr:
    """The shorter of the simplified and the factorised form; the input when neither finishes in time."""
    first = bounded(lambda: sp.simplify(expr), expr, SIMPLIFY_SECONDS, deadline)
    if first == 0 or not first.free_symbols:
        return first
    second = bounded(lambda: sp.factor(first), first, SIMPLIFY_SECONDS, deadline)
    return min((first, second), key=lambda e: (sp.count_ops(e), len(str(e))))


def zero_conditions(expr: sp.Expr, t: sp.Symbol, deadline: float) -> list[sp.Expr]:
    """Factors without the time whose vanishing removes the residual (`k - m w^2`). A bare symbol is left out:
    `A = 0` is the trivial path. Nothing is solved."""
    product = bounded(lambda: sp.factor(expr), expr, SIMPLIFY_SECONDS, deadline)
    top = sp.fraction(sp.together(product))[0]
    found = []
    for factor in sp.Mul.make_args(sp.factor_terms(top)):
        base, power = factor.as_base_exp()
        if (
            base.is_Add
            and t not in base.free_symbols
            and base.free_symbols
            and power.is_positive
            and base.is_polynomial(*base.free_symbols)
        ):
            found.append(base)
    return found


def judge(s: System, path: Path, eq: Equation, deadline: float) -> None:
    """Fill in the verdict on a smooth path: for all parameters, for positive ones, and at the user's numbers."""
    t = s.t
    eq.verdict = decide(eq.residual, eq.terms, t)
    judge_at_values(s, eq, window(s))
    if eq.verdict == "nonzero" and eq.at_values != "nonzero":  # the user's numbers come first
        swapped, names = as_positive([eq.residual, *eq.terms], t)
        if names and decide(swapped[0], swapped[1:], t, real_roots=True) == "zero":
            eq.verdict, eq.positive_only = "zero", names
            eq.symbolic = simplified(swapped[0], deadline) == 0
            return
    eq.shown = simplified(eq.residual, deadline)
    if eq.verdict == "zero":
        eq.symbolic = eq.shown == 0
        eq.shown = sp.Integer(0)
    elif eq.shown == 0:  # an exact zero the samples could not reach
        eq.verdict = "undecided"
    else:
        eq.condition = zero_conditions(eq.shown, t, deadline)


def window(s: System) -> tuple[Any, Any] | None:
    if s.lower is None or s.upper is None:
        return None
    ends = [e.xreplace(numbers(s, [e])) for e in (s.lower, s.upper)]
    if not all(e.is_number for e in ends):
        return None
    return _numeric(ends[0], DPS), _numeric(ends[1], DPS)


def judge_at_values(s: System, eq: Equation, on: tuple[Any, Any] | None) -> None:
    """The verdict for the user's numbers, and how large the residual is there. A symbol without a number (an
    amplitude) stays general; if the equation needs it positive, that is said."""
    if eq.verdict == "zero" or not s.values:
        return
    given = numbers(s, [eq.residual, *eq.terms])
    residual = eq.residual.xreplace(given)
    terms = [e.xreplace(given) for e in eq.terms]
    if not given:
        return
    if residual.has(sp.zoo, sp.nan, sp.oo):
        return
    eq.at_values = decide(residual, terms, s.t, on)
    general = any(e.free_symbols - {s.t} for e in (residual, *terms))
    if eq.at_values == "nonzero" and general:
        swapped, names = as_positive([residual, *terms], s.t)
        if names and decide(swapped[0], swapped[1:], s.t, on, real_roots=True) == "zero":
            eq.at_values, eq.positive_there = "zero", names
    if eq.at_values == "nonzero" and on is not None and not general:
        eq.relative = relative_size(residual, terms, s.t, on)


def relative_size(
    residual: sp.Expr, terms: Sequence[sp.Expr], t: sp.Symbol, on: tuple[Any, Any]
) -> float | None:
    f = sp.lambdify([t], [residual, *terms], modules="mpmath")
    worst = size = mp.mpf(0)
    with mp.workdps(30):
        for k in range(1, 200):
            got = _call(f, [on[0] + (on[1] - on[0]) * k / 200])
            if got is None:
                continue
            worst = max(worst, abs(got[0]))
            size = max(size, *(abs(v) for v in got[1:]))
    return float(worst / size) if size else None


# --- the second route -----------------------------------------------------------------------------
def _slope(f: Callable[[Any], Any], x: Any, h: Any) -> Any:
    return (8 * (f(x + h) - f(x - h)) - (f(x + 2 * h) - f(x - 2 * h))) / (12 * h)


class Differences:
    """The residuals and the energy from central differences of L (or H) and of the path, at one point."""

    def __init__(self, s: System, path: Path, at: Point, step: Any = STEP) -> None:
        self.s, self.at, self.t, self.h = s, at, at[s.t], step
        rest = sorted((x for x in at if x != s.t), key=lambda x: x.name)
        self._path = [sp.lambdify([s.t, *rest], e, modules="mpmath") for e in path.exprs]
        self._rest = [at[x] for x in rest]
        self._args = [*s.q, *(s.qd if s.kind == "L" else s.p), s.t, *rest]
        self._f = sp.lambdify(self._args, s.function, modules="mpmath")

    def x(self, i: int, t: Any) -> Any:
        return self._path[i](t, *self._rest)

    def _state(self, t: Any) -> list[Any]:
        n = self.s.n
        first = [self.x(i, t) for i in range(n)]
        if self.s.kind == "H":
            return [*first, *(self.x(n + i, t) for i in range(n))]
        return [*first, *(_slope(partial(self.x, i), t, self.h) for i in range(n))]

    def _function(self, state: Sequence[Any], t: Any) -> Any:
        return self._f(*state, t, *self._rest)

    def partial(self, k: int, t: Any) -> Any:
        state = self._state(t)

        def along(v: Any) -> Any:
            return self._function([*state[:k], v, *state[k + 1 :]], t)

        return _slope(along, state[k], self.h)

    def residuals(self) -> list[Any]:
        n, t = self.s.n, self.t
        if self.s.kind == "L":
            return [
                _slope(partial(self.partial, n + i), t, self.h) - self.partial(i, t)
                for i in range(n)
            ]
        out = []
        for i in range(n):
            out.append(_slope(partial(self.x, i), t, self.h) - self.partial(n + i, t))
            out.append(_slope(partial(self.x, n + i), t, self.h) + self.partial(i, t))
        return out

    def energy(self) -> Any:
        state = self._state(self.t)
        value = self._function(state, self.t)
        if self.s.kind == "H":
            return value
        n = self.s.n
        return sum(state[n + i] * self.partial(n + i, self.t) for i in range(n)) - value

    def size(self) -> Any:
        """What the energy is measured against."""
        return 1 + abs(self._function(self._state(self.t), self.t))


def routes_agree(
    s: System,
    path: Path,
    eqs: Sequence[Equation],
    h: sp.Expr | None,
    on: tuple[Any, Any] | None = None,
) -> bool | None:
    """The displayed residuals and energy against `Differences` at sample points; False on one disagreement, None
    when fewer than four points could be evaluated."""
    agreed = _compare(s, path, eqs, h, on, real_roots=True)
    if agreed is None and not any(eq.positive_only for eq in eqs):
        agreed = _compare(s, path, eqs, h, on, real_roots=False)
    return agreed


def _compare(
    s: System,
    path: Path,
    eqs: Sequence[Equation],
    h: sp.Expr | None,
    on: tuple[Any, Any] | None,
    *,
    real_roots: bool,
) -> bool | None:
    """With `real_roots` only where every root on the path is real: a difference across a branch cut means nothing."""
    given = numbers(s, [s.function, *path.exprs]) if on is not None else {}
    positive = any(eq.positive_only for eq in eqs)
    exprs = [s.function, *path.exprs, h if h is not None else sp.Integer(0)]
    exprs += [eq.shown for eq in eqs] + [e for eq in eqs for e in eq.terms]
    exprs = [e.xreplace(given) for e in exprs]
    if positive:
        exprs, _ = as_positive(exprs, s.t)
    function, rest = exprs[0], exprs[1:]
    m = len(path.exprs)
    system = System(s.kind, function, s.q, s.qd, s.qdd, s.p, s.t, s.assumptions, s.limits, s.fmt)
    trial = Path(path.label, rest[: s.n], rest[s.n : m])
    shown = rest[m:]  # the energy, the residuals, then the terms of every equation
    symbols: set[sp.Symbol] = {s.t}
    for e in (*shown, *trial.exprs, function):
        symbols |= e.free_symbols
    symbols -= s.variables
    if real_roots and not all(x.is_real for x in symbols):
        return None  # complex parameters: no point has real roots, and none has to
    args = sorted(symbols, key=lambda x: x.name)
    f = sp.lambdify(args, shown, modules="mpmath")
    allowed = _roots_real(args, [*shown, energy(system, trial)]) if real_roots else None

    def measure(at: Point, step: Any) -> tuple[list[Any], list[Any], list[Any], Any] | None:
        """The energy and the residuals as displayed, the same by differences, how far they may differ, and the
        rounding the differences of L (or H) carry."""
        want = _call(f, [at[x] for x in args])
        if want is None:
            return None
        try:
            numeric = Differences(system, trial, at, step)
            got = [numeric.energy() if h is not None else mp.mpf(0), *numeric.residuals()]
            size = numeric.size()
            allow = [ROUTES_AGREE * (size + abs(got[0]))]
            noise = size * mp.mpf(10) ** -mp.mp.dps / step**2
        except (ArithmeticError, TypeError, ValueError):
            return None
        if not all(mp.isfinite(v) for v in (*got, *allow)):
            return None
        place = 1 + len(eqs)
        for eq in eqs:
            size = sum((abs(v) for v in want[place : place + len(eq.terms)]), mp.mpf(0))
            place += len(eq.terms)
            allow.append(ROUTES_AGREE * (size + ROUTES_AGREE))
        shown_here = want[: 1 + len(eqs)] if h is not None else [mp.mpf(0), *want[1 : 1 + len(eqs)]]
        return shown_here, got, allow, noise

    checked = 0
    for at in points(symbols, s.t, on, 20261223):
        if allowed is not None and not allowed([at[x] for x in args]):
            continue
        with mp.workdps(DPS):
            first = measure(at, STEP)
        if first is None:
            continue
        if any(abs(g - w) > a for w, g, a in zip(*first[:3], strict=True)):
            # A real disagreement stays when the digits and the step change. Where the numbers themselves move, or
            # one term of L is so large that the others are below its rounding (the cosine of a large complex
            # argument), the point says nothing.
            with mp.workdps(DPS + 40):
                again = measure(at, STEP / 10)
            if (
                again is None
                or any(again[3] > a for a in again[2])
                or any(
                    abs(u - v) > a
                    for one, two in ((first[0], again[0]), (first[1], again[1]))
                    for u, v, a in zip(one, two, first[2], strict=True)
                )
            ):
                continue
            return False
        checked += 1
        if checked >= 5:
            return True
    return True if checked >= 4 else None
