"""The action of the user's paths, by the evaluator of `variation` (corners, singular ends, two quadratures)."""

from __future__ import annotations

import re
import time as clock_time
from dataclasses import dataclass, field, replace
from typing import Any

import mpmath as mp
import sympy as sp

from .. import nonsmooth as ns
from ..clock import TimeUp, stop_at
from ..errors import LimitError, MinervaMathError
from ..integrate import definite_value
from ..variational.action import AGREE_REL, _smooth_run, _split_run
from ..variational.jets import MAX_FUNCTIONS, JetSpace
from ..variational.numerics import Numerics, _to_mp
from ..variational.setup import Problem
from .reading import Path, System, missing, numbers


@dataclass
class ActionValue:
    closed: sp.Expr | None = None  # verified by quadrature at sampled parameters
    unless: list[sp.Expr] = field(default_factory=list)  # quantities the closed form needs nonzero
    value: Any = None  # at the user's numbers
    error: Any = None
    needs: list[str] = field(default_factory=list)  # names without a number
    reason: str = ""  # why there is no number
    notes: list[str] = field(default_factory=list)
    size: Any = None  # the action the terms of L would give without cancelling: what an error is measured against


def _integrand(s: System, path: Path) -> sp.Expr:
    """L, or sum p q_dot - H, in the coordinates and velocities (and momenta when the path of p has corners)."""
    if s.kind == "L":
        return s.function
    phase = sp.Add(*(p * v for p, v in zip(s.p, s.qd, strict=True))) - s.function
    if path.solved and s.momenta is not None:
        return phase.xreplace(dict(zip(s.p, s.momenta, strict=True)))
    if path.nonsmooth:
        return phase
    return phase.xreplace(dict(zip(s.p, path.p, strict=True)))


def along(s: System, path: Path) -> sp.Expr:
    """The integrand as a function of time alone."""
    velocities = [sp.diff(x, s.t) for x in path.q]
    f = _integrand(s, path).xreplace(dict(zip([*s.q, *s.qd], [*path.q, *velocities], strict=True)))
    return f.xreplace(dict(zip(s.p, path.p, strict=True))) if path.p else f


def typical_size(s: System, path: Path) -> Any:
    """The mean of the sum of |terms of L| along the path, times the length of the interval: at the user's numbers."""
    assert s.lower is not None and s.upper is not None  # noqa: S101
    swap = dict(
        zip([*s.q, *s.qd], [*path.q, *(sp.diff(x, s.t) for x in path.q)], strict=True)
    ) | dict(zip(s.p, path.p, strict=False))
    terms = [e.xreplace(swap) for e in sp.Add.make_args(_integrand(s, path))]
    given = numbers(s, [*terms, s.lower, s.upper])
    f = sp.lambdify([s.t], [e.xreplace(given) for e in terms], modules="mpmath")
    a, b = (_to_mp(e.xreplace(given)) for e in (s.lower, s.upper))
    found = []
    for k in range(40):
        try:
            found.append(sum(abs(v) for v in f(a + (b - a) * (k + mp.mpf(1) / 3) / 40)))
        except (ArithmeticError, TypeError, ValueError):
            continue
    found = [v for v in found if mp.isfinite(v)]
    return (b - a) * mp.fsum(found) / len(found) if found else mp.mpf(0)


def _power(size: Any) -> sp.Rational:
    """The power of ten nearest to `size`; 1 for an ordinary size, or none."""
    if not mp.isfinite(size) or size <= 0 or mp.mpf("0.1") <= size <= 10:
        return sp.Integer(1)
    return sp.Integer(10) ** int(mp.nint(mp.log10(size)))


@dataclass
class Units:
    """Powers of ten in which the coordinates, the time and the action are of order one. The solver's tolerances are
    absolute: in SI units an electron's whole path is below them."""

    q: list[sp.Rational]
    t: sp.Rational
    action: sp.Rational

    @classmethod
    def of(cls, s: System, path: Path) -> Units:
        assert s.lower is not None and s.upper is not None  # noqa: S101
        a, b = (_to_mp(e.xreplace(numbers(s, [e]))) for e in (s.lower, s.upper))
        sizes = []
        for x in path.q:
            f = sp.lambdify([s.t], x.xreplace(numbers(s, [x])), modules="mpmath")
            sizes.append(mp.mpf(0))
            for k in range(20):
                try:
                    v = abs(f(a + (b - a) * (k + mp.mpf(1) / 3) / 20))
                except (ArithmeticError, TypeError, ValueError):
                    continue
                sizes[-1] = max(sizes[-1], v) if mp.isfinite(v) else sizes[-1]
        return cls([_power(v) for v in sizes], _power(b - a), _power(typical_size(s, path)))

    def system(self, s: System, L: sp.Expr) -> System:
        swap = {s.t: s.t * self.t}
        for q, v, unit in zip(s.q, s.qd, self.q, strict=True):
            swap |= {q: q * unit, v: v * unit / self.t}
        assert s.lower is not None and s.upper is not None  # noqa: S101
        return replace(
            s,
            kind="L",
            function=L.xreplace(swap) * self.t / self.action,
            lower=s.lower / self.t,
            upper=s.upper / self.t,
        )

    def path(self, s: System, path: Path) -> Path:
        q = [x.xreplace({s.t: s.t * self.t}) / unit for x, unit in zip(path.q, self.q, strict=True)]
        return replace(path, q=q, p=[x.xreplace({s.t: s.t * self.t}) for x in path.p])


def problem_of(s: System, integrand: sp.Expr, *, momenta: bool = False) -> Problem:
    """`integrand` as the functional of `variational`, on its own symbols."""
    symbols = [*s.q, *(s.p if momenta else [])]
    names = tuple(x.name for x in symbols)
    orders = (*(1 for _ in s.q), *(0 for _ in range(len(names) - s.n)))
    jets = JetSpace.build(s.t.name, names, orders, 2)
    swap: dict[sp.Basic, sp.Expr] = {s.t: jets.variable}
    for i, x in enumerate(symbols):
        swap[x] = jets.u[i][0]
        if i < s.n:
            swap[s.qd[i]] = jets.u[i][1]
    assert s.lower is not None and s.upper is not None  # noqa: S101 - callers check the interval
    lower, upper = (e.xreplace(numbers(s, [e])) for e in (s.lower, s.upper))
    body = integrand.xreplace(numbers(s, [integrand])).xreplace(swap)
    return Problem(
        jets=jets,
        lagrangian=body,
        lower=lower,
        upper=upper,
        lower_term=sp.Integer(0),
        upper_term=sp.Integer(0),
        conditions={},
        parameters=(),
        given={},
        assumptions=dict(s.assumptions),
        limits=s.limits,
        names=jets.symbol_names(),
    )


def _in_time(text: str, t: str, unit: sp.Rational) -> str:
    """The times `t = 0.5` of a message of the evaluator, in the user's own unit."""
    if unit == 1:
        return text
    number = r"-?\d[\d./]*(?:e[+-]?\d+)?"

    def back(match: re.Match[str]) -> str:
        times = [sp.Rational(x) * unit for x in match[2].split(", ")]
        return match[1] + ", ".join(ns.shown(x) for x in times)

    return re.sub(rf"((?<!\w){re.escape(t)} = )({number}(?:, {number})*)", back, text)


def number(s: System, path: Path, deadline: float) -> ActionValue:
    """The action at the user's numbers; without all of them, their names."""
    assert s.lower is not None and s.upper is not None  # noqa: S101
    out = ActionValue(needs=missing(s, [s.function, *path.exprs, s.lower, s.upper]))
    if out.needs:
        return out
    with_momenta = s.kind == "H" and path.nonsmooth and not path.solved
    if with_momenta and 2 * s.n > MAX_FUNCTIONS:
        out.reason = "the action of a path with corners in both q and p is evaluated for at most two coordinates"
        return out
    size = typical_size(s, path)
    units = Units.of(s, path)
    units.q = [sp.Integer(1)] * s.n
    if 1e-3 < units.t < 1e3:
        units.t = sp.Integer(1)
    integrand, t = _integrand(s, path), s.t.name
    s, path = units.system(s, integrand), units.path(s, path)
    problem = problem_of(s, s.function, momenta=with_momenta)
    exprs = [
        e.xreplace(numbers(s, [e])).xreplace({s.t: problem.variable})
        for e in (path.exprs if with_momenta else path.q)
    ]

    def tick() -> None:
        if clock_time.monotonic() > deadline:
            raise LimitError("the action was not evaluated to its tolerance in the time available")

    try:
        with stop_at(deadline):
            num = Numerics(problem, 20261224, values={})
            run = _smooth_run(num, exprs, {}, 1) or _split_run(num, exprs, {}, tick)
    except TimeUp:
        out.reason = "the action was not evaluated in the time available"
        return out
    except MinervaMathError as exc:
        out.reason = _in_time(str(exc), t, units.t)
        return out
    except (ArithmeticError, TypeError, ValueError):
        out.reason = "the integrand could not be evaluated along the path"
        return out
    unit = _to_mp(units.action)
    if run.integral.error * unit > AGREE_REL * max(size, abs(run.integral.value * unit)):
        out.reason = "the two quadratures did not agree"
        return out
    if mp.im(run.total) != 0:
        out.reason = "the action is not real at these numbers"
        return out
    out.value, out.error, out.notes = mp.re(run.total) * unit, run.integral.error * unit, []
    out.notes = [_in_time(n, t, units.t) for n in run.notes]
    out.size = max(size, abs(out.value))
    return out


def closed_form(s: System, path: Path, got: ActionValue, seconds: float, deadline: float) -> None:
    """A formula for the action, kept only if quadrature confirms it and it gives the number already found."""
    assert s.lower is not None and s.upper is not None  # noqa: S101
    if path.nonsmooth:
        return
    until = min(deadline, clock_time.monotonic() + seconds)
    try:
        with stop_at(until):
            f = along(s, path)
            f = sp.expand(f) if f.is_polynomial(s.t) else sp.simplify(f)
            value, _ = definite_value(
                f, s.t, s.lower, s.upper, notation="", base={}, deadline=until
            )
            if value is None:
                return
            if isinstance(value, sp.Piecewise):
                first, condition = value.args[0]
                parts = condition.args if isinstance(condition, sp.And) else (condition,)
                if not all(isinstance(c, sp.Ne) for c in parts):
                    return
                got.unless = [sp.simplify(c.lhs - c.rhs) for c in parts]
                value = first
            if value.has(sp.Piecewise, sp.Integral, sp.hyper, sp.meijerg):
                return
            tidy = sp.factor(sp.simplify(value))
    except Exception:  # only a formula beside the number; SymPy raises many things
        return
    if got.value is not None:
        there = tidy.xreplace(numbers(s, [tidy]))
        if there.free_symbols or not there.is_number:
            return
        with mp.workdps(40):
            if abs(_to_mp(there) - got.value) > mp.mpf("1e-8") * got.size:
                return
    if sp.count_ops(tidy) <= (60 if got.value is not None else 120):
        got.closed = tidy
