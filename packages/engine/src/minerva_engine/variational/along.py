"""Whether paths the user gives satisfy the Euler-Lagrange equations, and what a first integral does along them.

This is for the question "is my curve a stationary one?". The expressions are the ones the caller has verified
(`firstvar`, `integrals`); here they are evaluated along the path, piece by piece between its corners. Two legs that
share only the integrand must agree on every residual: the Euler-Lagrange expression itself, and
`sum_k (-1)^k d^k/dt^k (dL/dx^(k))` with the outer derivatives taken numerically along the path. A symbolic zero is
tried as well and reported apart. Where the path has a corner, the coefficients of the boundary form (the momenta) must
have the same value on both sides (Weierstrass-Erdmann); a jump of one is a reason of its own not to be stationary.

The equations are pointwise. Without an interval, or with constants that have no number, a smooth path is judged for
several generic choices of both (`_general`), and the end conditions are reported as not checked.

The verdict is about the path given. The equation's solution, or a better path, is never computed or hinted at.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any

import mpmath as mp
import sympy as sp

from .. import nonsmooth as ns
from ..clock import TimeUp, stop_at
from ..errors import LimitError, MinervaMathError, ParseError, UnsupportedInput
from ..verify import _sample
from .action import conditions_of
from .firstvar import FirstVariationData
from .jets import apply_standins
from .models import AlongQuantity, AlongVerdict, PathAlong, TrialPath, VariationInput
from .numeric_setup import MissingValues, path_expressions, path_values, prepare
from .numerics import Numerics, _to_mp
from .paths import numeric_value
from .setup import Problem

DPS = 60
POINTS = 13  # inside each piece, on no round fraction
ZERO = mp.mpf("1e-35")  # a residual this small against its terms is zero at DPS digits
NONZERO = mp.mpf("1e-10")  # a residual this large is not the rounding of a number in the path
LEGS = mp.mpf("1e-15")  # the two legs, against the size of the terms
SYMBOLIC_SECONDS = 1.0
CORNER = mp.mpf("1e-20")

Integrals = Sequence[tuple[str, sp.Expr]]  # (name in words, expression in the jets)


@dataclass
class _Values:
    """One expression along the path: its value and the size of its terms at each sample point."""

    values: list[Any]
    sizes: list[Any]

    @property
    def size(self) -> Any:
        return max(self.sizes, default=mp.mpf(0))


def paths_along(
    problem: Problem,
    data: VariationInput,
    derived: FirstVariationData,
    integrals: Integrals,
    deadline: float,
) -> list[PathAlong]:
    """One entry per path; a path that cannot be tested says why and never gets a verdict."""
    exprs = [_expressions(problem, p, data.format) for p in data.paths]
    own = frozenset(
        s.name for row in exprs if isinstance(row, list) for e in row for s in e.free_symbols
    ) - {problem.variable.name}
    num: Numerics | None = None
    out = []
    for n, (path, row) in enumerate(zip(data.paths, exprs, strict=True)):
        label = path.label or f"path {n + 1}"
        try:
            if isinstance(row, MinervaMathError):
                raise row
            unknown = _Unknown.of(problem, data, row)
            open_multipliers = [s.name for s in unknown.names if s.name in problem.multipliers]
            # one value of a multiplier may make the path stationary: a generic one says nothing
            if open_multipliers:
                raise MissingValues(
                    f"Give the value of the multiplier {', '.join(open_multipliers)}: whether a path is stationary "
                    "depends on it"
                )
            if any(unknown.ends) or unknown.names:
                out.append(
                    _general(problem, data, own, row, unknown, deadline, label, derived, integrals)
                )
                continue
            num = num or prepare(problem, data, seed=20260701, of_paths=own)
            values = path_values(problem, row, data, None)
            exact = [e.xreplace(values) for e in row]
            out.append(
                _Path(num, exact, values, deadline, data.format).judge(label, derived, integrals)
            )
        except (LimitError, MissingValues):
            raise
        except MinervaMathError as exc:
            out.append(PathAlong(label=label, verdict="undecided", reason=str(exc)))
    return out


# -- no interval, or constants without a number ----------------------------------------------------
SETTINGS = 4  # choices of the constants and of a stretch of the path at which it is tested
TRIES = 200
WIDTHS = (0.2, 0.6)  # of a stretch, when the interval is not given


@dataclass(frozen=True)
class _Unknown:
    """What the user left open: ends of the interval, and constants of the integrand or the path."""

    ends: tuple[bool, bool]
    names: tuple[sp.Symbol, ...]

    @staticmethod
    def of(problem: Problem, data: VariationInput, row: Sequence[sp.Expr]) -> _Unknown:
        used = set().union(*(e.free_symbols for e in row)) - {problem.variable}
        inside = {s.name for s in used}
        ends = (data.lower is None, data.upper is None)
        # `values` may give an omitted end under its default name, unless the path has a constant of that name
        lower = ends[0] and ("a" in inside or "a" not in data.values)
        upper = ends[1] and ("b" in inside or "b" not in data.values)
        defaults = {
            e for e, left in ((problem.lower, ends[0]), (problem.upper, ends[1])) if left
        } - used
        loose = {
            s for s in used | (set(problem.parameters) - defaults) if s.name not in data.values
        }
        # one name is one constant, whatever assumptions the bounds gave it
        names = {s.name: s for s in sorted(loose, key=lambda s: (s.name, s.is_real is None))[::-1]}
        return _Unknown((lower, upper), tuple(names[k] for k in sorted(names)))


def _general(
    problem: Problem,
    data: VariationInput,
    own: frozenset[str],
    row: list[sp.Expr],
    unknown: _Unknown,
    deadline: float,
    label: str,
    derived: FirstVariationData,
    integrals: Integrals,
) -> PathAlong:
    """The equations hold or fail at each point of a path, so neither the interval nor the numbers are needed.

    The path is judged as with numbers, for several choices of the open constants and stretches of the path on which
    it and the integrand are real. What needs the interval, the end conditions, is not checked, and that is said.
    """
    missing = [n for n in problem.given if n not in data.definitions]
    if missing:
        prepare(problem, data, seed=20260701, of_paths=own)  # names what it needs
    if ns.is_nonsmooth(row):
        raise UnsupportedInput(
            "a path with corners or pieces is tested piece by piece: give the interval and a number for every constant"
        )
    ends = {problem.lower, problem.upper} - _used(problem, row)
    known = _named(problem, own)
    stray = [
        n for n in data.values if n not in known and (data.sweep is None or n != data.sweep.name)
    ]
    if stray:
        raise ParseError(f"{stray[0]!r} is not a parameter of this functional")
    found: list[PathAlong] = []
    for lower, upper, numbers in _settings(problem, data, row, unknown):
        if time.monotonic() > deadline:
            raise LimitError("the path was not tested in the time available")
        kept = tuple(p for p in problem.parameters if p not in ends)
        here = replace(problem, lower=lower, upper=upper, conditions={}, parameters=kept)
        text = {s.name: str(v) for s, v in numbers.items()}
        given = {k: v for k, v in data.values.items() if k in _named(here, own)}
        filled = data.model_copy(update={"values": given | text, "sweep": None})
        num = prepare(here, filled, seed=20260701, of_paths=own | frozenset(text))
        values = path_values(here, row, filled, None)
        setting = _Path(num, [e.xreplace(values) for e in row], values, deadline, data.format)
        found.append(setting.judge(label, derived, integrals, symbolic=False))
        if len(found) == SETTINGS:
            break
    if len(found) < SETTINGS:
        raise UnsupportedInput(
            "no stretch was found on which the path and the integrand are real and finite: give the interval and the "
            "numbers of the constants"
        )
    return _together(problem, data, row, unknown, found, derived, integrals, label)


def _used(problem: Problem, row: Sequence[sp.Expr]) -> set[sp.Symbol]:
    """The symbols of the integrand and of the path: a default end `a` that is also a constant there stays one."""
    exprs = (problem.lagrangian, problem.lower_term, problem.upper_term, *row)
    return set().union(*(e.free_symbols for e in exprs))


def _named(problem: Problem, own: frozenset[str]) -> set[str]:
    return {p.name for p in problem.parameters} | own


def _settings(
    problem: Problem, data: VariationInput, row: Sequence[sp.Expr], unknown: _Unknown
) -> Iterator[tuple[sp.Expr, sp.Expr, dict[sp.Symbol, sp.Rational]]]:
    """Ends and numbers for what is open. Constants nothing was declared about are taken positive."""
    rng = random.Random(20260702)  # noqa: S311 - deterministic sampling, not cryptographic
    t = problem.variable
    jets = problem.jets
    table = {
        jets.u[i][k]: sp.diff(e, t, k) for i, e in enumerate(row) for k in range(jets.depth + 1)
    }
    # one function of t and the constants, so that a try costs an evaluation
    probe = [*row, *(problem.lagrangian.xreplace(table),) * (not problem.given)]
    known: dict[str, sp.Expr] = {}
    for e in (*probe, problem.lower, problem.upper):
        for s in e.free_symbols - {t}:
            if s.name in data.values:
                known[s.name] = numeric_value(problem, data.values[s.name], data.format)
    symbols = sorted(set().union(*(e.free_symbols for e in probe)) - {t}, key=str)
    f = sp.lambdify([t, *symbols], probe, modules="mpmath")

    def real(lo: Any, hi: Any, by_name: dict[str, sp.Expr]) -> bool:
        numbers = [_to_mp(by_name[s.name]) for s in symbols]
        for k in range(9):
            try:
                got = f(lo + (hi - lo) * k / 8, *numbers)
            except (ArithmeticError, TypeError, ValueError):
                return False
            if not all(
                mp.isfinite(v) and abs(mp.im(v)) <= mp.mpf("1e-20") * (1 + abs(v)) for v in got
            ):
                return False
        return True

    for _ in range(TRIES):
        numbers = {
            s: sp.Rational(str(round(float(_sample(_real(s), rng)), 3))) for s in unknown.names
        }
        by_name = known | {s.name: v for s, v in numbers.items()}
        ends = [
            None if left else e.xreplace({s: by_name[s.name] for s in e.free_symbols})
            for e, left in zip((problem.lower, problem.upper), unknown.ends, strict=True)
        ]
        width = sp.Rational(str(round(rng.uniform(*WIDTHS), 3)))
        if ends[0] is None and ends[1] is None:
            ends[0] = sp.Rational(str(round(rng.uniform(-2, 3), 3)))
        lower = ends[0] if ends[0] is not None else ends[1] - width
        upper = ends[1] if ends[1] is not None else ends[0] + width
        if not (lower.is_real and upper.is_real and bool(lower < upper)):
            continue
        if real(_to_mp(lower), _to_mp(upper), by_name):
            yield lower, upper, numbers


def _real(s: sp.Symbol) -> sp.Symbol:
    return s if s.is_real else sp.Symbol(s.name, positive=True)


def _together(
    problem: Problem,
    data: VariationInput,
    row: list[sp.Expr],
    unknown: _Unknown,
    found: list[PathAlong],
    derived: FirstVariationData,
    integrals: Integrals,
    label: str,
) -> PathAlong:
    """One answer from the settings: a verdict only where they do not contradict each other."""
    verdicts = {p.verdict for p in found}
    verdict: AlongVerdict = "undecided"
    reason = found[0].reason
    if len(verdicts) == 1:
        verdict = found[0].verdict
    elif "stationary" not in verdicts:
        verdict = "not_stationary"
    else:
        reason = (
            "the equations hold at some of the sampled places and constants and fail at others: give the interval and "
            "the numbers"
        )
    if verdict == "not_stationary":
        reason = (
            f"for generic values of {', '.join(s.name for s in unknown.names)}"
            if unknown.names
            else ""
        )
    quantities = []
    exprs = [*derived.euler, *(q for _, q in integrals)]
    for n, expr in enumerate(exprs):
        rows = [p.quantities[n] for p in found]
        same = {q.verdict for q in rows}
        worst = max(rows, key=lambda q: q.relative_size)
        quantities.append(
            worst.model_copy(
                update={
                    "verdict": worst.verdict
                    if len(same) == 1 or verdict != "undecided"
                    else "undecided",
                    "smallest": None,
                    "largest": None,
                    "symbolic_zero": same <= {"zero", "constant"}
                    and _exact_zero(problem, data, row, expr, derivative=n >= len(derived.euler)),
                }
            )
        )
    points = sum(p.points for p in found)
    notes = []
    names = ", ".join(s.name for s in unknown.names)
    signs = (
        " (positive where nothing was declared)"
        if any(not s.is_real for s in unknown.names)
        else ""
    )
    if unknown.names:
        notes.append(
            f"{names} {'has' if len(unknown.names) == 1 else 'have'} no value: tested for {len(found)} generic "
            f"choices{signs}; particular values can behave differently."
        )
    if any(unknown.ends):
        notes.append(
            f"no interval was given: the equations were tested at {points} sample points where the path and the "
            "integrand are real. End conditions not checked, no interval given."
        )
    elif problem.conditions:
        notes.append("end conditions not checked: they need the numbers of the constants.")
    return PathAlong(
        label=label,
        verdict=verdict,
        reason=reason,
        points=points,
        quantities=quantities,
        notes=notes,
    )


def _exact_zero(
    problem: Problem,
    data: VariationInput,
    row: Sequence[sp.Expr],
    expr: sp.Expr,
    *,
    derivative: bool,
) -> bool:
    """Whether SymPy reduces the residual (or the derivative of a first integral) to zero with the constants open."""
    if problem.given:
        return False
    jets, t = problem.jets, problem.variable
    try:
        with stop_at(time.monotonic() + SYMBOLIC_SECONDS):
            table = {
                jets.u[i][k]: sp.diff(e, t, k)
                for i, e in enumerate(row)
                for k in range(jets.depth + 1)
            }
            whole = expr.xreplace(table)
            free = whole.free_symbols - {t}
            swap = {
                s: numeric_value(problem, data.values[s.name], data.format)
                if s.name in data.values
                else _real(s)
                for s in free
            }
            whole = whole.xreplace(swap)
            return bool(sp.simplify(sp.diff(whole, t) if derivative else whole) == 0)
    except (TimeUp, MinervaMathError, TypeError, ValueError, ArithmeticError, RecursionError):
        return False
    except (NotImplementedError, AttributeError):
        return False


def prime(order: int) -> str:
    return "'" * order if order < 4 else f"^({order})"


def describe(path: PathAlong) -> list[str]:
    """The path's result in words, for the card and the tool text."""
    if path.verdict == "undecided" and not path.quantities:
        return [f"{path.label}: not tested, {path.reason}."]
    head = {
        "stationary": "stationary: every Euler-Lagrange equation holds along it",
        "not_stationary": "not stationary",
        "undecided": "undecided",
    }[path.verdict]
    parts = []
    for q in path.quantities:
        exact = " (also an exact symbolic zero)" if q.symbolic_zero else ""
        if q.kind == "euler_lagrange":
            if q.verdict == "zero":
                parts.append(f"the equation for {q.name} holds{exact}")
            else:
                parts.append(
                    f"the equation for {q.name} leaves {q.relative_size:.2g} of the size of its terms"
                )
        elif q.largest is None:  # no numbers, so no value to quote
            words = {"constant": "is constant", "not_constant": "is not constant"}
            parts.append(f"{q.name} {words.get(q.verdict, 'is constant or nearly so')}{exact}")
        elif q.verdict == "constant":
            parts.append(f"{q.name} is constant, {q.largest}{exact}")
        else:
            sure = "is not constant" if q.verdict == "not_constant" else "is constant or nearly so"
            parts.append(f"{q.name} {sure}, it runs from {q.smallest} to {q.largest}")
    reason = f" ({path.reason})" if path.reason else ""
    return [
        f"{path.label}: {head}{reason}; {'; '.join(parts)}.",
        *(f"{path.label}: {n}" for n in path.notes),
    ]


def _expressions(problem: Problem, path: TrialPath, fmt: str) -> list[sp.Expr] | MinervaMathError:
    if path.sampled:
        return UnsupportedInput("a path given by samples is not tested: give it as formulas")
    try:
        return path_expressions(problem, path, fmt)
    except ParseError as exc:
        return exc


class _Path:
    def __init__(
        self,
        num: Numerics,
        exprs: list[sp.Expr],
        values: Mapping[sp.Symbol, sp.Expr],
        deadline: float,
        fmt: str,
    ) -> None:
        self.num, self.values, self.deadline, self.fmt = num, dict(values), deadline, fmt
        self.problem = num.problem
        self.t = t = self.problem.variable
        if any(e.has(sp.zoo, sp.nan, sp.oo, -sp.oo) for e in exprs):
            raise UnsupportedInput("the path is not defined for these values (it divides by zero)")
        lower, upper = (b.xreplace(self.values) for b in (self.problem.lower, self.problem.upper))
        self.pieces = ns.split(exprs, t, lower, upper)
        if not ns.agrees_with_original(exprs, self.pieces, t):
            raise UnsupportedInput("the path could not be split into smooth pieces")
        jump = ns.jumps(self.pieces, t)
        if jump is not None:
            name = self.problem.jets.names[jump[1]]
            raise UnsupportedInput(f"{name} jumps or is infinite at {t} = {ns.shown(jump[0])}")
        self.notes = [
            f"no piece covers {t} = {ns.shown(x)}; the pieces have the same limit there, which was used."
            for x in ns.uncovered_breaks(exprs, self.pieces, t)
        ]
        jets = self.problem.jets
        self.tables = [
            {
                jets.u[i][k]: sp.diff(e, t, k)
                for i, e in enumerate(piece.exprs)
                for k in range(jets.depth + 1)
            }
            for piece in self.pieces
        ]

    def tick(self) -> None:
        if time.monotonic() > self.deadline:
            raise LimitError("the path was not tested in the time available")

    # -- evaluation
    def _numeric(self, expr: sp.Expr) -> sp.Expr:
        if self.num.replacements:
            expr = apply_standins(expr, self.num.replacements)
        return expr.xreplace(self.values)

    def function(self, expr: sp.Expr, piece: int) -> Callable[[Any], Any]:
        """`expr` (in the jets) as a function of t on one piece, from the values of the path's derivatives."""
        table = self.tables[piece]
        numeric = self._numeric(expr)
        used = [u for u in table if u in numeric.free_symbols]
        fn = sp.lambdify([self.t, *used], numeric, modules="mpmath")
        jets = [sp.lambdify(self.t, table[u], modules="mpmath") for u in used]

        def at(s: Any) -> Any:
            try:
                value = fn(s, *[g(s) for g in jets])
            except (ZeroDivisionError, ValueError, OverflowError):
                value = mp.nan
            if not mp.isfinite(value):
                raise UnsupportedInput(
                    f"the integrand or its derivatives are not defined along this path at "
                    f"{self.t} = {mp.nstr(s, 6)}"
                )
            if abs(mp.im(value)) > mp.mpf(10) ** (12 - mp.mp.dps) * (1 + abs(value)):
                raise UnsupportedInput(
                    f"the integrand is not real along this path (for example at {self.t} = {mp.nstr(s, 6)})"
                )
            return mp.re(value)

        return at

    def points(self, piece: int) -> list[Any]:
        a, b = ns.number(self.pieces[piece].lower), ns.number(self.pieces[piece].upper)
        golden = mp.mpf("0.6180339887498948482")
        return [a + (b - a) * (mp.mpf("0.02") + mp.mpf("0.96") * mp.frac(k * golden)) for k in range(1, POINTS + 1)]  # fmt: skip

    # -- the Euler-Lagrange residual
    def residual(self, euler: sp.Expr, i: int) -> _Values:
        """EL_i along the path by the derived expression, confirmed by numerical outer derivatives."""
        jets, L = self.problem.jets, self.problem.lagrangian
        out = _Values([], [])
        for piece in range(len(self.pieces)):
            derived = self.function(euler, piece)
            length = abs(ns.number(self.pieces[piece].upper) - ns.number(self.pieces[piece].lower))
            momenta = [
                self.function(jets.partial(L, i, k), piece) for k in range(jets.orders[i] + 1)
            ]
            for s in self.points(piece):
                self.tick()
                value = derived(s)
                terms = [mp.diff(p, s, k) if k else p(s) for k, p in enumerate(momenta)]
                other = mp.fsum((-1) ** k * v for k, v in enumerate(terms))
                # d^k p/dt^k is measured against p over the length of the piece: on a solution it is only noise
                size = mp.fsum(abs(v) for v in terms) + mp.fsum(
                    abs(p(s)) / length**k for k, p in enumerate(momenta) if k
                )
                if abs(value - other) > LEGS * (size + abs(value)):
                    raise UnsupportedInput(
                        "the two evaluations of the Euler-Lagrange expression along the path do not agree"
                    )
                out.values.append(value)
                out.sizes.append(size)
        return out

    def constant(self, quantity: sp.Expr) -> _Values:
        out = _Values([], [])
        parts = [self.problem.lagrangian] + [
            self.problem.jets.u[i][1] * self.problem.jets.partial(self.problem.lagrangian, i, 1)
            for i in range(self.problem.jets.count)
        ]
        for piece in range(len(self.pieces)):
            at = self.function(quantity, piece)
            terms = [self.function(p, piece) for p in parts]
            for s in self.points(piece):
                self.tick()
                value = at(s)
                out.values.append(value)
                out.sizes.append(max(abs(value), *(abs(f(s)) for f in terms)))
        return out

    def symbolic(self, expr: sp.Expr, *, derivative: bool = False) -> bool:
        """Whether SymPy reduces `expr` along every piece (or its derivative in t) to exactly zero in time."""
        try:
            with stop_at(time.monotonic() + SYMBOLIC_SECONDS):
                for table in self.tables:
                    along = self._numeric(expr).xreplace(table)
                    if sp.simplify(sp.diff(along, self.t) if derivative else along) != 0:
                        return False
                return True
        except (TimeUp, MinervaMathError, TypeError, ValueError, ArithmeticError, RecursionError):
            return False
        except (NotImplementedError, AttributeError):
            return False

    def corner_jump(self, pi: Mapping[tuple[int, int], sp.Expr]) -> str | None:
        """The first corner where a coefficient of the boundary form differs between the two sides."""
        for n, (left, right) in enumerate(pairwise(self.pieces)):
            if self.tables[n] == self.tables[n + 1]:
                continue
            for (i, j), momentum in pi.items():
                sides = []
                for piece, at, inside in (
                    (n, left.upper, left.lower),
                    (n + 1, right.lower, right.upper),
                ):
                    along = self._numeric(momentum).xreplace(self.tables[piece])
                    sides.append(ns.limit_at(along, self.t, at, inside))
                if None in sides:
                    raise UnsupportedInput(
                        f"the momenta have no finite value at the corner {self.t} = {ns.shown(left.upper)}"
                    )
                if abs(sides[0] - sides[1]) > CORNER * (1 + abs(sides[0])):
                    name = self.problem.jets.names[i]
                    return (
                        f"at the corner {self.t} = {ns.shown(left.upper)} the momentum of {name}"
                        f"{' (order ' + str(j) + ')' if j else ''} jumps from {mp.nstr(sides[0], 6)} to "
                        f"{mp.nstr(sides[1], 6)}, which a stationary path does not allow"
                    )
        return None

    # -- the verdict
    def judge(
        self,
        label: str,
        derived: FirstVariationData,
        integrals: Integrals,
        *,
        symbolic: bool = True,
    ) -> PathAlong:
        jets = self.problem.jets
        quantities = []
        with mp.workdps(DPS):
            for i, euler in enumerate(derived.euler):
                name = jets.names[i]
                got = self.residual(euler, i)
                worst = max(
                    (
                        abs(v) / s if s else abs(v)
                        for v, s in zip(got.values, got.sizes, strict=True)
                    ),
                    default=mp.mpf(0),
                )
                quantities.append(
                    AlongQuantity(
                        kind="euler_lagrange",
                        name=name,
                        verdict=_verdict(worst, "zero", "not_zero"),
                        relative_size=float(worst),
                        symbolic_zero=symbolic and worst <= ZERO and self.symbolic(euler),
                    )
                )
            for name, quantity in integrals:
                got = self.constant(quantity)
                spread = max(got.values) - min(got.values)
                worst = spread / got.size if got.size else spread
                verdict = _verdict(worst, "constant", "not_constant")
                quantities.append(
                    AlongQuantity(
                        kind="first_integral",
                        name=name,
                        verdict=verdict,
                        relative_size=float(worst),
                        smallest=mp.nstr(min(got.values), 8),
                        largest=mp.nstr(max(got.values), 8),
                        symbolic_zero=symbolic
                        and verdict == "constant"
                        and self.symbolic(quantity, derivative=True),
                    )
                )
            corner = self.corner_jump(derived.pi) if len(self.pieces) > 1 else None
        equations = [q.verdict for q in quantities if q.kind == "euler_lagrange"]
        ends = []
        for piece, at, inside in (
            (0, self.pieces[0].lower, self.pieces[0].upper),
            (-1, self.pieces[-1].upper, self.pieces[-1].lower),
        ):
            table = self.tables[piece]
            ends.append(
                [
                    [ns.limit_at(table[u], self.t, at, inside) for u in row[: jets.depth + 1]]
                    for row in jets.u
                ]
            )
        unmet = [
            f"it does not meet a condition you gave: {c.function}{prime(c.order)} at the {c.end} end is "
            f"{c.found}, not {c.required}."
            for c in conditions_of(self.problem, self.num, (ends[0], ends[1]), self.fmt)
            if not c.met
        ]
        # along a solution every first integral is constant: anything else means one of the two is wrong
        clash = all(v == "zero" for v in equations) and any(
            q.verdict == "not_constant" for q in quantities
        )
        reason = corner or ""
        whole: AlongVerdict
        if clash and corner is None:
            raise UnsupportedInput("the residual and the first integrals contradict each other")
        if "not_zero" in equations or corner:
            whole = "not_stationary"
        elif "undecided" in equations:
            whole = "undecided"
            reason = (
                "a residual is not zero, but so small that rounded numbers in the path may explain it: give them "
                "exactly"
            )
        else:
            whole = "stationary"
        return PathAlong(
            label=label,
            verdict=whole,
            reason=reason,
            points=POINTS * len(self.pieces),
            quantities=quantities,
            notes=self.notes + unmet,
        )


def _verdict(worst: Any, small: str, large: str) -> Any:
    return small if worst <= ZERO else large if worst >= NONZERO else "undecided"
