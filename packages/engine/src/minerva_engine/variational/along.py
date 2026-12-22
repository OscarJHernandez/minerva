"""Whether paths the user gives satisfy the Euler-Lagrange equations, and what a first integral does along them.

This is for the question "is my curve a stationary one?". The expressions are the ones the caller has verified
(`firstvar`, `integrals`); here they are evaluated along the path, piece by piece between its corners. Two legs that
share only the integrand must agree on every residual: the Euler-Lagrange expression itself, and
`sum_k (-1)^k d^k/dt^k (dL/dx^(k))` with the outer derivatives taken numerically along the path. A symbolic zero is
tried as well and reported apart. Where the path has a corner, the coefficients of the boundary form (the momenta) must
have the same value on both sides (Weierstrass-Erdmann); a jump of one is a reason of its own not to be stationary.

The verdict is about the path given. The equation's solution, or a better path, is never computed or hinted at.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import mpmath as mp
import sympy as sp

from .. import nonsmooth as ns
from ..clock import TimeUp, stop_at
from ..errors import LimitError, MinervaMathError, ParseError, UnsupportedInput
from .action import conditions_of
from .firstvar import FirstVariationData
from .jets import apply_standins
from .models import AlongQuantity, AlongVerdict, PathAlong, TrialPath, VariationInput
from .numeric_setup import path_expressions, path_values, prepare
from .numerics import Numerics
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
    num = prepare(problem, data, seed=20260701, of_paths=own)
    out = []
    for n, (path, row) in enumerate(zip(data.paths, exprs, strict=True)):
        label = path.label or f"path {n + 1}"
        try:
            if isinstance(row, MinervaMathError):
                raise row
            values = path_values(problem, row, data, None)
            exact = [e.xreplace(values) for e in row]
            out.append(
                _Path(num, exact, values, deadline, data.format).judge(label, derived, integrals)
            )
        except LimitError:
            raise
        except MinervaMathError as exc:
            out.append(PathAlong(label=label, verdict="undecided", reason=str(exc)))
    return out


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
    def judge(self, label: str, derived: FirstVariationData, integrals: Integrals) -> PathAlong:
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
                        symbolic_zero=worst <= ZERO and self.symbolic(euler),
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
                        symbolic_zero=verdict == "constant"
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
