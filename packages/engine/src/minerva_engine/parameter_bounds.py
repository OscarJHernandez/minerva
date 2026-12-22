"""Numeric bounds on a parameter that the USER stated (`a > 1`, `s >= 4`, `0 < p < 1`), as a premise.

The declared assumptions of Minerva are signs, so "the mean is b/(a - 1) for a > 1" could not be asked: the
integral converges only for `a > 1` and no assumption says that. A stated bound is a premise of ONE call. It
is never inferred, never checked and never dropped: a result that was computed with it is `conditional` and
carries it (`given`).

What a bound is used for, and only that:

* a condition SymPy or the convergence analysis reports (`a > 1`) counts as met only if it is shown exactly to
  hold everywhere in the stated region (`implied`); an undecided condition is not met;
* the order of two bounds of integration is decided the same way (`decided_sign`);
* the numerical check samples only inside the region (`draw`), including values well beyond its edge.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

import sympy as sp

from .errors import ParseError
from .latexprint import to_latex
from .notation.models import InputCode

_NUMBER = r"[-+]?\d{1,12}(?:\.\d{1,12})?(?:\s*/\s*\d{1,12})?"
_RELATIONS = {
    ">": ">",
    "<": "<",
    ">=": ">=",
    "<=": "<=",
    "\\gt": ">",
    "\\lt": "<",
    "\\ge": ">=",
    "\\le": "<=",
    "\\geq": ">=",
    "\\leq": "<=",
    "\u2265": ">=",
    "\u2264": "<=",
}
_RELATION = "|".join(re.escape(k) for k in sorted(_RELATIONS, key=len, reverse=True))
_ENTRY = re.compile(rf"\s*(?P<relation>{_RELATION})\s*(?P<number>{_NUMBER})\s*")
MAX_BOUNDED = 6


def read_bound(entry: str) -> tuple[str, sp.Rational] | None:
    """(`>`, 1) for the entry `">1"`, or None when the text is not one relation with one number."""
    found = _ENTRY.fullmatch(entry)
    if found is None:
        return None
    top, _, bottom = found["number"].replace(" ", "").partition("/")
    if bottom and int(bottom) == 0:
        return None
    return _RELATIONS[found["relation"]], sp.Rational(top) / (sp.Rational(bottom) if bottom else 1)


@dataclass(frozen=True)
class Region:
    """The interval of the real line one parameter is stated to lie in."""

    low: sp.Expr = -sp.oo
    high: sp.Expr = sp.oo
    low_open: bool = True
    high_open: bool = True

    @property
    def interval(self) -> sp.Set:
        return sp.Interval(self.low, self.high, self.low_open, self.high_open)

    def flags(self) -> list[str]:
        """The sign assumptions the region implies, so SymPy can use them."""
        if self.low.is_finite and (self.low > 0 or (self.low == 0 and self.low_open)):
            return ["positive"]
        if self.low.is_finite and self.low == 0:
            return ["nonnegative"]
        if self.high.is_finite and (self.high < 0 or (self.high == 0 and self.high_open)):
            return ["negative"]
        if self.high.is_finite and self.high == 0:
            return ["nonpositive"]
        return ["real"]

    def latex(self, name: str) -> str:
        symbol = to_latex(sp.Symbol(name))
        below, above = "<" if self.low_open else r"\le", "<" if self.high_open else r"\le"
        if self.low.is_finite and self.high.is_finite:
            return f"{to_latex(self.low)} {below} {symbol} {above} {to_latex(self.high)}"
        if self.low.is_finite:
            return f"{symbol} {'>' if self.low_open else chr(92) + 'ge'} {to_latex(self.low)}"
        return f"{symbol} {above} {to_latex(self.high)}"

    def draw(self, rng: random.Random, integer: bool, wide: bool) -> sp.Expr:
        """A value inside the region: near the edge, or (`wide`) well beyond it. `integer`: whole numbers only."""
        reach = 40 if wide else 4
        if integer:
            first = int(sp.floor(self.low)) + 1 if self.low_open else int(sp.ceiling(self.low))
            last = int(sp.ceiling(self.high)) - 1 if self.high_open else int(sp.floor(self.high))
            return sp.Integer(rng.randint(first, last))
        if self.low.is_finite and self.high.is_finite:
            share = sp.Rational(rng.randint(3, 97), 100)
            return self.low + (self.high - self.low) * share
        step = sp.Rational(rng.randint(10, 100 * reach), 100)
        return self.low + step if self.low.is_finite else self.high - step


def _refused(message: str, name: str) -> ParseError:
    return ParseError(message, code=InputCode.SYNTAX, symbols=[name], recoverable=True)


def read_regions(
    bounds: dict[str, list[str]], assumptions: dict[str, list[str]]
) -> dict[str, Region]:
    """The region of every bounded name. Refuses text it cannot read, an empty region and a contradiction."""
    if len(bounds) > MAX_BOUNDED:
        raise _refused(
            f"At most {MAX_BOUNDED} parameters can have a stated bound.", next(iter(bounds))
        )
    regions: dict[str, Region] = {}
    for name, entries in bounds.items():
        low, high, low_open, high_open = -sp.oo, sp.oo, True, True
        for entry in entries:
            read = read_bound(entry)
            if read is None:
                raise _refused(
                    f"The bound on {name!r} is not one relation and one number, such as >1 or <=4.",
                    name,
                )
            relation, value = read
            is_open = relation in ("<", ">")
            if relation[0] == ">" and (value > low or (value == low and is_open)):
                low, low_open = value, is_open
            if relation[0] == "<" and (value < high or (value == high and is_open)):
                high, high_open = value, is_open
        # a declared sign is part of the region too, so `positive` with `<1` is 0 < p < 1
        declared = set(assumptions.get(name, ()))
        if declared & {"positive", "nonnegative"} and low < 0:
            low, low_open = sp.Integer(0), "positive" in declared
        if declared & {"positive"} and low == 0:
            low_open = True
        if declared & {"negative", "nonpositive"} and high > 0:
            high, high_open = sp.Integer(0), "negative" in declared
        if declared & {"negative"} and high == 0:
            high_open = True
        if low > high or (low == high and (low_open or high_open)):
            raise _refused(
                f"The stated bounds on {name!r} contradict each other or its sign.", name
            )
        region = Region(low, high, low_open, high_open)
        if "integer" in declared:
            region = _whole(region, name)
        regions[name] = region
    return regions


def _whole(region: Region, name: str) -> Region:
    """The region of an integer parameter, closed on whole numbers; refused when it holds none."""
    low, high = region.low, region.high
    if low.is_finite:
        low = sp.floor(low) + 1 if region.low_open else sp.ceiling(low)
    if high.is_finite:
        high = sp.ceiling(high) - 1 if region.high_open else sp.floor(high)
    if low > high:
        raise _refused(f"No integer lies between the stated bounds on {name!r}.", name)
    return Region(low, high, low.is_infinite, high.is_infinite)


def with_flags(
    assumptions: dict[str, list[str]], regions: dict[str, Region]
) -> dict[str, list[str]]:
    """The declared assumptions plus the signs the regions imply."""
    out = {name: list(items) for name, items in assumptions.items()}
    for name, region in regions.items():
        out[name] = list(dict.fromkeys([*out.get(name, []), *region.flags()]))
    return out


def decided_sign(expression: sp.Expr, regions: dict[sp.Symbol, Region]) -> int | None:
    """1 when `expression` is shown >= 0 everywhere in the region, -1 when <= 0, None when undecided."""
    if implied(sp.Ge(expression, 0), regions):
        return 1
    return -1 if implied(sp.Le(expression, 0), regions) else None


def implied(condition: sp.Basic, regions: dict[sp.Symbol, Region]) -> bool:
    """True only if `condition` is shown to hold everywhere in the region; undecided is False.

    One bounded parameter and no other symbol: the exact solution set of the opposite relation inside the
    interval must be empty. Several symbols: each half-line `p >= c` is written `p = c + u` with `u >= 0` and the
    relation must follow from the signs. Nothing is sampled here.
    """
    if condition is sp.true or condition is True:
        return True
    if condition is sp.false or condition is False:
        return False
    if isinstance(condition, sp.And):
        return all(implied(part, regions) for part in condition.args)
    if isinstance(condition, sp.Or) and any(implied(part, regions) for part in condition.args):
        return True
    if not isinstance(condition, sp.core.relational.Relational):
        return False
    names = condition.free_symbols
    if len(names) == 1:
        symbol = next(iter(names))
        region = regions.get(symbol)
        if region is not None and _implied_on_interval(condition, symbol, region):
            return True
    return _implied_by_signs(condition, regions)


def _implied_on_interval(condition: sp.Basic, symbol: sp.Symbol, region: Region) -> bool:
    x = sp.Dummy("x", real=True)
    try:
        opposite = sp.Not(condition.xreplace({symbol: x}))
        if opposite is sp.false:
            return True
        if opposite is sp.true:
            return False
        return bool(sp.solveset(opposite, x, region.interval) is sp.S.EmptySet)
    except (
        Exception
    ):  # SymPy raises many things for what it cannot decide: undecided is not implied
        return False


def _implied_by_signs(condition: sp.Basic, regions: dict[sp.Symbol, Region]) -> bool:
    shift: dict[sp.Symbol, sp.Expr] = {}
    for symbol, region in regions.items():
        if region.low.is_finite:
            u = sp.Dummy("u", positive=True) if region.low_open else sp.Dummy("u", nonnegative=True)
            shift[symbol] = region.low + u
        elif region.high.is_finite:
            u = (
                sp.Dummy("u", positive=True)
                if region.high_open
                else sp.Dummy("u", nonnegative=True)
            )
            shift[symbol] = region.high - u
    try:
        gap = sp.expand((condition.lhs - condition.rhs).xreplace(shift))
    except Exception:
        return False
    tests = {
        sp.Gt: gap.is_positive,
        sp.Ge: gap.is_nonnegative,
        sp.Lt: gap.is_negative,
        sp.Le: gap.is_nonpositive,
        sp.Ne: gap.is_nonzero,
    }
    return tests.get(type(condition)) is True


def split_bounds(
    assumptions: dict[str, list[str]],
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """(the sign assumptions, the numeric bounds) of a call that wrote both under `assumptions`."""
    signs = {
        name: [item for item in items if read_bound(item) is None]
        for name, items in assumptions.items()
    }
    bounds = {
        name: found
        for name, items in assumptions.items()
        if (found := [item for item in items if read_bound(item) is not None])
    }
    return {name: items for name, items in signs.items() if items}, bounds
