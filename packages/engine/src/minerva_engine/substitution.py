"""Numbers put in for symbols without building a huge integer on the way.

`expr.xreplace({n: 10**10})` of `2**n` makes SymPy write out three billion digits before any limit is looked at, and
`n!` is worse. `put_in` rebuilds the tree from the leaves and refuses a power, factorial, binomial coefficient or
polygamma value that would be too large before it is evaluated.
"""

from __future__ import annotations

from collections.abc import Mapping

import sympy as sp

from .errors import LimitError

MAX_DIGITS = 200_000  # of one exact power
MAX_EXPONENT = 10_000  # of one power after the numbers are in (the parser's own bound)
MAX_ARGUMENT = 3000  # of a factorial, gamma, polygamma or zeta value (the parser's own bound)
MAX_TERM_ARGUMENT = 10_000  # of a factorial inside a sum, at the ends of its range
MAX_BINOMIAL = 10**9
MAX_WRITTEN = 4000  # digits of a number that is written out; Python refuses to print above 4300

_FACTORIALS = (sp.factorial, sp.factorial2, sp.gamma, sp.loggamma, sp.polygamma, sp.zeta)


def _digits(value: sp.Rational) -> int:
    return int(max(abs(value.p).bit_length(), value.q.bit_length()) * 0.30103) + 1


def _too_large(what: str) -> LimitError:
    return LimitError(f"with these numbers {what} is too large to evaluate exactly")


def _check(func: type[sp.Basic], args: list[sp.Basic], exponent: int, argument: int) -> None:
    if func is sp.Pow:
        base, power = args
        if not (isinstance(power, sp.Number) and power.is_finite):
            return
        if abs(power) > exponent:
            raise _too_large("a power")
        if isinstance(base, sp.Rational) and base.is_finite:
            if abs(base.p) in (0, 1) and base.q == 1:
                return
            if _digits(base) * abs(power) > MAX_DIGITS:
                raise _too_large("a power")
    elif func in _FACTORIALS:
        if any(isinstance(a, sp.Rational) and abs(a) > argument for a in args):
            raise _too_large("the argument of a factorial or a similar function")
    elif func is sp.binomial:
        n, k = args
        if isinstance(n, sp.Rational) and isinstance(k, sp.Rational):
            short = min(abs(k), abs(n - k)) if n.is_Integer else abs(k)
            if short > argument or abs(n) > MAX_BINOMIAL:
                raise _too_large("a binomial coefficient")


def _put(
    node: sp.Basic, numbers: Mapping[sp.Basic, sp.Basic], exponent: int, argument: int
) -> sp.Basic:
    if node in numbers:
        return numbers[node]
    if not node.args or not any(s in numbers for s in node.free_symbols):
        return node
    args = [_put(a, numbers, exponent, argument) for a in node.args]
    _check(node.func, args, exponent, argument)
    return node.func(*args)


def put_in(expr: sp.Expr, numbers: Mapping[sp.Symbol, sp.Expr]) -> sp.Expr:
    """`expr.xreplace(numbers)`, refusing (LimitError) what could not be evaluated in reasonable space."""
    out = _put(expr, numbers, MAX_EXPONENT, MAX_ARGUMENT)
    assert isinstance(out, sp.Expr)  # noqa: S101
    return out


def check_terms(expr: sp.Expr, longest: int) -> None:
    """Refuse a sum or product over numbers whose first or last term is too large to write out (`2^{n j}`). Ranges
    above `longest` terms are left out: they are added in floating point, term by term."""
    for node in expr.atoms(sp.Sum, sp.Product):
        for index, lower, upper in node.limits:
            if lower.is_Integer and upper.is_Integer and upper - lower < longest:
                for end in (lower, upper):
                    _put(node.function, {index: end}, MAX_DIGITS, MAX_TERM_ARGUMENT)


def can_write(expr: sp.Basic) -> bool:
    """Whether every exact number of the expression is short enough to be written out."""
    return all(
        max(abs(n.p).bit_length(), n.q.bit_length()) * 0.30103 < MAX_WRITTEN
        for n in expr.atoms(sp.Rational)
    )
