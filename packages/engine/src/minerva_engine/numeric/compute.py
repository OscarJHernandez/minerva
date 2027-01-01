"""Exact numbers from the user's numbers, each confirmed by a second implementation (operation `numeric`).

Seven actions, all about numbers the USER gave; none states an identity (`regression` and `evaluate_rows` are in
`regression.py`: ordinary least squares on data columns, exact normal equations against an mpmath QR, and one
expression for each row with its sum or sum of squares):

* `evaluate`: an expression at given values. Exact route: the values as exact rationals put into the parsed tree
  (`xreplace`, SymPy's exact arithmetic, a bounded tidy). Independent route: the ORIGINAL parsed expression run
  through mpmath at `DPS` digits on the same rationals (`lambdify`, no simplification). The shown exact value is
  compared with it; a disagreement is `not_verified` and nothing is shown. A division by zero, a logarithm of zero
  or any other undefined point (on both routes, including a denominator the parser cancelled while reading, such
  as x/x at x = 0) is a typed refusal `undefined_at_values`, never NaN and never a value.
* `summary`: count, sum, mean, median, min, max and the population and/or sample variance and standard deviation
  of a list. Exact route: `Fraction` arithmetic, the variance from the one-pass sum of squares. Independent route:
  mpmath at `DPS` digits with a two-pass variance (a different formula), and NumPy float64 for the order
  statistics (median, min, max). The variance kind is the caller's: `both` reports both, each labelled.
* `distances`: Euclidean distances between the points, or from each point to each center with the nearest
  center(s) by exact comparison (ties all listed). Exact: squared distances as fractions, the distance as the
  exact square root. Independent: mpmath square root of an mpmath sum.
* `classification`: precision, recall, F1 and (with true negatives) accuracy of a binary confusion matrix, as
  exact fractions; independent: mpmath, F1 as the harmonic mean of precision and recall (a different formula from
  the exact 2 TP / (2 TP + FP + FN)). A quantity whose denominator is zero is listed as not defined, with why.

* `root` (`roots.py`): one root of one equation in one unknown inside a bracket the user gives, found numerically
  (bisection against the Illinois method), shown only if a sign change around it is confirmed at 60 and 120 digits;
  several roots, no sign change, a pole and an undefined point are typed refusals. Never an exact value.

Sizes are bounded by `models.NumericInput`; numbers are integers, decimals (read exactly: 0.1 is 1/10) or
fractions, at most `MAX_NUMBER_CHARS` characters with an exponent of at most `MAX_EXPONENT`.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from fractions import Fraction
from typing import Any

import mpmath as mp
import numpy as np
import scipy.special
import sympy as sp
from sympy.functions.elementary.hyperbolic import HyperbolicFunction

from ..build import MAX_NARROW_ARGUMENT, RESERVED_NAMES
from ..errors import LimitError, MinervaMathError, diagnostic_of
from ..latexprint import to_latex
from ..models import ExpressionInput, Limits, Status
from ..notation.models import InputDiagnostic
from ..ops import parse_expression
from ..substitution import can_write, put_in
from .models import (
    MAX_EXPONENT,
    Assignment,
    Counts,
    NumericCheck,
    NumericInput,
    NumericReason,
    NumericResult,
    NumericValue,
    RealSign,
)

DPS = 80  # digits of the independent mpmath route
TOL = mp.mpf("1e-50")  # relative agreement required between the exact value and the mpmath route
FLOOR = mp.mpf("1e-70")  # absolute: below this both are zero to the precision of the inputs
FLOAT_TOL = 1e-12  # relative agreement of the NumPy float64 order statistics
SPECIAL = frozenset({"digamma", "zeta"})  # special functions read here, of real arguments only
SPECIAL_TOL = 1e-9  # mpmath against SciPy for one special-function value
RETRY_DPS = (
    400  # a zero divisor at `DPS` digits may be a cancellation (1/(sqrt(x^2 + 1) - x) at x = 10^50)
)
TIDY_OPS = 60  # the exact value is tidied by `simplify` only below this many operations
TIDY_NUMBER = 100  # with a logarithm and a larger numerator or denominator, the logarithms are left as they are

MP_ROUTE = f"mpmath at {DPS} digits on the original expression (no simplification)"
SUMMARY_ROUTE = f"mpmath at {DPS} digits (two-pass variance) and NumPy float64 (median, min, max)"
DISTANCE_ROUTE = f"mpmath at {DPS} digits (square root of a floating sum)"
CLASSIFICATION_ROUTE = f"mpmath at {DPS} digits (F1 as the harmonic mean of precision and recall)"
NOT_IDENTITY = "a numerical fact about the given numbers, computed exactly; not an identity"

_DECIMAL = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_FRACTION = re.compile(r"[+-]?\d+/\d+")
_EXPONENT = re.compile(r"[eE]([+-]?\d+)")

_FACTS = (
    "positive",
    "negative",
    "nonnegative",
    "nonpositive",
    "nonzero",
    "zero",
    "integer",
    "real",
)


class NumericRefusal(MinervaMathError):
    def __init__(
        self,
        status: Status,
        reason: NumericReason,
        message: str,
        diagnostic: InputDiagnostic | None = None,
    ) -> None:
        super().__init__(message)
        self.status, self.reason, self.diagnostic = status, reason, diagnostic


class _Undefined:
    """The independent route met a division by zero or a non-finite value."""


UNDEFINED = _Undefined()


# ------------------------------------------------------------------------------------------- numbers


_PRODUCT = re.compile(rf"{_DECIMAL.pattern}(?:\s*[*]\s*{_DECIMAL.pattern}){{1,3}}")
_UNSIGNED = r"(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
_TERM = rf"(?:\d+/\d+|{_UNSIGNED}(?:\s*[*]\s*{_UNSIGNED}){{0,3}})"
# `6.37e6 + 4.2e6`, `1 - 0.25`: at most eight plain numbers, products or fractions added or subtracted. An
# exponent belongs to its number (`1e-3` is one term), and nothing with a letter or a bracket matches.
_SUM = re.compile(rf"[+-]?\s*{_TERM}(?:\s*[+-]\s*{_TERM}){{1,7}}")
_SUM_TERM = re.compile(rf"([+-]?)\s*({_TERM})")
# A number followed by letters or a symbol that is a unit (`10 Pa`, `473 K`, `5896 \\AA`, `3 m/s`, `2 kg`).
_WITH_UNIT = re.compile(
    rf"{_DECIMAL.pattern}\s*(?:\\,|\\ )?\s*(?:\\(?:text|mathrm)\{{)?[A-Za-z\\\u00b0\u00b5\u03a9\u00c5%]"
)


def read_number(text: str, what: str = "a value") -> Fraction:
    """An integer, a decimal (exactly: 0.1 is 1/10), a fraction p/q, a product of such numbers (`23*1.66e-27`) or a
    sum or difference of those (`6.37e6 + 4.2e6`), computed exactly: the value read is shown. Anything else is
    refused; a number with a unit says so."""
    source = text.strip()
    if _PRODUCT.fullmatch(source):
        product = Fraction(1)
        for factor in source.split("*"):
            product *= read_number(factor, what)
        return product
    if _SUM.fullmatch(source):
        total = Fraction(0)
        for sign, term in _SUM_TERM.findall(source):
            total += -read_number(term, what) if sign == "-" else read_number(term, what)
        return total
    if _FRACTION.fullmatch(source):
        numerator, denominator = source.split("/")
        if int(denominator) == 0:
            raise NumericRefusal(
                Status.PARSE_ERROR, "invalid_number", f"{what}: a fraction with denominator zero"
            )
        return Fraction(int(numerator), int(denominator))
    if _DECIMAL.fullmatch(source):
        found = _EXPONENT.search(source)
        if found and abs(int(found.group(1))) > MAX_EXPONENT:
            raise NumericRefusal(
                Status.PARSE_ERROR,
                "invalid_number",
                f"{what}: the exponent may be at most {MAX_EXPONENT} in size",
            )
        return Fraction(source)
    if _WITH_UNIT.match(source):
        raise NumericRefusal(
            Status.PARSE_ERROR,
            "invalid_number",
            f"{what} is a bare number (got {source[:40]!r}, which has a unit or a word after it): a unit "
            "is not part of a value, so give the number alone in the unit the formula uses; whether the "
            "units are consistent is the job of `check_units`",
        )
    raise NumericRefusal(
        Status.PARSE_ERROR,
        "invalid_number",
        f"{what} must be an integer, a decimal or a fraction such as 3/4 (got {source[:40]!r})",
    )


# `\\sqrt{3}`, `1/\\sqrt{2\\pi}`, `sqrt(3)/2`: numbers, pi, roots, fractions, products, powers and brackets, nothing
# else. A letter of any other kind (a unit, a symbol, `e`, `i`) does not match, so it is refused as before.
_CONSTANT = re.compile(
    r"(?:\\(?:sqrt|frac|pi|left|right|cdot)(?![A-Za-z])|(?<![A-Za-z\\])(?:sqrt(?=\s*\()|pi)(?![A-Za-z])"
    r"|[\d.\s+\-*/^(){}])+"
)
MAX_CONSTANT = 80


def _constant(text: str, limits: Limits) -> sp.Expr | None:
    """The exact real number a value such as `\\sqrt{3}` writes, or None if it is not one of this closed form."""
    source = text.strip()
    if len(source) > MAX_CONSTANT or not re.search(r"sqrt|pi", source):
        return None
    if _CONSTANT.fullmatch(source) is None:
        return None
    try:
        value = parse_expression(
            ExpressionInput(input=source, format="latex" if "\\" in source else "text"), limits
        )
    except MinervaMathError:
        return None
    if not isinstance(value, sp.Expr) or value.free_symbols or _is_undefined(value):
        return None
    return value if value.is_real is True and value.is_finite is True else None


def _rational(value: Fraction) -> sp.Rational:
    return sp.Rational(value.numerator, value.denominator)


def _mpf(value: Fraction) -> mp.mpf:
    return mp.mpf(value.numerator) / value.denominator


def _number_mpf(value: Fraction | sp.Expr) -> mp.mpf:
    """The value at the working precision: a constant is evaluated by mpmath from its own tree."""
    if isinstance(value, Fraction):
        return _mpf(value)
    return mp.mpf(sp.lambdify([], value, modules="mpmath")())


def _terminating(value: sp.Rational, digits: int) -> str | None:
    """The exact decimal of a rational whose decimal expansion ends within `digits` significant digits."""
    if not can_write(value):
        return None
    q = int(value.q)
    twos = fives = 0
    while q % 2 == 0:
        q //= 2
        twos += 1
    while q % 5 == 0:
        q //= 5
        fives += 1
    if q != 1:
        return None
    places = max(twos, fives)
    scaled = abs(int(value.p)) * 10**places // int(value.q)
    text = str(scaled).rjust(places + 1, "0")
    whole, frac = text[: len(text) - places], text[len(text) - places :]
    if len(whole.lstrip("0") + frac) > digits:
        return None
    sign = "-" if value < 0 else ""
    return f"{sign}{whole}.{frac}" if places else f"{sign}{whole}"


def _part(value: sp.Expr, digits: int) -> str:
    """One real part: exactly when it terminates within `digits`, else rounded to `digits` significant digits."""
    if value.is_Rational:
        exact = _terminating(value, digits)
        if exact is not None:
            return exact
    with mp.workdps(digits + 20):
        return str(mp.nstr(mp.mpf(str(sp.N(value, digits + 20))), digits, strip_zeros=False))


def _decimal(value: sp.Expr, digits: int) -> str:
    """The value to `digits` significant digits; a decimal that ends sooner (an integer, 4/5) is written exactly."""
    re_part, im_part = value.as_real_imag()
    if im_part == 0:
        return _part(re_part, digits)
    imag = _part(sp.Abs(im_part), digits)
    sign = "-" if bool(im_part.is_negative) else "+"
    if re_part == 0:
        return f"{'-' if sign == '-' else ''}{imag} i"
    return f"{_part(re_part, digits)} {sign} {imag} i"


def _value(key: str, label: str, exact: sp.Expr, digits: int) -> NumericValue:
    return NumericValue(
        key=key,
        label=label,
        exact_latex=to_latex(exact) if can_write(exact) else None,
        exact_text=str(exact) if can_write(exact) else None,
        decimal=_decimal(exact, digits),
        rational=bool(exact.is_Rational),
    )


def _as_mpc(exact: sp.Expr) -> mp.mpc:
    with mp.workdps(DPS + 10):
        re_part, im_part = sp.N(exact, DPS + 10).as_real_imag()
        return mp.mpc(mp.mpf(str(re_part)), mp.mpf(str(im_part)))


class _Comparison:
    """Every exact value against its independent value; one disagreement and nothing is shown."""

    def __init__(self, route: str) -> None:
        self.check = NumericCheck(route=route)
        self.worst = mp.mpf(0)

    def mp(self, exact: sp.Expr, independent: Any, *, allow_absolute_floor: bool = True) -> None:
        with mp.workdps(DPS + 10):
            a, b = _as_mpc(exact), mp.mpc(independent)
            gap = abs(a - b)
            scale = max(abs(a), abs(b))
            ok = gap <= TOL * scale or (allow_absolute_floor and gap <= FLOOR)
            rel = gap / scale if scale > 0 else mp.mpf(0)
        self._count(ok, rel)

    def float(self, exact: sp.Expr, independent: float) -> None:
        a = float(sp.N(exact, 30))
        gap = abs(a - independent)
        scale = max(abs(a), abs(independent))
        ok = gap <= FLOAT_TOL * scale or gap == 0.0
        self._count(ok, mp.mpf(gap / scale) if scale > 0 else mp.mpf(0))

    def same(self, ok: bool) -> None:
        self._count(ok, mp.mpf(0))

    def _count(self, ok: bool, rel: Any) -> None:
        self.check.compared += 1
        self.check.agreed += int(ok)
        self.worst = max(self.worst, rel)

    def done(self) -> NumericCheck:
        self.check.passed = self.check.compared > 0 and self.check.agreed == self.check.compared
        self.check.max_relative_difference = float(self.worst)
        return self.check


# ------------------------------------------------------------------------------------------- evaluate


def _clean_name(name: str) -> str:
    """`\\sigma` -> `sigma`, `x_{1}` -> `x_1`: the name as the parser makes the symbol."""
    return re.sub(r"[\\{}\s]", "", name)


def match_underscores[V](
    given: dict[str, V], names: Collection[str]
) -> tuple[dict[str, V], list[str]]:
    """A value under `n1` is the value of `n_1` (and the other way round) when nothing else can be meant: the
    expression has no symbol `n1`, no value was given for `n_1`, and no other key or symbol is spelt alike. Each such
    reading is returned as a note."""
    spelt: dict[str, list[str]] = {}
    for name in {*given, *names}:
        spelt.setdefault(name.replace("_", ""), []).append(name)
    out, notes = dict(given), []
    for alike in sorted(sorted(v) for v in spelt.values()):
        keys = [n for n in alike if n in given and n not in names]
        symbols = [n for n in alike if n in names and n not in given]
        if len(alike) == 2 and len(keys) == 1 and len(symbols) == 1:
            out[symbols[0]] = out.pop(keys[0])
            notes.append(f"the value given for {keys[0]} was read as the value of {symbols[0]}")
    return out, notes


def _is_undefined(value: sp.Expr) -> bool:
    return bool(
        value.has(sp.zoo, sp.nan, sp.oo, -sp.oo) or value.is_finite is False or not value.is_number
    )


def _tidy(value: sp.Expr) -> sp.Expr:
    """`simplify`, kept away from what it turns into integers with millions of digits when a large number is present.

    It combines `c log a` into `log(a^c)` (c = 1226079/354772: 7 s and more for one evaluation), splits `2^(p/q)`
    into `2^(p//q) 2^(r/q)`, and expands hyperbolic functions of a long decimal without end. So each logarithm and
    each power with a large exponent is an opaque symbol while the rest is tidied, and hyperbolic functions are
    written with exponentials, which it handles.
    """
    if not any(_is_large(n) for n in value.atoms(sp.Rational)):
        return sp.simplify(value)
    opaque = value.atoms(sp.log) | {
        p for p in value.atoms(sp.Pow) if p.exp.is_Rational and _is_large(p.exp)
    }
    hidden = {part: sp.Dummy() for part in opaque}
    out = value.xreplace(hidden)
    if out.has(HyperbolicFunction):
        out = out.rewrite(sp.exp)
    return sp.simplify(out).xreplace({d: part for part, d in hidden.items()})


def _is_large(n: sp.Rational) -> bool:
    return bool(max(abs(n.p), n.q) > TIDY_NUMBER)


def _exact_value(expr: sp.Expr, values: Mapping[sp.Symbol, sp.Expr]) -> sp.Expr:
    """The exact route: the exact values put into the tree, then a bounded tidy (kept only if it is shorter)."""
    value = put_in(expr, values)
    if not _is_undefined(value) and sp.count_ops(value) <= TIDY_OPS:
        tidy = _tidy(value)
        if sp.count_ops(tidy) < sp.count_ops(value):
            value = tidy
    return value


def _independent_value(
    expr: sp.Expr, symbols: Sequence[sp.Symbol], values: Sequence[Fraction | sp.Expr]
) -> mp.mpc | _Undefined | None:
    """The original expression through mpmath on the same values; None if mpmath cannot evaluate it."""
    try:
        function: Callable[..., Any] = sp.lambdify(
            list(symbols), expr, modules="mpmath", dummify=True
        )
    except (SyntaxError, TypeError, NameError, KeyError):
        return None
    out = _run(function, values, DPS)
    return _run(function, values, RETRY_DPS) if out is UNDEFINED else out


def _run(
    function: Callable[..., Any], values: Sequence[Fraction | sp.Expr], dps: int
) -> mp.mpc | _Undefined | None:
    with mp.workdps(dps):
        try:
            out = mp.mpc(function(*(_number_mpf(v) for v in values)))
        except ZeroDivisionError:
            return UNDEFINED
        except (TypeError, ValueError, OverflowError, AttributeError, NameError):
            return None
        if not (mp.isfinite(out.real) and mp.isfinite(out.imag)):
            return UNDEFINED
        return out


def special_arguments(expr: sp.Expr) -> list[tuple[sp.Expr, tuple[sp.Expr, ...]]]:
    """Every digamma and zeta value of the expression with its arguments."""
    return [
        *((n, tuple(n.args)) for n in expr.atoms(sp.zeta)),
        *((n, tuple(n.args[1:])) for n in expr.atoms(sp.polygamma) if n.args[0] == 0),
    ]


def special_refusal() -> NumericRefusal:
    return NumericRefusal(
        Status.UNSUPPORTED,
        "parse_error",
        f"digamma and zeta are evaluated here for real arguments up to {MAX_NARROW_ARGUMENT} in "
        "size; complex_plane (action value) evaluates them at a complex point",
    )


def _special_agrees(expr: sp.Expr, values: Mapping[sp.Symbol, sp.Expr]) -> bool:
    """Every digamma and zeta of the expression, at its argument, by mpmath and again by SciPy.

    The exact route and the mpmath route both evaluate these functions with mpmath, so SciPy is the independent
    one. A non-real argument and an argument above `MAX_NARROW_ARGUMENT` are refusals. At a pole the routes decide;
    an argument that double precision cannot tell from a pole has no second value, so nothing is shown.
    """
    for node, arguments in special_arguments(expr):
        exact = [put_in(a, values) for a in arguments]
        numbers = [sp.N(a, 40) for a in exact]
        if not all(x.is_real and abs(x) <= MAX_NARROW_ARGUMENT for x in numbers):
            raise special_refusal()
        floats = [float(x) for x in numbers]
        digamma = isinstance(node, sp.polygamma)
        with mp.workdps(40):
            points = [mp.mpf(str(x)) for x in numbers]
            try:
                mine = mp.digamma(*points) if digamma else mp.zeta(*points)
            except (ValueError, ZeroDivisionError):
                continue
        if not mp.isfinite(mine):
            continue
        other = float(scipy.special.digamma(*floats) if digamma else scipy.special.zeta(*floats))
        if not math.isfinite(other):
            return False
        if not abs(mine - other) <= SPECIAL_TOL * max(1.0, abs(other)):
            return False
    return True


def vanishing(denominators: Sequence[sp.Expr], values: Mapping[sp.Symbol, sp.Expr]) -> bool:
    """Whether something divided by while reading is zero or undefined at these values."""
    return any(_is_undefined(at) or at == 0 for at in (put_in(d, values) for d in denominators))


def _check_assumptions(symbol: sp.Symbol, value: sp.Expr, given: str) -> None:
    for fact in _FACTS:
        if getattr(symbol, f"is_{fact}") is True and getattr(value, f"is_{fact}") is not True:
            raise NumericRefusal(
                Status.CONDITIONS_NOT_SATISFIED,
                "value_violates_assumption",
                f"{given} was declared {fact}, but the value given for it is not",
            )


# Names each syntax reads as one symbol anyway: a letter or Greek command with at most one subscript (LaTeX), an
# identifier (text). Every other key of `values` is made one symbol by `_atomic_names`.
_SIMPLE_LATEX_NAME = re.compile(r"(?:[A-Za-z]|\\[A-Za-z]+)(?:_(?:[A-Za-z0-9]|\{[A-Za-z0-9,]+\}))?")
_SIMPLE_TEXT_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


def _atomic_names(text: str, keys: Sequence[str], syntax: str) -> tuple[str, dict[str, str]]:
    """The expression with every key of `values` that stands in it verbatim replaced by one placeholder symbol.

    Each key is a name the user gave: `E1`, `p00` and `E_u(1)` are one symbol each, however the parser would
    have tokenised them (`E` is Euler's number, `p00` is p times 00, `E_u(1)` an applied function). Longest key
    first, exact text only, never inside a longer word (the characters before and after must not continue a
    name), and never a guess: a key the text does not contain verbatim is left to the ordinary name reading.
    Returns the new text and placeholder name -> key; unchanged and empty when nothing was replaced or no
    placeholder name is free of the text.
    """
    found: list[str] = []
    simple = _SIMPLE_TEXT_NAME if syntax == "text" else _SIMPLE_LATEX_NAME
    for key in sorted({k.strip() for k in keys if k.strip()}, key=len, reverse=True):
        if simple.fullmatch(key) and key not in RESERVED_NAMES:
            continue  # the parser already reads it as one symbol
        for m in re.finditer(re.escape(key), text):
            before = text[m.start() - 1] if m.start() > 0 else ""
            after = text[m.end()] if m.end() < len(text) else ""
            if (before and (before.isalnum() or before in "_\\{")) or (
                after and (after.isalnum() or after in "_")
            ):
                continue
            found.append(key)
            break
    if not found:
        return text, {}
    haystack = text + "".join(keys)
    if syntax == "text":
        stem = next((p for p in ("zq", "zqv", "zqw", "zqx") if p not in haystack), None)
        names = [f"{stem}{k}" for k in range(len(found))] if stem else []
    else:
        base = next((c for c in "QWZYXVUKJHG" if c not in haystack), None)
        names = [f"{base}_{{{k}}}" for k in range(len(found))] if base else []
    if not names:
        return text, {}
    out = text
    mapping: dict[str, str] = {}
    pattern = re.compile("|".join(re.escape(k) for k in found))

    def replace(m: re.Match[str]) -> str:
        before = out_text[m.start() - 1] if m.start() > 0 else ""
        after = out_text[m.end()] if m.end() < len(out_text) else ""
        if (before and (before.isalnum() or before in "_\\{")) or (
            after and (after.isalnum() or after in "_")
        ):
            return m.group(0)
        name = names[found.index(m.group(0))]
        mapping[name.replace("{", "").replace("}", "")] = m.group(0)
        return name

    out_text = out
    out = pattern.sub(replace, out_text)
    return out, mapping


_DIFFERENCE = re.compile(
    r"\\(?:Delta|delta)\s*(\\?[A-Za-z]+(?:_(?:[A-Za-z0-9]|\{[A-Za-z0-9,]+\}))?)"
)


def _difference_hint(data: NumericInput, missing: Sequence[str]) -> str:
    """`\\Delta T` was read as Delta times T. Which one is meant is the caller's to say: name the key that makes it one."""
    if data.format != "latex" or data.expression is None or not {"Delta", "delta"} & set(missing):
        return ""
    keys = list(dict.fromkeys(m.group(0) for m in _DIFFERENCE.finditer(data.expression)))
    if not keys:
        return ""
    listed = " and ".join(f'"{k}"' for k in keys)
    return (
        f". If {keys[0]} is one quantity (a difference) and not a product, give its value in `values` under "
        f"the key {listed}, exactly as the expression writes it"
    )


def _agreed_sign(exact: sp.Expr, independent: mp.mpc | _Undefined | None) -> RealSign | None:
    """The sign needs its own agreement check because value comparison has an absolute floor."""
    if not isinstance(independent, mp.mpc) or independent.imag != 0:
        return None
    if exact.is_positive is True and independent.real > 0:
        return "positive"
    if exact.is_negative is True and independent.real < 0:
        return "negative"
    if exact.is_zero is True and independent.real == 0:
        return "zero"
    return None


def _evaluate(data: NumericInput, limits: Limits) -> NumericResult:
    if not data.expression:
        raise NumericRefusal(
            Status.PARSE_ERROR, "nothing_to_compute", "give the expression to evaluate"
        )
    denominators: list[sp.Expr] = []
    expression, placeholders = _atomic_names(data.expression, list(data.values), data.format)
    assumptions = {
        next((p for p, k in placeholders.items() if k == name), name): facts
        for name, facts in data.assumptions.items()
    }
    try:
        expr = parse_expression(
            ExpressionInput(input=expression, format=data.format, assumptions=assumptions),
            limits,
            denominators,
            special_functions=SPECIAL,
        )
    except MinervaMathError as exc:
        raise NumericRefusal(
            Status.PARSE_ERROR, "parse_error", str(exc), diagnostic_of(exc, "expression")
        ) from exc
    if not isinstance(expr, sp.Expr):
        raise NumericRefusal(
            Status.PARSE_ERROR, "parse_error", "this takes an expression, not an equation"
        )
    free = set(expr.free_symbols)
    for d in denominators:
        free |= d.free_symbols
    by_name = {s.name: s for s in free if isinstance(s, sp.Symbol)}
    given: dict[str, tuple[str, Fraction | sp.Expr]] = {}
    atomic = set(placeholders.values())
    for name, text in data.values.items():
        constant = _constant(text, limits)
        number = constant if constant is not None else read_number(text, f"the value of {name}")
        if name.strip() in atomic:
            holder = next(p for p, k in placeholders.items() if k == name.strip())
            given[holder] = (name, number)
        else:
            given[_clean_name(name)] = (name, number)
    given, notes = match_underscores(given, by_name)
    missing = sorted(set(by_name) - set(given))
    if missing:
        raise NumericRefusal(
            Status.PARSE_ERROR,
            "missing_value",
            f"no value was given for {', '.join(missing)}; every symbol needs a number the user gave"
            + _difference_hint(data, missing),
        )
    unused = sorted(n for n in given if n not in by_name)
    if unused:
        notes.append(f"values given for names the expression does not contain: {', '.join(unused)}")
    symbols = sorted(by_name.values(), key=lambda s: s.name)
    fractions = [given[s.name][1] for s in symbols]
    subs: dict[sp.Symbol, sp.Expr] = {
        s: _rational(f) if isinstance(f, Fraction) else f
        for s, f in zip(symbols, fractions, strict=True)
    }
    for s in symbols:
        _check_assumptions(s, subs[s], given[s.name][0])
    input_latex = to_latex(
        expr,
        symbol_names={
            s: rf"\mathrm{{{given[s.name][0].strip().replace('_', chr(92) + '_')}}}"
            for s in symbols
            if s.name in placeholders
        },
    )
    read = {given[s.name][0]: str(subs[s]) for s in symbols}

    special_ok = _special_agrees(expr, subs)
    cancelled = vanishing(denominators, subs)
    exact = _exact_value(expr, subs)
    independent = _independent_value(expr, symbols, fractions)
    exact_undefined = cancelled or _is_undefined(exact)
    if exact_undefined and (independent is UNDEFINED or cancelled):
        raise NumericRefusal(
            Status.UNSUPPORTED,
            "undefined_at_values",
            "the expression is not defined at these values (a division by zero, a logarithm of zero or "
            "similar); there is no number to give",
        )
    comparison = _Comparison(MP_ROUTE)
    if exact_undefined or independent is None or independent is UNDEFINED:
        comparison.same(False)
    else:
        comparison.mp(exact, independent)
    if not special_ok:
        comparison.same(False)
    check = comparison.done()
    if not check.passed:
        return NumericResult(
            status=Status.NOT_VERIFIED,
            action="evaluate",
            reason="routes_disagree",
            message="the exact value and the independent evaluation did not agree; no value is shown",
            input_latex=input_latex,
            values_read=read,
            check=check,
            notes=notes,
        )
    return NumericResult(
        status=Status.OK,
        action="evaluate",
        message=NOT_IDENTITY,
        input_latex=input_latex,
        values_read=read,
        values=[_value("value", "value", exact, data.digits)],
        sign=_agreed_sign(exact, independent),
        digits=data.digits,
        check=check,
        notes=notes,
    )


# ------------------------------------------------------------------------------------------- summary


def _exact_moments(xs: Sequence[Fraction]) -> tuple[Fraction, Fraction, Fraction]:
    """(sum, mean, sum of squared deviations) by the one-pass formula sum x^2 - n mean^2, exactly."""
    n = len(xs)
    total = sum(xs, Fraction(0))
    mean = total / n
    squares = sum((x * x for x in xs), Fraction(0))
    return total, mean, squares - n * mean * mean


def _exact_median(xs: Sequence[Fraction]) -> Fraction:
    ordered = sorted(xs)
    n = len(ordered)
    middle = n // 2
    return ordered[middle] if n % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def _summary(data: NumericInput) -> NumericResult:
    if not data.data:
        raise NumericRefusal(Status.PARSE_ERROR, "nothing_to_compute", "give the list of numbers")
    xs = [read_number(t, f"entry {i}") for i, t in enumerate(data.data, 1)]
    n = len(xs)
    d = data.digits
    total, mean, m2 = _exact_moments(xs)
    median = _exact_median(xs)
    comparison = _Comparison(SUMMARY_ROUTE)
    values = [
        NumericValue(
            key="count",
            label="n",
            exact_latex=str(n),
            exact_text=str(n),
            decimal=str(n),
            rational=True,
        )
    ]

    with mp.workdps(DPS):
        mps = [_mpf(x) for x in xs]
        mp_total = mp.fsum(mps)
        mp_mean = mp_total / n
        mp_m2 = mp.fsum((x - mp_mean) ** 2 for x in mps)
    floats = np.array([float(x) for x in xs], dtype=np.float64)

    def add(
        key: str, label: str, exact: sp.Expr, independent: Any, *, as_float: bool = False
    ) -> None:
        values.append(_value(key, label, exact, d))
        if as_float:
            comparison.float(exact, float(independent))
        else:
            comparison.mp(exact, independent)

    add("sum", "sum", _rational(total), mp_total)
    add("mean", "mean", _rational(mean), mp_mean)
    add("median", "median", _rational(median), np.median(floats), as_float=True)
    add("min", "minimum", _rational(min(xs)), np.min(floats), as_float=True)
    add("max", "maximum", _rational(max(xs)), np.max(floats), as_float=True)
    notes: list[str] = []
    if data.variance in ("population", "both"):
        var = _rational(m2 / n)
        with mp.workdps(DPS):
            mp_var = mp_m2 / n
            mp_sd = mp.sqrt(mp_var)
        add("population_variance", "population variance (divides by n)", var, mp_var)
        add("population_sd", "population standard deviation (divides by n)", sp.sqrt(var), mp_sd)
    if data.variance in ("sample", "both"):
        if n < 2:
            for key, label in (
                ("sample_variance", "sample variance (divides by n - 1)"),
                ("sample_sd", "sample standard deviation (divides by n - 1)"),
            ):
                values.append(
                    NumericValue(
                        key=key,
                        label=label,
                        undefined="not defined for a single number (n - 1 = 0)",
                    )
                )
        else:
            var = _rational(m2 / (n - 1))
            with mp.workdps(DPS):
                mp_var = mp_m2 / (n - 1)
                mp_sd = mp.sqrt(mp_var)
            add("sample_variance", "sample variance (divides by n - 1)", var, mp_var)
            add("sample_sd", "sample standard deviation (divides by n - 1)", sp.sqrt(var), mp_sd)
    if data.variance == "both":
        notes.append(
            "both variances are given because the kind was not specified: population divides by n, "
            "sample (unbiased) by n - 1"
        )
    return _finish("summary", values, comparison, d, notes)


# ------------------------------------------------------------------------------------------- distances


def _exact_squared_distance(a: Sequence[Fraction], b: Sequence[Fraction]) -> Fraction:
    return sum(((x - y) ** 2 for x, y in zip(a, b, strict=True)), Fraction(0))


def _mp_distance(a: Sequence[Fraction], b: Sequence[Fraction]) -> mp.mpf:
    with mp.workdps(DPS):
        return mp.sqrt(mp.fsum((_mpf(x) - _mpf(y)) ** 2 for x, y in zip(a, b, strict=True)))


def _distances(data: NumericInput) -> NumericResult:
    points = [[read_number(c, f"point {i}") for c in p] for i, p in enumerate(data.points, 1)]
    centers = [[read_number(c, f"center {k}") for c in p] for k, p in enumerate(data.centers, 1)]
    if not points or (not centers and len(points) < 2):
        raise NumericRefusal(
            Status.PARSE_ERROR,
            "too_few_data",
            "give at least two points, or points and centers",
        )
    dims = {len(p) for p in (*points, *centers)}
    if len(dims) != 1:
        raise NumericRefusal(
            Status.PARSE_ERROR,
            "dimension_mismatch",
            "every point and center needs the same number of coordinates",
        )
    d = data.digits
    comparison = _Comparison(DISTANCE_ROUTE)
    values: list[NumericValue] = []
    assignments: list[Assignment] = []

    def add(
        key: str, label: str, a: Sequence[Fraction], b: Sequence[Fraction]
    ) -> tuple[Fraction, mp.mpf]:
        squared = _exact_squared_distance(a, b)
        exact = sp.sqrt(_rational(squared))
        independent = _mp_distance(a, b)
        values.append(_value(key, label, exact, d))
        comparison.mp(exact, independent)
        return squared, independent

    if centers:
        for i, p in enumerate(points, 1):
            exact_sq: list[Fraction] = []
            mp_d: list[mp.mpf] = []
            for k, c in enumerate(centers, 1):
                sq, md = add(f"dc:{i}:{k}", f"d(p{i}, c{k})", p, c)
                exact_sq.append(sq)
                mp_d.append(md)
            best = min(exact_sq)
            nearest = [k for k, sq in enumerate(exact_sq, 1) if sq == best]
            with mp.workdps(DPS):
                low = min(mp_d)
                mp_nearest = [
                    k for k, md in enumerate(mp_d, 1) if md - low <= TOL * max(low, 1) + FLOOR
                ]
            comparison.same(mp_nearest == nearest)
            assignments.append(Assignment(point=i, nearest=nearest))
    else:
        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                add(f"d:{i + 1}:{j + 1}", f"d(p{i + 1}, p{j + 1})", points[i], points[j])
    return _finish("distances", values, comparison, d, [], assignments)


# ------------------------------------------------------------------------------------------- classification

_NO_PREDICTED = "not defined: no predicted positives (TP + FP = 0)"
_NO_ACTUAL = "not defined: no actual positives (TP + FN = 0)"
_NO_F1 = "not defined: TP + FP + FN = 0"
_NO_TN = "not computed: the number of true negatives was not given"
_NO_TOTAL = "not defined: all four counts are zero"


def _exact_metrics(c: Counts) -> dict[str, Fraction | None]:
    """Precision, recall, F1 (= 2 TP / (2 TP + FP + FN)) and accuracy as fractions; None where not defined."""
    tn = c.tn
    total = None if tn is None else c.tp + c.fp + c.fn + tn
    return {
        "precision": Fraction(c.tp, c.tp + c.fp) if c.tp + c.fp else None,
        "recall": Fraction(c.tp, c.tp + c.fn) if c.tp + c.fn else None,
        "f1": Fraction(2 * c.tp, 2 * c.tp + c.fp + c.fn) if 2 * c.tp + c.fp + c.fn else None,
        "accuracy": Fraction(c.tp + tn, total) if tn is not None and total else None,
    }


def _mp_metrics(c: Counts) -> dict[str, mp.mpf | None]:
    with mp.workdps(DPS):
        p = mp.mpf(c.tp) / (c.tp + c.fp) if c.tp + c.fp else None
        r = mp.mpf(c.tp) / (c.tp + c.fn) if c.tp + c.fn else None
        if p is not None and r is not None and p + r > 0:
            f1: mp.mpf | None = 2 * p * r / (p + r)
        elif c.tp + c.fp + c.fn:
            f1 = mp.mpf(0)  # TP = 0 with some errors: no harmonic mean, and the F1 score is 0
        else:
            f1 = None
        accuracy = None
        if c.tn is not None and c.tp + c.fp + c.fn + c.tn:
            accuracy = mp.mpf(c.tp + c.tn) / (c.tp + c.fp + c.fn + c.tn)
    return {"precision": p, "recall": r, "f1": f1, "accuracy": accuracy}


def _classification(data: NumericInput) -> NumericResult:
    c = data.counts
    if c is None:
        raise NumericRefusal(
            Status.PARSE_ERROR,
            "nothing_to_compute",
            "give the counts tp, fp, fn (and tn for accuracy)",
        )
    exact = _exact_metrics(c)
    independent = _mp_metrics(c)
    labels = {
        "precision": ("precision = TP / (TP + FP)", _NO_PREDICTED),
        "recall": ("recall = TP / (TP + FN)", _NO_ACTUAL),
        "f1": ("F1 = 2 TP / (2 TP + FP + FN)", _NO_F1),
        "accuracy": (
            "accuracy = (TP + TN) / (TP + FP + FN + TN)",
            _NO_TN if c.tn is None else _NO_TOTAL,
        ),
    }
    comparison = _Comparison(CLASSIFICATION_ROUTE)
    values: list[NumericValue] = []
    for key, (label, why) in labels.items():
        e, m = exact[key], independent[key]
        if e is None:
            values.append(NumericValue(key=key, label=label, undefined=why))
            comparison.same(m is None)
            continue
        value = _rational(e)
        values.append(_value(key, label, value, data.digits))
        if m is None:
            comparison.same(False)
        else:
            comparison.mp(value, m)
    return _finish("classification", values, comparison, data.digits, [])


# ------------------------------------------------------------------------------------------- entry


def _finish(
    action: Any,
    values: list[NumericValue],
    comparison: _Comparison,
    digits: int,
    notes: list[str],
    assignments: list[Assignment] | None = None,
) -> NumericResult:
    check = comparison.done()
    if not check.passed:
        return NumericResult(
            status=Status.NOT_VERIFIED,
            action=action,
            reason="routes_disagree",
            message="the exact values and the independent computation did not agree; nothing is shown",
            check=check,
            digits=digits,
        )
    return NumericResult(
        status=Status.OK,
        action=action,
        message=NOT_IDENTITY,
        values=values,
        assignments=assignments or [],
        digits=digits,
        notes=notes,
        check=check,
    )


def numeric(data: NumericInput, limits: Limits) -> NumericResult:
    start = time.monotonic()
    try:
        if data.action == "evaluate":
            result = _evaluate(data, limits)
        elif data.action == "summary":
            result = _summary(data)
        elif data.action == "distances":
            result = _distances(data)
        elif data.action == "regression":
            from .regression import regression

            result = regression(data)
        elif data.action == "evaluate_rows":
            from .regression import evaluate_rows

            result = evaluate_rows(data, limits)
        elif data.action == "two_body_decay":
            from .decay import two_body_decay

            result = two_body_decay(data)
        elif data.action == "root":
            from .roots import root

            result = root(data, limits)
        else:
            result = _classification(data)
    except NumericRefusal as exc:
        result = NumericResult(
            status=exc.status,
            action=data.action,
            reason=exc.reason,
            message=str(exc),
            diagnostic=exc.diagnostic,
        )
    except LimitError as exc:
        result = NumericResult(
            status=Status.RESOURCE_LIMIT,
            action=data.action,
            reason="resource_limit",
            message=str(exc),
        )
    result.digits = data.digits
    result.duration_ms = (time.monotonic() - start) * 1000
    return result
