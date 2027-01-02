"""One root of one equation in one unknown, found numerically in a bracket the USER gave (operation `numeric`,
action `root`).

Why: `solve_polynomial` and `isolate_variable` refuse an equation that is not polynomial or rational in the unknown
(`\\theta - \\sin\\theta = 1 - \\cos\\theta`), and nothing else finds a root, so a model or a student bisected by hand.

What it does, and refuses to do:

* The equation is `lhs = rhs` (or one expression, meaning `= 0`) in LaTeX or text syntax. The unknown, the bracket
  `[lower, upper]` and the number of significant digits are the caller's: none has a default. Every other symbol needs
  a number the user gave (`values`); the function is the ORIGINAL parsed expression `lhs - rhs` with those rationals
  put in, evaluated through mpmath, never simplified.
* A scan at `SCAN_POINTS + 1` equally spaced points of the bracket decides how many sign changes there are. None is
  `no_sign_change` (nothing is claimed about whether a root exists: an even-multiplicity root does not change sign);
  more than one is `several_roots` with the sub-brackets, and the caller (the user) picks one; a point where the
  function is undefined or not real is `undefined_at_values`, never skipped. Roots closer together than the spacing
  of the scan are not excluded, and the result says so.
* The root of the one sign change is found by bisection to `digits + 10` significant digits (at most 60) and, as a
  separate route, by mpmath's Illinois bracketing method; the two must agree to `digits + 2` digits.
* It is shown only if (1) the function has opposite signs at `R -+ D` (`R` the root as shown, `D` one unit of its
  last digit) at 60 AND at 120 digits, and (2) `|f(root)|` is far below the size of the function on the bracket and of
  the terms of the expression, which a pole is not (`1/x` also changes sign at 0). A denominator that the parser
  cancelled and that vanishes at the root is refused.
* The wording is "found numerically in [a, b]", never an exact value; nothing is numbered or referenceable.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from fractions import Fraction
from typing import Any

import mpmath as mp
import sympy as sp

from ..build import MAX_NARROW_ARGUMENT
from ..errors import MinervaMathError
from ..latexprint import to_latex
from ..models import ExpressionInput, Limits, Status
from ..ops import parse_expression
from ..substitution import put_in
from . import compute
from .models import NumericCheck, NumericInput, NumericReason, NumericResult, NumericValue

SCAN_POINTS = 1000  # intervals of the scan (1001 points)
SCAN_DPS = 30
CONFIRM_DPS = (60, 120)  # the sign change at the root is confirmed at both
MAX_CONFIRM_DIGITS = 50  # `NumericInput.digits` is at most this
LISTED = 6  # sub-brackets named in a `several_roots` refusal
MIN_DENOMINATOR = mp.mpf("1e-10")

ROOT_ROUTE = (
    "bisection to 10 more digits than shown, against mpmath's Illinois bracketing method; sign change confirmed at "
    "60 and 120 digits on the original expression"
)

# A relation sign, never the start of a longer command: `\left` and `\neg` are not relations.
_RELATION = re.compile(
    r"<|>|\u2264|\u2265|\u2260|!=|\\(?:le|leq|leqslant|lt|ge|geq|geqslant|gt|ne|neq)(?![A-Za-z])"
)


def _refuse(status: Status, reason: NumericReason, message: str) -> compute.NumericRefusal:
    return compute.NumericRefusal(status, reason, message)


def _split(text: str) -> tuple[str, str | None]:
    """`lhs = rhs` as the two sides (one `=` only), or the whole text and None."""
    if _RELATION.search(text):
        raise _refuse(
            Status.PARSE_ERROR,
            "parse_error",
            "this finds a root of an equation `left = right` (or of one expression), not of an inequality",
        )
    if text.count("=") > 1:
        raise _refuse(
            Status.PARSE_ERROR, "parse_error", "give one equation with a single equals sign"
        )
    if "=" not in text:
        return text, None
    left, right = text.split("=")
    if not left.strip() or not right.strip():
        raise _refuse(Status.PARSE_ERROR, "parse_error", "both sides of the equation are needed")
    return left, right


def _parse(text: str, data: NumericInput, limits: Limits, denominators: list[sp.Expr]) -> sp.Expr:
    try:
        parsed = parse_expression(
            ExpressionInput(input=text, format=data.format, assumptions=data.assumptions),
            limits,
            denominators,
            special_functions=compute.SPECIAL,
        )
    except MinervaMathError as exc:
        raise _refuse(Status.PARSE_ERROR, "parse_error", str(exc)) from exc
    if not isinstance(parsed, sp.Expr):
        raise _refuse(Status.PARSE_ERROR, "parse_error", "this takes an expression on each side")
    return parsed


def _end(text: str | None, which: str, data: NumericInput, limits: Limits) -> mp.mpf:
    """A bracket end the user gave: a number (exactly) or a constant expression such as `2\\pi` (to 120 digits)."""
    if text is None or not text.strip():
        raise _refuse(
            Status.PARSE_ERROR,
            "nothing_to_compute",
            f"give the {which} end of the bracket the root is to be searched in (the user's, never assumed)",
        )
    try:
        exact = compute.read_number(text, f"the {which} end of the bracket")
        with mp.workdps(CONFIRM_DPS[1] + 10):
            return mp.mpf(exact.numerator) / exact.denominator
    except compute.NumericRefusal:
        pass
    expr = _parse(text, data, limits, [])
    if expr.free_symbols or not expr.is_real:
        raise _refuse(
            Status.PARSE_ERROR,
            "invalid_number",
            f"the {which} end of the bracket must be a real number (an integer, a decimal, a fraction or a "
            f"constant such as 2\\pi), got {text.strip()[:40]!r}",
        )
    with mp.workdps(CONFIRM_DPS[1] + 10):
        return mp.mpf(str(sp.N(expr, CONFIRM_DPS[1] + 10)))


def _signs(
    function: Callable[[mp.mpf], Any], lower: mp.mpf, upper: mp.mpf
) -> tuple[list[mp.mpf], list[int], mp.mpf]:
    """The scan: points, signs (-1, 0, 1) and the largest |f| sampled. An undefined or non-real point is a refusal."""
    points: list[mp.mpf] = []
    signs: list[int] = []
    largest = mp.mpf(0)
    with mp.workdps(SCAN_DPS):
        for k in range(SCAN_POINTS + 1):
            x = lower + (upper - lower) * k / SCAN_POINTS
            try:
                y = mp.mpmathify(function(x))
            except (ZeroDivisionError, ValueError, OverflowError, TypeError, NameError) as exc:
                raise _refuse(
                    Status.UNSUPPORTED,
                    "undefined_at_values",
                    f"the expression is not defined near {mp.nstr(x, 8)} inside the bracket "
                    "(a division by zero, a logarithm of zero or similar): split the bracket around it",
                ) from exc
            if isinstance(y, mp.mpc):
                if abs(y.imag) > mp.mpf(10) ** -20 * max(1, abs(y.real)):
                    raise _refuse(
                        Status.UNSUPPORTED,
                        "undefined_at_values",
                        f"the expression is not real near {mp.nstr(x, 8)} inside the bracket: "
                        "choose a bracket where it is",
                    )
                y = y.real
            if not mp.isfinite(y):
                raise _refuse(
                    Status.UNSUPPORTED,
                    "undefined_at_values",
                    f"the expression is not finite near {mp.nstr(x, 8)} inside the bracket",
                )
            points.append(x)
            signs.append(0 if y == 0 else (1 if y > 0 else -1))
            largest = max(largest, abs(y))
    return points, signs, largest


def _changes(points: list[mp.mpf], signs: list[int]) -> list[tuple[mp.mpf, mp.mpf]]:
    """Sub-brackets between consecutive nonzero samples of opposite sign (zero samples between belong to the change)."""
    found: list[tuple[mp.mpf, mp.mpf]] = []
    last: int | None = None
    for i, s in enumerate(signs):
        if s == 0:
            continue
        if last is not None and signs[last] != s:
            found.append((points[last], points[i]))
        last = i
    return found


def _bisect(function: Callable[[mp.mpf], Any], lo: mp.mpf, hi: mp.mpf, digits: int) -> mp.mpf:
    """The root of a sign change by bisection until the bracket is below 10^-digits of its size (or f is exactly 0)."""
    flo = mp.re(function(lo))
    width = mp.mpf(10) ** -digits * max(1, abs(lo), abs(hi))
    while hi - lo > width:
        mid = (lo + hi) / 2
        fmid = mp.re(function(mid))
        if fmid == 0:
            return mid
        if (fmid > 0) == (flo > 0):
            lo, flo = mid, fmid
        else:
            hi = mid
    return (lo + hi) / 2


def _frac(value: mp.mpf, digits: int) -> Fraction:
    return Fraction(mp.nstr(value, digits, strip_zeros=False))


def _mp(value: Fraction) -> mp.mpf:
    return mp.mpf(value.numerator) / value.denominator


def _at(function: Callable[[mp.mpf], Any], point: Fraction, dps: int) -> mp.mpf:
    with mp.workdps(dps):
        return mp.re(function(_mp(point)))


def root(data: NumericInput, limits: Limits) -> NumericResult:
    if not data.expression:
        raise _refuse(
            Status.PARSE_ERROR, "nothing_to_compute", "give the equation to find a root of"
        )
    if not data.variable or not data.variable.strip():
        raise _refuse(
            Status.PARSE_ERROR,
            "nothing_to_compute",
            "name the unknown to solve for (the user's, never assumed)",
        )
    lower = _end(data.lower, "lower", data, limits)
    upper = _end(data.upper, "upper", data, limits)
    if not lower < upper:
        raise _refuse(
            Status.PARSE_ERROR,
            "invalid_bracket",
            "the bracket needs lower < upper; give the end points in increasing order",
        )
    denominators: list[sp.Expr] = []
    left_text, right_text = _split(data.expression)
    left = _parse(left_text, data, limits, denominators)
    right = (
        _parse(right_text, data, limits, denominators) if right_text is not None else sp.Integer(0)
    )
    residual = left - right
    free = set(residual.free_symbols)
    for d in denominators:
        free |= d.free_symbols
    by_name = {s.name: s for s in free if isinstance(s, sp.Symbol)}
    unknown_name = compute._clean_name(data.variable)
    if unknown_name not in by_name:
        raise _refuse(
            Status.PARSE_ERROR,
            "nothing_to_compute",
            f"the equation does not contain the unknown {data.variable.strip()}"
            + (" (it is the same expression on both sides)" if residual == 0 else ""),
        )
    unknown = by_name.pop(unknown_name)
    given = {compute._clean_name(k): (k, v) for k, v in data.values.items()}
    if unknown_name in given:
        raise _refuse(
            Status.PARSE_ERROR,
            "invalid_number",
            f"{data.variable.strip()} is the unknown, so it gets no value: give the bracket instead",
        )
    given, read_as = compute.match_underscores(given, by_name)
    missing = sorted(set(by_name) - set(given))
    if missing:
        raise _refuse(
            Status.PARSE_ERROR,
            "missing_value",
            f"no value was given for {', '.join(missing)}; every other symbol needs a number the user gave",
        )
    subs: dict[sp.Symbol, sp.Rational] = {}
    for name, symbol in by_name.items():
        given_value = compute.read_number(given[name][1], f"the value of {given[name][0]}")
        subs[symbol] = compute._rational(given_value)
        compute._check_assumptions(symbol, subs[symbol], given[name][0])
    fixed = [  # special functions of the parameters alone are checked before SymPy evaluates them
        node for node, _ in compute.special_arguments(residual) if unknown not in node.free_symbols
    ]
    if not compute._special_agrees(sp.Add(*(sp.Dummy() * node for node in fixed)), subs):
        return _not_verified("mpmath and SciPy disagree on a special function of the given values")
    function_expr = put_in(residual, subs)
    lam = sp.lambdify(unknown, function_expr, modules="mpmath", dummify=True)
    arguments = [a for _, found in compute.special_arguments(function_expr) for a in found]
    sizes = sp.lambdify(unknown, arguments, modules="mpmath", dummify=True)

    def function(x: mp.mpf) -> Any:
        if arguments and any(mp.im(a) != 0 or abs(a) > MAX_NARROW_ARGUMENT for a in sizes(x)):
            raise compute.special_refusal()
        return lam(x)

    digits = data.digits
    shown_dps = min(digits + 10, 60)
    points, signs, largest = _signs(function, lower, upper)
    brackets = _changes(points, signs)
    spacing = (upper - lower) / SCAN_POINTS
    scan = (
        f"scanned {SCAN_POINTS + 1} equally spaced points of [{data.lower.strip()}, {data.upper.strip()}] "  # type: ignore[union-attr]
        f"(spacing {mp.nstr(spacing, 3)}); roots closer together than that, or touching zero without "
        "changing sign, would not be seen"
    )
    if not brackets:
        raise _refuse(
            Status.NOT_VERIFIED,
            "no_sign_change",
            f"the function does not change sign in the bracket ({scan}). That does not show there is no root: "
            "try another bracket",
        )
    if len(brackets) > 1:
        listed = "; ".join(f"[{mp.nstr(a, 6)}, {mp.nstr(b, 6)}]" for a, b in brackets[:LISTED])
        raise _refuse(
            Status.NOT_VERIFIED,
            "several_roots",
            f"the function changes sign {len(brackets)} times in the bracket (in {listed}"
            f"{'; more' if len(brackets) > LISTED else ''}); ask the user which root they want and give a bracket "
            "around that one only",
        )
    a, b = brackets[0]
    with mp.workdps(shown_dps + 20):
        bisected = _bisect(function, a, b, shown_dps)
    with mp.workdps(shown_dps + 20):
        try:
            illinois = mp.findroot(
                lambda x: mp.re(function(x)),
                (a, b),
                solver="illinois",
                tol=mp.mpf(10) ** -(2 * shown_dps),
                maxsteps=500,
                verify=False,
            )
        except (ValueError, ZeroDivisionError, OverflowError, ArithmeticError):
            illinois = None
        agree = illinois is not None and abs(illinois - bisected) <= mp.mpf(10) ** -(
            digits + 2
        ) * max(1, abs(bisected))
    if not agree:
        return _not_verified(
            "bisection and the Illinois method did not give the same root; no value is shown"
        )
    r = bisected
    with mp.workdps(30):
        agrees = compute._special_agrees(function_expr, {unknown: sp.Float(str(r), 30)})
    if not agrees:
        return _not_verified("mpmath and SciPy disagree on a special function at the root")
    shown = mp.nstr(r, digits, strip_zeros=False)
    root_fraction = _frac(r, shown_dps)
    unit = Fraction(max(1, int(abs(root_fraction)) + 1), 10**digits)
    confirmed = True
    gaps: list[str] = []
    for dps in CONFIRM_DPS:
        below = _at(function, root_fraction - unit, dps)
        above = _at(function, root_fraction + unit, dps)
        if not (below * above < 0):
            confirmed = False
        gaps.append(
            f"{dps} digits: f({mp.nstr(_mp(root_fraction - unit), 20)}) and "
            f"f({mp.nstr(_mp(root_fraction + unit), 20)}) have opposite signs"
        )
    with mp.workdps(CONFIRM_DPS[0]):
        at_root = abs(mp.re(function(r)))
        terms = sum(
            (
                abs(mp.mpmathify(sp.lambdify(unknown, t, modules="mpmath", dummify=True)(r)))
                for t in sp.Add.make_args(function_expr)
            ),
            mp.mpf(0),
        )
        size = max(mp.mpf(1), largest, terms)
        small = at_root <= mp.mpf(10) ** -(shown_dps // 2) * size
    if not confirmed:
        return _not_verified(
            "the sign change at the root could not be confirmed at 60 and 120 digits; no value is shown"
        )
    if not small:
        raise _refuse(
            Status.UNSUPPORTED,
            "undefined_at_values",
            f"the function changes sign near {mp.nstr(r, 8)} but its value there is not small (a pole or a "
            "jump, not a root); no value is shown",
        )
    for d in denominators:
        d_at = abs(
            mp.mpmathify(sp.lambdify(unknown, put_in(d, subs), modules="mpmath", dummify=True)(r))
        )
        if d_at < MIN_DENOMINATOR:
            raise _refuse(
                Status.UNSUPPORTED,
                "undefined_at_values",
                "a denominator that was cancelled while reading the equation is zero at the root: it is not a "
                "root of the equation as written",
            )
    check = NumericCheck(
        route=ROOT_ROUTE,
        compared=1,
        agreed=1,
        max_relative_difference=float(abs(illinois - bisected) / max(1, abs(bisected))),
        passed=True,
    )
    label = (
        f"root of the equation in [{data.lower.strip()}, {data.upper.strip()}], found numerically"  # type: ignore[union-attr]
    )
    value = NumericValue(
        key="root",
        label=f"{data.variable.strip()}: {label}",
        decimal=shown,
        rational=False,
    )
    equation_latex = to_latex(left) + (
        f" = {to_latex(right)}" if right_text is not None else " = 0"
    )
    notes = [
        *read_as,
        scan,
        "exactly one sign change was found in the bracket, so this is a root in it, not necessarily the only one",
        "not an exact value: a numerical root to the digits shown",
        f"|f(root)| = {mp.nstr(at_root, 3)} against terms of size {mp.nstr(size, 3)}",
        *gaps,
    ]
    return NumericResult(
        status=Status.OK,
        action="root",
        message="found numerically in the given bracket and confirmed by a sign change at 60 and 120 digits; "
        "not an exact value",
        input_latex=equation_latex,
        values_read={given[n][0]: str(subs[by_name[n]]) for n in by_name},
        values=[value],
        digits=digits,
        check=check,
        notes=notes,
    )


def _not_verified(message: str) -> NumericResult:
    return NumericResult(
        status=Status.NOT_VERIFIED,
        action="root",
        reason="routes_disagree",
        message=message,
        check=NumericCheck(route=ROOT_ROUTE),
    )
