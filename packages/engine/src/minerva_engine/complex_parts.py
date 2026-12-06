"""Real part, imaginary part and complex conjugate of what the user wrote, made explicit and checked.

The parsers build `re(...)`, `im(...)` and `conjugate(...)` unevaluated (`Builder.complex_part`), so the tree is
what the user wrote. `resolve` then evaluates every such node with SymPy's own rules, innermost first, before any
operation runs. When every symbol inside is declared real this writes the part out as an explicit real expression
(`Re((1+2i)(x+iy)^2) = x^2 - 4xy - y^2`), so `differentiate`, `simplify`, `solve` and `check_identity` work on
plain real functions of real variables. When a symbol inside may be complex the parts stay (`re(u)`), so a
derivative of them is still `unsupported` (they have no complex derivative): nothing is assumed real.

The rewrite is a change to the input, so it is never silent: it is returned as a `Normalization` (the form as
written and the form used) for the operation's report. And it is never trusted: `check_rewrite` compares the two
at sample points that respect the declared assumptions (real points for real symbols, complex ones otherwise),
evaluating the written form numerically (`evalf` takes the real or imaginary part of the *number*, never SymPy's
symbolic `as_real_imag`). A rewrite that disagrees anywhere, or that cannot be evaluated at enough points, is
refused and nothing is computed with it.
"""

from __future__ import annotations

import random

import sympy as sp

from .errors import LimitError, UnsupportedInput
from .latexprint import to_latex
from .notation.models import Normalization, NormalizationKind
from .verify import MIN_VALID_POINTS, SAMPLE_ATTEMPTS, _sample

PARTS = (sp.re, sp.im, sp.conjugate)
# Splitting `(x + i y)^n` into real and imaginary parts expands it (n + 1 terms): bound n before SymPy does it.
MAX_SPLIT_POWER = 64
DIGITS = 30
TOLERANCE = sp.Float("1e-20", DIGITS)
POINTS = 8
_SEED = 20261206


def has_parts(expr: sp.Basic) -> bool:
    return bool(expr.atoms(*PARTS))


def _guard(argument: sp.Expr) -> None:
    for power in argument.atoms(sp.Pow):
        if (
            power.exp.is_Integer
            and abs(int(power.exp)) > MAX_SPLIT_POWER
            and power.base.is_extended_real is not True
        ):
            raise LimitError(
                "this power is too large to split into real and imaginary parts "
                f"(exponents up to {MAX_SPLIT_POWER})"
            )


def _evaluate(expr: sp.Basic) -> sp.Basic:
    """Every complex-part node evaluated by SymPy's own rules, innermost first; the rest rebuilt unchanged."""
    if not expr.args or not expr.has(*PARTS):
        return expr
    args = [_evaluate(a) for a in expr.args]
    if isinstance(expr, PARTS):
        _guard(args[0])
        return expr.func(*args)
    return expr.func(*args) if args != list(expr.args) else expr


def _point(symbols: list[sp.Symbol], rng: random.Random) -> dict[sp.Symbol, sp.Expr]:
    """A sample point respecting the assumptions, each value the exact rational of the float drawn."""
    values: dict[sp.Symbol, sp.Expr] = {}
    for symbol in symbols:
        drawn = _sample(symbol, rng)
        real, imag = drawn.as_real_imag()
        values[symbol] = sp.Rational(float(real)) + sp.I * sp.Rational(float(imag))
    return values


def _number(expr: sp.Expr, values: dict[sp.Symbol, sp.Expr]) -> sp.Expr | None:
    try:
        number = expr.evalf(DIGITS, subs=values)
    except (TypeError, ValueError, ZeroDivisionError, OverflowError, AttributeError):
        return None
    if not number.is_number or number.has(sp.zoo, sp.oo, -sp.oo, sp.nan):
        return None
    return number


def check_rewrite(written: sp.Expr, rewritten: sp.Expr, *, seed: int = _SEED) -> tuple[bool, int]:
    """(agreed, points compared): `rewritten` against `written` (with unevaluated parts) at sampled points."""
    symbols = sorted(written.free_symbols | rewritten.free_symbols, key=lambda s: s.name)
    rng = random.Random(seed)  # noqa: S311 - deterministic sampling, not cryptographic
    compared = 0
    for _ in range(SAMPLE_ATTEMPTS):
        values = _point(symbols, rng)
        a, b = _number(written, values), _number(rewritten, values)
        if a is None or b is None:
            continue
        scale = max(sp.Integer(1), abs(a), abs(b))
        if abs(a - b) > TOLERANCE * scale:
            return False, compared + 1
        compared += 1
        if compared >= POINTS:
            break
    return compared >= MIN_VALID_POINTS, compared


def resolve(written: sp.Expr) -> tuple[sp.Expr, Normalization | None]:
    """The expression with its real/imaginary parts and conjugates evaluated, and the change if there was one."""
    if not has_parts(written):
        return written, None
    rewritten = _evaluate(written)
    if rewritten == written:
        return written, None
    agreed, compared = check_rewrite(written, rewritten)
    if not agreed:
        raise UnsupportedInput(
            "the real and imaginary parts could not be written out with a numerical check that agrees "
            "with the expression as written, so they are not used"
        )
    real = list(
        dict.fromkeys(
            sorted(
                s.name
                for node in written.atoms(*PARTS)
                for s in node.free_symbols
                if s.is_real is True
            )
        )
    )
    other = list(
        dict.fromkeys(
            sorted(
                s.name
                for node in written.atoms(*PARTS)
                for s in node.free_symbols
                if s.is_real is not True
            )
        )
    )
    if has_parts(rewritten) and not other:
        what = "real and imaginary parts evaluated as far as SymPy writes them out; the rest stay"
    elif has_parts(rewritten):
        are = "is" if len(other) == 1 else "are"
        what = (
            f"real and imaginary parts evaluated; {', '.join(other)} {are} not declared real, so the parts of "
            f"{'it' if len(other) == 1 else 'them'} stay"
        )
    elif real:
        are = "is" if len(real) == 1 else "are"
        what = f"real and imaginary parts written out because {', '.join(real)} {are} declared real"
    else:
        what = "real and imaginary parts evaluated"
    note = f"{what}; agrees with the written form at {compared} sample points"
    return rewritten, Normalization(
        kind=NormalizationKind.COMPLEX_PARTS,
        source=to_latex(written),
        target=to_latex(rewritten),
        note=note,
    )
