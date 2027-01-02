"""Independent checks that two expressions are equal.

`simplify(a - b) == 0` is reported separately from numeric sampling because both can be
fooled in different ways: the symbolic check shares SymPy's simplifier with the operation
being verified, and numeric sampling can miss isolated differences. A verification only
`passed` when sampling found enough valid points and *all* of them agreed.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import mpmath
import sympy as sp

from .distributions.guard import contains_distribution
from .indexed.guard import contains_indexed
from .models import ProbeOutcome, Verification

if TYPE_CHECKING:
    from .counterexample import Counterexample, SearchResult

MIN_VALID_POINTS = 4
SAMPLE_ATTEMPTS = 40
REL_TOL = 1e-9


def _flt(value: float, wide: bool) -> sp.Float:
    """Wide points carry extra digits: sin(x)**2 + cos(x)**2 at Im x = 10 cancels ~1e9 against 1."""
    return sp.Float(value, 80) if wide else sp.Float(value)


def _sample(
    symbol: sp.Symbol, rng: random.Random, *, wide: bool = False, spread: int = 1
) -> sp.Expr:
    """A random value consistent with the symbol's assumptions.

    `wide=True` draws from a much larger region (|x| up to 50, |Im| up to 10, values just off
    integers). The ordinary region stays inside the principal branches of log, asin and atan, so
    identities that only hold there (`log(exp(z)) = z`, `|x-10| = 10-x`) would pass it.
    """
    # With k symbols the products of values grow like top**k, and sin(x)**2 + cos(x)**2 at a
    # large imaginary part cancels to nothing: keep the spread of a point bounded.
    top = max(4.0, 50.0 ** (1.0 / spread)) if wide else 3.5
    if symbol.is_integer:
        pool = [
            n
            for n in range(-6, 7)
            if not (symbol.is_positive and n <= 0)
            and not (symbol.is_negative and n >= 0)
            and not (symbol.is_nonnegative and n < 0)
            and not (symbol.is_nonpositive and n > 0)
            and not (symbol.is_nonzero and n == 0)
        ]
        return sp.Integer(rng.choice(pool))
    if symbol.is_positive:
        return _flt(rng.uniform(0.01 if wide else 0.3, top), wide)
    if symbol.is_negative:
        return _flt(-rng.uniform(0.01 if wide else 0.3, top), wide)
    if symbol.is_nonnegative:
        return _flt(rng.uniform(0.0, top), wide)
    if symbol.is_nonpositive:
        return _flt(-rng.uniform(0.0, top), wide)
    if symbol.is_real:
        if wide and rng.random() < 0.3:  # just off an integer: where cancelled singularities hide
            return _flt(rng.randint(-12, 12) + rng.choice([-1, 1]) * 1e-3, wide)
        return _flt(rng.uniform(-top, top), wide)
    # No assumptions: sympy symbols are complex by default, so sample complex numbers.
    span = max(4.0, 10.0 ** (1.0 / spread)) if wide else 3.0
    return _flt(rng.uniform(-top, top), wide) + sp.I * _flt(rng.uniform(-span, span), wide)


_POLE = object()  # sentinel: the expression is genuinely undefined here (zoo, oo, nan)


DIGITS = 30


def _evaluate_ex(
    expr: sp.Expr, values: dict[sp.Symbol, sp.Expr], digits: int = DIGITS
) -> complex | object | None:
    """A complex value, `_POLE` for a genuine pole, or None when evaluation failed or overflowed."""
    try:
        number = expr.xreplace(values).evalf(digits)
        if number.has(sp.zoo, sp.oo, sp.nan, -sp.oo):
            return _POLE
        if not number.is_number:
            return None
        value = complex(number)
    except ZeroDivisionError:
        return _POLE
    except (TypeError, ValueError, OverflowError, AttributeError):
        return None
    if value != value or abs(value) == float("inf"):
        return None
    return value


def _exact(value: sp.Expr) -> tuple[mpmath.mpf, mpmath.mpf]:
    """(re, im) of a sample at the working precision, taking each float as the exact rational it is."""
    re_part, im_part = value.xreplace(
        {f: sp.Rational(f) for f in value.atoms(sp.Float)}
    ).as_real_imag()
    return (
        mpmath.mpf(re_part.p) / re_part.q if re_part != 0 else mpmath.mpf(0),
        mpmath.mpf(im_part.p) / im_part.q if im_part != 0 else mpmath.mpf(0),
    )


def _high_precision(
    expr: sp.Expr, symbols: Sequence[sp.Symbol], digits: int
) -> Callable[[dict[sp.Symbol, sp.Expr]], complex | object | None]:
    """An evaluator that runs `expr` once through mpmath at `digits` digits, on the samples as exact
    rationals. SymPy's `evalf` checks an expression made of large cancelling terms again and again
    (seconds per point), and a 53-bit float sample caps the precision of everything it touches, so the
    default evaluation cannot tell a true zero of such an expression from noise at 1e-9."""
    function = sp.lambdify(list(symbols), expr, modules="mpmath", cse=True)

    def evaluate(values: dict[sp.Symbol, sp.Expr]) -> complex | object | None:
        try:
            with mpmath.workdps(digits):
                args = []
                for symbol in symbols:
                    re_part, im_part = _exact(values[symbol])
                    args.append(mpmath.mpc(re_part, im_part) if im_part != 0 else re_part)
                out = function(*args)
                value = complex(out)
        except ZeroDivisionError:
            return _POLE
        except (TypeError, ValueError, OverflowError, AttributeError):
            return None
        if value != value or abs(value) == float("inf"):
            return None
        return value

    return evaluate


def _evaluate(expr: sp.Expr, values: dict[sp.Symbol, sp.Expr]) -> complex | None:
    value = _evaluate_ex(expr, values)
    return None if value is _POLE else value  # type: ignore[return-value]


NARROW_POINTS = 12
WIDE_POINTS = 8


def numeric_detail(
    a: sp.Expr,
    b: sp.Expr,
    *,
    seed: int = 20260101,
    max_points: int = 12,
    digits: int = DIGITS,
    where_defined: bool = False,
) -> tuple[int, int, int]:
    """Return (points_checked, points_agreed, points_skipped).

    Two tranches: the ordinary region and a much wider one. A point where exactly one side is a
    genuine pole counts as a disagreement (the two expressions have different domains); a point
    where both are undefined, or evaluation failed, is skipped and counted.

    `where_defined` compares only where `a` is defined: a pole of `a` is no sample point (an integer sample
    lands on the zeros of a cancelled denominator, where a complex one never does). The caller must report the
    points that were excluded (`restrictions.domain_restrictions`). A pole of `b` alone still counts against it.
    """
    if contains_indexed(a) or contains_indexed(b):
        return 0, 0, 0  # one sample per free symbol cannot represent indexed data
    symbols = sorted(a.free_symbols | b.free_symbols, key=lambda s: s.name)
    rng = random.Random(seed)  # noqa: S311 - deterministic sampling, not cryptographic
    checked = agreed = skipped = 0
    if digits > DIGITS:
        evaluate_a = _high_precision(a, symbols, digits)
        evaluate_b = _high_precision(b, symbols, digits)
    else:

        def evaluate_a(values: dict[sp.Symbol, sp.Expr]) -> complex | object | None:
            return _evaluate_ex(a, values)

        def evaluate_b(values: dict[sp.Symbol, sp.Expr]) -> complex | object | None:
            return _evaluate_ex(b, values)

    if max_points >= NARROW_POINTS:
        tranches = ((False, NARROW_POINTS), (True, WIDE_POINTS))
    else:  # a screening check: split the smaller budget between both regions
        tranches = ((False, (max_points + 1) // 2), (True, max_points // 2))
    for wide, limit in tranches:
        got = 0
        for _ in range(SAMPLE_ATTEMPTS):
            values = {s: _sample(s, rng, wide=wide, spread=max(1, len(symbols))) for s in symbols}
            va = evaluate_a(values)
            vb = evaluate_b(values)
            if where_defined and va is _POLE:
                continue  # outside the domain that is compared
            if (va is _POLE) != (vb is _POLE):
                checked += 1  # defined on one side only: different domains
                got += 1
            elif not isinstance(va, complex) or not isinstance(vb, complex):
                skipped += 1
                continue
            else:
                checked += 1
                got += 1
                scale = max(1.0, abs(va), abs(vb))
                if abs(va - vb) <= REL_TOL * scale:
                    agreed += 1
            if got >= limit:
                break
    return checked, agreed, skipped


def numeric_check(
    a: sp.Expr, b: sp.Expr, *, seed: int = 20260101, max_points: int = 12, digits: int = DIGITS
) -> tuple[int, int]:
    """Return (points_checked, points_agreed) over random assumption-respecting points. More `digits`
    only evaluates the same expressions more precisely (terms that cancel exactly leave less noise);
    the tolerance does not change."""
    checked, agreed, _ = numeric_detail(a, b, seed=seed, max_points=max_points, digits=digits)
    return checked, agreed


PROBE_POINTS = 24  # targeted probes after the random points agree; see counterexample.py
# A safety stop only: the point cap decides the search. It is fixed (half the default sandbox limit), never a
# share of the time left, so the stop does not bring the load dependence back in another form. Measured on
# idle and loaded machines, a whole search takes 0.24 s at most (docs/verification-testing.md); a search the
# clock still ends is incomplete and does not pass (V-017).
PROBE_SECONDS = 5.0
INCOMPLETE_NOTE = (
    "the check is incomplete: the targeted probes were cut short by the time limit after {probed} of "
    "{cap} points (this is not a disagreement), so the result is not verified"
)


def _probe_outcome(found: SearchResult) -> ProbeOutcome:
    """How the search ended. Clock, cap, natural end, unsupported and found are separate in `SearchResult`."""
    if found.counterexample is not None:
        return "found"
    if found.unsupported is not None:
        return "unsupported"
    if found.clock_cut:
        return "cut_short"
    if found.exhausted:
        return "cap"
    return "completed"


def verify_with_witness(
    original: sp.Expr,
    candidate: sp.Expr,
    *,
    symbolic: bool = True,
    max_points: int = 12,
    probe: bool = True,
    where_defined: bool = False,
) -> tuple[Verification, Counterexample | None]:
    """`verify_equal` and, when a targeted probe disproved the identity, the point where it fails.

    The witness holds expressions: hand it to the user's own conversation, never to a log.
    """
    if contains_indexed(original) or contains_indexed(candidate):
        # One sample per free symbol gives every x[i] the same value: sum x_i^2 = (sum x_i)^2 / n
        # would "agree". Only the instance-based checkers may verify sums and expectations.
        return (
            Verification(
                symbolic_zero=False,
                numeric_points_checked=0,
                numeric_points_agreed=0,
                numeric_points_skipped=0,
                passed=False,
                note="sums, indexed variables and expectations cannot be verified by sampling numbers",
            ),
            None,
        )
    if contains_distribution(original) or contains_distribution(candidate):
        # Sampling cannot see a delta (it is 0 at every sample), so it proves nothing here.
        return (
            Verification(
                symbolic_zero=False,
                numeric_points_checked=0,
                numeric_points_agreed=0,
                numeric_points_skipped=0,
                passed=False,
                note="distributions cannot be verified by sampling; use the distribution operation",
            ),
            None,
        )
    checked, agreed, skipped = numeric_detail(
        original,
        candidate,
        max_points=max(max_points, MIN_VALID_POINTS),
        where_defined=where_defined,
    )
    symbolic_zero = False
    if symbolic:
        try:
            symbolic_zero = sp.simplify(original - candidate) == 0
        except Exception:
            symbolic_zero = False
    passed = checked >= MIN_VALID_POINTS and agreed == checked and skipped <= checked
    if checked < MIN_VALID_POINTS:
        note = "too few valid sample points to verify numerically"
    elif agreed != checked:
        note = "numeric check found a disagreement"
    elif skipped > checked:
        note = "too many sample points were undefined to verify numerically"
    else:
        note = "numeric check agreed at all sampled points"
    probed = 0
    probes_cut_short = False
    probe_outcome: ProbeOutcome = "not_run"
    probe_kind: str | None = None
    witness: Counterexample | None = None
    # Only a candidate that passed is probed, and only on a full check (not a rule-search screen). Probes
    # can turn a pass into a failure; they never turn a failure into a pass.
    if passed and probe and max_points >= NARROW_POINTS:
        # Imported late: ncverify imports this module. Errors in the search are not swallowed here (the
        # search handles SymPy and mpmath evaluation failures itself); a bug must be visible, not a silent
        # return to weaker checking.
        from .counterexample import TARGETED, Budget, find_counterexample

        found = find_counterexample(
            original,
            candidate,
            budget=Budget(points=PROBE_POINTS, seconds=PROBE_SECONDS),
            kinds=TARGETED,
        )
        probed = found.probes_tried
        probe_outcome = _probe_outcome(found)
        probes_cut_short = probe_outcome == "cut_short"
        if probes_cut_short:
            # Incomplete, not agreement: a loaded machine must not accept what an idle one would reject
            # (`log(1/z) = -log(z)` before the probes reach the negative real axis). The points counted stay as
            # they were: nothing disagreed.
            passed = False
            note = INCOMPLETE_NOTE.format(probed=probed, cap=PROBE_POINTS)
        if found.counterexample is not None:
            witness = found.counterexample
            probe_kind = witness.probe
            checked += 1  # the point where the sides differ is a checked point that did not agree
            passed = False
            note = "a targeted probe found a point where the two sides differ"
    return (
        Verification(
            symbolic_zero=symbolic_zero,
            numeric_points_checked=checked,
            numeric_points_agreed=agreed,
            numeric_points_skipped=skipped,
            numeric_points_probed=probed,
            probe_kind=probe_kind,
            probes_cut_short=probes_cut_short,
            probe_outcome=probe_outcome,
            passed=passed,
            note=note,
        ),
        witness,
    )


def constant_decimal(expr: sp.Expr, digits: int = 15) -> str | None:
    """The decimal value of an expression without symbols, to `digits` significant digits, or None (a symbol, a sum, a
    complex or undefined value, or two precisions that do not agree)."""
    if expr.free_symbols or expr.atoms(sp.Sum, sp.Product, sp.Integral, sp.MatrixBase):
        return None
    try:
        low, high = sp.N(expr, digits + 15), sp.N(expr, digits + 45)
    except Exception:  # no value is not an error of the caller's result
        return None
    if not (high.is_Number and high.is_finite and low.is_Number):
        return None
    if abs(high - low) > abs(high) * sp.Float(10, digits + 45) ** -(digits + 5):
        return None
    with mpmath.workdps(digits + 45):
        return str(mpmath.nstr(mpmath.mpf(str(high)) if high else mpmath.mpf(0), digits))


def verify_equal(
    original: sp.Expr,
    candidate: sp.Expr,
    *,
    symbolic: bool = True,
    max_points: int = 12,
    probe: bool = True,
    where_defined: bool = False,
) -> Verification:
    """Numeric agreement is what decides `passed`; the symbolic zero test is extra evidence.

    Pass `symbolic=False` where many verifications share one time budget (rule application):
    `sp.simplify(a - b)` can be slower than everything else together. `max_points` (at least
    `MIN_VALID_POINTS`) lowers the sample size for the many screening checks of a search; the
    reported chain is re-verified with the default. When the random points agree, targeted probes
    (`counterexample.py`) look for a disagreement near boundaries, branch cuts and large integers;
    `probe=False` skips them. Agreement is evidence, never proof. `where_defined`: see `numeric_detail`.
    """
    return verify_with_witness(
        original,
        candidate,
        symbolic=symbolic,
        max_points=max_points,
        probe=probe,
        where_defined=where_defined,
    )[0]


EL_POINTS = 6  # test paths per coordinate
EL_REL_TOL = 1e-7  # nested numerical differentiation is less exact than plain evaluation
EL_DPS = 40


def _real_sample(symbol: sp.Symbol, rng: random.Random) -> float:
    """A real value consistent with the symbol's assumptions (a point on a test path)."""
    return float(sp.re(_sample(symbol, rng)))


Coeffs = list[float]


def _el_reference(
    f: Callable[..., mpmath.mpf],
    i: int,
    a: Coeffs,
    b: Coeffs,
    c: Coeffs,
    d: Coeffs,
    t0: float,
    pmp: list[mpmath.mpf],
) -> complex | None:
    """`d/ds (dL/dqdot_i) - dL/dq_i` on the cubic path `q(s) = a + b s + c s^2 + d s^3`, at s = 0."""
    n = len(a)

    def momentum(s: mpmath.mpf) -> mpmath.mpf:
        qs = [a[j] + b[j] * s + c[j] * s**2 + d[j] * s**3 for j in range(n)]
        qds = [b[j] + 2 * c[j] * s + 3 * d[j] * s**2 for j in range(n)]

        def along(x: mpmath.mpf) -> mpmath.mpf:
            v = list(qds)
            v[i] = x
            return f(*qs, *v, t0 + s, *pmp)

        return mpmath.diff(along, qds[i])

    def along_q(x: mpmath.mpf) -> mpmath.mpf:
        v = list(a)
        v[i] = x
        return f(*v, *b, t0, *pmp)

    try:
        value = complex(mpmath.diff(momentum, 0) - mpmath.diff(along_q, a[i]))
    except (ArithmeticError, ValueError, TypeError):
        return None
    return value if value == value else None


def euler_lagrange_check(
    lagrangian: sp.Expr,
    q: Sequence[sp.Symbol],
    qd: Sequence[sp.Symbol],
    qdd: Sequence[sp.Symbol],
    t: sp.Symbol,
    derived: Sequence[sp.Expr],
    *,
    seed: int = 20260102,
) -> list[Verification]:
    """Check each derived Euler-Lagrange expression without using SymPy's differentiation.

    Along a random cubic path `q_i(s)` (with `t = t0 + s`) the value `d/ds (dL/dqdot_i) - dL/dq_i` is
    computed by nested numerical differentiation of the lambdified Lagrangian (mpmath, 40 digits) and
    compared with the derived expression evaluated at `q, qdot, qddot` of that path. One
    `Verification` per coordinate; `passed` needs enough valid points and all of them agreeing.
    """
    n = len(q)
    symbols_in = lagrangian.free_symbols.union(*(e.free_symbols for e in derived))
    fixed = {*q, *qd, *qdd, t}
    params = sorted(symbols_in - fixed, key=lambda s: s.name)
    note = "numerical differentiation of L along random paths agrees with the derived expression"
    try:
        f = sp.lambdify([*q, *qd, t, *params], lagrangian, "mpmath")
    except Exception:
        return [
            Verification(note="the Lagrangian could not be evaluated numerically") for _ in range(n)
        ]
    rng = random.Random(seed)  # noqa: S311 - deterministic sampling, not cryptographic
    checked = [0] * n
    agreed = [0] * n
    with mpmath.workdps(EL_DPS):
        for _ in range(SAMPLE_ATTEMPTS):
            if min(checked) >= EL_POINTS:
                break
            a = [_real_sample(s, rng) for s in q]
            b = [rng.uniform(-2.0, 2.0) for _ in q]
            c = [rng.uniform(-2.0, 2.0) for _ in q]
            d = [rng.uniform(-2.0, 2.0) for _ in q]
            t0 = _real_sample(t, rng)
            pvals = [_sample(s, rng) for s in params]
            pmp = [mpmath.mpmathify(complex(v)) for v in pvals]

            values: dict[sp.Symbol, sp.Expr] = {}
            for i in range(n):
                values[q[i]] = sp.Float(a[i])
                values[qd[i]] = sp.Float(b[i])
                values[qdd[i]] = sp.Float(2 * c[i])
            values[t] = sp.Float(t0)
            values.update(zip(params, pvals, strict=True))

            for i in range(n):
                reference = _el_reference(f, i, a, b, c, d, t0, pmp)
                if reference is None:
                    continue
                got = _evaluate(derived[i], values)
                if got is None:
                    continue
                checked[i] += 1
                scale = max(1.0, abs(got), abs(reference))
                if abs(got - reference) <= EL_REL_TOL * scale:
                    agreed[i] += 1
    return [
        Verification(
            symbolic_zero=False,
            numeric_points_checked=checked[i],
            numeric_points_agreed=agreed[i],
            passed=checked[i] >= MIN_VALID_POINTS and agreed[i] == checked[i],
            note=note
            if checked[i] >= MIN_VALID_POINTS and agreed[i] == checked[i]
            else "too few valid sample points or a disagreement was found",
        )
        for i in range(n)
    ]


# A screen, not a verification: `clearly_nonzero` may only rule a candidate *out* before the symbolic test
# would. A nonzero value of an expression at one point proves it is not identically zero, provided the value
# is not rounding noise. So the value must exceed SCREEN_REL_TOL of the size of the terms that cancel in it,
# and agree between two working precisions to far better than that; anything small or unstable is "not
# clearly nonzero" and the caller goes on to its symbolic test as before.
SCREEN_REL_TOL = 1e-8
SCREEN_DIGITS = (30, 60)
SCREEN_POINTS = 4


def clearly_nonzero(expr: sp.Expr, *, seed: int = 20261126, points: int = SCREEN_POINTS) -> bool:
    """True only if `expr` is shown to be nonzero at a sampled point (never a proof that it is zero).

    The terms of `expr` (its top-level sum, not expanded) are evaluated separately at assumption-respecting
    points, as exact rationals through mpmath at 30 and 60 digits. A point counts when the sum exceeds
    `SCREEN_REL_TOL` times the sum of the terms' sizes and the two precisions agree to 1e-20 of that size:
    a true zero leaves at most ~1e-50 of it at 60 digits. Points where evaluation fails are skipped.
    """
    if contains_indexed(expr) or contains_distribution(expr):
        return False
    terms = list(sp.Add.make_args(expr))
    symbols = sorted(expr.free_symbols, key=lambda s: s.name)
    if not symbols:
        try:
            return bool(abs(complex(expr.evalf(60))) > 1e-30)
        except (TypeError, ValueError):
            return False
    evaluators = [_high_precision(sp.Add(*terms), symbols, d) for d in SCREEN_DIGITS]
    size = _high_precision_terms(terms, symbols, SCREEN_DIGITS[-1])
    rng = random.Random(seed)  # noqa: S311 - deterministic sampling, not cryptographic
    seen = 0
    for _ in range(SAMPLE_ATTEMPTS):
        values = {s: _sample(s, rng, spread=max(1, len(symbols))) for s in symbols}
        low, high = (evaluate(values) for evaluate in evaluators)
        scale = size(values)
        if not isinstance(low, complex) or not isinstance(high, complex) or scale is None:
            continue
        seen += 1
        if scale > 0 and abs(high) > SCREEN_REL_TOL * scale and abs(high - low) <= 1e-20 * scale:
            return True
        if seen >= points:
            break
    return False


def _high_precision_terms(
    terms: Sequence[sp.Expr], symbols: Sequence[sp.Symbol], digits: int
) -> Callable[[dict[sp.Symbol, sp.Expr]], float | None]:
    """Sum of |term| at a point, at `digits` digits (None where a term is undefined there)."""
    evaluators = [_high_precision(t, symbols, digits) for t in terms]

    def size(values: dict[sp.Symbol, sp.Expr]) -> float | None:
        total = 0.0
        for evaluate in evaluators:
            value = evaluate(values)
            if not isinstance(value, complex):
                return None
            total += abs(value)
        return total

    return size
