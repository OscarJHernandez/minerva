"""Limits of an expression as a variable tends to a point, and of a Riemann sum as its size tends to infinity.

SymPy (`limit`, a leading term of a series) and, for a Riemann sum, the integral of the summand's limit shape
only **propose**. A value is shown only if an independent numerical check agrees; otherwise the result is
`not_verified` and nothing is displayed.

The check never uses the route that proposed the candidate. It evaluates the ORIGINAL parsed expression with
mpmath at a sequence of points approaching the target, at two high precisions:

- a finite value: at every scale (10^-2 ... 10^-24 away from the point, or 10^2 ... 10^24 out) the worst error
  over a fixed window of 24 points must shrink, at a measured decay rate (per decade) that is positive and
  consistent across the last scales, and the values must be stable between the two precisions. The window is
  deterministic and irrational-looking (a golden-ratio sequence) so a function that equals its candidate only on
  round points (`sin(pi/x)` at `x = 10^-j`) is caught. A candidate that is off by any amount larger than the
  error at the closest scale makes the error stall (rate 0) and is rejected: a limit wrong by 1e-6 never passes;
- plus or minus infinity: the worst value over the window must have the right sign and must grow at every scale,
  with increments that do not shrink (a convergent sequence has shrinking increments) and end above 10;
- a Riemann sum with symbolic size N (`(1/N) sum_{k=1}^{N} f(k/N)`): the candidate is the integral of
  `lim N * (prefactor) * (summand)(k = uN)` over the range of `u = k/N`; the check evaluates the partial sums at
  explicit sizes N = 25, 50, ..., 3200 (the sums expanded term by term, never `Sum.doit` at symbolic N), at two
  precisions and at parameters sampled from the declared assumptions, extrapolates them by Richardson's
  elimination with exponents measured from the data, and requires the candidate to agree with the extrapolated
  value to within the measured uncertainty, which itself must be below 1e-9 (relative).

Evidence is numerical. Nothing here is "proved": the result says "checked numerically" and reports the
decay rate and the error at the closest scale it measured as a measurement, never a bound. A two-sided limit is
stated only if both one-sided limits were verified and agree; if both were verified and differ, the limit "does
not exist" (status `unsupported`, reason `one_sided_limits_differ`); if either side is not verified, so is the
two-sided limit. An oscillating expression (`sin(1/x)`) has no candidate and is never verified. The variable's
point is `\\infty`, `-\\infty` or a finite real constant.
"""

from __future__ import annotations

import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from typing import Any, Literal

import mpmath
import sympy as sp
from pydantic import BaseModel, Field

from .build import Builder
from .clock import stop_at
from .errors import (
    LimitError,
    MinervaMathError,
    ParseError,
    RangeNotProvable,
    UnsupportedInput,
    diagnostic_of,
)
from .indexed.randoms import RANDOM_TYPES
from .latexprint import to_latex
from .models import ExpressionInput, Limits, Status
from .notation.models import InputAware, InputCode, InputDiagnostic
from .verify import _exact, _sample

# --- constants of the check (measurements and thresholds, not user choices) --------------------
DPS = (150, 250)  # the two precisions of the sequence check
SUM_DPS = (30, 50)  # the two precisions of the partial sums
SCALES = tuple(range(2, 26, 2))  # 10^2 ... 10^24 (distance from the point, or size)
WINDOW = 24  # points per scale (worst case over them)
TAIL = 5  # the scales that decide (the last ones where the values are stable)
RATE_MIN = 0.2  # least decay exponent per decade of a finite limit's error
RATE_SPREAD = 0.15  # the tail's rates may differ by this much (absolute) ...
RATE_SPREAD_REL = 0.15  # ... plus this share of their mean
STABLE = mpmath.mpf(10) ** -8  # values at the two precisions agree to this share of the error
GROWTH_MIN = 10  # a divergent value ends above this
INCREMENT_SLACK = 0.9  # growth increments may not shrink below this share of the previous one
PARAMETER_SETS = 3
MIN_PARAMETER_SETS = 2
SUM_SIZES = tuple(25 * 2**j for j in range(8))  # 25 ... 3200
BOUND_VALUES = (2, 3, 4)  # the samples of a positive integer that multiplies the number of terms
SUM_TERMS = 40_000  # terms of all partial sums at one precision and parameter set
SUM_UNCERTAINTY = mpmath.mpf(10) ** -9  # relative: the extrapolation must be this sure
SUM_RATE_MIN = 0.25
TIME_SHARE = 0.85  # of the sandbox time, for everything here
PROPOSAL_SHARE = 0.4  # of the sandbox time, for SymPy's own search

POINT_INFINITY = frozenset(
    {"oo", "\\infty", "infty", "inf", "infinity", "∞", "+oo", "+\\infty", "+∞"}
)
POINT_MINUS_INFINITY = frozenset({"-oo", "-\\infty", "-infty", "-inf", "-infinity", "-∞"})

Kind = Literal["finite", "plus_infinity", "minus_infinity"]
Side = Literal["right", "left", "infinity"]
Reason = Literal[
    "no_candidate",  # SymPy and the series gave no single value (oscillation, a pole of both signs, ...)
    "numeric_disagrees",  # the candidate failed the independent check
    "convergence_not_established",  # the check could not decide (rate, stability, undefined points)
    "one_side_unverified",  # a two-sided limit with a side that was not verified
    "one_sided_limits_differ",  # both sides verified, different: the two-sided limit does not exist
    "sum_form_not_supported",  # a sum that is not a Riemann sum of the supported shape
    "point_unreadable",
    "unsupported_form",
    "resource_limit",
]
Verdict = Literal[
    "agrees",  # error shrinks at a consistent rate (or the values are exactly the candidate)
    "grows",  # an infinite limit: monotone growth that does not slow
    "extrapolated",  # a Riemann sum: partial sums extrapolate to the candidate within the uncertainty
    "stalls",  # the error stops shrinking: the candidate is off
    "rate_inconsistent",
    "not_monotone",
    "growth_slows",
    "wrong_sign",
    "unstable_precision",
    "undefined_points",
    "not_real",
    "too_few_parameter_sets",
    "uncertain_extrapolation",
]
ClaimVerdict = Literal["confirmed", "differs", "not_confirmed"]

_PHI = 0.6180339887498949
OFFSETS: tuple[Fraction, ...] = tuple(
    1 + 9 * Fraction(round(((i * _PHI) % 1) * 10**9), 10**9) for i in range(1, WINDOW + 1)
)


# --- models ------------------------------------------------------------------------------------
class LimitInput(BaseModel):
    expression: ExpressionInput
    variable: str = Field(min_length=1, max_length=32)
    # a finite real constant (text syntax: 0, 1/2, pi), or \infty, -\infty (oo, -oo)
    point: str = Field(default="0", max_length=64)
    direction: Literal["both", "+", "-"] = "both"
    # the value a student or the model claims (same syntax as the expression, or \infty / -\infty)
    claimed: str | None = Field(default=None, max_length=400)


class LimitCheck(BaseModel):
    """What the independent check measured for one side (or for the sum), on the original expression."""

    kind: Literal["finite", "plus_infinity", "minus_infinity"] = "finite"
    method: Literal["sequence", "partial_sums"] = "sequence"
    passed: bool = False
    verdict: Verdict | None = None
    samples: int = 0  # points (or partial sums) evaluated at the higher precision
    scales: int = 0
    parameter_sets: int = 0
    precisions: list[int] = Field(default_factory=list)
    rate: str | None = (
        None  # measured decay (error ~ distance^rate), or the extrapolation's exponent
    )
    rate_spread: str | None = None
    closest_error: str | None = (
        None  # the worst error at the closest scale / the uncertainty: a measurement
    )
    closest_scale: str | None = None  # how close that was, e.g. "1e-24"
    sequence_summary: str | None = None  # includes the sampling window, not a pointwise error
    extrapolated: str | None = None  # partial sums: the extrapolated value, decimal
    sizes: list[int] = Field(default_factory=list)  # partial sums: the N used


class SideResult(BaseModel):
    side: Side
    status: Status
    kind: Kind | None = None
    limit_latex: str | None = None
    source: Literal["sympy_limit", "series", "riemann_integral", "claimed"] | None = None
    reason: Reason | None = None
    check: LimitCheck | None = None


class LimitVerification(BaseModel):
    """Read by the evidence record: the sequence points evaluated, and that no symbolic zero exists."""

    points_checked: int = 0
    points_agreed: int = 0
    symbolic_zero: bool = False
    passed: bool = False
    note: str = ""


class LimitResult(InputAware):
    status: Status
    variable: str | None = None
    point_latex: str | None = None
    direction: Literal["both", "+", "-"] | None = None
    input_latex: str | None = None
    # the limit when it exists (finite or +-infinity); None when it does not exist or was not verified
    limit_latex: str | None = None
    limit_text: str | None = (
        None  # the same value in text syntax (`1/2`, `log(2)`, `oo`), re-readable
    )
    kind: Kind | None = None
    existence: Literal["exists", "does_not_exist"] | None = None
    source: Literal["sympy_limit", "series", "riemann_integral", "claimed"] | None = None
    method: Literal["sequence", "partial_sums"] | None = None
    sides: list[SideResult] = Field(default_factory=list)
    claimed_latex: str | None = None
    claim_verdict: ClaimVerdict | None = None
    verification: LimitVerification | None = None
    reason: Reason | None = None
    notes: list[str] = Field(default_factory=list)
    message: str = ""
    duration_ms: int = 0


def _fail(
    status: Status,
    message: str,
    reason: Reason | None = None,
    diagnostic: InputDiagnostic | None = None,
    **extra: Any,
) -> LimitResult:
    return LimitResult(
        status=status, message=message, reason=reason, diagnostic=diagnostic, **extra
    )


class _OutOfTime(Exception):
    """The wall-clock share of this operation ended: an answer becomes a refusal, never the other way."""


@dataclass
class _Budget:
    deadline: float

    def check(self) -> None:
        if time.monotonic() > self.deadline:
            raise _OutOfTime


# --- reading the point and the claim ------------------------------------------------------------
def _no_hidden_variable(expr: sp.Expr, variable: str) -> None:
    """Refuse `H_{kN}` as N tends to infinity: the subscript makes it one name, a constant to every check here, so
    its "limit" would be the name itself. A subscript is taken to use the variable when it is the variable, alone or
    after a number or one other letter (`N`, `2N`, `kN`), and never when it is a longer word (`x_{min}`)."""
    uses = re.compile(rf"(?:\d+|[A-Za-z])?{re.escape(variable)}")
    hidden = sorted(
        s.name
        for s in expr.free_symbols
        if isinstance(s, sp.Symbol)
        and s.name != variable
        and "_" in s.name
        and uses.fullmatch(s.name.split("_", 1)[1].strip("_{}"))
    )
    if hidden:
        raise UnsupportedInput(
            f"{', '.join(hidden)} contains {variable} only inside a name, so nothing here depends on {variable} through it and "
            f"no limit can be taken. Write it out in {variable}: a harmonic number H_{{{variable}}} is "
            f"\\sum_{{j=1}}^{{{variable}}} \\frac{{1}}{{j}}, any other sequence is its formula. If it really is a "
            "constant, give it another name."
        )


def _infinity_sign(text: str) -> int:
    """+1 for +infinity, -1 for -infinity, 0 for anything else (a finite point)."""
    token = "".join(text.split()).lower().strip("$")
    if token in {t.lower() for t in POINT_INFINITY}:
        return 1
    if token in {t.lower() for t in POINT_MINUS_INFINITY}:
        return -1
    return 0


def _read(text: str, fmt: str, assumptions: dict[str, list[str]], limits: Limits) -> sp.Expr:
    from .ops import parse_expression

    return parse_expression(
        ExpressionInput(
            input=text, format="latex" if fmt == "latex" else "text", assumptions=assumptions
        ),
        limits,
        allow_sums=True,
    )


def _read_point(text: str, limits: Limits) -> sp.Expr:
    """A finite point: text syntax (0, 1/2, pi), or LaTeX when it has a backslash (\\pi, \\frac{\\pi}{2})."""
    if "\\" in text or "{" in text:
        return _read(text, "latex", {}, limits)
    return _read(text, "text", {}, limits)


def _no_limit_operator(text: str) -> None:
    if "\\lim" in text or "lim_" in text.replace(" ", "").lower():
        raise ParseError(
            "give the expression only, without \\lim: the variable and the point are separate arguments",
            code=InputCode.LIMIT_IN_EXPRESSION,
            suggestions=["expression", "variable", "point"],
        )


# --- numeric machinery ---------------------------------------------------------------------------
def _mp(value: sp.Expr) -> Any:
    """An mpmath number at the working precision for an exact or float SymPy sample."""
    re_part, im_part = _exact(value)
    return mpmath.mpc(re_part, im_part) if im_part != 0 else re_part


def _call(function: Callable[..., Any], *args: Any) -> Any:
    """The value of a lambdified function, or None where it is undefined, overflows or is not a number."""
    try:
        out = function(*args)
    except (ZeroDivisionError, ValueError, OverflowError, TypeError, AttributeError, KeyError):
        return None
    try:
        if isinstance(out, (bool, str)):
            return None
        value = +mpmath.mpmathify(
            out
        )  # unary plus evaluates a constant (e, pi) at the working precision
        if isinstance(value, (mpmath.mpf, mpmath.mpc)):
            return value if mpmath.isfinite(value) else None
    except (TypeError, ValueError):
        return None
    return None


def _real_part(value: Any) -> Any | None:
    """The value as a real number, or None if it has a non-negligible imaginary part."""
    if isinstance(value, mpmath.mpc):
        if abs(value.imag) > mpmath.mpf(10) ** -30 * max(abs(value.real), 1):
            return None
        return value.real
    return value


class _Problem:
    """One expression, one variable, and the numeric evaluators the checks share."""

    def __init__(
        self,
        expr: sp.Expr,
        var: sp.Symbol,
        params: list[sp.Symbol],
        point: sp.Expr | None,  # None: infinity
        budget: _Budget,
    ) -> None:
        self.expr = expr
        self.var = var
        self.params = params
        self.point = point
        self.budget = budget
        self.integer = bool(var.is_integer)
        self.f = sp.lambdify([var, *params], expr, modules="mpmath")

    def parameter_sets(self) -> list[dict[sp.Symbol, sp.Expr]]:
        if not self.params:
            return [{}]
        rng = random.Random(20261206)  # noqa: S311  (a fixed seed: the same samples every run)
        return [
            {p: _sample(p, rng, wide=False, spread=len(self.params)) for p in self.params}
            for _ in range(PARAMETER_SETS)
        ]

    def at(self, x: Any, values: dict[sp.Symbol, sp.Expr]) -> Any:
        self.budget.check()
        return _call(self.f, x, *[_mp(values[p]) for p in self.params])

    def position(self, scale: int, offset: Fraction, side: Side) -> Any:
        """The sample point at 10^-scale from a finite point, or 10^scale towards infinity."""
        m = mpmath.mpf(offset.numerator) / offset.denominator
        if side == "infinity":
            x = m * mpmath.mpf(10) ** scale
            if self.integer:
                x = mpmath.floor(x)
            return x
        if self.point is None:
            raise ValueError("a finite point is needed")
        a = sp.lambdify([], self.point, modules="mpmath")()
        step = m * mpmath.mpf(10) ** -scale
        return a + step if side == "right" else a - step


def _candidate_value(
    cand: sp.Expr, values: dict[sp.Symbol, sp.Expr], params: list[sp.Symbol]
) -> Any:
    """The candidate at one parameter set, at the working precision (None where undefined)."""
    function = sp.lambdify(params, cand, modules="mpmath")
    return _call(function, *[_mp(values[p]) for p in params])


def _rate(a: Any, b: Any) -> float:
    """Decay exponent per decade between two errors that are two decades apart."""
    return float(mpmath.log10(a / b)) / 2.0


def _decimal(x: Any, digits: int = 4) -> str:
    return str(mpmath.nstr(x, digits))


@dataclass
class _Tail:
    """Worst error (or smallest signed value) per scale at both precisions, for one side and one set."""

    scales: list[int]
    low: list[Any]  # per scale, at DPS[0]
    high: list[Any]  # per scale, at DPS[1]
    stable: list[bool]


def _scan(
    problem: _Problem,
    cand: sp.Expr,
    kind: Kind,
    side: Side,
    values: dict[sp.Symbol, sp.Expr],
) -> _Tail | str:
    """Measure one side at one parameter set; a string is the verdict when the points are not usable."""
    out: dict[int, list[Any]] = {}
    for position, dps in enumerate(DPS):
        with mpmath.workdps(dps):
            target = None
            if kind == "finite":
                target = _candidate_value(cand, values, problem.params)
                if target is None:
                    return "undefined_points"
            rows: list[Any] = []
            for scale in SCALES:
                row: list[Any] = []
                for offset in OFFSETS:
                    v = problem.at(problem.position(scale, offset, side), values)
                    if v is None:
                        return "undefined_points"
                    if kind == "finite":
                        row.append(v - target)
                    else:
                        r = _real_part(v)
                        if r is None:
                            return "not_real"
                        row.append(r if kind == "plus_infinity" else -r)
                rows.append(row)
            out[position] = rows
    low, high, stable = [], [], []
    floor = mpmath.mpf(10) ** -(DPS[0] - 25)
    with mpmath.workdps(DPS[1]):
        for s in range(len(SCALES)):
            lo_row, hi_row = out[0][s], out[1][s]
            if kind == "finite":
                worst_hi = max(abs(v) for v in hi_row)
                worst_lo = max(abs(v) for v in lo_row)
            else:
                worst_hi = min(hi_row)
                worst_lo = min(lo_row)
            gap = max(abs(a - b) for a, b in zip(lo_row, hi_row, strict=True))
            if kind == "finite":
                ok = gap <= max(STABLE * worst_hi, floor)
            else:
                ok = gap <= STABLE * max(abs(worst_hi), 1)
            low.append(worst_lo)
            high.append(worst_hi)
            stable.append(bool(ok))
    return _Tail(list(SCALES), low, high, stable)


def _suffix(stable: list[bool]) -> list[int]:
    """Indices of the latest run of consecutive stable scales that is long enough to decide (else empty)."""
    runs: list[list[int]] = []
    current: list[int] = []
    for i, ok in enumerate(stable):
        if ok:
            current.append(i)
        else:
            if current:
                runs.append(current)
            current = []
    if current:
        runs.append(current)
    long_enough = [r for r in runs if len(r) >= TAIL]
    return long_enough[-1] if long_enough else []


def _judge_finite(tail: _Tail) -> tuple[Verdict, dict[str, Any]]:
    run = _suffix(tail.stable)
    if len(run) < TAIL:
        return "unstable_precision", {}
    idx = run[-TAIL:]
    floor = mpmath.mpf(10) ** -(DPS[0] - 25)
    errors = [tail.high[i] for i in idx]
    closest = errors[-1]
    info: dict[str, Any] = {"closest_error": closest, "closest_scale": SCALES[idx[-1]]}
    if all(e <= floor for e in errors):
        return "agrees", info  # exactly the candidate at every sampled point
    live = [(a, b) for a, b in pairwise(errors) if a > floor and b > floor]
    if len(live) < 2 and any(e <= floor for e in errors):
        return "rate_inconsistent", info
    rates = [_rate(a, b) for a, b in live]
    info["rate"] = sum(rates) / len(rates)
    info["spread"] = max(rates) - min(rates)
    if min(rates) < RATE_MIN:
        return ("stalls" if max(rates) < RATE_MIN else "rate_inconsistent"), info
    if info["spread"] > RATE_SPREAD + RATE_SPREAD_REL * info["rate"]:
        return "rate_inconsistent", info
    return "agrees", info


def _judge_infinite(tail: _Tail) -> tuple[Verdict, dict[str, Any]]:
    run = _suffix(tail.stable)
    if len(run) < TAIL:
        return "unstable_precision", {}
    idx = run[-TAIL:]
    g = [tail.high[i] for i in idx]
    info: dict[str, Any] = {"closest_error": g[-1], "closest_scale": SCALES[idx[-1]]}
    if g[0] <= 0:
        return "wrong_sign", info
    steps = [b - a for a, b in pairwise(g)]
    if any(d <= 0 for d in steps):
        return "not_monotone", info
    if any(b < INCREMENT_SLACK * a for a, b in pairwise(steps)):
        return "growth_slows", info
    if g[-1] < GROWTH_MIN:
        return "growth_slows", info
    return "grows", info


def check_sequence(problem: _Problem, cand: sp.Expr, kind: Kind, side: Side) -> LimitCheck:
    """The independent check of one candidate on one side, at every parameter set."""
    check = LimitCheck(kind=kind, method="sequence", precisions=list(DPS), scales=len(SCALES))
    sets = problem.parameter_sets()
    verdicts: list[Verdict] = []
    infos: list[dict[str, Any]] = []
    used = 0
    for values in sets:
        result = _scan(problem, cand, kind, side, values)
        if isinstance(result, str):
            if problem.params and result == "undefined_points":
                continue  # a parameter set that makes the expression or the candidate undefined is skipped
            verdicts.append(result)  # type: ignore[arg-type]
            infos.append({})
            continue
        used += 1
        check.samples += len(SCALES) * WINDOW
        verdict, info = (_judge_finite if kind == "finite" else _judge_infinite)(result)
        verdicts.append(verdict)
        infos.append(info)
    check.parameter_sets = used
    if problem.params and used < MIN_PARAMETER_SETS:
        check.verdict = "too_few_parameter_sets" if not verdicts else verdicts[0]
        return check
    if not verdicts:
        check.verdict = "undefined_points"
        return check
    good: Verdict = "agrees" if kind == "finite" else "grows"
    bad = next((v for v in verdicts if v != good), None)
    if bad is not None:
        check.verdict = bad
        _fill(check, [i for i in infos if i], kind, side)
        return check
    check.passed = True
    check.verdict = good
    _fill(check, infos, kind, side)
    return check


def _fill(check: LimitCheck, infos: list[dict[str, Any]], kind: str, side: Side) -> None:
    if not infos:
        return
    with mpmath.workdps(30):
        measured = [i for i in infos if "closest_error" in i]
        if measured:
            # Parameter sets may have different last stable windows. Keep the scale of
            # the reported extremum. The point, not the candidate, sets its direction.
            pick = max if kind == "finite" else min
            sample = pick(measured, key=lambda i: i["closest_error"])
            worst = sample["closest_error"]
            floor = mpmath.mpf(10) ** -(DPS[0] - 25)
            below = kind == "finite" and worst <= floor
            check.closest_error = f"below 1e-{DPS[0] - 25}" if below else _decimal(worst)
            exponent = sample["closest_scale"] * (1 if side == "infinity" else -1)
            check.closest_scale = f"1e{exponent:+d}"
            axis = "magnitude" if side == "infinity" else "distance"
            window = f"{axis} in [{check.closest_scale}, 1e{exponent + 1:+d})"
            quantity = "worst sampled error" if kind == "finite" else "smallest signed growth value"
            check.sequence_summary = f"{quantity} {check.closest_error} for sampled {window}"
    rates = [i["rate"] for i in infos if "rate" in i]
    if rates:
        check.rate = f"{sum(rates) / len(rates):.2f}"
        check.rate_spread = f"{max(i['spread'] for i in infos if 'spread' in i):.2f}"
        if check.sequence_summary:
            base = "inverse magnitude" if side == "infinity" else "distance"
            check.sequence_summary += (
                f". Observed error decay like ({base})^{check.rate} (spread {check.rate_spread})"
            )


# --- Riemann sums ---------------------------------------------------------------------------------
@dataclass
class _SumShape:
    prefactor: sp.Expr
    summation: sp.Sum
    index: sp.Symbol
    lower: sp.Expr
    upper: sp.Expr
    body: sp.Expr


def _joined(expr: sp.Expr) -> sp.Expr:
    """`c * (sum_{j=a}^{U} f - sum_{j=a}^{V} f)` as the one sum `c * sum_{j=V+1}^{U} f`: the shared terms cancel exactly.
    Only for the same first index and the same terms, and only when U >= V holds under the declared assumptions;
    anything else is returned as it was."""
    terms = expr.args if isinstance(expr, sp.Add) and len(expr.args) == 2 else ()
    parts: list[tuple[sp.Expr, sp.Sum]] = []
    for term in terms:
        nodes = [a for a in sp.Mul.make_args(term) if isinstance(a, sp.Sum)]
        if len(nodes) != 1 or len(nodes[0].limits) != 1 or len(nodes[0].limits[0]) != 3:
            return expr
        parts.append((sp.Mul(*[a for a in sp.Mul.make_args(term) if a != nodes[0]]), nodes[0]))
    if len(parts) != 2 or parts[0][0].has(sp.Sum) or sp.expand(parts[0][0] + parts[1][0]) != 0:
        return expr
    (_, first), (_, second) = parts
    (i, low, _), (j, other_low, _) = first.limits[0], second.limits[0]
    if low != other_low or first.function != second.function.xreplace({j: i}):
        return expr
    for (factor, long), (_, short) in (parts, parts[::-1]):
        index, _, upper = long.limits[0]
        shorter = short.limits[0][2]
        if (
            sp.factor(upper - shorter).is_nonnegative is True
            and (shorter - low + 1).is_nonnegative is True
        ):
            return factor * sp.Sum(long.function, (index, shorter + 1, upper))
    return expr


def _sum_shape(expr: sp.Expr, var: sp.Symbol) -> _SumShape | None:
    """`prefactor * Sum(body, (k, lower, upper))` with the prefactor free of sums, or None."""
    sums = list(expr.atoms(sp.Sum))
    if len(sums) != 1:
        return None
    node = sums[0]
    if isinstance(expr, sp.Sum):
        prefactor: sp.Expr = sp.Integer(1)
    elif isinstance(expr, sp.Mul) and node in expr.args:
        prefactor = sp.Mul(*[a for a in expr.args if a != node])
    else:
        return None
    if prefactor.has(sp.Sum) or len(node.limits) != 1 or len(node.limits[0]) != 3:
        return None
    index, lower, upper = node.limits[0]
    if node.function.has(sp.Sum, sp.Product) or var not in (
        lower.free_symbols | upper.free_symbols
    ):
        return None
    return _SumShape(prefactor, node, index, lower, upper, node.function)


def _riemann_candidate(
    shape: _SumShape, var: sp.Symbol, params: list[sp.Symbol], deadline: float
) -> sp.Expr | None:
    """The integral of the limit shape `lim N * prefactor * body(k = u N)` over the range of u = k/N."""
    u = sp.Symbol("u", positive=True)
    big = sp.Symbol("M", positive=True)
    try:
        with stop_at(deadline):
            density = (var * shape.prefactor * shape.body).subs(shape.index, u * var)
            density = density.xreplace({var: big})
            limit_density = sp.limit(density, big, sp.oo)
            lo = sp.limit(shape.lower.xreplace({var: big}) / big, big, sp.oo)
            hi = sp.limit(shape.upper.xreplace({var: big}) / big, big, sp.oo)
            if not _plain(limit_density) or not limit_density.free_symbols <= {u, *params}:
                return None
            if not (lo.is_finite and hi.is_finite):
                return None
            if lo.is_real is not True or hi.is_real is not True or hi == lo:
                return None
            if (hi - lo).is_nonnegative is not True:
                return None
            value = sp.integrate(limit_density, (u, lo, hi))
    except _SYMPY_GAVE_UP:
        return None
    return value if _plain(value) else None


def _plain(value: Any) -> bool:
    """A value that can be a candidate: no limit left over, no infinity or NaN, no unevaluated object."""
    if not isinstance(value, sp.Expr):
        return False
    return not value.has(
        sp.oo, -sp.oo, sp.zoo, sp.nan, sp.AccumBounds, sp.Limit, sp.Integral, sp.Order, sp.Sum
    )


def check_partial_sums(
    shape: _SumShape,
    var: sp.Symbol,
    params: list[sp.Symbol],
    cand: sp.Expr,
    budget: _Budget,
    sets: list[dict[sp.Symbol, sp.Expr]],
) -> LimitCheck:
    check = LimitCheck(
        kind="finite", method="partial_sums", precisions=list(SUM_DPS), sizes=list(SUM_SIZES)
    )
    prefactor = sp.lambdify([var, *params], shape.prefactor, modules="mpmath")
    body = sp.lambdify([shape.index, var, *params], shape.body, modules="mpmath")
    lower = sp.lambdify([var, *params], shape.lower, modules="mpmath")
    upper = sp.lambdify([var, *params], shape.upper, modules="mpmath")
    used = 0
    worst_u = mpmath.mpf(0)
    rate_seen: list[float] = []
    last: Any = None
    for values in sets:
        series: dict[int, list[Any]] = {}
        target: Any = None
        terms = 0
        for dps in SUM_DPS:
            with mpmath.workdps(dps):
                args = [_mp(values[p]) for p in params]
                if dps == SUM_DPS[1]:
                    target = _candidate_value(cand, values, params)
                    if target is None:
                        break
                partial: list[Any] = []
                for n in SUM_SIZES:
                    lo = _call(lower, mpmath.mpf(n), *args)
                    hi = _call(upper, mpmath.mpf(n), *args)
                    scale = _call(prefactor, mpmath.mpf(n), *args)
                    if lo is None or hi is None or scale is None:
                        break
                    lo_i, hi_i = int(mpmath.nint(lo)), int(mpmath.nint(hi))
                    terms += max(hi_i - lo_i + 1, 0)
                    if terms > SUM_TERMS:
                        raise LimitError("the partial sums are too long to evaluate here")
                    total = mpmath.mpf(0)
                    undefined = False
                    for k in range(lo_i, hi_i + 1):
                        budget.check()
                        term = _call(body, mpmath.mpf(k), mpmath.mpf(n), *args)
                        if term is None:
                            undefined = True
                            break
                        total += term
                    if undefined:
                        break
                    partial.append(scale * total)
                if len(partial) == len(SUM_SIZES):
                    series[dps] = partial
        if target is None or len(series) < 2:
            continue
        used += 1
        check.samples += len(SUM_SIZES)
        with mpmath.workdps(SUM_DPS[1]):
            lows, highs = series[SUM_DPS[0]], series[SUM_DPS[1]]
            if any(
                abs(a - b) > mpmath.mpf(10) ** -18 * max(abs(b), 1)
                for a, b in zip(lows, highs, strict=True)
            ):
                check.verdict = "unstable_precision"
                return check
            if any(isinstance(v, mpmath.mpc) for v in highs) or isinstance(target, mpmath.mpc):
                # complex sums (an undeclared parameter is complex): each part is extrapolated on its own
                real_value, real_u, real_p = _richardson([mpmath.re(v) for v in highs])
                imag_value, imag_u, imag_p = _richardson([mpmath.im(v) for v in highs])
                value = mpmath.mpc(real_value, imag_value)
                uncertainty = max(real_u, imag_u)
                exponent = None if real_p is None or imag_p is None else min(real_p, imag_p)
            else:
                value, uncertainty, exponent = _richardson(highs)
            size = max(abs(target), 1)
            last = value
            if exponent is None or exponent < SUM_RATE_MIN:
                check.verdict = "uncertain_extrapolation"
                check.closest_error = _decimal(uncertainty)
                return check
            rate_seen.append(exponent)
            worst_u = max(worst_u, uncertainty / size)
            gap = abs(target - value)
            if uncertainty > SUM_UNCERTAINTY * size:
                check.verdict = "uncertain_extrapolation"
                check.closest_error = _decimal(uncertainty)
                return check
            if gap > 3 * uncertainty + mpmath.mpf(10) ** -15 * size:
                check.verdict = "stalls"
                check.closest_error = _decimal(gap)
                check.extrapolated = _decimal(value, 12)
                return check
    check.parameter_sets = used
    if params and used < MIN_PARAMETER_SETS:
        check.verdict = "too_few_parameter_sets"
        return check
    if used == 0:
        check.verdict = "undefined_points"
        return check
    check.passed = True
    check.verdict = "extrapolated"
    check.rate = f"{sum(rate_seen) / len(rate_seen):.2f}"
    check.closest_error = _decimal(worst_u)
    check.closest_scale = f"N={SUM_SIZES[-1]}"
    if last is not None:
        with mpmath.workdps(SUM_DPS[1]):
            check.extrapolated = _decimal(last, 12)
    return check


def _richardson(sequence: list[Any]) -> tuple[Any, Any, float | None]:
    """Extrapolate `S_j` at sizes `N0 * 2^j` to N -> infinity; (value, uncertainty, leading exponent).

    The exponent of the leading correction is measured from the last three terms (snapped to a multiple of one
    half when within 0.12) and then again at every level; the uncertainty is the difference of the last two
    values of the final level."""
    level = list(sequence)
    first: float | None = None
    tiny = mpmath.mpf(10) ** -(SUM_DPS[1] - 8)
    for _ in range(6):
        if len(level) < 3:
            break
        d1, d2 = level[-3] - level[-2], level[-2] - level[-1]
        if abs(d2) <= tiny * max(abs(level[-1]), 1):
            break
        ratio = d1 / d2
        if not isinstance(ratio, mpmath.mpf) or ratio <= 1:
            break
        p = float(mpmath.log(ratio, 2))
        snapped = round(p * 2) / 2
        if abs(p - snapped) <= 0.12:
            p = snapped
        if first is None:
            first = p
        factor = mpmath.mpf(2) ** p
        level = [(factor * level[j + 1] - level[j]) / (factor - 1) for j in range(len(level) - 1)]
    value = level[-1]
    spread = abs(level[-1] - level[-2]) if len(level) >= 2 else abs(value)
    if (
        first is None
        and len(level) >= 2
        and abs(level[-1] - level[-2]) <= tiny * max(abs(value), 1)
    ):
        return value, mpmath.mpf(0), SUM_RATE_MIN  # constant to working precision
    return value, spread, first


# a proposal that SymPy could not make (it raises PoleError, NotImplementedError, TypeError, ... and the
# search's own deadline): never an answer, only "no candidate"
_SYMPY_GAVE_UP = (Exception,)


# --- proposing candidates --------------------------------------------------------------------------
@dataclass
class _Candidate:
    value: sp.Expr
    source: Literal["sympy_limit", "series", "riemann_integral", "claimed"]


def _kind_of(value: sp.Expr) -> Kind:
    if value == sp.oo:
        return "plus_infinity"
    if value == sp.S.NegativeInfinity:
        return "minus_infinity"
    return "finite"


def _valid(value: Any, var: sp.Symbol, params: list[sp.Symbol]) -> bool:
    if not isinstance(value, sp.Expr):
        return False
    if value in (sp.oo, -sp.oo):
        return True
    if value.has(sp.oo, -sp.oo, sp.zoo, sp.nan, sp.AccumBounds, sp.Limit, sp.Order, sp.Sum):
        return False
    return var not in value.free_symbols and value.free_symbols <= set(params)


def _propose(
    expr: sp.Expr,
    var: sp.Symbol,
    params: list[sp.Symbol],
    point: sp.Expr | None,
    sign: int,
    side: Side,
    deadline: float,
) -> list[_Candidate]:
    found: list[_Candidate] = []

    def add(value: Any, source: Literal["sympy_limit", "series"]) -> None:
        if _valid(value, var, params) and all(value != c.value for c in found):
            found.append(_Candidate(value, source))

    try:
        with stop_at(deadline):
            if side == "infinity":
                add(sp.limit(expr, var, sp.oo if sign > 0 else -sp.oo), "sympy_limit")
            else:
                if point is None:
                    raise ValueError("a finite point is needed")
                add(sp.limit(expr, var, point, "+" if side == "right" else "-"), "sympy_limit")
    except _SYMPY_GAVE_UP:
        pass  # SymPy raises many kinds of error when it cannot do a limit: none is an answer
    try:
        with stop_at(deadline):
            add(_series_candidate(expr, var, point, sign, side), "series")
    except _SYMPY_GAVE_UP:
        pass
    return found


def _series_candidate(
    expr: sp.Expr, var: sp.Symbol, point: sp.Expr | None, sign: int, side: Side
) -> sp.Expr | None:
    """The leading term of the expression in `t = distance`, read as a value: finite, zero or infinite."""
    t = sp.Symbol("t", positive=True)
    if side == "infinity":
        shifted = expr.subs(var, sign / t)
    else:
        if point is None:
            raise ValueError("a finite point is needed")
        shifted = expr.subs(var, point + t if side == "right" else point - t)
    lead = shifted.as_leading_term(t)
    coefficient, exponent = lead.as_coeff_exponent(t)
    if coefficient.has(t) or exponent.has(t) or not exponent.is_number or not exponent.is_real:
        return None
    if exponent > 0:
        return sp.Integer(0)
    if exponent == 0:
        return coefficient
    if coefficient.is_number and coefficient.is_real and coefficient != 0:
        return sp.oo if coefficient > 0 else -sp.oo
    return None


# --- the operation -----------------------------------------------------------------------------------
def limit(data: LimitInput, limits: Limits) -> LimitResult:
    started = time.monotonic()
    budget = _Budget(started + TIME_SHARE * limits.timeout_seconds)
    deadline = started + PROPOSAL_SHARE * limits.timeout_seconds
    notes: list[str] = []
    try:
        result = _limit(data, limits, budget, deadline, notes)
    except _OutOfTime:
        result = _fail(
            Status.RESOURCE_LIMIT,
            "The numerical check ran out of time, so nothing is shown (a candidate that is not checked is never shown).",
            "resource_limit",
        )
    except RangeNotProvable as exc:
        result = _fail(Status.CONDITIONS_NOT_SATISFIED, str(exc), "unsupported_form")
    except LimitError as exc:
        result = _fail(Status.RESOURCE_LIMIT, str(exc), "resource_limit")
    except UnsupportedInput as exc:
        result = _fail(Status.UNSUPPORTED, str(exc), "unsupported_form")
    except MinervaMathError as exc:
        result = _fail(Status.PARSE_ERROR, str(exc), diagnostic=diagnostic_of(exc, "latex"))
    result.duration_ms = int((time.monotonic() - started) * 1000)
    return result


def _limit(
    data: LimitInput, limits: Limits, budget: _Budget, deadline: float, notes: list[str]
) -> LimitResult:
    expression = data.expression
    _no_limit_operator(expression.input)
    sign = _infinity_sign(data.point)
    assumptions = {k: list(v) for k, v in expression.assumptions.items()}
    try:
        expr = _read(expression.input, expression.format, assumptions, limits)
    except RangeNotProvable:
        # a sum up to N tends over the positive integers: read the variable so (stated, never silent)
        if data.variable in assumptions or sign == 0:
            raise
        assumptions[data.variable] = ["integer", "positive"]
        expr = _read(expression.input, expression.format, assumptions, limits)
        notes.append(
            f"{data.variable} was read as a positive integer: it is the upper limit of a sum, so it tends to "
            "infinity through the integers"
        )
    builder = Builder(assumptions, limits)
    var = builder.symbol(data.variable)
    _no_hidden_variable(expr, var.name)
    if expr.has(sp.Product, sp.Indexed, sp.IndexedBase, *RANDOM_TYPES):
        raise UnsupportedInput(
            "products, indexed data and expectations are not supported here; a limit takes an expression "
            "or a Riemann sum"
        )
    if sign:
        point: sp.Expr | None = None
        point_latex = "\\infty" if sign > 0 else "-\\infty"
    else:
        try:
            point = _read_point(data.point, limits)
        except MinervaMathError:
            return _fail(
                Status.PARSE_ERROR,
                "The point must be a finite real number (text syntax: 0, 1/2, pi) or \\infty or -\\infty.",
                "point_unreadable",
            )
        if point.free_symbols or point.is_real is not True or point.is_finite is not True:
            return _fail(
                Status.UNSUPPORTED,
                "The point must be a finite real number or \\infty or -\\infty (a symbolic point is not supported).",
                "point_unreadable",
            )
        point_latex = to_latex(point)
    base: dict[str, Any] = {
        "variable": var.name,
        "point_latex": point_latex,
        "direction": data.direction,
        "input_latex": to_latex(expr),
        "notes": notes,
    }
    if var.is_integer and not sign:
        return _fail(
            Status.UNSUPPORTED,
            f"{var.name} is an integer: it can only tend to infinity.",
            "unsupported_form",
            **base,
        )
    if sign and data.direction != "both":
        notes.append(
            "the direction was ignored: a variable tending to infinity has only one way to go"
        )
    params = sorted(
        (s for s in expr.free_symbols if s != var and isinstance(s, sp.Symbol)),
        key=lambda s: s.name,
    )
    sides: list[Side] = (
        ["infinity"]
        if sign
        else ["right"]
        if data.direction == "+"
        else ["left"]
        if data.direction == "-"
        else ["right", "left"]
    )
    claim: sp.Expr | None = None
    if data.claimed is not None:
        claim = _read_claim(data.claimed, expression, assumptions, limits, var, params)
        base["claimed_latex"] = to_latex(claim)
    problem = _Problem(expr, var, params, point, budget)
    if expr.has(sp.Sum):
        return _riemann(expr, var, params, sign, problem, claim, base, deadline, budget)
    return _general(problem, expr, var, params, point, sign, sides, claim, base, deadline)


def _read_claim(
    text: str,
    expression: ExpressionInput,
    assumptions: dict[str, list[str]],
    limits: Limits,
    var: sp.Symbol,
    params: list[sp.Symbol],
) -> sp.Expr:
    infinity = _infinity_sign(text)
    if infinity:
        return sp.oo if infinity > 0 else -sp.oo
    claim = _read(text, expression.format, assumptions, limits)
    if not _valid(claim, var, params):
        raise UnsupportedInput(
            "the claimed value must be a number, \\infty or -\\infty, free of the limit variable"
        )
    return claim


def _verify_candidate(problem: _Problem, cand: sp.Expr, side: Side) -> LimitCheck:
    return check_sequence(problem, cand, _kind_of(cand), side)


def _side_result(
    side: Side, cand: _Candidate | None, check: LimitCheck | None, reason: Reason | None
) -> SideResult:
    if cand is not None and check is not None and check.passed:
        return SideResult(
            side=side,
            status=Status.OK,
            kind=_kind_of(cand.value),
            limit_latex=to_latex(cand.value),
            source=cand.source,
            check=check,
        )
    return SideResult(
        side=side,
        status=Status.NOT_VERIFIED,
        reason=reason or "numeric_disagrees",
        check=check,
    )


def _same_value(problem: _Problem, a: sp.Expr, b: sp.Expr) -> bool:
    """Two verified candidates are one value: equal symbolically, or equal at every parameter set (60 digits)."""
    if a == b:
        return True
    if _kind_of(a) != _kind_of(b) or _kind_of(a) != "finite":
        return False
    sets = problem.parameter_sets()
    agreed = 0
    for values in sets:
        with mpmath.workdps(60):
            x = _candidate_value(a, values, problem.params)
            y = _candidate_value(b, values, problem.params)
            if x is None or y is None:
                continue
            if abs(x - y) > mpmath.mpf(10) ** -40 * max(abs(x), abs(y), 1):
                return False
            agreed += 1
    return agreed >= (MIN_PARAMETER_SETS if problem.params else 1)


_SIDE_WORDS = {"right": "from the right", "left": "from the left", "infinity": "along the variable"}


def _not_real_here(problem: _Problem, side: Side) -> bool:
    """Does the original expression take non-real values on this side (at a few sample points)?"""
    for values in problem.parameter_sets()[:1]:
        with mpmath.workdps(DPS[0]):
            for offset in OFFSETS[:4]:
                v = problem.at(problem.position(SCALES[2], offset, side), values)
                if isinstance(v, mpmath.mpc) and abs(v.imag) > mpmath.mpf(10) ** -30 * max(
                    1, abs(v.real)
                ):
                    return True
    return False


def _general(
    problem: _Problem,
    expr: sp.Expr,
    var: sp.Symbol,
    params: list[sp.Symbol],
    point: sp.Expr | None,
    sign: int,
    sides: list[Side],
    claim: sp.Expr | None,
    base: dict[str, Any],
    deadline: float,
) -> LimitResult:
    results: list[SideResult] = []
    chosen: dict[Side, sp.Expr] = {}
    claim_ok = claim is not None
    for side in sides:
        verified: _Candidate | None = None
        last_check: LimitCheck | None = None
        reason: Reason | None = None
        if claim is not None:
            check = _verify_candidate(problem, claim, side)
            if check.passed:
                results.append(_side_result(side, _Candidate(claim, "claimed"), check, None))
                chosen[side] = claim
                continue
            claim_ok = False
        candidates = _propose(expr, var, params, point, sign, side, deadline)
        if not candidates:
            reason = "no_candidate"
        for cand in candidates:
            last_check = _verify_candidate(problem, cand.value, side)
            if last_check.passed:
                verified = cand
                break
            reason = (
                "numeric_disagrees"
                if last_check.verdict in ("stalls", "wrong_sign", "not_monotone")
                else "convergence_not_established"
            )
        if verified is not None:
            results.append(_side_result(side, verified, last_check, None))
            chosen[side] = verified.value
            if var.is_real and _not_real_here(problem, side):
                base["notes"].append(
                    f"{var.name} is declared real but the expression takes non-real values "
                    f"{_SIDE_WORDS[side]}: the limit is that of its complex (principal branch) values"
                )
        else:
            results.append(_side_result(side, None, last_check, reason))
    return _assemble(problem, results, chosen, sides, claim, claim_ok, base, "sequence")


def _assemble(
    problem: _Problem,
    results: list[SideResult],
    chosen: dict[Side, sp.Expr],
    sides: list[Side],
    claim: sp.Expr | None,
    claim_ok: bool,
    base: dict[str, Any],
    method: Literal["sequence", "partial_sums"],
) -> LimitResult:
    checked = sum(r.check.samples for r in results if r.check)
    verification = LimitVerification(
        points_checked=checked, symbolic_zero=False, passed=False, note=""
    )
    fields: dict[str, Any] = {
        **base,
        "sides": results,
        "method": method,
        "verification": verification,
    }
    if len(chosen) < len(sides):
        missing = [r for r in results if r.status is not Status.OK]
        reasons = {r.reason for r in missing}
        any_verified = bool(chosen)
        reason: Reason = (
            "no_candidate"
            if reasons == {"no_candidate"}
            else "one_side_unverified"
            if any_verified and len(sides) > 1
            else "numeric_disagrees"
            if "numeric_disagrees" in reasons
            else "convergence_not_established"
        )
        words = {
            "no_candidate": "No single value was found (the values may oscillate, or approach different values); nothing is claimed.",
            "one_side_unverified": "One side was verified and the other was not, so the two-sided limit is not verified.",
            "numeric_disagrees": "A candidate was proposed but the numerical check did not confirm it (the error does not shrink at a consistent rate), so it is not shown.",
            "convergence_not_established": "The numerical check could not establish a limit (the values approach it too slowly or irregularly), so nothing is shown.",
        }
        fields["claim_verdict"] = None if claim is None else "not_confirmed"
        return LimitResult(
            status=Status.NOT_VERIFIED, reason=reason, message=words[reason], **fields
        )
    values = [chosen[s] for s in sides]
    first = values[0]
    if len(values) == 2 and not _same_value(problem, values[0], values[1]):
        # both one-sided limits verified, and they differ: the two-sided limit does not exist
        fields["claim_verdict"] = None if claim is None else "differs"
        verification.passed = True
        verification.points_agreed = checked
        verification.note = "both one-sided limits were verified and they differ"
        return LimitResult(
            status=Status.UNSUPPORTED,
            existence="does_not_exist",
            reason="one_sided_limits_differ",
            message="The two-sided limit does not exist: the limit from the right and the limit from the "
            "left were each verified numerically and they differ.",
            **fields,
        )
    verification.points_agreed = checked
    verification.passed = True
    verification.note = (
        "the original expression, evaluated at points approaching the target at two precisions"
    )
    verdict: ClaimVerdict | None = None
    if claim is not None:
        verdict = "confirmed" if claim_ok else ("differs")
    return LimitResult(
        status=Status.OK,
        limit_latex=to_latex(first),
        limit_text=str(first),
        kind=_kind_of(first),
        existence="exists",
        source=results[0].source,
        claim_verdict=verdict,
        message="Checked numerically against the original expression (evidence, not a proof).",
        **fields,
    )


def _riemann(
    expr: sp.Expr,
    var: sp.Symbol,
    params: list[sp.Symbol],
    sign: int,
    problem: _Problem,
    claim: sp.Expr | None,
    base: dict[str, Any],
    deadline: float,
    budget: _Budget,
) -> LimitResult:
    if sign <= 0 or not var.is_integer:
        return _fail(
            Status.UNSUPPORTED,
            "A sum is supported only as a limit with its size N -> infinity (N an integer).",
            "sum_form_not_supported",
            **base,
        )
    joined = _joined(expr)
    if joined != expr:
        base["notes"].append(
            f"the terms the two sums share cancel exactly, which leaves ${to_latex(joined)}$"
        )
    shape = _sum_shape(joined, var)
    if shape is None:
        return _fail(
            Status.UNSUPPORTED,
            "Only a Riemann sum is supported: one sum over k from a constant to N (or a multiple of N) times a "
            "factor in N, e.g. (1/N) sum f(k/N), or the difference of two such sums with the same terms and the same "
            "first index. Other sums are not covered.",
            "sum_form_not_supported",
            **base,
        )
    sets = problem.parameter_sets()
    # a positive integer in a bound (k N terms) takes small values: the sum is added up term by term
    sizes = [
        p
        for p in params
        if p in (shape.lower.free_symbols | shape.upper.free_symbols)
        and p.is_integer
        and p.is_positive
    ]
    sets = [
        {**values, **{p: sp.Integer(BOUND_VALUES[i % len(BOUND_VALUES)]) for p in sizes}}
        for i, values in enumerate(sets)
    ]
    if sizes:
        base["notes"].append(
            f"checked for {', '.join(p.name for p in sizes)} = "
            f"{', '.join(map(str, BOUND_VALUES[: len(sets)]))}, not for every value"
        )
    cand: sp.Expr | None = None
    source: Literal["riemann_integral", "claimed"] = "riemann_integral"
    check: LimitCheck | None = None
    if claim is not None and _kind_of(claim) == "finite":
        check = check_partial_sums(shape, var, params, claim, budget, sets)
        if check.passed:
            cand, source = claim, "claimed"
    proposed = None
    if cand is None:
        proposed = _riemann_candidate(shape, var, params, deadline)
        if proposed is not None and _valid(proposed, var, params):
            check = check_partial_sums(shape, var, params, proposed, budget, sets)
            if check.passed:
                cand = proposed
    verification = LimitVerification(
        points_checked=check.samples if check else 0, symbolic_zero=False
    )
    fields: dict[str, Any] = {**base, "method": "partial_sums", "verification": verification}
    if cand is None:
        reason: Reason = (
            "no_candidate"
            if proposed is None
            else (
                "numeric_disagrees"
                if check and check.verdict == "stalls"
                else "convergence_not_established"
            )
        )
        message = (
            "No limit of the summand's shape (and so no integral) was found; nothing is claimed."
            + (" Declare the parameters real or positive if they have a sign." if params else "")
            if proposed is None
            else "The integral of the limit shape was proposed but the partial sums did not confirm it "
            "within a measured uncertainty, so it is not shown."
        )
        fields["sides"] = [
            SideResult(side="infinity", status=Status.NOT_VERIFIED, reason=reason, check=check)
        ]
        fields["claim_verdict"] = None if claim is None else "not_confirmed"
        return LimitResult(status=Status.NOT_VERIFIED, reason=reason, message=message, **fields)
    if check is None:
        raise ValueError("a candidate that passed has a check")
    verification.points_agreed = check.samples
    verification.passed = True
    verification.note = "partial sums at explicit sizes, extrapolated, at two precisions"
    fields["sides"] = [
        SideResult(
            side="infinity",
            status=Status.OK,
            kind="finite",
            limit_latex=to_latex(cand),
            source=source,
            check=check,
        )
    ]
    verdict: ClaimVerdict | None = None
    if claim is not None:
        verdict = "confirmed" if source == "claimed" else "differs"
    return LimitResult(
        status=Status.OK,
        limit_latex=to_latex(cand),
        limit_text=str(cand),
        kind="finite",
        existence="exists",
        source=source,
        claim_verdict=verdict,
        message="Checked numerically: the partial sums at explicit sizes were extrapolated and agree with the "
        "value (evidence, not a proof).",
        **fields,
    )
