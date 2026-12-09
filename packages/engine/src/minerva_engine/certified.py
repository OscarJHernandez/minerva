"""Certified point enclosures (Arb balls via python-flint): a new evidence class, `certified_enclosure`.

What it says, and no more: at THIS exact point the value of the quantity lies in the ball `mid +/- rad`, a rigorous
interval enclosure computed with ball arithmetic. When the ball excludes zero, "the two sides differ at this point"
(or "has this sign") is certified at that point. The scope is always `point` (phase 1: no box, no domain, no integral).

* It NEVER proves anything about a domain, and it never maps to `proved` or a symbolic zero. A ball that contains 0
  certifies nothing (`inconclusive`): not that the quantity is zero, not that it is not.
* The input is lowered from the SymPy tree, not from an evaluated number: every leaf is an exact rational (decimals
  are read as the decimal the user typed, never through a float), so the ball encloses the value of the expression
  as written. A whitelist of operations is lowered; anything else is refused (`unsupported_function`).
* A function with a branch cut is certified only where the ball provably stays off the cut (`log`, `sqrt` and a
  non-integer power of a base whose ball may touch the non-positive real axis are refused, `branch_cut`).
* Precision doubles from `prec_start` to `prec_max` bits. `flint.ctx.prec` is process-global, so it is set and always
  restored. A cap, the clock or a missing backend is a typed outcome, never a positive one: the backend missing is
  `unsupported` with reason `certified_backend_missing`, never a fallback to mpmath under a certified label.

The module only ADDS evidence; no verdict anywhere depends on it. Where Arb and mpmath disagree about a point
(`backend_disagreement`) the existing, safe verdict stands and the disagreement is recorded.
"""

from __future__ import annotations

import contextlib
import importlib
import time
from collections.abc import Iterator, Mapping
from decimal import ROUND_CEILING, Context, Decimal
from fractions import Fraction
from typing import Any, Literal

import sympy as sp
from pydantic import BaseModel

CertStatus = Literal["certified", "inconclusive", "unsupported", "not_verified", "resource_limit"]
CertReason = Literal[
    "certified_backend_missing",
    "unsupported_function",
    "free_symbol",
    "branch_cut",
    "not_finite",
    "precision_cap",
    "ball_contains_zero",
    "exact_zero_ball",
    "timeout",
    "too_large",
    "bad_point",
]

# The one phrase the model may use for this evidence (wired into the prompt and the claim checker).
WORDING: Literal["certified at these points"] = "certified at these points"

PREC_START = 64
PREC_MAX = 4096
REL_BITS = 40  # `enclose` stops when the radius is below |mid| * 2**-REL_BITS
MAX_NODES = 2000
MAX_DISPLAY_EXPONENT = (
    20000  # bits of binary exponent or mantissa a ball may have and still be printed
)
MAX_INT_EXPONENT = 10**6
DISPLAY_DIGITS = 20


class CertifiedEnclosure(BaseModel):
    """What a certified point enclosure established. `scope` is always `point`; see the module docstring."""

    evidence_class: Literal["certified_enclosure"] = "certified_enclosure"
    scope: Literal["point"] = "point"
    wording: Literal["certified at these points"] = WORDING
    status: CertStatus
    reason: CertReason | None = None
    quantity: Literal["expression", "lhs - rhs"] = "expression"
    point: dict[str, str] = {}  # the exact input point, symbol -> exact value
    excludes_zero: bool = False
    sign: Literal["positive", "negative"] | None = (
        None  # only for a real value whose ball excludes 0
    )
    midpoint: str | None = None  # real part (or the value, if real), decimal
    midpoint_imag: str | None = None
    radius: str | None = (
        None  # rigorous bound on the distance of every point of the ball from the midpoint
    )
    precision_bits: int | None = None
    precision_capped: bool = False
    # Arb and mpmath disagreed about this point (ball excludes 0 but mpmath says equal, or Arb gives the exact zero
    # but mpmath says different). The existing verdict is kept.
    backend_disagreement: bool = False


class _TimeUp(Exception):
    """The deadline passed between two precisions (checked there, never by a timer: `clock.stop_at` would cancel
    an enclosing caller's alarm)."""


class _Refused(Exception):
    def __init__(self, reason: CertReason) -> None:
        super().__init__(reason)
        self.reason = reason


# ---------------------------------------------------------------------------------------------------------
# Backend and precision


def _backend() -> Any | None:
    """The python-flint module, or None if it cannot be imported (looked up at each call, so it can be absent)."""
    try:
        return importlib.import_module("flint")
    except ImportError:
        return None


def backend_available() -> bool:
    return _backend() is not None


@contextlib.contextmanager
def _precision(flint: Any, bits: int) -> Iterator[None]:
    """`flint.ctx.prec` is process-global: set it, and always put it back (an exception included)."""
    previous = flint.ctx.prec
    flint.ctx.prec = bits
    try:
        yield
    finally:
        flint.ctx.prec = previous


# ---------------------------------------------------------------------------------------------------------
# Exact input


def exact_rational(value: object) -> sp.Expr:
    """A user's number as an exact value: text and decimals as the rational they spell (`0.1` is 1/10, never the
    nearest binary float), a float through its shortest decimal representation, SymPy numbers as they are."""
    if isinstance(value, bool):
        raise _Refused("bad_point")
    if isinstance(value, int):
        return sp.Integer(value)
    if isinstance(value, Fraction):
        return sp.Rational(value.numerator, value.denominator)
    if isinstance(value, float):
        return sp.Rational(repr(value))
    if isinstance(value, str):
        try:
            return sp.Rational(value.strip())
        except (TypeError, ValueError) as exc:
            raise _Refused("bad_point") from exc
    if isinstance(value, sp.Float):
        return sp.Rational(
            sp.sstr(value)
        )  # the decimal it prints: what was typed, not its binary expansion
    if isinstance(value, sp.Expr):
        return value
    raise _Refused("bad_point")


def _point_map(point: Mapping[Any, object]) -> dict[str, sp.Expr]:
    return {
        (k.name if isinstance(k, sp.Symbol) else str(k)): exact_rational(v)
        for k, v in point.items()
    }


# ---------------------------------------------------------------------------------------------------------
# Lowering SymPy -> Arb


class _Lowering:
    def __init__(self, flint: Any, point: Mapping[str, sp.Expr]) -> None:
        self.f = flint
        self.point = point
        self.nodes = 0
        self.cache: dict[sp.Expr, Any] = {}

    # -- helpers
    def _acb(self, value: Any) -> Any:
        return self.f.acb(value)

    def _finite(self, z: Any) -> Any:
        if not z.is_finite():
            raise _Refused("not_finite")
        return z

    def _may_touch_cut(self, z: Any) -> bool:
        """The ball may contain a point of (-oo, 0]: the real axis and a real part that is not certainly positive."""
        return bool(z.imag.contains(0) and not (z.real > 0))

    def _exact_zero(self, z: Any) -> bool:
        return bool(z.real.is_zero() and z.imag.is_zero())

    # -- the walk
    def lower(self, node: sp.Expr) -> Any:
        cached = self.cache.get(node)
        if cached is not None:
            return cached
        self.nodes += 1
        if self.nodes > MAX_NODES:
            raise _Refused("too_large")
        out = self._lower(node)
        self.cache[node] = out
        return out

    def _lower(self, node: sp.Expr) -> Any:
        f = self.f
        if isinstance(node, sp.Integer):
            return self._acb(f.arb(int(node)))
        if isinstance(node, sp.Rational):
            return self._acb(f.arb(int(node.p)) / f.arb(int(node.q)))
        if isinstance(node, sp.Float):
            # A decimal in the user's input: the rational it spells (never its binary float).
            q = sp.Rational(sp.sstr(node))
            return self._acb(f.arb(int(q.p)) / f.arb(int(q.q)))
        if node is sp.pi:
            return self._acb(f.arb.pi())
        if node is sp.E:
            return self._acb(f.arb(1).exp())
        if node is sp.I:
            return f.acb(0, 1)
        if isinstance(node, sp.Symbol):
            if node.name not in self.point:
                raise _Refused("free_symbol")
            return self.lower(self.point[node.name])
        if isinstance(node, sp.Add):
            total = self._acb(0)
            for arg in node.args:
                total = total + self.lower(arg)
            return self._finite(total)
        if isinstance(node, sp.Mul):
            product = self._acb(1)
            for arg in node.args:
                product = product * self.lower(arg)
            return self._finite(product)
        if isinstance(node, sp.Pow):
            return self._power(node)
        if isinstance(node, sp.exp):
            return self._finite(self.lower(node.args[0]).exp())
        if isinstance(node, sp.log):
            z = self.lower(node.args[0])
            if self._may_touch_cut(z):  # a ball on or beside the cut, or around 0: not certified
                raise _Refused("branch_cut")
            return self._finite(z.log())
        if isinstance(node, sp.atan):
            z = self.lower(node.args[0])
            if z.real.contains(0) and not (
                z.imag.abs_upper() < 1
            ):  # the cuts on the imaginary axis
                raise _Refused("branch_cut")
            return self._finite(z.atan())
        simple = {
            sp.sin: "sin",
            sp.cos: "cos",
            sp.tan: "tan",
            sp.sinh: "sinh",
            sp.cosh: "cosh",
            sp.tanh: "tanh",
            sp.gamma: "gamma",
            sp.erf: "erf",
        }
        for cls, method in simple.items():
            if isinstance(node, cls):
                return self._finite(getattr(self.lower(node.args[0]), method)())
        raise _Refused("unsupported_function")

    def _power(self, node: sp.Pow) -> Any:
        base_expr, exp_expr = node.args
        base = self.lower(base_expr)
        if exp_expr.is_Integer:
            n = int(exp_expr)
            if abs(n) > MAX_INT_EXPONENT:
                raise _Refused("too_large")
            return self._finite(
                base**n
            )  # a negative power of a ball around 0 is not finite: refused
        exponent = self.lower(exp_expr)
        if self._exact_zero(base) and exponent.real > 0:
            return self._acb(0)
        if self._may_touch_cut(base):
            raise _Refused("branch_cut")
        return self._finite(
            base**exponent
        )  # exp(exponent * log(base)), principal branch, off the cut


# ---------------------------------------------------------------------------------------------------------
# Display (rigorous: the shown ball contains the computed one)


def _decimal(value: Fraction, digits: int, rounding: str | None = None) -> Decimal:
    ctx = Context(prec=digits, rounding=rounding) if rounding else Context(prec=digits)
    return ctx.divide(Decimal(value.numerator), Decimal(value.denominator))


def _fraction_of(flint: Any, x: Any) -> Fraction:
    """The exact midpoint of a ball as a fraction (a dyadic rational)."""
    man, exp = x.mid().man_exp()
    m, e = int(man), int(exp)
    if abs(e) > MAX_DISPLAY_EXPONENT or abs(m).bit_length() > MAX_DISPLAY_EXPONENT:
        raise _Refused(
            "too_large"
        )  # a ball too extreme to print: nothing is claimed that cannot be shown
    return Fraction(m) * (Fraction(2) ** e)


def _display(flint: Any, part: Any, prec: int) -> tuple[str, Fraction]:
    """(decimal midpoint, rigorous radius) of a real ball: the printed ball contains the computed one."""
    mid = _fraction_of(flint, part)
    digits = max(
        DISPLAY_DIGITS, min(60, int(prec * 0.30103) - 3)
    )  # about what the ball can support
    mid_dec = _decimal(mid, digits)
    mid_exact = Fraction(mid_dec)
    with _precision(flint, max(prec, 128) + 64):
        shown = flint.arb(int(mid_exact.numerator)) / flint.arb(int(mid_exact.denominator))
        err = (part - shown).abs_upper()
        # `abs_upper` is an exact upper bound of |part - shown| over both balls (`shown` is a ball itself)
        err_up = _fraction_of(flint, err)
    return format(mid_dec, "f") if mid_dec != 0 else "0", err_up


def _ceil_decimal(value: Fraction) -> str:
    if value == 0:
        return "0"
    number = _decimal(value, 3, ROUND_CEILING)
    return format(number, "e") if abs(number) < Decimal("1e-4") else format(number, "f")


def _ball_fields(flint: Any, z: Any, prec: int) -> dict[str, Any]:
    re_mid, re_rad = _display(flint, z.real, prec)
    fields: dict[str, Any] = {"midpoint": re_mid}
    radius = re_rad
    if not z.imag.is_zero():
        im_mid, im_rad = _display(flint, z.imag, prec)
        fields["midpoint_imag"] = im_mid
        radius = max(re_rad, im_rad)
    fields["radius"] = _ceil_decimal(radius)
    return fields


# ---------------------------------------------------------------------------------------------------------
# The driver


def _value_at(
    flint: Any, parts: tuple[sp.Expr, sp.Expr | None], point: Mapping[str, sp.Expr], bits: int
) -> Any:
    with _precision(flint, bits):
        lowering = _Lowering(flint, point)
        left = lowering.lower(parts[0])
        if parts[1] is None:
            return left
        return lowering._finite(left - lowering.lower(parts[1]))


def _relative_ok(flint: Any, z: Any) -> bool:
    """The ball is tight: both parts have radius below |mid| * 2**-REL_BITS (a part that is exactly 0 is tight)."""
    for part in (z.real, z.imag):
        if part.is_zero():
            continue
        if part.contains(0):
            return False
        if not (part.rad() < part.abs_lower() * flint.arb(2) ** (-REL_BITS)):
            return False
    return True


def _run(
    parts: tuple[sp.Expr, sp.Expr | None],
    point: Mapping[Any, object],
    *,
    goal: Literal["zero", "relative"],
    prec_start: int,
    prec_max: int,
    deadline: float | None,
) -> CertifiedEnclosure:
    quantity: Literal["expression", "lhs - rhs"] = "expression" if parts[1] is None else "lhs - rhs"
    flint = _backend()
    if flint is None:
        return CertifiedEnclosure(
            status="unsupported", reason="certified_backend_missing", quantity=quantity
        )
    try:
        pt = _point_map(point)
    except _Refused as exc:
        return CertifiedEnclosure(status="unsupported", reason=exc.reason, quantity=quantity)
    shown = {k: sp.sstr(v) for k, v in pt.items()}
    base: dict[str, Any] = {"quantity": quantity, "point": shown}
    bits = max(16, prec_start)
    last: Any = None
    last_bits = bits
    try:
        while True:
            try:
                if deadline is not None and time.monotonic() > deadline:
                    raise _TimeUp
                z = _value_at(flint, parts, pt, bits)
            except _Refused as exc:
                # A ball on a cut or around a pole certifies nothing (inconclusive); the rest is outside the whitelist.
                status: CertStatus = (
                    "inconclusive" if exc.reason in ("not_finite", "branch_cut") else "unsupported"
                )
                return CertifiedEnclosure(status=status, reason=exc.reason, **base)
            last, last_bits = z, bits
            excluded = bool(not z.real.contains(0) or not z.imag.contains(0))
            done = excluded if goal == "zero" else _relative_ok(flint, z)
            if done or bits >= prec_max:
                break
            bits = min(bits * 2, prec_max)
    except _TimeUp:
        return CertifiedEnclosure(status="resource_limit", reason="timeout", **base)
    except RecursionError:
        return CertifiedEnclosure(status="unsupported", reason="too_large", **base)
    except (ArithmeticError, MemoryError, ValueError):
        return CertifiedEnclosure(status="resource_limit", reason="too_large", **base)

    if last is None:  # unreachable: the loop runs at least once
        return CertifiedEnclosure(status="resource_limit", reason="too_large", **base)
    try:
        fields = _ball_fields(flint, last, last_bits)
    except _Refused as exc:
        return CertifiedEnclosure(status="unsupported", reason=exc.reason, **base)
    excluded = bool(not last.real.contains(0) or not last.imag.contains(0))
    sign: Literal["positive", "negative"] | None = None
    if excluded and last.imag.is_zero():
        sign = "positive" if last.real > 0 else "negative"
    capped = last_bits >= prec_max
    if goal == "zero":
        if excluded:
            return CertifiedEnclosure(
                status="certified",
                excludes_zero=True,
                sign=sign,
                precision_bits=last_bits,
                precision_capped=False,
                **fields,
                **base,
            )
        reason: CertReason = (
            "exact_zero_ball"
            if last.real.is_zero() and last.imag.is_zero()
            else "ball_contains_zero"
        )
        return CertifiedEnclosure(
            status="inconclusive",
            reason=reason,
            precision_bits=last_bits,
            precision_capped=capped,
            **fields,
            **base,
        )
    if _relative_ok(flint, last):
        return CertifiedEnclosure(
            status="certified",
            excludes_zero=excluded,
            sign=sign,
            precision_bits=last_bits,
            **fields,
            **base,
        )
    return CertifiedEnclosure(
        status="not_verified",
        reason="precision_cap",
        excludes_zero=excluded,
        sign=sign,
        precision_bits=last_bits,
        precision_capped=True,
        **fields,
        **base,
    )


def enclose(
    expr: sp.Expr,
    point: Mapping[Any, object],
    prec_start: int = PREC_START,
    prec_max: int = PREC_MAX,
    *,
    deadline: float | None = None,
) -> CertifiedEnclosure:
    """The value of `expr` at the exact `point`, enclosed: precision doubles until the radius is below
    `|mid| * 2**-40` (`certified`, an enclosure of that quality) or `prec_max` (`not_verified`, `precision_cap`; the
    ball is still returned and still rigorous). An expression outside the whitelist is `unsupported`."""
    return _run(
        (sp.sympify(expr), None),
        point,
        goal="relative",
        prec_start=prec_start,
        prec_max=prec_max,
        deadline=deadline,
    )


def certify_nonzero(
    expr: sp.Expr,
    point: Mapping[Any, object],
    prec_start: int = PREC_START,
    prec_max: int = PREC_MAX,
    *,
    deadline: float | None = None,
) -> CertifiedEnclosure:
    """`certified` ONLY when the ball excludes 0 (the value is not zero at this point). A ball containing 0 is
    `inconclusive` at `prec_max`: it certifies neither a zero nor a nonzero."""
    return _run(
        (sp.sympify(expr), None),
        point,
        goal="zero",
        prec_start=prec_start,
        prec_max=prec_max,
        deadline=deadline,
    )


def certify_sign(
    expr: sp.Expr,
    point: Mapping[Any, object],
    prec_start: int = PREC_START,
    prec_max: int = PREC_MAX,
    *,
    deadline: float | None = None,
) -> CertifiedEnclosure:
    """`certified` with `sign` set when the value is a real ball excluding 0; a ball that excludes 0 only through
    its imaginary part is nonzero but has no sign (`sign=None`)."""
    return certify_nonzero(expr, point, prec_start, prec_max, deadline=deadline)


def certify_differs(
    lhs: sp.Expr,
    rhs: sp.Expr,
    point: Mapping[Any, object],
    prec_start: int = PREC_START,
    prec_max: int = PREC_MAX,
    *,
    deadline: float | None = None,
) -> CertifiedEnclosure:
    """`certified` ONLY when the ball of `lhs - rhs` excludes 0: the two sides differ at this point."""
    return _run(
        (sp.sympify(lhs), sp.sympify(rhs)),
        point,
        goal="zero",
        prec_start=prec_start,
        prec_max=prec_max,
        deadline=deadline,
    )


def witness_enclosure(
    lhs: sp.Expr,
    rhs: sp.Expr,
    point: Mapping[Any, object],
    *,
    mpmath_says_differ: bool,
    seconds: float = 1.0,
) -> CertifiedEnclosure | None:
    """The certificate to attach to a confirmed (or rejected) witness, or None when there is nothing to attach.

    Only evidence is added: a `certified` enclosure of lhs - rhs, and `backend_disagreement` when the two backends
    contradict each other (mpmath says the sides differ but Arb's ball is exactly zero, or mpmath says equal but
    Arb's ball excludes 0). Never changes a verdict. A backend that is missing, an expression outside the whitelist
    and an undecided ball give None (nothing is claimed)."""
    try:
        result = certify_differs(lhs, rhs, point, deadline=time.monotonic() + seconds)
    except Exception:  # evidence is optional: any failure here leaves the existing result as it was
        return None
    if result.status == "certified":
        return result.model_copy(update={"backend_disagreement": not mpmath_says_differ})
    if result.reason == "exact_zero_ball" and mpmath_says_differ:
        return result.model_copy(update={"backend_disagreement": True})
    return None


def describe(c: CertifiedEnclosure) -> str:
    """The one wording the model is given for this evidence: scoped to the point, never a proof over a domain."""
    where = (
        ", ".join(f"{name} = {value}" for name, value in c.point.items()) or "the constants given"
    )
    value = c.midpoint if c.midpoint_imag is None else f"{c.midpoint} + {c.midpoint_imag} i"
    what = "lhs - rhs" if c.quantity == "lhs - rhs" else "the value"
    sign = f", {c.sign}" if c.sign else ""
    return (
        f"{WORDING} ({where}): {what} in [{value} +/- {c.radius}], so it is not zero there{sign}; an interval "
        "enclosure at this exact point only, not a proof for any domain"
    )


def report_ground_types(conn: Any) -> None:
    """Send SymPy's integer backend through `conn` (run in a sandbox child by a test: it must be `python`)."""
    from sympy.external.gmpy import GROUND_TYPES

    conn.send(GROUND_TYPES)
    conn.close()
