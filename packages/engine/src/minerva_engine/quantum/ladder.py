"""Ladder operators of the harmonic oscillator: a|n>, <m|f(a, a^dagger)|n>, and x, p in terms of a, a^dagger.

Candidate: the action of each word on a number state, a|n> = sqrt(n)|n-1> and a^dagger|n> = sqrt(n+1)|n+1>,
with a symbolic or integer n. Independent checks (numerical, at stated parameters):
    * truncated Fock matrices, at integer n;
    * the position-space Hermite functions psi_n(X): the operators acting as differential operators
      (a = (m w X + hbar d/dX) / sqrt(2 m hbar w)) and the matrix element as a quadrature of psi_m (f psi_n).
"""

from __future__ import annotations

import re

import numpy as np
import sympy as sp

from ..field_report import FieldToolCheck
from ..models import Status
from ..report_numbers import small_error
from .common import HBAR, I, Poly, degree, padd, pmul, pscale, refuse

N = sp.Symbol("n", integer=True, nonnegative=True)
SAMPLE_N = (0, 1, 2, 3, 5)


def x_p_in_ladder(mass: sp.Expr, omega: sp.Expr) -> tuple[Poly, Poly]:
    """x = sqrt(hbar/(2 m w)) (a + a^dagger), p = i sqrt(m hbar w / 2) (a^dagger - a)."""
    a: Poly = {("a:1",): sp.S.One}
    ad: Poly = {("ad:1",): sp.S.One}
    x = pscale(padd(a, ad), sp.sqrt(HBAR / (2 * mass * omega)))
    p = pscale(padd(ad, pscale(a, sp.S.NegativeOne)), I * sp.sqrt(mass * HBAR * omega / 2))
    return x, p


def apply_ladder(poly: Poly, n: sp.Expr) -> dict[int, sp.Expr]:
    """f|n> as {k: coefficient of |n + k>}."""
    result: dict[int, sp.Expr] = {}
    for word, coef in poly.items():
        state: dict[int, sp.Expr] = {0: sp.S.One}
        for gen in reversed(word):
            new: dict[int, sp.Expr] = {}
            for k, c in state.items():
                level = n + k
                if gen.startswith("a:"):
                    factor, target = sp.sqrt(level), k - 1
                else:
                    factor, target = sp.sqrt(level + 1), k + 1
                new[target] = new.get(target, sp.S.Zero) + c * factor
            state = new
        for k, c in state.items():
            result[k] = result.get(k, sp.S.Zero) + coef * c
    out: dict[int, sp.Expr] = {}
    for k, c in result.items():
        value = (
            sp.simplify(sp.powsimp(sp.expand(c), force=True))
            if n.free_symbols
            else sp.nsimplify(sp.simplify(c))
        )
        if value != 0:
            out[k] = value
    return out


# ---------------------------------------------------------------------------------------------- checks


def _fock_action(poly: Poly, n: int, size: int, values: dict[sp.Symbol, float]) -> np.ndarray:
    ladder = np.diag(np.sqrt(np.arange(1, size)), 1).astype(complex)
    gens = {"a:1": ladder, "ad:1": ladder.conj().T}
    total = np.zeros((size, size), dtype=complex)
    for word, coef in poly.items():
        m = np.eye(size, dtype=complex)
        for g in word:
            m = m @ gens[g]
        total += complex(sp.N(coef.subs(values))) * m
    vec = np.zeros(size, dtype=complex)
    vec[n] = 1.0
    return total @ vec


def _values(poly: Poly, extra: tuple[sp.Expr, ...] = ()) -> dict[sp.Symbol, float]:
    symbols: set[sp.Symbol] = set()
    for c in poly.values():
        symbols |= {s for s in c.free_symbols if isinstance(s, sp.Symbol)}
    for e in extra:
        symbols |= {s for s in e.free_symbols if isinstance(s, sp.Symbol)}
    pool = {"hbar": sp.Rational(7, 5), "m": sp.Rational(3, 2), "mass": sp.Rational(3, 2)}
    fallback = [sp.Rational(2, 3), sp.Rational(9, 4), sp.Rational(5, 7)]
    out: dict[sp.Symbol, float] = {}
    for i, s in enumerate(sorted(symbols, key=str)):
        out[s] = pool.get(s.name, fallback[i % 3])
    out.setdefault(HBAR, sp.Rational(7, 5))
    return out


def verify_fock(
    poly: Poly, n_value: sp.Expr, ket: dict[int, sp.Expr], values: dict[sp.Symbol, float]
) -> FieldToolCheck:
    d = degree(poly)
    size = max(SAMPLE_N) + 2 * d + 8
    ns = [int(n_value)] if n_value.is_Integer else list(SAMPLE_N)
    worst = 0.0
    for n in ns:
        got = _fock_action(poly, n, size, values)
        want = np.zeros(size, dtype=complex)
        for k, c in ket.items():
            if 0 <= n + k < size:
                want[n + k] = complex(
                    sp.N(c.subs({**values, N: n} if not n_value.is_Integer else values))
                )
        worst = max(worst, float(np.max(np.abs(got - want))))
    return FieldToolCheck(
        name=f"truncated Fock matrices agree with the number-state action at n = {', '.join(map(str, ns))} (numerical, largest error {small_error(worst)})",
        passed=worst < 1e-9,
    )


def _psi(n: int, mass: sp.Expr, omega: sp.Expr, hbar: sp.Expr, X: sp.Symbol) -> sp.Expr:
    xi = X * sp.sqrt(mass * omega / hbar)
    return (
        (mass * omega / (sp.pi * hbar)) ** sp.Rational(1, 4)
        / sp.sqrt(2**n * sp.factorial(n))
        * sp.hermite(n, xi)
        * sp.exp(-(xi**2) / 2)
    )


def _position_apply(
    poly: Poly, g: sp.Expr, X: sp.Symbol, mass: sp.Expr, omega: sp.Expr, hbar: sp.Expr
) -> sp.Expr:
    c1 = sp.sqrt(mass * omega / (2 * hbar))
    c2 = sp.sqrt(hbar / (2 * mass * omega))
    total: sp.Expr = sp.S.Zero
    for word, coef in poly.items():
        h = g
        for gen in reversed(word):
            if gen.startswith("a:"):
                h = c1 * X * h + c2 * sp.diff(h, X)
            else:
                h = c1 * X * h - c2 * sp.diff(h, X)
        total += coef * h
    return total


def verify_hermite(
    poly: Poly,
    n_value: sp.Expr,
    m_value: sp.Expr | None,
    ket: dict[int, sp.Expr],
    mass: sp.Expr,
    omega: sp.Expr,
    values: dict[sp.Symbol, float],
) -> FieldToolCheck:
    """Quadrature of psi_m (f psi_n) over the real line against the matrix element read from ``ket``."""
    X = sp.Symbol("X", real=True)
    hbar = sp.sympify(values.get(HBAR, 1))
    mass_v, omega_v = sp.sympify(mass).subs(values), sp.sympify(omega).subs(values)
    p_num = {w: c.subs(values) for w, c in poly.items()}
    ns = [int(n_value)] if n_value.is_Integer else [0, 1, 3]
    d = degree(poly)
    nodes, weights = np.polynomial.hermite.hermgauss(90)
    scale = float(sp.N(sp.sqrt(hbar / (mass_v * omega_v))))  # X = scale * xi
    worst = 0.0
    pairs = 0
    for n in ns:
        g = _position_apply(p_num, _psi(n, mass_v, omega_v, hbar, X), X, mass_v, omega_v, hbar)
        if m_value is not None and m_value.is_Integer:
            ms: list[int] | range = [int(m_value)]
        elif m_value is not None and N in m_value.free_symbols:
            at_n = int(m_value.subs(N, n))  # a label n + k of the ket's own symbol
            ms = [at_n] if at_n >= 0 else []
        else:
            ms = range(0, n + d + 2)
        for m in ms:
            # The integrand is a polynomial times exp(-xi^2); Gauss-Hermite quadrature of the polynomial part is exact.
            expr = _psi(m, mass_v, omega_v, hbar, X) * g * sp.exp(X**2 * mass_v * omega_v / hbar)
            fn = sp.lambdify(X, expr, "numpy")
            value = complex(np.sum(weights * fn(nodes * scale)) * scale)
            k = m - n
            want = ket.get(k, sp.S.Zero)
            want_v = complex(sp.N(sp.sympify(want).subs({**values, N: n}), 20))
            worst = max(worst, abs(value - want_v))
            pairs += 1
    return FieldToolCheck(
        name=(
            "Gauss-Hermite quadrature (exact for a polynomial times exp(-xi^2)) of psi_m (f psi_n) with the Hermite functions, a and a^dagger acting as "
            f"differential operators in position space, agrees on {pairs} pairs (m, n) at the numerical "
            f"parameters hbar={sp.N(hbar, 4)}, mass={sp.N(mass_v, 4)}, omega={sp.N(omega_v, 4)} (largest error {small_error(worst)})"
        ),
        passed=worst < 1e-8,
    )


def verify_x_p(
    mass: sp.Expr, omega: sp.Expr, values: dict[sp.Symbol, float]
) -> list[FieldToolCheck]:
    """x and p through a, a^dagger act on psi_n as X and -i hbar d/dX (exact, symbolic Hermite functions)."""
    X = sp.Symbol("X", real=True)
    hbar = sp.sympify(values.get(HBAR, 1))
    mass_v, omega_v = sp.sympify(mass).subs(values), sp.sympify(omega).subs(values)
    xp, pp = x_p_in_ladder(sp.sympify(mass).subs(values), sp.sympify(omega).subs(values))
    xp = {w: c.subs(HBAR, hbar) for w, c in xp.items()}
    pp = {w: c.subs(HBAR, hbar) for w, c in pp.items()}
    ok_x = ok_p = True
    for n in range(4):
        psi = _psi(n, mass_v, omega_v, hbar, X)
        ok_x = (
            ok_x and sp.simplify(_position_apply(xp, psi, X, mass_v, omega_v, hbar) - X * psi) == 0
        )
        ok_p = (
            ok_p
            and sp.simplify(
                _position_apply(pp, psi, X, mass_v, omega_v, hbar) + I * hbar * sp.diff(psi, X)
            )
            == 0
        )
    return [
        FieldToolCheck(
            name="x built from a and a^dagger acts on psi_0..psi_3 as multiplication by X (exact)",
            passed=bool(ok_x),
        ),
        FieldToolCheck(
            name="p built from a and a^dagger acts on psi_0..psi_3 as -i hbar d/dX (exact)",
            passed=bool(ok_p),
        ),
    ]


_OFFSET = re.compile(r"^n\s*(?:([+-])\s*(\d{1,2}))?$")
MAX_OFFSET = 20


def read_label_offset(text: str) -> int | None:
    """k for a bra label written n, n+k or n-k (k at most 20); None for any other text."""
    found = _OFFSET.match(text.strip())
    if found is None:
        return None
    if found.group(1) is None:
        return 0
    k = int(found.group(2))
    if k > MAX_OFFSET:
        raise refuse(
            "state_label", f"the offset of n is at most {MAX_OFFSET}", Status.PARSE_ERROR, field="m"
        )
    return -k if found.group(1) == "-" else k


def read_bra_label(text: str) -> sp.Expr:
    """The bra label: the symbol m (any other bare name), or an integer 0..60; anything else is refused."""
    if text.isidentifier():
        return sp.Symbol("m", integer=True, nonnegative=True)
    try:
        value = sp.Integer(int(text))
    except ValueError:
        raise refuse(
            "state_label",
            "the bra label is an integer, the symbol m, or n, n + k, n - k with k an integer",
            Status.PARSE_ERROR,
            field="m",
        ) from None
    if value < 0 or value > 60:
        raise refuse(
            "state_label", "the number state label runs from 0 to 60", Status.PARSE_ERROR, field="m"
        )
    return value


def require_ints(n: str) -> sp.Expr:
    text = n.strip()
    if text == "n" or text.isidentifier():
        return N
    try:
        value = sp.Integer(int(text))
    except ValueError:
        raise refuse(
            "state_label", "the state label is an integer or the symbol n", Status.PARSE_ERROR
        ) from None
    if value < 0 or value > 60:
        raise refuse("state_label", "the number state label runs from 0 to 60", Status.PARSE_ERROR)
    return value


__all__ = ["apply_ladder", "pmul", "x_p_in_ladder"]
