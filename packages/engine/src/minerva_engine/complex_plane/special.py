"""Special functions of the `complex_plane` operation: how a picture evaluates them on a whole grid, and where their
poles and zeros are.

Two evaluators that share no code. The slow one is mpmath (`MP`), used for every contour, residue and value, and
for a picture whose function has no fast form. The fast one (`NP`) fills a whole grid in double precision: SciPy for
gamma, erf, digamma, Airy and Lambert W, and Euler-Maclaurin summation written here for the Riemann and Hurwitz zeta
functions (with the functional equation for Re s < 1/2). A fast form that is not accurate on the grid it is given
(an imaginary part above `MAX_IM`, an `a` with a non-positive real part, a polygamma of order > 0) raises `NoFastPath`,
so the picture falls back to mpmath cell by cell, or refuses with `resource_limit`: a grid that is only partly
computed is never presented as complete.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import mpmath as mp
import numpy as np
import scipy.special as sc
import sympy as sp

MAX_IM = 400.0  # |Im s| above this: no fast zeta (the reflection formula overflows, Euler-Maclaurin needs N ~ |Im s|)
MIN_RE = -150.0  # Re s below this: Gamma(1 - s) overflows
EM_TERMS = 12


class NoFastPath(Exception):
    """The vectorised evaluator is not accurate on this grid: use mpmath, or refuse."""


# ------------------------------------------------------------------------------------------ the names

# SymPy class -> the undefined function that stands for it in the lambdified tree.
REPLACED: dict[type, str] = {
    sp.zeta: "_s_zeta",
    sp.dirichlet_eta: "_s_eta",
    sp.polylog: "_s_polylog",
    sp.polygamma: "_s_polygamma",
    sp.gamma: "_s_gamma",
    sp.erf: "_s_erf",
    sp.erfc: "_s_erfc",
    sp.airyai: "_s_airyai",
    sp.airybi: "_s_airybi",
    sp.LambertW: "_s_lambertw",
}
FUNCS = {name: sp.Function(name) for name in REPLACED.values()}


def specialise(expr: sp.Expr) -> sp.Expr:
    """The tree with each special function replaced by a named placeholder that both evaluators know."""
    return expr.replace(
        lambda n: type(n) in REPLACED,
        lambda n: FUNCS[REPLACED[type(n)]](*n.args),
    )


def has_special(expr: sp.Expr) -> bool:
    return any(type(n) in REPLACED for n in sp.preorder_traversal(expr))


# --------------------------------------------------------------------------------------------- mpmath


def _int_order(k: Any) -> int:
    k = mp.mpmathify(k)
    if mp.im(k) != 0 or mp.re(k) != int(mp.re(k)) or mp.re(k) < 0:
        raise ValueError("the order of polygamma must be a non-negative integer")
    return int(mp.re(k))


def _mp_zeta(s: Any, a: Any = None) -> Any:
    return mp.zeta(s) if a is None else mp.zeta(s, a)


def _mp_polylog(s: Any, z: Any) -> Any:
    try:
        return mp.polylog(s, z)
    except NotImplementedError as exc:
        raise ValueError("polylog is not evaluated here for this argument") from exc


MP: dict[str, Callable[..., Any]] = {
    "_s_zeta": _mp_zeta,
    "_s_eta": lambda s: mp.altzeta(s),
    "_s_polylog": _mp_polylog,
    "_s_polygamma": lambda k, z: mp.polygamma(_int_order(k), z),
    "_s_gamma": lambda z: mp.gamma(z),
    "_s_erf": lambda z: mp.erf(z),
    "_s_erfc": lambda z: mp.erfc(z),
    "_s_airyai": lambda z: mp.airyai(z),
    "_s_airybi": lambda z: mp.airybi(z),
    "_s_lambertw": lambda z: mp.lambertw(z),
}


# ------------------------------------------------------------------------------------------- numpy


def _bernoulli_coefficients() -> list[float]:
    """B_2j / (2j)! for j = 1 .. EM_TERMS, exact rationals converted once."""
    return [float(sp.bernoulli(2 * j) / sp.factorial(2 * j)) for j in range(1, EM_TERMS + 1)]


_EM = _bernoulli_coefficients()


def _hurwitz_em(s: np.ndarray, a: np.ndarray, n: int) -> np.ndarray:
    """zeta(s, a) by Euler-Maclaurin summation with n explicit terms, for Re s >= 1/2 and Re a > 0."""
    total = np.zeros(s.shape, dtype=complex)
    scalar_a = a.size == 1
    for k in range(n):
        base = (k + complex(a.reshape(-1)[0])) if scalar_a else (k + a)
        total += np.exp(-s * np.log(base))
    x = (n + complex(a.reshape(-1)[0])) if scalar_a else (n + a)
    lx = np.log(x)
    xs = np.exp(-s * lx)  # x^-s
    total += xs * x / (s - 1) + 0.5 * xs
    poch = s.copy()  # s (s+1) ... (s + 2j - 2)
    power = xs / x  # x^(-s-1)
    for j, c in enumerate(_EM, start=1):
        total += c * poch * power
        poch = poch * (s + 2 * j - 1) * (s + 2 * j)
        power = power / (x * x)
    return total


def _check_hurwitz(s: np.ndarray) -> None:
    if np.any(np.abs(s.imag) > MAX_IM) or not np.all(np.isfinite(s)):
        raise NoFastPath(f"|Im s| above {MAX_IM:g}")


def _np_zeta(s: Any, a: Any = None) -> np.ndarray:
    s = np.asarray(s, dtype=complex)
    if a is not None:
        a = np.asarray(a, dtype=complex)
        s, a = np.broadcast_arrays(s, a)
        _check_hurwitz(s)
        if np.any(a.real <= 0) or np.any(s.real < 0.5) or np.any(s.real > 200):
            raise NoFastPath("Hurwitz zeta needs Re a > 0 and 1/2 <= Re s <= 200 here")
        n = 20 + math.ceil(float(np.max(np.abs(s.imag), initial=0.0)))
        with np.errstate(all="ignore"):
            return _hurwitz_em(s, a.copy(), n)
    _check_hurwitz(s)
    if np.any(s.real < MIN_RE) or np.any(s.real > 200):
        raise NoFastPath(f"Re s outside [{MIN_RE:g}, 200]")
    out = np.empty(s.shape, dtype=complex)
    right = s.real >= 0.5
    with np.errstate(all="ignore"):
        if np.any(right):
            sr = s[right]
            n = 20 + math.ceil(float(np.max(np.abs(sr.imag), initial=0.0)))
            out[right] = _hurwitz_em(sr, np.ones(1, dtype=complex), n)
        left = ~right
        if np.any(left):
            sl = s[left]
            t = 1 - sl
            n = 20 + math.ceil(float(np.max(np.abs(t.imag), initial=0.0)))
            zt = _hurwitz_em(t, np.ones(1, dtype=complex), n)
            # zeta(s) = 2^s pi^(s-1) sin(pi s / 2) Gamma(1 - s) zeta(1 - s)
            out[left] = (
                np.exp(sl * math.log(2) + (sl - 1) * math.log(math.pi))
                * np.sin(math.pi * sl / 2)
                * sc.gamma(t)
                * zt
            )
    return out


def _np_eta(s: Any) -> np.ndarray:
    s = np.asarray(s, dtype=complex)
    z = _np_zeta(s)
    with np.errstate(all="ignore"):
        out = (1 - np.exp((1 - s) * math.log(2))) * z
    near = np.abs(s - 1) < 1e-9  # the zero of the factor cancels the pole of zeta: eta(1) = ln 2
    return np.where(near, math.log(2), out)


def _np_polygamma(k: Any, z: Any) -> np.ndarray:
    k = np.asarray(k)
    if not np.all(k == 0):
        raise NoFastPath("polygamma of order > 0 has no vectorised form here")
    return np.asarray(sc.psi(np.asarray(z, dtype=complex)), dtype=complex)


def _no_polylog(s: Any, z: Any) -> np.ndarray:
    raise NoFastPath("polylog has no vectorised form here")


NP: dict[str, Callable[..., Any]] = {
    "_s_zeta": _np_zeta,
    "_s_eta": _np_eta,
    "_s_polylog": _no_polylog,
    "_s_polygamma": _np_polygamma,
    "_s_gamma": lambda z: sc.gamma(np.asarray(z, dtype=complex)),
    "_s_erf": lambda z: sc.erf(np.asarray(z, dtype=complex)),
    "_s_erfc": lambda z: sc.erfc(np.asarray(z, dtype=complex)),
    "_s_airyai": lambda z: sc.airy(np.asarray(z, dtype=complex))[0],
    "_s_airybi": lambda z: sc.airy(np.asarray(z, dtype=complex))[2],
    "_s_lambertw": lambda z: sc.lambertw(np.asarray(z, dtype=complex)),
}


# ---------------------------------------------------------------------------- where the structure is

TRIVIAL_ZEROS_CAP = 60
NONTRIVIAL_ZEROS_CAP = 120


def multivalued_special(expr: sp.Expr, var: sp.Symbol) -> list[str]:
    """Special functions of z whose branch cuts are not tracked (only the principal branch is used): Lambert W, a polylog
    in its argument, a Hurwitz zeta in its shift."""
    out: list[str] = []
    for n in sp.preorder_traversal(expr):
        if isinstance(n, sp.LambertW) and n.has(var):
            out.append("LambertW")
        elif isinstance(n, sp.polylog) and n.args[1].has(var):
            out.append("polylog")
        elif isinstance(n, sp.zeta) and len(n.args) == 2 and n.args[1].has(var):
            out.append("Hurwitz zeta")
    return out


def affine(arg: sp.Expr, var: sp.Symbol) -> tuple[complex, complex] | None:
    """(a, b) with arg = a z + b, or None."""
    if not arg.has(var):
        return None
    a = sp.diff(arg, var)
    if a.free_symbols or a == 0:
        return None
    b = arg.subs(var, 0)
    if b.free_symbols:
        return None
    try:
        return complex(sp.N(a)), complex(sp.N(b))
    except (TypeError, ValueError):
        return None


def zeta_critical_zeros(max_im: float) -> list[complex]:
    """The zeros of zeta with 0 < Im <= max_im on the critical line, found by mpmath's root finder (Riemann-Siegel
    counting, then a root search), with their conjugates. Located numerically: the caller labels them so."""
    out: list[complex] = []
    with mp.workdps(20):
        for n in range(1, NONTRIVIAL_ZEROS_CAP + 1):
            rho = complex(mp.zetazero(n))
            if rho.imag > max_im:
                break
            out.extend([rho, rho.conjugate()])
    return out
