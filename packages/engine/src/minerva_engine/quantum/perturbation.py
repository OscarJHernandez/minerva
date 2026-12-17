"""The ``quantum_perturbation`` tool: Rayleigh-Schroedinger and first-order time-dependent perturbation theory.

H = H0 + lambda V. The unperturbed problem is given in an eigenbasis of H0: a finite matrix (diagonal H0, any
Hermitian V, at most 12 states), the harmonic oscillator number states (V a polynomial in x, p, a, a^dagger),
or the infinite square well (V a polynomial in x). Candidates come from the textbook closed forms; they are shown
only if numerical diagonalisation of the full Hamiltonian at small lambda agrees (the coefficients of the
expansion of the exact eigenvalue, and a residual that falls like lambda^3). See ``docs/quantum.md``.

Actions:
    nondegenerate  Energy and normalized state through second or third order of a non-degenerate level.
    degenerate     first-order splitting of a degenerate level (V diagonalised in the degenerate subspace).
    time_dependent first-order transition amplitude and probability for a user V(t), compared with the numerical
                   solution of the Schroedinger equation at weak coupling.
Fermi's golden rule is not offered: no robust independent check was built for it (see the doc).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

import numpy as np
import sympy as sp
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from scipy import sparse

from ..errors import LimitError, MinervaMathError
from ..field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from ..latexprint import to_latex
from ..models import Limits, Status
from ..notation.refusals import BARE_E_MESSAGE, exception_diagnostic
from ..report_numbers import small_error
from ..textparse import parse_text
from .common import (
    HBAR,
    Outcome,
    Poly,
    Refusal,
    degree,
    normal_order,
    poly_equal,
    read_operator,
    refuse,
    scalar_symbols,
)
from .ladder import apply_ladder, x_p_in_ladder

Text = Annotated[str, Field(min_length=1, max_length=300)]
Name = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9]{0,15}$")]

MAX_DIM = 12
MAX_DEGENERATE = 4
MAX_OSC_LEVEL = 30
MAX_WELL_LEVEL = 30
WELL_BASIS = 150
WELL_SUM_TERMS = 4000
TSYM = sp.Symbol("t", real=True)
XSYM = sp.Symbol("x", real=True)
LAM = sp.Symbol("lambda", positive=True)


_BOOKKEEPING = (
    ("\\varepsilon", "varepsilon"),
    ("\\eta", "eta"),
    ("\\kappa", "kappa"),
    ("\\xi", "xi"),
)


def _bk(args: Any) -> tuple[str, str]:
    """The printed bookkeeping parameter of the expansion: a name no user scalar can be mistaken for.

    The user may call their own coupling ``lambda``; the expansion parameter is therefore never printed
    as lambda (``lambda^2 (... lambda^2 ...)`` would read as lambda^4).
    """
    names = set(getattr(args, "scalars", []) or [])
    for latex, word in _BOOKKEEPING:
        if word not in names and word.removeprefix("var") not in names:
            return latex, word
    raise AssertionError("unreachable: at most a few scalars")  # pragma: no cover


class QuantumPerturbationInput(BaseModel):
    """Arguments of ``quantum_perturbation``. The unperturbed system, the perturbation and the level are the user's."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["nondegenerate", "degenerate", "time_dependent"]
    basis: Literal["matrix", "oscillator", "square_well"]
    scalars: list[Name] = Field(
        default_factory=list,
        max_length=8,
        description="Names of positive real scalars the entries may use (m, omega, g, L ...). hbar is always allowed.",
    )
    values: dict[Name, Text] | None = Field(
        default=None,
        description="Numbers for the scalars (decimals or fractions). Required where the answer is numeric (square-well second order, time-dependent). Otherwise only used for the check.",
    )
    level: int | None = Field(
        default=None,
        description="matrix: row number of the level (1 = first); oscillator: n = 0, 1, ...; square_well: n = 1, 2, ...",
    )
    order: Literal[2, 3] | None = Field(
        default=None,
        description="Nondegenerate only. Energy and normalized wavefunction through order 2 (default) or 3. Polynomial well wavefunctions and third-order energy use a 150-state projection.",
    )
    intermediate_levels: list[int] | None = Field(
        default=None,
        max_length=8,
        description="Square-well nondegenerate only: up to 8 distinct intermediate levels from 1 to 4000, excluding the target.",
    )
    h0: list[list[Text]] | None = Field(
        default=None, description="matrix basis: H0, diagonal, n x n (n at most 12), plain text"
    )
    v: list[list[Text]] | None = Field(
        default=None,
        description="matrix basis: V, Hermitian, n x n; for time_dependent the entries may use the time t. Use I for the imaginary unit.",
    )
    mass: Text | None = Field(default=None, description="oscillator or well: the mass")
    omega: Text | None = Field(default=None, description="oscillator: the angular frequency")
    width: Text | None = Field(
        default=None, description="square_well: the width L of the well [0, L]"
    )
    potential: Text | None = Field(
        default=None,
        description="oscillator: V as a polynomial in x, p, a, a^dagger; square_well: V(x), a polynomial in x",
    )
    delta_position: Text | None = Field(
        default=None,
        description="One interior Dirac delta in a 1D square well only. Plain text position as a rational multiple of width. Supply delta_strength and omit potential.",
    )
    delta_strength: Text | None = Field(
        default=None,
        description="Real coefficient of delta(x - delta_position) in V, plain text, in energy times length.",
    )
    envelope: Text | None = Field(
        default=None,
        description="time_dependent with a basis (oscillator): the time dependence f(t) of V(t) = f(t) V",
    )
    initial: int | None = Field(default=None, description="time_dependent: the initial level")
    final: int | None = Field(default=None, description="time_dependent: the final level")
    duration: Text | None = Field(
        default=None, description="time_dependent: the time T of the transition"
    )


# ---------------------------------------------------------------------------------------------- reading


def _need(args: QuantumPerturbationInput, *fields: str) -> None:
    missing = [f for f in fields if getattr(args, f) is None]
    if missing:
        raise refuse(
            "missing_argument",
            "supply "
            + ", ".join(f"`{f}`" for f in missing)
            + " (the user's choices, never invented)",
            Status.PARSE_ERROR,
        )


class _Reader:
    def __init__(self, names: list[str], extra_real: tuple[str, ...] = ()) -> None:
        self.scalars = scalar_symbols(names)
        self.assumptions: dict[str, list[str]] = {n: ["positive"] for n in names}
        self.assumptions["hbar"] = ["positive"]
        for r in extra_real:
            self.assumptions[r] = ["real"]
        self.allowed = {s.name for s in self.scalars.values()} | {"hbar"} | set(extra_real)

    def read(self, text: str) -> sp.Expr:
        try:
            expr = parse_text(text, self.assumptions)
        except MinervaMathError as exc:
            raise refuse(
                "unreadable_entry",
                f"an entry could not be read ({exc}); write plain text, with I for the imaginary unit",
                Status.PARSE_ERROR,
            ) from None
        extra = {s.name for s in expr.free_symbols} - self.allowed
        if "e" in extra:
            raise refuse("bare_e_symbol", BARE_E_MESSAGE, Status.PARSE_ERROR)
        if extra:
            raise refuse(
                "undeclared_symbol",
                "an entry uses a name that is not in `scalars`: " + ", ".join(sorted(extra)),
                Status.PARSE_ERROR,
            )
        return sp.sympify(expr)


def _number(expr: sp.Expr, what: str) -> sp.Expr:
    if expr.free_symbols or not expr.is_real or expr.is_zero is None:
        raise refuse(
            "value_not_numeric", f"the value of `{what}` must be a real number", Status.PARSE_ERROR
        )
    return expr


def _user_values(args: QuantumPerturbationInput, reader: _Reader) -> dict[sp.Symbol, sp.Expr]:
    out: dict[sp.Symbol, sp.Expr] = {}
    for name, text in (args.values or {}).items():
        if name not in reader.allowed:
            raise refuse(
                "undeclared_symbol",
                f"`values` names `{name}`, which is not a declared scalar",
                Status.PARSE_ERROR,
            )
        expr = _number(reader.read(text), name)
        if expr <= 0:
            raise refuse("value_not_positive", f"`{name}` is a positive scalar", Status.PARSE_ERROR)
        sym = HBAR if name == "hbar" else reader.scalars[name]
        out[sym] = expr
    return out


_POOLS = (
    (sp.Rational(3, 2), sp.Rational(7, 5), sp.Rational(2, 3), sp.Rational(9, 4), sp.Rational(5, 7)),
    (
        sp.Rational(5, 4),
        sp.Rational(11, 8),
        sp.Rational(13, 9),
        sp.Rational(7, 3),
        sp.Rational(4, 5),
    ),
    (
        sp.Rational(17, 10),
        sp.Rational(6, 5),
        sp.Rational(8, 7),
        sp.Rational(5, 3),
        sp.Rational(9, 11),
    ),
)


def _sample_sets(
    symbols: set[sp.Symbol], user: dict[sp.Symbol, sp.Expr], count: int = 2, skip: int = 0
) -> list[dict[sp.Symbol, sp.Expr]]:
    ordered = sorted(symbols, key=str)
    if user:
        base = dict(user)
        pool = _POOLS[0]
        for i, s in enumerate(ordered):
            base.setdefault(s, pool[(i + 2) % 5])
        return [base]
    sets = []
    for k in range(count):
        pool = _POOLS[(k + skip) % 3]
        sets.append({s: pool[(i + k + skip) % 5] for i, s in enumerate(ordered)})
    return sets


def _free(*exprs: sp.Expr) -> set[sp.Symbol]:
    out: set[sp.Symbol] = set()
    for e in exprs:
        out |= {s for s in sp.sympify(e).free_symbols if isinstance(s, sp.Symbol)}
    return out


def _is_zero(expr: sp.Expr) -> bool:
    if expr == 0:
        return True
    return bool(sp.simplify(sp.expand(expr)) == 0)


def _cnum(expr: sp.Expr, values: dict[sp.Symbol, sp.Expr]) -> complex:
    return complex(sp.N(sp.sympify(expr).subs(values), 30))


# ---------------------------------------------------------------------------------------------- the model


@dataclass
class Model:
    """An unperturbed system in an eigenbasis of H0 and the matrix elements of V (labels are the user's)."""

    kind: str
    labels: list[int] | None  # None: an infinite basis
    energy: Callable[[int], sp.Expr]
    elem: Callable[[int, int], sp.Expr]  # <m|V|n>
    coupled: Callable[[int], list[int]]  # m != n with <m|V|n> != 0 (finite)
    numeric: Callable[
        [dict[sp.Symbol, sp.Expr], int], tuple[np.ndarray, np.ndarray, dict[int, int]]
    ]
    symbols: set[sp.Symbol] = field(default_factory=set)
    hermitian_pairs: Callable[[int], list[tuple[int, int]]] | None = None


def _matrix_model(args: QuantumPerturbationInput, reader: _Reader, time_dependent: bool) -> Model:
    _need(args, "h0", "v")
    if not (args.h0 is not None and args.v is not None):
        raise refuse("missing_argument", "a required argument is missing", Status.PARSE_ERROR)
    d = len(args.h0)
    if d > MAX_DIM:
        raise refuse("too_many_states", f"at most {MAX_DIM} states", Status.RESOURCE_LIMIT)
    if any(len(r) != d for r in args.h0) or len(args.v) != d or any(len(r) != d for r in args.v):
        raise refuse(
            "shape", "H0 and V must be square matrices of the same size", Status.PARSE_ERROR
        )
    h0 = [[reader.read(c) for c in row] for row in args.h0]
    for i, j in itertools.permutations(range(d), 2):
        if not _is_zero(h0[i][j]):
            raise refuse(
                "h0_not_diagonal",
                "H0 must be diagonal: the formulas are written in an eigenbasis of H0",
                Status.UNSUPPORTED,
            )
    v = [[reader.read(c) for c in row] for row in args.v]
    if not time_dependent and any(TSYM in e.free_symbols for row in v for e in row):
        raise refuse(
            "time_in_v", "V depends on t only in the time_dependent action", Status.UNSUPPORTED
        )
    for i, j in itertools.combinations_with_replacement(range(d), 2):
        diff = v[i][j] - sp.conjugate(v[j][i])
        if not _is_zero(diff):
            if time_dependent and _numerically_zero(diff):
                continue
            raise refuse(
                "not_hermitian", "V must be Hermitian (V_ij = conj(V_ji))", Status.PARSE_ERROR
            )
    energies = [h0[i][i] for i in range(d)]

    if any(not _is_zero(a - sp.conjugate(a)) for a in energies):
        raise refuse("not_hermitian", "H0 must have real energies", Status.PARSE_ERROR)

    def elem(m: int, n: int) -> sp.Expr:
        return v[m - 1][n - 1]

    def coupled(n: int) -> list[int]:
        return [m for m in range(1, d + 1) if m != n and not _is_zero(v[m - 1][n - 1])]

    def numeric(
        vals: dict[sp.Symbol, sp.Expr], _n: int
    ) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
        e = np.array([float(sp.N(x.subs(vals), 30)) for x in energies])
        vm = np.array(
            [[_cnum(c.subs(TSYM, 0) if time_dependent else c, vals) for c in row] for row in v]
        )
        return e, vm, {k: k - 1 for k in range(1, d + 1)}

    return Model(
        "matrix",
        list(range(1, d + 1)),
        lambda k: energies[k - 1],
        elem,
        coupled,
        numeric,
        _free(*energies, *(e for row in v for e in row)) - {TSYM},
    )


def _numerically_zero(diff: sp.Expr) -> bool:
    for t0 in (sp.Rational(1, 3), sp.Rational(7, 5), sp.Rational(11, 3)):
        free = {s: sp.Rational(3, 2) for s in diff.free_symbols if s != TSYM}
        try:
            if abs(complex(sp.N(diff.subs({**free, TSYM: t0})))) > 1e-12:
                return False
        except (TypeError, ValueError):
            return False
    return True


def _fock_numeric(poly: Poly, size: int, vals: dict[sp.Symbol, sp.Expr]) -> np.ndarray:
    d = degree(poly)
    s = size + d
    lad = sparse.diags(np.sqrt(np.arange(1, s)).astype(complex), 1, format="csr")
    gens = {"a:1": lad, "ad:1": lad.conj().T.tocsr()}
    total = np.zeros((s, s), dtype=complex)
    cnum: dict[sp.Expr, complex] = {}
    for word, coef in poly.items():
        m = sparse.identity(s, dtype=complex, format="csr")
        for g in word:
            m = m @ gens[g]
        if coef not in cnum:
            cnum[coef] = _cnum(coef, vals)
        total += cnum[coef] * m.toarray()
    return total[:size, :size]


def _oscillator_model(args: QuantumPerturbationInput, reader: _Reader) -> Model:
    _need(args, "mass", "omega", "potential")
    if not (args.mass and args.omega and args.potential):
        raise refuse("missing_argument", "a required argument is missing", Status.PARSE_ERROR)
    mass, omega = reader.read(args.mass), reader.read(args.omega)
    if mass.is_positive is not True or omega.is_positive is not True:
        raise refuse(
            "oscillator_scale", "Mass and angular frequency must be positive.", Status.PARSE_ERROR
        )
    reading = read_operator(args.potential, "boson", reader.scalars, xp=x_p_in_ladder(mass, omega))
    poly = reading.poly
    if not poly:
        raise refuse("zero_perturbation", "the perturbation is zero", Status.UNSUPPORTED)
    # A lowering operator annihilates the vacuum. Checking just that column
    # misses its nonzero adjoint, even when every energy correction vanishes.
    if reading.indices - {1}:
        raise refuse("oscillator_mode", "The oscillator has only one mode.", Status.UNSUPPORTED)
    dagger = {"a:1": "ad:1", "ad:1": "a:1"}
    adjoint = {
        tuple(dagger[g] for g in reversed(word)): sp.conjugate(a) for word, a in poly.items()
    }
    if not poly_equal(normal_order(poly, "boson"), normal_order(adjoint, "boson")):
        raise refuse(
            "not_hermitian", "The oscillator perturbation must be Hermitian.", Status.PARSE_ERROR
        )
    deg = degree(poly)

    def energy(k: int) -> sp.Expr:
        return HBAR * omega * (sp.Integer(k) + sp.Rational(1, 2))

    cache: dict[int, dict[int, sp.Expr]] = {}

    def ket(n: int) -> dict[int, sp.Expr]:
        if n not in cache:
            cache[n] = apply_ladder(poly, sp.Integer(n))
        return cache[n]

    def elem(m: int, n: int) -> sp.Expr:
        return ket(n).get(m - n, sp.S.Zero)

    def coupled(n: int) -> list[int]:
        return [n + k for k in ket(n) if k != 0 and n + k >= 0]

    def numeric(
        vals: dict[sp.Symbol, sp.Expr], n: int
    ) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
        size = n + 8 * deg + 40
        w = float(sp.N(HBAR.subs(vals) * omega.subs(vals)))
        e = w * (np.arange(size) + 0.5)
        return e, _fock_numeric(poly, size, vals), {k: k for k in range(size)}

    return Model(
        "oscillator",
        None,
        energy,
        elem,
        coupled,
        numeric,
        _free(mass, omega, *poly.values(), HBAR),
        lambda n: [(m, n) for m in coupled(n)],
    )


def _polynomial_in_x(expr: sp.Expr) -> list[sp.Expr]:
    try:
        poly = sp.Poly(expr, XSYM)
    except sp.PolynomialError:
        raise refuse(
            "non_polynomial_potential",
            "the well potential must be a polynomial in x (degree at most 8)",
            Status.UNSUPPORTED,
        ) from None
    if poly.degree() > 8:
        raise refuse("potential_degree", "degree at most 8", Status.RESOURCE_LIMIT)
    coeffs = [sp.sympify(c) for c in reversed(poly.all_coeffs())]  # a_0 .. a_deg
    for c in coeffs:
        if not _is_zero(sp.im(c)) and sp.im(c) != 0:
            raise refuse("potential_not_real", "V(x) must be real", Status.PARSE_ERROR)
    return coeffs


def _ik(k: int, c: Any, length: Any, pi: Any, sgn: Any) -> Any:
    """int_0^L x^k cos(c pi x / L) dx for an integer c != 0 (sgn = (-1)^c), by integration by parts."""
    if k == 0:
        return 0 * c
    return -(k * length / (c * pi)) * _sk(k - 1, c, length, pi, sgn)


def _sk(k: int, c: Any, length: Any, pi: Any, sgn: Any) -> Any:
    """int_0^L x^k sin(c pi x / L) dx."""
    if k == 0:
        return length * (1 - sgn) / (c * pi)
    return -(length ** (k + 1)) * sgn / (c * pi) + (k * length / (c * pi)) * _ik(
        k - 1, c, length, pi, sgn
    )


def _well_element_exact(coeffs: list[sp.Expr], m: int, n: int, length: sp.Expr) -> sp.Expr:
    """<m|V|n> = (1/L) sum_k a_k [I_k(m - n) - I_k(m + n)], with I_k(0) = L^(k+1)/(k+1)."""
    total: sp.Expr = sp.S.Zero
    for k, a in enumerate(coeffs):
        if a == 0:
            continue
        c1, c2 = m - n, m + n
        i1 = (
            length ** (k + 1) / (k + 1)
            if c1 == 0
            else _ik(k, sp.Integer(c1), length, sp.pi, sp.Integer((-1) ** abs(c1)))
        )
        i2 = _ik(k, sp.Integer(c2), length, sp.pi, sp.Integer((-1) ** c2))
        total += a * (i1 - i2)
    return sp.simplify(total / length)


def _well_column_numeric(coeffs: list[float], n: int, ms: np.ndarray, length: float) -> np.ndarray:
    """<m|V|n> for an array of m >= 1, floating point, same recursion as the exact one."""
    c1 = ms - n
    c2 = ms + n
    out = np.zeros(len(ms))
    for k, a in enumerate(coeffs):
        if a == 0.0:
            continue
        safe1 = np.where(c1 == 0, 1, c1)
        sgn1 = np.where(np.abs(c1) % 2 == 0, 1.0, -1.0)
        sgn2 = np.where(c2 % 2 == 0, 1.0, -1.0)
        i1 = np.where(
            c1 == 0,
            length ** (k + 1) / (k + 1),
            _ik(k, safe1.astype(float), length, np.pi, sgn1),
        )
        i2 = _ik(k, c2.astype(float), length, np.pi, sgn2)
        out += a * (i1 - i2)
    return out / length


def _well_model(
    args: QuantumPerturbationInput, reader: _Reader
) -> tuple[Model, list[sp.Expr], sp.Expr, sp.Expr]:
    _need(args, "mass", "width", "potential")
    if not (args.mass and args.width and args.potential):
        raise refuse("missing_argument", "a required argument is missing", Status.PARSE_ERROR)
    mass, length = reader.read(args.mass), reader.read(args.width)
    vexpr = _Reader(list(reader.scalars), ("x",)).read(args.potential)
    coeffs = _polynomial_in_x(vexpr)
    if all(c == 0 for c in coeffs):
        raise refuse("zero_perturbation", "the perturbation is zero", Status.UNSUPPORTED)

    def energy(k: int) -> sp.Expr:
        return sp.Integer(k) ** 2 * sp.pi**2 * HBAR**2 / (2 * mass * length**2)

    def elem(m: int, n: int) -> sp.Expr:
        return _well_element_exact(coeffs, m, n, length)

    def numeric(
        vals: dict[sp.Symbol, sp.Expr], _n: int
    ) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
        # The matrix of V by Gauss-Legendre quadrature of the sine functions, sharing nothing with `elem`.
        big_l = float(sp.N(length.subs(vals)))
        cs = [float(sp.N(c.subs(vals))) for c in coeffs]
        nodes, weights = np.polynomial.legendre.leggauss(1400)
        xs = (nodes + 1) * big_l / 2
        ws = weights * big_l / 2
        ks = np.arange(1, WELL_BASIS + 1)
        sines = np.sqrt(2 / big_l) * np.sin(np.outer(ks, xs) * np.pi / big_l)
        vx = sum(c * xs**k for k, c in enumerate(cs))
        vm = (sines * (ws * vx)) @ sines.T
        e = ks**2 * np.pi**2 * float(sp.N((HBAR**2 / (2 * mass * length**2)).subs(vals))) * 1.0
        return e.astype(float), vm.astype(complex), {int(k): int(k) - 1 for k in ks}

    def coupled(n: int) -> list[int]:
        raise AssertionError("an infinite sum")

    model = Model(
        "square_well",
        None,
        energy,
        elem,
        coupled,
        numeric,
        _free(mass, length, *coeffs, HBAR),
    )
    return model, coeffs, mass, length


# ---------------------------------------------------------------------------------------------- numerical checks


def _levels_near(e: np.ndarray, pos: int, count: int = 10) -> np.ndarray:
    order = np.argsort(np.abs(e - e[pos]))
    return order[:count]


def _scales(
    e: np.ndarray, v: np.ndarray, pos: int, group: np.ndarray | None = None
) -> tuple[float, float]:
    """The gap to the nearest other level outside the group and the size of V near the level."""
    skip = {pos} if group is None else set(int(g) for g in group)
    gaps = [abs(e[m] - e[pos]) for m in range(len(e)) if m not in skip]
    gap = min(gaps) if gaps else 0.0
    near = _levels_near(e, pos, min(12, len(e)))
    vnorm = float(np.linalg.norm(v[np.ix_(near, near)], 2))
    return gap, vnorm


def _rank(e: np.ndarray, pos: int) -> int:
    return int(np.sum(e < e[pos] - 1e-12 * max(1.0, float(np.max(np.abs(e))))))


def _fit_slope(lams: np.ndarray, resid: np.ndarray, floor: float) -> float | None:
    keep = resid > floor
    if int(np.sum(keep)) < 2:
        return None
    return float(np.polyfit(np.log(lams[keep]), np.log(resid[keep]), 1)[0])


def check_nondegenerate(
    e: np.ndarray,
    v: np.ndarray,
    pos: int,
    coeffs: tuple[float, float, float],
    tag: str,
) -> list[FieldToolCheck]:
    """Exact eigenvalue of H0 + lambda V against E0 + lambda E1 + lambda^2 E2 (the residual falls like lambda^3)."""
    e0, e1, e2 = coeffs
    gap, vnorm = _scales(e, v, pos)
    if gap <= 0 or vnorm <= 0:
        return [FieldToolCheck(name=f"{tag}: no usable scale for the check", passed=False)]
    unit = gap / vnorm
    rank = _rank(e, pos)
    scale_e = float(np.max(np.abs(e)))
    h0 = np.diag(e).astype(complex)

    def exact(lam: float) -> float:
        return float(np.linalg.eigvalsh(h0 + lam * v)[rank])

    h = 0.01 * unit
    lams = h * np.arange(1, 7)
    g = np.array([exact(lam) - e0 for lam in lams])
    vander = np.vander(lams, 7, increasing=True)[:, 1:]
    fit = np.linalg.solve(vander, g)
    tol1 = 1e-5 * abs(e1) + 1e-7 * vnorm + 1e-12 * scale_e / h
    tol2 = 1e-5 * abs(e2) + 1e-7 * vnorm**2 / gap + 1e-12 * scale_e / h**2
    ok1 = abs(fit[0] - e1) <= tol1
    ok2 = abs(fit[1] - e2) <= tol2
    big = unit * np.array([0.01, 0.02, 0.04])
    resid = np.array([abs(exact(lam) - (e0 + lam * e1 + lam**2 * e2)) for lam in big])
    floor = 1e-13 * scale_e
    slope = _fit_slope(big, resid, floor)
    ok3 = (slope is None and bool(np.all(resid < 100 * floor))) or (
        slope is not None and slope >= 2.6
    )
    residual_report = (
        (
            "residuals are at round-off, so no scaling exponent can be inferred"
            if ok3
            else "residual slope could not be estimated"
        )
        if slope is None
        else f"log-log residual slope {slope:.2f} (minimum 2.6)"
    )
    return [
        FieldToolCheck(
            name=(
                f"{tag}: exact eigenvalues of the full H0 + lambda V at six small lambda (numerical diagonalisation) "
                f"test first-order coefficient {e1:.8g} within {tol1:.3g} and second-order coefficient {e2:.8g} within {tol2:.3g}"
            ),
            passed=bool(ok1 and ok2),
        ),
        FieldToolCheck(
            name=(
                f"{tag}: E_exact - (E0 + lambda E1 + lambda^2 E2) at "
                f"lambda = {big[0]:.3g}, {big[1]:.3g}, {big[2]:.3g} ({residual_report})"
            ),
            passed=bool(ok3),
        ),
    ]


def check_degenerate(
    e: np.ndarray, v: np.ndarray, group: np.ndarray, w: list[float], tag: str
) -> list[FieldToolCheck]:
    """Branches of the degenerate level at small lambda against E_D + lambda w_i (Richardson on three scales)."""
    pos = int(group[0])
    e_d = float(e[pos])
    gap, vnorm = _scales(e, v, pos, group)
    if vnorm <= 0:
        return [FieldToolCheck(name=f"{tag}: V is zero near the level", passed=False)]
    unit = (gap if gap > 0 else vnorm) / vnorm
    rank = _rank(e, pos)
    k = len(group)
    scale_e = float(np.max(np.abs(e)))
    h0 = np.diag(e).astype(complex)

    def branches(lam: float) -> np.ndarray:
        return np.linalg.eigvalsh(h0 + lam * v)[rank : rank + k] - e_d

    h = 0.01 * unit
    f1, f2, f4 = branches(h) / h, branches(2 * h) / (2 * h), branches(4 * h) / (4 * h)
    est = np.sort(8 / 3 * f1 - 2 * f2 + f4 / 3)
    want = np.sort(np.array(w, dtype=float))
    tol = (
        1e-5 * np.maximum(np.abs(want), 1e-3 * float(np.max(np.abs(want)) + 1e-300))
        + 1e-12 * scale_e / h
    )
    ok1 = bool(np.all(np.abs(est - want) <= tol))
    big = unit * np.array([0.01, 0.02, 0.04])
    worst = np.zeros(3)
    for i, lam in enumerate(big):
        worst[i] = float(np.max(np.abs(np.sort(branches(lam)) - lam * want)))
    floor = 1e-13 * scale_e
    slope = _fit_slope(big, worst, floor)
    ok2 = (slope is None and bool(np.all(worst < 100 * floor))) or (
        slope is not None and slope >= 1.6
    )
    s = "all residuals at round-off" if slope is None else f"slope {slope:.2f}"
    return [
        FieldToolCheck(
            name=(
                f"{tag}: exact eigenvalues of the full H0 + lambda V near the degenerate level, "
                f"extrapolated to lambda -> 0, give the splittings {np.array2string(est, precision=8)} per unit lambda "
                f"against {np.array2string(want, precision=8)}"
            ),
            passed=ok1,
        ),
        FieldToolCheck(
            name=f"{tag}: the residual E_exact - (E_D + lambda w) falls at least like lambda^2 ({s}; it must be at least 1.6)",
            passed=bool(ok2),
        ),
    ]


# ---------------------------------------------------------------------------------------------- nondegenerate


def _row(label: str, latex: str, condition: str | None = None) -> FieldToolRow:
    return FieldToolRow(label=label, latex=latex, condition=condition)


def _simp(expr: sp.Expr) -> sp.Expr:
    return sp.simplify(sp.expand(expr))


def _ket_term(coef: sp.Expr, label: int, osc: bool) -> str:
    c = to_latex(coef)
    if isinstance(coef, sp.Add):
        c = f"\\left({c}\\right)"
    return f"{c}\\,\\left|{label}\\right\\rangle"


def _state_latex(terms: list[tuple[sp.Expr, int]]) -> str:
    if not terms:
        return "0"
    out = ""
    for coef, label in terms:
        neg = bool(coef.could_extract_minus_sign())
        mag = -coef if neg else coef
        body = _ket_term(mag, label, False) if mag != 1 else f"\\left|{label}\\right\\rangle"
        out += (" - " if neg else (" + " if out else "")) + body if out or neg else body
    return out


def _check_level(args: QuantumPerturbationInput, model: Model, cap: int, lo: int) -> int:
    _need(args, "level")
    if not (args.level is not None):
        raise refuse("missing_argument", "a required argument is missing", Status.PARSE_ERROR)
    n = args.level
    if n < lo or n > cap:
        raise refuse(
            "level_range", f"the level must be between {lo} and {cap} here", Status.RESOURCE_LIMIT
        )
    if model.labels is not None and n not in model.labels:
        raise refuse("level_range", "the level is not one of the rows of H0", Status.PARSE_ERROR)
    return n


def _term_checks(
    terms: dict[int, tuple[sp.Expr, sp.Expr, sp.Expr]],
    e: np.ndarray,
    vm: np.ndarray,
    index: dict[int, int],
    pos: int,
    vals: dict[sp.Symbol, sp.Expr],
    tag: str,
) -> list[FieldToolCheck]:
    """Check individual contributions independently of their potentially cancelling sum."""
    checks: list[FieldToolCheck] = []

    def agrees(x: complex, y: complex) -> bool:
        return bool(
            np.isfinite(x) and np.isfinite(y) and abs(x - y) <= 1e-9 * max(abs(x), abs(y), 1e-30)
        )

    for m, (a, gap_expr, term) in terms.items():
        numeric_gap = float(e[pos] - e[index[m]])
        if numeric_gap == 0 or not np.isfinite(numeric_gap):
            checks.append(FieldToolCheck(name=f"{tag}: state {m} has no usable gap", passed=False))
            continue
        numeric_a = complex(vm[index[m], pos])
        numeric_term = abs(numeric_a) ** 2 / numeric_gap
        checks.append(
            FieldToolCheck(
                name=f"{tag}: state {m}: matrix element, signed gap and second-order term "
                "agree with the numerical eigenbasis",
                passed=agrees(_cnum(a, vals), numeric_a)
                and agrees(_cnum(gap_expr, vals), numeric_gap)
                and agrees(_cnum(term, vals), numeric_term),
            )
        )
    return checks


Ket = dict[int, sp.Expr]


def _higher_states(
    model: Model, n: int, energies: list[sp.Expr], states: list[Ket], order: int, out: Outcome
) -> None:
    """Expand a unit vector with real positive overlap, retaining all reachable levels."""
    for r in range(2, order + 1):
        previous = states[-1]
        targets = set().union(*(s.keys() for s in states))
        for m in previous:
            targets.update(model.coupled(m))
        if r == 3:
            # The projection on n includes the lower-order normalization correction.
            energy = _simp(
                sum((model.elem(n, m) * a for m, a in previous.items()), sp.S.Zero)
                - energies[1] * previous.get(n, sp.S.Zero)
            )
            energies.append(energy)
            out.rows.append(
                _row(
                    f"E_{{{n}}}^{{(3)}}",
                    to_latex(energy),
                    "Projection of (V - E^(1)) |n^(2)> onto n",
                )
            )
        parallel = _simp(
            -sum(
                (
                    sp.conjugate(a) * states[r - j].get(m, sp.S.Zero)
                    for j in range(1, r)
                    for m, a in states[j].items()
                ),
                sp.S.Zero,
            )
            / 2
        )
        state = {n: parallel} if parallel != 0 else {}
        for k in sorted(targets - {n}):
            gap = energies[0] - model.energy(k)
            terms = [
                (m, model.elem(k, m) * a) for m, a in previous.items() if model.elem(k, m) != 0
            ]
            subtraction = sum(
                (energies[j] * states[r - j].get(k, sp.S.Zero) for j in range(1, r)), sp.S.Zero
            )
            coef = _simp((sum((a for _, a in terms), sp.S.Zero) - subtraction) / gap)
            if coef != 0:
                state[k] = coef
            if r == 2 and (terms or subtraction != 0):
                for m, term in terms:
                    out.rows.append(
                        _row(
                            rf"c_{{{k}\leftarrow {m}\leftarrow {n}}}^{{(2)}}",
                            to_latex(_simp(term / gap)),
                            "V_km times first-order coefficient at m divided by the signed gap to k",
                        )
                    )
                if subtraction != 0:
                    out.rows.append(
                        _row(
                            rf"c_{{{k},E}}^{{(2)}}",
                            to_latex(_simp(-subtraction / gap)),
                            "energy subtraction at k",
                        )
                    )
        states.append(state)
        out.rows.extend(
            [
                _row(
                    rf"c_{{{n}}}^{{({r})}}",
                    to_latex(parallel),
                    "component along the reference ket fixed by unit normalization",
                ),
                _row(
                    rf"\left|{n}^{{({r})}}\right\rangle",
                    _state_latex([(a, k) for k, a in sorted(state.items())]),
                    f"order {r} wavefunction coefficient in the unperturbed eigenbasis",
                ),
            ]
        )


def _state_checks(
    energies: list[sp.Expr],
    states: list[Ket],
    e: np.ndarray,
    vm: np.ndarray,
    index: dict[int, int],
    pos: int,
    vals: dict[sp.Symbol, sp.Expr],
    tag: str,
) -> list[FieldToolCheck]:
    """Independently multiply the numerical H and vector series, including zero components."""
    vectors = []
    for state in states:
        u = np.zeros(len(e), dtype=complex)
        for k, a in state.items():
            u[index[k]] = _cnum(a, vals)
        vectors.append(u)
    checks = []
    for r in range(1, len(states)):
        pieces = [(e - e[pos]) * vectors[r], vm @ vectors[r - 1]]
        pieces.extend(-_cnum(energies[j], vals) * vectors[r - j] for j in range(1, r + 1))
        scale = sum(np.abs(p) for p in pieces)
        residual = np.sum(pieces, axis=0)
        overlaps = [np.vdot(vectors[j], vectors[r - j]) for j in range(r + 1)]
        checks.append(
            FieldToolCheck(
                name=f"{tag}: order {r} Schroedinger equation, unit norm and real overlap",
                passed=bool(
                    np.all(np.isfinite(scale))
                    and np.all(np.abs(residual) <= 1e-9 * np.maximum(scale, 1e-25))
                    and np.isfinite(overlaps).all()
                    and float(np.abs(np.sum(overlaps)))
                    <= 1e-9 * max(float(np.sum(np.abs(overlaps))), 1e-25)
                    and abs(vectors[r][pos].imag) <= 1e-10 * max(abs(vectors[r][pos]), 1e-25)
                ),
            )
        )
    return checks


def _nondegenerate(args: QuantumPerturbationInput) -> Outcome:
    reader = _Reader(args.scalars)
    user = _user_values(args, reader)
    out = Outcome()
    if args.basis == "square_well":
        return _nondegenerate_well(args, reader, user)
    model = (
        _matrix_model(args, reader, False)
        if args.basis == "matrix"
        else _oscillator_model(args, reader)
    )
    n = (
        _check_level(args, model, MAX_OSC_LEVEL, 0)
        if args.basis == "oscillator"
        else _check_level(args, model, MAX_DIM, 1)
    )
    if model.labels is not None:
        partners = [
            m for m in model.labels if m != n and _is_zero(model.energy(m) - model.energy(n))
        ]
        if partners:
            raise refuse(
                "degenerate_level",
                "this level is degenerate: use the `degenerate` action (the non-degenerate formulas divide by zero)",
                Status.CONDITIONS_NOT_SATISFIED,
            )
    e0 = model.energy(n)
    others = model.coupled(n)
    for m in others:
        if _is_zero(model.energy(m) - model.energy(n)):
            raise refuse(
                "degenerate_level",
                "a coupled level is degenerate with this one: use the `degenerate` action",
                Status.CONDITIONS_NOT_SATISFIED,
            )
    if model.hermitian_pairs is not None:
        for m, k in model.hermitian_pairs(n):
            if not _is_zero(model.elem(m, k) - sp.conjugate(model.elem(k, m))):
                raise refuse("not_hermitian", "V must be Hermitian", Status.PARSE_ERROR)
    e1 = _simp(model.elem(n, n))
    amps = {m: _simp(model.elem(m, n)) for m in others}
    e2 = _simp(
        sum(
            (_simp(a * sp.conjugate(a)) / (e0 - model.energy(m)) for m, a in amps.items()),
            sp.S.Zero,
        )
    )
    state1 = [(_simp(a / (e0 - model.energy(m))), m) for m, a in amps.items()]
    bk, bw = _bk(args)
    out.rows += [
        _row(f"E_{{{n}}}^{{(0)}}", to_latex(_simp(e0)), "the unperturbed energy"),
        _row(
            f"E_{{{n}}}^{{(1)}}",
            to_latex(e1),
            f"coefficient of {bw}: <n|V|n>",
        ),
        _row(
            f"E_{{{n}}}^{{(2)}}",
            to_latex(e2),
            f"coefficient of {bw}^2: sum over m != n of |<m|V|n>|^2 / (E_n - E_m)"
            + (" (the sum is zero)" if e2 == 0 else ""),
        ),
        _row(
            f"E_{{{n}}}",
            to_latex(_simp(e0))
            + f" + {bk}\\left("
            + to_latex(e1)
            + "\\right)"
            + f" + {bk}^{{2}}\\left("
            + to_latex(e2)
            + f"\\right) + O({bk}^{{3}})",
            "through second order",
        ),
        _row(
            f"\\left|{n}^{{(1)}}\\right\\rangle",
            _state_latex(state1),
            f"coefficient of {bw}, with <n|n^(1)> = 0 (unit norm, real positive reference overlap)",
        ),
    ]
    # Keep the existing summary rows stable and append the individual contributions.
    # A zero sum can result from cancellation between nonzero terms.
    terms = {
        m: (
            _simp(a),
            _simp(e0 - model.energy(m)),
            _simp(a * sp.conjugate(a) / (e0 - model.energy(m))),
        )
        for m, a in amps.items()
    }
    for m, (a, gap_expr, term) in terms.items():
        out.rows.extend(
            [
                _row(f"V_{{{m},{n}}}", to_latex(a), "matrix element <m|V|n>"),
                _row(
                    f"E_{{{n}}}^{{(0)}}-E_{{{m}}}^{{(0)}}",
                    to_latex(gap_expr),
                    "signed energy denominator",
                ),
                _row(
                    f"E_{{{n},{m}}}^{{(2)}}",
                    to_latex(term),
                    "individual second-order contribution |V_mn|^2 / (E_n - E_m)",
                ),
            ]
        )
    energies = [e0, e1, e2]
    states: list[Ket] = [{n: sp.S.One}, {m: a for a, m in state1 if a != 0}]
    _higher_states(model, n, energies, states, args.order or 2, out)
    symbols = model.symbols | _free(*energies)
    sets = _sample_sets(symbols, user) if symbols else [{}]
    attempts = 0
    done = 0
    while done < len(sets) and attempts < 6:
        vals = sets[done]
        e, vm, index = model.numeric(vals, n)
        pos = index[n]
        gap, _ = _scales(e, vm, pos)
        if gap < max(1e-6, 1e-12 * max(float(np.max(np.abs(e))), 1e-300)):
            attempts += 1
            sets = _sample_sets(symbols, user, skip=attempts)
            out.checks.clear()
            done = 0
            continue
        coeffs = (
            float(sp.N(e0.subs(vals), 30)),
            float(sp.re(sp.N(e1.subs(vals), 30))),
            float(sp.re(sp.N(e2.subs(vals), 30))),
        )
        trunc = f" in a truncated basis of {len(e)} states" if args.basis == "oscillator" else ""
        tag = (
            f"at the sample point {_point_text(vals)}" + trunc
            if vals and not user
            else "at the stated values" + trunc
        )
        out.checks += check_nondegenerate(e, vm, pos, coeffs, tag)
        out.checks += _state_checks(energies, states, e, vm, index, pos, vals, tag)
        out.checks += _term_checks(terms, e, vm, index, pos, vals, tag)
        done += 1
    if done < len(sets):
        out.checks.append(
            FieldToolCheck(
                name="No numerically resolvable nondegenerate gap at the required sample values",
                passed=False,
            )
        )
    out.conditions += _common_conditions(args)
    out.conditions.append(
        "The formulas require E_m != E_n for every intermediate state. This was checked at the stated or sampled values. For symbolic parameters, exclude values where a denominator vanishes."
    )
    return out


def _point_text(vals: dict[sp.Symbol, sp.Expr]) -> str:
    return ", ".join(
        f"{s.name}={sp.N(v, 4)}" for s, v in sorted(vals.items(), key=lambda kv: str(kv[0]))
    )


def _common_conditions(args: QuantumPerturbationInput) -> list[str]:
    return [
        f"H = H0 + {_bk(args)[1]} V with H0 diagonal in the stated basis, where {_bk(args)[1]} is the bookkeeping parameter of the expansion (a symbol of its own, not one of your names); the series is formal (an asymptotic expansion): convergence is not claimed.",
        "The check is numerical (diagonalisation in floating point), never a proof; it shows the coefficients to about 5 digits.",
    ]


# ---------------------------------------------------------------------------------------------- square well


def _nondegenerate_well(
    args: QuantumPerturbationInput, reader: _Reader, user: dict[sp.Symbol, sp.Expr]
) -> Outcome:
    _need(args, "level")
    n = args.level
    if n is None or not 1 <= n <= MAX_WELL_LEVEL:
        raise refuse(
            "level_range",
            f"the level must be between 1 and {MAX_WELL_LEVEL} here",
            Status.RESOURCE_LIMIT,
        )
    selected = args.intermediate_levels
    if selected is None:
        selected = sorted(
            sorted(
                (m for m in range(1, MAX_WELL_LEVEL + 9) if m != n), key=lambda m: (abs(m - n), m)
            )[:4]
        )
    if (
        not selected
        or len(set(selected)) != len(selected)
        or any(m < 1 or m > WELL_SUM_TERMS or m == n for m in selected)
    ):
        raise refuse(
            "intermediate_levels",
            "intermediate levels must be distinct integers from 1 to 4000, excluding the target",
            Status.PARSE_ERROR,
        )
    if args.delta_position is not None or args.delta_strength is not None:
        from .delta_well import delta_well

        if (
            not (args.mass and args.width and args.delta_position and args.delta_strength)
            or args.potential is not None
        ):
            raise refuse(
                "delta_arguments",
                "Supply mass, width, delta_position and delta_strength, omitting potential.",
                Status.PARSE_ERROR,
            )
        if "j" in args.scalars:
            raise refuse(
                "delta_index",
                "The sine index j is reserved for point interactions.",
                Status.PARSE_ERROR,
            )
        return delta_well(
            n,
            reader.read(args.mass),
            reader.read(args.width),
            reader.read(args.delta_position),
            reader.read(args.delta_strength),
            args.order or 2,
            selected,
            _bk(args)[1],
            _bk(args)[0],
        )
    model, coeffs, mass, length = _well_model(args, reader)
    symbols = model.symbols
    needed = {s for s in symbols if s != HBAR}
    missing = sorted(s.name for s in needed if s not in user)
    if missing:
        raise refuse(
            "missing_argument",
            "the second-order energy is an infinite sum, given as a number: supply `values` for "
            + ", ".join(missing),
            Status.PARSE_ERROR,
        )
    vals = dict(user)
    vals.setdefault(HBAR, sp.Rational(1))
    e0 = model.energy(n)
    e1 = _simp(model.elem(n, n))
    big_l = float(sp.N(length.subs(vals)))
    cs = [float(sp.N(c.subs(vals))) for c in coeffs]
    unit_e = float(sp.N((HBAR**2 / (2 * mass * length**2)).subs(vals)))

    def ens(ks: np.ndarray) -> np.ndarray:
        return np.asarray(ks.astype(float) ** 2 * np.pi**2 * unit_e)

    ms = np.arange(1, WELL_SUM_TERMS + 1)
    col = _well_column_numeric(cs, n, ms, big_l)
    de = float(ens(np.array([n]))[0]) - ens(ms)
    mask = ms != n
    terms = np.zeros(len(ms))
    terms[mask] = col[mask] ** 2 / de[mask]
    partial = np.cumsum(terms)
    marks = [WELL_SUM_TERMS // 8, WELL_SUM_TERMS // 4, WELL_SUM_TERMS // 2, WELL_SUM_TERMS]
    sums = [float(partial[m - 1]) for m in marks]
    e2 = sums[-1]
    d1, d2, d3 = abs(sums[1] - sums[0]), abs(sums[2] - sums[1]), abs(sums[3] - sums[2])
    trend_ok = d3 <= d2 + 1e-14 * abs(e2) and d2 <= d1 + 1e-14 * abs(e2)
    tail = d3
    out = Outcome()
    if HBAR not in user:
        out.conditions.append("The numerical square-well estimates use units with hbar = 1.")
    e0n = float(sp.N(e0.subs(vals), 30))
    e1n = float(sp.N(e1.subs(vals), 30))
    out.rows += [
        _row(f"E_{{{n}}}^{{(0)}}", to_latex(_simp(e0)), "the unperturbed energy"),
        _row(
            f"E_{{{n}}}^{{(1)}}",
            to_latex(e1),
            f"coefficient of {_bk(args)[1]}: <n|V|n>, an exact integral",
        ),
        _row(
            f"E_{{{n}}}^{{(2)}}",
            to_latex(sp.Float(e2, 12)),
            f"coefficient of {_bk(args)[1]}^2, a NUMBER at the stated values: the sum over m != n of |<m|V|n>|^2/(E_n - E_m) truncated at m = {WELL_SUM_TERMS}; the last doubling of the number of terms changed it by {small_error(tail)}",
        ),
        _row(
            f"E_{{{n}}}",
            f"{to_latex(sp.Float(e0n, 12))} + {_bk(args)[0]}\\left({to_latex(sp.Float(e1n, 12))}\\right) + {_bk(args)[0]}^{{2}}\\left({to_latex(sp.Float(e2, 12))}\\right) + O({_bk(args)[0]}^{{3}})",
            "through second order, at the stated values",
        ),
    ]
    # The displayed examples are individual terms, separate from the truncated
    # sum above. Oscillatory quadrature independently checks the exact integral.
    from scipy.integrate import quad

    def numerical_element(m: int) -> float:
        def potential(x: float) -> float:
            return float(sum(c * x**k for k, c in enumerate(cs)))

        difference = quad(
            potential, 0, big_l, weight="cos", wvar=(m - n) * np.pi / big_l, epsabs=1e-11
        )[0]
        sum_frequency = quad(
            potential, 0, big_l, weight="cos", wvar=(m + n) * np.pi / big_l, epsabs=1e-11
        )[0]
        return float((difference - sum_frequency) / big_l)

    for m in selected:
        exact_element = _simp(model.elem(m, n))
        gap_expr = _simp(e0 - model.energy(m))
        term_expr = _simp(exact_element * sp.conjugate(exact_element) / gap_expr)
        out.rows.extend(
            [
                _row(f"V_{{{m},{n}}}", to_latex(exact_element), "exact integral <m|V|n>"),
                _row(
                    f"E_{{{n}}}^{{(0)}}-E_{{{m}}}^{{(0)}}",
                    to_latex(gap_expr),
                    "signed energy denominator",
                ),
                _row(
                    f"E_{{{n},{m}}}^{{(2)}}",
                    to_latex(term_expr),
                    "individual contribution included in the truncated sum",
                ),
            ]
        )
        numeric_element = numerical_element(m)
        numeric_gap = float(ens(np.array([n]))[0] - ens(np.array([m]))[0])
        symbolic_element = _cnum(exact_element, vals)
        symbolic_gap = _cnum(gap_expr, vals)
        symbolic_term = _cnum(term_expr, vals)
        scale = max(sum(abs(c) * big_l**k for k, c in enumerate(cs)), 1e-300)
        ok = (
            np.isfinite(numeric_element)
            and np.isfinite(numeric_gap)
            and numeric_gap != 0
            and abs(symbolic_element - numeric_element) <= 1e-9 * scale
            and abs(symbolic_gap - numeric_gap) <= 1e-9 * abs(numeric_gap)
            and abs(symbolic_term - numeric_element**2 / numeric_gap)
            <= 1e-9 * scale**2 / abs(numeric_gap)
        )
        out.checks.append(
            FieldToolCheck(
                name=f"state {m}: exact integral, signed gap and contribution checked against oscillatory quadrature",
                passed=bool(ok),
            )
        )
    out.conditions.append(
        "The displayed intermediate levels are examples. The total uses all levels through 4000 and omits the remaining infinite tail. The last doubling is a convergence indicator, not a bound."
    )
    e_arr, vm, index = model.numeric(vals, n)
    from .well_states import projected_states

    basis_levels = np.arange(1, len(e_arr) + 1)
    recurrence_v = np.column_stack(
        [_well_column_numeric(cs, int(k), basis_levels, big_l) for k in basis_levels]
    )
    state_rows, state_checks = projected_states(
        e_arr, recurrence_v, vm.real, index[n], order=args.order or 2
    )
    out.rows += state_rows
    out.checks += state_checks
    out.conditions.append(
        f"Wavefunctions are normalized through order {args.order or 2} in the {len(e_arr)}-state sine projection, "
        "with positive overlap with the unperturbed state. Higher-order energy coefficients from this "
        "projection refer to the finite projection. The second-order energy estimate above uses 4000 terms. "
        "Coefficients multiply the corresponding powers of the bookkeeping parameter."
    )

    out.checks.append(
        FieldToolCheck(
            name=(
                f"partial sums of the second-order series at {marks[0]}, {marks[1]}, {marks[2]}, {marks[3]} terms: "
                f"{', '.join(f'{s:.10g}' for s in sums)}; successive differences {small_error(d1)}, {small_error(d2)}, {small_error(d3)} must fall"
            ),
            passed=bool(trend_ok),
        )
    )
    out.checks += check_nondegenerate(
        e_arr,
        vm,
        index[n],
        (e0n, e1n, e2),
        f"in the sine basis truncated at {WELL_BASIS} states, matrix elements by Gauss-Legendre quadrature",
    )
    out.conditions += [
        *_common_conditions(args),
        "The infinite sum is evaluated numerically; no closed form is claimed.",
        "The second-order term of a potential with a discontinuity or an infinite wall inside the well is not read here (V must be a polynomial in x).",
    ]
    return out


# ---------------------------------------------------------------------------------------------- degenerate


def _degenerate(args: QuantumPerturbationInput) -> Outcome:
    if args.basis != "matrix":
        raise refuse(
            "degenerate_basis_unsupported",
            "the degenerate action takes a finite matrix (the oscillator and the infinite well levels are not degenerate in one dimension)",
            Status.UNSUPPORTED,
        )
    reader = _Reader(args.scalars)
    user = _user_values(args, reader)
    model = _matrix_model(args, reader, False)
    n = _check_level(args, model, MAX_DIM, 1)
    if not (model.labels is not None):
        raise refuse("missing_argument", "a required argument is missing", Status.PARSE_ERROR)
    group = [m for m in model.labels if _is_zero(model.energy(m) - model.energy(n))]
    if len(group) < 2:
        raise refuse(
            "not_degenerate",
            "this level is not degenerate: use the `nondegenerate` action",
            Status.CONDITIONS_NOT_SATISFIED,
        )
    if len(group) > MAX_DEGENERATE:
        raise refuse(
            "degenerate_subspace_too_large",
            f"degenerate subspaces up to dimension {MAX_DEGENERATE} are diagonalised exactly",
            Status.RESOURCE_LIMIT,
        )
    w_mat = sp.Matrix([[_simp(model.elem(a, b)) for b in group] for a in group])
    try:
        eigen = w_mat.eigenvects()
    except (NotImplementedError, sp.PolynomialError):
        raise refuse(
            "eigenvalues_not_closed_form",
            "the eigenvalues of V in the degenerate subspace have no closed form here",
            Status.UNSUPPORTED,
        ) from None
    e_d = _simp(model.energy(n))
    syms = model.symbols | _free(*w_mat)
    vals0 = _sample_sets(syms, user, 1)[0]
    entries: list[tuple[sp.Expr, sp.Matrix]] = []
    for value, mult, vecs in eigen:
        ortho = sp.GramSchmidt(vecs, True) if len(vecs) > 1 else vecs
        for vec in ortho[:mult]:
            norm = sp.sqrt(_simp((vec.H * vec)[0]))
            entries.append((_simp(value), (vec / norm).applyfunc(_simp)))
    if len(entries) != len(group):
        raise refuse(
            "eigenvalues_not_closed_form",
            "the eigenvectors could not be found exactly",
            Status.UNSUPPORTED,
        )
    entries.sort(key=lambda t: float(sp.re(sp.N(t[0].subs(vals0), 20))))
    out = Outcome()
    labels = ", ".join(str(g) for g in group)
    out.rows.append(
        _row(
            "E_D^{(0)}",
            to_latex(e_d),
            f"the degenerate level of the states {labels}",
        )
    )
    out.rows.append(
        _row(
            "W = \\langle i|V|j\\rangle",
            to_latex(w_mat),
            f"V restricted to the degenerate subspace (states {labels})",
        )
    )
    for i, (w, vec) in enumerate(entries, 1):
        comps = [(vec[k], group[k]) for k in range(len(group)) if vec[k] != 0]
        out.rows.append(
            _row(
                f"E^{{(1)}}_{{{i}}}",
                to_latex(w),
                f"first-order correction (coefficient of {_bk(args)[1]})",
            )
        )
        out.rows.append(
            _row(
                f"\\left|\\psi_{{{i}}}^{{(0)}}\\right\\rangle",
                _state_latex(comps),
                "the good zeroth-order state of this branch",
            )
        )
    values_w = [sp.re(w) for w, _ in entries]
    distinct = len({str(sp.simplify(x)) for x in values_w}) == len(values_w)
    if not distinct:
        out.conditions.append(
            "Some first-order corrections coincide: the degeneracy is not fully lifted at first order, and the good basis within that eigenspace is not unique."
        )
    # checks
    sets = _sample_sets(syms | _free(*values_w), user)
    for vals in sets:
        e, vm, index = model.numeric(vals, n)
        ws = [float(sp.re(sp.N(w.subs(vals), 30))) for w, _ in entries]
        pos_group = np.array([index[g] for g in group])
        tag = f"at the sample point {_point_text(vals)}" if not user else "at the stated values"
        out.checks += check_degenerate(e, vm, pos_group, ws, tag)
        resid = 0.0
        vsub = vm[np.ix_(pos_group, pos_group)]
        for w, vec in entries:
            vv = np.array([_cnum(c, vals) for c in vec])
            resid = max(
                resid, float(np.linalg.norm(vsub @ vv - float(sp.re(sp.N(w.subs(vals), 30))) * vv))
            )
            resid = max(resid, abs(float(np.linalg.norm(vv)) - 1.0))
        out.checks.append(
            FieldToolCheck(
                name=f"{tag}: each good state is a unit eigenvector of V in the degenerate subspace (numerical residual {small_error(resid)})",
                passed=resid < 1e-9,
            )
        )
    out.conditions += [
        *_common_conditions(args),
        "Degenerate perturbation theory: the zeroth-order states are the eigenvectors of V in the degenerate subspace; the first-order energies are its eigenvalues.",
    ]
    return out


# ---------------------------------------------------------------------------------------------- time dependent


def first_order_amplitude(
    vfi: sp.Expr, omega_fi: sp.Expr, duration: sp.Expr, hbar: sp.Expr = HBAR
) -> sp.Expr:
    """c_f(T) = (1/(i hbar)) int_0^T V_fi(t) exp(i omega_fi t) dt."""
    integrand = vfi * sp.exp(sp.I * omega_fi * TSYM)
    value = sp.integrate(sp.expand(integrand), (TSYM, 0, duration), conds="none")
    return sp.simplify(value / (sp.I * hbar))


def check_transition(
    h0: np.ndarray,
    vfun: Callable[[float], np.ndarray],
    ti: int,
    tf: int,
    duration: float,
    hbar: float,
    amplitude: complex,
    tag: str,
) -> list[FieldToolCheck]:
    """|c_f|^2 against the numerical solution of i hbar dpsi/dt = (H0 + eps V(t)) psi at two weak couplings."""
    from scipy.integrate import solve_ivp

    times = np.linspace(0.0, duration, 41)
    vmax = max(float(np.max(np.abs(vfun(float(t))))) for t in times)
    if vmax <= 0:
        return [FieldToolCheck(name=f"{tag}: V(t) is zero", passed=False)]
    eps1 = 0.04 * hbar / (vmax * duration)
    p1 = abs(amplitude) ** 2
    d = len(h0)

    def exact(eps: float) -> float:
        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            return np.asarray(-1j / hbar * ((h0 + eps * vfun(t)) @ y))

        y0 = np.zeros(d, dtype=complex)
        y0[ti] = 1.0
        sol = solve_ivp(rhs, (0.0, duration), y0, method="DOP853", rtol=1e-11, atol=1e-13)
        return float(abs(sol.y[tf, -1]) ** 2)

    pe1, pe2 = exact(eps1), exact(eps1 / 2)
    x1 = eps1 * vmax * duration / hbar
    if p1 > 0:
        err1 = abs(pe1 - eps1**2 * p1) / (eps1**2 * p1)
        err2 = abs(pe2 - (eps1 / 2) ** 2 * p1) / ((eps1 / 2) ** 2 * p1)
        ratio = err2 / err1 if err1 > 1e-9 else 0.25
        ok = err1 <= 0.2 and (err1 <= 1e-9 or 0.12 <= ratio <= 0.45)
        text = (
            f"relative error of |c_f|^2 against the numerical solution of the full Schroedinger equation: {small_error(err1)} at coupling "
            f"{eps1:.3g} and {small_error(err2)} at half of it (ratio {ratio:.2f}, expected 0.25 because the error is second order in the coupling)"
        )
    else:
        ok = pe1 <= 0.05 * x1**2 and pe2 <= 0.05 * (x1 / 2) ** 2
        text = (
            f"the first-order probability is zero and the numerical solution gives {small_error(pe1)} and {small_error(pe2)} at the two couplings, "
            "second order in the coupling or smaller"
        )
    return [FieldToolCheck(name=f"{tag}: {text}", passed=bool(ok))]


def _time_dependent(args: QuantumPerturbationInput) -> Outcome:
    if args.basis == "square_well":
        raise refuse(
            "time_dependent_basis",
            "the time-dependent action takes a finite matrix or the oscillator basis",
            Status.UNSUPPORTED,
        )
    _need(args, "initial", "final", "duration", "values")
    if not (args.initial is not None and args.final is not None and args.duration):
        raise refuse("missing_argument", "a required argument is missing", Status.PARSE_ERROR)
    reader = _Reader(args.scalars, ("t",))
    user = _user_values(args, reader)
    time_free = _Reader(args.scalars, ())
    duration = time_free.read(args.duration)
    if args.basis == "matrix":
        model = _matrix_model(args, reader, True)
        env: sp.Expr = sp.S.One
    else:
        _need(args, "envelope")
        if not (args.envelope):
            raise refuse("missing_argument", "a required argument is missing", Status.PARSE_ERROR)
        model = _oscillator_model(args, reader)
        env = reader.read(args.envelope)
    if model.labels is not None and not {args.initial, args.final} <= set(model.labels):
        raise refuse("level_range", "the levels are not rows of H0", Status.PARSE_ERROR)
    if args.basis == "oscillator" and not (
        0 <= args.initial <= MAX_OSC_LEVEL and 0 <= args.final <= MAX_OSC_LEVEL
    ):
        raise refuse(
            "level_range", f"oscillator levels run from 0 to {MAX_OSC_LEVEL}", Status.RESOURCE_LIMIT
        )
    if args.initial == args.final:
        raise refuse(
            "same_level",
            "a transition needs two different levels (the first-order amplitude of staying is not a transition probability)",
            Status.CONDITIONS_NOT_SATISFIED,
        )
    i, f = args.initial, args.final
    omega_fi = _simp((model.energy(f) - model.energy(i)) / HBAR)
    vfi = _simp(model.elem(f, i) * env)
    symbols = model.symbols | _free(vfi, duration, omega_fi) - {TSYM}
    missing = sorted(s.name for s in symbols if s not in user)
    if missing:
        raise refuse(
            "missing_argument",
            "the transition is checked by solving the Schroedinger equation numerically: supply `values` for "
            + ", ".join(missing),
            Status.PARSE_ERROR,
        )
    amp = first_order_amplitude(vfi, omega_fi, duration)
    if amp.has(sp.Integral) or amp.has(sp.Piecewise):
        raise refuse(
            "integral_not_closed_form",
            "the time integral has no closed form here",
            Status.UNSUPPORTED,
        )
    amp_value = _cnum(amp, user)
    generic_note = ""
    if not np.isfinite(amp_value.real) or not np.isfinite(amp_value.imag):
        amp = first_order_amplitude(
            vfi.subs(user), omega_fi.subs(user), duration.subs(user), HBAR.subs(user)
        )
        amp_value = _cnum(amp, user)
        generic_note = "the closed form is written at the stated values because the general one is singular there (resonance)"
    prob = _simp(amp * sp.conjugate(amp)) if not amp.free_symbols - {HBAR} or True else amp
    prob_value = abs(amp_value) ** 2
    out = Outcome()
    out.rows += [
        _row("\\omega_{fi}", to_latex(omega_fi), "(E_f - E_i)/hbar"),
        _row(f"V_{{fi}}(t) = \\langle {f}|V(t)|{i}\\rangle", to_latex(vfi), None),
        _row(
            f"c_{{{f}}}^{{(1)}}(T)",
            to_latex(amp),
            "first order in the coupling: (1/(i hbar)) integral from 0 to T of V_fi(t) exp(i omega_fi t) dt"
            + (f"; {generic_note}" if generic_note else ""),
        ),
        _row(
            f"P_{{{i}\\to {f}}}(T) = \\left|c_{{{f}}}^{{(1)}}\\right|^{{2}}",
            to_latex(prob),
            f"numerical value {prob_value:.8g} at the stated values; first order, so valid only while it is small",
        ),
    ]
    vals = dict(user)
    d_pos = 0
    e_arr, _vm, index = model.numeric({**vals}, max(i, f))
    h0 = np.diag(e_arr).astype(complex)
    size = len(e_arr)
    if args.basis == "matrix":
        lamb = {
            (a, b): sp.lambdify(TSYM, model.elem(a + 1, b + 1).subs(vals), "numpy")
            for a in range(size)
            for b in range(size)
        }

        def vfun(t: float) -> np.ndarray:
            m = np.zeros((size, size), dtype=complex)
            for (a, b), fn in lamb.items():
                m[a, b] = complex(fn(t))
            return m

    else:
        vstatic = model.numeric(vals, max(i, f))[1]
        env_fn = sp.lambdify(TSYM, env.subs(vals), "numpy")

        def vfun(t: float) -> np.ndarray:
            return complex(env_fn(t)) * vstatic

    del d_pos
    tag = "at the stated values" + (
        f" in a truncated basis of {size} states" if args.basis == "oscillator" else ""
    )
    out.checks += check_transition(
        h0,
        vfun,
        index[i],
        index[f],
        float(sp.N(duration.subs(vals))),
        float(sp.N(HBAR.subs(vals))),
        amp_value,
        tag,
    )
    out.conditions += [
        "First-order time-dependent perturbation theory (Dirac): the system starts in |i> at t = 0 and the amplitude is accurate to first order in the coupling; it is a small-coupling statement, not a probability for strong or long-lasting perturbations.",
        "The check is numerical: the full Schroedinger equation integrated at tight tolerance at two weak couplings; it is evidence, not a proof.",
        "Fermi's golden rule (a rate into a continuum) is not offered: no independent check was built for it.",
    ]
    return out


# ---------------------------------------------------------------------------------------------- entry point

ACTIONS: dict[str, Callable[[QuantumPerturbationInput], Outcome]] = {
    "nondegenerate": _nondegenerate,
    "degenerate": _degenerate,
    "time_dependent": _time_dependent,
}


def quantum_perturbation(
    request: QuantumPerturbationInput, limits: Limits | None = None
) -> FieldToolReport:
    del limits
    try:
        if (request.delta_position is not None or request.delta_strength is not None) and (
            request.action != "nondegenerate" or request.basis != "square_well"
        ):
            raise refuse(
                "delta_basis",
                "A point interaction requires the nondegenerate one-dimensional square well.",
                Status.UNSUPPORTED,
            )
        if request.order is not None and request.action != "nondegenerate":
            raise refuse(
                "order_unsupported",
                "Explicit expansion order requires a nondegenerate level. Degenerate splitting and time-dependent transitions are first order only.",
                Status.UNSUPPORTED,
            )
        if request.intermediate_levels is not None and (
            request.basis != "square_well" or request.action != "nondegenerate"
        ):
            raise refuse(
                "intermediate_levels_unsupported",
                "intermediate_levels is supported only for nondegenerate square wells",
                Status.UNSUPPORTED,
            )
        outcome = ACTIONS[request.action](request)
    except Refusal as exc:
        return FieldToolReport(status=exc.status, message=exc.message, diagnostic=exc.diagnostic)
    except LimitError as exc:
        return FieldToolReport(status=Status.RESOURCE_LIMIT, message=str(exc))
    except MinervaMathError as exc:
        return FieldToolReport(
            status=Status.PARSE_ERROR, message=str(exc), diagnostic=exception_diagnostic(exc)
        )
    except np.linalg.LinAlgError:
        return FieldToolReport(
            status=Status.NOT_VERIFIED, message="The numerical check could not be completed."
        )
    failed = [c for c in outcome.checks if not c.passed]
    if failed or not outcome.checks:
        return FieldToolReport(
            status=Status.NOT_VERIFIED,
            message="A candidate was produced but an independent check did not pass, so nothing is shown.",
            checks=outcome.checks,
        )
    return FieldToolReport(
        status=Status.OK,
        message="Computed and numerically checked against the exact spectrum or the full Schroedinger equation.",
        rows=outcome.rows,
        checks=outcome.checks,
        conditions=outcome.conditions,
    )


def op_quantum_perturbation(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        request = QuantumPerturbationInput.model_validate(payload.get("input", payload))
    except ValidationError:
        return FieldToolReport(
            status=Status.PARSE_ERROR,
            message="The request does not match the quantum_perturbation arguments (check the action and the field names).",
        ).model_dump(mode="json")
    return quantum_perturbation(request).model_dump(mode="json")
