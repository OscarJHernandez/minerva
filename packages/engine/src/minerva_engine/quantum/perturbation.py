"""The ``quantum_perturbation`` tool: Rayleigh-Schroedinger and first-order time-dependent perturbation theory.

H = H0 + lambda V. The unperturbed problem is given in an eigenbasis of H0: a finite matrix (diagonal H0, any
Hermitian V, at most 12 states), the harmonic oscillator number states (V a polynomial in x, p, a, a^dagger),
or the infinite square well (V a polynomial in x). Candidates come from the textbook closed forms; they are shown
only if the exact eigenpairs of H0 + lambda V at small lambda agree: double-precision diagonalisation for the first
two orders and a high-precision solution at couplings near 1e-12 for every order (``finite_coupling.py``). With
``claims`` the user's own coefficients are compared and the right ones are withheld. See ``docs/quantum.md``.

Actions:
    nondegenerate  Energy and state of a non-degenerate level through order 1 to 4.
    degenerate     Splitting of a degenerate level of a matrix through order 1 to 4, also when the degeneracy is
                   lifted only at second or higher order (``degenerate.py``).
    terms          One order laid out: the sum over intermediate states with numerators and signed denominators
                   (``order_terms.py``).
    time_dependent first-order transition amplitude and probability for a user V(t), compared with the numerical
                   solution of the Schroedinger equation at weak coupling.
Fermi's golden rule is not offered: no robust independent check was built for it (see the doc).
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

import mpmath as mp
import numpy as np
import sympy as sp
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)
from scipy import sparse

from ..errors import LimitError, MinervaMathError, ParseError
from ..field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from ..latexprint import to_latex
from ..models import Limits, Status
from ..notation.names import read_command_name
from ..notation.refusals import exception_diagnostic, without_format_hint
from ..report_numbers import small_error
from ..textparse import parse_text
from .claims import Reference, claim_order, compare
from .common import (
    HBAR,
    Outcome,
    Poly,
    Refusal,
    degree,
    normal_order,
    plain_letters,
    poly_equal,
    read_operator,
    refuse,
    scalar_symbols,
)
from .ladder import apply_ladder, x_p_in_ladder
from .oscillator2d import State, build, coordinates, is_two_dimensional, name_states, numbering

Text = Annotated[str, Field(min_length=1, max_length=300)]


def _bare_name(name: Any) -> Any:
    """`ω` and `\\omega` name the scalar `omega`."""
    return (read_command_name(name) or name) if isinstance(name, str) else name


Name = Annotated[str, BeforeValidator(_bare_name), Field(pattern=r"^[A-Za-z][A-Za-z0-9]{0,15}$")]

MAX_DIM = 12
MAX_GENERATED = 24  # states of the two-dimensional oscillator, which the tool lists itself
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

    action: Literal["nondegenerate", "degenerate", "terms", "time_dependent"]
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
    order: Literal[1, 2, 3, 4] | None = Field(
        default=None,
        description="Highest order, 1 to 4 (default: 2 for nondegenerate, 1 for degenerate). For action terms: the one order to lay out.",
    )
    normalization: Literal["unit", "intermediate"] | None = Field(
        default=None,
        description="States: unit norm (default) or intermediate normalization <n|psi> = 1. The energies are the same.",
    )
    component: int | None = Field(
        default=None,
        description="action terms: lay out the state coefficient of this basis level instead of the energy.",
    )
    claims: dict[Annotated[str, Field(pattern=r"^(?:E[1-4]|c[1-4]_\d{1,4})$")], Text] | None = (
        Field(
            default=None,
            max_length=12,
            description="The USER's own coefficients to check: E2, E4, or c3_2 (order 3, basis level 2), plain text. For degenerate, E2 lists the branches separated by commas. The verdict never shows the right value.",
        )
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
        description="oscillator: V as a polynomial in x, p, a, a^dagger, or in x and y for the 2D isotropic oscillator (level = n_x + n_y); square_well: V(x), a polynomial in x",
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

    @field_validator("values", mode="before")
    @classmethod
    def _one_spelling(cls, values: Any) -> Any:
        if isinstance(values, dict) and len({_bare_name(k) for k in values}) < len(values):
            raise ValueError("two keys are spellings of one scalar")
        return values

    @field_validator("claims", mode="before")
    @classmethod
    def _claim_names(cls, claims: Any) -> Any:
        for name in claims if isinstance(claims, dict) else ():
            order = re.match(r"^[Ec](\d+)", str(name))
            if order is not None and not 1 <= int(order[1]) <= 4:
                raise ValueError(
                    "coefficients of orders 1 to 4 can be checked (E1 to E4, c1_m to c4_m); no other order is computed"
                )
        return claims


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


def implicit_coupling() -> Refusal:
    return refuse(
        "implicit_coupling",
        "the coupling lambda is implicit (H = H0 + lambda V): send V alone, for example x^4 for lambda x^4, "
        "or declare lambda in `scalars` if V has a parameter of that name",
        Status.PARSE_ERROR,
        symbols=["lambda"],
    )


class _Reader:
    def __init__(
        self, names: list[str], extra_real: tuple[str, ...] = (), operators: bool = True
    ) -> None:
        # Without operators in the entries (a matrix) the user's own `a` is only a letter.
        self.scalars = scalar_symbols(names, frozenset() if operators else frozenset({"a"}))
        self.assumptions: dict[str, list[str]] = {n: ["positive"] for n in names}
        self.assumptions["hbar"] = ["positive"]
        for r in extra_real:
            self.assumptions[r] = ["real"]
        self.allowed = {s.name for s in self.scalars.values()} | {"hbar"} | set(extra_real)

    def read(self, text: str) -> sp.Expr:
        try:
            expr = parse_text(plain_letters(text), self.assumptions)
        except MinervaMathError as error:
            exc = without_format_hint(error) if isinstance(error, ParseError) else error
            raise refuse(
                "unreadable_entry",
                f"an entry could not be read ({exc}); write plain text, with I for the imaginary unit",
                Status.PARSE_ERROR,
            ) from None
        extra = {s.name for s in expr.free_symbols} - self.allowed
        if "lambda" in extra:
            raise implicit_coupling()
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


def scalar_set(reader: _Reader) -> set[sp.Symbol]:
    return {HBAR, *reader.scalars.values()}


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


def _mpnum(expr: sp.Expr, values: dict[sp.Symbol, sp.Expr]) -> Any:
    """The value in high precision (the caller sets the working precision)."""
    re, im = sp.N(sp.sympify(expr).subs(values), 150).as_real_imag()
    real, imag = mp.mpf(str(re)), mp.mpf(str(im))
    return mp.mpc(real, imag) if imag != 0 else real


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
    # High-precision H0 and V on every state the level reaches through the given order (values, level, order).
    precise: (
        Callable[
            [dict[sp.Symbol, sp.Expr], int, int], tuple[list[Any], list[list[Any]], dict[int, int]]
        ]
        | None
    ) = None


def _matrix_model(args: QuantumPerturbationInput, reader: _Reader, time_dependent: bool) -> Model:
    _need(args, "h0", "v")
    if not (args.h0 is not None and args.v is not None):
        raise refuse("missing_argument", "a required argument is missing", Status.PARSE_ERROR)
    d = len(args.h0)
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

    def precise(
        vals: dict[sp.Symbol, sp.Expr], _n: int, _order: int
    ) -> tuple[list[Any], list[list[Any]], dict[int, int]]:
        return (
            [_mpnum(x, vals).real for x in energies],
            [[_mpnum(c, vals) for c in row] for row in v],
            {k: k - 1 for k in range(1, d + 1)},
        )

    return Model(
        "matrix",
        list(range(1, d + 1)),
        lambda k: energies[k - 1],
        elem,
        coupled,
        numeric,
        _free(*energies, *(e for row in v for e in row)) - {TSYM},
        precise=precise,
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
    if "lambda" not in reader.scalars and re.search(
        r"(?<![A-Za-z])lambda(?![A-Za-z])", plain_letters(args.potential)
    ):
        raise implicit_coupling()
    reading = read_operator(args.potential, "boson", reader.scalars, xp=x_p_in_ladder(mass, omega))
    poly = reading.poly
    if not poly:
        raise refuse("zero_perturbation", "the perturbation is zero", Status.UNSUPPORTED)
    # A lowering operator annihilates the vacuum. Checking just that column
    # misses its nonzero adjoint, even when every energy correction vanishes.
    if reading.indices - {"1"}:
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

    def precise(
        vals: dict[sp.Symbol, sp.Expr], n: int, order: int
    ) -> tuple[list[Any], list[list[Any]], dict[int, int]]:
        # The state of order r reaches n + r deg, so this finite matrix has the same coefficients through `order`.
        size = n + order * deg + 1
        w = _mpnum(HBAR * omega, vals).real
        roots = [mp.sqrt(k) for k in range(size + deg + 1)]
        words = [(word, _mpnum(coef, vals)) for word, coef in poly.items()]
        rows = [[mp.mpf(0)] * size for _ in range(size)]
        for column in range(size):
            for word, coef in words:
                level, amplitude = column, coef
                for g in reversed(word):
                    if g == "a:1":
                        if level == 0:
                            amplitude = None
                            break
                        amplitude, level = amplitude * roots[level], level - 1
                    else:
                        level += 1
                        amplitude = amplitude * roots[level]
                if amplitude is not None and level < size:
                    rows[level][column] += amplitude
        return [w * (k + mp.mpf(1) / 2) for k in range(size)], rows, {k: k for k in range(size)}

    return Model(
        "oscillator",
        None,
        energy,
        elem,
        coupled,
        numeric,
        _free(mass, omega, *poly.values(), HBAR),
        lambda n: [(m, n) for m in coupled(n)],
        precise,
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
    # H0 = 0 (a bare degenerate multiplet) has no scale of its own: V sets it.
    scale_e = max(float(np.max(np.abs(e))), unit * vnorm)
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
        # The extrapolation leaves about 8 h^3 E4: this leg finds gross errors, `degenerate.check` the small ones.
        + 3e-5 * vnorm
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
    # Digits below the tolerance are extrapolation error and differ between machines: a passing check leaves them out.
    places = max(0, int(-np.log10(np.max(tol)))) if ok1 and np.max(tol) > 0 else 8
    est, want = np.round(est, places) + 0.0, np.round(want, places) + 0.0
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
    if model.labels is not None and n not in model.labels:
        raise refuse(
            "level_range",
            f"H0 has {len(model.labels)} rows: `level` is a row number from 1 to {len(model.labels)}",
            Status.PARSE_ERROR,
            field="level",
        )
    if n < lo or n > cap:
        raise refuse(
            "level_range", f"the level must be between {lo} and {cap} here", Status.RESOURCE_LIMIT
        )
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
ORDINALS = {1: "first", 2: "second", 3: "third", 4: "fourth"}


def _fast(expr: sp.Expr, oscillator: bool) -> sp.Expr:
    """A cheap normal form for the recursion. `_simp` is left to what is displayed."""
    expr = sp.expand(expr)
    if oscillator or expr.is_Rational:
        return expr
    if not expr.free_symbols:
        return _simp(expr)
    try:
        return sp.cancel(sp.together(expr))
    except (sp.PolynomialError, NotImplementedError):
        return expr


def level_series(
    model: Model, n: int, order: int
) -> tuple[list[sp.Expr], list[Ket], dict[int, list[tuple[int, sp.Expr]]], dict[int, sp.Expr]]:
    """E^(0..order) and the unit-norm kets of orders 0..order (real positive overlap with |n>).

    Also the two-step paths and the energy subtraction of each second-order coefficient.
    """

    def fast(expr: sp.Expr) -> sp.Expr:
        return _fast(expr, model.kind == "oscillator")

    energies = [model.energy(n)]
    states: list[Ket] = [{n: sp.S.One}]
    paths: dict[int, list[tuple[int, sp.Expr]]] = {}
    subtractions: dict[int, sp.Expr] = {}
    for r in range(1, order + 1):
        previous = states[-1]
        applied: Ket = {}
        for m, a in previous.items():
            for k in [m, *model.coupled(m)]:
                element = model.elem(k, m)
                if element != 0:
                    term = element * a
                    applied[k] = applied.get(k, sp.S.Zero) + term
                    if r == 2 and k != n:
                        paths.setdefault(k, []).append((m, term))
        # Projection on n. The overlaps <n|u_s> are the lower-order normalization corrections.
        energies.append(
            fast(
                applied.get(n, sp.S.Zero)
                - sum(
                    (energies[j] * states[r - j].get(n, sp.S.Zero) for j in range(1, r)), sp.S.Zero
                )
            )
        )
        parallel = fast(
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
        state: Ket = {n: parallel} if parallel != 0 else {}
        for k in sorted(set(applied).union(*(s.keys() for s in states)) - {n}):
            gap = energies[0] - model.energy(k)
            subtraction = sum(
                (energies[j] * states[r - j].get(k, sp.S.Zero) for j in range(1, r)), sp.S.Zero
            )
            if r == 2 and subtraction != 0:
                subtractions[k] = fast(-subtraction / fast(gap))
            coef = fast((applied.get(k, sp.S.Zero) - subtraction) / fast(gap))
            if coef != 0:
                state[k] = coef
        states.append(state)
    return energies, states, paths, subtractions


def intermediate_kets(states: list[Ket], n: int, oscillator: bool) -> list[Ket]:
    """The same state with <n|psi> = 1: the unit-norm series divided by its own component along |n>."""
    out: list[Ket] = [{n: sp.S.One}]
    for r in range(1, len(states)):
        ket: Ket = {}
        for k in set().union(*(s.keys() for s in states[: r + 1])) - {n}:
            value = _fast(
                states[r].get(k, sp.S.Zero)
                - sum(
                    (
                        states[j].get(n, sp.S.Zero) * out[r - j].get(k, sp.S.Zero)
                        for j in range(1, r)
                    ),
                    sp.S.Zero,
                ),
                oscillator,
            )
            if value != 0:
                ket[k] = value
        out.append(ket)
    return out


def _state_rows(
    n: int,
    states: list[Ket],
    paths: dict[int, list[tuple[int, sp.Expr]]],
    subtractions: dict[int, sp.Expr],
    model: Model,
    unit: bool,
) -> list[FieldToolRow]:
    rows: list[FieldToolRow] = []
    for r in range(2, len(states)):
        if r == 2:
            for k in sorted(set(paths) | set(subtractions)):
                gap = model.energy(n) - model.energy(k)
                rows += [
                    _row(
                        rf"c_{{{k}\leftarrow {m}\leftarrow {n}}}^{{(2)}}",
                        to_latex(_simp(term / gap)),
                        "V_km times first-order coefficient at m divided by the signed gap to k",
                    )
                    for m, term in paths.get(k, [])
                ]
                if k in subtractions:
                    rows.append(
                        _row(
                            rf"c_{{{k},E}}^{{(2)}}",
                            to_latex(_simp(subtractions[k])),
                            "energy subtraction at k",
                        )
                    )
        shown = [(_simp(a), k) for k, a in sorted(states[r].items())]
        if unit:
            rows.append(
                _row(
                    rf"c_{{{n}}}^{{({r})}}",
                    to_latex(_simp(states[r].get(n, sp.S.Zero))),
                    "component along the reference ket fixed by unit normalization",
                )
            )
        rows.append(
            _row(
                rf"\left|{n}^{{({r})}}\right\rangle",
                _state_latex([(a, k) for a, k in shown if a != 0]),
                f"order {r} wavefunction coefficient in the unperturbed eigenbasis",
            )
        )
    return rows


def precise_checks(
    model: Model,
    n: int,
    energies: list[sp.Expr],
    states: list[Ket],
    vals: dict[sp.Symbol, sp.Expr],
    scales: tuple[float, float],
    tag: str,
) -> list[FieldToolCheck]:
    """Every coefficient through the requested order against the exact eigenpair at couplings near 1e-12."""
    from .finite_coupling import DIGITS, close, rayleigh_agrees, solve_levels

    order = len(energies) - 1
    gap, vnorm = scales
    name = f"{tag}: exact eigenpair at {order + 2} couplings of relative size 1e-12, solved to 130 digits"
    if model.precise is None or gap <= 0 or vnorm <= 0:
        return [FieldToolCheck(name=name, passed=False)]
    with mp.workdps(DIGITS):
        e, v, index = model.precise(vals, n, order)
        exact = solve_levels(e, v, index[n], order, gap, vnorm)
        if exact is None:
            return [FieldToolCheck(name=name, passed=False)]
        wanted_e = [_mpnum(x, vals) for x in energies]
        wanted = [[mp.mpf(0)] * len(e) for _ in states]
        for r, state in enumerate(states):
            for k, a in state.items():
                wanted[r][index[k]] = _mpnum(a, vals)
        ratio = mp.mpf(vnorm) / gap
        ok_energy = all(
            close(exact.energies[r - 1], wanted_e[r], gap * ratio**r) for r in range(1, order + 1)
        )
        ok_state = all(
            close(a, b, ratio**r)
            for r in range(1, order + 1)
            for a, b in zip(exact.state[r - 1], wanted[r], strict=True)
        )
        checks = [
            FieldToolCheck(
                name=f"{name}: energy coefficients of orders 1 to {order}", passed=ok_energy
            ),
            FieldToolCheck(
                name=f"{name}: every normalized state coefficient of orders 1 to {order}, zeros included",
                passed=ok_state,
            ),
        ]
        if order >= 3:
            half = (order - 1) // 2
            checks.append(
                FieldToolCheck(
                    name=f"{tag}: 2n+1 theorem, the Rayleigh quotient of the state through order {half} gives the energy through order {2 * half + 1}",
                    passed=rayleigh_agrees(
                        e, v, index[n], [mp.re(x) for x in wanted_e], wanted[: half + 1], gap, vnorm
                    ),
                )
            )
        return checks


STATE_DIGITS = 60
STATE_TOLERANCE = 1e-30


def _state_checks(
    energies: list[sp.Expr],
    states: list[Ket],
    e: Any,
    v: Any,
    index: dict[int, int],
    pos: int,
    vals: dict[sp.Symbol, sp.Expr],
    tag: str,
) -> list[FieldToolCheck]:
    """Independently multiply the numerical H and vector series, including zero components.

    Each component of the residual is measured against the sum of the absolute values of the products that cancel
    in it, at 60 digits: a component that is exactly zero by cancellation has no size of its own to compare with.
    """
    size = range(len(e))
    checks = []
    with mp.workdps(STATE_DIGITS):
        vectors = [{index[k]: _mpnum(a, vals) for k, a in state.items()} for state in states]
        numbers = [_mpnum(x, vals) for x in energies]
        for r in range(1, len(states)):
            now, before = vectors[r], vectors[r - 1]
            passed = True
            for i in size:
                pieces = [(e[i] - e[pos]) * now.get(i, 0)]
                pieces += [v[i][j] * a for j, a in before.items()]
                pieces += [-numbers[j] * vectors[r - j].get(i, 0) for j in range(1, r + 1)]
                passed = passed and _cancels(pieces)
            overlaps = [
                mp.conj(a) * vectors[r - j].get(k, 0)
                for j in range(r + 1)
                for k, a in vectors[j].items()
            ]
            norm = mp.fsum(abs(x) for x in overlaps)
            imaginary = abs(mp.im(now.get(pos, 0)))
            checks.append(
                FieldToolCheck(
                    name=f"{tag}: order {r} Schroedinger equation, unit norm and real overlap",
                    passed=bool(
                        passed and _cancels(overlaps) and imaginary <= STATE_TOLERANCE * norm
                    ),
                )
            )
    return checks


def _cancels(terms: list[Any]) -> bool:
    """The terms sum to zero, up to round-off of the terms themselves."""
    size = mp.fsum(abs(x) for x in terms)
    return bool(mp.isfinite(size) and abs(mp.fsum(terms)) <= STATE_TOLERANCE * size)


def _nondegenerate(args: QuantumPerturbationInput) -> Outcome:
    reader = _Reader(args.scalars, operators=args.basis != "matrix")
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
    order = args.order or 2
    oscillator = args.basis == "oscillator"
    raw, states, paths, subtractions = level_series(model, n, order)
    energies = [_simp(x) for x in raw]
    e0, e1 = energies[0], energies[1]
    amps = {m: _simp(model.elem(m, n)) for m in others}
    unit = args.normalization != "intermediate"
    shown = states if unit else intermediate_kets(states, n, oscillator)
    state1 = [(_simp(a), m) for m, a in shown[1].items()]
    bk, bw = _bk(args)
    out.rows += [
        _row(f"E_{{{n}}}^{{(0)}}", to_latex(e0), "the unperturbed energy"),
        _row(
            f"E_{{{n}}}^{{(1)}}",
            to_latex(e1),
            f"coefficient of {bw}: <n|V|n>",
        ),
    ]
    if order >= 2:
        out.rows.append(
            _row(
                f"E_{{{n}}}^{{(2)}}",
                to_latex(energies[2]),
                f"coefficient of {bw}^2: sum over m != n of |<m|V|n>|^2 / (E_n - E_m)"
                + (" (the sum is zero)" if energies[2] == 0 else ""),
            )
        )
    out.rows += [
        _row(
            f"E_{{{n}}}^{{({r})}}",
            to_latex(energies[r]),
            f"coefficient of {bw}^{r} (action terms with order={r} lays out the sum)",
        )
        for r in range(3, order + 1)
    ]
    out.rows += [
        _row(
            f"E_{{{n}}}",
            to_latex(e0)
            + "".join(
                f" + {bk}{f'^{{{r}}}' if r > 1 else ''}\\left({to_latex(energies[r])}\\right)"
                for r in range(1, order + 1)
            )
            + f" + O({bk}^{{{order + 1}}})",
            f"through {ORDINALS[order]} order",
        ),
        _row(
            f"\\left|{n}^{{(1)}}\\right\\rangle",
            _state_latex(state1),
            f"coefficient of {bw}, with <n|n^(1)> = 0 "
            + (
                "(unit norm, real positive reference overlap)"
                if unit
                else "(intermediate normalization, <n|psi> = 1)"
            ),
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
        if order >= 2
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
    out.rows += _state_rows(n, shown, paths, subtractions, model, unit)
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
        trunc = f" in a truncated basis of {len(e)} states" if args.basis == "oscillator" else ""
        tag = (
            f"at the sample point {_point_text(vals)}" + trunc
            if vals and not user
            else "at the stated values" + trunc
        )
        if order >= 2:
            low = [float(sp.re(sp.N(x.subs(vals), 30))) for x in energies[:3]]
            out.checks += check_nondegenerate(e, vm, pos, (low[0], low[1], low[2]), tag)
        if model.precise is not None:  # `precise_checks` fails a model without one
            with mp.workdps(STATE_DIGITS):
                fine_e, fine_v, fine = model.precise(vals, n, order)
            out.checks += _state_checks(energies, states, fine_e, fine_v, fine, fine[n], vals, tag)
        out.checks += precise_checks(model, n, energies, states, vals, _scales(e, vm, pos), tag)
        out.checks += _term_checks(terms, e, vm, index, pos, vals, tag)
        done += 1
    if done < len(sets):
        out.checks.append(
            FieldToolCheck(
                name="No numerically resolvable nondegenerate gap at the required sample values",
                passed=False,
            )
        )
    kets = {True: states, False: intermediate_kets(states, n, oscillator)}
    out.detail = {"model": model, "energies": energies, "states": shown, "sets": sets}

    def state(r: int, level: int, unit_norm: bool) -> Any:
        if model.labels is not None and level not in model.labels:
            raise refuse(
                "claim_level",
                "a claimed state coefficient names a level that is not a row of H0",
                Status.PARSE_ERROR,
            )
        return kets[unit_norm][r].get(level, sp.S.Zero)

    out.reference = Reference(n, {r: [energies[r]] for r in range(1, order + 1)}, state, sets, user)
    out.conditions += _common_conditions(args)
    out.conditions.append(
        "States have unit norm and a real positive overlap with the unperturbed state."
        if unit
        else "States use intermediate normalization: the component along the unperturbed state is exactly 1 and the norm is not 1."
    )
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
        "The check is numerical (the exact eigenproblem at small couplings), never a proof.",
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
            args.normalization != "intermediate",
            _sample_sets(scalar_set(reader), user),
            user,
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
    order = args.order or 2
    unit = args.normalization != "intermediate"
    bk, bw = _bk(args)
    e_arr, vm, index = model.numeric(vals, n)
    from .well_states import project, projected_states

    basis_levels = np.arange(1, len(e_arr) + 1)
    recurrence_v = np.column_stack(
        [_well_column_numeric(cs, int(k), basis_levels, big_l) for k in basis_levels]
    )
    projection = project(e_arr, recurrence_v, index[n], order)
    if HBAR not in user:
        out.conditions.append("The numerical square-well estimates use units with hbar = 1.")
    e0n = float(sp.N(e0.subs(vals), 30))
    e1n = float(sp.N(e1.subs(vals), 30))
    out.rows += [
        _row(f"E_{{{n}}}^{{(0)}}", to_latex(_simp(e0)), "the unperturbed energy"),
        _row(
            f"E_{{{n}}}^{{(1)}}",
            to_latex(e1),
            f"coefficient of {bw}: <n|V|n>, an exact integral",
        ),
    ]
    if order >= 2:
        out.rows.append(
            _row(
                f"E_{{{n}}}^{{(2)}}",
                to_latex(sp.Float(e2, 12)),
                f"coefficient of {bw}^2, a NUMBER at the stated values: the sum over m != n of |<m|V|n>|^2/(E_n - E_m) truncated at m = {WELL_SUM_TERMS}; the last doubling of the number of terms changed it by {small_error(tail)}",
            )
        )
    shifts = [e0n, e1n, e2, *projection.energies[3:]][: order + 1]
    out.rows.append(
        _row(
            f"E_{{{n}}}",
            to_latex(sp.Float(e0n, 12))
            + "".join(
                f" + {bk}{f'^{{{r}}}' if r > 1 else ''}\\left({to_latex(sp.Float(x, 12)) if x else '0'}\\right)"
                for r, x in enumerate(shifts)
                if r
            )
            + f" + O({bk}^{{{order + 1}}})",
            f"through {ORDINALS[order]} order, at the stated values",
        )
    )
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

    for m in selected if order >= 2 else []:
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
    if order >= 2:
        out.conditions.append(
            "The displayed intermediate levels are examples. The total uses all levels through 4000 and omits the remaining infinite tail. The last doubling is a convergence indicator, not a bound."
        )
    state_rows, state_checks = projected_states(
        e_arr, recurrence_v, vm.real, index[n], order=order, unit=unit, projection=projection
    )
    out.rows += state_rows
    out.checks += state_checks
    out.conditions.append(
        f"Wavefunctions are {'normalized through' if unit else 'given with <n|psi> = 1 through'} order {order} in the {len(e_arr)}-state sine projection, "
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
    out.detail = {
        "well": (e_arr, recurrence_v, index[n], projection),
    }

    def state(r: int, level: int, unit_norm: bool) -> Any:
        from .well_states import to_intermediate

        if not 1 <= level <= len(e_arr):
            raise refuse(
                "claim_level", f"state coefficients are available for levels 1 to {len(e_arr)}"
            )
        kets = projection.states if unit_norm else to_intermediate(projection.states, index[n])
        return sp.Float(float(kets[r][level - 1]), 17)

    out.reference = Reference(
        n,
        {r: [e1 if r == 1 else sp.Float(x, 17)] for r, x in enumerate(shifts) if r},
        state,
        [vals],
        vals,
        relative=1e-7,
        absolute=1e-13,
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
            "the levels of the oscillator and of the infinite well are not degenerate in one dimension: the degenerate action "
            "takes a finite matrix, or the oscillator with V in x and y (the two-dimensional isotropic oscillator)",
            Status.UNSUPPORTED,
        )
    reader = _Reader(args.scalars, operators=False)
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
    if (args.order or 1) >= 2:
        return _degenerate_higher(args, model, group, user)
    if args.normalization == "intermediate":
        raise refuse(
            "normalization_unsupported",
            "`normalization` concerns state corrections: use it with order 2 or higher here",
            Status.UNSUPPORTED,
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
    values_w = [sp.re(w) for w, _ in entries]
    alone = [sum(1 for x in values_w if _is_zero(x - w)) == 1 for w in values_w]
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
                "the good zeroth-order state of this branch"
                if alone[i - 1]
                else "a zeroth-order state of a branch not separated at this order (any mixture with its partners is as good)",
            )
        )
    distinct = len({str(sp.simplify(x)) for x in values_w}) == len(values_w)
    if not distinct:
        out.conditions.append(
            "Some first-order corrections coincide: the degeneracy is not fully lifted at first order, and the good basis within that eigenspace is not unique. Order 2 (or higher) diagonalises the effective matrix that lifts it."
        )
    # checks
    sets = _sample_sets(syms | _free(*values_w), user) if syms else [{}]
    inside = [model.labels.index(g) for g in group]
    for vals in sets:
        e, vm, index = model.numeric(vals, n)
        ws = [float(sp.re(sp.N(w.subs(vals), 30))) for w, _ in entries]
        pos_group = np.array([index[g] for g in group])
        tag = (
            f"at the sample point {_point_text(vals)}"
            if vals and not user
            else "at the stated values"
        )
        out.checks += check_degenerate(e, vm, pos_group, ws, tag)
        out.checks += _branch_checks(
            model,
            group,
            inside,
            vals,
            [[w] for w, _ in entries],
            [
                [[vec[inside.index(i)] if i in inside else sp.S.Zero for i in range(len(e))]]
                if single
                else None
                for (_, vec), single in zip(entries, alone, strict=True)
            ],
            tag,
        )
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
    out.reference = Reference(n, {1: [w for w, _ in entries]}, None, sets, user)
    return out


def _branch_checks(
    model: Model,
    group: list[int],
    inside: list[int],
    vals: dict[sp.Symbol, sp.Expr],
    energies: list[list[Any]],
    states: list[list[list[Any]] | None],
    tag: str,
    unit_norm: bool = True,
) -> list[FieldToolCheck]:
    """Every branch coefficient against the exact eigenproblem in high precision (`degenerate.check`)."""
    from .degenerate import check

    e, vm, index = model.numeric(vals, group[0])
    positions = np.array([index[g] for g in group])
    gap, vnorm = _scales(e, vm, int(positions[0]), positions)
    if vnorm <= 0 or model.precise is None:
        return [FieldToolCheck(name=f"{tag}: V is zero near the level", passed=False)]
    with mp.workdps(130):
        scale = mp.mpf(gap if gap > 0 else 1.0)
        width = scale / mp.mpf(vnorm)
        high_e, high_v, _ = model.precise(vals, group[0], len(energies[0]))
        return check(
            high_e,
            high_v,
            inside,
            [[mp.re(_mpnum(x, vals)) for x in row] for row in energies],
            [None if s is None else [[_mpnum(x, vals) for x in ket] for ket in s] for s in states],
            width,
            lambda r: scale / width**r,
            tag,
            unit_norm,
        )


def _degenerate_higher(
    args: QuantumPerturbationInput,
    model: Model,
    group: list[int],
    user: dict[sp.Symbol, sp.Expr],
) -> Outcome:
    """Orders 2 to 4 of a degenerate level: energies and zeroth-order states, and the state corrections they fix."""
    from . import degenerate as dg

    order = args.order or 2
    if model.labels is None:
        raise refuse("missing_argument", "a required argument is missing", Status.PARSE_ERROR)
    labels = model.labels
    inside = [labels.index(g) for g in group]
    size = len(labels)

    def fast(expr: Any) -> sp.Expr:
        return _fast(sp.sympify(expr), False)

    v = sp.Matrix(size, size, lambda i, j: model.elem(labels[i], labels[j]))
    levels = [model.energy(k) for k in labels]
    # K_1 = V and no higher terms; the reduction makes the higher ones.
    k = [v, *(sp.zeros(size, size) for _ in range(order - 1))]
    branches, effective = dg.reduce_level(levels, inside, k, fast, _simp, _is_zero)
    for branch in branches:
        branch.energies = [_simp(x) for x in branch.energies]
    syms = model.symbols
    vals0 = _sample_sets(syms, user, 1)[0]
    branches.sort(
        key=lambda b: [round(float(sp.re(sp.N(x.subs(vals0), 20))), 12) for x in b.energies]
    )
    unit = args.normalization != "intermediate"
    shown = [
        None if b.states is None else (dg.unit_states(b.states, fast) if unit else b.states)
        for b in branches
    ]
    out = Outcome()
    bw = _bk(args)[1]
    names = ", ".join(str(g) for g in group)
    out.rows.append(
        _row(
            "E_D^{(0)}",
            to_latex(_simp(model.energy(group[0]))),
            f"the degenerate level of the states {names}",
        )
    )
    for item in effective:
        kets = [
            _state_latex([(_simp(a), labels[i]) for i, a in enumerate(column) if a != 0])
            for column in item.basis
        ]
        if item.order == 1:
            label, note = (
                "W = \\langle i|V|j\\rangle",
                f"V restricted to the degenerate subspace (states {names})",
            )
        else:
            label = f"W^{{({item.order})}}"
            note = (
                f"effective matrix of order {item.order} on the states still degenerate at order {item.order - 1}: "
                + "; ".join(kets)
            )
        out.rows.append(_row(label, to_latex(item.matrix.applyfunc(_simp)), note))
    for i, (branch, states) in enumerate(zip(branches, shown, strict=True), 1):
        out.rows += [
            _row(
                f"E^{{({r})}}_{{{i}}}",
                to_latex(x),
                f"branch {i}, coefficient of {bw}" + (f"^{r}" if r > 1 else ""),
            )
            for r, x in enumerate(branch.energies, 1)
        ]
        if states is None:
            continue
        for r, state in enumerate(states):
            out.rows.append(
                _row(
                    f"\\left|\\psi_{{{i}}}^{{({r})}}\\right\\rangle",
                    _state_latex(
                        [(_simp(a), labels[j]) for j, a in enumerate(state) if _simp(a) != 0]
                    ),
                    f"the good zeroth-order state of branch {i}, fixed at order {branch.lifted_at}"
                    if r == 0
                    else f"coefficient of {bw}" + (f"^{r}" if r > 1 else ""),
                )
            )
    if any(b.states is None for b in branches):
        out.conditions.append(
            f"Some branches still coincide through order {order}: their zeroth-order states are not determined at this order, so none are shown."
        )
    if any(b.lifted_at and b.lifted_at > 1 for b in branches):
        out.conditions.append(
            "A branch separated at order m from the rest of the level has state corrections through order N - m only (N is the requested order)."
        )
    sets = _sample_sets(syms, user) if syms else [{}]
    for vals in sets:
        e, vm, index = model.numeric(vals, group[0])
        positions = np.array([index[g] for g in group])
        tag = (
            f"at the sample point {_point_text(vals)}"
            if vals and not user
            else "at the stated values"
        )
        firsts = [float(sp.re(sp.N(b.energies[0].subs(vals), 30))) for b in branches]
        out.checks += check_degenerate(e, vm, positions, firsts, tag)
        out.checks += _branch_checks(
            model, group, inside, vals, [b.energies for b in branches], shown, tag, unit
        )
    out.reference = Reference(
        group[0],
        {r: [b.energies[r - 1] for b in branches] for r in range(1, order + 1)},
        None,
        sets,
        user,
    )
    out.conditions += [
        *_common_conditions(args),
        "The branches are numbered by increasing energy at small positive coupling at the stated or first sampled values.",
        "States have unit norm and a real positive overlap with their zeroth-order state."
        if unit
        else "States use intermediate normalization: their overlap with the zeroth-order state is exactly 1.",
        "The denominators are the gaps to the other levels, and between branches already separated at a lower order. For symbolic parameters, exclude values where one vanishes.",
    ]
    return out


# ---------------------------------------------------------------------------------------------- one order laid out


def _terms(args: QuantumPerturbationInput) -> Outcome:
    if args.basis == "square_well" and args.delta_position is not None:
        raise refuse(
            "terms_unsupported",
            "for a point interaction use the nondegenerate action with `intermediate_levels`: its sums have closed forms",
        )
    _need(args, "order")
    order = args.order or 2
    if args.component is None and args.normalization is not None:
        raise refuse(
            "normalization_unsupported",
            "`normalization` concerns a state coefficient (`component`); the energies do not depend on it",
        )
    base = _nondegenerate(args.model_copy(update={"action": "nondegenerate"}))
    if args.basis == "square_well":
        return _well_terms(args, base, order)
    from . import order_terms as ot

    model: Model = base.detail["model"]
    energies, states, sets = (base.detail[x] for x in ("energies", "states", "sets"))
    n = args.level if args.level is not None else 0
    oscillator = model.kind == "oscillator"
    vals = sets[0]

    def fast(expr: Any) -> sp.Expr:
        return _fast(sp.sympify(expr), oscillator)

    def size(expr: Any) -> float:
        return abs(_cnum(expr, vals))

    out = Outcome(checks=list(base.checks), conditions=list(base.conditions))
    if args.component is not None:
        k = args.component
        if k < 0 or (model.labels is not None and k not in model.labels):
            raise refuse(
                "component", "`component` must be a level of the basis", Status.PARSE_ERROR
            )
        unit = args.normalization != "intermediate"
        if k == n and not unit:
            raise refuse(
                "component",
                "with intermediate normalization the component along the level itself is exactly 1 at every order",
            )
        parts: list[tuple[str, sp.Expr, str]] = []
        if k == n:
            parts = [
                (
                    rf"-\tfrac{{1}}{{2}}\langle\psi^{{({s})}}|\psi^{{({order - s})}}\rangle",
                    -sum(
                        (
                            sp.conjugate(a) * states[order - s].get(m, sp.S.Zero)
                            for m, a in states[s].items()
                        ),
                        sp.S.Zero,
                    )
                    / 2,
                    "from unit norm through this order",
                )
                for s in range(1, order)
            ]
            rule = f"c_n^({order}) = -1/2 times the sum over s = 1..{order - 1} of <psi^(s)|psi^({order}-s)>: unit norm, real overlap."
        else:
            gap = energies[0] - model.energy(k)
            out.rows.append(
                _row(
                    f"D_{{{k}}} = E_{{{n}}}^{{(0)}}-E_{{{k}}}^{{(0)}}",
                    to_latex(_simp(gap)),
                    "signed energy denominator",
                )
            )
            for m, a in sorted(states[order - 1].items()):
                element = model.elem(k, m)
                if element != 0 and a != 0:
                    parts.append(
                        (
                            f"V_{{{k},{m}}}\\,c_{{{m}}}^{{({order - 1})}}/D_{{{k}}}",
                            element * a / gap,
                            f"V_{{{k},{m}}} = {to_latex(_simp(element))}, c_{{{m}}}^{{({order - 1})}} = {to_latex(_simp(a))}",
                        )
                    )
            for s in range(1, order):
                a = states[order - s].get(k, sp.S.Zero)
                if energies[s] != 0 and a != 0:
                    parts.append(
                        (
                            f"-E_{{{n}}}^{{({s})}}\\,c_{{{k}}}^{{({order - s})}}/D_{{{k}}}",
                            -energies[s] * a / gap,
                            f"E^{{({s})}} = {to_latex(energies[s])}, c_{{{k}}}^{{({order - s})}} = {to_latex(_simp(a))}",
                        )
                    )
            rule = f"c_k^({order}) = [sum over m of V_km c_m^({order - 1}) - sum over s = 1..{order - 1} of E^(s) c_k^({order}-s)] / D_k."
        if len(parts) > 40:
            raise refuse(
                "too_many_terms",
                "more than 40 terms contribute to this coefficient",
                Status.RESOURCE_LIMIT,
            )
        out.rows += [_row(label, to_latex(_simp(x)), note) for label, x, note in parts]
        total = _simp(sum((x for _, x, _ in parts), sp.S.Zero))
        checked = states[order].get(k, sp.S.Zero)
        out.rows.append(
            _row(f"c_{{{k}}}^{{({order})}}", to_latex(total), "the sum of the terms above")
        )
        what = f"c_{k}^({order})"
    else:
        rule = ot.formula(order)
        paths = ot.energy_paths(
            order,
            n,
            model.coupled,
            model.elem,
            lambda j: fast(energies[0] - model.energy(j)),
            energies[1],
            fast,
        )
        subtraction = []
        if order == 4:
            for m in model.coupled(n):
                a = model.elem(m, n)
                weight = fast(a * sp.conjugate(a) / (energies[0] - model.energy(m)) ** 2)
                if fast(energies[2] * weight) != 0:
                    subtraction.append((m, weight, fast(-energies[2] * weight)))
        total = _simp(
            sum((p.value for p in paths), sp.S.Zero) + sum((x[2] for x in subtraction), sp.S.Zero)
        )
        checked = energies[order]
        out.rows += ot.energy_rows(order, n, paths, subtraction, total, size, _simp)
        for sample in sets:
            e, vm, index = model.numeric(sample, n)
            inside = [p for p in paths if all(s in index for s in p.states)]
            if order >= 2:
                out.checks.append(
                    ot.path_check(
                        inside,
                        vm,
                        e,
                        index,
                        index[n],
                        lambda x, sample=sample: _cnum(x, sample),  # type: ignore[misc]
                        "at the stated values"
                        if user_given(args)
                        else f"at the sample point {_point_text(sample)}",
                    )
                )
        what = f"E^({order})"
    out.checks.append(
        FieldToolCheck(
            name=f"the terms add up to the {what} that agrees with the exact eigenproblem",
            passed=_is_zero(total - checked),
        )
    )
    out.conditions.insert(0, rule)
    return out


def user_given(args: QuantumPerturbationInput) -> bool:
    return bool(args.values)


def _well_terms(args: QuantumPerturbationInput, base: Outcome, order: int) -> Outcome:
    """The largest terms of one order in the 150-state sine projection, as numbers."""
    from . import order_terms as ot

    if args.component is not None:
        raise refuse(
            "component",
            "state coefficients of the well are listed by the nondegenerate action; `component` takes a matrix or the oscillator",
        )
    e, v, pos, projection = base.detail["well"]
    n = pos + 1
    paths, total, count = ot.numeric_paths(order, e, v, pos)
    weights = np.zeros(len(e))
    if order == 4:
        gaps = np.where(np.arange(len(e)) == pos, 1.0, e[pos] - e)
        weights = np.where(np.arange(len(e)) == pos, 0.0, (v[pos] / gaps) ** 2)
    removed = float(projection.energies[2] * weights.sum()) if order == 4 else 0.0
    out = Outcome(checks=list(base.checks), conditions=list(base.conditions))

    def show(x: float) -> str:
        return to_latex(sp.Float(x, 10)) if x else "0"

    out.rows = [
        _row(
            r"\text{path }" + r" \to ".join(str(k) for k in p.states),
            f"\\frac{{{show(p.numerator)}}}{{{show(p.denominator)}}} = {show(p.value)}"
            if order > 1
            else show(p.value),
            ot.symbols_of(p.states),
        )
        for p in paths
    ]
    if count > len(paths):
        out.rows.append(
            _row(
                f"{count - len(paths)} smaller paths together",
                show(total - sum(p.value for p in paths)),
                "not listed one by one",
            )
        )
    if order == 4:
        out.rows.append(
            _row(
                f"-E_{{{n}}}^{{(2)}}\\sum_k |V_{{k,{n}}}|^2/D_k^2",
                show(-removed),
                f"normalization term, with E^(2) = {show(projection.energies[2])} and the sum {show(float(weights.sum()))}",
            )
        )
    found = total - removed
    wanted = projection.energies[order]
    natural = abs(removed) + sum(abs(p.value) for p in paths)
    out.rows.append(
        _row(
            f"E_{{{n}}}^{{({order})}}",
            show(wanted),
            f"the sum of the terms above, in the {len(e)}-state sine projection",
        )
    )
    out.checks.append(
        FieldToolCheck(
            name=f"the sum over all paths agrees with the recursion checked against the exact eigenpair of the projected matrix (E^({order}))",
            passed=bool(abs(found - wanted) <= 1e-9 * natural + 1e-300),
        )
    )
    out.conditions.insert(0, ot.formula(order))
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
    reader = _Reader(args.scalars, ("t",), args.basis != "matrix")
    user = _user_values(args, reader)
    time_free = _Reader(args.scalars, (), args.basis != "matrix")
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
        raise refuse(
            "level_range",
            f"H0 has {len(model.labels)} rows: `initial` and `final` are row numbers from 1 to {len(model.labels)}",
            Status.PARSE_ERROR,
        )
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
    "terms": _terms,
    "time_dependent": _time_dependent,
}


def _two_dimensional(
    args: QuantumPerturbationInput,
) -> tuple[QuantumPerturbationInput, list[State]]:
    """The same request on the matrix of the states |n_x, n_y> that its order needs (`oscillator2d.py`)."""
    if args.action == "time_dependent":
        raise refuse(
            "time_dependent_basis",
            "time-dependent transitions of the oscillator are one-dimensional here",
        )
    _need(args, "mass", "omega", "potential", "level")
    if not (args.mass and args.omega and args.potential and args.level is not None):
        raise refuse("missing_argument", "a required argument is missing", Status.PARSE_ERROR)
    reader = _Reader(args.scalars, ("x", "y"))
    mass, omega = reader.read(args.mass), reader.read(args.omega)
    if mass.is_positive is not True or omega.is_positive is not True:
        raise refuse(
            "oscillator_scale", "Mass and angular frequency must be positive.", Status.PARSE_ERROR
        )
    order = args.order or (1 if args.action == "degenerate" else 2)
    # Every application of V moves one step. A state correction of order N lies N steps from the level, and a
    # degenerate level has state corrections through order N - 1 only.
    steps = order - 1 if args.action == "degenerate" else order
    states, h0, v = build(
        reader.read(coordinates(args.potential)), mass, omega, args.level, steps, MAX_GENERATED
    )
    return args.model_copy(
        update={
            "basis": "matrix",
            "level": 1,
            "h0": h0,
            "v": v,
            "mass": None,
            "omega": None,
            "potential": None,
        }
    ), states


def quantum_perturbation(
    request: QuantumPerturbationInput, limits: Limits | None = None
) -> FieldToolReport:
    del limits
    states: list[State] = []
    try:
        if (request.delta_position is not None or request.delta_strength is not None) and (
            request.action not in ("nondegenerate", "terms") or request.basis != "square_well"
        ):
            raise refuse(
                "delta_basis",
                "A point interaction requires the nondegenerate one-dimensional square well.",
                Status.UNSUPPORTED,
            )
        if request.action == "time_dependent" and (request.order or 1) != 1:
            raise refuse(
                "order_unsupported",
                "Time-dependent transitions are first order only.",
                Status.UNSUPPORTED,
            )
        if request.action == "time_dependent" and request.normalization is not None:
            raise refuse(
                "normalization_unsupported",
                "`normalization` applies to the stationary states only",
                Status.UNSUPPORTED,
            )
        if request.component is not None and request.action != "terms":
            raise refuse(
                "component",
                "`component` belongs to the terms action (all state coefficients are listed by nondegenerate)",
                Status.UNSUPPORTED,
            )
        if request.claims:
            if request.action not in ("nondegenerate", "degenerate"):
                raise refuse(
                    "claim_unsupported",
                    "claims are compared by the nondegenerate and degenerate actions",
                    Status.UNSUPPORTED,
                )
            request = request.model_copy(
                update={"order": max(claim_order(request.claims), request.order or 1)}
            )
        if request.intermediate_levels is not None and (
            request.basis != "square_well" or request.action != "nondegenerate"
        ):
            raise refuse(
                "intermediate_levels_unsupported",
                "intermediate_levels is supported only for nondegenerate square wells",
                Status.UNSUPPORTED,
            )
        if request.basis == "matrix" and len(request.h0 or []) > MAX_DIM:
            raise refuse("too_many_states", f"at most {MAX_DIM} states", Status.RESOURCE_LIMIT)
        if request.basis == "oscillator" and is_two_dimensional(request.potential, request.scalars):
            request, states = _two_dimensional(request)
        outcome = ACTIONS[request.action](request)
        if states:
            outcome.rows = name_states(outcome.rows, states)
            outcome.conditions.insert(0, numbering(states))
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
            # With claims the names would carry the unverified candidate's numbers.
            checks=[] if request.claims else outcome.checks,
        )
    if request.claims:
        try:
            return compare(
                request.claims,
                outcome,
                _Reader(request.scalars, operators=request.basis != "matrix").read,
                request.normalization != "intermediate",
                f"H = H0 + {_bk(request)[1]} V: E^(k) and c^(k) are the coefficients of {_bk(request)[1]}^k.",
            )
        except Refusal as exc:
            return FieldToolReport(
                status=exc.status, message=exc.message, diagnostic=exc.diagnostic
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
