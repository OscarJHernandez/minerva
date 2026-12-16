"""One-loop scalar three- and four-point functions C0 and D0, and the Passarino-Veltman reduction of the triangle.

Conventions are those of the tadpole and bubble in ``loops.py`` (Denner, Fortschr. Phys. 41 (1993) 307):

    C_0 = (16 pi^2 / i) mu^(4-d) int d^d l / (2 pi)^d  1 / (D_0 D_1 D_2),   D_i = (l + q_i)^2 - m_i^2,  q_0 = 0,

with the invariants s_ij = (q_i - q_j)^2 in Denner's argument order C_0(s_01, s_12, s_02; m_0, m_1, m_2) and
D_0(s_01, s_12, s_23, s_03, s_02, s_13; m_0, ..., m_3). Both are UV-finite and are given at d = 4.

Routes, which share no code beyond the input:

* the exact route derives the Feynman-parameter representation (Delta from explicit four-component vectors, the
  prefactor from the master formula) and proposes its value by a Gauss-Legendre product rule on the simplex;
* the value is checked by adaptive QUADPACK quadrature in the plain simplex coordinates, and the representation
  (prefactor, sign, Delta) by a direct Wick-rotated loop-momentum integral at Euclidean kinematics;
* a closed form at zero external momenta (a divided difference of x ln x) is checked against the quadrature.

A value is shown only where Delta > 0 on the whole simplex, which is decided exactly for rational input (Euclidean
or below-threshold kinematics). Above a threshold the integral has an imaginary part that is not checked here, so
it is refused; a massless propagator is refused too (an infrared regulator is the user's choice, never ours).
"""

from __future__ import annotations

import itertools
import math
import re
import warnings
from collections.abc import Callable
from fractions import Fraction
from functools import cache
from typing import Any

import numpy as np
import sympy as sp

from ..field_report import FieldToolCheck, FieldToolRow
from ..latexprint import to_latex
from ..models import Status
from ..notation.models import InputCode
from ..quantum.common import Outcome
from ..report_numbers import small_error
from .conventions import refuse_q, refuse_undeclared
from .loops import D, _convention, master_closed, require

_RESERVED = {"d", "i", "I", "e", "E"}
_NUMBER = r"\d+(?:\.\d+)?(?:/\d+)?"
_INV = re.compile(
    rf"^(?P<sign>[+-]?)(?P<coef>{_NUMBER})?\*?(?P<name>[A-Za-z][A-Za-z0-9_]{{0,15}})?(?P<sq>\^(?:2|\{{2\}}))?$"
)
REL = 1e-9

# Denner's argument order: pairs (i, j) of the invariants s_ij = (q_i - q_j)^2
PAIRS: dict[int, tuple[tuple[int, int], ...]] = {
    3: ((0, 1), (1, 2), (0, 2)),
    4: ((0, 1), (1, 2), (2, 3), (0, 3), (0, 2), (1, 3)),
}
NAMES = {3: "C_0", 4: "D_0"}


def _row(label: str, latex: str, condition: str | None = None) -> FieldToolRow:
    return FieldToolRow(label=label, latex=latex, condition=condition)


# ------------------------------------------------------------------------------------------ reading


def _number(text: str) -> sp.Rational:
    return sp.Rational(Fraction(text)) if "/" in text else sp.Rational(text)


def _declared_name(name: str, declared: set[str], field: str) -> sp.Symbol:
    if name in _RESERVED:
        raise refuse_q(
            "scalar_not_readable",
            f"'{name}' is reserved (dimension, imaginary unit or Euler's number); choose another name",
            Status.PARSE_ERROR,
        )
    if name not in declared:
        raise refuse_q(
            "undeclared_scalar",
            f"'{name}' is not in scalars; declare every symbol you use",
            Status.PARSE_ERROR,
            code=InputCode.UNDECLARED_SYMBOL,
            field=field,
            symbols=[name],
        )
    return sp.Symbol(name, positive=True)


def read_mass(text: str, declared: set[str], *, allow_zero: bool = False) -> sp.Expr:
    """A positive number or a declared name. A zero mass is read only where the caller decides the resulting
    singularity (``classify_massless``, the triangle); elsewhere it is refused: the regulator is the user's choice."""
    t = text.replace(" ", "")
    if re.fullmatch(_NUMBER, t):
        val = _number(t)
        if val == 0 and allow_zero:
            return sp.Integer(0)
        if val == 0:
            raise refuse_q(
                "massless_propagator_needs_regulator",
                "a massless propagator makes Delta vanish at a corner of the Feynman-parameter simplex, where an "
                "infrared or collinear singularity can arise; give it a small mass of your choice (for a photon, "
                "a photon mass lambda declared in scalars) and take the limit yourself: no regulator is chosen here",
                Status.UNSUPPORTED,
                code=InputCode.CONVENTION_MISSING,
                field="masses",
                symbols=["masses"],
            )
        return val
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,15}", t):
        raise refuse_q(
            "scalar_not_readable",
            f"a mass must be a positive number or a declared name, not '{text[:30]}'",
            Status.PARSE_ERROR,
            code=InputCode.CONVENTION_MISSING,
            field="masses",
            symbols=["masses"],
        )
    return _declared_name(t, declared, "masses")


def read_invariant(text: str, declared: set[str], field: str = "invariants") -> sp.Expr:
    """A signed number, a declared name, or (a number times) the square of a declared name: -2, Q2, -Q2, m^2, 4 m^2."""
    t = text.replace(" ", "")
    m = _INV.fullmatch(t)
    if not m or not (m.group("coef") or m.group("name")) or (m.group("sq") and not m.group("name")):
        raise refuse_q(
            "invariant_not_readable",
            f"cannot read the invariant '{text[:30]}': write a number, a declared name, or a number times the "
            "square of a declared name (-2, s, -Q2, m^2, 4 m^2)",
            Status.PARSE_ERROR,
            code=InputCode.CONVENTION_MISSING,
            field=field,
            symbols=[field],
        )
    val: sp.Expr = _number(m.group("coef")) if m.group("coef") else sp.Integer(1)
    if m.group("name"):
        sym = _declared_name(m.group("name"), declared, field)
        val = val * (sym**2 if m.group("sq") else sym)
    return -val if m.group("sign") == "-" else val


def _need_four(args: Any, what: str) -> None:
    if args.loop_dimension is None:
        raise refuse_q(
            "missing_argument",
            "loop_dimension is required (4-2eps: the integral is UV-finite and is given at d = 4)",
            Status.PARSE_ERROR,
            code=InputCode.CONVENTION_MISSING,
            field="loop_dimension",
            symbols=["loop_dimension"],
            suggestions=["4-2eps"],
        )
    if args.loop_dimension != "4-2eps":
        raise refuse_q(
            "finite_in_four_dimensions",
            f"{what} is UV-finite and is offered at d = 4 only (loop_dimension 4-2eps, O(epsilon) terms dropped); "
            "a representation in general d is not offered for it",
            Status.UNSUPPORTED,
        )


def require_kinematics(
    args: Any,
    n: int,
    action: str,
    *,
    need_loop_dimension: bool = True,
    extra: list[tuple[str, bool]] | None = None,
) -> None:
    """Every missing argument and every undeclared scalar of a C_0 / D_0 call, in one refusal each."""
    npairs = len(PAIRS[n])
    spec = [("signature", args.signature is not None)]
    if need_loop_dimension:
        spec.append(("loop_dimension", args.loop_dimension is not None))
    spec += [("masses", len(args.masses) == n), ("invariants", len(args.invariants) == npairs)]
    spec += extra or []
    order = ", ".join(f"(q_{i}-q_{j})^2" if i else f"q_{j}^2" for i, j in PAIRS[n])
    alias = (
        "this action takes the external momenta as `invariants` (not `momentum_squared`)"
        if args.momentum_squared is not None and not args.invariants
        else ""
    )
    require(
        args,
        action,
        spec,
        detail=f"{n} masses (m_0 ... m_{n - 1}) and {npairs} invariants in Denner's order: {order}, "
        f"with q_0 = 0 and the propagators (l + q_i)^2 - m_i^2",
        hint=alias,
    )
    refuse_undeclared(
        [("masses", t) for t in args.masses] + [("invariants", t) for t in args.invariants],
        set(args.scalars),
    )


def read_kinematics(
    args: Any, n: int, *, allow_zero: bool = False
) -> tuple[list[sp.Expr], dict[tuple[int, int], sp.Expr], int]:
    """Masses and the physical invariants s_ij (sigma times the user's values)."""
    require_kinematics(args, n, NAMES[n])
    conv = _convention(args)
    declared = set(args.scalars)
    masses = [read_mass(t, declared, allow_zero=allow_zero) for t in args.masses]
    s = {
        pair: conv.sigma * read_invariant(t, declared)
        for pair, t in zip(PAIRS[n], args.invariants, strict=True)
    }
    return masses, s, conv.sigma


# ------------------------------------------------------------------------------------------ Delta and its sign


def delta_expr(
    xs: list[sp.Symbol], masses: list[sp.Expr], s: dict[tuple[int, int], sp.Expr]
) -> sp.Expr:
    """Delta(x) = sum_i x_i m_i^2 - sum_{i<j} x_i x_j s_ij (physical invariants), on the simplex sum x_i = 1."""
    out = sum((x * m**2 for x, m in zip(xs, masses, strict=True)), sp.S.Zero)
    for (i, j), v in s.items():
        out -= xs[i] * xs[j] * v
    return out


def min_delta_exact(masses: list[sp.Expr], s: dict[tuple[int, int], sp.Expr]) -> sp.Rational:
    """The exact minimum of the quadratic Delta over the simplex (rational input): every stationary point in the
    relative interior of every face, by an exact linear solve with a Lagrange multiplier, and every vertex."""
    n = len(masses)
    a = [sp.Rational(m) ** 2 for m in masses]
    h = sp.zeros(n, n)
    for (i, j), v in s.items():
        h[i, j] = h[j, i] = -sp.Rational(v)
    best: sp.Rational | None = None
    for k in range(1, n + 1):
        for face in itertools.combinations(range(n), k):
            mat = sp.zeros(k + 1, k + 1)
            rhs = sp.zeros(k + 1, 1)
            for r, i in enumerate(face):
                for c, j in enumerate(face):
                    mat[r, c] = h[i, j]
                mat[r, k] = -1
                mat[k, r] = 1
                rhs[r] = -a[i]
            rhs[k] = 1
            if mat.det() == 0:
                continue  # the minimum on this face is on its boundary
            sol = mat.LUsolve(rhs)
            xs = [sol[r] for r in range(k)]
            if any(x <= 0 for x in xs) and k > 1:
                continue
            full = [sp.S.Zero] * n
            for r, i in enumerate(face):
                full[i] = xs[r]
            val = sum((full[i] * a[i] for i in range(n)), sp.S.Zero) + sum(
                (full[i] * full[j] * h[i, j] for i in range(n) for j in range(i + 1, n)),
                sp.S.Zero,
            )
            if best is None or val < best:
                best = sp.Rational(val)
    if best is None:
        raise TypeError("internal: the vertices are always candidates")
    return best


def _is_numeric(exprs: list[sp.Expr]) -> bool:
    return all(sp.sympify(e).is_Rational for e in exprs)


def refuse_threshold(what: str) -> Exception:
    return refuse_q(
        "delta_not_positive",
        f"Delta(x) is not positive on the whole Feynman-parameter simplex for these values: {what} is then above a "
        "threshold (it has an imaginary part from the i0 prescription, which is not checked here) or on a threshold "
        "or an infrared singularity. Only kinematics with Delta > 0 everywhere (Euclidean or below every threshold) "
        "are evaluated",
        Status.UNSUPPORTED,
    )


def _refuse_infrared(why: str) -> Exception:
    return refuse_q(
        "massless_propagator_needs_regulator",
        f"{why}: the Feynman-parameter integral then diverges (an infrared or collinear singularity), or its "
        "finiteness is not decided here; give the massless line a small mass of your choice (for a photon, a photon "
        "mass lambda declared in scalars) and take the limit yourself: no regulator is chosen here",
        Status.UNSUPPORTED,
        code=InputCode.CONVENTION_MISSING,
        field="masses",
        symbols=["masses"],
    )


def _other_zero_of_delta(masses: list[sp.Expr], s: dict[tuple[int, int], sp.Expr]) -> bool | None:
    """Rational input with min Delta = 0: is there a zero of Delta other than a vertex? True / False, or None when a
    face's stationary system is singular (undecided). A zero of the non-negative quadratic Delta in the relative
    interior of a face is a stationary point of Delta restricted to that face, found by the exact Lagrange solve."""
    n = len(masses)
    a = [sp.Rational(m) ** 2 for m in masses]
    h = sp.zeros(n, n)
    for (i, j), v in s.items():
        h[i, j] = h[j, i] = -sp.Rational(v)
    for k in range(2, n + 1):
        for face in itertools.combinations(range(n), k):
            mat = sp.zeros(k + 1, k + 1)
            rhs = sp.zeros(k + 1, 1)
            for r, i in enumerate(face):
                for c, j in enumerate(face):
                    mat[r, c] = h[i, j]
                mat[r, k] = -1
                mat[k, r] = 1
                rhs[r] = -a[i]
            rhs[k] = 1
            if mat.det() == 0:
                return None
            sol = mat.LUsolve(rhs)
            xs = [sol[r] for r in range(k)]
            if any(x <= 0 for x in xs):
                continue
            val = sum((xs[r] * a[i] for r, i in enumerate(face)), sp.S.Zero) + sum(
                (xs[r] * xs[c] * h[face[r], face[c]] for r in range(k) for c in range(r + 1, k)),
                sp.S.Zero,
            )
            if val == 0:
                return True
    return False


def classify_massless(masses: list[sp.Expr], s: dict[tuple[int, int], sp.Expr]) -> list[int]:
    """The indices of the massless propagators of a triangle, after deciding that the C_0 integral is FINITE.

    With a_i = m_i^2 and Delta(x) = sum x_i a_i - sum_{i<j} x_i x_j s_ij on the simplex, C_0 = -int dx / Delta
    (two free parameters). A massless line i makes the vertex x_i = 1 a zero of Delta; there Delta = sum_{j != i}
    c_ij x_j + O(x^2) with c_ij = m_j^2 - s_ij. The integral is finite exactly when every zero of Delta is such a
    vertex and every c_ij > 0 there (1/Delta ~ 1/r is integrable in two dimensions). A vanishing c_ij is a
    soft/on-shell neighbour (both c zero: soft divergence; the 1/Delta then goes like 1/r^2) or, with two massless
    lines meeting at a massless leg (s_ij = 0), a whole edge of zeros (collinear divergence); a threshold is a zero
    inside a face. All of those, and anything undecided, are refused. Locator: 't Hooft and Veltman, Nucl. Phys.
    B153 (1979) 365 (the scalar integrals and their singularities); Ellis and Zanderighi, JHEP 0902:002 (2008),
    sect. 4 (the finite and divergent cases of the scalar triangle). The one-zero case with c_ij = 0 for a single j
    is expected to be finite (logarithmic) but is left refused: its evaluation needs a quadrature this module does not have.
    """
    zeros = [i for i, m in enumerate(masses) if m == 0]
    if not zeros:
        return []
    a = [m**2 for m in masses]
    if len(zeros) > 1:
        raise refuse_q(
            "several_massless_propagators",
            "more than one massless propagator is not evaluated here (each massless corner needs its own "
            "quadrature, and two of them meeting at a massless leg is collinear divergent)",
            Status.UNSUPPORTED,
            code=InputCode.CONVENTION_MISSING,
            field="masses",
            symbols=["masses"],
        )
    sign_definite = all(v.is_nonpositive is True for v in s.values())
    numeric = _is_numeric([*masses, *s.values()])
    if not sign_definite:
        if not numeric:
            raise _refuse_infrared(
                "with a massless propagator and symbolic kinematics that are not all spacelike (invariants <= 0), "
                "whether Delta vanishes only at the massless corner is not decided"
            )
        if min_delta_exact(masses, s) < 0:
            raise refuse_threshold("C_0")
        if _other_zero_of_delta(masses, s) is not False:
            raise _refuse_infrared(
                "Delta also vanishes inside a face (a threshold or a collinear edge) or this is undecided"
            )
    i = zeros[0]
    for j in range(len(masses)):
        if j == i:
            continue
        pair = (min(i, j), max(i, j))
        c = a[j] - s[pair]
        if c.is_positive is not True:
            raise _refuse_infrared(
                "a neighbour of the massless line is on shell or the sign of m_j^2 - s_ij is not decided "
                f"(massless line {i}, neighbour {j})"
            )
    return zeros


def _swap_to_second(
    m2: list[float], s: dict[tuple[int, int], float], i: int
) -> tuple[list[float], dict[tuple[int, int], float]]:
    """Relabel the propagators so index ``i`` becomes 1: the corner the Duffy map collapses, so that a 1/r
    singularity at the massless corner is cancelled by the Jacobian and Gauss-Legendre converges exponentially."""
    if i == 1:
        return m2, s
    perm = list(range(3))
    perm[i], perm[1] = perm[1], perm[i]
    full = {(a, b): v for (a, b), v in s.items()} | {(b, a): v for (a, b), v in s.items()}
    m2p = [m2[perm[k]] for k in range(3)]
    sp_ = {(a, b): full[(perm[a], perm[b])] for a, b in PAIRS[3]}
    return m2p, sp_


# ------------------------------------------------------------------------------------------ numerical integration


def simplex_rule(dim: int, order: int) -> tuple[list[np.ndarray], np.ndarray]:
    """Gauss-Legendre product rule on the simplex of ``dim`` free parameters (Duffy map), x_0 = 1 - sum."""
    g, w = np.polynomial.legendre.leggauss(order)
    g, w = (g + 1) / 2, w / 2
    grids = np.meshgrid(*([g] * dim), indexing="ij")
    wts = np.ones_like(grids[0])
    for k, wk in enumerate(np.meshgrid(*([w] * dim), indexing="ij")):
        del k
        wts = wts * wk
    xs: list[np.ndarray] = []
    rest = np.ones_like(grids[0])
    for u in grids:
        xs.append(rest * u)
        wts = wts * rest
        rest = rest * (1 - u)
    # the last free parameter took ``rest * u``; x_0 is what remains
    return [rest, *xs], wts


def delta_num(xs: list[Any], m2: list[float], s: dict[tuple[int, int], float]) -> Any:
    out = sum(x * m for x, m in zip(xs, m2, strict=True))
    for (i, j), v in s.items():
        out = out - xs[i] * xs[j] * v
    return out


@cache
def prefactor(n: int) -> int:
    """(16 pi^2 / i) (n-1)! times the master integral int d^4l/(2pi)^4 1/(l^2 - Delta)^n, times Delta^(n-2):
    -1 for the triangle, +1 for the box (derived from the master formula, not typed in)."""
    dl = sp.Symbol("Dl", positive=True)
    val = sp.simplify(
        16
        * sp.pi**2
        / sp.I
        * sp.factorial(n - 1)
        * master_closed(0, n, dl, 1, sp.Integer(4))
        * dl ** (n - 2)
    )
    if not val.is_Integer:
        raise TypeError("internal: the prefactor of a UV-finite scalar integral is an integer")
    return int(val)


def param_value(n: int, m2: list[float], s: dict[tuple[int, int], float], order: int) -> float:
    """C_0 = -int dF 1/Delta, D_0 = +int dF 1/Delta^2 (the exact route's representation, Gauss-Legendre)."""
    xs, w = simplex_rule(n - 1, order)
    return float(prefactor(n) * np.sum(w / delta_num(xs, m2, s) ** (n - 2)))


def adaptive_value(n: int, m2: list[float], s: dict[tuple[int, int], float]) -> float:
    """The same parameter integral by adaptive QUADPACK quadrature in the plain coordinates x_1, ..., x_{n-1}."""
    from scipy import integrate

    if n == 3:

        def f3(y: float, x: float) -> float:
            return 1.0 / float(delta_num([1 - x - y, x, y], m2, s))

        val, _ = integrate.dblquad(f3, 0, 1, 0, lambda x: 1 - x, epsabs=1e-14, epsrel=1e-12)
        return -float(val)

    def f4(z: float, y: float, x: float) -> float:
        return 1.0 / float(delta_num([1 - x - y - z, x, y, z], m2, s)) ** 2

    val, _ = integrate.tplquad(
        f4, 0, 1, 0, lambda x: 1 - x, 0, lambda x, y: 1 - x - y, epsabs=1e-14, epsrel=1e-12
    )
    return float(val)


def momentum_space(n: int, m2: list[float], ts: list[float]) -> float:
    """The Wick-rotated loop-momentum integral itself at collinear Euclidean momenta q_i = t_i e_1 (no Feynman
    parameters): l_0 = i l_4 gives d^4 l = i d^4 l_E and D_i = -[(l_E + q_i)^2 + m_i^2], so the integral is
    (16 pi^2 / i) i (-1)^n / (2 pi)^4 int d^4 l_E prod 1/[...] = (-1)^n / pi^2 int ..., written with
    l_E = (a, rho n), d^4 l_E = 4 pi rho^2 drho da."""
    from scipy import integrate

    def f(rho: float, a: float) -> float:
        val = 4 * math.pi * rho * rho
        for t, mm in zip(ts, m2, strict=True):
            val /= (a + t) ** 2 + rho * rho + mm
        return val

    with warnings.catch_warnings():
        # the infinite ranges are mapped by QUADPACK; agreement with the parameter integral is what is checked
        warnings.simplefilter("ignore")
        val, _ = integrate.dblquad(f, -np.inf, np.inf, 0, np.inf, epsabs=1e-15, epsrel=1e-11)
    return float((-1) ** n * val / math.pi**2)


def check_representation(
    n: int, value: Callable[[int, list[float], dict[tuple[int, int], float], int], float]
) -> tuple[bool, float]:
    """The proposed representation against the momentum-space integral at random collinear Euclidean points."""
    rng = np.random.default_rng(11 + n)
    worst = 0.0
    ok = True
    for _ in range(2):
        m2 = [float(v) for v in rng.uniform(0.4, 2.0, size=n)]
        ts = [0.0, *[float(v) for v in rng.uniform(-1.2, 1.2, size=n - 1)]]
        s = {(i, j): -((ts[i] - ts[j]) ** 2) for i, j in PAIRS[n]}
        prop = value(n, m2, s, 48)
        mom = momentum_space(n, m2, ts)
        r = abs(prop - mom) / max(abs(prop), abs(mom), 1e-300)
        worst, ok = max(worst, r), ok and r < 1e-8
    return ok, worst


def check_value(
    n: int, m2: list[float], s: dict[tuple[int, int], float]
) -> tuple[bool, float, float]:
    """Gauss-Legendre at two orders (convergence) and against adaptive quadrature."""
    order = 40 if n == 3 else 28
    a = param_value(n, m2, s, order)
    b = param_value(n, m2, s, 2 * order)
    c = adaptive_value(n, m2, s)
    conv = abs(a - b) / max(abs(b), 1e-300)
    r = abs(b - c) / max(abs(b), abs(c), 1e-300)
    return bool(conv < 1e-11 and r < REL), max(conv, r), b


# ------------------------------------------------------------------------------------------ closed form at p = 0


_T = sp.Symbol("t", positive=True)


def _f(x: sp.Expr, k: int = 0) -> sp.Expr:
    """The k-th derivative of f(a) = a ln a at x (f(0) = 0 by continuity)."""
    if k == 0:
        return sp.S.Zero if x == 0 else x * sp.log(x)
    return sp.diff(_T * sp.log(_T), _T, k).subs(_T, x)


def _divided_difference(nodes: list[sp.Expr]) -> sp.Expr:
    """f[a_0, ..., a_k] for f(a) = a ln a, with repeated nodes as derivatives (confluent divided differences)."""
    k = len(nodes) - 1
    if all(x == nodes[0] for x in nodes):
        if nodes[0] == 0 and k > 0:
            raise TypeError("internal: a repeated massless node is refused before this point")
        return _f(nodes[0], k) / sp.factorial(k)
    return sp.simplify(
        (_divided_difference(nodes[1:]) - _divided_difference(nodes[:-1])) / (nodes[-1] - nodes[0])
    )


def zero_momentum_closed(masses: list[sp.Expr]) -> sp.Expr | None:
    """All invariants zero: Delta = sum x_i a_i, and by the Hermite-Genocchi formula the integral is a divided
    difference: C_0 = -(a ln a)[a_0, a_1, a_2], D_0 = -(a ln a)[a_0, ..., a_3] (a_i = m_i^2; equal masses are
    confluent nodes, so the divided difference is a derivative, and a massless line is the node 0 with 0 ln 0 = 0).
    Distinct symbols are taken as distinct values. None when a node is massless and repeated."""
    a = [m**2 for m in masses]
    if sum(1 for x in a if x == 0) > 1:
        return None
    ordered = sorted(a, key=lambda x: (x != 0, sp.default_sort_key(x)))
    return sp.simplify(-_divided_difference(ordered))


# ------------------------------------------------------------------------------------------ exact Delta


def check_delta_components(n: int, sigma: int) -> bool:
    """sum_i x_i D_i = (l + R)^2 - Delta with every momentum written in four explicit components (user metric,
    D_i = sigma (l + q_i)^2 - m_i^2 physical, so sigma (l+R)^2 is the physical square) and x_0 = 1 - the others."""
    xs = list(sp.symbols(f"x_0:{n}"))
    ms = list(sp.symbols(f"m_0:{n}", positive=True))
    comps = [[sp.S.Zero] * 4] + [list(sp.symbols(f"q{i}_0:4", real=True)) for i in range(1, n)]
    lv = list(sp.symbols("l_0:4", real=True))
    eta = [sigma, -sigma, -sigma, -sigma]

    def dot(u: list[sp.Expr], v: list[sp.Expr]) -> sp.Expr:
        return sum((eta[k] * u[k] * v[k] for k in range(4)), sp.S.Zero)

    def add(u: list[sp.Expr], v: list[sp.Expr], c: sp.Expr = sp.S.One) -> list[sp.Expr]:
        return [u[k] + c * v[k] for k in range(4)]

    lhs = sum(
        (
            xs[i] * (sigma * dot(add(lv, comps[i]), add(lv, comps[i])) - ms[i] ** 2)
            for i in range(n)
        ),
        sp.S.Zero,
    )
    r = [sum((xs[i] * comps[i][k] for i in range(n)), sp.S.Zero) for k in range(4)]
    s = {
        (i, j): sigma * dot(add(comps[i], comps[j], -1), add(comps[i], comps[j], -1))
        for i, j in PAIRS[n]
    }
    rhs = sigma * dot(add(lv, r), add(lv, r)) - delta_expr(xs, ms, s)
    return bool(sp.expand((lhs - rhs).subs(xs[0], 1 - sum(xs[1:]))) == 0)


# ------------------------------------------------------------------------------------------ the actions


def _num_kin(
    masses: list[sp.Expr], s: dict[tuple[int, int], sp.Expr]
) -> tuple[list[float], dict[tuple[int, int], float]]:
    return [float(m) ** 2 for m in masses], {k: float(v) for k, v in s.items()}


def _fmt(v: float) -> str:
    return f"{v:.12g}".replace("e-0", "e-").replace("e+0", "e+")


def _invariant_text(n: int, s: dict[tuple[int, int], sp.Expr]) -> str:
    return ", ".join(to_latex(s[p]) for p in PAIRS[n])


def scalar_npoint(args: Any, n: int) -> Outcome:
    what = NAMES[n]
    require_kinematics(args, n, what)
    _need_four(args, what)
    masses, s, sigma = read_kinematics(args, n, allow_zero=(n == 3))
    massless = classify_massless(masses, s) if n == 3 else []
    out = Outcome(exact=False)
    xs = list(sp.symbols(f"x_0:{n}", nonnegative=True))
    delta = sp.expand(delta_expr(xs, masses, s))
    den = r"D_0 D_1 D_2" if n == 3 else r"D_0 D_1 D_2 D_3"
    out.rows.append(
        _row(
            "Definition",
            rf"{what} = \frac{{16\pi^2}}{{i}}\int\frac{{d^4 l}}{{(2\pi)^4}}\,\frac{{1}}{{{den}}},\quad "
            r"D_i = (l+q_i)^2 - m_i^2,\ q_0 = 0",
            f"Denner's argument order {what}({', '.join(f's_{i}{j}' for i, j in PAIRS[n])}; m_0, ..., m_{n - 1}) "
            "with s_ij = (q_i - q_j)^2; physical invariants (sigma times the values you gave: "
            f"{_invariant_text(n, s)}); UV-finite, given at d = 4",
        )
    )
    measure = (
        r"\int_0^1 dx_1\int_0^{1-x_1} dx_2"
        if n == 3
        else r"\int_0^1 dx_1\int_0^{1-x_1} dx_2\int_0^{1-x_1-x_2} dx_3"
    )
    power = r"\frac{1}{\Delta}" if n == 3 else r"\frac{1}{\Delta^2}"
    sign = "-" if prefactor(n) < 0 else ""
    out.rows.append(
        _row(
            "Feynman-parameter form",
            rf"{what} = {sign}{measure}\,{power},\qquad \Delta = {to_latex(delta)}",
            f"x_0 = 1 - {' - '.join(f'x_{i}' for i in range(1, n))}; valid where Delta > 0 on the whole simplex (the i0 "
            "prescription is not needed there)"
            + (
                f"; the massless propagator (index {massless[0]}) makes Delta vanish at the corner x_{massless[0]} = 1 "
                "only, linearly with positive coefficients (m_j^2 - s_ij > 0), so 1/Delta is integrable there and the "
                "integral is finite (no infrared or collinear singularity)"
                if massless
                else ""
            ),
        )
    )
    numeric = _is_numeric([*masses, *s.values()])
    if not massless and numeric and min_delta_exact(masses, s) <= 0:
        raise refuse_threshold(what)
    # exact leg: Delta from explicit components
    out.checks.append(
        FieldToolCheck(
            name="symbolic: sum_i x_i D_i - [(l+R)^2 - Delta] expands to zero with every momentum written in four "
            "explicit components (R = sum x_i q_i, x_0 = 1 - the others)",
            passed=check_delta_components(n, sigma),
        )
    )
    ok, worst = check_representation(n, param_value)
    out.checks.append(
        FieldToolCheck(
            name="numerical: the representation (prefactor and Delta, by Gauss-Legendre on the simplex) against the "
            "Wick-rotated loop-momentum integral itself, by two-dimensional adaptive quadrature at two random "
            f"collinear Euclidean configurations with random masses; worst relative difference {small_error(worst)}",
            passed=ok,
        )
    )
    if numeric:
        m2, sv = _num_kin(masses, s)
        if massless:
            m2, sv = _swap_to_second(m2, sv, massless[0])
        okv, err, val = check_value(n, m2, sv)
        out.rows.append(
            _row(
                "Value",
                rf"{what} = {_fmt(val)}",
                "a number in the units of the masses you gave (mass^-2 for C_0, mass^-4 for D_0); checked numerically, "
                "Delta > 0 on the simplex was decided exactly",
            )
        )
        out.checks.append(
            FieldToolCheck(
                name="numerical: the value by Gauss-Legendre product rules of two orders (Duffy map of the simplex) "
                "against adaptive QUADPACK quadrature in the plain parameters; worst relative difference "
                f"{small_error(err)}",
                passed=okv,
            )
        )
    elif all(v == 0 for v in s.values()):
        pass
    else:
        out.conditions.append(
            "No value is given: some input is a symbol. Give numbers to get a value; where the symbols make Delta "
            "vanish or change sign on the simplex the representation needs the i0 prescription, which is not "
            "evaluated here."
        )
    if all(v == 0 for v in s.values()):
        closed = zero_momentum_closed(masses)
        if closed is not None:
            out.rows.append(
                _row(
                    "Zero external momenta",
                    rf"{what}(0, \ldots; {', '.join(to_latex(m) for m in masses)}) = {to_latex(closed)}",
                    "a divided difference of a ln a with a_i = m_i^2 (Hermite-Genocchi formula); for equal masses "
                    "its limit",
                )
            )
            okc, wc = _check_closed(n, masses, closed)
            out.checks.append(
                FieldToolCheck(
                    name="numerical: the closed form against the parameter integral by quadrature at "
                    + ("the masses you gave" if numeric else "random positive values of the masses")
                    + f"; worst relative difference {small_error(wc)}",
                    passed=okc,
                )
            )
    out.conditions.append(
        "Normalisation (16 pi^2 / i) mu^(4-d) int d^dl/(2 pi)^d as for A_0 and B_0 (Denner); the Wick rotation "
        "is a premise of the momentum-space check, not checked."
    )
    return out


def _equality_pattern(values: list[sp.Expr]) -> tuple[int, ...]:
    return tuple(next(j for j, w in enumerate(values) if w == v) for v in values)


def _check_closed(n: int, masses: list[sp.Expr], closed: sp.Expr) -> tuple[bool, float]:
    rng = np.random.default_rng(7)
    worst, ok = 0.0, True
    syms = sorted(set().union(*[m.free_symbols for m in masses]), key=str)
    for _ in range(2 if syms else 1):
        sub = {sy: sp.Rational(int(rng.integers(5, 25)), 10) for sy in syms}
        mv = [sp.Rational(m.subs(sub)) for m in masses]
        # the closed form takes different symbols as different values: compare only where that holds
        if _equality_pattern([abs(v) for v in mv]) != _equality_pattern([m**2 for m in masses]):
            continue
        val = float(sp.N(closed.subs(sub), 30))
        m2 = [float(m) ** 2 for m in mv]
        sv = {p: 0.0 for p in PAIRS[n]}
        zero = [i for i, v in enumerate(m2) if v == 0.0]
        if zero and n == 3:
            m2, sv = _swap_to_second(m2, sv, zero[0])
        ref = param_value(n, m2, sv, 60)
        r = abs(val - ref) / max(abs(ref), 1e-300)
        worst, ok = max(worst, r), ok and r < REL
    return ok, worst


def three_point(args: Any) -> Outcome:
    return scalar_npoint(args, 3)


def four_point(args: Any) -> Outcome:
    return scalar_npoint(args, 4)


# ------------------------------------------------------------------------------------------ PV reduction of C


S01, S12, S02 = sp.symbols("s01 s12 s02", real=True)
M0, M1, M2 = sp.symbols("m0 m1 m2", positive=True)
CZ = sp.Symbol("CZZ")
# B0 and B1 with one propagator removed: index k is the removed propagator
BZ = (sp.Symbol("BZA"), sp.Symbol("BZB"), sp.Symbol("BZC"))
BY = (sp.Symbol("BYA"), sp.Symbol("BYB"), sp.Symbol("BYC"))


def triangle_pv(
    s01: sp.Expr,
    s12: sp.Expr,
    s02: sp.Expr,
    m0: sp.Expr,
    m1: sp.Expr,
    m2: sp.Expr,
    d: sp.Expr,
    rank: int,
) -> dict[str, sp.Expr]:
    """C_1, C_2 (rank 1) and C_00, C_11, C_12, C_22 (rank 2) in terms of C_0 and the bubbles with one propagator
    removed (Denner's decomposition C^mu = p1^mu C_1 + p2^mu C_2, C^{mu nu} = g C_00 + sum p_i p_j C_ij):

    B0[k], B1[k]: k = 0 removes D_0, so B(s12; m1, m2) with momentum p2 - p1; k = 1 gives B(s02; m0, m2) and
    k = 2 gives B(s01; m0, m1). Contracting with p_k uses 2 l.p_k = D_k - D_0 - f_k, f_k = p_k^2 - m_k^2 + m_0^2.
    """
    p11, p22 = s01, s02
    p12 = (s01 + s02 - s12) / 2
    g = sp.Matrix([[p11, p12], [p12, p22]])
    ginv = g.inv()
    f1 = s01 - m1**2 + m0**2
    f2 = s02 - m2**2 + m0**2
    r1 = (BZ[1] - BZ[0] - f1 * CZ) / 2
    r2 = (BZ[2] - BZ[0] - f2 * CZ) / 2
    c1, c2 = list(ginv * sp.Matrix([r1, r2]))
    out = {"C_1": c1, "C_2": c2}
    if rank == 1:
        return out
    # p_k . C^nu = p1^nu Y[k][0] + p2^nu Y[k][1]
    y11 = (BY[0] + BZ[0] - f1 * c1) / 2
    y12 = (BY[1] - BY[0] - f1 * c2) / 2
    y21 = (BY[2] + BY[0] + BZ[0] - f2 * c1) / 2
    y22 = (-BY[0] - f2 * c2) / 2
    c00 = (BZ[0] + m0**2 * CZ - y11 - y22) / (d - 2)
    c11, c21 = list(ginv * sp.Matrix([y11 - c00, y21]))
    c12, c22 = list(ginv * sp.Matrix([y12, y22 - c00]))
    # C_21 is C_12 by symmetry; it is kept (not shown) because the two agree only through relations among the bubbles
    out.update({"C_00": c00, "C_11": c11, "C_12": c12, "C_21": c21, "C_22": c22})
    return out


def _m(a: int, n: int, dl: np.ndarray, d: float) -> np.ndarray:
    """(16 pi^2 / i) times the master integral int d^dl/(2pi)^d (l^2)^a / (l^2 - Delta)^n (physical signature),
    a real number: (-1)^(a+n) (4 pi)^(2 - d/2) Gamma(a + d/2) Gamma(n - a - d/2) / (Gamma(d/2) Gamma(n)) Delta^..."""
    pref = (
        (-1) ** (a + n)
        * (4 * math.pi) ** (2 - d / 2)
        * math.gamma(a + d / 2)
        * math.gamma(n - a - d / 2)
        / (math.gamma(d / 2) * math.gamma(n))
    )
    return np.asarray(pref * dl ** (d / 2 + a - n))


def _bubble(s: float, ma: float, mb: float, d: float, power: int) -> float:
    g, w = np.polynomial.legendre.leggauss(80)
    x, w = (g + 1) / 2, w / 2
    dl = x * mb**2 + (1 - x) * ma**2 - x * (1 - x) * s
    return float(np.sum(w * (-x) ** power * _m(0, 2, dl, d)))


def triangle_direct(
    s01: float, s12: float, s02: float, ms: tuple[float, float, float], d: float
) -> dict[str, float]:
    """The tensor coefficients straight from Feynman parameters: l -> l - R, R = x_1 p1 + x_2 p2, so l^mu gives
    -R^mu and l^mu l^nu gives g^{mu nu} l^2 / d + R^mu R^nu."""
    xs, w = simplex_rule(2, 48)
    x0, x1, x2 = xs
    m2 = [m * m for m in ms]
    dl = delta_num(xs, m2, {(0, 1): s01, (1, 2): s12, (0, 2): s02})
    del x0
    base = 2 * _m(0, 3, dl, d)
    return {
        "C_0": float(np.sum(w * base)),
        "C_1": float(np.sum(w * -x1 * base)),
        "C_2": float(np.sum(w * -x2 * base)),
        "C_00": float(np.sum(w * 2 * _m(1, 3, dl, d) / d)),
        "C_11": float(np.sum(w * x1 * x1 * base)),
        "C_12": float(np.sum(w * x1 * x2 * base)),
        "C_21": float(np.sum(w * x1 * x2 * base)),
        "C_22": float(np.sum(w * x2 * x2 * base)),
    }


def triangle_pv_numeric(
    reduction: Callable[..., dict[str, sp.Expr]],
    rank: int,
    extra: tuple[float, float, float, tuple[float, float, float]] | None = None,
) -> tuple[bool, float]:
    """The reduction, with C_0 and the bubbles evaluated from their own Feynman-parameter integrals, against the
    tensor coefficients integrated directly, at the non-integer dimensions d = 3.3 and 3.7 (where every integral
    converges), at random Euclidean non-collinear kinematics and, when given, at the user's numbers."""
    d_sym = D
    forms = reduction(S01, S12, S02, M0, M1, M2, d_sym, rank)
    fns = {
        k: sp.lambdify((S01, S12, S02, M0, M1, M2, d_sym, CZ, *BZ, *BY), v, "math")
        for k, v in forms.items()
    }
    rng = np.random.default_rng(13)
    points: list[tuple[float, float, float, tuple[float, float, float]]] = []
    for _ in range(2):
        p1, p2 = rng.normal(size=2), rng.normal(size=2)
        ms = tuple(float(v) for v in rng.uniform(0.5, 1.5, size=3))
        points.append(
            (-float(p1 @ p1), -float((p1 - p2) @ (p1 - p2)), -float(p2 @ p2), ms)  # type: ignore[arg-type]
        )
    if extra is not None:
        points.append(extra)
    worst, ok = 0.0, True
    for s01, s12, s02, ms in points:
        for d in (3.3, 3.7):
            direct = triangle_direct(s01, s12, s02, ms, d)
            m0, m1, m2 = ms
            b0 = (
                _bubble(s12, m1, m2, d, 0),
                _bubble(s02, m0, m2, d, 0),
                _bubble(s01, m0, m1, d, 0),
            )
            b1 = (
                _bubble(s12, m1, m2, d, 1),
                _bubble(s02, m0, m2, d, 1),
                _bubble(s01, m0, m1, d, 1),
            )
            for k, fn in fns.items():
                val = fn(s01, s12, s02, m0, m1, m2, d, direct["C_0"], *b0, *b1)
                want = direct[k]
                r = abs(val - want) / max(abs(want), 1e-12)
                worst, ok = max(worst, r), ok and r < 1e-8
    return ok, worst


def triangle_reduction(args: Any) -> Outcome:
    require_kinematics(
        args,
        3,
        "triangle_reduction",
        extra=[("tensor_rank", args.tensor_rank is not None)],
    )
    rank = int(args.tensor_rank)
    masses, s, sigma = read_kinematics(args, 3)
    del sigma
    s01, s12, s02 = s[(0, 1)], s[(1, 2)], s[(0, 2)]
    gram = sp.expand(s01 * s02 - ((s01 + s02 - s12) / 2) ** 2)
    if gram == 0:
        raise refuse_q(
            "gram_determinant_zero",
            "the Gram determinant p1^2 p2^2 - (p1.p2)^2 vanishes (collinear momenta): the reduction divides by it "
            "and is not done here",
            Status.UNSUPPORTED,
        )
    numeric = _is_numeric([*masses, *s.values()])
    extra = None
    if numeric:
        if min_delta_exact(masses, s) <= 0:
            raise refuse_threshold("the triangle")
        extra = (
            float(s01),
            float(s12),
            float(s02),
            (float(masses[0]), float(masses[1]), float(masses[2])),
        )
    forms = triangle_pv(s01, s12, s02, masses[0], masses[1], masses[2], D, rank)
    out = Outcome(exact=False)
    ml = [to_latex(m) for m in masses]
    sl = {k: to_latex(v) for k, v in s.items()}
    names = {
        "CZZ": r"C_0",
        "BZA": rf"B_0({sl[(1, 2)]}; {ml[1]}, {ml[2]})",
        "BZB": rf"B_0({sl[(0, 2)]}; {ml[0]}, {ml[2]})",
        "BZC": rf"B_0({sl[(0, 1)]}; {ml[0]}, {ml[1]})",
        "BYA": rf"B_1({sl[(1, 2)]}; {ml[1]}, {ml[2]})",
        "BYB": rf"B_1({sl[(0, 2)]}; {ml[0]}, {ml[2]})",
        "BYC": rf"B_1({sl[(0, 1)]}; {ml[0]}, {ml[1]})",
    }

    def lt(e: sp.Expr) -> str:
        t = to_latex(sp.factor_terms(sp.together(e)))
        for k, v in names.items():
            t = t.replace(k, v)
        return t

    out.rows.append(
        _row(
            "Definitions",
            r"\frac{16\pi^2}{i}\mu^{4-d}\!\int\!\frac{d^dl}{(2\pi)^d}\frac{\{l^\mu,\ l^\mu l^\nu\}}{D_0 D_1 D_2} = "
            r"\{p_1^\mu C_1 + p_2^\mu C_2,\ g^{\mu\nu} C_{00} + \sum_{i,j} p_i^\mu p_j^\nu C_{ij}\},\quad "
            r"D_0 = l^2 - m_0^2,\ D_1 = (l+p_1)^2 - m_1^2,\ D_2 = (l+p_2)^2 - m_2^2",
            "Denner's conventions; C_0 = C_0(p1^2, (p1-p2)^2, p2^2; m0, m1, m2); physical invariants (sigma times "
            "yours) and the physical metric g; B_0(s; m_a, m_b) and B_1 are the bubbles of the "
            "passarino_veltman action with denominators (l^2 - m_a^2)((l+k)^2 - m_b^2), k^2 = s",
        )
    )
    out.rows.append(
        _row(
            "Gram determinant",
            rf"\det G = p_1^2 p_2^2 - (p_1\cdot p_2)^2 = {to_latex(gram)}",
            "every coefficient below divides by it; p1.p2 = (p1^2 + p2^2 - (p1-p2)^2)/2",
        )
    )
    for key in ("C_1", "C_2", "C_00", "C_11", "C_12", "C_22"):
        if key in forms:
            label = {"C_00": "C_{00}", "C_11": "C_{11}", "C_12": "C_{12}", "C_22": "C_{22}"}.get(
                key, key
            )
            out.rows.append(_row(key, rf"{label} = {lt(forms[key])}", "d is the dimension"))
    # symbolic leg: the solution satisfies the contracted equations exactly
    gen = triangle_pv(S01, S12, S02, M0, M1, M2, D, rank)
    p12 = (S01 + S02 - S12) / 2
    f1 = S01 - M1**2 + M0**2
    f2 = S02 - M2**2 + M0**2
    eqs = [
        S01 * gen["C_1"] + p12 * gen["C_2"] - (BZ[1] - BZ[0] - f1 * CZ) / 2,
        p12 * gen["C_1"] + S02 * gen["C_2"] - (BZ[2] - BZ[0] - f2 * CZ) / 2,
    ]
    if rank == 2:
        eqs.append(
            D * gen["C_00"]
            + S01 * gen["C_11"]
            + p12 * (gen["C_12"] + gen["C_21"])
            + S02 * gen["C_22"]
            - (BZ[0] + M0**2 * CZ)
        )
    exact = all(sp.simplify(e) == 0 for e in eqs)
    out.checks.append(
        FieldToolCheck(
            name="symbolic: the coefficients satisfy the contracted equations exactly in d: p_k.C = "
            "[B_0(without D_k) - B_0(without D_0) - f_k C_0]/2"
            + (" and g_{mu nu} C^{mu nu} = B_0(without D_0) + m_0^2 C_0" if rank == 2 else ""),
            passed=exact,
        )
    )
    ok, worst = triangle_pv_numeric(triangle_pv, rank, extra)
    out.checks.append(
        FieldToolCheck(
            name="numerical: the reduction, with C_0, B_0 and B_1 from their own Feynman-parameter integrals, "
            "against the tensor coefficients integrated directly in Feynman parameters, at d = 3.3 and 3.7, at "
            "random Euclidean non-collinear kinematics with random masses"
            + (" and at your numbers" if extra else "")
            + ("; C_12 from both columns of the system" if rank == 2 else "")
            + f"; worst relative difference {small_error(worst)}",
            passed=ok,
        )
    )
    out.conditions += [
        "The reduction is exact in d and holds for a nonzero Gram determinant; the numerical route samples "
        "kinematics with Delta > 0 (no thresholds).",
        "C_1, C_2, C_11, C_12, C_22 are UV-finite; C_00 has the pole 1/(4 epsilon) in d = 4 - 2 epsilon through "
        "B_0 and 1/(d-2).",
    ]
    return out
